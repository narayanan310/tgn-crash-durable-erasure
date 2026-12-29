"""Opt-in neighborhood-dependent temporal transition kernels and execution tracing.

Adapts provenance-tracking concepts from PGCR (divyansh-rawat241, commit 24e02dd)
to DP's single-event, strictly-before-p serving contract:
- Every event p reads both endpoint states AND a deterministic top-k of strictly
  earlier retained interactions (decreasing position) for both endpoints.
- Both endpoint updates are computed from the pre-event state (including resolved
  neighbor states at the same pre-event cut), then applied together.
- Writer IDs are stable across deletion epochs: (-1, node_id) for initial state,
  (event_position, 0) for source write, and (event_position, 1) for destination write.

Existing endpoint-only kernels (ToyKernel, FrozenTGNKernel, ProperFrozenTGNKernel)
remain completely unchanged.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn as nn

from erasure.tgn import (
    TimeEncoder,
    _to_writable_f32_tensor,
    build_positive_dsts_by_src_ts,
    configure_deterministic_cpu,
    sample_bipartite_negative,
)
from erasure.types import Event, NeighborEntry, NodeState

WriterId = tuple[int, int]  # (-1, node_id) for initial state; (event_position, 0|1) for writes


def initial_writer_id(node_id: int) -> WriterId:
    return (-1, int(node_id))


def event_writer_id(position: int, slot: int) -> WriterId:
    if slot not in (0, 1):
        raise ValueError(f"slot must be 0 or 1, got {slot}")
    return (int(position), int(slot))


@dataclass(frozen=True)
class ExternalRead:
    node_id: int
    writer_id: WriterId
    memory_bytes: bytes
    timestamp: float


@dataclass(frozen=True)
class QueryRecord:
    event_position: int
    node_id: int
    k: int
    edge_type: str
    ordered_nbr_event_ids: tuple[str, ...]  # empty () explicitly preserved


@dataclass(frozen=True)
class WrittenNode:
    node_id: int
    writer_id: WriterId
    memory_bytes: bytes
    timestamp: float


@dataclass(frozen=True)
class EventTrace:
    """Deterministic provenance trace emitted by one neighborhood-dependent update."""

    position: int
    event_id: str
    timestamp: float
    source: int
    destination: int
    edge_type: str
    feature_sha256: str
    read_cut: int
    queries: tuple[QueryRecord, QueryRecord]
    reads: tuple[ExternalRead, ...]  # sorted by node_id, unique
    writes: tuple[WrittenNode, WrittenNode]


def feature_digest(features: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(features, dtype=np.float32).tobytes()).hexdigest()[:24]


class NbrTransitionKernel(Protocol):
    """Protocol for neighborhood-dependent serving transitions."""

    model_id: str
    memory_dim: int
    feature_dim: int
    top_k: int

    def transition_nbr(
        self,
        event: Event,
        pre_src: NodeState,
        pre_dst: NodeState,
        src_nbrs: list[NeighborEntry],
        dst_nbrs: list[NeighborEntry],
        src_nbr_states: list[NodeState],
        dst_nbr_states: list[NodeState],
    ) -> tuple[NodeState, NodeState]: ...

    def score(
        self,
        src_state: NodeState,
        dst_state: NodeState,
        src_neighbors: list[NeighborEntry],
        dst_neighbors: list[NeighborEntry],
        query_timestamp: float,
    ) -> float: ...


class NbrToyKernel:
    """Deterministic float32 toy kernel where selected neighbor STATES change the memory update.

    Uses fixed deterministic arithmetic so both the service and independent oracle
    agree bitwise (0.0 diff) on CPU.
    """

    def __init__(
        self,
        memory_dim: int = 4,
        feature_dim: int = 4,
        top_k: int = 3,
        seed: int = 17,
    ) -> None:
        self.memory_dim = int(memory_dim)
        self.feature_dim = int(feature_dim)
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.model_id = f"nbr-toy-v1-m{self.memory_dim}-f{self.feature_dim}-k{self.top_k}-s{self.seed}"
        rng = np.random.default_rng(self.seed)
        self._w_self = rng.normal(0.0, 0.30, size=(self.memory_dim, self.memory_dim)).astype(np.float32)
        self._w_other = rng.normal(0.0, 0.30, size=(self.memory_dim, self.memory_dim)).astype(np.float32)
        self._w_feat = rng.normal(0.0, 0.45, size=(self.memory_dim, self.feature_dim)).astype(np.float32)
        self._w_nbr_mem = rng.normal(0.0, 0.35, size=(self.memory_dim, self.memory_dim)).astype(np.float32)
        self._w_nbr_feat = rng.normal(0.0, 0.25, size=(self.memory_dim, self.feature_dim)).astype(np.float32)
        self._w_score = rng.normal(0.0, 0.40, size=(self.memory_dim,)).astype(np.float32)
        self._w_score_nbr = rng.normal(0.0, 0.30, size=(self.feature_dim,)).astype(np.float32)

    def _agg_neighbors(
        self,
        nbrs: list[NeighborEntry],
        nbr_states: list[NodeState],
        query_ts: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        ctx_mem = np.zeros((self.memory_dim,), dtype=np.float32)
        ctx_feat = np.zeros((self.feature_dim,), dtype=np.float32)
        for rank, (entry, st) in enumerate(zip(nbrs, nbr_states)):
            dt = float(max(0.0, query_ts - entry.timestamp))
            w = np.float32(1.0 / (1.0 + 0.05 * dt + 0.35 * rank))
            ctx_mem = (ctx_mem + w * st.memory).astype(np.float32)
            ctx_feat = (ctx_feat + w * entry.features).astype(np.float32)
        return ctx_mem, ctx_feat

    def _update_endpoint(
        self,
        self_state: NodeState,
        other_state: NodeState,
        nbrs: list[NeighborEntry],
        nbr_states: list[NodeState],
        event: Event,
        direction: float,
    ) -> NodeState:
        dt = float(max(0.0, event.timestamp - self_state.last_timestamp))
        decay = np.float32(1.0 / (1.0 + 0.05 * dt))
        ctx_mem, ctx_feat = self._agg_neighbors(nbrs, nbr_states, event.timestamp)
        feat = np.ascontiguousarray(event.features, dtype=np.float32)
        pre = (
            decay * (self._w_self @ self_state.memory)
            + np.float32(0.75) * (self._w_other @ other_state.memory)
            + np.float32(0.60) * (self._w_nbr_mem @ ctx_mem)
            + np.float32(0.30) * (self._w_nbr_feat @ ctx_feat)
            + np.float32(direction) * (self._w_feat @ feat)
        )
        new_mem = np.tanh(np.float32(0.60) * self_state.memory + pre).astype(np.float32)
        return NodeState(memory=new_mem, last_timestamp=float(event.timestamp))

    def transition_nbr(
        self,
        event: Event,
        pre_src: NodeState,
        pre_dst: NodeState,
        src_nbrs: list[NeighborEntry],
        dst_nbrs: list[NeighborEntry],
        src_nbr_states: list[NodeState],
        dst_nbr_states: list[NodeState],
    ) -> tuple[NodeState, NodeState]:
        new_src = self._update_endpoint(pre_src, pre_dst, src_nbrs, src_nbr_states, event, 1.0)
        new_dst = self._update_endpoint(pre_dst, pre_src, dst_nbrs, dst_nbr_states, event, -1.0)
        return new_src, new_dst

    def transition(self, event: Event, pre_src: NodeState, pre_dst: NodeState) -> tuple[NodeState, NodeState]:
        return self.transition_nbr(event, pre_src, pre_dst, [], [], [], [])

    def score(
        self,
        src_state: NodeState,
        dst_state: NodeState,
        src_neighbors: list[NeighborEntry],
        dst_neighbors: list[NeighborEntry],
        query_timestamp: float,
    ) -> float:
        dot = float(np.dot(src_state.memory, dst_state.memory))
        proj = float(np.dot(self._w_score, src_state.memory + dst_state.memory))
        nbr_term = 0.0
        for nbrs in (src_neighbors, dst_neighbors):
            for rank, entry in enumerate(nbrs):
                dt = max(0.0, float(query_timestamp) - float(entry.timestamp))
                w = 1.0 / (1.0 + 0.1 * dt + 0.5 * rank)
                nbr_term += w * float(np.dot(self._w_score_nbr, entry.features))
        raw = max(-30.0, min(30.0, dot + 0.5 * proj + 0.35 * nbr_term))
        return float(1.0 / (1.0 + np.exp(-raw)))


class NbrTGNModule(nn.Module):
    """Compact deterministic CPU TGN-style module with neighbor-context inside the GRU update."""

    def __init__(
        self,
        raw_feature_dim: int,
        proj_feat_dim: int = 8,
        memory_dim: int = 16,
        time_dim: int = 8,
        msg_dim: int = 16,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.raw_feature_dim = int(raw_feature_dim)
        self.proj_feat_dim = int(proj_feat_dim)
        self.memory_dim = int(memory_dim)
        self.time_dim = int(time_dim)
        self.msg_dim = int(msg_dim)
        self.hidden_dim = int(hidden_dim)

        self.feat_proj = nn.Linear(self.raw_feature_dim, self.proj_feat_dim)
        self.time_enc = TimeEncoder(self.time_dim)
        self.nbr_proj = nn.Linear(self.memory_dim + self.proj_feat_dim + self.time_dim, self.memory_dim)
        msg_in = self.memory_dim * 3 + self.time_dim + self.proj_feat_dim + 1
        self.msg_mlp = nn.Sequential(
            nn.Linear(msg_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.msg_dim),
        )
        self.gru = nn.GRUCell(self.msg_dim, self.memory_dim)
        self.scorer = nn.Sequential(
            nn.Linear(self.memory_dim * 2 + self.proj_feat_dim * 2 + 2, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def project_feat(self, raw_feat: torch.Tensor) -> torch.Tensor:
        if raw_feat.shape[-1] < self.raw_feature_dim:
            pad = torch.zeros(*raw_feat.shape[:-1], self.raw_feature_dim - raw_feat.shape[-1], dtype=raw_feat.dtype)
            raw_feat = torch.cat([raw_feat, pad], dim=-1)
        elif raw_feat.shape[-1] > self.raw_feature_dim:
            raw_feat = raw_feat[..., : self.raw_feature_dim]
        return self.feat_proj(raw_feat)

    def aggregate_neighbor_context(
        self,
        nbr_mems: torch.Tensor,
        nbr_dts: torch.Tensor,
        nbr_feats: torch.Tensor,
    ) -> torch.Tensor:
        k = nbr_mems.shape[0]
        if k == 0:
            return torch.zeros(1, self.memory_dim, dtype=nbr_mems.dtype)
        ranks = torch.arange(k, dtype=torch.float32).unsqueeze(1)
        weights = 1.0 / (1.0 + 0.05 * torch.log1p(torch.clamp(nbr_dts, min=0.0)) + 0.35 * ranks)
        weights = weights / torch.clamp(weights.sum(), min=1e-6)
        t_enc = self.time_enc(torch.log1p(torch.clamp(nbr_dts, min=0.0)))
        pf = self.project_feat(nbr_feats)
        inp = torch.cat([nbr_mems, pf, t_enc], dim=-1)
        return (weights * torch.tanh(self.nbr_proj(inp))).sum(dim=0, keepdim=True)

    def update_endpoint(
        self,
        self_mem: torch.Tensor,
        other_mem: torch.Tensor,
        nbr_ctx: torch.Tensor,
        dt: torch.Tensor,
        raw_edge_feat: torch.Tensor,
        direction: torch.Tensor,
    ) -> torch.Tensor:
        t_enc = self.time_enc(torch.log1p(torch.clamp(dt, min=0.0)))
        ef = self.project_feat(raw_edge_feat)
        msg = self.msg_mlp(torch.cat([self_mem, other_mem, nbr_ctx, t_enc, ef, direction], dim=-1))
        return self.gru(msg, self_mem)

    def score_logit(
        self,
        src_mem: torch.Tensor,
        dst_mem: torch.Tensor,
        src_nbr_feats: torch.Tensor,
        dst_nbr_feats: torch.Tensor,
        src_dt: torch.Tensor,
        dst_dt: torch.Tensor,
    ) -> torch.Tensor:
        def _feat_agg(feats: torch.Tensor) -> torch.Tensor:
            if feats.shape[0] == 0:
                return torch.zeros(1, self.proj_feat_dim, dtype=src_mem.dtype)
            k = feats.shape[0]
            w = 1.0 / (1.0 + 0.35 * torch.arange(k, dtype=torch.float32).unsqueeze(1))
            w = w / torch.clamp(w.sum(), min=1e-6)
            return (w * self.project_feat(feats)).sum(dim=0, keepdim=True)

        sf = _feat_agg(src_nbr_feats)
        df = _feat_agg(dst_nbr_feats)
        ld_s = torch.log1p(torch.clamp(src_dt, min=0.0))
        ld_d = torch.log1p(torch.clamp(dst_dt, min=0.0))
        return self.scorer(torch.cat([src_mem, dst_mem, sf, df, ld_s, ld_d], dim=-1)).squeeze(-1)


class FrozenNbrTGNKernel:
    """Frozen neighborhood-dependent TGN-style kernel (same transition used during training)."""

    def __init__(self, module: NbrTGNModule, *, model_id: str, top_k: int = 3) -> None:
        self.module = module
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad = False
        self.model_id = str(model_id)
        self.memory_dim = int(module.memory_dim)
        self.feature_dim = int(module.raw_feature_dim)
        self.top_k = int(top_k)
        self._dir_src = torch.tensor([[1.0]], dtype=torch.float32)
        self._dir_dst = torch.tensor([[-1.0]], dtype=torch.float32)

    def _fit_feat(self, features: np.ndarray) -> torch.Tensor:
        t = _to_writable_f32_tensor(features.reshape(-1))
        if t.shape[0] == self.feature_dim:
            return t.unsqueeze(0)
        if t.shape[0] < self.feature_dim:
            return torch.cat([t, torch.zeros(self.feature_dim - t.shape[0], dtype=torch.float32)], dim=0).unsqueeze(0)
        return t[: self.feature_dim].unsqueeze(0)

    def _pack_nbrs(
        self,
        nbrs: list[NeighborEntry],
        nbr_states: list[NodeState],
        query_ts: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not nbrs:
            return (
                torch.zeros(0, self.memory_dim, dtype=torch.float32),
                torch.zeros(0, 1, dtype=torch.float32),
                torch.zeros(0, self.feature_dim, dtype=torch.float32),
            )
        mems = torch.stack([_to_writable_f32_tensor(st.memory) for st in nbr_states], dim=0)
        dts = torch.tensor([[max(0.0, query_ts - e.timestamp)] for e in nbrs], dtype=torch.float32)
        feats = torch.cat([self._fit_feat(e.features) for e in nbrs], dim=0)
        return mems, dts, feats

    def transition_nbr(
        self,
        event: Event,
        pre_src: NodeState,
        pre_dst: NodeState,
        src_nbrs: list[NeighborEntry],
        dst_nbrs: list[NeighborEntry],
        src_nbr_states: list[NodeState],
        dst_nbr_states: list[NodeState],
    ) -> tuple[NodeState, NodeState]:
        with torch.no_grad():
            s_mem = _to_writable_f32_tensor(pre_src.memory).unsqueeze(0)
            d_mem = _to_writable_f32_tensor(pre_dst.memory).unsqueeze(0)
            s_nm, s_nd, s_nf = self._pack_nbrs(src_nbrs, src_nbr_states, event.timestamp)
            d_nm, d_nd, d_nf = self._pack_nbrs(dst_nbrs, dst_nbr_states, event.timestamp)
            s_ctx = self.module.aggregate_neighbor_context(s_nm, s_nd, s_nf)
            d_ctx = self.module.aggregate_neighbor_context(d_nm, d_nd, d_nf)
            ef = self._fit_feat(event.features)
            dt_s = torch.tensor([[max(0.0, event.timestamp - pre_src.last_timestamp)]], dtype=torch.float32)
            dt_d = torch.tensor([[max(0.0, event.timestamp - pre_dst.last_timestamp)]], dtype=torch.float32)
            new_s = self.module.update_endpoint(s_mem, d_mem, s_ctx, dt_s, ef, self._dir_src)
            new_d = self.module.update_endpoint(d_mem, s_mem, d_ctx, dt_d, ef, self._dir_dst)
            return (
                NodeState(new_s.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=True), float(event.timestamp)),
                NodeState(new_d.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=True), float(event.timestamp)),
            )

    def transition(self, event: Event, pre_src: NodeState, pre_dst: NodeState) -> tuple[NodeState, NodeState]:
        return self.transition_nbr(event, pre_src, pre_dst, [], [], [], [])

    def score(
        self,
        src_state: NodeState,
        dst_state: NodeState,
        src_neighbors: list[NeighborEntry],
        dst_neighbors: list[NeighborEntry],
        query_timestamp: float,
    ) -> float:
        with torch.no_grad():
            s_mem = _to_writable_f32_tensor(src_state.memory).unsqueeze(0)
            d_mem = _to_writable_f32_tensor(dst_state.memory).unsqueeze(0)
            sf = torch.cat([self._fit_feat(e.features) for e in src_neighbors], dim=0) if src_neighbors else torch.zeros(0, self.feature_dim)
            df = torch.cat([self._fit_feat(e.features) for e in dst_neighbors], dim=0) if dst_neighbors else torch.zeros(0, self.feature_dim)
            dt_s = torch.tensor([[max(0.0, query_timestamp - src_state.last_timestamp)]], dtype=torch.float32)
            dt_d = torch.tensor([[max(0.0, query_timestamp - dst_state.last_timestamp)]], dtype=torch.float32)
            logit = self.module.score_logit(s_mem, d_mem, sf, df, dt_s, dt_d)
            return float(torch.sigmoid(logit).item())

    def state_bytes(self) -> bytes:
        buf = io.BytesIO()
        torch.save(
            {
                "model_id": self.model_id,
                "raw_feature_dim": self.feature_dim,
                "proj_feat_dim": self.module.proj_feat_dim,
                "memory_dim": self.memory_dim,
                "time_dim": self.module.time_dim,
                "msg_dim": self.module.msg_dim,
                "hidden_dim": self.module.hidden_dim,
                "top_k": self.top_k,
                "state_dict": self.module.state_dict(),
            },
            buf,
        )
        return buf.getvalue()

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.state_bytes())

    @classmethod
    def from_bytes(cls, raw: bytes) -> FrozenNbrTGNKernel:
        p = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        mod = NbrTGNModule(
            raw_feature_dim=int(p["raw_feature_dim"]),
            proj_feat_dim=int(p["proj_feat_dim"]),
            memory_dim=int(p["memory_dim"]),
            time_dim=int(p["time_dim"]),
            msg_dim=int(p["msg_dim"]),
            hidden_dim=int(p["hidden_dim"]),
        )
        mod.load_state_dict(p["state_dict"])
        return cls(mod, model_id=str(p["model_id"]), top_k=int(p["top_k"]))


def train_nbr_tgn(
    *,
    num_nodes: int,
    raw_feature_dim: int,
    train_events: list[Event],
    val_events: list[Event],
    dest_node_ids: tuple[int, ...] = (),
    proj_feat_dim: int = 8,
    memory_dim: int = 16,
    time_dim: int = 8,
    hidden_dim: int = 32,
    top_k: int = 3,
    epochs: int = 4,
    lr: float = 2e-3,
    tbptt_window: int = 24,
    seed: int = 17,
    model_id: str | None = None,
) -> tuple[FrozenNbrTGNKernel, list[dict[str, float]]]:
    """Train NbrTGNModule using the EXACT same neighborhood-dependent transition as serving."""
    configure_deterministic_cpu(seed=seed, num_threads=1)
    neg_pool = dest_node_ids if dest_node_ids else tuple(range(num_nodes))
    pos_by_src_ts = build_positive_dsts_by_src_ts(train_events + val_events)
    mod = NbrTGNModule(
        raw_feature_dim=raw_feature_dim,
        proj_feat_dim=proj_feat_dim,
        memory_dim=memory_dim,
        time_dim=time_dim,
        msg_dim=memory_dim,
        hidden_dim=hidden_dim,
    )
    opt = torch.optim.Adam(mod.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    dir_s = torch.tensor([[1.0]], dtype=torch.float32)
    dir_d = torch.tensor([[-1.0]], dtype=torch.float32)
    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []

    def _fit_feat(arr: np.ndarray) -> torch.Tensor:
        t = _to_writable_f32_tensor(arr.reshape(-1))
        if t.shape[0] < raw_feature_dim:
            t = torch.cat([t, torch.zeros(raw_feature_dim - t.shape[0], dtype=torch.float32)], dim=0)
        return t[:raw_feature_dim].unsqueeze(0)

    def _ctx(nbrs: list[NeighborEntry], mem_bank: torch.Tensor, qts: float) -> torch.Tensor:
        if not nbrs:
            return torch.zeros(1, memory_dim, dtype=torch.float32)
        nm = torch.cat([mem_bank[e.neighbor_id : e.neighbor_id + 1] for e in nbrs], dim=0)
        nd = torch.tensor([[max(0.0, qts - e.timestamp)] for e in nbrs], dtype=torch.float32)
        nf = torch.cat([_fit_feat(e.features) for e in nbrs], dim=0)
        return mod.aggregate_neighbor_context(nm, nd, nf)

    def _feat_tensor(nbrs: list[NeighborEntry]) -> torch.Tensor:
        if not nbrs:
            return torch.zeros(0, raw_feature_dim, dtype=torch.float32)
        return torch.cat([_fit_feat(e.features) for e in nbrs], dim=0)

    def _eval_ap(mem_bank: torch.Tensor, ts_bank: list[float], nbrs: dict[int, list[NeighborEntry]]) -> float:
        mod.eval()
        ys: list[int] = []
        ps: list[float] = []
        with torch.no_grad():
            for ev in val_events:
                neg = sample_bipartite_negative(rng, ev.source, ev.destination, neg_pool, pos_by_src_ts.get((ev.source, ev.timestamp)))
                sm = mem_bank[ev.source : ev.source + 1]
                dm = mem_bank[ev.destination : ev.destination + 1]
                nm = mem_bank[neg : neg + 1]
                dts = torch.tensor([[max(0.0, ev.timestamp - ts_bank[ev.source])]], dtype=torch.float32)
                dtd = torch.tensor([[max(0.0, ev.timestamp - ts_bank[ev.destination])]], dtype=torch.float32)
                dtn = torch.tensor([[max(0.0, ev.timestamp - ts_bank[neg])]], dtype=torch.float32)
                ps.append(float(torch.sigmoid(mod.score_logit(sm, dm, _feat_tensor(nbrs[ev.source]), _feat_tensor(nbrs[ev.destination]), dts, dtd)).item()))
                ys.append(1)
                ps.append(float(torch.sigmoid(mod.score_logit(sm, nm, _feat_tensor(nbrs[ev.source]), _feat_tensor(nbrs[neg]), dts, dtn)).item()))
                ys.append(0)
                s_ctx = _ctx(nbrs[ev.source], mem_bank, ev.timestamp)
                d_ctx = _ctx(nbrs[ev.destination], mem_bank, ev.timestamp)
                ef = _fit_feat(ev.features)
                ns = mod.update_endpoint(sm, dm, s_ctx, dts, ef, dir_s)
                nd = mod.update_endpoint(dm, sm, d_ctx, dtd, ef, dir_d)
                mem_bank[ev.source] = ns.squeeze(0)
                mem_bank[ev.destination] = nd.squeeze(0)
                ts_bank[ev.source] = ev.timestamp
                ts_bank[ev.destination] = ev.timestamp
                nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features.copy(), ev.edge_type))
                nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features.copy(), ev.edge_type))
                del nbrs[ev.source][top_k:]
                del nbrs[ev.destination][top_k:]
        if not ys:
            return 0.0
        order = np.argsort(-np.asarray(ps))
        y_ord = np.asarray(ys)[order]
        cum_pos = np.cumsum(y_ord)
        prec = cum_pos / (np.arange(len(y_ord)) + 1.0)
        return float(prec[y_ord == 1].mean()) if (y_ord == 1).any() else 0.0

    best_ap = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        mod.train()
        mem_bank = torch.zeros(num_nodes, memory_dim, dtype=torch.float32)
        ts_bank = [0.0 for _ in range(num_nodes)]
        nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(num_nodes)}
        opt.zero_grad()
        acc_loss = torch.tensor(0.0, dtype=torch.float32)
        win = 0
        ep_losses: list[float] = []
        for ev in train_events:
            neg = sample_bipartite_negative(rng, ev.source, ev.destination, neg_pool, pos_by_src_ts.get((ev.source, ev.timestamp)))
            sm = mem_bank[ev.source : ev.source + 1]
            dm = mem_bank[ev.destination : ev.destination + 1]
            nm = mem_bank[neg : neg + 1]
            dts = torch.tensor([[max(0.0, ev.timestamp - ts_bank[ev.source])]], dtype=torch.float32)
            dtd = torch.tensor([[max(0.0, ev.timestamp - ts_bank[ev.destination])]], dtype=torch.float32)
            dtn = torch.tensor([[max(0.0, ev.timestamp - ts_bank[neg])]], dtype=torch.float32)
            p_logit = mod.score_logit(sm, dm, _feat_tensor(nbrs[ev.source]), _feat_tensor(nbrs[ev.destination]), dts, dtd)
            n_logit = mod.score_logit(sm, nm, _feat_tensor(nbrs[ev.source]), _feat_tensor(nbrs[neg]), dts, dtn)
            loss = loss_fn(torch.cat([p_logit, n_logit]), torch.tensor([1.0, 0.0], dtype=torch.float32))
            acc_loss = acc_loss + loss
            ep_losses.append(float(loss.item()))
            win += 1

            s_ctx = _ctx(nbrs[ev.source], mem_bank, ev.timestamp)
            d_ctx = _ctx(nbrs[ev.destination], mem_bank, ev.timestamp)
            ef = _fit_feat(ev.features)
            ns = mod.update_endpoint(sm, dm, s_ctx, dts, ef, dir_s)
            nd = mod.update_endpoint(dm, sm, d_ctx, dtd, ef, dir_d)
            mem_bank = mem_bank.clone()
            mem_bank[ev.source] = ns.squeeze(0)
            mem_bank[ev.destination] = nd.squeeze(0)
            ts_bank[ev.source] = ev.timestamp
            ts_bank[ev.destination] = ev.timestamp
            nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features.copy(), ev.edge_type))
            nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features.copy(), ev.edge_type))
            del nbrs[ev.source][top_k:]
            del nbrs[ev.destination][top_k:]

            if win >= tbptt_window:
                (acc_loss / win).backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                mem_bank = mem_bank.detach()
                acc_loss = torch.tensor(0.0, dtype=torch.float32)
                win = 0
        if win > 0:
            (acc_loss / win).backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            mem_bank = mem_bank.detach()

        val_ap = _eval_ap(mem_bank.detach().clone(), list(ts_bank), {k: list(v) for k, v in nbrs.items()})
        history.append({"epoch": float(ep), "train_loss": float(np.mean(ep_losses)) if ep_losses else 0.0, "val_ap": val_ap})
        if val_ap >= best_ap:
            best_ap = val_ap
            best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}

    if best_state is not None:
        mod.load_state_dict(best_state)
    mid = model_id or f"nbr-tgn-v1-f{raw_feature_dim}-p{proj_feat_dim}-m{memory_dim}-k{top_k}-s{seed}"
    return FrozenNbrTGNKernel(mod, model_id=mid, top_k=top_k), history


def run_nbr_step_with_trace(
    kernel: NbrTransitionKernel,
    ev: Event,
    memories: np.ndarray,
    timestamps: np.ndarray,
    writer_ids: list[WriterId],
    src_nbrs: list[NeighborEntry],
    dst_nbrs: list[NeighborEntry],
    *,
    top_k: int,
    edge_type: str = "all",
) -> tuple[NodeState, NodeState, EventTrace]:
    """Execute one neighborhood-dependent update strictly from pre-event state and emit its EventTrace."""
    pre_src = NodeState(memories[ev.source].copy(), float(timestamps[ev.source]))
    pre_dst = NodeState(memories[ev.destination].copy(), float(timestamps[ev.destination]))
    src_nbr_states = [NodeState(memories[e.neighbor_id].copy(), float(timestamps[e.neighbor_id])) for e in src_nbrs]
    dst_nbr_states = [NodeState(memories[e.neighbor_id].copy(), float(timestamps[e.neighbor_id])) for e in dst_nbrs]

    read_nodes = sorted(
        {ev.source, ev.destination}
        | {e.neighbor_id for e in src_nbrs}
        | {e.neighbor_id for e in dst_nbrs}
    )
    reads = tuple(
        ExternalRead(
            node_id=nid,
            writer_id=writer_ids[nid],
            memory_bytes=np.ascontiguousarray(memories[nid], dtype=np.float32).tobytes(),
            timestamp=float(timestamps[nid]),
        )
        for nid in read_nodes
    )
    new_src, new_dst = kernel.transition_nbr(
        ev, pre_src, pre_dst, src_nbrs, dst_nbrs, src_nbr_states, dst_nbr_states
    )
    src_wid = event_writer_id(ev.position, 0)
    dst_wid = event_writer_id(ev.position, 1)
    q_src = QueryRecord(
        event_position=ev.position,
        node_id=ev.source,
        k=int(top_k),
        edge_type=str(edge_type or "all"),
        ordered_nbr_event_ids=tuple(e.event_id for e in src_nbrs),
    )
    q_dst = QueryRecord(
        event_position=ev.position,
        node_id=ev.destination,
        k=int(top_k),
        edge_type=str(edge_type or "all"),
        ordered_nbr_event_ids=tuple(e.event_id for e in dst_nbrs),
    )
    writes = (
        WrittenNode(
            node_id=ev.source,
            writer_id=src_wid,
            memory_bytes=np.ascontiguousarray(new_src.memory, dtype=np.float32).tobytes(),
            timestamp=float(new_src.last_timestamp),
        ),
        WrittenNode(
            node_id=ev.destination,
            writer_id=dst_wid,
            memory_bytes=np.ascontiguousarray(new_dst.memory, dtype=np.float32).tobytes(),
            timestamp=float(new_dst.last_timestamp),
        ),
    )
    trace = EventTrace(
        position=ev.position,
        event_id=ev.event_id,
        timestamp=float(ev.timestamp),
        source=ev.source,
        destination=ev.destination,
        edge_type=str(ev.edge_type or "all"),
        feature_sha256=feature_digest(ev.features),
        read_cut=ev.position - 1,
        queries=(q_src, q_dst),
        reads=reads,
        writes=writes,
    )
    return new_src, new_dst, trace
