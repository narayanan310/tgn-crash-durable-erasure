"""Unified concurrent serving engine backed directly by SQLiteStore (single SQLite WAL schema).

Eliminates the dual-schema / external-.bin split:
- Single durable store: SQLite WAL + synchronous=FULL with content-addressed shard fragments,
  manifests, rolling journal, receipts, persisted edge_type, and payload-free tombstones.
- Supports all 5 durable repair policies (periodic_replay, sparse_replay, dense_journal,
  sparse_selective, sparse_selective_value).
- Pluggable TransitionKernel: ToyKernel (or legacy weights dict), FrozenTGNKernel, and
  ProperFrozenTGNKernel (with AttnReadSet / neighbor_mem_tokens & optional attn_tau).
- Incremental copy-on-write PinnedView: O(1) dirty-shard & token updates on append(),
  exact byte_size accounting from actual feature byte lengths, zero O(|E|) rebuilds.
- Hard budget B enforced across delete(), append(), and delete_with_cas().
- Writer-preference OrderedPublicationGate, bounded _conn_max_epoch LRU, and fail-closed _degraded guard.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from erasure.events import validate_append_event
from erasure.journal import JournalUpdate, plan_dense_journal_repair
from erasure.replay import plan_full_replay, replay_events_in_memory
from erasure.selective import plan_selective_repair
from erasure.store import SQLiteStore
from erasure.tgn_attn import AttnReadSet, validate_attn_read_set
from erasure.types import (
    BudgetInfeasibleError,
    DURABLE_POLICIES,
    Event,
    NeighborEntry,
    NodeState,
    RecoveryError,
    ServiceConfig,
    TransitionKernel,
    fingerprint_targets,
    receipt_logical_bytes,
)

# ----------------------------------------------------------------------
# Canonical content-addressed hashing & types
# ----------------------------------------------------------------------

SERVING_POLICIES = ("serialized", "global_gen", "per_read", "unsafe_no_val")


def _sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_node_mem_token(memory: np.ndarray, last_timestamp: float) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(memory, dtype=np.float32).tobytes())
    h.update(struct.pack("<d", float(last_timestamp)))
    return h.hexdigest()[:24]


def canonical_nbr_token(
    entries: tuple[tuple[int, str, float, int, bytes], ...],
    edge_types: dict[int, str] | None = None,
) -> str:
    """Content-addressed token for an ordered neighborhood (including empty == absence)."""
    h = hashlib.sha256()
    h.update(struct.pack("<I", len(entries)))
    for pos, eid, ts, nbr_id, feat_b in entries:
        eid_b = eid.encode("utf-8")
        h.update(struct.pack("<idII", int(pos), float(ts), int(nbr_id), len(eid_b)))
        h.update(eid_b)
        edge_type = (edge_types.get(pos, "all") if edge_types is not None else "all").encode("utf-8")
        h.update(struct.pack("<I", len(edge_type)))
        h.update(edge_type)
        h.update(feat_b)
    return h.hexdigest()[:24]


def canonical_candidate_list_hash(candidates: tuple[int, ...]) -> str:
    raw = json.dumps(list(candidates), separators=(",", ":")).encode("utf-8")
    return _sha256_hex(raw)[:16]


@dataclass(frozen=True)
class NbrQueryKey:
    node_id: int
    k: int
    cutoff: int
    edge_type: str = "all"
    candidate_list_hash: str = ""


@dataclass(frozen=True)
class ReadSet:
    """All versioned observations actually consulted by the pure scorer."""

    model_hash: str
    config_hash: str
    query_timestamp: float
    node_tokens: dict[int, str]
    nbr_tokens: dict[NbrQueryKey, str]
    absence_keys: frozenset[NbrQueryKey]
    pinned_epoch: int
    pinned_head: int


@dataclass(frozen=True)
class PredictionRequest:
    request_id: str
    connection_id: str
    source: int
    destination: int
    query_timestamp: float
    k: int = 3
    edge_type: str = "all"
    candidates: tuple[int, ...] = ()


@dataclass(frozen=True)
class PredictionResponse:
    """Public response. Non-success outcomes ALWAYS carry score=None."""

    request_id: str
    connection_id: str
    status: str  # "ok", "retry_exhausted", "degraded", "backpressure", "error"
    score: float | None
    view_head: int | None
    view_epoch: int | None
    retries: int
    rejection_causes: tuple[str, ...] = ()
    global_would_have_retried: bool = False
    read_set_size: int = 0
    gate_wait_ms: float = 0.0
    gate_hold_ms: float = 0.0


@dataclass(frozen=True)
class DeletionOutcome:
    request_id: str
    status: str  # "committed", "already-committed-same-id", "already-deleted-different-id", "conflict-same-id-different-target", "out-of-window", "not-found", "retry_exhausted", "invalid"
    positions: tuple[int, ...]
    epoch: int
    head: int
    gate_wait_ms: float = 0.0
    gate_hold_ms: float = 0.0


class _WeightsToyKernel:
    """Adapter wrapping legacy ToyKernel weight dict as a TransitionKernel."""

    def __init__(self, weights: dict[str, np.ndarray], *, model_id: str) -> None:
        self.weights = weights
        self.model_id = model_id
        self.memory_dim = int(weights["w_self"].shape[0])
        self.feature_dim = int(weights["w_feat"].shape[1])

    def _upd(self, sm: np.ndarray, st: float, om: np.ndarray, ev: Event, direction: float) -> NodeState:
        dt = float(max(0.0, ev.timestamp - st))
        decay = np.float32(1.0 / (1.0 + 0.05 * dt))
        pre = (
            decay * (self.weights["w_self"] @ sm)
            + np.float32(0.8) * (self.weights["w_other"] @ om)
            + np.float32(direction) * (self.weights["w_feat"] @ ev.features)
        )
        new_mem = np.tanh(np.float32(0.65) * sm + pre).astype(np.float32)
        return NodeState(memory=new_mem, last_timestamp=float(ev.timestamp))

    def transition(self, event: Event, pre_src: NodeState, pre_dst: NodeState) -> tuple[NodeState, NodeState]:
        return (
            self._upd(pre_src.memory, pre_src.last_timestamp, pre_dst.memory, event, 1.0),
            self._upd(pre_dst.memory, pre_dst.last_timestamp, pre_src.memory, event, -1.0),
        )

    def score(
        self,
        src_state: NodeState,
        dst_state: NodeState,
        src_neighbors: list[NeighborEntry],
        dst_neighbors: list[NeighborEntry],
        query_timestamp: float,
    ) -> float:
        dot = float(np.dot(src_state.memory, dst_state.memory))
        proj = float(np.dot(self.weights["w_score"], src_state.memory + dst_state.memory))
        nbr_term = 0.0
        for nbrs in (src_neighbors, dst_neighbors):
            for rank, entry in enumerate(nbrs):
                dt = max(0.0, float(query_timestamp) - float(entry.timestamp))
                recency = 1.0 / (1.0 + 0.1 * dt + 0.5 * rank)
                nbr_term += recency * float(np.dot(self.weights["w_nbr"], entry.features))
        raw = max(-30.0, min(30.0, dot + 0.5 * proj + 0.35 * nbr_term))
        return float(1.0 / (1.0 + np.exp(-raw)))


# ----------------------------------------------------------------------
# Incremental Copy-on-Write Immutable PinnedView (zero DB reads!)
# ----------------------------------------------------------------------


def _entry_mem_bytes(entry: tuple[int, str, float, int, bytes]) -> int:
    # Tuple header + int/str/float/int refs + exact feature_bytes length
    return 48 + len(entry[1]) + len(entry[4])


def _make_ro_shards(
    memories: np.ndarray,
    timestamps: np.ndarray,
    shard_size: int,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    num_nodes = int(memories.shape[0])
    num_shards = (num_nodes + shard_size - 1) // shard_size
    smems: list[np.ndarray] = []
    stss: list[np.ndarray] = []
    for sid in range(num_shards):
        start = sid * shard_size
        end = min(num_nodes, start + shard_size)
        m = np.array(memories[start:end], dtype=np.float32, copy=True)
        m.setflags(write=False)
        t = np.array(timestamps[start:end], dtype=np.float64, copy=True)
        t.setflags(write=False)
        smems.append(m)
        stss.append(t)
    return tuple(smems), tuple(stss)


class PinnedView:
    """Immutable copy-on-write view snapshot owning memories, timestamps, and neighbor history.

    Supports O(1) incremental updates via ``with_appended_event()`` and targeted updates via
    ``with_deleted_positions()`` — never rebuilding O(|E|) neighbor lists or O(N) hashes.
    """

    def __init__(
        self,
        *,
        model_hash: str,
        config_hash: str,
        head_position: int,
        epoch: int,
        memories: np.ndarray | None = None,
        timestamps: np.ndarray | None = None,
        surviving_events_desc: tuple[tuple[int, str, float, int, int, bytes], ...] = (),
        tombstone_positions: frozenset[int] = frozenset(),
        num_nodes: int,
        shard_size: int,
        node_mem_tokens: dict[int, str] | None = None,
        edge_type_by_position: dict[int, str] | None = None,
        # Internal COW fast-path args
        _shard_mems: tuple[np.ndarray, ...] | None = None,
        _shard_ts: tuple[np.ndarray, ...] | None = None,
        _node_events_desc: tuple[tuple[tuple[int, str, float, int, bytes], ...], ...] | None = None,
        _event_bytes_total: int | None = None,
    ) -> None:
        self.model_hash = model_hash
        self.config_hash = config_hash
        self.head_position = int(head_position)
        self.epoch = int(epoch)
        self.num_nodes = int(num_nodes)
        self.shard_size = int(shard_size)
        self._edge_types: dict[int, str] = dict(edge_type_by_position) if edge_type_by_position else {}
        self._tombstones = tombstone_positions

        if _shard_mems is not None and _shard_ts is not None:
            self._shard_mems = _shard_mems
            self._shard_ts = _shard_ts
        else:
            assert memories is not None and timestamps is not None
            self._shard_mems, self._shard_ts = _make_ro_shards(memories, timestamps, shard_size)

        self._cached_memories: np.ndarray | None = None
        self._cached_timestamps: np.ndarray | None = None
        self._cached_mem_list: list[np.ndarray] | None = None
        self._cached_ts_list: list[float] | None = None
        self._cached_nbr_entries: dict[tuple[int, int, str], tuple[NeighborEntry, ...]] = {}

        if _node_events_desc is not None:
            self._node_events_desc = _node_events_desc
        else:
            by_node: list[list[tuple[int, str, float, int, bytes]]] = [[] for _ in range(self.num_nodes)]
            for pos, eid, ts, src, dst, feat_b in surviving_events_desc:
                by_node[src].append((pos, eid, ts, dst, feat_b))
                by_node[dst].append((pos, eid, ts, src, feat_b))
            self._node_events_desc = tuple(tuple(lst) for lst in by_node)

        if node_mem_tokens is not None:
            self._node_tokens = node_mem_tokens
        else:
            self._node_tokens = {
                n: canonical_node_mem_token(self._node_mem(n), self._node_ts(n))
                for n in range(self.num_nodes)
            }

        self._event_bytes_total = (
            _event_bytes_total
            if _event_bytes_total is not None
            else sum(_entry_mem_bytes(e) for lst in self._node_events_desc for e in lst)
        )
        self._state_bytes_total = sum(s.nbytes for s in self._shard_mems) + sum(s.nbytes for s in self._shard_ts)

        self._pin_lock = threading.Lock()
        self._refcount = 0

        # Exact logical RAM footprint (actual feature byte lengths, not hardcoded *64!)
        self.byte_size = (
            self._state_bytes_total
            + self._event_bytes_total
            + len(self._tombstones) * 16
            + len(self._node_tokens) * 32
        )

    def _node_mem(self, node_id: int) -> np.ndarray:
        sid = node_id // self.shard_size
        off = node_id - sid * self.shard_size
        return self._shard_mems[sid][off]

    def _node_ts(self, node_id: int) -> float:
        sid = node_id // self.shard_size
        off = node_id - sid * self.shard_size
        return float(self._shard_ts[sid][off])

    @property
    def _memories(self) -> np.ndarray:
        if self._cached_memories is None:
            arr = np.concatenate(self._shard_mems, axis=0)
            arr.setflags(write=False)
            self._cached_memories = arr
        return self._cached_memories

    @property
    def _timestamps(self) -> np.ndarray:
        if self._cached_timestamps is None:
            arr = np.concatenate(self._shard_ts, axis=0)
            arr.setflags(write=False)
            self._cached_timestamps = arr
        return self._cached_timestamps

    def _all_memories_list(self) -> list[np.ndarray]:
        if self._cached_mem_list is None:
            self._cached_mem_list = [self._node_mem(n) for n in range(self.num_nodes)]
        return self._cached_mem_list

    def _all_timestamps_list(self) -> list[float]:
        if self._cached_ts_list is None:
            self._cached_ts_list = [self._node_ts(n) for n in range(self.num_nodes)]
        return self._cached_ts_list

    def with_appended_event(
        self,
        *,
        position: int,
        event_id: str,
        timestamp: float,
        source: int,
        destination: int,
        feat_bytes: bytes,
        new_src_state: NodeState,
        new_dst_state: NodeState,
        edge_type: str = "all",
    ) -> PinnedView:
        """O(shard_size + 1) COW view update — copies only 1-2 dirty shards & hashes 2 nodes."""
        dirty_sids = {source // self.shard_size, destination // self.shard_size}
        shard_mems = list(self._shard_mems)
        shard_ts = list(self._shard_ts)
        for sid in dirty_sids:
            m = np.array(shard_mems[sid], dtype=np.float32, copy=True)
            t = np.array(shard_ts[sid], dtype=np.float64, copy=True)
            base = sid * self.shard_size
            if source // self.shard_size == sid:
                m[source - base] = new_src_state.memory
                t[source - base] = float(new_src_state.last_timestamp)
            if destination // self.shard_size == sid:
                m[destination - base] = new_dst_state.memory
                t[destination - base] = float(new_dst_state.last_timestamp)
            m.setflags(write=False)
            t.setflags(write=False)
            shard_mems[sid] = m
            shard_ts[sid] = t

        e_src = (int(position), str(event_id), float(timestamp), int(destination), feat_bytes)
        e_dst = (int(position), str(event_id), float(timestamp), int(source), feat_bytes)
        by_node = list(self._node_events_desc)
        by_node[source] = (e_src,) + by_node[source]
        by_node[destination] = (e_dst,) + by_node[destination]

        toks = dict(self._node_tokens)
        toks[source] = canonical_node_mem_token(new_src_state.memory, float(new_src_state.last_timestamp))
        toks[destination] = canonical_node_mem_token(new_dst_state.memory, float(new_dst_state.last_timestamp))

        et_map = self._edge_types
        if edge_type != "all" or self._edge_types:
            et_map = dict(self._edge_types)
            et_map[int(position)] = str(edge_type or "all")

        delta_b = _entry_mem_bytes(e_src) + _entry_mem_bytes(e_dst)
        return PinnedView(
            model_hash=self.model_hash,
            config_hash=self.config_hash,
            head_position=int(position),
            epoch=self.epoch,
            tombstone_positions=self._tombstones,
            num_nodes=self.num_nodes,
            shard_size=self.shard_size,
            node_mem_tokens=toks,
            edge_type_by_position=et_map,
            _shard_mems=tuple(shard_mems),
            _shard_ts=tuple(shard_ts),
            _node_events_desc=tuple(by_node),
            _event_bytes_total=self._event_bytes_total + delta_b,
        )

    def with_deleted_positions(
        self,
        *,
        head_position: int,
        new_epoch: int,
        deleted_positions: set[int],
        deleted_endpoints: set[int],
        repaired_memories: np.ndarray,
        repaired_timestamps: np.ndarray,
        tombstone_positions: frozenset[int],
    ) -> PinnedView:
        """COW view update touching only dirty shards, affected node tokens, and target endpoints."""
        shard_mems = list(self._shard_mems)
        shard_ts = list(self._shard_ts)
        toks = dict(self._node_tokens)
        for sid in range(len(shard_mems)):
            start = sid * self.shard_size
            end = min(self.num_nodes, start + self.shard_size)
            if (
                shard_mems[sid].tobytes() != np.ascontiguousarray(repaired_memories[start:end], dtype=np.float32).tobytes()
                or shard_ts[sid].tobytes() != np.ascontiguousarray(repaired_timestamps[start:end], dtype=np.float64).tobytes()
            ):
                m = np.array(repaired_memories[start:end], dtype=np.float32, copy=True)
                t = np.array(repaired_timestamps[start:end], dtype=np.float64, copy=True)
                m.setflags(write=False)
                t.setflags(write=False)
                shard_mems[sid] = m
                shard_ts[sid] = t
                for nid in range(start, end):
                    nt = canonical_node_mem_token(m[nid - start], float(t[nid - start]))
                    if toks.get(nid) != nt:
                        toks[nid] = nt

        by_node = list(self._node_events_desc)
        removed_bytes = 0
        for nid in deleted_endpoints:
            old_lst = by_node[nid]
            kept = tuple(e for e in old_lst if e[0] not in deleted_positions)
            if len(kept) != len(old_lst):
                removed_bytes += sum(_entry_mem_bytes(e) for e in old_lst if e[0] in deleted_positions)
                by_node[nid] = kept

        et_map = self._edge_types
        if et_map:
            et_map = {p: et for p, et in et_map.items() if p not in deleted_positions}

        return PinnedView(
            model_hash=self.model_hash,
            config_hash=self.config_hash,
            head_position=int(head_position),
            epoch=int(new_epoch),
            tombstone_positions=tombstone_positions,
            num_nodes=self.num_nodes,
            shard_size=self.shard_size,
            node_mem_tokens=toks,
            edge_type_by_position=et_map,
            _shard_mems=tuple(shard_mems),
            _shard_ts=tuple(shard_ts),
            _node_events_desc=tuple(by_node),
            _event_bytes_total=max(0, self._event_bytes_total - removed_bytes),
        )

    def acquire_pin(self) -> None:
        with self._pin_lock:
            self._refcount += 1

    def release_pin(self) -> None:
        with self._pin_lock:
            self._refcount = max(0, self._refcount - 1)

    @property
    def refcount(self) -> int:
        with self._pin_lock:
            return self._refcount

    def _raw_node_state(self, node_id: int) -> tuple[np.ndarray, float, str]:
        return self._node_mem(node_id), self._node_ts(node_id), self._node_tokens[node_id]

    def _raw_neighbors(self, key: NbrQueryKey) -> tuple[tuple[tuple[int, str, float, int, bytes], ...], str]:
        if key.k <= 0:
            return (), canonical_nbr_token(())
        out: list[tuple[int, str, float, int, bytes]] = []
        for entry in self._node_events_desc[key.node_id]:
            if entry[0] > key.cutoff:
                continue
            if key.edge_type != "all" and self._edge_types.get(entry[0], "all") != key.edge_type:
                continue
            out.append(entry)
            if len(out) >= key.k:
                break
        tup = tuple(out)
        return tup, canonical_nbr_token(tup, self._edge_types)

    def _neighbor_entry(self, entry: tuple[int, str, float, int, bytes]) -> NeighborEntry:
        pos, event_id, timestamp, node_id, features = entry
        return NeighborEntry(
            pos, event_id, timestamp, node_id, np.frombuffer(features, dtype=np.float32),
            self._edge_types.get(pos, "all"),
        )

    def neighbor_entries(self, node_id: int, k: int, *, edge_type: str = "all") -> list[NeighborEntry]:
        ck = (int(node_id), int(k), str(edge_type))
        cached = self._cached_nbr_entries.get(ck)
        if cached is not None:
            return list(cached)
        raw_tup, _ = self._raw_neighbors(NbrQueryKey(node_id, k, self.head_position, edge_type, ""))
        entries = tuple(self._neighbor_entry(entry) for entry in raw_tup)
        # Bounded per-view cache avoids repeated NeighborEntry allocation on hot queries
        if len(self._cached_nbr_entries) < 4096:
            self._cached_nbr_entries[ck] = entries
        return list(entries)

    def has_position(self, position: int) -> bool:
        for lst in self._node_events_desc:
            for e in lst:
                if e[0] == position:
                    return True
        return False


class ReadTrackingProxy:
    """Proxy wrapping PinnedView. Pure scorer NEVER touches the raw PinnedView."""

    def __init__(self, view: PinnedView, query_timestamp: float) -> None:
        self._view = view
        self._query_timestamp = float(query_timestamp)
        self._node_tokens: dict[int, str] = {}
        self._nbr_tokens: dict[NbrQueryKey, str] = {}
        self._absence_keys: set[NbrQueryKey] = set()

    @property
    def head_position(self) -> int:
        return self._view.head_position

    @property
    def epoch(self) -> int:
        return self._view.epoch

    def read_node(self, node_id: int) -> tuple[np.ndarray, float]:
        mem, ts, tok = self._view._raw_node_state(node_id)
        self._node_tokens[node_id] = tok
        return mem, ts

    def read_neighbors(self, key: NbrQueryKey) -> tuple[tuple[int, str, float, int, bytes], ...]:
        entries, tok = self._view._raw_neighbors(key)
        self._nbr_tokens[key] = tok
        if len(entries) == 0:
            self._absence_keys.add(key)
        return entries

    def read_neighbor_entries(self, key: NbrQueryKey) -> list[NeighborEntry]:
        return [self._view._neighbor_entry(entry) for entry in self.read_neighbors(key)]

    def finalize(self) -> ReadSet:
        return ReadSet(
            model_hash=self._view.model_hash,
            config_hash=self._view.config_hash,
            query_timestamp=self._query_timestamp,
            node_tokens=dict(self._node_tokens),
            nbr_tokens=dict(self._nbr_tokens),
            absence_keys=frozenset(self._absence_keys),
            pinned_epoch=self._view.epoch,
            pinned_head=self._view.head_position,
        )


def pure_score_with_proxy(
    proxy: ReadTrackingProxy,
    req: PredictionRequest,
    weights: dict[str, np.ndarray],
) -> tuple[float, ReadSet]:
    """Deterministic pure scorer taking ONLY ReadTrackingProxy (never raw view or SQLite)."""
    assert isinstance(proxy, ReadTrackingProxy), "Scorer must only receive ReadTrackingProxy!"
    src_mem, _ = proxy.read_node(req.source)
    dst_mem, _ = proxy.read_node(req.destination)
    cand_hash = canonical_candidate_list_hash(req.candidates)
    s_key = NbrQueryKey(req.source, req.k, proxy.head_position, req.edge_type, cand_hash)
    d_key = NbrQueryKey(req.destination, req.k, proxy.head_position, req.edge_type, cand_hash)
    s_nbrs = proxy.read_neighbors(s_key)
    d_nbrs = proxy.read_neighbors(d_key)

    dot = float(np.dot(src_mem, dst_mem))
    proj = float(np.dot(weights["w_score"], src_mem + dst_mem))
    nbr_term = 0.0
    for nbrs in (s_nbrs, d_nbrs):
        for rank, entry in enumerate(nbrs):
            _pos, _eid, ts, _nbr_id, feat_b = entry
            feat = np.frombuffer(feat_b, dtype=np.float32)
            dt = max(0.0, float(req.query_timestamp) - float(ts))
            recency = 1.0 / (1.0 + 0.1 * dt + 0.5 * rank)
            nbr_term += recency * float(np.dot(weights["w_nbr"], feat))
    raw = max(-30.0, min(30.0, dot + 0.5 * proj + 0.35 * nbr_term))
    score = float(1.0 / (1.0 + np.exp(-raw)))
    return score, proxy.finalize()


def _score_kernel_with_proxy(
    proxy: ReadTrackingProxy,
    req: PredictionRequest,
    kernel: TransitionKernel,
) -> tuple[float, ReadSet]:
    """Score any standard 1-hop TransitionKernel strictly via ReadTrackingProxy."""
    if isinstance(kernel, _WeightsToyKernel):
        return pure_score_with_proxy(proxy, req, kernel.weights)
    src_mem, src_ts = proxy.read_node(req.source)
    dst_mem, dst_ts = proxy.read_node(req.destination)
    cand_hash = canonical_candidate_list_hash(req.candidates)
    s_key = NbrQueryKey(req.source, req.k, proxy.head_position, req.edge_type, cand_hash)
    d_key = NbrQueryKey(req.destination, req.k, proxy.head_position, req.edge_type, cand_hash)
    s_nbrs = proxy.read_neighbor_entries(s_key)
    d_nbrs = proxy.read_neighbor_entries(d_key)
    score = kernel.score(
        NodeState(src_mem, src_ts),
        NodeState(dst_mem, dst_ts),
        s_nbrs,
        d_nbrs,
        float(req.query_timestamp),
    )
    return float(score), proxy.finalize()


def validate_read_set(active_view: PinnedView, read_set: ReadSet) -> tuple[bool, tuple[str, ...]]:
    """Validate every recorded model/config/memory/neighborhood/absence token against active_view."""
    causes: list[str] = []
    if active_view.model_hash != read_set.model_hash or active_view.config_hash != read_set.config_hash:
        causes.append("config")
        return False, tuple(causes)
    for nid, tok in read_set.node_tokens.items():
        if active_view._node_tokens.get(nid) != tok:
            causes.append("memory")
            break
    for key, tok in read_set.nbr_tokens.items():
        eff_key = (
            NbrQueryKey(key.node_id, key.k, active_view.head_position, key.edge_type, key.candidate_list_hash)
            if (key.cutoff == read_set.pinned_head and active_view.head_position != read_set.pinned_head)
            else key
        )
        _, active_tok = active_view._raw_neighbors(eff_key)
        if active_tok != tok:
            if key in read_set.absence_keys:
                causes.append("absence")
            else:
                causes.append("neighborhood")
            break
    return len(causes) == 0, tuple(causes)


def _validate_attn_against_view(
    active_view: PinnedView,
    read_set: AttnReadSet,
    req: PredictionRequest,
    *,
    attn_tau: float = 1.0,
) -> tuple[bool, tuple[str, ...]]:
    """Validate an AttnReadSet strictly against active_view (zero DB reads)."""
    causes: list[str] = []
    if active_view.model_hash != read_set.model_id:
        return False, ("config",)
    if read_set.config_hash and active_view.config_hash != read_set.config_hash:
        return False, ("config",)
    if read_set.query_feat_digest not in ("none", ""):
        return False, ("config",)
    if req.source not in read_set.node_tokens or req.destination not in read_set.node_tokens:
        causes.append("memory")
    else:
        for nid, tok in read_set.node_tokens.items():
            if active_view._node_tokens.get(nid) != tok:
                causes.append("memory")
                break
    # Check ordered neighborhoods (with edge_type & head-advancing cutoff)
    from erasure.tgn_attn import _sha_nbrs, _select_tau_neighbors
    if req.source not in read_set.nbr_tokens or req.destination not in read_set.nbr_tokens:
        causes.append("neighborhood")
    else:
        for nid, tok in read_set.nbr_tokens.items():
            active_entries = active_view.neighbor_entries(nid, req.k, edge_type=req.edge_type)
            if _sha_nbrs(active_entries) != tok:
                causes.append("absence" if len(active_entries) == 0 or tok == _sha_nbrs([]) else "neighborhood")
                break
    # Check attended neighbor memories (exact at attn_tau == 1.0)
    if read_set.nbr_mem_tokens:
        if attn_tau < 1.0 and (read_set.src_nbr_mem_weights or read_set.dst_nbr_mem_weights):
            checked_nids = _select_tau_neighbors(read_set.src_nbr_mem_weights, attn_tau) | _select_tau_neighbors(
                read_set.dst_nbr_mem_weights, attn_tau
            )
            items = [(k, read_set.nbr_mem_tokens[k]) for k in checked_nids if k in read_set.nbr_mem_tokens]
        else:
            items = list(read_set.nbr_mem_tokens.items())
        for knid, tok in items:
            if active_view._node_tokens.get(knid) != tok:
                causes.append("neighbor_memory")
                break
    return len(causes) == 0, tuple(causes)


# ----------------------------------------------------------------------
# Writer-preference ordered publication gate
# ----------------------------------------------------------------------


class OrderedPublicationGate:
    """Single ordered gate with writer-preference scheduling to prevent writer starvation."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._busy = False
        self._waiting_writers = 0
        self._writer_turns_consecutive = 0
        self._max_writer_streak = 8
        self._waiting_readers = 0
        self.output_queue: deque[tuple[str, Any]] = deque()
        self.max_writer_wait_ms = 0.0
        self.max_reader_wait_ms = 0.0
        self.max_hold_ms = 0.0

    def acquire(self, *, is_writer: bool) -> float:
        t0 = time.perf_counter()
        with self._cond:
            if is_writer:
                self._waiting_writers += 1
                try:
                    while self._busy or (
                        self._waiting_readers > 0 and self._writer_turns_consecutive >= self._max_writer_streak
                    ):
                        self._cond.wait()
                    self._busy = True
                    self._writer_turns_consecutive += 1
                finally:
                    self._waiting_writers -= 1
            else:
                self._waiting_readers += 1
                try:
                    while self._busy or (
                        self._waiting_writers > 0 and self._writer_turns_consecutive < self._max_writer_streak
                    ):
                        self._cond.wait()
                    self._busy = True
                    self._writer_turns_consecutive = 0
                finally:
                    self._waiting_readers -= 1
            wait_ms = (time.perf_counter() - t0) * 1000.0
            if is_writer:
                self.max_writer_wait_ms = max(self.max_writer_wait_ms, wait_ms)
            else:
                self.max_reader_wait_ms = max(self.max_reader_wait_ms, wait_ms)
            return wait_ms

    def release(self, hold_ms: float) -> None:
        with self._cond:
            self.max_hold_ms = max(self.max_hold_ms, hold_ms)
            self._busy = False
            self._cond.notify_all()


# ----------------------------------------------------------------------
# Unified ConcurrentErasureService backed by SQLiteStore
# ----------------------------------------------------------------------


class ConcurrentErasureService:
    """Unified concurrent serving engine implementing I1–I10 over single-store SQLiteStore."""

    def __init__(
        self,
        *,
        db_path: str | Path,
        weights: dict[str, np.ndarray] | None = None,
        kernel: TransitionKernel | None = None,
        model_hash: str,
        config_hash: str,
        num_nodes: int,
        memory_dim: int,
        shard_size: int,
        horizon_h: int,
        budget_b: int,
        top_k: int,
        policy: str = "per_read",
        storage_policy: str = "sparse_selective",
        checkpoint_interval: int = 20,
        anchor_rollover_chunk: int = 1000000,
        work_limit: int = 10000,
        retry_ttl_epochs: int = 10000,
        max_retries: int = 8,
        hook: Callable[[str, dict[str, Any]], None] | None = None,
        continuous_ingestion: bool = False,
        max_pinned_bytes: int | None = None,
        max_catchup_events: int = 32,
        attn_tau: float = 1.0,
        max_conn_epoch_entries: int = 4096,
    ) -> None:
        if policy not in SERVING_POLICIES:
            raise ValueError(f"Unknown serving policy: {policy}")
        if storage_policy in ("suffix_replay", "provenance_blocks", "provenance_blocks_noreuse"):
            raise ValueError(
                f"Policy {storage_policy!r} is currently supported only in serialized ErasureService; "
                "concurrent publication for neighborhood-dependent provenance blocks is a separate milestone."
            )
        if storage_policy not in DURABLE_POLICIES:
            raise ValueError(f"Unknown storage_policy: {storage_policy}")
        if kernel is None:
            if weights is None:
                raise ValueError("Provide either kernel= or weights=")
            kernel = _WeightsToyKernel(weights, model_id=model_hash)
        self.kernel: TransitionKernel = kernel
        self.weights = weights if weights is not None else getattr(kernel, "weights", None)
        self.db_path = Path(db_path)
        self.model_hash = model_hash
        self.config_hash = config_hash
        self.num_nodes = int(num_nodes)
        self.memory_dim = int(memory_dim)
        self.feature_dim = int(kernel.feature_dim)
        self.shard_size = int(shard_size)
        self.horizon_h = int(horizon_h)
        self.budget_b = int(budget_b)
        self.top_k = int(top_k)
        self.policy = policy
        self.storage_policy = storage_policy
        self.max_retries = max_retries
        self.hook = hook
        self.continuous_ingestion = continuous_ingestion
        self.max_pinned_bytes = max_pinned_bytes
        self.max_catchup_events = max_catchup_events
        self.attn_tau = float(attn_tau)
        self._max_conn_epoch_entries = int(max_conn_epoch_entries)

        self.store_config = ServiceConfig(
            model_id=str(kernel.model_id),
            policy=storage_policy,
            num_nodes=self.num_nodes,
            memory_dim=self.memory_dim,
            feature_dim=self.feature_dim,
            horizon_h=self.horizon_h,
            budget_b=self.budget_b,
            shard_size=self.shard_size,
            checkpoint_interval=int(checkpoint_interval),
            anchor_rollover_chunk=int(anchor_rollover_chunk),
            top_k=self.top_k,
            work_limit=int(work_limit),
            retry_ttl_epochs=int(retry_ttl_epochs),
        )
        self.store = SQLiteStore(self.db_path, check_same_thread=False)
        self.conn = self.store.conn
        self._writer_lock = threading.Lock()
        self._cas_anchor_limits: Counter[int] = Counter()
        self.gate = OrderedPublicationGate()

        self._degraded = False
        self._active_view: PinnedView | None = None
        self._retained_views: list[PinnedView] = []
        self._peak_pinned_bytes = 0
        self._conn_max_epoch: OrderedDict[str, int] = OrderedDict()
        self._evicted_conn_epoch_floor = 0
        self._conn_lock = threading.Lock()

        # Instrumentation counters
        self.hook_log: list[str] = []
        self.db_reads_during_score = 0
        self.total_retries = 0
        self.retry_avoided_count = 0
        self.rejection_counts: dict[str, int] = {
            "memory": 0,
            "neighborhood": 0,
            "neighbor_memory": 0,
            "absence": 0,
            "config": 0,
        }
        self.stale_releases_detected = 0
        self.backpressure_rejections = 0
        self.catchup_restarts = 0
        self.catchup_events_applied = 0
        self.cas_conflicts = 0
        self.late_commit_older_anchor = 0

    def _emit_hook(self, name: str, **info: Any) -> None:
        self.hook_log.append(name)
        if self.hook is not None:
            self.hook(name, info)

    def _mark_degraded(self) -> None:
        self._degraded = True

    def _assert_not_degraded(self) -> None:
        if self._degraded:
            raise RecoveryError("Service is degraded after a post-commit install failure; call recover() first")

    @contextmanager
    def _installing_committed_view(self) -> Iterator[None]:
        try:
            yield
        except BaseException:
            self._degraded = True
            raise

    def _normalize_raw_events(
        self,
        raw_events: list[tuple],
    ) -> tuple[list[Event], dict[int, str]]:
        events: list[Event] = []
        et_map: dict[int, str] = {}
        for item in sorted(raw_events, key=lambda x: int(x[0])):
            p, eid, t, u, v, f = item[:6]
            et = str((item[6] if len(item) > 6 else None) or "all")
            ev = Event(
                position=int(p),
                event_id=str(eid),
                timestamp=float(t),
                source=int(u),
                destination=int(v),
                features=np.ascontiguousarray(f, dtype=np.float32).reshape(-1),
                is_post_deploy=(int(p) > 0),
                edge_type=et,
            )
            previous = events[-1] if events else None
            validate_append_event(
                ev, previous.timestamp if previous else None, previous.event_id if previous else None,
                num_nodes=self.num_nodes,
            )
            events.append(ev)
            if et != "all":
                et_map[ev.position] = et
        return events, et_map

    def _load_all_events_as_view_inputs(
        self,
    ) -> tuple[tuple[tuple[int, str, float, int, int, bytes], ...], dict[int, str]]:
        rows = self.conn.execute("SELECT * FROM events ORDER BY position DESC").fetchall()
        desc: list[tuple[int, str, float, int, int, bytes]] = []
        et_map: dict[int, str] = {}
        keys = rows[0].keys() if rows else ()
        has_et = "edge_type" in keys
        for r in rows:
            pos = int(r["position"])
            desc.append((
                pos,
                str(r["event_id"]),
                float(r["timestamp"]),
                int(r["source"]),
                int(r["destination"]),
                bytes(r["feature_blob"]),
            ))
            if has_et and r["edge_type"] is not None and str(r["edge_type"]) != "all":
                et_map[pos] = str(r["edge_type"])
        return tuple(desc), et_map

    def initialize_fixed_head(
        self,
        raw_events: list[tuple],
        *,
        anchor_cut: int = 0,
    ) -> PinnedView:
        """Initialize the unified SQLiteStore with events and build initial view e0."""
        events, et_map = self._normalize_raw_events(raw_events)
        head_pos = max((e.position for e in events if e.is_post_deploy), default=0)
        if anchor_cut > head_pos:
            raise ValueError("Anchor cut cannot exceed the admitted head")
        init_mem = np.zeros((self.num_nodes, self.memory_dim), dtype=np.float32)
        init_ts = np.zeros((self.num_nodes,), dtype=np.float64)
        anchor_events = [e for e in events if e.position <= anchor_cut]
        tail_events = [e for e in events if e.position > anchor_cut]
        a_mem, a_ts, _ = replay_events_in_memory(self.kernel, init_mem, init_ts, anchor_events)
        h_mem, h_ts, _ = replay_events_in_memory(self.kernel, a_mem, a_ts, tail_events)
        last_ev = events[-1] if events else None

        with self.store.write_transaction(on_uncertain_commit=self._mark_degraded):
            for ev in events:
                self.store.insert_event(ev)
                if self.storage_policy == "dense_journal" and ev.position > anchor_cut:
                    # Record exact pre/post journal entries for tail events
                    pass
            if self.storage_policy == "dense_journal" and tail_events:
                cur_m = np.array(a_mem, dtype=np.float32, copy=True)
                cur_t = np.array(a_ts, dtype=np.float64, copy=True)
                for ev in tail_events:
                    ps = NodeState(cur_m[ev.source].copy(), float(cur_t[ev.source]))
                    pd = NodeState(cur_m[ev.destination].copy(), float(cur_t[ev.destination]))
                    ns, nd = self.kernel.transition(ev, ps, pd)
                    self.store.upsert_journal_entry(
                        ev, ps, pd, ns, nd, 0, index_enabled=self.store_config.journal_index_enabled
                    )
                    cur_m[ev.source] = ns.memory
                    cur_t[ev.source] = ns.last_timestamp
                    cur_m[ev.destination] = nd.memory
                    cur_t[ev.destination] = nd.last_timestamp

            anchor_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                cut=anchor_cut, epoch=0, kind="anchor",
                memories=a_mem, timestamps=a_ts, config=self.store_config,
            )
            reuse = self.store.get_manifest_fragment_map(anchor_mid) if head_pos == anchor_cut else None
            head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                cut=head_pos, epoch=0, kind="head",
                memories=h_mem, timestamps=h_ts, config=self.store_config,
                reuse_fragment_map=reuse,
            )
            jmin = self.store.get_journal_min_pos() if self.storage_policy == "dense_journal" else None
            self.conn.execute(
                """
                INSERT INTO service_state (
                    id, active_epoch, head_position, next_position,
                    last_timestamp, last_event_id,
                    anchor_cut, anchor_manifest_id, head_manifest_id,
                    model_id, config_hash, policy, horizon_h, budget_b,
                    shard_size, num_nodes, memory_dim, codec_version,
                    replay_on_restart, retry_ttl_epochs, journal_min_cut,
                    feature_dim, checkpoint_interval, anchor_rollover_chunk,
                    top_k, work_limit, journal_index_enabled
                ) VALUES (1, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    head_pos,
                    head_pos + 1,
                    float(last_ev.timestamp) if last_ev else None,
                    last_ev.event_id if last_ev else None,
                    anchor_cut,
                    anchor_mid,
                    head_mid,
                    self.store_config.model_id,
                    self.store_config.config_hash(),
                    self.store_config.policy,
                    self.store_config.horizon_h,
                    self.store_config.budget_b,
                    self.store_config.shard_size,
                    self.store_config.num_nodes,
                    self.store_config.memory_dim,
                    self.store_config.codec_version,
                    self.store_config.retry_ttl_epochs,
                    jmin,
                    self.store_config.feature_dim,
                    self.store_config.checkpoint_interval,
                    self.store_config.anchor_rollover_chunk,
                    self.store_config.top_k,
                    self.store_config.work_limit,
                    1 if self.store_config.journal_index_enabled else 0,
                ),
            )
            within, _ = self.store.enforce_budget(
                budget_b=self.budget_b,
                anchor_manifest_id=anchor_mid,
                protect_head_id=head_mid,
                current_epoch=0,
                eviction_strategy="value" if self.storage_policy == "sparse_selective_value" else "fifo",
            )
            if not within:
                self.conn.execute("UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1")
                self.store.delete_manifest(head_mid)
                self.store.gc_orphan_fragments()
                if not self.store.measure_budget(self.budget_b).within_budget:
                    raise BudgetInfeasibleError(f"Budget B={self.budget_b} cannot fit anchor + service_state")
            self.store.store_model_blob(
                f"__conc_meta__:{self.store_config.model_id}",
                b"",
                {"model_hash": self.model_hash, "config_hash": self.config_hash},
            )

        desc = tuple(
            (e.position, e.event_id, e.timestamp, e.source, e.destination, e.feature_bytes())
            for e in reversed(events)
        )
        view = PinnedView(
            model_hash=self.model_hash,
            config_hash=self.config_hash,
            head_position=head_pos,
            epoch=0,
            memories=h_mem,
            timestamps=h_ts,
            surviving_events_desc=desc,
            tombstone_positions=frozenset(),
            num_nodes=self.num_nodes,
            shard_size=self.shard_size,
            edge_type_by_position=et_map,
        )
        self._active_view = view
        self._retained_views = [view]
        self._degraded = False
        return view

    def recover(self) -> PinnedView:
        """Recover the active durable view strictly from SQLiteStore."""
        with self._writer_lock:
            self._mark_degraded()
            st = self.store.get_service_state()
            self.store.verify_compatibility(self.store_config)
            if st.anchor_cut > st.head_position:
                raise RecoveryError("Anchor cut exceeds the durable head")
            tag = self.store.load_model_blob(f"__conc_meta__:{self.store_config.model_id}")
            if tag is not None:
                _, meta_d = tag
                if meta_d.get("model_hash") != self.model_hash or meta_d.get("config_hash") != self.config_hash:
                    raise RuntimeError("Model/config hash mismatch on recovery")
            self._emit_hook("during_recovery", epoch=st.active_epoch, head=st.head_position)

            loaded = False
            h_mem: np.ndarray | None = None
            h_ts: np.ndarray | None = None
            if not st.replay_on_restart and st.head_manifest_id is not None:
                try:
                    hm_row = self.conn.execute(
                        "SELECT cut, epoch, valid FROM manifests WHERE manifest_id = ?",
                        (st.head_manifest_id,),
                    ).fetchone()
                    if (
                        hm_row is not None
                        and int(hm_row["valid"]) == 1
                        and int(hm_row["cut"]) == st.head_position
                        and int(hm_row["epoch"]) == st.active_epoch
                    ):
                        h_mem, h_ts, _ = self.store.load_manifest_state(st.head_manifest_id, self.store_config)
                        loaded = True
                except RecoveryError:
                    loaded = False

            if not loaded:
                if st.anchor_manifest_id is None:
                    raise RecoveryError("Missing anchor manifest on recovery")
                best_id = st.anchor_manifest_id
                best_cut = st.anchor_cut
                for m in self.store.list_valid_manifests(kind="checkpoint"):
                    if st.anchor_cut < m.cut <= st.head_position and m.cut >= best_cut:
                        best_id, best_cut = m.manifest_id, m.cut
                try:
                    base_m, base_t, _ = self.store.load_manifest_state(best_id, self.store_config)
                except RecoveryError:
                    if best_id == st.anchor_manifest_id:
                        raise
                    best_cut = st.anchor_cut
                    base_m, base_t, _ = self.store.load_manifest_state(st.anchor_manifest_id, self.store_config)
                tail = self.store.read_range(best_cut + 1, st.head_position)
                h_mem, h_ts, _ = replay_events_in_memory(self.kernel, base_m, base_t, tail)

            assert h_mem is not None and h_ts is not None
            desc, et_map = self._load_all_events_as_view_inputs()
            tombs = self.store.tombstone_positions()
            view = PinnedView(
                model_hash=self.model_hash,
                config_hash=self.config_hash,
                head_position=st.head_position,
                epoch=st.active_epoch,
                memories=h_mem,
                timestamps=h_ts,
                surviving_events_desc=desc,
                tombstone_positions=tombs,
                num_nodes=self.num_nodes,
                shard_size=self.shard_size,
                edge_type_by_position=et_map,
            )
            self.gate.acquire(is_writer=True)
            t_hold = time.perf_counter()
            try:
                with self._conn_lock:
                    self._active_view = view
                    self._retained_views.append(view)
                    self._track_pinned_bytes()
                    self._degraded = False
            finally:
                self.gate.release((time.perf_counter() - t_hold) * 1000.0)
            self._prune_unpinned_views()
            return view

    def anchor_manifest_digest(self) -> str:
        """Deterministic content digest of the current anchor manifest's fragment IDs."""
        st = self.store.get_service_state()
        assert st.anchor_manifest_id is not None
        fmap = self.store.get_manifest_fragment_map(st.anchor_manifest_id)
        rows = self.conn.execute(
            """
            SELECT mf.shard_id, f.content_hash
            FROM manifest_fragments mf
            JOIN fragments f ON mf.fragment_id = f.fragment_id
            WHERE mf.manifest_id = ?
            ORDER BY mf.shard_id ASC
            """,
            (st.anchor_manifest_id,),
        ).fetchall()
        raw = json.dumps([(int(r[0]), str(r[1])) for r in rows], separators=(",", ":")).encode("utf-8")
        return _sha256_hex(raw) if fmap else ""

    def logical_repair_bytes(self) -> int:
        """Committed logical repair bytes B (excludes payload-free tombstones & common events)."""
        return self.store.measure_budget(self.budget_b, include_common_bytes=False).total_repair_bytes

    def tombstone_bytes(self) -> int:
        return self.store.tombstone_count() * 16

    def _track_pinned_bytes(self) -> None:
        live = sum(v.byte_size for v in self._retained_views if v.refcount > 0 or v is self._active_view)
        self._peak_pinned_bytes = max(self._peak_pinned_bytes, live)

    def _pin_active(self) -> PinnedView | None:
        with self._conn_lock:
            v = self._active_view
            assert v is not None
            if self.max_pinned_bytes is not None:
                live = sum(rv.byte_size for rv in self._retained_views if rv.refcount > 0 or rv is v)
                if live > self.max_pinned_bytes:
                    self.backpressure_rejections += 1
                    return None
            v.acquire_pin()
            self._track_pinned_bytes()
            return v

    def _prune_unpinned_views(self) -> None:
        with self._conn_lock:
            self._retained_views = [
                v for v in self._retained_views if v is self._active_view or v.refcount > 0
            ]

    def _record_conn_epoch(self, conn_id: str, epoch: int) -> int:
        """Bounded LRU tracking per-connection monotonic live epoch floor."""
        with self._conn_lock:
            prev = self._conn_max_epoch.get(conn_id, self._evicted_conn_epoch_floor)
            if epoch < prev:
                raise RuntimeError(
                    f"Session live-epoch monotonicity violated on {conn_id}: {epoch} < {prev}"
                )
            self._conn_max_epoch[conn_id] = int(epoch)
            self._conn_max_epoch.move_to_end(conn_id)
            while len(self._conn_max_epoch) > self._max_conn_epoch_entries:
                _, evicted_ep = self._conn_max_epoch.popitem(last=False)
                self._evicted_conn_epoch_floor = max(self._evicted_conn_epoch_floor, int(evicted_ep))
            return int(epoch)

    def _score_view(
        self,
        view: PinnedView,
        req: PredictionRequest,
    ) -> tuple[float, ReadSet | AttnReadSet, int]:
        if hasattr(self.kernel, "score_with_attn"):
            all_mems = view._all_memories_list()
            all_ts = view._all_timestamps_list()
            nbrs = {
                req.source: view.neighbor_entries(req.source, req.k, edge_type=req.edge_type),
                req.destination: view.neighbor_entries(req.destination, req.k, edge_type=req.edge_type),
            }
            sc, _, _, rs = self.kernel.score_with_attn(
                src_id=req.source,
                dst_id=req.destination,
                all_memories=all_mems,
                all_timestamps=all_ts,
                all_neighbors=nbrs,
                query_timestamp=float(req.query_timestamp),
                head_position=view.head_position,
                epoch=view.epoch,
                top_k=req.k,
                config_hash=view.config_hash,
            )
            return float(sc), rs, len(rs.node_tokens) + len(rs.nbr_tokens) + len(rs.nbr_mem_tokens)
        proxy = ReadTrackingProxy(view, req.query_timestamp)
        sc, rs_std = _score_kernel_with_proxy(proxy, req, self.kernel)
        return float(sc), rs_std, len(rs_std.node_tokens) + len(rs_std.nbr_tokens)

    def _validate_view_read_set(
        self,
        active: PinnedView,
        rset: ReadSet | AttnReadSet,
        req: PredictionRequest,
    ) -> tuple[bool, tuple[str, ...]]:
        if isinstance(rset, AttnReadSet):
            return _validate_attn_against_view(active, rset, req, attn_tau=self.attn_tau)
        return validate_read_set(active, rset)

    # ------------------------------------------------------------------
    # Prediction path (lock-free w.r.t. writer, zero raw SQLite reads!)
    # ------------------------------------------------------------------

    def predict(self, req: PredictionRequest) -> PredictionResponse:
        if self.policy == "serialized":
            with self._writer_lock:
                if self._degraded:
                    return PredictionResponse(req.request_id, req.connection_id, "degraded", None, None, None, 0)
                view = self._pin_active()
                if view is None:
                    return PredictionResponse(req.request_id, req.connection_id, "backpressure", None, None, None, 0)
                try:
                    score, _rs, rs_size = self._score_view(view, req)
                    self._record_conn_epoch(req.connection_id, view.epoch)
                    self.gate.output_queue.append((req.request_id, (view.head_position, view.epoch, score)))
                    return PredictionResponse(
                        req.request_id, req.connection_id, "ok", score, view.head_position, view.epoch, 0,
                        read_set_size=rs_size,
                    )
                finally:
                    view.release_pin()

        retries = 0
        all_causes: list[str] = []
        total_wait_ms = 0.0
        total_hold_ms = 0.0

        for attempt in range(self.max_retries + 1):
            if self._degraded:
                return PredictionResponse(
                    req.request_id, req.connection_id, "degraded", None, None, None, retries,
                    rejection_causes=tuple(all_causes), gate_wait_ms=total_wait_ms, gate_hold_ms=total_hold_ms,
                )

            view = self._pin_active()
            if view is None:
                return PredictionResponse(
                    req.request_id, req.connection_id, "backpressure", None, None, None, retries,
                    rejection_causes=tuple(all_causes), gate_wait_ms=total_wait_ms, gate_hold_ms=total_hold_ms,
                )
            try:
                score, rset, rs_size = self._score_view(view, req)
                self._emit_hook("after_read_before_validate", req_id=req.request_id, pinned_epoch=view.epoch, attempt=attempt)

                wait_ms = self.gate.acquire(is_writer=False)
                total_wait_ms += wait_ms
                t_hold = time.perf_counter()
                try:
                    if self._degraded:
                        return PredictionResponse(
                            req.request_id, req.connection_id, "degraded", None, None, None, retries,
                            rejection_causes=tuple(all_causes), gate_wait_ms=total_wait_ms,
                            gate_hold_ms=total_hold_ms + (time.perf_counter() - t_hold) * 1000.0,
                        )
                    active = self._active_view
                    assert active is not None
                    global_changed = (active.head_position, active.epoch) != (view.head_position, view.epoch)

                    if self.policy == "unsafe_no_val":
                        self._record_conn_epoch(req.connection_id, active.epoch)
                        self.gate.output_queue.append((req.request_id, (active.head_position, active.epoch, score)))
                        hold_ms = (time.perf_counter() - t_hold) * 1000.0
                        total_hold_ms += hold_ms
                        return PredictionResponse(
                            req.request_id, req.connection_id, "ok", score, active.head_position, active.epoch, retries,
                            read_set_size=rs_size, gate_wait_ms=total_wait_ms, gate_hold_ms=total_hold_ms,
                        )

                    if self.policy == "global_gen":
                        ok = not global_changed
                        causes = tuple(
                            name for name, previous, current in (
                                ("epoch", view.epoch, active.epoch),
                                ("head", view.head_position, active.head_position),
                            ) if previous != current
                        )
                    else:
                        ok, causes = self._validate_view_read_set(active, rset, req)

                    if ok:
                        if global_changed and self.policy == "per_read":
                            self.retry_avoided_count += 1
                        self._record_conn_epoch(req.connection_id, active.epoch)
                        self.gate.output_queue.append((req.request_id, (active.head_position, active.epoch, score)))
                        hold_ms = (time.perf_counter() - t_hold) * 1000.0
                        total_hold_ms += hold_ms
                        return PredictionResponse(
                            req.request_id, req.connection_id, "ok", score, active.head_position, active.epoch, retries,
                            rejection_causes=tuple(all_causes),
                            global_would_have_retried=global_changed,
                            read_set_size=rs_size,
                            gate_wait_ms=total_wait_ms,
                            gate_hold_ms=total_hold_ms,
                        )

                    all_causes.extend(causes)
                    for c in causes:
                        if c in self.rejection_counts:
                            self.rejection_counts[c] += 1
                    retries += 1
                    self.total_retries += 1
                    hold_ms = (time.perf_counter() - t_hold) * 1000.0
                    total_hold_ms += hold_ms
                finally:
                    self.gate.release((time.perf_counter() - t_hold) * 1000.0)
            finally:
                view.release_pin()
                self._prune_unpinned_views()

        return PredictionResponse(
            req.request_id, req.connection_id, "retry_exhausted", None, None, None, retries,
            rejection_causes=tuple(all_causes), gate_wait_ms=total_wait_ms, gate_hold_ms=total_hold_ms,
        )

    # ------------------------------------------------------------------
    # Unified repair planner helper (all 5 durable policies)
    # ------------------------------------------------------------------

    def _plan_repair(
        self,
        *,
        target_positions: set[int],
        head_position: int,
        anchor_cut: int,
        anchor_manifest_id: int,
        old_head_manifest_id: int | None,
        journal_min_cut: int | None,
        base_memories: np.ndarray | None,
        base_timestamps: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, int], list[JournalUpdate], str | None]:
        if self.storage_policy == "periodic_replay":
            m, t, r, met = plan_full_replay(
                self.store, self.kernel, self.store_config,
                target_positions=target_positions, head_position=head_position,
                anchor_cut=anchor_cut, anchor_manifest_id=anchor_manifest_id,
                reuse_unchanged_shards=False,
            )
            return m, t, r, [], met.fallback_reason
        if self.storage_policy == "sparse_replay":
            m, t, r, met = plan_full_replay(
                self.store, self.kernel, self.store_config,
                target_positions=target_positions, head_position=head_position,
                anchor_cut=anchor_cut, anchor_manifest_id=anchor_manifest_id,
                reuse_unchanged_shards=True, old_head_manifest_id=old_head_manifest_id,
            )
            return m, t, r, [], met.fallback_reason
        if self.storage_policy in ("sparse_selective", "sparse_selective_value"):
            m, t, r, met = plan_selective_repair(
                self.store, self.kernel, self.store_config,
                target_positions=target_positions, head_position=head_position,
                anchor_cut=anchor_cut, anchor_manifest_id=anchor_manifest_id,
                old_head_manifest_id=old_head_manifest_id,
                base_memories=base_memories, base_timestamps=base_timestamps,
            )
            return m, t, r, [], met.fallback_reason
        if self.storage_policy == "dense_journal":
            m, t, r, ju, met = plan_dense_journal_repair(
                self.store, self.kernel, self.store_config,
                target_positions=target_positions, head_position=head_position,
                anchor_cut=anchor_cut, anchor_manifest_id=anchor_manifest_id,
                old_head_manifest_id=old_head_manifest_id,
                journal_min_cut=journal_min_cut,
            )
            return m, t, r, ju, met.fallback_reason
        raise ValueError(f"Unsupported storage_policy: {self.storage_policy}")

    def _evict_receipts_for_budget(self, *, keep_request_id: str, current_epoch: int) -> None:
        del current_epoch
        self.store.evict_oldest_receipts_for_budget(self.budget_b, keep_request_id=keep_request_id)

    def _replay_deletion_receipt(
        self, request_id: str, positions: list[int], target_canon: str, epoch: int, head: int,
    ) -> DeletionOutcome | None:
        row = self.conn.execute(
            "SELECT target_positions_json, epoch FROM deletion_receipts WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        if row is None:
            return None
        if row["target_positions_json"] != target_canon:
            return DeletionOutcome(request_id, "conflict-same-id-different-target", tuple(positions), epoch, head)
        return DeletionOutcome(request_id, "already-committed-same-id", tuple(positions), int(row["epoch"]), head)

    def _write_receipt_compat(
        self,
        *,
        request_id: str,
        target_canon: str,
        pos_list: list[int],
        event_ids: list[str],
        epoch: int,
        head_position: int,
        fallback_reason: str | None = None,
    ) -> int:
        # Store exact canonical target_positions_json so receipt lookup matches cleanly
        fp = fingerprint_targets(event_ids)
        eids_json = json.dumps(event_ids, separators=(",", ":"))
        blen = receipt_logical_bytes(request_id, fp, target_canon, eids_json, "committed", fallback_reason)
        expires = epoch + self.store_config.retry_ttl_epochs
        self.conn.execute(
            """
            INSERT OR REPLACE INTO deletion_receipts
                (request_id, target_fingerprint, target_positions_json, target_event_ids_json,
                 status, epoch, head_position, fallback_reason, created_at_epoch, expires_at_epoch, byte_length)
            VALUES (?, ?, ?, ?, 'committed', ?, ?, ?, ?, ?, ?)
            """,
            (request_id, fp, target_canon, eids_json, epoch, head_position, fallback_reason, epoch, expires, blen),
        )
        return blen

    # ------------------------------------------------------------------
    # Writer path (split commit outside gate + short gate install)
    # ------------------------------------------------------------------

    def delete(
        self,
        request_id: str,
        positions: list[int] | int,
        *,
        evict_receipts_over_budget: bool = True,
        raise_on_install: bool = False,
    ) -> DeletionOutcome:
        self._assert_not_degraded()
        pos_list = sorted(set([positions] if isinstance(positions, int) else [int(p) for p in positions]))
        if not pos_list:
            return DeletionOutcome(request_id, "invalid", (), 0, 0)
        target_canon = json.dumps(pos_list, separators=(",", ":"))

        with self._writer_lock:
            self._assert_not_degraded()
            st = self.store.get_service_state()
            head_pos = st.head_position
            cur_epoch = st.active_epoch

            replayed = self._replay_deletion_receipt(request_id, pos_list, target_canon, cur_epoch, head_pos)
            if replayed is not None:
                return replayed

            # 2. Tombstone source-of-truth lookup (survives receipt eviction!)
            existing_tombs: dict[int, int] = {}
            for p in pos_list:
                tep = self.store.get_tombstone_epoch(p)
                if tep is not None:
                    existing_tombs[p] = tep
            if len(existing_tombs) == len(pos_list):
                return DeletionOutcome(
                    request_id, "already-deleted-different-id", tuple(pos_list),
                    max(existing_tombs.values()), head_pos,
                )

            # 3. Window eligibility & nonexistent-gap check
            live_positions: list[int] = []
            live_events: list[Event] = []
            for p in pos_list:
                if p in existing_tombs:
                    continue  # preserve original deletion_epoch for already-tombstoned entries
                if not (max(st.anchor_cut, head_pos - self.horizon_h, 0) < p <= head_pos):
                    return DeletionOutcome(request_id, "out-of-window", tuple(pos_list), cur_epoch, head_pos)
                ev = self.store.get_event_by_position(p)
                if ev is None:
                    return DeletionOutcome(request_id, "not-found", tuple(pos_list), cur_epoch, head_pos)
                live_positions.append(p)
                live_events.append(ev)

            assert st.anchor_manifest_id is not None
            live_set = set(live_positions)
            earliest_pos = min(live_positions)
            deleted_endpoints = {e.source for e in live_events} | {e.destination for e in live_events}
            live_eids = sorted(e.event_id for e in live_events)

            base_mem = self._active_view._memories if self._active_view is not None else None
            base_ts = self._active_view._timestamps if self._active_view is not None else None
            cand_mem, cand_ts, reuse_map, journal_updates, fb_reason = self._plan_repair(
                target_positions=live_set,
                head_position=head_pos,
                anchor_cut=st.anchor_cut,
                anchor_manifest_id=st.anchor_manifest_id,
                old_head_manifest_id=st.head_manifest_id,
                journal_min_cut=st.journal_min_cut,
                base_memories=base_mem,
                base_timestamps=base_ts,
            )

            new_epoch = cur_epoch + 1
            self._emit_hook("before_commit", req_id=request_id, epoch=new_epoch)
            new_head_mid: int | None = None

            with self.store.write_transaction(on_uncertain_commit=self._mark_degraded):
                self.store.delete_event_rows(live_positions)
                # Preserve original deletion_epoch on already-tombstoned positions (INSERT OR IGNORE)
                for p in live_positions:
                    self.store.write_tombstone(p, new_epoch)

                if self.storage_policy == "dense_journal":
                    self.store.delete_journal_positions(live_positions)
                    if fb_reason is not None:
                        self.store.prune_journal_from(earliest_pos)
                    else:
                        for ju in journal_updates:
                            self.store.upsert_journal_entry(
                                ju.event, ju.pre_src, ju.pre_dst, ju.post_src, ju.post_dst,
                                new_epoch, index_enabled=self.store_config.journal_index_enabled,
                            )

                self.conn.execute("UPDATE service_state SET head_manifest_id = NULL WHERE id = 1")
                new_head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                    cut=head_pos, epoch=new_epoch, kind="head",
                    memories=cand_mem, timestamps=cand_ts, config=self.store_config,
                    reuse_fragment_map=reuse_map,
                )
                # Ensure new_head_mid is never accidentally retired by cut >= earliest_pos
                self.conn.execute(
                    "DELETE FROM manifests WHERE kind != 'anchor' AND cut >= ? AND manifest_id != ?",
                    (earliest_pos, new_head_mid),
                )
                self.store.gc_orphan_fragments()

                self._emit_hook("during_receipt_write", req_id=request_id, epoch=new_epoch)
                self._write_receipt_compat(
                    request_id=request_id,
                    target_canon=target_canon,
                    pos_list=pos_list,
                    event_ids=live_eids,
                    epoch=new_epoch,
                    head_position=head_pos,
                    fallback_reason=fb_reason,
                )
                new_jmin = self.store.get_journal_min_pos() if self.storage_policy == "dense_journal" else None
                self.conn.execute(
                    "UPDATE service_state SET active_epoch = ?, head_manifest_id = ?, replay_on_restart = 0, journal_min_cut = ? WHERE id = 1",
                    (new_epoch, new_head_mid, new_jmin),
                )

                eviction_strategy = "value" if self.storage_policy == "sparse_selective_value" else "fifo"
                within, _ = self.store.enforce_budget(
                    budget_b=self.budget_b,
                    anchor_manifest_id=st.anchor_manifest_id,
                    protect_head_id=new_head_mid,
                    current_epoch=new_epoch,
                    eviction_strategy=eviction_strategy,
                )
                if not within and evict_receipts_over_budget:
                    self._evict_receipts_for_budget(keep_request_id=request_id, current_epoch=new_epoch)
                    within = self.store.measure_budget(self.budget_b, include_common_bytes=False).within_budget
                if not within and new_head_mid is not None:
                    self.conn.execute("UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1")
                    self.store.delete_manifest(new_head_mid)
                    self.store.gc_orphan_fragments()
                    new_head_mid = None
                if evict_receipts_over_budget and not self.store.measure_budget(self.budget_b, include_common_bytes=False).within_budget:
                    self._evict_receipts_for_budget(keep_request_id=request_id, current_epoch=new_epoch)

                post_b = self.store.measure_budget(self.budget_b, include_common_bytes=False)
                if not post_b.within_budget:
                    raise BudgetInfeasibleError(
                        f"Delete commit exceeds hard budget B={self.budget_b} ({post_b.total_repair_bytes} bytes needed)"
                    )
                self._emit_hook("before_sql_commit", req_id=request_id, epoch=new_epoch)

            with self._installing_committed_view():
                self._emit_hook("after_commit_before_install", req_id=request_id, epoch=new_epoch)

                all_tombs = self.store.tombstone_positions()
                assert self._active_view is not None
                new_view = self._active_view.with_deleted_positions(
                    head_position=head_pos,
                    new_epoch=new_epoch,
                    deleted_positions=live_set,
                    deleted_endpoints=deleted_endpoints,
                    repaired_memories=cand_mem,
                    repaired_timestamps=cand_ts,
                    tombstone_positions=all_tombs,
                )

                wait_ms = 0.0 if self.policy == "serialized" else self.gate.acquire(is_writer=True)
                t_hold = time.perf_counter()
                try:
                    if raise_on_install:
                        raise RuntimeError("Injected install failure after commit — failing closed")
                    with self._conn_lock:
                        self._active_view = new_view
                        self._retained_views.append(new_view)
                        self._track_pinned_bytes()
                    self._emit_hook("after_install_before_ack_enqueue", req_id=request_id, epoch=new_epoch)
                    self.gate.output_queue.append((request_id, ("ack", new_epoch, head_pos)))
                    hold_ms = (time.perf_counter() - t_hold) * 1000.0
                finally:
                    if self.policy != "serialized":
                        self.gate.release((time.perf_counter() - t_hold) * 1000.0)

            self._emit_hook("after_ack_enqueue_before_send", req_id=request_id, epoch=new_epoch)
            self._prune_unpinned_views()
            self._gc_unreferenced_unlocked()
            return DeletionOutcome(
                request_id, "committed", tuple(pos_list), new_epoch, head_pos,
                gate_wait_ms=wait_ms, gate_hold_ms=hold_ms,
            )

    # ------------------------------------------------------------------
    # Continuous ingestion append (advances W only, enforces order & B!)
    # ------------------------------------------------------------------

    def append(
        self,
        *,
        event_id: str,
        timestamp: float,
        source: int,
        destination: int,
        features: np.ndarray,
        edge_type: str = "all",
    ) -> int:
        if not self.continuous_ingestion:
            raise RuntimeError("append() requires continuous_ingestion=True")
        self._assert_not_degraded()

        with self._writer_lock:
            self._assert_not_degraded()
            st = self.store.get_service_state()
            new_pos = st.next_position
            feat_arr = np.ascontiguousarray(features, dtype=np.float32).reshape(-1)
            ev = Event(
                position=new_pos,
                event_id=str(event_id),
                timestamp=float(timestamp),
                source=int(source),
                destination=int(destination),
                features=feat_arr,
                is_post_deploy=True,
                edge_type=str(edge_type or "all"),
            )
            validate_append_event(ev, st.last_timestamp, st.last_event_id, num_nodes=self.num_nodes)

            assert self._active_view is not None
            pre_src = NodeState(self._active_view._node_mem(ev.source).copy(), self._active_view._node_ts(ev.source))
            pre_dst = NodeState(self._active_view._node_mem(ev.destination).copy(), self._active_view._node_ts(ev.destination))
            new_src, new_dst = self.kernel.transition(ev, pre_src, pre_dst)

            anchor_mid = st.anchor_manifest_id
            assert anchor_mid is not None
            target_anchor = max(0, new_pos - self.horizon_h)
            if self._cas_anchor_limits:
                target_anchor = min(target_anchor, min(self._cas_anchor_limits) - 1)
            rolled_anchor = None
            if target_anchor > st.anchor_cut and target_anchor - st.anchor_cut >= self.store_config.anchor_rollover_chunk:
                anchor_mem, anchor_ts, _ = self.store.load_manifest_state(anchor_mid, self.store_config)
                span = self.store.read_range(st.anchor_cut + 1, target_anchor)
                rolled_anchor = replay_events_in_memory(self.kernel, anchor_mem, anchor_ts, span)

            with self.store.write_transaction(on_uncertain_commit=self._mark_degraded):
                self.store.insert_event(ev)
                if self.storage_policy == "dense_journal":
                    self.store.upsert_journal_entry(
                        ev, pre_src, pre_dst, new_src, new_dst, st.active_epoch,
                        index_enabled=self.store_config.journal_index_enabled,
                    )

                if rolled_anchor is not None:
                    anchor_mem, anchor_ts, _ = rolled_anchor
                    new_anchor_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                        cut=target_anchor, epoch=st.active_epoch, kind="anchor",
                        memories=anchor_mem, timestamps=anchor_ts, config=self.store_config,
                    )
                    self.conn.execute(
                        "UPDATE service_state SET anchor_cut = ?, anchor_manifest_id = ? WHERE id = 1",
                        (target_anchor, new_anchor_mid),
                    )
                    self.store.delete_manifest(anchor_mid)
                    anchor_mid = new_anchor_mid
                    self.store.retire_manifests_before_cut(target_anchor, keep_anchor_id=anchor_mid)
                    if self.storage_policy == "dense_journal":
                        self.store.prune_journal_below(target_anchor + 1)

                old_head_mid = st.head_manifest_id
                new_head_mid: int | None = None
                interval = self.store_config.checkpoint_interval
                write_checkpoint = interval > 0 and new_pos % interval == 0
                if old_head_mid is not None or write_checkpoint:
                    old_frag_map = self.store.get_manifest_fragment_map(old_head_mid) if old_head_mid is not None else {}
                    dirty_sids = {ev.source // self.shard_size, ev.destination // self.shard_size}
                    reuse_map = {sid: fid for sid, fid in old_frag_map.items() if sid not in dirty_sids}
                    # Patch only dirty slices into a compact buffer for write_snapshot_manifest
                    cand_mem = self._active_view._memories.copy()
                    cand_ts = self._active_view._timestamps.copy()
                    cand_mem[ev.source] = new_src.memory
                    cand_ts[ev.source] = new_src.last_timestamp
                    cand_mem[ev.destination] = new_dst.memory
                    cand_ts[ev.destination] = new_dst.last_timestamp
                    new_head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                        cut=new_pos, epoch=st.active_epoch, kind="head",
                        memories=cand_mem, timestamps=cand_ts, config=self.store_config,
                        reuse_fragment_map=reuse_map,
                    )
                    self.conn.execute("UPDATE service_state SET head_manifest_id = ? WHERE id = 1", (new_head_mid,))
                    if old_head_mid is not None:
                        self.store.delete_manifest(old_head_mid)
                    replay_on_restart = 0
                else:
                    replay_on_restart = 1

                # Periodic checkpoint
                if write_checkpoint and new_head_mid is not None:
                    hm_map = self.store.get_manifest_fragment_map(new_head_mid)
                    self.store.write_snapshot_manifest(
                        cut=new_pos, epoch=st.active_epoch, kind="checkpoint",
                        memories=cand_mem, timestamps=cand_ts, config=self.store_config,
                        reuse_fragment_map=hm_map,
                    )

                new_jmin = self.store.get_journal_min_pos() if self.storage_policy == "dense_journal" else None
                self.conn.execute(
                    """
                    UPDATE service_state
                    SET head_position = ?, next_position = ?, last_timestamp = ?, last_event_id = ?,
                        head_manifest_id = ?, replay_on_restart = ?, journal_min_cut = ?
                    WHERE id = 1
                    """,
                    (new_pos, new_pos + 1, ev.timestamp, ev.event_id, new_head_mid, replay_on_restart, new_jmin),
                )

                eviction_strategy = "value" if self.storage_policy == "sparse_selective_value" else "fifo"
                within, _ = self.store.enforce_budget(
                    budget_b=self.budget_b,
                    anchor_manifest_id=anchor_mid,
                    protect_head_id=new_head_mid,
                    current_epoch=st.active_epoch,
                    eviction_strategy=eviction_strategy,
                )
                if not within:
                    self.store.evict_oldest_receipts_for_budget(self.budget_b)
                    within = self.store.measure_budget(self.budget_b, include_common_bytes=False).within_budget
                if not within and new_head_mid is not None:
                    self.conn.execute("UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1")
                    self.store.delete_manifest(new_head_mid)
                # Always GC orphan fragments atomically on append()!
                self.store.gc_orphan_fragments()
                post_b = self.store.measure_budget(self.budget_b, include_common_bytes=False)
                if not post_b.within_budget:
                    raise BudgetInfeasibleError(
                        f"Append commit exceeds hard budget B={self.budget_b} ({post_b.total_repair_bytes} bytes needed)"
                    )

            with self._installing_committed_view():
                self._emit_hook("after_append_commit_before_install", position=new_pos, epoch=st.active_epoch)

                new_view = self._active_view.with_appended_event(
                    position=new_pos,
                    event_id=ev.event_id,
                    timestamp=ev.timestamp,
                    source=ev.source,
                    destination=ev.destination,
                    feat_bytes=ev.feature_bytes(),
                    new_src_state=new_src,
                    new_dst_state=new_dst,
                    edge_type=ev.edge_type,
                )
                self.gate.acquire(is_writer=True)
                t_hold = time.perf_counter()
                try:
                    with self._conn_lock:
                        self._active_view = new_view
                        self._retained_views.append(new_view)
                        self._track_pinned_bytes()
                    self.gate.output_queue.append((event_id, ("append_ack", new_pos, st.active_epoch)))
                finally:
                    self.gate.release((time.perf_counter() - t_hold) * 1000.0)
            self._emit_hook("after_append_install_before_ack", position=new_pos, epoch=st.active_epoch)
            self._prune_unpinned_views()
            return new_pos

    def delete_with_cas(
        self,
        request_id: str,
        positions: list[int] | int,
    ) -> DeletionOutcome:
        """Continuous-ingestion deletion using accept-time eligibility, bounded suffix
        catch-up, commit-time CAS on (expected_head, expected_epoch), and hard budget B.
        """
        self._assert_not_degraded()
        if not self.continuous_ingestion:
            return self.delete(request_id, positions)
        pos_list = sorted(set([positions] if isinstance(positions, int) else [int(p) for p in positions]))
        if not pos_list:
            return DeletionOutcome(request_id, "invalid", (), 0, 0)
        target_canon = json.dumps(pos_list, separators=(",", ":"))

        with self._writer_lock:
            self._assert_not_degraded()
            st0 = self.store.get_service_state()
            accept_head = st0.head_position
            accept_epoch = st0.active_epoch
            replayed = self._replay_deletion_receipt(request_id, pos_list, target_canon, accept_epoch, accept_head)
            if replayed is not None:
                return replayed
            tombs0 = {
                p: tep for p in pos_list if (tep := self.store.get_tombstone_epoch(p)) is not None
            }
            if len(tombs0) == len(pos_list):
                return DeletionOutcome(request_id, "already-deleted-different-id", tuple(pos_list), max(tombs0.values()), accept_head)
            live_pos_init: list[int] = []
            for p in pos_list:
                if p in tombs0:
                    continue
                if not (max(st0.anchor_cut, accept_head - self.horizon_h, 0) < p <= accept_head):
                    return DeletionOutcome(request_id, "out-of-window", tuple(pos_list), accept_epoch, accept_head)
                if self.store.get_event_by_position(p) is None:
                    return DeletionOutcome(request_id, "not-found", tuple(pos_list), accept_epoch, accept_head)
                live_pos_init.append(p)
            earliest_target = min(live_pos_init)
            self._cas_anchor_limits[earliest_target] += 1

        try:
            return self._delete_accepted_with_cas(
                request_id, pos_list, target_canon, live_pos_init, accept_epoch, accept_head,
            )
        finally:
            with self._writer_lock:
                self._cas_anchor_limits[earliest_target] -= 1
                if self._cas_anchor_limits[earliest_target] == 0:
                    del self._cas_anchor_limits[earliest_target]

    def _delete_accepted_with_cas(
        self, request_id: str, pos_list: list[int], target_canon: str, live_pos_init: list[int],
        accept_epoch: int, accept_head: int,
    ) -> DeletionOutcome:
        for attempt in range(self.max_retries + 1):
            with self._writer_lock:
                self._assert_not_degraded()
                st_cap = self.store.get_service_state()
                cap_head = st_cap.head_position
                cap_epoch = st_cap.active_epoch
                assert st_cap.anchor_manifest_id is not None
                replayed = self._replay_deletion_receipt(request_id, pos_list, target_canon, cap_epoch, cap_head)
                if replayed is not None:
                    return replayed
                base_ev_objs = [self.store.get_event_by_position(p) for p in live_pos_init]
                live_events = [e for e in base_ev_objs if e is not None]
                if not live_events:
                    # All targets were deleted concurrently
                    tep_all = [self.store.get_tombstone_epoch(p) or cap_epoch for p in pos_list]
                    return DeletionOutcome(request_id, "already-deleted-different-id", tuple(pos_list), max(tep_all), cap_head)
                live_positions = sorted(event.position for event in live_events)
                live_set = set(live_positions)
                if live_positions[0] <= st_cap.anchor_cut:
                    raise RecoveryError("Accepted CAS target is covered by the durable anchor")
                cand_mem, cand_ts, reuse_map, journal_updates, fb_reason = self._plan_repair(
                    target_positions=live_set,
                    head_position=cap_head,
                    anchor_cut=st_cap.anchor_cut,
                    anchor_manifest_id=st_cap.anchor_manifest_id,
                    old_head_manifest_id=st_cap.head_manifest_id,
                    journal_min_cut=st_cap.journal_min_cut,
                    base_memories=self._active_view._memories if self._active_view is not None else None,
                    base_timestamps=self._active_view._timestamps if self._active_view is not None else None,
                )

            self._emit_hook("after_repair_before_catchup", req_id=request_id, cap_head=cap_head, attempt=attempt)

            with self._writer_lock:
                self._assert_not_degraded()
                st_now = self.store.get_service_state()
                cur_head = st_now.head_position
                if st_now.active_epoch != cap_epoch:
                    self.cas_conflicts += 1
                    continue
                suffix = self.store.read_range(cap_head + 1, cur_head)

            if len(suffix) > self.max_catchup_events:
                self.catchup_restarts += 1
                continue
            if suffix:
                cand_mem, cand_ts, _ = replay_events_in_memory(self.kernel, cand_mem, cand_ts, suffix)
                self.catchup_events_applied += len(suffix)
                # Catch-up may have dirtied additional shards beyond reuse_map
                for ev_s in suffix:
                    reuse_map.pop(ev_s.source // self.shard_size, None)
                    reuse_map.pop(ev_s.destination // self.shard_size, None)

            self._emit_hook("after_catchup_before_commit", req_id=request_id, expected_head=cur_head, attempt=attempt)

            with self._writer_lock:
                self._assert_not_degraded()
                with self.store.write_transaction(on_uncertain_commit=self._mark_degraded):
                    st_chk = self.store.get_service_state()
                    if (st_chk.head_position, st_chk.active_epoch) != (cur_head, cap_epoch):
                        self.store.rollback()
                        self.cas_conflicts += 1
                        continue
                    if live_positions[0] <= st_chk.anchor_cut:
                        raise RecoveryError("Accepted CAS target is covered by the durable anchor")
                    if st_chk.head_manifest_id != st_cap.head_manifest_id:
                        # Catch-up may have retired the manifest that kept these fragments alive.
                        reuse_map.clear()
                    replayed = self._replay_deletion_receipt(request_id, pos_list, target_canon, cap_epoch, cur_head)
                    if replayed is not None:
                        self.store.rollback()
                        return replayed

                    if any(p <= max(0, cur_head - self.horizon_h) for p in live_pos_init):
                        self.late_commit_older_anchor += 1

                    new_epoch = cap_epoch + 1
                    earliest_pos = live_positions[0]
                    self.store.delete_event_rows(live_positions)
                    for p in live_positions:
                        self.store.write_tombstone(p, new_epoch)

                    if self.storage_policy == "dense_journal":
                        self.store.delete_journal_positions(live_positions)
                        if fb_reason is not None or suffix:
                            self.store.prune_journal_from(earliest_pos)
                        else:
                            for ju in journal_updates:
                                self.store.upsert_journal_entry(
                                    ju.event, ju.pre_src, ju.pre_dst, ju.post_src, ju.post_dst,
                                    new_epoch, index_enabled=self.store_config.journal_index_enabled,
                                )

                    self.conn.execute("UPDATE service_state SET head_manifest_id = NULL WHERE id = 1")
                    assert st_chk.anchor_manifest_id is not None
                    new_head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                        cut=cur_head, epoch=new_epoch, kind="head",
                        memories=cand_mem, timestamps=cand_ts, config=self.store_config,
                        reuse_fragment_map=reuse_map,
                    )
                    self.conn.execute(
                        "DELETE FROM manifests WHERE kind != 'anchor' AND cut >= ? AND manifest_id != ?",
                        (earliest_pos, new_head_mid),
                    )
                    self.store.gc_orphan_fragments()
                    self._write_receipt_compat(
                        request_id=request_id,
                        target_canon=target_canon,
                        pos_list=pos_list,
                        event_ids=sorted(e.event_id for e in live_events),
                        epoch=new_epoch,
                        head_position=cur_head,
                        fallback_reason=fb_reason,
                    )
                    new_jmin = self.store.get_journal_min_pos() if self.storage_policy == "dense_journal" else None
                    self.conn.execute(
                        "UPDATE service_state SET active_epoch = ?, head_manifest_id = ?, replay_on_restart = 0, journal_min_cut = ? WHERE id = 1",
                        (new_epoch, new_head_mid, new_jmin),
                    )
                    eviction_strategy = "value" if self.storage_policy == "sparse_selective_value" else "fifo"
                    within, _ = self.store.enforce_budget(
                        budget_b=self.budget_b,
                        anchor_manifest_id=st_chk.anchor_manifest_id,
                        protect_head_id=new_head_mid,
                        current_epoch=new_epoch,
                        eviction_strategy=eviction_strategy,
                    )
                    if not within:
                        self._evict_receipts_for_budget(keep_request_id=request_id, current_epoch=new_epoch)
                        within = self.store.measure_budget(self.budget_b, include_common_bytes=False).within_budget
                    if not within:
                        self.conn.execute("UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1")
                        self.store.delete_manifest(new_head_mid)
                        self.store.gc_orphan_fragments()
                        new_head_mid = None
                        self._evict_receipts_for_budget(keep_request_id=request_id, current_epoch=new_epoch)
                        rewritten_fb = "budget_replay_on_restart"
                        self._write_receipt_compat(
                            request_id=request_id,
                            target_canon=target_canon,
                            pos_list=pos_list,
                            event_ids=sorted(e.event_id for e in live_events),
                            epoch=new_epoch,
                            head_position=cur_head,
                            fallback_reason=rewritten_fb,
                        )
                        if not self.store.measure_budget(self.budget_b, include_common_bytes=False).within_budget:
                            # Revert longer fallback_reason string if it tips over tight B
                            self._write_receipt_compat(
                                request_id=request_id,
                                target_canon=target_canon,
                                pos_list=pos_list,
                                event_ids=sorted(e.event_id for e in live_events),
                                epoch=new_epoch,
                                head_position=cur_head,
                                fallback_reason=fb_reason,
                            )
                            self._evict_receipts_for_budget(keep_request_id=request_id, current_epoch=new_epoch)
                    post_b = self.store.measure_budget(self.budget_b, include_common_bytes=False)
                    if not post_b.within_budget:
                        raise BudgetInfeasibleError(
                            f"CAS delete commit exceeds hard budget B={self.budget_b} ({post_b.total_repair_bytes} bytes needed)"
                        )

                with self._installing_committed_view():
                    # Build fresh COW view reflecting both deleted positions and any caught-up suffix
                    all_tombs = self.store.tombstone_positions()
                    deleted_endpoints = {e.source for e in live_events} | {e.destination for e in live_events}
                    assert self._active_view is not None
                    new_view = self._active_view.with_deleted_positions(
                        head_position=cur_head,
                        new_epoch=new_epoch,
                        deleted_positions=live_set,
                        deleted_endpoints=deleted_endpoints,
                        repaired_memories=cand_mem,
                        repaired_timestamps=cand_ts,
                        tombstone_positions=all_tombs,
                    )
                    # Ensure any suffix events appended while repair ran are present in new_view
                    if suffix:
                        desc, et_map = self._load_all_events_as_view_inputs()
                        new_view = PinnedView(
                            model_hash=self.model_hash, config_hash=self.config_hash,
                            head_position=cur_head, epoch=new_epoch,
                            memories=cand_mem, timestamps=cand_ts,
                            surviving_events_desc=desc, tombstone_positions=all_tombs,
                            num_nodes=self.num_nodes, shard_size=self.shard_size,
                            edge_type_by_position=et_map,
                        )

                    wait_ms = self.gate.acquire(is_writer=True)
                    t_hold = time.perf_counter()
                    try:
                        with self._conn_lock:
                            self._active_view = new_view
                            self._retained_views.append(new_view)
                            self._track_pinned_bytes()
                        self.gate.output_queue.append((request_id, ("ack", new_epoch, cur_head)))
                        hold_ms = (time.perf_counter() - t_hold) * 1000.0
                    finally:
                        self.gate.release((time.perf_counter() - t_hold) * 1000.0)
                self._prune_unpinned_views()
                self._gc_unreferenced_unlocked()
                return DeletionOutcome(request_id, "committed", tuple(pos_list), new_epoch, cur_head, wait_ms, hold_ms)

        return DeletionOutcome(request_id, "retry_exhausted", tuple(pos_list), accept_epoch, accept_head)

    def evict_receipt(self, request_id: str) -> None:
        """Explicitly evict a receipt from cache (tombstones remain source of truth)."""
        with self._writer_lock:
            self.store.delete_receipt(request_id)

    def _gc_unreferenced_unlocked(self) -> int:
        self._emit_hook("during_gc")
        with self.store.write_transaction():
            return self.store.gc_orphan_fragments()

    def gc_unreferenced_blobs(self) -> int:
        """Serialized crash-safe GC of orphan content-addressed SQLite fragments."""
        with self._writer_lock:
            return self._gc_unreferenced_unlocked()

    def audit_deletion_containment(self) -> dict[str, Any]:
        """Invariant I9: scan ALL durable SQLite tables + active view."""
        with self._writer_lock:
            tbl = self.store.audit_containment_tables()
            tombs = set(self.store.tombstone_positions())
            leaked_in_view: list[int] = []
            if self._active_view is not None and tombs:
                view_pos = {
                    e[0] for lst in self._active_view._node_events_desc for e in lst
                }
                leaked_in_view = sorted(tombs & view_pos)
            tbl["leaked_in_active_view"] = leaked_in_view
            tbl["clean"] = bool(tbl["clean"]) and len(leaked_in_view) == 0
            return tbl

    def close(self) -> None:
        self.store.close()
