"""Independent full-replay oracle and deterministic fixtures for neighborhood-dependent kernels.

ZERO imports from erasure.store, erasure.service, erasure.selective, erasure.replay,
erasure.provenance_blocks, erasure.checkpoints, or erasure.concurrency.
Independently implements chronological ordering, strictly-before-p top-k neighborhood
selection, writer-ID tracking, state comparison, and probe scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from erasure.nbr_kernel import (
    EventTrace,
    NbrTransitionKernel,
    WriterId,
    event_writer_id,
    initial_writer_id,
    run_nbr_step_with_trace,
)
from erasure.types import Event, NeighborEntry, Probe


@dataclass(frozen=True)
class NbrOracleState:
    memories: np.ndarray  # float32 (num_nodes, memory_dim)
    timestamps: np.ndarray  # float64 (num_nodes,)
    writer_ids: tuple[WriterId, ...]
    neighbors: dict[int, list[NeighborEntry]]
    probe_scores: dict[tuple[int, int, float], float]
    head_position: int
    traces: tuple[EventTrace, ...] = ()


@dataclass(frozen=True)
class NbrComparisonResult:
    exact_match: bool
    memory_mismatches: int
    timestamp_mismatches: int
    writer_id_mismatches: int
    neighbor_mismatches: int
    score_mismatches: int
    max_memory_abs_diff: float
    max_score_abs_diff: float
    details: tuple[str, ...]


def _independent_top_k(
    surviving_prefix: list[Event],
    node_id: int,
    k: int,
    edge_type: str = "all",
) -> list[NeighborEntry]:
    """Deliberately simple backwards scan over the retained event prefix strictly before cut."""
    if k <= 0:
        return []
    out: list[NeighborEntry] = []
    for ev in reversed(surviving_prefix):
        if edge_type != "all" and ev.edge_type != edge_type:
            continue
        if ev.source == node_id:
            nbr = ev.destination
        elif ev.destination == node_id:
            nbr = ev.source
        else:
            continue
        out.append(
            NeighborEntry(
                position=ev.position,
                event_id=ev.event_id,
                timestamp=float(ev.timestamp),
                neighbor_id=nbr,
                features=np.array(ev.features, dtype=np.float32, copy=True),
                edge_type=ev.edge_type,
            )
        )
        if len(out) >= k:
            break
    return out


def independent_nbr_replay(
    kernel: NbrTransitionKernel,
    *,
    num_nodes: int,
    events: list[Event],
    deleted_ids: set[str] | frozenset[str] = frozenset(),
    deleted_positions: set[int] | frozenset[int] = frozenset(),
    head_position: int | None = None,
    top_k: int | None = None,
    probes: list[Probe] = (),
    query_edge_type: str = "all",
    record_traces: bool = False,
) -> NbrOracleState:
    """Independently replay admitted events omitting deleted targets from zero initial state."""
    eff_k = int(top_k if top_k is not None else kernel.top_k)
    ordered = sorted(events, key=lambda e: int(e.position))
    if head_position is None:
        head_position = max((e.position for e in ordered if e.is_post_deploy), default=0)

    memories = np.zeros((num_nodes, kernel.memory_dim), dtype=np.float32)
    timestamps = np.zeros((num_nodes,), dtype=np.float64)
    writer_ids: list[WriterId] = [initial_writer_id(n) for n in range(num_nodes)]
    prefix: list[Event] = []
    traces: list[EventTrace] = []

    for ev in ordered:
        if ev.position > head_position:
            break
        if ev.event_id in deleted_ids or ev.position in deleted_positions:
            continue
        s_nbrs = _independent_top_k(prefix, ev.source, eff_k, edge_type=query_edge_type)
        d_nbrs = _independent_top_k(prefix, ev.destination, eff_k, edge_type=query_edge_type)
        if record_traces:
            new_src, new_dst, tr = run_nbr_step_with_trace(
                kernel, ev, memories, timestamps, writer_ids, s_nbrs, d_nbrs,
                top_k=eff_k, edge_type=query_edge_type,
            )
            traces.append(tr)
        else:
            from erasure.types import NodeState

            pre_src = NodeState(memories[ev.source].copy(), float(timestamps[ev.source]))
            pre_dst = NodeState(memories[ev.destination].copy(), float(timestamps[ev.destination]))
            sn_st = [NodeState(memories[x.neighbor_id].copy(), float(timestamps[x.neighbor_id])) for x in s_nbrs]
            dn_st = [NodeState(memories[x.neighbor_id].copy(), float(timestamps[x.neighbor_id])) for x in d_nbrs]
            new_src, new_dst = kernel.transition_nbr(ev, pre_src, pre_dst, s_nbrs, d_nbrs, sn_st, dn_st)

        memories[ev.source] = new_src.memory
        timestamps[ev.source] = new_src.last_timestamp
        writer_ids[ev.source] = event_writer_id(ev.position, 0)
        memories[ev.destination] = new_dst.memory
        timestamps[ev.destination] = new_dst.last_timestamp
        writer_ids[ev.destination] = event_writer_id(ev.position, 1)
        prefix.append(ev)

    neighbors = {n: _independent_top_k(prefix, n, eff_k, edge_type=query_edge_type) for n in range(num_nodes)}
    probe_scores: dict[tuple[int, int, float], float] = {}
    for pr in probes:
        from erasure.types import NodeState

        key = (int(pr.source), int(pr.destination), float(pr.timestamp))
        probe_scores[key] = float(
            kernel.score(
                NodeState(memories[pr.source].copy(), float(timestamps[pr.source])),
                NodeState(memories[pr.destination].copy(), float(timestamps[pr.destination])),
                neighbors[pr.source],
                neighbors[pr.destination],
                float(pr.timestamp),
            )
        )

    return NbrOracleState(
        memories=memories,
        timestamps=timestamps,
        writer_ids=tuple(writer_ids),
        neighbors=neighbors,
        probe_scores=probe_scores,
        head_position=int(head_position),
        traces=tuple(traces),
    )


def compare_nbr_states(
    actual: NbrOracleState,
    expected: NbrOracleState,
    *,
    require_writer_ids: bool = True,
) -> NbrComparisonResult:
    """Strict bitwise comparison covering memories, timestamps, writer IDs, neighbors, and probes."""
    details: list[str] = []
    if actual.head_position != expected.head_position:
        details.append(f"head mismatch: {actual.head_position} != {expected.head_position}")
    if actual.memories.shape != expected.memories.shape or actual.timestamps.shape != expected.timestamps.shape:
        return NbrComparisonResult(
            exact_match=False, memory_mismatches=expected.memories.size,
            timestamp_mismatches=expected.timestamps.size,
            writer_id_mismatches=len(expected.writer_ids),
            neighbor_mismatches=len(expected.neighbors),
            score_mismatches=len(expected.probe_scores),
            max_memory_abs_diff=float("inf"), max_score_abs_diff=float("inf"),
            details=("shape mismatch",),
        )

    mem_mm = 0
    ts_mm = 0
    wid_mm = 0
    max_mem_diff = 0.0
    for nid in range(expected.memories.shape[0]):
        a_b = np.ascontiguousarray(actual.memories[nid], dtype=np.float32).tobytes()
        e_b = np.ascontiguousarray(expected.memories[nid], dtype=np.float32).tobytes()
        if a_b != e_b:
            mem_mm += 1
            diff = float(np.max(np.abs(actual.memories[nid] - expected.memories[nid])))
            max_mem_diff = max(max_mem_diff, diff)
        if float(actual.timestamps[nid]) != float(expected.timestamps[nid]):
            ts_mm += 1
    if mem_mm:
        details.append(f"{mem_mm} memory mismatches (max_abs={max_mem_diff:.3e})")
    if ts_mm:
        details.append(f"{ts_mm} timestamp mismatches")

    if require_writer_ids:
        if len(actual.writer_ids) != len(expected.writer_ids):
            wid_mm = max(len(actual.writer_ids), len(expected.writer_ids))
            details.append("writer_id vector length mismatch")
        else:
            for nid, (aw, ew) in enumerate(zip(actual.writer_ids, expected.writer_ids)):
                if tuple(aw) != tuple(ew):
                    wid_mm += 1
            if wid_mm:
                details.append(f"{wid_mm} writer_id mismatches")

    nbr_mm = 0
    all_nodes = sorted(set(actual.neighbors.keys()) | set(expected.neighbors.keys()))
    for nid in all_nodes:
        a_list = [e.to_comparable_tuple() for e in actual.neighbors.get(nid, [])]
        e_list = [e.to_comparable_tuple() for e in expected.neighbors.get(nid, [])]
        if a_list != e_list:
            nbr_mm += 1
    if nbr_mm:
        details.append(f"{nbr_mm} neighbor mismatches")

    score_mm = 0
    max_score_diff = 0.0
    if set(actual.probe_scores.keys()) != set(expected.probe_scores.keys()):
        score_mm = max(1, len(set(actual.probe_scores.keys()) ^ set(expected.probe_scores.keys())))
        max_score_diff = float("inf")
        details.append("probe key set mismatch")
    else:
        for k, ev_sc in expected.probe_scores.items():
            ac_sc = actual.probe_scores[k]
            if not (np.isfinite(ac_sc) and np.isfinite(ev_sc)) or float(ac_sc) != float(ev_sc):
                score_mm += 1
                max_score_diff = max(max_score_diff, abs(float(ac_sc) - float(ev_sc)))
        if score_mm:
            details.append(f"{score_mm} probe score mismatches (max_abs={max_score_diff:.3e})")

    exact = (
        actual.head_position == expected.head_position
        and mem_mm == 0
        and ts_mm == 0
        and wid_mm == 0
        and nbr_mm == 0
        and score_mm == 0
    )
    return NbrComparisonResult(
        exact_match=exact,
        memory_mismatches=mem_mm,
        timestamp_mismatches=ts_mm,
        writer_id_mismatches=wid_mm,
        neighbor_mismatches=nbr_mm,
        score_mismatches=score_mm,
        max_memory_abs_diff=max_mem_diff,
        max_score_abs_diff=max_score_diff,
        details=tuple(details),
    )


def make_indirect_input_fixture(feature_dim: int = 4) -> tuple[list[Event], str, int, list[Probe]]:
    """Stage 1 fixture #1 (indirect input):
      pos 1: Z--Y (target to delete; influences Y)
      pos 2: Y--A (makes Y a historical neighbor of A)
      pos 3: A--B (reads A's prior neighbor Y's state, though Y is neither endpoint!)
      pos 4: X--W (unrelated event whose memory/writer_id must stay unchanged)
    Deleting pos 1 MUST change node A and B memories at pos 3 while leaving X and W exact.
    """
    Z, Y, A, B, X, W = 0, 1, 2, 3, 4, 5
    f1 = np.array([1.2, -0.8, 0.9, -0.5], dtype=np.float32)[:feature_dim]
    f2 = np.array([-0.4, 0.7, 0.3, 0.6], dtype=np.float32)[:feature_dim]
    f3 = np.array([0.5, 0.2, -0.9, 0.4], dtype=np.float32)[:feature_dim]
    f4 = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)[:feature_dim]
    events = [
        Event(1, "ev-1-ZY", 1.0, Z, Y, f1, is_post_deploy=True),
        Event(2, "ev-2-YA", 2.0, Y, A, f2, is_post_deploy=True),
        Event(3, "ev-3-AB", 3.0, A, B, f3, is_post_deploy=True),
        Event(4, "ev-4-XW", 4.0, X, W, f4, is_post_deploy=True),
    ]
    probes = [Probe(A, B, 5.0), Probe(X, W, 5.0)]
    return events, "ev-1-ZY", 6, probes


def make_selection_change_fixture(feature_dim: int = 4) -> tuple[list[Event], str, int, list[Probe]]:
    """Stage 1 fixture #2 (selection change with k=1):
      pos 1: A--Y (older neighbor of A)
      pos 2: A--X (newer neighbor of A -> target to delete)
      pos 3: A--B (with k=1, originally selects A--X; after deleting A--X, MUST refill A--Y!)
    """
    A, Y, X, B = 0, 1, 2, 3
    f1 = np.array([1.0, 0.5, -0.7, 0.9], dtype=np.float32)[:feature_dim]
    f2 = np.array([-1.1, 0.8, 0.6, -0.3], dtype=np.float32)[:feature_dim]
    f3 = np.array([0.3, -0.4, 0.8, 0.2], dtype=np.float32)[:feature_dim]
    events = [
        Event(1, "ev-1-AY", 1.0, A, Y, f1, is_post_deploy=True),
        Event(2, "ev-2-AX", 2.0, A, X, f2, is_post_deploy=True),
        Event(3, "ev-3-AB", 3.0, A, B, f3, is_post_deploy=True),
    ]
    probes = [Probe(A, B, 4.0)]
    return events, "ev-2-AX", 4, probes


def state_dict_from_oracle(st: NbrOracleState) -> dict[str, Any]:
    return {
        "head_position": st.head_position,
        "writer_ids": [list(w) for w in st.writer_ids],
        "memories_shape": list(st.memories.shape),
        "probe_scores": {f"{k[0]},{k[1]},{k[2]}": v for k, v in st.probe_scores.items()},
    }
