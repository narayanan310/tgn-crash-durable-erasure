"""Serialized serving operations, atomic deletion protocol, recovery, and unsafe demo control."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from erasure.events import is_position_eligible, validate_append_event
from erasure.journal import JournalUpdate, plan_dense_journal_repair
from erasure.nbr_kernel import EventTrace, WriterId, event_writer_id, initial_writer_id, run_nbr_step_with_trace
from erasure.nbr_oracle import NbrOracleState
from erasure.provenance_blocks import (
    BlockRepairMetrics,
    block_id_for_position,
    block_span,
    build_block_record,
    plan_nbr_block_repair,
    replay_nbr_prefix_state,
)
from erasure.replay import plan_full_replay, replay_events_in_memory, select_best_checkpoint_before
from erasure.selective import plan_selective_repair
from erasure.store import BudgetBreakdown, FaultHook, SQLiteStore
from erasure.types import (
    BudgetInfeasibleError,
    Event,
    IncompatibleModelError,
    NBR_POLICIES,
    NodeState,
    Probe,
    Receipt,
    RecoveryError,
    RepairMetrics,
    RequestConflictError,
    ServiceConfig,
    StateSnapshot,
    TransitionKernel,
    fingerprint_targets,
)


@dataclass(frozen=True)
class DeleteResult:
    receipt: Receipt
    metrics: RepairMetrics
    latency_ms: float
    budget: BudgetBreakdown
    replayed_receipt: bool = False


@dataclass(frozen=True)
class RecoveryReport:
    head_position: int
    active_epoch: int
    anchor_cut: int
    loaded_manifest_id: int
    loaded_cut: int
    replayed_events: int
    bytes_loaded: int
    recovery_latency_ms: float
    used_replay_fallback: bool
    policy: str


class ErasureService:
    """Single-writer serialized serving layer enforcing transactional exact event erasure."""

    def __init__(
        self,
        store: SQLiteStore,
        kernel: TransitionKernel,
        config: ServiceConfig,
        *,
        fault_hook: FaultHook | None = None,
    ) -> None:
        self.store = store
        self.kernel = kernel
        self.config = config
        self.fault_hook = fault_hook
        self._gate = threading.Lock()
        self._degraded = False

        if (kernel.model_id, kernel.memory_dim, kernel.feature_dim) != (
            config.model_id, config.memory_dim, config.feature_dim,
        ):
            raise IncompatibleModelError("Frozen kernel model ID or dimensions do not match the service configuration")

        # Live serving state (always consistent with durable DB state after recovery/commit)
        self._memories = np.zeros((config.num_nodes, config.memory_dim), dtype=np.float32)
        self._timestamps = np.zeros((config.num_nodes,), dtype=np.float64)
        self._head_position = 0
        self._active_epoch = 0
        self._last_timestamp: float | None = None
        self._last_event_id: str | None = None
        self._anchor_cut = 0
        self._anchor_manifest_id: int | None = None
        self._head_manifest_id: int | None = None
        self._journal_min_cut: int | None = None
        self._last_recovery: RecoveryReport | None = None
        self._is_nbr_kernel = hasattr(kernel, "transition_nbr")
        if config.policy in NBR_POLICIES and not self._is_nbr_kernel:
            raise IncompatibleModelError(
                f"Policy {config.policy!r} requires a neighborhood-dependent kernel (transition_nbr)"
            )
        self._writer_ids: list[WriterId] = [initial_writer_id(n) for n in range(config.num_nodes)]
        self._pending_block_id: int | None = None
        self._pending_block_events: list[Event] = []
        self._pending_block_traces: list[EventTrace] = []
        self._last_block_metrics: BlockRepairMetrics | None = None

    @property
    def head_position(self) -> int:
        return self._head_position

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    @property
    def anchor_cut(self) -> int:
        return self._anchor_cut

    @property
    def last_recovery(self) -> RecoveryReport | None:
        return self._last_recovery

    @property
    def last_block_metrics(self) -> BlockRepairMetrics | None:
        return self._last_block_metrics

    @property
    def writer_ids(self) -> tuple[WriterId, ...]:
        return tuple(self._writer_ids)

    def close(self) -> None:
        self.store.close()

    def _mark_degraded(self) -> None:
        self._degraded = True

    def _assert_recovered(self) -> None:
        if self._degraded:
            raise RecoveryError("Service is degraded after a failed installation; call recover() first")

    @classmethod
    def create_or_open(
        cls,
        db_path: str | Path,
        kernel: TransitionKernel,
        config: ServiceConfig,
        *,
        prefix_events: list[Event] | None = None,
        initial_memories: np.ndarray | None = None,
        initial_timestamps: np.ndarray | None = None,
        model_weights_bytes: bytes = b"",
        model_config_dict: dict | None = None,
        fault_hook: FaultHook | None = None,
    ) -> tuple[ErasureService, RecoveryReport]:
        """Initialize a fresh store or recover an existing persistent SQLite store."""
        store = SQLiteStore(db_path)
        try:
            svc = cls(store, kernel, config, fault_hook=fault_hook)
            if not store.is_initialized():
                pref = sorted(prefix_events or [], key=lambda e: (e.timestamp, e.event_id))
                init_mem = (
                    np.array(initial_memories, dtype=np.float32, copy=True)
                    if initial_memories is not None
                    else np.zeros((config.num_nodes, config.memory_dim), dtype=np.float32)
                )
                init_ts = (
                    np.array(initial_timestamps, dtype=np.float64, copy=True)
                    if initial_timestamps is not None
                    else np.zeros((config.num_nodes,), dtype=np.float64)
                )
                # Build deployment start anchor at cut=0 using frozen weights over prefix_events
                if svc._is_nbr_kernel:
                    anchor_mem, anchor_ts, anchor_wids = replay_nbr_prefix_state(
                        kernel,  # type: ignore[arg-type]
                        num_nodes=config.num_nodes,
                        events=pref,
                        cutoff=0,
                        top_k=config.top_k,
                        query_edge_type=config.query_edge_type,
                        initial_memories=init_mem,
                        initial_timestamps=init_ts,
                    )
                else:
                    anchor_mem, anchor_ts, _ = replay_events_in_memory(kernel, init_mem, init_ts, pref)
                    anchor_wids = [initial_writer_id(n) for n in range(config.num_nodes)]
                store.initialize_store(
                    config=config,
                    prefix_events=pref,
                    anchor_memories=anchor_mem,
                    anchor_timestamps=anchor_ts,
                    model_weights_bytes=model_weights_bytes,
                    model_config_dict=model_config_dict,
                )
                if svc._is_nbr_kernel:
                    st_init = store.get_service_state()
                    with store.write_transaction():
                        store.save_writer_ids(anchor_wids, table="prov_writer_ids")
                        store.save_writer_ids(anchor_wids, table="prov_anchor_writer_ids")
                        if st_init.anchor_manifest_id is not None:
                            store.save_manifest_writer_ids(st_init.anchor_manifest_id, anchor_wids)
                        if st_init.head_manifest_id is not None:
                            store.save_manifest_writer_ids(st_init.head_manifest_id, anchor_wids)
            report = svc.recover()
            return svc, report
        except BaseException:
            store.close()
            raise


    # ------------------------------------------------------------------
    # Recovery
    # ------------------------------------------------------------------

    def recover(self) -> RecoveryReport:
        """Load the latest valid generation for the active epoch, replaying if required."""
        t0 = time.perf_counter()
        with self._gate:
            self._degraded = True
            self.store.verify_compatibility(self.config)
            st = self.store.get_service_state()

            if st.anchor_cut > st.head_position:
                raise RecoveryError("Anchor cut exceeds the durable head")
            if st.anchor_manifest_id is None:
                raise RecoveryError("Active anchor manifest is missing; refusing service")

            loaded_mid: int | None = None
            loaded_cut = st.anchor_cut
            used_replay_fallback = False
            loaded_wids: list[WriterId] | None = None

            # Prefer the durable head manifest only if it matches active_epoch and head_position
            if not st.replay_on_restart and st.head_manifest_id is not None:
                try:
                    hm_row = self.store.conn.execute(
                        "SELECT manifest_id, cut, epoch, valid FROM manifests WHERE manifest_id = ?",
                        (st.head_manifest_id,),
                    ).fetchone()
                    if (
                        hm_row is not None
                        and int(hm_row["valid"]) == 1
                        and int(hm_row["cut"]) == st.head_position
                        and int(hm_row["epoch"]) == st.active_epoch
                    ):
                        cand_wids = (
                            self.store.load_writer_ids(self.config.num_nodes, table="prov_writer_ids")
                            if self._is_nbr_kernel
                            else None
                        )
                        if (not self._is_nbr_kernel) or (cand_wids is not None):
                            mem, ts, bytes_loaded = self.store.load_manifest_state(
                                st.head_manifest_id, self.config
                            )
                            loaded_mid = st.head_manifest_id
                            loaded_cut = st.head_position
                            loaded_wids = cand_wids
                            replayed = 0
                except RecoveryError:
                    loaded_mid = None

            if loaded_mid is None:
                # Fallback: pick newest valid checkpoint <= head_position (or anchor), then replay tail.
                used_replay_fallback = True
                best_id = st.anchor_manifest_id
                best_cut = st.anchor_cut
                best_wids = (
                    self.store.load_manifest_writer_ids(st.anchor_manifest_id, self.config.num_nodes)
                    or self.store.load_writer_ids(self.config.num_nodes, table="prov_anchor_writer_ids")
                    if self._is_nbr_kernel
                    else None
                )
                for m in self.store.list_valid_manifests(kind="checkpoint"):
                    if st.anchor_cut < m.cut <= st.head_position and m.cut >= best_cut:
                        if self._is_nbr_kernel:
                            mw = self.store.load_manifest_writer_ids(m.manifest_id, self.config.num_nodes)
                            if mw is None:
                                continue
                            best_wids = mw
                        best_id = m.manifest_id
                        best_cut = m.cut
                try:
                    mem, ts, bytes_loaded = self.store.load_manifest_state(best_id, self.config)
                    loaded_mid = best_id
                    loaded_cut = best_cut
                    loaded_wids = best_wids
                except RecoveryError:
                    if best_id == st.anchor_manifest_id:
                        raise
                    mem, ts, bytes_loaded = self.store.load_manifest_state(
                        st.anchor_manifest_id, self.config
                    )
                    loaded_mid = st.anchor_manifest_id
                    loaded_cut = st.anchor_cut
                    loaded_wids = (
                        self.store.load_manifest_writer_ids(st.anchor_manifest_id, self.config.num_nodes)
                        or self.store.load_writer_ids(self.config.num_nodes, table="prov_anchor_writer_ids")
                        if self._is_nbr_kernel
                        else None
                    )

                if self.fault_hook is not None:
                    self.fault_hook("during_recovery")

                if self._is_nbr_kernel:
                    all_surv = self.store.read_range(-10**12, st.head_position)
                    mem, ts, loaded_wids = replay_nbr_prefix_state(
                        self.kernel,  # type: ignore[arg-type]
                        num_nodes=self.config.num_nodes,
                        events=all_surv,
                        cutoff=st.head_position,
                        top_k=self.config.top_k,
                        query_edge_type=self.config.query_edge_type,
                        initial_memories=mem,
                        initial_timestamps=ts,
                        initial_writer_ids=loaded_wids,
                        start_after=loaded_cut,
                    )
                    replayed = sum(1 for e in all_surv if loaded_cut < e.position <= st.head_position)
                else:
                    tail = self.store.read_range(loaded_cut + 1, st.head_position)
                    mem, ts, replayed = replay_events_in_memory(self.kernel, mem, ts, tail)
            elif self.fault_hook is not None:
                self.fault_hook("during_recovery")

            self._memories = mem
            self._timestamps = ts
            if self._is_nbr_kernel and loaded_wids is not None:
                self._writer_ids = [tuple(w) for w in loaded_wids]
            self._pending_block_id = None
            self._pending_block_events = []
            self._pending_block_traces = []
            self._head_position = st.head_position
            self._active_epoch = st.active_epoch
            self._last_timestamp = st.last_timestamp
            self._last_event_id = st.last_event_id
            self._anchor_cut = st.anchor_cut
            self._anchor_manifest_id = st.anchor_manifest_id
            self._head_manifest_id = st.head_manifest_id
            self._journal_min_cut = st.journal_min_cut

            latency_ms = (time.perf_counter() - t0) * 1000.0
            report = RecoveryReport(
                head_position=st.head_position,
                active_epoch=st.active_epoch,
                anchor_cut=st.anchor_cut,
                loaded_manifest_id=loaded_mid,
                loaded_cut=loaded_cut,
                replayed_events=replayed,
                bytes_loaded=bytes_loaded,
                recovery_latency_ms=latency_ms,
                used_replay_fallback=used_replay_fallback,
                policy=st.policy,
            )
            self._last_recovery = report

            if self.fault_hook is not None:
                self.fault_hook("after_recovery_reopen")
            self._degraded = False
            return report

    # ------------------------------------------------------------------
    # Ingestion (append)
    # ------------------------------------------------------------------

    def append(
        self,
        *,
        event_id: str | None = None,
        timestamp: float,
        source: int,
        destination: int,
        features: np.ndarray,
        edge_type: str = "all",
    ) -> Event:
        """Append one post-deployment event with monotonic position assignment."""
        with self._gate:
            self._assert_recovered()
            st = self.store.get_service_state()
            pos = st.next_position
            eid = event_id if event_id is not None else f"ev-{pos:06d}"
            ev = Event(
                position=pos,
                event_id=eid,
                timestamp=float(timestamp),
                source=int(source),
                destination=int(destination),
                features=np.ascontiguousarray(features, dtype=np.float32).reshape(-1),
                is_post_deploy=True,
                edge_type=str(edge_type or "all"),
            )
            validate_append_event(ev, st.last_timestamp, st.last_event_id, num_nodes=self.config.num_nodes)

            pre_src = NodeState(
                memory=self._memories[ev.source].copy(),
                last_timestamp=float(self._timestamps[ev.source]),
            )
            pre_dst = NodeState(
                memory=self._memories[ev.destination].copy(),
                last_timestamp=float(self._timestamps[ev.destination]),
            )
            ev_trace: EventTrace | None = None
            cand_wids = list(self._writer_ids)
            if self._is_nbr_kernel:
                s_nbrs = self.store.recent_neighbors(
                    ev.source, pos - 1, self.config.top_k, edge_type=self.config.query_edge_type
                )
                d_nbrs = self.store.recent_neighbors(
                    ev.destination, pos - 1, self.config.top_k, edge_type=self.config.query_edge_type
                )
                new_src, new_dst, ev_trace = run_nbr_step_with_trace(
                    self.kernel,  # type: ignore[arg-type]
                    ev,
                    self._memories,
                    self._timestamps,
                    self._writer_ids,
                    s_nbrs,
                    d_nbrs,
                    top_k=self.config.top_k,
                    edge_type=self.config.query_edge_type,
                )
                cand_wids[ev.source] = event_writer_id(ev.position, 0)
                cand_wids[ev.destination] = event_writer_id(ev.position, 1)
            else:
                new_src, new_dst = self.kernel.transition(ev, pre_src, pre_dst)

            cand_mem = self._memories.copy()
            cand_ts = self._timestamps.copy()
            cand_mem[ev.source] = new_src.memory
            cand_ts[ev.source] = new_src.last_timestamp
            cand_mem[ev.destination] = new_dst.memory
            cand_ts[ev.destination] = new_dst.last_timestamp

            # Check if anchor rollover is due: keep anchor_cut <= max(0, W - H)
            target_anchor = max(0, pos - self.config.horizon_h)
            rollover_anchor = (target_anchor - st.anchor_cut) >= self.config.anchor_rollover_chunk
            new_anchor_cut = st.anchor_cut
            new_anchor_mem: np.ndarray | None = None
            new_anchor_ts: np.ndarray | None = None
            new_anchor_wids: list[WriterId] | None = None
            if rollover_anchor and st.anchor_manifest_id is not None:
                a_mem, a_ts, _ = self.store.load_manifest_state(st.anchor_manifest_id, self.config)
                if self._is_nbr_kernel:
                    a_wids = (
                        self.store.load_manifest_writer_ids(st.anchor_manifest_id, self.config.num_nodes)
                        or self.store.load_writer_ids(self.config.num_nodes, table="prov_anchor_writer_ids")
                        or [initial_writer_id(n) for n in range(self.config.num_nodes)]
                    )
                    all_through_target = self.store.read_range(-10**12, target_anchor)
                    new_anchor_mem, new_anchor_ts, new_anchor_wids = replay_nbr_prefix_state(
                        self.kernel,  # type: ignore[arg-type]
                        num_nodes=self.config.num_nodes,
                        events=all_through_target,
                        cutoff=target_anchor,
                        top_k=self.config.top_k,
                        query_edge_type=self.config.query_edge_type,
                        initial_memories=a_mem,
                        initial_timestamps=a_ts,
                        initial_writer_ids=a_wids,
                        start_after=st.anchor_cut,
                    )
                else:
                    span = self.store.read_range(st.anchor_cut + 1, target_anchor)
                    new_anchor_mem, new_anchor_ts, _ = replay_events_in_memory(
                        self.kernel, a_mem, a_ts, span
                    )
                new_anchor_cut = target_anchor

            with self.store.write_transaction(on_uncertain_commit=self._mark_degraded):
                self.store.insert_event(ev)

                # Journal entry for LateGraph-style dense rolling journal policy
                new_journal_min = st.journal_min_cut
                if self.config.policy == "dense_journal":
                    self.store.upsert_journal_entry(
                        ev,
                        pre_src,
                        pre_dst,
                        new_src,
                        new_dst,
                        st.active_epoch,
                        index_enabled=self.config.journal_index_enabled,
                    )
                    if new_journal_min is None:
                        new_journal_min = pos

                # Anchor rollover update
                new_anchor_mid = st.anchor_manifest_id
                if rollover_anchor and new_anchor_mem is not None and new_anchor_ts is not None:
                    old_anchor_mid = st.anchor_manifest_id
                    new_anchor_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                        cut=new_anchor_cut,
                        epoch=st.active_epoch,
                        kind="anchor",
                        memories=new_anchor_mem,
                        timestamps=new_anchor_ts,
                        config=self.config,
                    )
                    if self._is_nbr_kernel and new_anchor_wids is not None:
                        self.store.save_manifest_writer_ids(new_anchor_mid, new_anchor_wids)
                        self.store.save_writer_ids(new_anchor_wids, table="prov_anchor_writer_ids")
                        self.store.prune_prov_blocks_below_cut(new_anchor_cut)
                    # Prune old anchor and superseded checkpoints
                    self.store.retire_manifests_before_cut(new_anchor_cut, keep_anchor_id=new_anchor_mid)
                    if old_anchor_mid is not None and old_anchor_mid != new_anchor_mid:
                        self.store.conn.execute(
                            "UPDATE service_state SET anchor_manifest_id = ? WHERE id = 1",
                            (new_anchor_mid,),
                        )
                        self.store.delete_manifest(old_anchor_mid)
                    if self.config.policy == "dense_journal":
                        self.store.prune_journal_below(new_anchor_cut + 1)
                        new_journal_min = self.store.get_journal_min_pos()

                # Periodic checkpoint snapshot (for all durable policies except unsafe_live)
                old_head_mid = st.head_manifest_id
                reuse_map: dict[int, int] = {}
                if old_head_mid is not None and self.config.policy in (
                    "sparse_selective",
                    "sparse_selective_value",
                    "sparse_replay",
                    "dense_journal",
                ):
                    old_frag_map = self.store.get_manifest_fragment_map(old_head_mid)
                    dirty_shards = {
                        self.config.shard_of(ev.source),
                        self.config.shard_of(ev.destination),
                    }
                    reuse_map = {
                        sid: fid for sid, fid in old_frag_map.items() if sid not in dirty_shards
                    }

                if (
                    self.config.policy != "unsafe_live"
                    and self.config.checkpoint_interval > 0
                    and pos % self.config.checkpoint_interval == 0
                ):
                    ckpt_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                        cut=pos,
                        epoch=st.active_epoch,
                        kind="checkpoint",
                        memories=cand_mem,
                        timestamps=cand_ts,
                        config=self.config,
                        reuse_fragment_map=reuse_map,
                    )
                    if self._is_nbr_kernel:
                        self.store.save_manifest_writer_ids(ckpt_mid, cand_wids)
                else:
                    ckpt_mid = None

                # Publish updated head manifest (in unsafe_live mode, intentionally freeze old checkpoint
                # after the first checkpoint so deletion resurrection can be demonstrated cleanly!)
                if self.config.policy == "unsafe_live":
                    new_head_mid = old_head_mid
                    if new_head_mid is None:
                        new_head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                            cut=pos,
                            epoch=st.active_epoch,
                            kind="head",
                            memories=cand_mem,
                            timestamps=cand_ts,
                            config=self.config,
                        )
                    else:
                        # Update head manifest during normal ingest (BEFORE deletion)
                        new_head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                            cut=pos,
                            epoch=st.active_epoch,
                            kind="head",
                            memories=cand_mem,
                            timestamps=cand_ts,
                            config=self.config,
                        )
                        if old_head_mid != new_head_mid:
                            self.store.conn.execute(
                                "UPDATE service_state SET head_manifest_id = ? WHERE id = 1",
                                (new_head_mid,),
                            )
                            self.store.delete_manifest(old_head_mid)
                    replay_on_restart = 0
                else:
                    # For durable policies, reuse checkpoint fragments if we just wrote one at pos
                    head_reuse = (
                        self.store.get_manifest_fragment_map(ckpt_mid)
                        if ckpt_mid is not None
                        else reuse_map
                    )
                    new_head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                        cut=pos,
                        epoch=st.active_epoch,
                        kind="head",
                        memories=cand_mem,
                        timestamps=cand_ts,
                        config=self.config,
                        reuse_fragment_map=head_reuse,
                    )
                    if old_head_mid is not None and old_head_mid != new_head_mid:
                        self.store.conn.execute(
                            "UPDATE service_state SET head_manifest_id = ? WHERE id = 1",
                            (new_head_mid,),
                        )
                        self.store.delete_manifest(old_head_mid)
                    replay_on_restart = 0

                self.store.conn.execute(
                    """
                    UPDATE service_state
                    SET head_position = ?, next_position = ?,
                        last_timestamp = ?, last_event_id = ?,
                        anchor_cut = ?, anchor_manifest_id = ?, head_manifest_id = ?,
                        replay_on_restart = ?, journal_min_cut = ?
                    WHERE id = 1
                    """,
                    (
                        pos,
                        pos + 1,
                        float(ev.timestamp),
                        ev.event_id,
                        new_anchor_cut,
                        new_anchor_mid,
                        new_head_mid,
                        replay_on_restart,
                        new_journal_min,
                    ),
                )

                if self._is_nbr_kernel:
                    self.store.save_writer_ids(cand_wids, table="prov_writer_ids")

                # Track open block buffer for provenance_blocks policies; emit only COMPLETE blocks
                pending_reset = False
                if self.config.policy in ("provenance_blocks", "provenance_blocks_noreuse") and ev_trace is not None:
                    bid = block_id_for_position(pos, self.config.block_size_l)
                    lo, hi = block_span(bid, self.config.block_size_l)
                    if self._pending_block_id != bid:
                        self._pending_block_id = bid
                        self._pending_block_events = []
                        self._pending_block_traces = []
                    self._pending_block_events.append(ev)
                    self._pending_block_traces.append(ev_trace)
                    if pos == hi:
                        # Only write if the entire span started cleanly at lo and is strictly above anchor
                        if lo > new_anchor_cut and self._pending_block_events[0].position == lo:
                            brec = build_block_record(
                                block_id=bid,
                                block_size_l=self.config.block_size_l,
                                kernel_id=self.kernel.model_id,
                                feature_dim=self.config.feature_dim,
                                top_k=self.config.top_k,
                                query_edge_type=self.config.query_edge_type,
                                epoch=st.active_epoch,
                                complete=True,
                                block_events=self._pending_block_events,
                                traces=self._pending_block_traces,
                            )
                            self.store.upsert_prov_block(brec, st.active_epoch, codec=self.config.block_codec)
                        pending_reset = True

                # Enforce budget B
                if self.config.policy in NBR_POLICIES:
                    within, _ = self.store.enforce_prov_budget(
                        budget_b=self.config.budget_b,
                        anchor_manifest_id=new_anchor_mid,
                        protect_head_id=new_head_mid,
                        current_epoch=st.active_epoch,
                        provenance_budget_frac=self.config.provenance_budget_frac,
                    )
                else:
                    eviction_strategy = "value" if self.config.policy == "sparse_selective_value" else "fifo"
                    within, _ = self.store.enforce_budget(
                        budget_b=self.config.budget_b,
                        anchor_manifest_id=new_anchor_mid,
                        protect_head_id=new_head_mid,
                        current_epoch=st.active_epoch,
                        eviction_strategy=eviction_strategy,
                    )
                if not within and new_head_mid is not None and self.config.policy != "unsafe_live":
                    self.store.conn.execute(
                        "UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1"
                    )
                    self.store.delete_manifest(new_head_mid)
                    self.store.gc_orphan_fragments()
                    new_head_mid = None

                if self.config.policy != "unsafe_live":
                    post_check = self.store.measure_budget(self.config.budget_b, include_common_bytes=False)
                    if not post_check.within_budget:
                        raise BudgetInfeasibleError(
                            f"Append commit exceeds hard budget B={self.config.budget_b} "
                            f"({post_check.total_repair_bytes} bytes required)"
                        )
                if self.fault_hook is not None:
                    self.fault_hook("after_append_sql_staged")

            self._degraded = True
            if self.fault_hook is not None:
                self.fault_hook("after_append_commit_before_install")
            self._memories = cand_mem
            self._timestamps = cand_ts
            if self._is_nbr_kernel:
                self._writer_ids = cand_wids
            if pending_reset:
                self._pending_block_id = None
                self._pending_block_events = []
                self._pending_block_traces = []
            self._head_position = pos
            self._last_timestamp = ev.timestamp
            self._last_event_id = ev.event_id
            self._anchor_cut = new_anchor_cut
            self._anchor_manifest_id = new_anchor_mid
            self._head_manifest_id = new_head_mid
            self._journal_min_cut = self.store.get_journal_min_pos() if self.config.policy == "dense_journal" else None
            self._degraded = False
            return ev

    # ------------------------------------------------------------------
    # Deletion (atomic transactional repair + unsafe demo control)
    # ------------------------------------------------------------------

    def delete(self, request_id: str, event_ids: list[str] | str) -> DeleteResult:
        """Delete one or more post-deployment events with idempotent durable receipt."""
        t0 = time.perf_counter()
        if isinstance(event_ids, str):
            targets = [event_ids]
        else:
            targets = list(event_ids)
        if not targets:
            raise ValueError("event_ids must be non-empty")
        canonical_ids = sorted(set(str(eid) for eid in targets))
        fp = fingerprint_targets(canonical_ids)

        with self._gate:
            self._assert_recovered()
            st = self.store.get_service_state()

            # 1. Idempotency lookup
            existing = self.store.get_receipt(request_id)
            if existing is not None:
                receipt, stored_fp, expires_at = existing
                if stored_fp != fp:
                    raise RequestConflictError(
                        f"request_id={request_id!r} already committed for different targets"
                    )
                if st.active_epoch > expires_at:
                    expired = Receipt(
                        request_id=request_id,
                        status="expired",
                        event_ids=canonical_ids,
                        positions=[],
                        epoch=st.active_epoch,
                        head=st.head_position,
                    )
                    return DeleteResult(
                        receipt=expired,
                        metrics=RepairMetrics(policy=self.config.policy),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        budget=self.store.measure_budget(self.config.budget_b),
                        replayed_receipt=True,
                    )
                return DeleteResult(
                    receipt=receipt,
                    metrics=RepairMetrics(policy=self.config.policy),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    budget=self.store.measure_budget(self.config.budget_b),
                    replayed_receipt=True,
                )

            # 2. Validate targets and deletion window H
            resolved_events: list[Event] = []
            missing_ids: list[str] = []
            out_of_window_ids: list[str] = []
            for eid in canonical_ids:
                ev = self.store.get_event_by_id(eid)
                if ev is None:
                    missing_ids.append(eid)
                    continue
                if not ev.is_post_deploy or not is_position_eligible(
                    ev.position, st.head_position, self.config.horizon_h
                ):
                    out_of_window_ids.append(eid)
                    continue
                resolved_events.append(ev)

            if missing_ids or out_of_window_ids:
                if out_of_window_ids:
                    status = "out_of_window"
                else:
                    # Distinguish already-deleted events (from retained receipts) vs never-existed.
                    del_epochs = [self.store.find_receipt_for_deleted_event_id(eid) for eid in missing_ids]
                    status = "already_deleted" if all(ep is not None for ep in del_epochs) else "not_found"
                    out_ep = max((int(ep) for ep in del_epochs if ep is not None), default=st.active_epoch)
                # Do not persist unbounded receipts for no-op rejected lookups so callers
                # cannot exhaust logical repair budget B via not_found/out_of_window spam.
                rec = Receipt(
                    request_id=request_id,
                    status=status,
                    event_ids=canonical_ids,
                    positions=[e.position for e in resolved_events],
                    epoch=out_ep if status == "already_deleted" else st.active_epoch,
                    head=st.head_position,
                )
                return DeleteResult(
                    receipt=rec,
                    metrics=RepairMetrics(policy=self.config.policy),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    budget=self.store.measure_budget(self.config.budget_b),
                )

            target_positions = {e.position for e in resolved_events}
            target_pos_sorted = sorted(target_positions)
            earliest_pos = target_pos_sorted[0]
            new_epoch = st.active_epoch + 1

            if self.fault_hook is not None:
                self.fault_hook("before_prepare")

            # 3. Prepare candidate state using active policy (events still intact in DB until commit!)
            journal_updates: list[JournalUpdate] = []
            if self.config.policy == "unsafe_live":
                # Deliberate bug for demo control: repair live memory via replay, remove row,
                # DO NOT update or retire the stale checkpoint manifest!
                cand_mem, cand_ts, reuse_map, metrics = plan_full_replay(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    fault_hook=self.fault_hook,
                )
                rec = Receipt(
                    request_id=request_id,
                    status="deleted",
                    event_ids=canonical_ids,
                    positions=target_pos_sorted,
                    epoch=new_epoch,
                    head=st.head_position,
                    fallback_reason="unsafe_live_no_checkpoint_update",
                )
                with self.store.write_transaction(on_uncertain_commit=self._mark_degraded):
                    self.store.delete_event_rows(target_pos_sorted)
                    self.store.write_receipt(
                        rec, current_epoch=new_epoch, retry_ttl_epochs=self.config.retry_ttl_epochs
                    )
                    # Intentionally leave active_epoch and stale head_manifest_id unchanged!
                self._memories = cand_mem
                self._timestamps = cand_ts
                return DeleteResult(
                    receipt=rec,
                    metrics=metrics,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    budget=self.store.measure_budget(self.config.budget_b),
                )

            if self.config.policy == "periodic_replay":
                cand_mem, cand_ts, reuse_map, metrics = plan_full_replay(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    fault_hook=self.fault_hook,
                    reuse_unchanged_shards=False,
                )
            elif self.config.policy == "sparse_replay":
                cand_mem, cand_ts, reuse_map, metrics = plan_full_replay(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    fault_hook=self.fault_hook,
                    reuse_unchanged_shards=True,
                    old_head_manifest_id=st.head_manifest_id,
                )
            elif self.config.policy in ("sparse_selective", "sparse_selective_value"):
                cand_mem, cand_ts, reuse_map, metrics = plan_selective_repair(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    old_head_manifest_id=st.head_manifest_id,
                    fault_hook=self.fault_hook,
                    base_memories=self._memories,
                    base_timestamps=self._timestamps,
                )
            elif self.config.policy == "dense_journal":
                cand_mem, cand_ts, reuse_map, journal_updates, metrics = plan_dense_journal_repair(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    old_head_manifest_id=st.head_manifest_id,
                    journal_min_cut=st.journal_min_cut,
                    fault_hook=self.fault_hook,
                )
            elif self.config.policy in NBR_POLICIES:
                # Choose newest valid clean checkpoint <= min(earliest_pos - 1, head) with saved writer_ids
                start_cut = st.anchor_cut
                start_mid = st.anchor_manifest_id
                cand_cuts: list[int] = []
                retired_cuts: list[int] = []
                start_wids = (
                    self.store.load_manifest_writer_ids(st.anchor_manifest_id, self.config.num_nodes)
                    or self.store.load_writer_ids(self.config.num_nodes, table="prov_anchor_writer_ids")
                    or [initial_writer_id(n) for n in range(self.config.num_nodes)]
                )
                for m in self.store.list_valid_manifests(kind="checkpoint"):
                    if m.cut >= earliest_pos:
                        retired_cuts.append(int(m.cut))
                    if st.anchor_cut < m.cut <= earliest_pos - 1 and m.cut >= start_cut:
                        mw = self.store.load_manifest_writer_ids(m.manifest_id, self.config.num_nodes)
                        if mw is not None:
                            cand_cuts.append(int(m.cut))
                            start_cut = m.cut
                            start_mid = m.manifest_id
                            start_wids = mw
                s_mem, s_ts, s_bytes = self.store.load_manifest_state(start_mid, self.config)
                all_surv = [
                    e for e in self.store.read_range(-10**12, st.head_position)
                    if e.position not in target_positions
                ]
                prefix_ev = [e for e in all_surv if e.position <= 0]
                post_ev = [e for e in all_surv if e.position > 0]
                stored_blocks = (
                    self.store.load_prov_blocks()
                    if self.config.policy in ("provenance_blocks", "provenance_blocks_noreuse")
                    else {}
                )
                renewed_snaps: list[tuple[int, np.ndarray, np.ndarray, list[WriterId]]] = []
                t_plan0 = time.perf_counter()
                cand_mem, cand_ts, cand_wids, blocks_upsert, blocks_invalid, bmetrics = plan_nbr_block_repair(
                    kernel=self.kernel,  # type: ignore[arg-type]
                    num_nodes=self.config.num_nodes,
                    prefix_events=prefix_ev,
                    post_events=post_ev,
                    start_cut=start_cut,
                    start_memories=s_mem,
                    start_timestamps=s_ts,
                    start_writer_ids=start_wids,
                    head_position=st.head_position,
                    incoming_epoch=st.active_epoch,
                    new_epoch=new_epoch,
                    stored_blocks=stored_blocks,
                    block_size_l=self.config.block_size_l,
                    top_k=self.config.top_k,
                    query_edge_type=self.config.query_edge_type,
                    reuse_enabled=(self.config.policy == "provenance_blocks"),
                    record_new_blocks=(self.config.policy in ("provenance_blocks", "provenance_blocks_noreuse")),
                    work_limit=self.config.work_limit,
                    policy_label=self.config.policy,
                    fault_hook=self.fault_hook,
                    checkpoint_interval=self.config.checkpoint_interval,
                    renew_checkpoints=self.config.checkpoint_refresh,
                    out_renewed_checkpoints=renewed_snaps,
                )
                bmetrics.candidate_cuts = sorted(cand_cuts)
                bmetrics.ckpts_retired = sorted(retired_cuts)
                self._last_block_metrics = bmetrics
                reuse_map = {}
                metrics = RepairMetrics(
                    policy=self.config.policy,
                    neural_updates=bmetrics.transitions_executed,
                    events_scanned=bmetrics.queries_validated + bmetrics.transitions_executed,
                    affected_nodes=bmetrics.blocks_replayed,
                    states_reused=bmetrics.events_in_reused_blocks,
                    states_recomputed=bmetrics.transitions_executed * 2,
                    bytes_loaded=s_bytes + bmetrics.bytes_loaded,
                    fallback_reason=bmetrics.fallback_reason,
                    work_limit_exceeded=bmetrics.work_limit_exceeded,
                    forward_scan_ms=bmetrics.selector_validation_ms,
                    reconstruct_ms=(time.perf_counter() - t_plan0) * 1000.0,
                )
            else:
                raise ValueError(f"Unsupported policy: {self.config.policy}")

            rec = Receipt(
                request_id=request_id,
                status="deleted",
                event_ids=canonical_ids,
                positions=target_pos_sorted,
                epoch=new_epoch,
                head=st.head_position,
                fallback_reason=metrics.fallback_reason,
            )

            # 4. Atomic SQLite commit: remove rows, retire stale snapshots, write new head, publish epoch + receipt
            t_commit_total0 = time.perf_counter()
            checkpoint_io_ms = 0.0
            repaired_head_persisted = True
            bytes_written = 0
            frags_reused = 0
            frags_written = 0
            new_head_mid: int | None = None
            with self.store.write_transaction(on_uncertain_commit=self._mark_degraded):
                self.store.delete_event_rows(target_pos_sorted)
                for pos in target_pos_sorted:
                    self.store.write_tombstone(pos, new_epoch)

                if self.config.policy == "dense_journal":
                    self.store.delete_journal_positions(target_pos_sorted)
                    if metrics.fallback_reason is not None:
                        # On any fallback (journal_evicted, journal_gap, work_limit, missing_head_manifest),
                        # purge all journal entries >= earliest_pos so no tainted pre/post state survives.
                        self.store.prune_journal_from(earliest_pos)
                    else:
                        for ju in journal_updates:
                            bytes_written += self.store.upsert_journal_entry(
                                ju.event,
                                ju.pre_src,
                                ju.pre_dst,
                                ju.post_src,
                                ju.post_dst,
                                new_epoch,
                                index_enabled=self.config.journal_index_enabled,
                            )

                # Null out head_manifest_id before retiring old manifests so FK constraints hold cleanly
                self.store.conn.execute(
                    "UPDATE service_state SET head_manifest_id = NULL WHERE id = 1"
                )

                # Write new head manifest first (so clean shards reused from old head are still referenced!)
                t_io0 = time.perf_counter()
                new_head_mid, frags_reused, frags_written, snap_bw, _ = self.store.write_snapshot_manifest(
                    cut=st.head_position,
                    epoch=new_epoch,
                    kind="head",
                    memories=cand_mem,
                    timestamps=cand_ts,
                    config=self.config,
                    reuse_fragment_map=reuse_map,
                )
                bytes_written += snap_bw

                # Retire ALL older non-anchor manifests with cut >= earliest_pos (never touch new_head_mid!)
                self.store.conn.execute(
                    """
                    DELETE FROM manifests
                    WHERE kind != 'anchor' AND cut >= ? AND manifest_id != ?
                    """,
                    (earliest_pos, new_head_mid),
                )
                self.store.gc_orphan_fragments()
                checkpoint_io_ms = (time.perf_counter() - t_io0) * 1000.0

                renewed_mids: list[tuple[int, int]] = []
                if self.config.policy in NBR_POLICIES:
                    self.store.save_writer_ids(cand_wids, table="prov_writer_ids")
                    self.store.save_manifest_writer_ids(new_head_mid, cand_wids)
                    if self.config.checkpoint_refresh and renewed_snaps:
                        t_rn0 = time.perf_counter()
                        for rcut, rmem, rts, rwids in renewed_snaps:
                            rc_mid, _, _, rc_bw, _ = self.store.write_snapshot_manifest(
                                cut=rcut,
                                epoch=new_epoch,
                                kind="checkpoint",
                                memories=rmem,
                                timestamps=rts,
                                config=self.config,
                            )
                            self.store.save_manifest_writer_ids(rc_mid, rwids)
                            bytes_written += rc_bw
                            renewed_mids.append((rc_mid, rcut))
                        rn_ms = (time.perf_counter() - t_rn0) * 1000.0
                        checkpoint_io_ms += rn_ms
                        if self._last_block_metrics is not None:
                            self._last_block_metrics.renewal_io_ms = rn_ms
                    if self.config.policy in ("provenance_blocks", "provenance_blocks_noreuse"):
                        # Delete invalid/obsolete blocks from affected range and upsert promoted/fresh records
                        self.store.delete_prov_blocks(blocks_invalid)
                        for _bid, brec in blocks_upsert.items():
                            self.store.upsert_prov_block(brec, new_epoch, codec=self.config.block_codec)
                        # Any stale blocks from prior epochs NOT re-promoted must be retired!
                        self.store.conn.execute(
                            "DELETE FROM prov_blocks WHERE epoch != ?",
                            (new_epoch,),
                        )

                self.store.write_receipt(
                    rec, current_epoch=new_epoch, retry_ttl_epochs=self.config.retry_ttl_epochs
                )

                new_jmin = (
                    self.store.get_journal_min_pos()
                    if self.config.policy == "dense_journal"
                    else None
                )
                self.store.conn.execute(
                    """
                    UPDATE service_state
                    SET active_epoch = ?, head_manifest_id = ?, replay_on_restart = 0, journal_min_cut = ?
                    WHERE id = 1
                    """,
                    (new_epoch, new_head_mid, new_jmin),
                )

                # Enforce budget B
                if self.config.policy in NBR_POLICIES:
                    within, _ = self.store.enforce_prov_budget(
                        budget_b=self.config.budget_b,
                        anchor_manifest_id=st.anchor_manifest_id,
                        protect_head_id=new_head_mid,
                        current_epoch=new_epoch,
                        provenance_budget_frac=self.config.provenance_budget_frac,
                    )
                    if renewed_mids and self._last_block_metrics is not None:
                        surv_mids = {
                            int(r["manifest_id"])
                            for r in self.store.conn.execute(
                                "SELECT manifest_id FROM manifests WHERE valid = 1"
                            ).fetchall()
                        }
                        self._last_block_metrics.ckpts_renewed_kept = [
                            rcut for rmid, rcut in renewed_mids if rmid in surv_mids
                        ]
                        self._last_block_metrics.ckpts_renewed_evicted = [
                            rcut for rmid, rcut in renewed_mids if rmid not in surv_mids
                        ]
                    if self._last_block_metrics is not None:
                        self._last_block_metrics.writer_id_bytes = self.store.measure_budget(
                            self.config.budget_b, include_common_bytes=False
                        ).writer_id_bytes
                else:
                    eviction_strategy = "value" if self.config.policy == "sparse_selective_value" else "fifo"
                    within, _ = self.store.enforce_budget(
                        budget_b=self.config.budget_b,
                        anchor_manifest_id=st.anchor_manifest_id,
                        protect_head_id=new_head_mid,
                        current_epoch=new_epoch,
                        eviction_strategy=eviction_strategy,
                    )
                if not within:
                    # First drop optional head snapshot (preserving replay-on-restart),
                    # then evict oldest receipts (tombstones preserve erasure truth, I6)
                    # without lengthening the active receipt string before the budget check.
                    repaired_head_persisted = False
                    fb_reason = metrics.fallback_reason or "budget_replay_on_restart"
                    self.store.conn.execute(
                        "UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1"
                    )
                    self.store.delete_manifest(new_head_mid)
                    self.store.gc_orphan_fragments()
                    new_head_mid = None
                    if not self.store.measure_budget(self.config.budget_b, include_common_bytes=False).within_budget:
                        self.store.evict_oldest_receipts_for_budget(
                            self.config.budget_b, keep_request_id=request_id
                        )
                    rec = Receipt(
                        request_id=request_id,
                        status="deleted",
                        event_ids=canonical_ids,
                        positions=target_pos_sorted,
                        epoch=new_epoch,
                        head=st.head_position,
                        fallback_reason=fb_reason,
                    )
                    if self.store.measure_budget(self.config.budget_b, include_common_bytes=False).within_budget:
                        self.store.write_receipt(
                            rec, current_epoch=new_epoch, retry_ttl_epochs=self.config.retry_ttl_epochs
                        )
                        if not self.store.measure_budget(self.config.budget_b, include_common_bytes=False).within_budget:
                            # Revert receipt fallback_reason bloat if it tips over tight B
                            rec = Receipt(
                                request_id=request_id,
                                status="deleted",
                                event_ids=canonical_ids,
                                positions=target_pos_sorted,
                                epoch=new_epoch,
                                head=st.head_position,
                                fallback_reason=metrics.fallback_reason,
                            )
                            self.store.write_receipt(
                                rec, current_epoch=new_epoch, retry_ttl_epochs=self.config.retry_ttl_epochs
                            )
                            self.store.evict_oldest_receipts_for_budget(
                                self.config.budget_b, keep_request_id=request_id
                            )

                post_check = self.store.measure_budget(self.config.budget_b, include_common_bytes=False)
                if not post_check.within_budget:
                    raise BudgetInfeasibleError(
                        f"Delete commit exceeds hard budget B={self.config.budget_b} "
                        f"({post_check.total_repair_bytes} bytes required for mandatory state+receipt)"
                    )

                if self.fault_hook is not None:
                    self.fault_hook("after_sql_staged")
                if self.fault_hook is not None:
                    self.fault_hook("during_commit")

            commit_ms = (time.perf_counter() - t_commit_total0) * 1000.0

            self._degraded = True
            if self.fault_hook is not None:
                self.fault_hook("after_commit_before_install")

            # 5. Install committed state into live memory under the same gate
            self._memories = cand_mem
            self._timestamps = cand_ts
            if self._is_nbr_kernel:
                self._writer_ids = cand_wids
                self._pending_block_id = None
                self._pending_block_events = []
                self._pending_block_traces = []
            self._active_epoch = new_epoch
            self._head_manifest_id = new_head_mid
            self._journal_min_cut = (
                self.store.get_journal_min_pos() if self.config.policy == "dense_journal" else None
            )
            self._degraded = False

            if self.fault_hook is not None:
                self.fault_hook("after_commit_before_reply")

            final_metrics = RepairMetrics(
                policy=metrics.policy,
                neural_updates=metrics.neural_updates,
                events_scanned=metrics.events_scanned,
                affected_nodes=metrics.affected_nodes,
                states_reused=metrics.states_reused,
                states_recomputed=metrics.states_recomputed,
                fragments_reused=frags_reused if repaired_head_persisted else 0,
                fragments_written=frags_written if repaired_head_persisted else 0,
                bytes_loaded=metrics.bytes_loaded,
                bytes_written=bytes_written if repaired_head_persisted else 0,
                peak_transient_bytes=metrics.peak_transient_bytes,
                fallback_reason=rec.fallback_reason,
                work_limit_exceeded=metrics.work_limit_exceeded,
                repaired_head_persisted=repaired_head_persisted,
                forward_scan_ms=metrics.forward_scan_ms,
                reconstruct_ms=metrics.reconstruct_ms,
                checkpoint_io_ms=checkpoint_io_ms,
                commit_ms=commit_ms,
            )
            budget = self.store.measure_budget(self.config.budget_b)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return DeleteResult(
                receipt=rec,
                metrics=final_metrics,
                latency_ms=latency_ms,
                budget=budget,
            )

    # ------------------------------------------------------------------
    # Scoring & inspection
    # ------------------------------------------------------------------

    def predict(self, source: int, destination: int, query_timestamp: float, *, edge_type: str = "all") -> float:
        with self._gate:
            self._assert_recovered()
            if hasattr(self.kernel, "score_with_attn"):
                all_mems = [self._memories[n] for n in range(self.config.num_nodes)]
                all_ts = [float(self._timestamps[n]) for n in range(self.config.num_nodes)]
                nbrs = {
                    source: self.store.recent_neighbors(source, self._head_position, self.config.top_k, edge_type=edge_type),
                    destination: self.store.recent_neighbors(destination, self._head_position, self.config.top_k, edge_type=edge_type),
                }
                sc, _, _, _ = self.kernel.score_with_attn(
                    src_id=source,
                    dst_id=destination,
                    all_memories=all_mems,
                    all_timestamps=all_ts,
                    all_neighbors=nbrs,
                    query_timestamp=float(query_timestamp),
                    head_position=self._head_position,
                    epoch=self._active_epoch,
                    top_k=self.config.top_k,
                )
                return float(sc)
            s_state = NodeState(
                memory=self._memories[source].copy(),
                last_timestamp=float(self._timestamps[source]),
            )
            d_state = NodeState(
                memory=self._memories[destination].copy(),
                last_timestamp=float(self._timestamps[destination]),
            )
            s_nbrs = self.store.recent_neighbors(source, self._head_position, self.config.top_k, edge_type=edge_type)
            d_nbrs = self.store.recent_neighbors(destination, self._head_position, self.config.top_k, edge_type=edge_type)
            return self.kernel.score(s_state, d_state, s_nbrs, d_nbrs, float(query_timestamp))

    def snapshot_state(self, probes: list[Probe] | None = None) -> StateSnapshot:
        with self._gate:
            self._assert_recovered()
            nbrs = self.store.all_recent_neighbors(
                self.config.num_nodes, self._head_position, self.config.top_k
            )
            scores: dict[tuple[int, int, float], float] = {}
            if probes:
                if hasattr(self.kernel, "score_with_attn"):
                    all_mems = [self._memories[n] for n in range(self.config.num_nodes)]
                    all_ts = [float(self._timestamps[n]) for n in range(self.config.num_nodes)]
                    for p in probes:
                        sc, _, _, _ = self.kernel.score_with_attn(
                            src_id=p.source,
                            dst_id=p.destination,
                            all_memories=all_mems,
                            all_timestamps=all_ts,
                            all_neighbors=nbrs,
                            query_timestamp=float(p.timestamp),
                            head_position=self._head_position,
                            epoch=self._active_epoch,
                            top_k=self.config.top_k,
                        )
                        scores[(p.source, p.destination, p.timestamp)] = float(sc)
                else:
                    for p in probes:
                        s_state = NodeState(
                            memory=self._memories[p.source].copy(),
                            last_timestamp=float(self._timestamps[p.source]),
                        )
                        d_state = NodeState(
                            memory=self._memories[p.destination].copy(),
                            last_timestamp=float(self._timestamps[p.destination]),
                        )
                        scores[(p.source, p.destination, p.timestamp)] = self.kernel.score(
                            s_state,
                            d_state,
                            nbrs.get(p.source, []),
                            nbrs.get(p.destination, []),
                            float(p.timestamp),
                        )
            return StateSnapshot(
                memories=np.array(self._memories, dtype=np.float32, copy=True),
                timestamps=np.array(self._timestamps, dtype=np.float64, copy=True),
                neighbors=nbrs,
                probe_scores=scores,
                head_position=self._head_position,
                epoch=self._active_epoch,
            )

    def snapshot_nbr_state(self, probes: list[Probe] | None = None) -> NbrOracleState:
        """Capture exact state including stable writer_ids for strict independent oracle checks."""
        with self._gate:
            self._assert_recovered()
            nbrs = self.store.all_recent_neighbors(
                self.config.num_nodes, self._head_position, self.config.top_k, edge_type=self.config.query_edge_type
            )
            scores: dict[tuple[int, int, float], float] = {}
            if probes:
                for p in probes:
                    s_state = NodeState(self._memories[p.source].copy(), float(self._timestamps[p.source]))
                    d_state = NodeState(self._memories[p.destination].copy(), float(self._timestamps[p.destination]))
                    scores[(p.source, p.destination, float(p.timestamp))] = float(
                        self.kernel.score(
                            s_state, d_state, nbrs.get(p.source, []), nbrs.get(p.destination, []), float(p.timestamp)
                        )
                    )
            return NbrOracleState(
                memories=np.array(self._memories, dtype=np.float32, copy=True),
                timestamps=np.array(self._timestamps, dtype=np.float64, copy=True),
                writer_ids=tuple(self._writer_ids),
                neighbors=nbrs,
                probe_scores=scores,
                head_position=self._head_position,
            )

    def budget_breakdown(self) -> BudgetBreakdown:
        return self.store.measure_budget(self.config.budget_b)
