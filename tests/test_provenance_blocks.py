"""Stage 1–4 acceptance tests for neighborhood-dependent kernel, independent oracle,
evictable block provenance (provenance_blocks), budget B, and barrier SIGKILL recovery.
"""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from erasure.concurrency import ConcurrentErasureService
from erasure.nbr_kernel import (
    FrozenNbrTGNKernel,
    NbrToyKernel,
    train_nbr_tgn,
)
from erasure.nbr_oracle import (
    NbrOracleState,
    compare_nbr_states,
    independent_nbr_replay,
    make_indirect_input_fixture,
    make_selection_change_fixture,
)
from erasure.service import ErasureService
from erasure.store import SQLiteStore
from erasure.tgn import configure_deterministic_cpu
from erasure.toy import ToyKernel
from erasure.types import (
    BudgetInfeasibleError,
    Event,
    IncompatibleModelError,
    Probe,
    RequestConflictError,
    ServiceConfig,
)


def _stream_events(n: int, num_nodes: int, feat_dim: int, seed: int = 17, *, edge_types: tuple[str, ...] = ("all",)) -> list[Event]:
    rng = np.random.default_rng(seed)
    out: list[Event] = []
    for i in range(n):
        pos = i + 1
        s = int(rng.integers(0, num_nodes))
        d = (s + int(rng.integers(1, num_nodes))) % num_nodes
        feat = rng.standard_normal(feat_dim).astype(np.float32)
        et = edge_types[i % len(edge_types)]
        out.append(Event(pos, f"e-{pos:04d}", float(pos), s, d, feat, is_post_deploy=True, edge_type=et))
    return out


# ----------------------------------------------------------------------
# Stage 1: Indirect input, selection change, and oracle falsification
# ----------------------------------------------------------------------


def test_stage1_indirect_input_changes_non_endpoint_update(tmp_path: Path) -> None:
    """Deleting Z-Y changes surviving A-B update via A's neighbor Y, while leaving X-W identical."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=17)
    events, target_eid, num_nodes, probes = make_indirect_input_fixture(feature_dim=4)
    before = independent_nbr_replay(kernel, num_nodes=num_nodes, events=events, probes=probes, record_traces=True)
    after = independent_nbr_replay(kernel, num_nodes=num_nodes, events=events, deleted_ids={target_eid}, probes=probes, record_traces=True)

    # A (node 2) and B (node 3) MUST change because A's neighbor Y changed (Y is neither endpoint of A-B!)
    assert before.memories[2].tobytes() != after.memories[2].tobytes()
    assert before.memories[3].tobytes() != after.memories[3].tobytes()
    # Unrelated X (4) and W (5) MUST stay bitwise identical including writer_ids
    assert before.memories[4].tobytes() == after.memories[4].tobytes()
    assert before.memories[5].tobytes() == after.memories[5].tobytes()
    assert before.writer_ids[4] == after.writer_ids[4] == (4, 0)
    assert before.writer_ids[5] == after.writer_ids[5] == (4, 1)

    # Service agrees bitwise with independent oracle
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=num_nodes,
        memory_dim=4, feature_dim=4, horizon_h=10, budget_b=65536, top_k=2, block_size_l=2,
    )
    svc, _ = ErasureService.create_or_open(tmp_path / "ind.sqlite", kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.delete("d1", target_eid)
    cmp = compare_nbr_states(svc.snapshot_nbr_state(probes), after)
    assert cmp.exact_match, cmp.details
    svc.close()


def test_stage1_selection_change_refills_older_neighbor_at_original_cut(tmp_path: Path) -> None:
    """With k=1, deleting A-X causes A-B to refill A-Y at its original cut and resolve Y's state."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=1, seed=23)
    events, target_eid, num_nodes, probes = make_selection_change_fixture(feature_dim=4)
    before = independent_nbr_replay(kernel, num_nodes=num_nodes, events=events, probes=probes, top_k=1, record_traces=True)
    after = independent_nbr_replay(kernel, num_nodes=num_nodes, events=events, deleted_ids={target_eid}, probes=probes, top_k=1, record_traces=True)

    # At pos 3 (A-B), query for A (node 0) must flip from ev-2-AX to ev-1-AY
    tr_b = [t for t in before.traces if t.event_id == "ev-3-AB"][0]
    tr_a = [t for t in after.traces if t.event_id == "ev-3-AB"][0]
    assert tr_b.queries[0].ordered_nbr_event_ids == ("ev-2-AX",)
    assert tr_a.queries[0].ordered_nbr_event_ids == ("ev-1-AY",)
    assert before.memories[0].tobytes() != after.memories[0].tobytes()

    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=num_nodes,
        memory_dim=4, feature_dim=4, horizon_h=10, budget_b=65536, top_k=1, block_size_l=2,
    )
    svc, _ = ErasureService.create_or_open(tmp_path / "sel.sqlite", kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.delete("d1", target_eid)
    cmp = compare_nbr_states(svc.snapshot_nbr_state(probes), after)
    assert cmp.exact_match, cmp.details
    svc.close()


@pytest.mark.parametrize("field", ["memory", "timestamp", "writer_id", "neighbor", "score"])
def test_stage1_oracle_verifier_rejects_every_altered_field(field: str) -> None:
    """Verifier MUST fail if any single covered field is mutated."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=17)
    events, _, num_nodes, probes = make_indirect_input_fixture(feature_dim=4)
    exp = independent_nbr_replay(kernel, num_nodes=num_nodes, events=events, probes=probes)
    assert compare_nbr_states(exp, exp).exact_match

    mem = exp.memories.copy()
    ts = exp.timestamps.copy()
    wids = list(exp.writer_ids)
    nbrs = {k: list(v) for k, v in exp.neighbors.items()}
    scores = dict(exp.probe_scores)
    if field == "memory":
        mem[0, 0] = np.float32(mem[0, 0] + 1e-4)
    elif field == "timestamp":
        ts[0] += 1.0
    elif field == "writer_id":
        wids[0] = (999, 0)
    elif field == "neighbor":
        nbrs[2] = []
    elif field == "score":
        k0 = next(iter(scores))
        scores[k0] = scores[k0] + 1e-6

    alt = NbrOracleState(mem, ts, tuple(wids), nbrs, scores, exp.head_position)
    assert not compare_nbr_states(alt, exp).exact_match


# ----------------------------------------------------------------------
# Stage 2 & 3: Block reuse, hits/misses, corruption, obsolete epoch, budget B
# ----------------------------------------------------------------------


def test_stage2_mixed_block_hits_misses_and_noreuse_control(tmp_path: Path) -> None:
    """With L=8 and 32 events (4 complete blocks), deleting in block 2 replays blocks 2..3 (or reuses clean blocks after!),
    and noreuse always executes all transitions while matching bitwise."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=31)
    num_nodes = 16
    # Construct disjoint block 3 (nodes 12..15) so block 3 has ZERO dependency on block 2 (nodes 0..5)
    events: list[Event] = []
    rng = np.random.default_rng(31)
    for pos in range(1, 33):
        if pos <= 24:
            s = (pos * 2) % 8
            d = (s + 1 + (pos % 3)) % 8
        else:
            # Completely isolated subgraph in block 3 (pos 25..32)
            s = 12 + (pos % 4)
            d = 12 + ((pos + 1) % 4)
        events.append(Event(pos, f"e-{pos:03d}", float(pos), s, d, rng.standard_normal(4).astype(np.float32)))
    probes = [Probe(0, 1, 40.0), Probe(12, 13, 40.0)]

    # Run provenance_blocks
    cfg_pb = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=num_nodes,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8, provenance_budget_frac=0.8,
    )
    svc_pb, _ = ErasureService.create_or_open(tmp_path / "pb.sqlite", kernel, cfg_pb)
    for ev in events:
        svc_pb.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    assert svc_pb.budget_breakdown().num_prov_blocks == 4

    # Delete inside block 2 (pos 19): block 2 replays, isolated block 3 MUST be REUSED!
    svc_pb.delete("del-b2", "e-019")
    bm = svc_pb.last_block_metrics
    assert bm is not None
    assert bm.blocks_reused >= 1 and bm.transitions_skipped == 8
    exp = independent_nbr_replay(kernel, num_nodes=num_nodes, events=events, deleted_ids={"e-019"}, probes=probes, top_k=2)
    assert compare_nbr_states(svc_pb.snapshot_nbr_state(probes), exp).exact_match

    # Negative cost control: provenance_blocks_noreuse matches bitwise with 0 blocks reused
    cfg_nr = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks_noreuse", num_nodes=num_nodes,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8, provenance_budget_frac=0.8,
    )
    svc_nr, _ = ErasureService.create_or_open(tmp_path / "nr.sqlite", kernel, cfg_nr)
    for ev in events:
        svc_nr.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc_nr.delete("del-b2", "e-019")
    assert svc_nr.last_block_metrics is not None and svc_nr.last_block_metrics.blocks_reused == 0
    assert compare_nbr_states(svc_nr.snapshot_nbr_state(probes), exp).exact_match
    svc_pb.close()
    svc_nr.close()


def test_stage3_corrupt_and_obsolete_blocks_are_bypassed_safely(tmp_path: Path) -> None:
    """Corrupted blob/checksum and stale old-epoch blocks must NEVER be trusted and must yield exact oracle match."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=41)
    events = _stream_events(24, num_nodes=8, feat_dim=4, seed=41)
    probes = [Probe(0, 1, 30.0), Probe(2, 3, 30.0)]
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=8,
        memory_dim=4, feature_dim=4, horizon_h=30, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8, provenance_budget_frac=0.8,
    )
    db = tmp_path / "corrupt.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)

    # Corrupt block 1 blob & set block 2 to bogus epoch=999
    svc.store.conn.execute("UPDATE prov_blocks SET record_blob = X'deadbeef' WHERE block_id = 1")
    svc.store.conn.execute("UPDATE prov_blocks SET epoch = 999 WHERE block_id = 2")
    res = svc.delete("d1", "e-0003")
    assert res.receipt.status == "deleted"

    exp = independent_nbr_replay(kernel, num_nodes=8, events=events, deleted_ids={"e-0003"}, probes=probes, top_k=2)
    assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
    assert svc.last_block_metrics is not None and svc.last_block_metrics.blocks_reused == 0
    assert any(d["block_id"] == 1 and d["reason"] == "missing_or_corrupt" for d in svc.last_block_metrics.block_decisions)

    # Reopen from disk and verify exact state survives restart
    svc.close()
    svc2, _ = ErasureService.create_or_open(db, kernel, cfg)
    assert compare_nbr_states(svc2.snapshot_nbr_state(probes), exp).exact_match
    svc2.close()


def test_stage3_budget_pressure_zero_prov_frac_and_anchor_rollover(tmp_path: Path) -> None:
    """Zero optional provenance capacity, receipt pressure, anchor rollover, and infeasible budget."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=51)
    events = _stream_events(40, num_nodes=8, feat_dim=4, seed=51)
    probes = [Probe(0, 1, 50.0)]

    # 1. Zero optional provenance capacity still replays exactly
    cfg_zero = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=8,
        memory_dim=4, feature_dim=4, horizon_h=20, budget_b=65536,
        checkpoint_interval=8, anchor_rollover_chunk=8, top_k=2, block_size_l=8, provenance_budget_frac=0.0,
    )
    svc, _ = ErasureService.create_or_open(tmp_path / "zero.sqlite", kernel, cfg_zero)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    assert svc.anchor_cut > 0
    assert svc.budget_breakdown().num_prov_blocks == 0
    res = svc.delete("d-late", "e-0030")
    assert res.receipt.status == "deleted"
    exp = independent_nbr_replay(kernel, num_nodes=8, events=events, deleted_ids={"e-0030"}, probes=probes, top_k=2)
    assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
    svc.close()

    # 2. Budget below mandatory anchor+metadata raises BudgetInfeasibleError
    cfg_tiny = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=8,
        memory_dim=4, feature_dim=4, horizon_h=20, budget_b=64,
        checkpoint_interval=8, top_k=2, block_size_l=8,
    )
    with pytest.raises(BudgetInfeasibleError):
        ErasureService.create_or_open(tmp_path / "tiny.sqlite", kernel, cfg_tiny)

    # 3. Compatibility rejections
    toy_ep = ToyKernel(memory_dim=4, feature_dim=4, seed=1)
    cfg_bad = ServiceConfig(
        model_id=toy_ep.model_id, policy="provenance_blocks", num_nodes=8,
        memory_dim=4, feature_dim=4, horizon_h=20, budget_b=65536, top_k=2,
    )
    with pytest.raises(IncompatibleModelError):
        ErasureService.create_or_open(tmp_path / "bad.sqlite", toy_ep, cfg_bad)

    with pytest.raises(ValueError, match="serialized ErasureService"):
        ConcurrentErasureService(
            db_path=tmp_path / "conc_bad.sqlite", kernel=kernel,
            model_hash=kernel.model_id, config_hash="c", num_nodes=8,
            memory_dim=4, shard_size=4, horizon_h=20, budget_b=65536,
            top_k=2, storage_policy="provenance_blocks",
        )


def test_stage4_retries_conflicts_and_randomized_cumulative_fuzz(tmp_path: Path) -> None:
    """Randomized interleaved appends, cumulative deletes, block evictions, retries, and conflicts."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=61)
    rng = np.random.default_rng(61)
    num_nodes = 10
    probes = [Probe(0, 1, 100.0), Probe(4, 5, 100.0)]

    for policy in ("suffix_replay", "provenance_blocks", "provenance_blocks_noreuse"):
        cfg = ServiceConfig(
            model_id=kernel.model_id, policy=policy, num_nodes=num_nodes,
            memory_dim=4, feature_dim=4, horizon_h=40, budget_b=160_000,
            checkpoint_interval=8, anchor_rollover_chunk=16, top_k=2, block_size_l=8,
            provenance_budget_frac=0.5,
        )
        svc, _ = ErasureService.create_or_open(tmp_path / f"fuzz_{policy}.sqlite", kernel, cfg)
        all_evs: list[Event] = []
        deleted: set[str] = set()
        next_pos = 1

        for step in range(48):
            if next_pos <= 16 or float(rng.random()) < 0.65:
                s = int(rng.integers(0, num_nodes))
                d = (s + int(rng.integers(1, num_nodes))) % num_nodes
                ev = Event(next_pos, f"ev-{next_pos:04d}", float(next_pos), s, d, rng.standard_normal(4).astype(np.float32))
                svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=s, destination=d, features=ev.features)
                all_evs.append(ev)
                next_pos += 1
            else:
                lo = max(1, svc.head_position - 40 + 1)
                elig = [e for e in all_evs if e.position >= lo and e.event_id not in deleted]
                if elig:
                    victim = elig[int(rng.integers(0, len(elig)))]
                    rid = f"del-{step}"
                    res = svc.delete(rid, victim.event_id)
                    assert res.receipt.status == "deleted"
                    # Idempotent retry & conflict check
                    retry = svc.delete(rid, victim.event_id)
                    assert retry.replayed_receipt
                    other = [e.event_id for e in all_evs if e.event_id != victim.event_id]
                    if other:
                        with pytest.raises(RequestConflictError):
                            svc.delete(rid, other[0])
                    deleted.add(victim.event_id)
            assert svc.budget_breakdown().within_budget
            exp = independent_nbr_replay(kernel, num_nodes=num_nodes, events=all_evs, deleted_ids=deleted, probes=probes, top_k=2)
            assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
            # Arbitrarily evict a random block to prove acceleration is safely evictable
            if policy == "provenance_blocks" and step % 7 == 0:
                svc.store.conn.execute("DELETE FROM prov_blocks WHERE block_id = (SELECT MIN(block_id) FROM prov_blocks)")
        svc.close()


# ----------------------------------------------------------------------
# Stage 4: Real child-process barrier SIGKILL (rc=-9, zero time.sleep)
# ----------------------------------------------------------------------


def _sigkill_worker(db_path: str, target_eid: str, phase: str) -> None:
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=71)
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=8,
        memory_dim=4, feature_dim=4, horizon_h=30, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8,
    )

    def hook(name: str) -> None:
        if name == phase:
            print(phase, flush=True)
            sys.stdin.read(1)

    svc, _ = ErasureService.create_or_open(db_path, kernel, cfg, fault_hook=hook)
    try:
        svc.delete("sigkill-pb-1", target_eid)
    finally:
        svc.close()


def test_stage4_real_sigkill_barrier_provenance_blocks(tmp_path: Path) -> None:
    """Parent-sent SIGKILL (rc=-9) strictly before COMMIT (old_valid) and after COMMIT before reply (new_valid)."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=71)
    events = _stream_events(24, num_nodes=8, feat_dim=4, seed=71)
    probes = [Probe(0, 1, 30.0), Probe(3, 4, 30.0)]
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=8,
        memory_dim=4, feature_dim=4, horizon_h=30, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8,
    )
    exp_old = independent_nbr_replay(kernel, num_nodes=8, events=events, probes=probes, top_k=2)
    exp_new = independent_nbr_replay(kernel, num_nodes=8, events=events, deleted_ids={"e-0010"}, probes=probes, top_k=2)

    for phase, expect_new in (("after_sql_staged", False), ("after_commit_before_install", True)):
        db = tmp_path / f"sk_{phase}.sqlite"
        svc, _ = ErasureService.create_or_open(db, kernel, cfg)
        for ev in events:
            svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
        svc.store.wal_checkpoint_truncate()
        svc.close()

        env = dict(os.environ)
        env["PYTHONPATH"] = "src:."
        # Self-contained worker snippet avoids collision with site-packages/tests (e.g., ultralytics)
        code = (
            "import sys\n"
            "from erasure.nbr_kernel import NbrToyKernel\n"
            "from erasure.service import ErasureService\n"
            "from erasure.types import ServiceConfig\n"
            "k = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=71)\n"
            "cfg = ServiceConfig(model_id=k.model_id, policy='provenance_blocks', num_nodes=8, "
            "memory_dim=4, feature_dim=4, horizon_h=30, budget_b=200000, checkpoint_interval=8, "
            "anchor_rollover_chunk=100, top_k=2, block_size_l=8)\n"
            f"phase = {phase!r}\n"
            "def hook(name):\n"
            "    if name == phase:\n"
            "        print(phase, flush=True)\n"
            "        sys.stdin.read(1)\n"
            f"svc, _ = ErasureService.create_or_open({str(db)!r}, k, cfg, fault_hook=hook)\n"
            "try:\n"
            "    svc.delete('sigkill-pb-1', 'e-0010')\n"
            "finally:\n"
            "    svc.close()\n"
        )
        with subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        ) as proc:
            assert proc.stdout is not None
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(proc.stdout, selectors.EVENT_READ)
                    assert sel.select(timeout=15), f"worker timed out reaching {phase}"
                    line = proc.stdout.readline().strip()
                    if line != phase:
                        err = proc.stderr.read() if proc.stderr else ""
                        raise AssertionError(f"Expected {phase!r}, got {line!r}, stderr={err!r}")
                proc.send_signal(signal.SIGKILL)
                rc = proc.wait(timeout=15)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=15)
        assert rc == -signal.SIGKILL

        rsvc, _ = ErasureService.create_or_open(db, kernel, cfg)
        if expect_new:
            assert rsvc.active_epoch == 1
            assert compare_nbr_states(rsvc.snapshot_nbr_state(probes), exp_new).exact_match
            retry = rsvc.delete("sigkill-pb-1", "e-0010")
            assert retry.replayed_receipt and retry.receipt.status == "deleted"
        else:
            assert rsvc.active_epoch == 0
            assert compare_nbr_states(rsvc.snapshot_nbr_state(probes), exp_old).exact_match
        rsvc.close()


# ----------------------------------------------------------------------
# Stage 1/4: Trained & frozen NbrTGNModule end-to-end bitwise check
# ----------------------------------------------------------------------


def test_stage4_trained_nbr_tgn_end_to_end_bitwise(tmp_path: Path) -> None:
    """Train NbrTGNModule with neighborhood context inside the GRU update, freeze, delete, restart, match bitwise."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    events = _stream_events(64, num_nodes=12, feat_dim=6, seed=81)
    kern, hist = train_nbr_tgn(
        num_nodes=12, raw_feature_dim=6, train_events=events[:24], val_events=events[24:32],
        proj_feat_dim=6, memory_dim=8, time_dim=4, hidden_dim=16, top_k=2, epochs=2, seed=17,
    )
    assert len(hist) == 2
    # Confirm save/reload roundtrip
    kern2 = FrozenNbrTGNKernel.from_bytes(kern.state_bytes())
    probes = [Probe(0, 1, 80.0), Probe(2, 3, 80.0)]

    cfg = ServiceConfig(
        model_id=kern2.model_id, policy="provenance_blocks", num_nodes=12,
        memory_dim=8, feature_dim=6, horizon_h=40, budget_b=300_000,
        checkpoint_interval=16, anchor_rollover_chunk=100, top_k=2, block_size_l=16,
    )
    db = tmp_path / "nbr_tgn.sqlite"
    svc, _ = ErasureService.create_or_open(db, kern2, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    res = svc.delete("d-tgn", "e-0040")
    assert res.receipt.status == "deleted"
    exp = independent_nbr_replay(kern2, num_nodes=12, events=events, deleted_ids={"e-0040"}, probes=probes, top_k=2)
    assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
    svc.close()

    rsvc, _ = ErasureService.create_or_open(db, kern2, cfg)
    assert compare_nbr_states(rsvc.snapshot_nbr_state(probes), exp).exact_match
    rsvc.close()
