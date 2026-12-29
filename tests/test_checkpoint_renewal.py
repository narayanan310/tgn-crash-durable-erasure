"""Pass 3 & Pass 4 regression and crash-safety tests for opt-in checkpoint renewal (S1 / P1)."""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from erasure.nbr_kernel import NbrToyKernel
from erasure.nbr_oracle import compare_nbr_states, independent_nbr_replay
from erasure.provenance_blocks import PROV_BLOCK_BIN_MAGIC
from erasure.service import ErasureService
from erasure.types import Event, Probe, ServiceConfig


def _make_chain_events(n: int = 32, *, seed: int = 7) -> list[Event]:
    rng = np.random.default_rng(seed)
    return [
        Event(
            i + 1,
            f"r-{i + 1:04d}",
            float(i + 1),
            i % 10,
            (i + 3) % 10,
            rng.standard_normal(4).astype(np.float32),
        )
        for i in range(n)
    ]


def test_default_config_hash_unchanged_when_checkpoint_refresh_false() -> None:
    import hashlib
    import json

    cfg = ServiceConfig(
        model_id="m1", policy="suffix_replay", num_nodes=8, memory_dim=4,
        feature_dim=4, horizon_h=20, budget_b=100_000,
    )
    assert cfg.checkpoint_refresh is False
    legacy_payload = {
        "model_id": "m1", "policy": "suffix_replay", "num_nodes": 8,
        "memory_dim": 4, "feature_dim": 4, "horizon_h": 20, "budget_b": 100_000,
        "shard_size": 4, "checkpoint_interval": 20, "anchor_rollover_chunk": 10,
        "top_k": 5, "work_limit": 10000, "journal_index_enabled": True, "codec_version": 1,
    }
    legacy_hash = hashlib.sha256(
        json.dumps(legacy_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    assert cfg.config_hash() == legacy_hash

    cfg_on = ServiceConfig(
        model_id="m1", policy="suffix_replay", num_nodes=8, memory_dim=4,
        feature_dim=4, horizon_h=20, budget_b=100_000, checkpoint_refresh=True,
    )
    assert cfg_on.config_hash() != legacy_hash


def test_s1_renewal_accelerates_second_ascending_delete(tmp_path: Path) -> None:
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=11)
    events = _make_chain_events(32, seed=11)
    probes = [Probe(0, 1, 40.0), Probe(2, 5, 40.0)]

    results = {}
    for label, refresh in (("S0", False), ("S1", True)):
        db = tmp_path / f"{label}.sqlite"
        cfg = ServiceConfig(
            model_id=kernel.model_id, policy="suffix_replay", num_nodes=10,
            memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
            checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2,
            block_size_l=8, provenance_budget_frac=0.0, block_codec="bin_v2",
            checkpoint_refresh=refresh,
        )
        svc, _ = ErasureService.create_or_open(db, kernel, cfg)
        for ev in events:
            svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
        d1 = svc.delete("del-1", "r-0010")
        bm1 = svc.last_block_metrics
        assert bm1 is not None and d1.budget.within_budget
        d2 = svc.delete("del-2", "r-0018")
        bm2 = svc.last_block_metrics
        assert bm2 is not None and d2.budget.within_budget
        exp = independent_nbr_replay(kernel, num_nodes=10, events=events, deleted_ids={"r-0010", "r-0018"}, probes=probes, top_k=2)
        assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
        results[label] = (bm1, bm2, d2.budget.writer_id_bytes)
        svc.close()

    bm1_s0, bm2_s0, _ = results["S0"]
    bm1_s1, bm2_s1, wid_b_s1 = results["S1"]
    assert bm1_s0.ckpts_renewed == []
    assert bm2_s0.start_cut == 8
    assert 16 in bm1_s1.ckpts_renewed_kept and 24 in bm1_s1.ckpts_renewed_kept
    assert bm2_s1.start_cut == 16
    assert bm2_s1.transitions_executed < bm2_s0.transitions_executed
    assert wid_b_s1 > 0


def test_invalid_old_checkpoint_retired_on_overlapping_delete(tmp_path: Path) -> None:
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=13)
    events = _make_chain_events(32, seed=13)
    probes = [Probe(0, 3, 40.0), Probe(4, 7, 40.0)]
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="suffix_replay", num_nodes=10,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2,
        block_size_l=8, provenance_budget_frac=0.0, block_codec="bin_v2",
        checkpoint_refresh=True,
    )
    svc, _ = ErasureService.create_or_open(tmp_path / "overlap.sqlite", kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.delete("ov-1", "r-0010")
    assert svc.last_block_metrics is not None and 16 in svc.last_block_metrics.ckpts_renewed_kept

    # Delete 2 targets pos=10? No, pos=11 -> earlier than renewed cut=16!
    svc.delete("ov-2", "r-0011")
    bm2 = svc.last_block_metrics
    assert bm2 is not None
    assert 16 in bm2.ckpts_retired
    assert bm2.start_cut == 8
    assert 16 in bm2.ckpts_renewed_kept
    # Verify NO stale epoch=1 manifest at cut >= 11 remains valid
    stale = svc.store.conn.execute(
        "SELECT manifest_id, cut, epoch FROM manifests WHERE valid = 1 AND kind = 'checkpoint' AND cut >= 11 AND epoch < 2"
    ).fetchall()
    assert stale == []
    exp = independent_nbr_replay(kernel, num_nodes=10, events=events, deleted_ids={"r-0010", "r-0011"}, probes=probes, top_k=2)
    assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
    svc.close()


def test_reused_block_never_synthesizes_unaligned_interior_checkpoint(tmp_path: Path) -> None:
    """When checkpoint_interval=4 does not divide block_size_l=8, interior cuts (12, 20, ...)
    must NOT be synthesized from a block patch; only aligned block-end cuts are renewed."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=23)
    rng = np.random.default_rng(23)
    events: list[Event] = []
    for pos in range(1, 33):
        if pos <= 16:
            s, d = (pos * 2) % 6, ((pos * 2) + 1) % 6
        else:
            s, d = 8 + (pos % 4), 8 + ((pos + 1) % 4)
        events.append(Event(pos, f"u-{pos:04d}", float(pos), s, d, rng.standard_normal(4).astype(np.float32)))
    probes = [Probe(0, 1, 40.0), Probe(8, 9, 40.0)]
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=12,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=250_000,
        checkpoint_interval=4, anchor_rollover_chunk=100, top_k=2,
        block_size_l=8, provenance_budget_frac=0.7, block_codec="bin_v2",
        checkpoint_refresh=True,
    )
    svc, _ = ErasureService.create_or_open(tmp_path / "unaligned.sqlite", kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.delete("un-1", "u-0010")
    bm1 = svc.last_block_metrics
    assert bm1 is not None
    # Block 2 ([17..24]) was REUSED — interior cut 20 must be omitted and NEVER written!
    assert any(d["block_id"] == 2 and d["action"] == "reuse" for d in bm1.block_decisions)
    assert 20 in bm1.unaligned_cuts_omitted
    assert 20 not in bm1.ckpts_renewed
    assert 24 in bm1.ckpts_renewed_kept
    # Also confirm no epoch=1 checkpoint exists at cut 12 or 20
    bad = svc.store.conn.execute(
        "SELECT cut FROM manifests WHERE valid = 1 AND kind = 'checkpoint' AND epoch = 1 AND cut IN (12, 20)"
    ).fetchall()
    assert bad == []
    exp = independent_nbr_replay(kernel, num_nodes=12, events=events, deleted_ids={"u-0010"}, probes=probes, top_k=2)
    assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
    svc.close()


def test_renewal_eviction_under_tight_budget_preserves_budget_and_oracle(tmp_path: Path) -> None:
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=31)
    events = _make_chain_events(32, seed=31)
    probes = [Probe(0, 1, 40.0)]
    # Measure exact minimal anchor + head cost first, then set tight B allowing only ~1 optional checkpoint
    probe_cfg = ServiceConfig(
        model_id=kernel.model_id, policy="suffix_replay", num_nodes=10,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2,
        block_size_l=8, provenance_budget_frac=0.0, block_codec="bin_v2",
        checkpoint_refresh=True,
    )
    psvc, _ = ErasureService.create_or_open(tmp_path / "probe.sqlite", kernel, probe_cfg)
    for ev in events:
        psvc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    psvc.delete("p-1", "r-0002")
    tight_b = psvc.budget_breakdown().total_repair_bytes - 500
    psvc.close()

    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="suffix_replay", num_nodes=10,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=tight_b,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2,
        block_size_l=8, provenance_budget_frac=0.0, block_codec="bin_v2",
        checkpoint_refresh=True,
    )
    svc, _ = ErasureService.create_or_open(tmp_path / "tight.sqlite", kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    res = svc.delete("t-1", "r-0002")
    bm = svc.last_block_metrics
    assert bm is not None
    assert res.budget.within_budget
    assert len(bm.ckpts_renewed_evicted) >= 1 or len(bm.ckpts_renewed_kept) < len(bm.ckpts_renewed)
    exp = independent_nbr_replay(kernel, num_nodes=10, events=events, deleted_ids={"r-0002"}, probes=probes, top_k=2)
    assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
    svc.close()


def test_p1_corrupt_block_and_selector_refill_stay_exact(tmp_path: Path) -> None:
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=1, seed=41)
    rng = np.random.default_rng(41)
    # Force a k=1 selector refill across block 1 when pos=2 (edge 0-9) is deleted!
    events = [
        Event(1, "s-0001", 1.0, 0, 8, rng.standard_normal(4).astype(np.float32)),
        Event(2, "s-0002", 2.0, 0, 9, rng.standard_normal(4).astype(np.float32)),
    ]
    for pos in range(3, 25):
        s, d = (pos % 6), ((pos + 1) % 6)
        if pos == 10:
            s, d = 0, 5  # reads node 0's k=1 neighbor: s-0002 -> refills to s-0001!
        events.append(Event(pos, f"s-{pos:04d}", float(pos), s, d, rng.standard_normal(4).astype(np.float32)))
    probes = [Probe(0, 5, 30.0), Probe(0, 8, 30.0)]
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=12,
        memory_dim=4, feature_dim=4, horizon_h=30, budget_b=250_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=1,
        block_size_l=8, provenance_budget_frac=0.6, block_codec="bin_v2",
        checkpoint_refresh=True,
    )
    svc, _ = ErasureService.create_or_open(tmp_path / "p1_sel.sqlite", kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    # Corrupt block 2's blob on disk to verify safe fallback!
    svc.store.conn.execute("UPDATE prov_blocks SET record_blob = X'DEADBEEF' WHERE block_id = 2")
    res = svc.delete("ps-1", "s-0002")
    assert res.budget.within_budget
    bm = svc.last_block_metrics
    assert bm is not None
    assert any(d["block_id"] == 2 and d["action"] == "replay" and d["reason"] == "missing_or_corrupt" for d in bm.block_decisions)
    assert any(d["block_id"] == 1 and d["action"] == "replay" for d in bm.block_decisions)
    exp = independent_nbr_replay(kernel, num_nodes=12, events=events, deleted_ids={"s-0002"}, probes=probes, top_k=1)
    assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
    svc.close()


@pytest.mark.parametrize("hook_name,expect_epoch", [
    ("after_sql_staged", 0),
    ("after_commit_before_install", 1),
])
def test_p1_renewal_sigkill_pre_and_post_commit(tmp_path: Path, hook_name: str, expect_epoch: int) -> None:
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=47)
    events = _make_chain_events(32, seed=47)
    probes = [Probe(0, 1, 40.0), Probe(2, 3, 40.0)]
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=10,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=250_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2,
        block_size_l=8, provenance_budget_frac=0.6, block_codec="bin_v2",
        checkpoint_refresh=True,
    )
    db = tmp_path / f"kill_{hook_name}.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.store.wal_checkpoint_truncate()
    svc.close()

    env = {**os.environ, "PYTHONPATH": "src:."}
    code = (
        "import sys\n"
        "from erasure.nbr_kernel import NbrToyKernel\n"
        "from erasure.service import ErasureService\n"
        "from erasure.types import ServiceConfig\n"
        "k = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=47)\n"
        "cfg = ServiceConfig(model_id=k.model_id, policy='provenance_blocks', num_nodes=10, "
        "memory_dim=4, feature_dim=4, horizon_h=40, budget_b=250000, checkpoint_interval=8, "
        "anchor_rollover_chunk=100, top_k=2, block_size_l=8, provenance_budget_frac=0.6, "
        "block_codec='bin_v2', checkpoint_refresh=True)\n"
        "def hook(name):\n"
        f"    if name == {hook_name!r}:\n"
        "        print('HIT', flush=True)\n"
        "        sys.stdin.read(1)\n"
        f"svc, _ = ErasureService.create_or_open({str(db)!r}, k, cfg, fault_hook=hook)\n"
        "try:\n"
        "    svc.delete('rn-kill-1', 'r-0010')\n"
        "finally:\n"
        "    svc.close()\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    ) as proc:
        assert proc.stdout is not None
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            assert sel.select(timeout=15)
            assert proc.stdout.readline().strip() == "HIT"
        proc.send_signal(signal.SIGKILL)
        rc = proc.wait(timeout=15)
    assert rc == -signal.SIGKILL

    rsvc, _ = ErasureService.create_or_open(db, kernel, cfg)
    assert rsvc.active_epoch == expect_epoch
    if expect_epoch == 1:
        exp = independent_nbr_replay(kernel, num_nodes=10, events=events, deleted_ids={"r-0010"}, probes=probes, top_k=2)
        retry = rsvc.delete("rn-kill-1", "r-0010")
        assert retry.replayed_receipt and retry.receipt.status == "deleted"
        # Renewed checkpoints at 16 and 24 must exist with epoch=1 and saved writer_ids
        rrows = rsvc.store.conn.execute(
            "SELECT manifest_id, cut FROM manifests WHERE valid = 1 AND kind = 'checkpoint' AND epoch = 1 ORDER BY cut"
        ).fetchall()
        assert [int(r["cut"]) for r in rrows] == [16, 24]
        for r in rrows:
            assert rsvc.store.load_manifest_writer_ids(int(r["manifest_id"]), 10) is not None
        # Binary provenance blocks must also be at epoch=1
        brows = rsvc.store.conn.execute("SELECT epoch, record_blob FROM prov_blocks").fetchall()
        assert brows and all(int(b["epoch"]) == 1 and bytes(b["record_blob"]).startswith(PROV_BLOCK_BIN_MAGIC) for b in brows)
    else:
        exp = independent_nbr_replay(kernel, num_nodes=10, events=events, deleted_ids=set(), probes=probes, top_k=2)
        orphan = rsvc.store.conn.execute(
            "SELECT COUNT(*) AS c FROM manifests WHERE epoch > 0"
        ).fetchone()
        assert int(orphan["c"]) == 0
    assert compare_nbr_states(rsvc.snapshot_nbr_state(probes), exp).exact_match
    bd = rsvc.budget_breakdown()
    assert bd.within_budget
    assert bd.writer_id_bytes > 0
    rsvc.close()


def test_writer_id_bytes_enforced_boundary_changes_optional_fit(tmp_path: Path) -> None:
    """Boundary test: set B strictly between legacy_total and legacy_total + writer_id_bytes.
    With writer_id_bytes enforced inside total_repair_bytes, at least one optional checkpoint
    MUST be evicted (and its prov_manifest_writer_ids cascaded away), whereas legacy accounting
    would have kept every checkpoint without eviction.
    """
    from erasure.types import MANIFEST_WRITER_ID_ROW_BYTES, WRITER_ID_ROW_BYTES

    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=61)
    events = _make_chain_events(32, seed=61)
    probes = [Probe(0, 1, 40.0), Probe(2, 5, 40.0)]

    # 1. Measure unconstrained cost including exact row counts
    big_cfg = ServiceConfig(
        model_id=kernel.model_id, policy="suffix_replay", num_nodes=10,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2,
        block_size_l=8, provenance_budget_frac=0.0, block_codec="bin_v2",
        checkpoint_refresh=True,
    )
    bsvc, _ = ErasureService.create_or_open(tmp_path / "big.sqlite", kernel, big_cfg)
    for ev in events:
        bsvc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    bsvc.delete("wb-1", "r-0010")
    bd_full = bsvc.budget_breakdown()
    w_rows = int(bsvc.store.conn.execute("SELECT COUNT(*) FROM prov_writer_ids").fetchone()[0])
    aw_rows = int(bsvc.store.conn.execute("SELECT COUNT(*) FROM prov_anchor_writer_ids").fetchone()[0])
    mw_rows = int(bsvc.store.conn.execute("SELECT COUNT(*) FROM prov_manifest_writer_ids").fetchone()[0])
    expected_wid = (w_rows + aw_rows) * WRITER_ID_ROW_BYTES + mw_rows * MANIFEST_WRITER_ID_ROW_BYTES
    assert w_rows == 10 and aw_rows == 10 and bd_full.writer_id_bytes == expected_wid
    legacy_total = bd_full.total_repair_bytes - bd_full.writer_id_bytes
    assert legacy_total < bd_full.total_repair_bytes
    full_ckpts = bd_full.num_manifests
    bsvc.close()

    # 2. Boundary B sits strictly between legacy_total and bd_full.total_repair_bytes!
    boundary_b = bd_full.total_repair_bytes - 100
    assert legacy_total < boundary_b < bd_full.total_repair_bytes

    bnd_cfg = ServiceConfig(
        model_id=kernel.model_id, policy="suffix_replay", num_nodes=10,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=boundary_b,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2,
        block_size_l=8, provenance_budget_frac=0.0, block_codec="bin_v2",
        checkpoint_refresh=True,
    )
    svc, _ = ErasureService.create_or_open(tmp_path / "bnd.sqlite", kernel, bnd_cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    res = svc.delete("wb-1", "r-0010")
    bd_bnd = res.budget
    assert bd_bnd.within_budget
    assert bd_bnd.total_repair_bytes <= boundary_b
    # Enforcement MUST have evicted at least one optional manifest compared to unconstrained run
    assert bd_bnd.num_manifests < full_ckpts
    # Verify ON DELETE CASCADE left zero orphaned prov_manifest_writer_ids rows
    orphans = int(
        svc.store.conn.execute(
            "SELECT COUNT(*) FROM prov_manifest_writer_ids "
            "WHERE manifest_id NOT IN (SELECT manifest_id FROM manifests)"
        ).fetchone()[0]
    )
    assert orphans == 0
    exp = independent_nbr_replay(kernel, num_nodes=10, events=events, deleted_ids={"r-0010"}, probes=probes, top_k=2)
    assert compare_nbr_states(svc.snapshot_nbr_state(probes), exp).exact_match
    svc.close()
