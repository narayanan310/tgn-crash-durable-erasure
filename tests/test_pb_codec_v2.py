"""Tests for versioned binary block provenance codec (PGB2 / bin_v2)."""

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
from erasure.provenance_blocks import (
    PROV_BLOCK_BIN_MAGIC,
    BlockRecord,
    build_block_record,
)
from erasure.service import ErasureService
from erasure.types import Event, Probe, ServiceConfig


def _sample_record(n_events: int = 16, mem_dim: int = 8) -> BlockRecord:
    kernel = NbrToyKernel(memory_dim=mem_dim, feature_dim=4, top_k=3, seed=19)
    rng = np.random.default_rng(19)
    events = [
        Event(
            i + 1,
            f"e-{i + 1:04d}",
            float(i + 1),
            i % 12,
            (i + 3) % 12,
            rng.standard_normal(4).astype(np.float32),
        )
        for i in range(n_events)
    ]
    oracle = independent_nbr_replay(kernel, num_nodes=12, events=events, record_traces=True)
    return build_block_record(
        block_id=0,
        block_size_l=n_events,
        kernel_id=kernel.model_id,
        feature_dim=4,
        top_k=3,
        query_edge_type="all",
        epoch=0,
        complete=True,
        block_events=events,
        traces=list(oracle.traces),
    )


def test_bin_v2_roundtrip_equality_and_size_reduction() -> None:
    rec = _sample_record(n_events=32, mem_dim=8)
    j_blob, j_ck = rec.encode(codec="json_v1")
    b_blob, b_ck = rec.encode(codec="bin_v2")
    assert b_blob.startswith(PROV_BLOCK_BIN_MAGIC)
    print_sizes = f"{len(b_blob)} vs {len(j_blob)} ({len(b_blob)/len(j_blob):.2%})"
    assert len(b_blob) < len(j_blob) * 0.85, f"Expected bin_v2 meaningfully smaller than json_v1: {print_sizes}"

    rj = BlockRecord.decode(j_blob, expected_checksum=j_ck)
    rb = BlockRecord.decode(b_blob, expected_checksum=b_ck)
    assert rj is not None and rb is not None
    assert (
        rj.block_id, rj.span_lo, rj.span_hi, rj.kernel_id, rj.feature_dim, rj.top_k,
        rj.query_edge_type, rj.epoch, rj.complete, rj.events_sig, rj.external_inputs,
        rj.queries, rj.output_patch,
    ) == (
        rb.block_id, rb.span_lo, rb.span_hi, rb.kernel_id, rb.feature_dim, rb.top_k,
        rb.query_edge_type, rb.epoch, rb.complete, rb.events_sig, rb.external_inputs,
        rb.queries, rb.output_patch,
    )


@pytest.mark.parametrize("mutation", ["truncate_head", "truncate_mid", "trailing", "bad_magic", "bad_version", "bitflip", "bad_checksum"])
def test_bin_v2_rejects_malformed_and_truncated_records(mutation: str) -> None:
    rec = _sample_record(n_events=8, mem_dim=4)
    blob, ck = rec.encode(codec="bin_v2")
    if mutation == "truncate_head":
        bad = blob[:10]
    elif mutation == "truncate_mid":
        bad = blob[: len(blob) // 2]
    elif mutation == "trailing":
        bad = blob + b"\x00"
    elif mutation == "bad_magic":
        bad = b"XXXX" + blob[4:]
    elif mutation == "bad_version":
        bad = blob[:4] + b"\x09" + blob[5:]
    elif mutation == "bitflip":
        arr = bytearray(blob)
        arr[len(arr) // 3] ^= 0x01
        bad = bytes(arr)
    else:
        assert BlockRecord.decode(blob, expected_checksum="0" * 64) is None
        return
    assert BlockRecord.decode(bad, expected_checksum=ck) is None


def test_mixed_json_v1_and_bin_v2_records_coexist_in_same_db(tmp_path: Path) -> None:
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=29)
    rng = np.random.default_rng(29)
    events: list[Event] = []
    for pos in range(1, 25):
        if pos <= 16:
            s = (pos * 2) % 6
            d = (s + 1) % 6
        else:
            s = 8 + (pos % 4)
            d = 8 + ((pos + 1) % 4)
        events.append(Event(pos, f"m-{pos:04d}", float(pos), s, d, rng.standard_normal(4).astype(np.float32)))
    probes = [Probe(0, 1, 30.0), Probe(8, 9, 30.0)]

    db = tmp_path / "mixed.sqlite"
    cfg_v1 = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=12,
        memory_dim=4, feature_dim=4, horizon_h=30, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8,
        provenance_budget_frac=0.8, block_codec="json_v1",
    )
    svc, _ = ErasureService.create_or_open(db, kernel, cfg_v1)
    for ev in events[:16]:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.close()

    # Reopen with bin_v2 codec — block 0 & 1 are json_v1, block 2 becomes bin_v2!
    cfg_v2 = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=12,
        memory_dim=4, feature_dim=4, horizon_h=30, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8,
        provenance_budget_frac=0.8, block_codec="bin_v2",
    )
    svc2, _ = ErasureService.create_or_open(db, kernel, cfg_v2)
    for ev in events[16:]:
        svc2.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)

    raw_rows = svc2.store.conn.execute("SELECT block_id, record_blob FROM prov_blocks ORDER BY block_id").fetchall()
    assert len(raw_rows) == 3
    assert bytes(raw_rows[0]["record_blob"]).startswith(b"{")
    assert bytes(raw_rows[2]["record_blob"]).startswith(PROV_BLOCK_BIN_MAGIC)

    res = svc2.delete("del-mixed", "m-0010")
    assert res.receipt.status == "deleted"
    exp = independent_nbr_replay(kernel, num_nodes=12, events=events, deleted_ids={"m-0010"}, probes=probes, top_k=2)
    assert compare_nbr_states(svc2.snapshot_nbr_state(probes), exp).exact_match
    assert svc2.last_block_metrics is not None and svc2.last_block_metrics.blocks_reused >= 1
    assert svc2.budget_breakdown().within_budget
    svc2.close()


def test_bin_v2_hard_kill_after_commit_recovers_exact_state_and_budget(tmp_path: Path) -> None:
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=37)
    rng = np.random.default_rng(37)
    events = [
        Event(i + 1, f"k-{i + 1:04d}", float(i + 1), i % 8, (i + 3) % 8, rng.standard_normal(4).astype(np.float32))
        for i in range(24)
    ]
    probes = [Probe(0, 1, 30.0), Probe(2, 3, 30.0)]
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=8,
        memory_dim=4, feature_dim=4, horizon_h=30, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8,
        provenance_budget_frac=0.8, block_codec="bin_v2",
    )
    db = tmp_path / "bin_kill.sqlite"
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
        "k = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=37)\n"
        "cfg = ServiceConfig(model_id=k.model_id, policy='provenance_blocks', num_nodes=8, "
        "memory_dim=4, feature_dim=4, horizon_h=30, budget_b=200000, checkpoint_interval=8, "
        "anchor_rollover_chunk=100, top_k=2, block_size_l=8, provenance_budget_frac=0.8, block_codec='bin_v2')\n"
        "def hook(name):\n"
        "    if name == 'after_commit_before_install':\n"
        "        print('POST_COMMIT', flush=True)\n"
        "        sys.stdin.read(1)\n"
        f"svc, _ = ErasureService.create_or_open({str(db)!r}, k, cfg, fault_hook=hook)\n"
        "try:\n"
        "    svc.delete('bin-kill-1', 'k-0012')\n"
        "finally:\n"
        "    svc.close()\n"
    )
    with subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) as proc:
        assert proc.stdout is not None
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            assert sel.select(timeout=15)
            assert proc.stdout.readline().strip() == "POST_COMMIT"
        proc.send_signal(signal.SIGKILL)
        rc = proc.wait(timeout=15)
    assert rc == -signal.SIGKILL

    rsvc, _ = ErasureService.create_or_open(db, kernel, cfg)
    assert rsvc.active_epoch == 1
    exp = independent_nbr_replay(kernel, num_nodes=8, events=events, deleted_ids={"k-0012"}, probes=probes, top_k=2)
    assert compare_nbr_states(rsvc.snapshot_nbr_state(probes), exp).exact_match
    retry = rsvc.delete("bin-kill-1", "k-0012")
    assert retry.replayed_receipt and retry.receipt.status == "deleted"
    bd = rsvc.budget_breakdown()
    assert bd.within_budget
    # Every stored block's byte_length MUST match PROV_BLOCK_ROW_FIXED_BYTES + len(record_blob)
    rows = rsvc.store.conn.execute("SELECT byte_length, LENGTH(record_blob) AS blen FROM prov_blocks").fetchall()
    for row in rows:
        assert int(row["byte_length"]) == 56 + int(row["blen"])
    rsvc.close()


def test_mixed_format_eviction_cumulative_deletes_sigkill_and_restart(tmp_path: Path) -> None:
    """Real-service mixed json_v1 + bin_v2 DB across eviction, cumulative deletes,
    post-COMMIT SIGKILL (rc=-9), retry receipt, restart, independent oracle, and budget B."""
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=53)
    rng = np.random.default_rng(53)
    events: list[Event] = []
    for pos in range(1, 33):
        if pos <= 24:
            s = (pos * 2) % 6
            d = (s + 1) % 6
        else:
            s = 8 + (pos % 4)
            d = 8 + ((pos + 1) % 4)
        events.append(Event(pos, f"mf-{pos:04d}", float(pos), s, d, rng.standard_normal(4).astype(np.float32)))
    probes = [Probe(0, 1, 40.0), Probe(8, 9, 40.0)]

    db = tmp_path / "mixed_full.sqlite"
    cfg_v1 = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=12,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8,
        provenance_budget_frac=0.8, block_codec="json_v1",
    )
    cfg_v2 = ServiceConfig(
        model_id=kernel.model_id, policy="provenance_blocks", num_nodes=12,
        memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
        checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8,
        provenance_budget_frac=0.8, block_codec="bin_v2",
    )
    # 1. Seed blocks 0 and 1 as json_v1
    svc, _ = ErasureService.create_or_open(db, kernel, cfg_v1)
    for ev in events[:16]:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.close()

    # 2. Reopen as bin_v2, seed blocks 2 and 3 as bin_v2
    svc2, _ = ErasureService.create_or_open(db, kernel, cfg_v2)
    for ev in events[16:]:
        svc2.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    raw = {
        int(r["block_id"]): bytes(r["record_blob"])
        for r in svc2.store.conn.execute("SELECT block_id, record_blob FROM prov_blocks").fetchall()
    }
    assert set(raw.keys()) == {0, 1, 2, 3}
    assert raw[0].startswith(b"{") and raw[1].startswith(b"{")
    assert raw[2].startswith(PROV_BLOCK_BIN_MAGIC) and raw[3].startswith(PROV_BLOCK_BIN_MAGIC)

    # 3. Evict oldest json_v1 block (block 0) + cumulative delete #1 in block 2
    assert svc2.store.conn.execute("DELETE FROM prov_blocks WHERE block_id = 0").rowcount == 1
    d1 = svc2.delete("mf-del-1", "mf-0018")
    assert d1.receipt.status == "deleted" and d1.budget.within_budget
    assert svc2.last_block_metrics is not None and svc2.last_block_metrics.blocks_reused >= 1
    svc2.store.wal_checkpoint_truncate()
    svc2.close()

    # 4. Cumulative delete #2 in block 1 killed via real barrier SIGKILL strictly after COMMIT
    env = {**os.environ, "PYTHONPATH": "src:."}
    code = (
        "import sys\n"
        "from erasure.nbr_kernel import NbrToyKernel\n"
        "from erasure.service import ErasureService\n"
        "from erasure.types import ServiceConfig\n"
        "k = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=53)\n"
        "cfg = ServiceConfig(model_id=k.model_id, policy='provenance_blocks', num_nodes=12, "
        "memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200000, checkpoint_interval=8, "
        "anchor_rollover_chunk=100, top_k=2, block_size_l=8, provenance_budget_frac=0.8, block_codec='bin_v2')\n"
        "def hook(name):\n"
        "    if name == 'after_commit_before_install':\n"
        "        print('POST_COMMIT', flush=True)\n"
        "        sys.stdin.read(1)\n"
        f"svc, _ = ErasureService.create_or_open({str(db)!r}, k, cfg, fault_hook=hook)\n"
        "try:\n"
        "    svc.delete('mf-del-2', 'mf-0011')\n"
        "finally:\n"
        "    svc.close()\n"
    )
    with subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) as proc:
        assert proc.stdout is not None
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            assert sel.select(timeout=15)
            assert proc.stdout.readline().strip() == "POST_COMMIT"
        proc.send_signal(signal.SIGKILL)
        rc = proc.wait(timeout=15)
    assert rc == -signal.SIGKILL

    # 5. Restart, retry receipt, verify bitwise oracle match + budget accounting
    rsvc, _ = ErasureService.create_or_open(db, kernel, cfg_v2)
    assert rsvc.active_epoch == 2
    retry = rsvc.delete("mf-del-2", "mf-0011")
    assert retry.replayed_receipt and retry.receipt.status == "deleted"
    exp = independent_nbr_replay(kernel, num_nodes=12, events=events, deleted_ids={"mf-0018", "mf-0011"}, probes=probes, top_k=2)
    assert compare_nbr_states(rsvc.snapshot_nbr_state(probes), exp).exact_match
    bd = rsvc.budget_breakdown()
    assert bd.within_budget
    for row in rsvc.store.conn.execute("SELECT byte_length, LENGTH(record_blob) AS blen FROM prov_blocks").fetchall():
        assert int(row["byte_length"]) == 56 + int(row["blen"])
    rsvc.close()
