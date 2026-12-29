"""Stage 4 Demo + Stage 5 Matched Study for Crash-Durable Event Erasure with Budgeted Provenance.

Writes all outputs strictly to run/agy_out/provenance_blocks/.
Does not modify any archived Phase 1-11 or original artifacts.
"""

from __future__ import annotations

import json
import os
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from erasure.nbr_kernel import FrozenNbrTGNKernel, NbrToyKernel, train_nbr_tgn
from erasure.nbr_oracle import compare_nbr_states, independent_nbr_replay
from erasure.service import ErasureService
from erasure.tgn import configure_deterministic_cpu
from erasure.tgn_attn import load_full_feature_dataset
from erasure.types import Event, Probe, ServiceConfig

OUT_DIR = Path("run/agy_out/provenance_blocks")


def run_demo() -> dict[str, Any]:
    """Tiny end-to-end demo: ingest -> del1 -> evict -> overlapping del2 -> barrier SIGKILL -> recover -> retry -> oracle."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kernel = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=17)
    rng = np.random.default_rng(17)
    events: list[Event] = []
    for pos in range(1, 33):
        if pos <= 24:
            s = (pos * 2) % 8
            d = (s + 1 + (pos % 3)) % 8
        else:
            s = 12 + (pos % 4)
            d = 12 + ((pos + 1) % 4)
        events.append(Event(pos, f"demo-{pos:03d}", float(pos), s, d, rng.standard_normal(4).astype(np.float32)))
    probes = [Probe(0, 1, 40.0), Probe(12, 13, 40.0)]

    with tempfile.TemporaryDirectory() as td:
        db_pb = Path(td) / "demo_pb.sqlite"
        db_nr = Path(td) / "demo_nr.sqlite"
        cfg_pb = ServiceConfig(
            model_id=kernel.model_id, policy="provenance_blocks", num_nodes=16,
            memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
            checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8, provenance_budget_frac=0.8,
        )
        cfg_nr = ServiceConfig(
            model_id=kernel.model_id, policy="provenance_blocks_noreuse", num_nodes=16,
            memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200_000,
            checkpoint_interval=8, anchor_rollover_chunk=100, top_k=2, block_size_l=8, provenance_budget_frac=0.8,
        )

        # 1. Ingest + first delete + partial eviction
        svc, _ = ErasureService.create_or_open(db_pb, kernel, cfg_pb)
        for ev in events:
            svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
        d1 = svc.delete("demo-del-1", "demo-019")
        d1_decisions = svc.last_block_metrics.block_decisions if svc.last_block_metrics else []
        d1_skipped = svc.last_block_metrics.transitions_skipped if svc.last_block_metrics else 0
        # Evict oldest block to prove optional acceleration is safely evictable
        evicted_count = svc.store.conn.execute("DELETE FROM prov_blocks WHERE block_id = (SELECT MIN(block_id) FROM prov_blocks)").rowcount
        svc.store.wal_checkpoint_truncate()
        svc.close()

        # 2. Overlapping second delete killed via real SIGKILL after durable COMMIT before reply
        env = dict(os.environ)
        env["PYTHONPATH"] = "src:."
        code = (
            "import sys\n"
            "from erasure.nbr_kernel import NbrToyKernel\n"
            "from erasure.service import ErasureService\n"
            "from erasure.types import ServiceConfig\n"
            "k = NbrToyKernel(memory_dim=4, feature_dim=4, top_k=2, seed=17)\n"
            "cfg = ServiceConfig(model_id=k.model_id, policy='provenance_blocks', num_nodes=16, "
            "memory_dim=4, feature_dim=4, horizon_h=40, budget_b=200000, checkpoint_interval=8, "
            "anchor_rollover_chunk=100, top_k=2, block_size_l=8, provenance_budget_frac=0.8)\n"
            "def hook(name):\n"
            "    if name == 'after_commit_before_install':\n"
            "        print('READY_KILL', flush=True)\n"
            "        sys.stdin.read(1)\n"
            f"svc, _ = ErasureService.create_or_open({str(db_pb)!r}, k, cfg, fault_hook=hook)\n"
            "try:\n"
            "    svc.delete('demo-del-2', 'demo-020')\n"
            "finally:\n"
            "    svc.close()\n"
        )
        with subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) as proc:
            assert proc.stdout is not None
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout, selectors.EVENT_READ)
                assert sel.select(timeout=15)
                assert proc.stdout.readline().strip() == "READY_KILL"
            proc.send_signal(signal.SIGKILL)
            kill_rc = proc.wait(timeout=15)

        # 3. Recover, retry demo-del-2, verify exact oracle match
        rsvc, rep = ErasureService.create_or_open(db_pb, kernel, cfg_pb)
        retry = rsvc.delete("demo-del-2", "demo-020")
        exp = independent_nbr_replay(kernel, num_nodes=16, events=events, deleted_ids={"demo-019", "demo-020"}, probes=probes, top_k=2)
        cmp_pb = compare_nbr_states(rsvc.snapshot_nbr_state(probes), exp)
        rsvc.close()

        # 4. Negative cost control: provenance_blocks_noreuse
        nrsvc, _ = ErasureService.create_or_open(db_nr, kernel, cfg_nr)
        for ev in events:
            nrsvc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
        nrsvc.delete("demo-del-1", "demo-019")
        nr_skipped = nrsvc.last_block_metrics.transitions_skipped if nrsvc.last_block_metrics else 0
        nrsvc.delete("demo-del-2", "demo-020")
        cmp_nr = compare_nbr_states(nrsvc.snapshot_nbr_state(probes), exp)
        nrsvc.close()

    res = {
        "del1_status": d1.receipt.status,
        "del1_block_decisions": d1_decisions,
        "del1_transitions_skipped_pb": d1_skipped,
        "del1_transitions_skipped_noreuse": nr_skipped,
        "evicted_blocks_before_del2": int(evicted_count),
        "sigkill_rc": kill_rc,
        "recovered_epoch": rep.active_epoch,
        "retry_replayed_receipt": retry.replayed_receipt,
        "retry_status": retry.receipt.status,
        "pb_oracle_exact_match": cmp_pb.exact_match,
        "noreuse_oracle_exact_match": cmp_nr.exact_match,
    }
    (OUT_DIR / "demo_output.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _run_dataset_study(
    dataset_name: str,
    *,
    max_events: int = 1200,
    horizon_h: int = 384,
    block_size_l: int = 64,
    checkpoint_interval: int = 64,
    top_k: int = 3,
    n_requests: int = 30,
    seed: int = 17,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    configure_deterministic_cpu(seed=seed, num_threads=1)
    ds = load_full_feature_dataset(
        dataset_name, data_dir="data", max_events=max_events, train_frac=0.40, val_frac=0.10
    )
    # Use a compact projection so neighborhood-dependent training runs cleanly on CPU
    proj_dim = min(8, ds.raw_feature_dim)
    kernel, hist = train_nbr_tgn(
        num_nodes=ds.num_nodes,
        raw_feature_dim=ds.raw_feature_dim,
        train_events=ds.train_events,
        val_events=ds.val_events,
        dest_node_ids=ds.dest_node_ids,
        proj_feat_dim=proj_dim,
        memory_dim=8,
        time_dim=4,
        hidden_dim=16,
        top_k=top_k,
        epochs=3,
        tbptt_window=32,
        seed=seed,
    )
    val_ap = hist[-1]["val_ap"] if hist else 0.0
    post_events = ds.post_events
    all_events = ds.prefix_events + post_events
    # Sample paired requests strictly inside deployment window (stratified early / mid / late)
    head_pos = post_events[-1].position
    elig_lo = max(1, head_pos - horizon_h + 1)
    elig = [e for e in post_events if elig_lo <= e.position <= head_pos]
    step = max(1, len(elig) // n_requests)
    requests = elig[::step][:n_requests]
    probes = [Probe(e.source, e.destination, float(post_events[-1].timestamp + 1.0)) for e in post_events[-4:]]

    # Measure mandatory anchor bytes on a probe store to define 3 feasible budgets
    with tempfile.TemporaryDirectory() as td:
        probe_db = Path(td) / "probe.sqlite"
        pcfg = ServiceConfig(
            model_id=kernel.model_id, policy="provenance_blocks", num_nodes=ds.num_nodes,
            memory_dim=kernel.memory_dim, feature_dim=ds.raw_feature_dim, horizon_h=horizon_h,
            budget_b=20_000_000, shard_size=32, checkpoint_interval=checkpoint_interval,
            anchor_rollover_chunk=1_000_000, top_k=top_k, block_size_l=block_size_l, provenance_budget_frac=0.5,
        )
        psvc, _ = ErasureService.create_or_open(probe_db, kernel, pcfg, prefix_events=ds.prefix_events)
        t_app0 = time.perf_counter()
        for e in post_events:
            psvc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
        append_ms_per_ev = ((time.perf_counter() - t_app0) * 1000.0) / max(1, len(post_events))
        pb_full = psvc.budget_breakdown()
        # Estimate mandatory floor (service_state + anchor + head manifest + ~1 receipt)
        man_bytes = pb_full.service_state_bytes + pb_full.unique_fragment_bytes + pb_full.manifest_bytes + 512
        b_tight = int(man_bytes + 2 * 1024)
        b_medium = int(man_bytes + 0.55 * pb_full.prov_block_bytes + 16 * 1024)
        b_generous = int(pb_full.total_repair_bytes + 64 * 1024)
        psvc.close()

    budgets = [("tight", b_tight), ("medium", b_medium), ("generous", b_generous)]
    policies = [
        ("suffix_replay", 0.0),
        ("provenance_blocks", 0.6),
        ("provenance_blocks_noreuse", 0.6),
    ]
    order_rng = np.random.default_rng(seed + 777)

    # Precompute independent oracle answers for spot-check verification (first 3 + last 2 requests)
    oracle_idx = {0, len(requests) // 2, len(requests) - 1}
    oracles = {
        idx: independent_nbr_replay(
            kernel, num_nodes=ds.num_nodes, events=all_events,
            deleted_ids={requests[idx].event_id}, head_position=head_pos, top_k=top_k, probes=probes,
        )
        for idx in oracle_idx
    }

    raw_rows: list[dict[str, Any]] = []
    agg_cells: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        for b_label, budget_b in budgets:
            pol_list = list(policies)
            order_rng.shuffle(pol_list)
            for pol_name, prov_frac in pol_list:
                base_db = Path(td) / f"base_{dataset_name}_{b_label}_{pol_name}.sqlite"
                cfg = ServiceConfig(
                    model_id=kernel.model_id, policy=pol_name, num_nodes=ds.num_nodes,
                    memory_dim=kernel.memory_dim, feature_dim=ds.raw_feature_dim, horizon_h=horizon_h,
                    budget_b=budget_b, shard_size=32, checkpoint_interval=checkpoint_interval,
                    anchor_rollover_chunk=1_000_000, top_k=top_k, block_size_l=block_size_l,
                    provenance_budget_frac=prov_frac,
                )
                bsvc, _ = ErasureService.create_or_open(base_db, kernel, cfg, prefix_events=ds.prefix_events)
                t_ing0 = time.perf_counter()
                for e in post_events:
                    bsvc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
                ing_ms_mean = ((time.perf_counter() - t_ing0) * 1000.0) / max(1, len(post_events))
                bsvc.store.wal_checkpoint_truncate()
                bsvc.close()

                lats, repair_bs, prov_bs, reused_b, replayed_b, skipped_t, exec_t, val_ms, tr_ms = [], [], [], [], [], [], [], [], []
                mismatches = 0
                b_violations = 0
                restart_ms = 0.0
                db_sz = 0
                wal_sz = 0

                for r_idx, req_ev in enumerate(requests):
                    run_db = Path(td) / f"r_{dataset_name}_{b_label}_{pol_name}_{r_idx}.sqlite"
                    shutil.copy2(base_db, run_db)
                    svc, _ = ErasureService.create_or_open(run_db, kernel, cfg)
                    dres = svc.delete(f"req-{r_idx:03d}", req_ev.event_id)
                    bm = svc.last_block_metrics
                    bd = dres.budget
                    if not bd.within_budget:
                        b_violations += 1
                    lats.append(dres.latency_ms)
                    repair_bs.append(bd.total_repair_bytes)
                    prov_bs.append(bd.prov_block_bytes)
                    reused_b.append(bm.blocks_reused if bm else 0)
                    replayed_b.append(bm.blocks_replayed if bm else 0)
                    skipped_t.append(bm.transitions_skipped if bm else 0)
                    exec_t.append(bm.transitions_executed if bm else 0)
                    val_ms.append(bm.selector_validation_ms if bm else 0.0)
                    tr_ms.append(bm.tracing_ms if bm else 0.0)
                    if r_idx in oracles:
                        cmp = compare_nbr_states(svc.snapshot_nbr_state(probes), oracles[r_idx])
                        if not cmp.exact_match:
                            mismatches += 1
                    if r_idx == len(requests) - 1:
                        db_sz = bd.db_file_bytes
                        wal_sz = bd.wal_file_bytes
                        svc.close()
                        t_rec0 = time.perf_counter()
                        rsvc, _ = ErasureService.create_or_open(run_db, kernel, cfg)
                        _ = rsvc.predict(probes[0].source, probes[0].destination, probes[0].timestamp)
                        restart_ms = (time.perf_counter() - t_rec0) * 1000.0
                        rsvc.close()
                    else:
                        svc.close()
                    raw_rows.append({
                        "dataset": dataset_name,
                        "budget_label": b_label,
                        "budget_b": budget_b,
                        "policy": pol_name,
                        "provenance_budget_frac": prov_frac,
                        "req_idx": r_idx,
                        "event_id": req_ev.event_id,
                        "position": req_ev.position,
                        "latency_ms": dres.latency_ms,
                        "committed_repair_bytes": bd.total_repair_bytes,
                        "prov_block_bytes": bd.prov_block_bytes,
                        "blocks_reused": bm.blocks_reused if bm else 0,
                        "blocks_replayed": bm.blocks_replayed if bm else 0,
                        "transitions_executed": bm.transitions_executed if bm else 0,
                        "transitions_skipped": bm.transitions_skipped if bm else 0,
                        "selector_validation_ms": bm.selector_validation_ms if bm else 0.0,
                        "tracing_ms": bm.tracing_ms if bm else 0.0,
                        "within_budget": bd.within_budget,
                    })

                agg_cells.append({
                    "dataset": dataset_name,
                    "budget_label": b_label,
                    "budget_b": budget_b,
                    "policy": pol_name,
                    "n_requests": len(requests),
                    "p50_ms": round(float(np.percentile(lats, 50)), 3),
                    "p95_ms": round(float(np.percentile(lats, 95)), 3),
                    "committed_repair_bytes_mean": round(float(np.mean(repair_bs)), 1),
                    "prov_block_bytes_mean": round(float(np.mean(prov_bs)), 1),
                    "blocks_reused_mean": round(float(np.mean(reused_b)), 2),
                    "blocks_replayed_mean": round(float(np.mean(replayed_b)), 2),
                    "transitions_executed_mean": round(float(np.mean(exec_t)), 2),
                    "transitions_skipped_mean": round(float(np.mean(skipped_t)), 2),
                    "selector_validation_ms_mean": round(float(np.mean(val_ms)), 3),
                    "tracing_ms_mean": round(float(np.mean(tr_ms)), 3),
                    "ingest_ms_per_event": round(ing_ms_mean, 3),
                    "restart_to_first_pred_ms": round(restart_ms, 3),
                    "db_file_bytes": db_sz,
                    "wal_file_bytes": wal_sz,
                    "oracle_spot_checks": len(oracles),
                    "oracle_mismatches": mismatches,
                    "budget_violations": b_violations,
                })

    meta = {
        "dataset": dataset_name,
        "max_events": max_events,
        "num_nodes": ds.num_nodes,
        "raw_feature_dim": ds.raw_feature_dim,
        "proj_feat_dim": proj_dim,
        "train_events": len(ds.train_events),
        "val_events": len(ds.val_events),
        "post_events": len(post_events),
        "horizon_h": horizon_h,
        "block_size_l": block_size_l,
        "checkpoint_interval": checkpoint_interval,
        "top_k": top_k,
        "val_ap": round(val_ap, 4),
        "model_id": kernel.model_id,
        "append_ms_per_ev_probe": round(append_ms_per_ev, 3),
        "budgets": dict(budgets),
        "n_requests": len(requests),
        "seed": seed,
    }
    return raw_rows, agg_cells, meta


def _make_figure(cells: list[dict[str, Any]], out_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    style = {
        "suffix_replay": ("#1f77b4", "o", "suffix_replay (checkpoints only)"),
        "provenance_blocks": ("#2ca02c", "s", "provenance_blocks (evictable reuse)"),
        "provenance_blocks_noreuse": ("#d62728", "^", "provenance_blocks_noreuse (control)"),
    }
    for ax, ds_name in zip(axes, ("wikipedia", "mooc")):
        sub = [c for c in cells if c["dataset"] == ds_name]
        for pol, (col, mk, lbl) in style.items():
            pts = sorted([c for c in sub if c["policy"] == pol], key=lambda x: x["committed_repair_bytes_mean"])
            if pts:
                xs = [p["committed_repair_bytes_mean"] / 1024.0 for p in pts]
                ys = [p["p95_ms"] for p in pts]
                ax.plot(xs, ys, marker=mk, color=col, linewidth=2.0, markersize=7, label=lbl)
        ax.set_title(f"{ds_name.title()} (Frozen NbrTGN, H=384, L=64)")
        ax.set_xlabel("Committed repair bytes (KiB)")
        ax.set_ylabel("p95 durable deletion latency (ms)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("p95 Durable Deletion Latency vs Committed Repair Storage", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    demo = run_demo()
    print("DEMO:", json.dumps(demo), flush=True)

    all_raw: list[dict[str, Any]] = []
    all_cells: list[dict[str, Any]] = []
    metas: dict[str, Any] = {}
    for ds_name in ("wikipedia", "mooc"):
        raw, cells, meta = _run_dataset_study(ds_name)
        all_raw.extend(raw)
        all_cells.extend(cells)
        metas[ds_name] = meta
        print(f"STUDY_{ds_name.upper()}:", json.dumps(cells, indent=2), flush=True)

    (OUT_DIR / "raw_results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in all_raw), encoding="utf-8"
    )
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    summary = {
        "note": "Matched serialized study on FrozenNbrTGNKernel (neighborhood-dependent GRU). "
                "dense_journal/LateGraph-style endpoint-only journal is excluded from main arms "
                "because its record format does not track neighborhood-read versions.",
        "peak_rss_mb": round(rss_mb, 1),
        "datasets": metas,
        "cells": all_cells,
        "demo": demo,
    }
    (OUT_DIR / "study_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _make_figure(all_cells, OUT_DIR / "p95_vs_budget.png")
    print("WROTE_FIGURE:", OUT_DIR / "p95_vs_budget.png", flush=True)


if __name__ == "__main__":
    main()
