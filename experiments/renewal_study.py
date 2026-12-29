"""Pass 4 — Preregistered S0/S1/P0/P1 (+ P1_noreuse) Checkpoint Renewal vs Provenance Study.

Strictly follows docs/experiment_protocol.md.
Outputs strictly to run/agy_out/renewal_study/ (preserves all prior directories).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from erasure.nbr_kernel import train_nbr_tgn
from erasure.nbr_oracle import compare_nbr_states, independent_nbr_replay
from erasure.service import ErasureService
from erasure.tgn import configure_deterministic_cpu
from erasure.tgn_attn import load_full_feature_dataset
from erasure.types import Event, Probe, ServiceConfig

OUT_DIR = Path("run/agy_out/renewal_study")

ARMS_4: dict[str, tuple[str, bool, float]] = {
    "S0": ("suffix_replay", False, 0.0),
    "S1": ("suffix_replay", True, 0.0),
    "P0": ("provenance_blocks", False, 0.6),
    "P1": ("provenance_blocks", True, 0.6),
}
ARMS_5: dict[str, tuple[str, bool, float]] = {
    **ARMS_4,
    "P1_noreuse": ("provenance_blocks_noreuse", True, 0.6),
}
COUNTERBALANCE_ORDERS = [
    ["S0", "S1", "P0", "P1"],
    ["P1", "P0", "S1", "S0"],
    ["S1", "P1", "S0", "P0"],
]

# Non-overlapping held-out windows strictly after [0..600) train/val and [600..1200) pilot
WINDOWS = [
    ("W1", 1200, 1800),
    ("W2", 1800, 2400),
    ("W3", 2400, 3000),
]

BUDGETS = {
    "wikipedia": [("tight", 156560), ("medium", 280992), ("generous", 419711)],
    "mooc": [("tight", 72008), ("medium", 176816), ("generous", 299479)],
}
PRIMARY_BUDGET = {
    "wikipedia": ("generous", 419711),
    "mooc": ("medium", 176816),
}
HORIZON_H = 384
BLOCK_L = 64
CKPT_INTERVAL = 64
TOP_K = 3
SHARD_SIZE = 32
N_SEQ = 30
N_ISO = 30


def _paired_bootstrap_ci(
    a: list[float], b: list[float], *, stat: str = "p95", n_boot: int = 2000, seed: int = 2026
) -> list[float]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    n = len(aa)
    rng = np.random.default_rng(seed)
    fn = (
        (lambda x: float(np.percentile(x, 95))) if stat == "p95"
        else ((lambda x: float(np.percentile(x, 50))) if stat == "p50" else (lambda x: float(np.mean(x))))
    )
    obs = fn(aa) - fn(bb)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = fn(aa[idx]) - fn(bb[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [round(obs, 3), round(float(lo), 3), round(float(hi), 3)]


def _prepare_dataset(ds_name: str, *, seed: int = 17):
    configure_deterministic_cpu(seed=seed, num_threads=1)
    # Train strictly on first 600 events (480 train + 120 val), zero overlap with pilot or W1-W3!
    ds_train = load_full_feature_dataset(
        ds_name, data_dir="data", max_events=1200, train_frac=0.40, val_frac=0.10
    )
    kernel, hist = train_nbr_tgn(
        num_nodes=ds_train.num_nodes,
        raw_feature_dim=ds_train.raw_feature_dim,
        train_events=ds_train.train_events,
        val_events=ds_train.val_events,
        dest_node_ids=ds_train.dest_node_ids,
        proj_feat_dim=min(8, ds_train.raw_feature_dim),
        memory_dim=8,
        time_dim=4,
        hidden_dim=16,
        top_k=TOP_K,
        epochs=3,
        tbptt_window=32,
        seed=seed,
    )
    ds_full = load_full_feature_dataset(
        ds_name, data_dir="data", max_events=3000, train_frac=0.40, val_frac=0.10
    )
    all_ev = sorted(ds_full.prefix_events + ds_full.post_events, key=lambda e: e.position)
    return kernel, hist[-1]["val_ap"] if hist else 0.0, ds_full.num_nodes, ds_full.raw_feature_dim, all_ev


def _build_window_events(all_ev: list[Event], lo: int, hi: int) -> tuple[list[Event], list[Event]]:
    """Pre-warm with [0..lo) shifted to <= 0; active post-deploy stream is [lo..hi) shifted to 1..600."""
    pre_raw = all_ev[:lo]
    post_raw = all_ev[lo:hi]
    pre_ev = [
        Event(-(len(pre_raw) - i - 1), e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=False, edge_type=e.edge_type)
        for i, e in enumerate(pre_raw)
    ]
    post_ev = [
        Event(i + 1, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=True, edge_type=e.edge_type)
        for i, e in enumerate(post_raw)
    ]
    return pre_ev, post_ev


def _build_schedule(post_ev: list[Event], mode: str, *, n: int = N_SEQ, seed: int = 17) -> list[Event]:
    head = post_ev[-1].position
    elig = [e for e in post_ev if max(1, head - HORIZON_H + 1) <= e.position <= head]
    if mode == "ascending":
        idxs = np.linspace(0, len(elig) - 1, n, dtype=int)
        return [elig[int(i)] for i in idxs]
    if mode == "descending":
        idxs = np.linspace(0, len(elig) - 1, n, dtype=int)[::-1]
        return [elig[int(i)] for i in idxs]
    if mode == "randomized":
        idxs = np.linspace(0, len(elig) - 1, n, dtype=int)
        rng = np.random.default_rng(seed)
        rng.shuffle(idxs)
        return [elig[int(i)] for i in idxs]
    if mode == "clustered":
        # Cluster all n targets inside a single local contiguous ~48-event span near mid-window
        mid = len(elig) // 2
        start = max(0, mid - n // 2)
        return elig[start : start + n]
    raise ValueError(f"Unknown schedule mode: {mode}")


def _make_base_db(
    db_path: Path, kernel, num_nodes: int, feat_dim: int, budget_b: int,
    policy: str, refresh: bool, prov_frac: float, pre_ev: list[Event], post_ev: list[Event]
) -> tuple[ServiceConfig, float]:
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy=policy, num_nodes=num_nodes,
        memory_dim=8, feature_dim=feat_dim, horizon_h=HORIZON_H, budget_b=budget_b,
        shard_size=SHARD_SIZE, checkpoint_interval=CKPT_INTERVAL, anchor_rollover_chunk=1_000_000,
        top_k=TOP_K, block_size_l=BLOCK_L, provenance_budget_frac=prov_frac,
        block_codec="bin_v2", checkpoint_refresh=refresh,
    )
    svc, _ = ErasureService.create_or_open(db_path, kernel, cfg, prefix_events=pre_ev)
    t0 = time.perf_counter()
    for e in post_ev:
        svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
    ing_ms = ((time.perf_counter() - t0) * 1000.0) / len(post_ev)
    svc.store.wal_checkpoint_truncate()
    svc.close()
    return cfg, ing_ms


def _run_cumulative_cell(
    td: Path, ds_name: str, win_name: str, budget_label: str, budget_b: int,
    schedule_name: str, reqs: list[Event], arm_names: list[str],
    kernel, num_nodes: int, feat_dim: int, pre_ev: list[Event], post_ev: list[Event],
    *, save_timeline: bool = False, cell_tag: str = "cum",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    all_ev = pre_ev + post_ev
    deleted_ids = {e.event_id for e in reqs}
    probes = [Probe(e.source, e.destination, float(post_ev[-1].timestamp + 1.0)) for e in post_ev[-3:]]
    oracle_end = independent_nbr_replay(
        kernel, num_nodes=num_nodes, events=all_ev,
        deleted_ids=deleted_ids, head_position=post_ev[-1].position, top_k=TOP_K, probes=probes,
    )
    arm_summaries: dict[str, Any] = {}
    timelines: list[dict[str, Any]] = []

    for arm in arm_names:
        policy, refresh, prov_frac = ARMS_5[arm]
        db_base = td / f"{cell_tag}_base_{ds_name}_{win_name}_{budget_label}_{schedule_name}_{arm}.sqlite"
        cfg, ing_ms = _make_base_db(db_base, kernel, num_nodes, feat_dim, budget_b, policy, refresh, prov_frac, pre_ev, post_ev)
        svc, _ = ErasureService.create_or_open(db_base, kernel, cfg)

        lats, start_cuts, execs, skips, reused, renewed_kept, renewed_ev = [], [], [], [], [], [], []
        rep_b, prov_b, wid_b, rn_io, bv = [], [], [], [], 0
        for ri, ev in enumerate(reqs):
            dres = svc.delete(f"{arm}-{ri:03d}", ev.event_id)
            bm = svc.last_block_metrics
            assert bm is not None
            lats.append(dres.latency_ms)
            start_cuts.append(bm.start_cut)
            execs.append(bm.transitions_executed)
            skips.append(bm.transitions_skipped)
            reused.append(bm.blocks_reused)
            renewed_kept.append(len(bm.ckpts_renewed_kept))
            renewed_ev.append(len(bm.ckpts_renewed_evicted))
            rep_b.append(dres.budget.total_repair_bytes)
            prov_b.append(dres.budget.prov_block_bytes)
            wid_b.append(dres.budget.writer_id_bytes)
            rn_io.append(bm.renewal_io_ms)
            if not dres.budget.within_budget:
                bv += 1
            if save_timeline:
                timelines.append({
                    "dataset": ds_name, "window": win_name, "budget_label": budget_label,
                    "schedule": schedule_name, "arm": arm, "req_idx": ri,
                    "target_pos": ev.position, "start_cut": bm.start_cut,
                    "ckpts_retired": len(bm.ckpts_retired),
                    "ckpts_renewed_kept": len(bm.ckpts_renewed_kept),
                    "ckpts_renewed_evicted": len(bm.ckpts_renewed_evicted),
                    "blocks_reused": bm.blocks_reused,
                    "transitions_executed": bm.transitions_executed,
                    "transitions_skipped": bm.transitions_skipped,
                    "latency_ms": round(dres.latency_ms, 3),
                    "renewal_io_ms": round(bm.renewal_io_ms, 3),
                    "total_repair_bytes": dres.budget.total_repair_bytes,
                    "prov_block_bytes": dres.budget.prov_block_bytes,
                    "writer_id_bytes": dres.budget.writer_id_bytes,
                })

        snap = svc.snapshot_nbr_state(probes)
        cmp_res = compare_nbr_states(snap, oracle_end)
        svc.close()
        assert cmp_res.exact_match, f"ORACLE MISMATCH in {ds_name}/{win_name}/{schedule_name}/{arm}: {cmp_res.summary}"

        arm_summaries[arm] = {
            "n_requests": len(reqs),
            "total_ms": round(float(np.sum(lats)), 2),
            "mean_ms": round(float(np.mean(lats)), 3),
            "p50_ms": round(float(np.percentile(lats, 50)), 3),
            "p95_ms": round(float(np.percentile(lats, 95)), 3),
            "mean_start_cut": round(float(np.mean(start_cuts)), 1),
            "total_transitions_executed": int(np.sum(execs)),
            "total_transitions_skipped": int(np.sum(skips)),
            "total_blocks_reused": int(np.sum(reused)),
            "total_ckpts_renewed_kept": int(np.sum(renewed_kept)),
            "total_ckpts_renewed_evicted": int(np.sum(renewed_ev)),
            "mean_repair_bytes": round(float(np.mean(rep_b)), 1),
            "mean_prov_block_bytes": round(float(np.mean(prov_b)), 1),
            "mean_writer_id_bytes": round(float(np.mean(wid_b)), 1),
            "mean_unused_budget_bytes": round(float(budget_b - np.mean(rep_b)), 1),
            "total_renewal_io_ms": round(float(np.sum(rn_io)), 2),
            "ingest_ms_per_event": round(ing_ms, 3),
            "budget_violations": bv,
            "oracle_exact_match": cmp_res.exact_match,
        }
    return {
        "dataset": ds_name, "window": win_name, "budget_label": budget_label,
        "budget_b": budget_b, "schedule": schedule_name, "arm_order": arm_names,
        "arms": arm_summaries,
    }, timelines


def _run_isolated_cell(
    td: Path, ds_name: str, win_name: str, budget_label: str, budget_b: int,
    reqs: list[Event], arm_names: list[str],
    kernel, num_nodes: int, feat_dim: int, pre_ev: list[Event], post_ev: list[Event],
) -> dict[str, Any]:
    all_ev = pre_ev + post_ev
    probes = [Probe(e.source, e.destination, float(post_ev[-1].timestamp + 1.0)) for e in post_ev[-3:]]
    check_idxs = {0, len(reqs) // 2, len(reqs) - 1}
    oracles = {
        ci: independent_nbr_replay(
            kernel, num_nodes=num_nodes, events=all_ev,
            deleted_ids={reqs[ci].event_id}, head_position=post_ev[-1].position, top_k=TOP_K, probes=probes,
        )
        for ci in check_idxs
    }
    arm_lats: dict[str, list[float]] = {}
    arm_summaries: dict[str, Any] = {}
    for arm in arm_names:
        policy, refresh, prov_frac = ARMS_5[arm]
        db_base = td / f"iso_base_{ds_name}_{win_name}_{budget_label}_{arm}.sqlite"
        cfg, ing_ms = _make_base_db(db_base, kernel, num_nodes, feat_dim, budget_b, policy, refresh, prov_frac, pre_ev, post_ev)
        lats, skips, reused, rep_b, prov_b, wid_b, rn_io, bv, mm = [], [], [], [], [], [], [], 0, 0
        for ri, ev in enumerate(reqs):
            rdb = td / f"iso_r_{ds_name}_{win_name}_{arm}_{ri}.sqlite"
            shutil.copy2(db_base, rdb)
            svc, _ = ErasureService.create_or_open(rdb, kernel, cfg)
            dres = svc.delete(f"iso-{ri:03d}", ev.event_id)
            bm = svc.last_block_metrics
            assert bm is not None
            lats.append(dres.latency_ms)
            skips.append(bm.transitions_skipped)
            reused.append(bm.blocks_reused)
            rep_b.append(dres.budget.total_repair_bytes)
            prov_b.append(dres.budget.prov_block_bytes)
            wid_b.append(dres.budget.writer_id_bytes)
            rn_io.append(bm.renewal_io_ms)
            if not dres.budget.within_budget:
                bv += 1
            if ri in oracles:
                cmp_res = compare_nbr_states(svc.snapshot_nbr_state(probes), oracles[ri])
                if not cmp_res.exact_match:
                    mm += 1
                    raise AssertionError(f"ISOLATED ORACLE MISMATCH {ds_name}/{win_name}/{arm}/req{ri}")
            svc.close()
        arm_lats[arm] = lats
        arm_summaries[arm] = {
            "n_requests": len(reqs),
            "p50_ms": round(float(np.percentile(lats, 50)), 3),
            "p95_ms": round(float(np.percentile(lats, 95)), 3),
            "mean_ms": round(float(np.mean(lats)), 3),
            "mean_transitions_skipped": round(float(np.mean(skips)), 2),
            "mean_blocks_reused": round(float(np.mean(reused)), 2),
            "mean_repair_bytes": round(float(np.mean(rep_b)), 1),
            "mean_prov_block_bytes": round(float(np.mean(prov_b)), 1),
            "mean_writer_id_bytes": round(float(np.mean(wid_b)), 1),
            "mean_renewal_io_ms": round(float(np.mean(rn_io)), 3),
            "ingest_ms_per_event": round(ing_ms, 3),
            "budget_violations": bv,
            "oracle_mismatches": mm,
        }
    paired_ci = {
        "P1_minus_S1_p50_ms": _paired_bootstrap_ci(arm_lats["P1"], arm_lats["S1"], stat="p50"),
        "P1_minus_S1_p95_ms": _paired_bootstrap_ci(arm_lats["P1"], arm_lats["S1"], stat="p95"),
        "S1_minus_S0_p50_ms": _paired_bootstrap_ci(arm_lats["S1"], arm_lats["S0"], stat="p50"),
        "S1_minus_S0_p95_ms": _paired_bootstrap_ci(arm_lats["S1"], arm_lats["S0"], stat="p95"),
        "P1_minus_P0_p50_ms": _paired_bootstrap_ci(arm_lats["P1"], arm_lats["P0"], stat="p50"),
        "P1_minus_P0_p95_ms": _paired_bootstrap_ci(arm_lats["P1"], arm_lats["P0"], stat="p95"),
    }
    return {
        "dataset": ds_name, "window": win_name, "budget_label": budget_label,
        "budget_b": budget_b, "arm_order": arm_names, "arms": arm_summaries,
        "paired_bootstrap_95ci": paired_ci,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    datasets = {
        "mooc": _prepare_dataset("mooc", seed=17),
        "wikipedia": _prepare_dataset("wikipedia", seed=17),
    }
    cum_results: list[dict[str, Any]] = []
    iso_results: list[dict[str, Any]] = []
    budget_results: list[dict[str, Any]] = []
    timelines: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)

        # 1. Primary 4-arm (+ P1_noreuse ablation on W1 ascending) cumulative study across W1, W2, W3
        for ds_name in ("mooc", "wikipedia"):
            kernel, val_ap, num_nodes, feat_dim, all_ev = datasets[ds_name]
            b_label, b_val = PRIMARY_BUDGET[ds_name]
            for wi, (win_name, lo, hi) in enumerate(WINDOWS):
                pre_ev, post_ev = _build_window_events(all_ev, lo, hi)
                order = list(COUNTERBALANCE_ORDERS[wi % len(COUNTERBALANCE_ORDERS)])
                for sched in ("ascending", "descending", "randomized", "clustered"):
                    reqs = _build_schedule(post_ev, sched, n=N_SEQ, seed=17 + wi * 100)
                    arm_names = order + (["P1_noreuse"] if (win_name == "W1" and sched == "ascending") else [])
                    save_tl = (win_name == "W1" and sched == "ascending")
                    print(f"[CUM] {ds_name} {win_name} {b_label} {sched} order={arm_names}", flush=True)
                    res, tl = _run_cumulative_cell(
                        td, ds_name, win_name, b_label, b_val, sched, reqs, arm_names,
                        kernel, num_nodes, feat_dim, pre_ev, post_ev, save_timeline=save_tl,
                    )
                    cum_results.append(res)
                    timelines.extend(tl)
                    s0, s1, p0, p1 = res["arms"]["S0"], res["arms"]["S1"], res["arms"]["P0"], res["arms"]["P1"]
                    print(
                        f"  -> total_ms S0={s0['total_ms']:.0f} S1={s1['total_ms']:.0f} P0={p0['total_ms']:.0f} P1={p1['total_ms']:.0f}"
                        + (f" P1_noreuse={res['arms']['P1_noreuse']['total_ms']:.0f}" if "P1_noreuse" in res["arms"] else "")
                        + f" | start_cut S0={s0['mean_start_cut']:.0f} S1={s1['mean_start_cut']:.0f} P1={p1['mean_start_cut']:.0f}"
                        + f" | P1_skip={p1['total_transitions_skipped']}",
                        flush=True,
                    )

        # 2. Isolated single-delete matched study across W1, W2, W3
        for ds_name in ("mooc", "wikipedia"):
            kernel, _, num_nodes, feat_dim, all_ev = datasets[ds_name]
            b_label, b_val = PRIMARY_BUDGET[ds_name]
            for wi, (win_name, lo, hi) in enumerate(WINDOWS):
                pre_ev, post_ev = _build_window_events(all_ev, lo, hi)
                order = list(COUNTERBALANCE_ORDERS[wi % len(COUNTERBALANCE_ORDERS)])
                reqs = _build_schedule(post_ev, "ascending", n=N_ISO, seed=17 + wi * 100)
                print(f"[ISO] {ds_name} {win_name} {b_label} order={order}", flush=True)
                ires = _run_isolated_cell(
                    td, ds_name, win_name, b_label, b_val, reqs, order,
                    kernel, num_nodes, feat_dim, pre_ev, post_ev,
                )
                iso_results.append(ires)
                print(
                    f"  -> P1-S1 p50={ires['paired_bootstrap_95ci']['P1_minus_S1_p50_ms']} "
                    f"p95={ires['paired_bootstrap_95ci']['P1_minus_S1_p95_ms']}",
                    flush=True,
                )

        # 3. Budget sweep (fixed H=384) on W1 ascending cumulative sequences
        for ds_name in ("mooc", "wikipedia"):
            kernel, _, num_nodes, feat_dim, all_ev = datasets[ds_name]
            pre_ev, post_ev = _build_window_events(all_ev, WINDOWS[0][1], WINDOWS[0][2])
            reqs = _build_schedule(post_ev, "ascending", n=N_SEQ, seed=17)
            for b_label, b_val in BUDGETS[ds_name]:
                print(f"[BUD] {ds_name} W1 {b_label} B={b_val}", flush=True)
                bres, _ = _run_cumulative_cell(
                    td, ds_name, "W1", b_label, b_val, "ascending", reqs, ["S0", "S1", "P0", "P1"],
                    kernel, num_nodes, feat_dim, pre_ev, post_ev, cell_tag="bud",
                )
                budget_results.append(bres)
                s0, s1, p1 = bres["arms"]["S0"], bres["arms"]["S1"], bres["arms"]["P1"]
                print(f"  -> S0={s0['total_ms']:.0f} S1={s1['total_ms']:.0f} P1={p1['total_ms']:.0f} P1_skip={p1['total_transitions_skipped']}", flush=True)

    summary = {
        "protocol": "docs/experiment_protocol.md",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "models": {
            "mooc_val_ap": round(datasets["mooc"][1], 4),
            "wikipedia_val_ap": round(datasets["wikipedia"][1], 4),
        },
        "config": {
            "horizon_h": HORIZON_H, "block_size_l": BLOCK_L, "checkpoint_interval": CKPT_INTERVAL,
            "top_k": TOP_K, "shard_size": SHARD_SIZE, "n_seq": N_SEQ, "n_iso": N_ISO,
            "windows": WINDOWS, "primary_budget": PRIMARY_BUDGET, "codec": "bin_v2",
        },
        "cumulative": cum_results,
        "isolated": iso_results,
        "budget_sweep_w1_ascending": budget_results,
    }
    (OUT_DIR / "renewal_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "w1_ascending_timeline.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in timelines), encoding="utf-8"
    )
    print(f"DONE in {summary['elapsed_s']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
