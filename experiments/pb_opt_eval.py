"""Isolated codec benchmark (json_v1 vs bin_v2), held-out 100-request study,
and pilot-fitted frozen trace-admission evaluation on Wikipedia & MOOC.

Writes strictly to run/agy_out/pb_opt_pass/. Preserves all prior artifacts.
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
from erasure.provenance_blocks import BlockRecord
from erasure.service import ErasureService
from erasure.tgn import configure_deterministic_cpu
from erasure.tgn_attn import load_full_feature_dataset
from erasure.types import Probe, ServiceConfig

OUT_DIR = Path("run/agy_out/pb_opt_pass")


def _paired_bootstrap_ci(
    a: list[float],
    b: list[float],
    *,
    stat: str = "mean",
    n_boot: int = 2000,
    seed: int = 12345,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI for stat(a) - stat(b) over paired requests."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    n = len(arr_a)
    rng = np.random.default_rng(seed)
    fn = (lambda x: float(np.mean(x))) if stat == "mean" else (
        (lambda x: float(np.percentile(x, 50))) if stat == "p50" else (lambda x: float(np.percentile(x, 95)))
    )
    obs = fn(arr_a) - fn(arr_b)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = fn(arr_a[idx]) - fn(arr_b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(obs, 3), round(float(lo), 3), round(float(hi), 3)


def _train_frozen_model(dataset_name: str, *, seed: int = 17, max_events: int = 1800):
    configure_deterministic_cpu(seed=seed, num_threads=1)
    # Train strictly on first 600 events (480 train + 120 val), identical to Stage 5!
    ds_train = load_full_feature_dataset(
        dataset_name, data_dir="data", max_events=1200, train_frac=0.40, val_frac=0.10
    )
    proj_dim = min(8, ds_train.raw_feature_dim)
    kernel, hist = train_nbr_tgn(
        num_nodes=ds_train.num_nodes,
        raw_feature_dim=ds_train.raw_feature_dim,
        train_events=ds_train.train_events,
        val_events=ds_train.val_events,
        dest_node_ids=ds_train.dest_node_ids,
        proj_feat_dim=proj_dim,
        memory_dim=8,
        time_dim=4,
        hidden_dim=16,
        top_k=3,
        epochs=3,
        tbptt_window=32,
        seed=seed,
    )
    ds_full = load_full_feature_dataset(
        dataset_name, data_dir="data", max_events=max_events, train_frac=0.40, val_frac=0.10
    )
    # Re-partition using exact chronological cut: [0..600) prefix, [600..1200) pilot, [1200..1800) held-out!
    all_ev = sorted(ds_full.prefix_events + ds_full.post_events, key=lambda e: e.position)
    # Build fresh Events indexed so prefix ends at 0, pilot is 1..600, held-out is 601..1200
    from erasure.types import Event
    prefix_ev = [
        Event(-(600 - i - 1), e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=False, edge_type=e.edge_type)
        for i, e in enumerate(all_ev[:600])
    ]
    pilot_ev = [
        Event(i + 1, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=True, edge_type=e.edge_type)
        for i, e in enumerate(all_ev[600:1200])
    ]
    heldout_ev = [
        Event(600 + i + 1, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=True, edge_type=e.edge_type)
        for i, e in enumerate(all_ev[1200:1800])
    ]
    # Note: kernel may see nodes in [1200..1800) — train_nbr_tgn uses zero-init memories & node-agnostic MLP weights,
    # so num_nodes = ds_full.num_nodes works cleanly with zero retraining!
    return kernel, hist[-1]["val_ap"] if hist else 0.0, ds_full.num_nodes, ds_full.raw_feature_dim, prefix_ev, pilot_ev, heldout_ev


def _step3_isolated_codec(ds_name: str, kernel, num_nodes: int, feat_dim: int, prefix_ev, pilot_ev, budgets: list[tuple[str, int]]) -> dict[str, Any]:
    """Step 3A (same blocks/requests) + Step 3B (same byte cap B) comparing json_v1 vs bin_v2."""
    with tempfile.TemporaryDirectory() as td:
        # 3A: Same exact retained blocks, compare encode/decode time & byte size directly
        db = Path(td) / "iso.sqlite"
        cfg = ServiceConfig(
            model_id=kernel.model_id, policy="provenance_blocks", num_nodes=num_nodes,
            memory_dim=8, feature_dim=feat_dim, horizon_h=384, budget_b=20_000_000,
            shard_size=32, checkpoint_interval=64, anchor_rollover_chunk=1_000_000,
            top_k=3, block_size_l=64, provenance_budget_frac=0.9, block_codec="json_v1",
        )
        svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=prefix_ev)
        for e in pilot_ev:
            svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
        blocks = [b for b in svc.store.load_prov_blocks().values() if b is not None]
        svc.close()

        codec_3a = {}
        for codec in ("json_v1", "bin_v2"):
            blobs = []
            t0 = time.perf_counter()
            for _ in range(5):
                blobs = [b.encode(codec=codec) for b in blocks]
            enc_ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
            t0 = time.perf_counter()
            for _ in range(5):
                for bl, ck in blobs:
                    assert BlockRecord.decode(bl, expected_checksum=ck) is not None
            dec_ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
            sizes = [len(bl) for bl, _ in blobs]
            codec_3a[codec] = {
                "n_blocks": len(blocks),
                "total_bytes": sum(sizes),
                "mean_block_bytes": round(float(np.mean(sizes)), 1),
                "encode_all_blocks_ms": round(enc_ms, 3),
                "decode_all_blocks_ms": round(dec_ms, 3),
            }

        # 3B: Same byte cap B across json_v1 vs bin_v2 (30 paired requests)
        head_pos = pilot_ev[-1].position
        elig = [e for e in pilot_ev if max(1, head_pos - 384 + 1) <= e.position <= head_pos]
        reqs = elig[::max(1, len(elig) // 30)][:30]
        rng = np.random.default_rng(17 + 99)
        cells_3b = []
        for b_label, budget_b in budgets:
            codecs = ["json_v1", "bin_v2"]
            rng.shuffle(codecs)
            for codec in codecs:
                bdb = Path(td) / f"b_{ds_name}_{b_label}_{codec}.sqlite"
                bcfg = ServiceConfig(
                    model_id=kernel.model_id, policy="provenance_blocks", num_nodes=num_nodes,
                    memory_dim=8, feature_dim=feat_dim, horizon_h=384, budget_b=budget_b,
                    shard_size=32, checkpoint_interval=64, anchor_rollover_chunk=1_000_000,
                    top_k=3, block_size_l=64, provenance_budget_frac=0.6, block_codec=codec,
                )
                bsvc, _ = ErasureService.create_or_open(bdb, kernel, bcfg, prefix_events=prefix_ev)
                t_ing = time.perf_counter()
                for e in pilot_ev:
                    bsvc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
                ing_ms = ((time.perf_counter() - t_ing) * 1000.0) / len(pilot_ev)
                n_blocks_init = bsvc.budget_breakdown().num_prov_blocks
                prov_b_init = bsvc.budget_breakdown().prov_block_bytes
                bsvc.store.wal_checkpoint_truncate()
                bsvc.close()

                lats, reused, rep_b, b_viol = [], [], [], 0
                for ri, ev in enumerate(reqs):
                    rdb = Path(td) / f"r_{b_label}_{codec}_{ri}.sqlite"
                    shutil.copy2(bdb, rdb)
                    rsvc, _ = ErasureService.create_or_open(rdb, kernel, bcfg)
                    dres = rsvc.delete(f"c-{ri}", ev.event_id)
                    bm = rsvc.last_block_metrics
                    lats.append(dres.latency_ms)
                    reused.append(bm.blocks_reused if bm else 0)
                    rep_b.append(dres.budget.total_repair_bytes)
                    if not dres.budget.within_budget:
                        b_viol += 1
                    rsvc.close()
                cells_3b.append({
                    "dataset": ds_name,
                    "budget_label": b_label,
                    "budget_b": budget_b,
                    "codec": codec,
                    "blocks_stored_init": n_blocks_init,
                    "prov_bytes_init": prov_b_init,
                    "p50_ms": round(float(np.percentile(lats, 50)), 3),
                    "p95_ms": round(float(np.percentile(lats, 95)), 3),
                    "blocks_reused_mean": round(float(np.mean(reused)), 2),
                    "committed_repair_bytes_mean": round(float(np.mean(rep_b)), 1),
                    "ingest_ms_per_event": round(ing_ms, 3),
                    "budget_violations": b_viol,
                })
    return {"isolated_3a": codec_3a, "same_budget_3b": cells_3b}


def _step4_heldout_100(
    ds_name: str,
    budget_label: str,
    budget_b: int,
    kernel,
    num_nodes: int,
    feat_dim: int,
    prefix_ev,
    pilot_ev,
    heldout_ev,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Step 4: Fresh held-out chronological window [1200..1800) with 100 paired requests/cell."""
    # Ingest prefix + pilot as warm-start context? Keep exact chronological continuity!
    # Deploy held-out slice as the active post-deployment stream (pos 601..1200),
    # with prefix+pilot forming the clean anchor cut at 600 (wait: store requires prefix <= 0!).
    # So shift positions: prefix+pilot => <= 0, heldout => 1..600 (strictly disjoint from pilot!).
    from erasure.types import Event
    pre_all = [
        Event(-(len(prefix_ev) + len(pilot_ev) - i - 1), e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=False, edge_type=e.edge_type)
        for i, e in enumerate(prefix_ev + pilot_ev)
    ]
    post_h = [
        Event(i + 1, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=True, edge_type=e.edge_type)
        for i, e in enumerate(heldout_ev)
    ]
    all_h = pre_all + post_h
    head_pos = post_h[-1].position
    elig = [e for e in post_h if max(1, head_pos - 384 + 1) <= e.position <= head_pos]
    # 100 paired requests evenly stratified across the 384-event window
    idxs = np.linspace(0, len(elig) - 1, 100, dtype=int)
    reqs = [elig[int(i)] for i in idxs]
    probes = [Probe(e.source, e.destination, float(post_h[-1].timestamp + 1.0)) for e in post_h[-3:]]

    # Oracle spot checks at start, middle, end
    check_idxs = {0, 50, 99}
    oracles = {
        ci: independent_nbr_replay(
            kernel, num_nodes=num_nodes, events=all_h,
            deleted_ids={reqs[ci].event_id}, head_position=head_pos, top_k=3, probes=probes,
        )
        for ci in check_idxs
    }

    arms = [
        ("suffix_replay", "json_v1", 0.0),
        ("provenance_blocks", "json_v1", 0.6),
        ("provenance_blocks", "bin_v2", 0.6),
    ]
    rng = np.random.default_rng(2026)
    rng.shuffle(arms)
    per_arm_lats: dict[str, list[float]] = {}
    summary_arms: dict[str, Any] = {}
    raw_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        for pol, codec, prov_frac in arms:
            arm_key = f"{pol}__{codec}"
            bdb = Path(td) / f"ho_{ds_name}_{arm_key}.sqlite"
            cfg = ServiceConfig(
                model_id=kernel.model_id, policy=pol, num_nodes=num_nodes,
                memory_dim=8, feature_dim=feat_dim, horizon_h=384, budget_b=budget_b,
                shard_size=32, checkpoint_interval=64, anchor_rollover_chunk=1_000_000,
                top_k=3, block_size_l=64, provenance_budget_frac=prov_frac, block_codec=codec,
            )
            bsvc, _ = ErasureService.create_or_open(bdb, kernel, cfg, prefix_events=pre_all)
            t_ing = time.perf_counter()
            for e in post_h:
                bsvc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
            ing_ms = ((time.perf_counter() - t_ing) * 1000.0) / len(post_h)
            bsvc.store.wal_checkpoint_truncate()
            bsvc.close()

            lats, reused, rep_b, prov_b, skip_t, fb_cnt, mm, bv = [], [], [], [], [], 0, 0, 0
            for ri, ev in enumerate(reqs):
                rdb = Path(td) / f"r_{arm_key}_{ri}.sqlite"
                shutil.copy2(bdb, rdb)
                rsvc, _ = ErasureService.create_or_open(rdb, kernel, cfg)
                dres = rsvc.delete(f"ho-{ri:03d}", ev.event_id)
                bm = rsvc.last_block_metrics
                lats.append(dres.latency_ms)
                reused.append(bm.blocks_reused if bm else 0)
                skip_t.append(bm.transitions_skipped if bm else 0)
                rep_b.append(dres.budget.total_repair_bytes)
                prov_b.append(dres.budget.prov_block_bytes)
                if bm and bm.work_limit_exceeded:
                    fb_cnt += 1
                if not dres.budget.within_budget:
                    bv += 1
                if ri in oracles:
                    if not compare_nbr_states(rsvc.snapshot_nbr_state(probes), oracles[ri]).exact_match:
                        mm += 1
                rsvc.close()
                raw_rows.append({
                    "study": "heldout_100",
                    "dataset": ds_name,
                    "budget_label": budget_label,
                    "budget_b": budget_b,
                    "arm": arm_key,
                    "req_idx": ri,
                    "event_id": ev.event_id,
                    "latency_ms": dres.latency_ms,
                    "committed_repair_bytes": dres.budget.total_repair_bytes,
                    "prov_block_bytes": dres.budget.prov_block_bytes,
                    "blocks_reused": bm.blocks_reused if bm else 0,
                    "transitions_skipped": bm.transitions_skipped if bm else 0,
                })
            per_arm_lats[arm_key] = lats
            summary_arms[arm_key] = {
                "n_requests": len(reqs),
                "p50_ms": round(float(np.percentile(lats, 50)), 3),
                "p95_ms": round(float(np.percentile(lats, 95)), 3),
                "mean_ms": round(float(np.mean(lats)), 3),
                "committed_repair_bytes_mean": round(float(np.mean(rep_b)), 1),
                "prov_block_bytes_mean": round(float(np.mean(prov_b)), 1),
                "blocks_reused_mean": round(float(np.mean(reused)), 2),
                "transitions_skipped_mean": round(float(np.mean(skip_t)), 2),
                "ingest_ms_per_event": round(ing_ms, 3),
                "fallback_count": fb_cnt,
                "oracle_spot_checks": len(check_idxs),
                "oracle_mismatches": mm,
                "budget_violations": bv,
            }

    # Paired bootstrap CIs vs suffix_replay and bin_v2 vs json_v1
    paired = {
        "bin_v2_minus_json_v1_p50_ms": _paired_bootstrap_ci(
            per_arm_lats["provenance_blocks__bin_v2"], per_arm_lats["provenance_blocks__json_v1"], stat="p50"
        ),
        "bin_v2_minus_json_v1_p95_ms": _paired_bootstrap_ci(
            per_arm_lats["provenance_blocks__bin_v2"], per_arm_lats["provenance_blocks__json_v1"], stat="p95"
        ),
        "bin_v2_minus_suffix_p50_ms": _paired_bootstrap_ci(
            per_arm_lats["provenance_blocks__bin_v2"], per_arm_lats["suffix_replay__json_v1"], stat="p50"
        ),
        "bin_v2_minus_suffix_p95_ms": _paired_bootstrap_ci(
            per_arm_lats["provenance_blocks__bin_v2"], per_arm_lats["suffix_replay__json_v1"], stat="p95"
        ),
    }
    return {"dataset": ds_name, "budget_label": budget_label, "budget_b": budget_b, "arms": summary_arms, "paired_bootstrap_95ci": paired}, raw_rows


def _step5_mooc_trace_admission(
    kernel, num_nodes: int, feat_dim: int, prefix_ev, pilot_ev, heldout_ev, budget_b: int
) -> dict[str, Any]:
    """Step 5: Pilot-fitted, frozen trace-admission rule on MOOC (sequential 60-delete stream).

    Rule fitted on pilot (where block reuse == 0.00):
      After K=2 consecutive deletions with 0 reused blocks, pause provenance block tracing/writes
      (routing directly to suffix_replay) for P=16 deletions, then probe 1 deletion with tracing
      enabled. All decision logic & abandoned/probe work are charged directly to latency.
    """
    from erasure.types import Event
    pre_all = [
        Event(-(len(prefix_ev) + len(pilot_ev) - i - 1), e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=False, edge_type=e.edge_type)
        for i, e in enumerate(prefix_ev + pilot_ev)
    ]
    post_h = [
        Event(i + 1, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=True, edge_type=e.edge_type)
        for i, e in enumerate(heldout_ev)
    ]
    elig = [e for e in post_h if max(1, post_h[-1].position - 384 + 1) <= e.position <= post_h[-1].position]
    # 60 sequential cumulative deletes across the held-out MOOC window
    idxs = np.linspace(0, len(elig) - 1, 60, dtype=int)
    reqs = [elig[int(i)] for i in idxs]
    K_FROZEN, P_FROZEN = 2, 16

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        for mode in ("suffix_replay", "always_trace_bin_v2", "adaptive_trace_bin_v2"):
            db = Path(td) / f"adm_{mode}.sqlite"
            cfg_pb = ServiceConfig(
                model_id=kernel.model_id,
                policy=("suffix_replay" if mode == "suffix_replay" else "provenance_blocks"),
                num_nodes=num_nodes, memory_dim=8, feature_dim=feat_dim, horizon_h=384,
                budget_b=budget_b, shard_size=32, checkpoint_interval=64, anchor_rollover_chunk=1_000_000,
                top_k=3, block_size_l=64, provenance_budget_frac=(0.0 if mode == "suffix_replay" else 0.6),
                block_codec="bin_v2",
            )
            cfg_sf = ServiceConfig(
                model_id=kernel.model_id, policy="suffix_replay",
                num_nodes=num_nodes, memory_dim=8, feature_dim=feat_dim, horizon_h=384,
                budget_b=budget_b, shard_size=32, checkpoint_interval=64, anchor_rollover_chunk=1_000_000,
                top_k=3, block_size_l=64, provenance_budget_frac=0.0, block_codec="bin_v2",
            )
            svc, _ = ErasureService.create_or_open(db, kernel, cfg_pb, prefix_events=pre_all)
            for e in post_h:
                svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
            svc.store.wal_checkpoint_truncate()

            lats = []
            traced_calls = 0
            paused_calls = 0
            total_reused = 0
            miss_streak = 0
            skip_rem = 0
            for ri, ev in enumerate(reqs):
                t0 = time.perf_counter()
                if mode == "adaptive_trace_bin_v2":
                    if skip_rem > 0:
                        # Switch live service policy cleanly to suffix_replay (charging decision!)
                        svc.config = cfg_sf
                        svc.store.conn.execute("UPDATE service_state SET policy = 'suffix_replay', config_hash = ? WHERE id = 1", (cfg_sf.config_hash(),))
                        dres = svc.delete(f"adm-{ri:03d}", ev.event_id)
                        paused_calls += 1
                        skip_rem -= 1
                    else:
                        svc.config = cfg_pb
                        svc.store.conn.execute("UPDATE service_state SET policy = 'provenance_blocks', config_hash = ? WHERE id = 1", (cfg_pb.config_hash(),))
                        dres = svc.delete(f"adm-{ri:03d}", ev.event_id)
                        traced_calls += 1
                        got_reuse = svc.last_block_metrics.blocks_reused if svc.last_block_metrics else 0
                        total_reused += got_reuse
                        if got_reuse == 0:
                            miss_streak += 1
                            if miss_streak >= K_FROZEN:
                                skip_rem = P_FROZEN - 1
                        else:
                            miss_streak = 0
                else:
                    dres = svc.delete(f"adm-{ri:03d}", ev.event_id)
                    if mode == "always_trace_bin_v2":
                        traced_calls += 1
                        total_reused += svc.last_block_metrics.blocks_reused if svc.last_block_metrics else 0
                    else:
                        paused_calls += 1
                lats.append((time.perf_counter() - t0) * 1000.0)
                assert dres.budget.within_budget

            # Final bitwise oracle check after all 60 cumulative deletions!
            deleted_ids = {e.event_id for e in reqs}
            exp = independent_nbr_replay(kernel, num_nodes=num_nodes, events=pre_all + post_h, deleted_ids=deleted_ids, head_position=post_h[-1].position, top_k=3)
            exact = compare_nbr_states(svc.snapshot_nbr_state([]), exp).exact_match
            svc.close()
            results[mode] = {
                "n_sequential_deletes": len(reqs),
                "p50_ms": round(float(np.percentile(lats, 50)), 3),
                "p95_ms": round(float(np.percentile(lats, 95)), 3),
                "mean_ms": round(float(np.mean(lats)), 3),
                "total_ms": round(float(np.sum(lats)), 2),
                "traced_calls": traced_calls,
                "paused_suffix_calls": paused_calls,
                "total_blocks_reused": total_reused,
                "final_oracle_exact_match": exact,
            }
    return {"frozen_rule": {"K_zero_reuse_streak": K_FROZEN, "P_probe_interval": P_FROZEN}, "arms": results}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wiki_k, wiki_ap, wiki_n, wiki_f, wiki_pre, wiki_pil, wiki_ho = _train_frozen_model("wikipedia")
    mooc_k, mooc_ap, mooc_n, mooc_f, mooc_pre, mooc_pil, mooc_ho = _train_frozen_model("mooc")

    wiki_budgets = [("tight", 156560), ("medium", 280992), ("generous", 419711)]
    mooc_budgets = [("tight", 72008), ("medium", 176816), ("generous", 299479)]

    print("=== STEP 3: ISOLATED CODEC ===", flush=True)
    step3_wiki = _step3_isolated_codec("wikipedia", wiki_k, wiki_n, wiki_f, wiki_pre, wiki_pil, wiki_budgets)
    step3_mooc = _step3_isolated_codec("mooc", mooc_k, mooc_n, mooc_f, mooc_pre, mooc_pil, mooc_budgets)

    print("=== STEP 4: HELD-OUT 100 PAIRED REQUESTS ===", flush=True)
    ho_wiki, raw_w = _step4_heldout_100("wikipedia", "generous", 419711, wiki_k, wiki_n, wiki_f, wiki_pre, wiki_pil, wiki_ho)
    ho_mooc, raw_m = _step4_heldout_100("mooc", "medium", 176816, mooc_k, mooc_n, mooc_f, mooc_pre, mooc_pil, mooc_ho)

    print("=== STEP 5: FROZEN TRACE-ADMISSION RULE (MOOC) ===", flush=True)
    step5_mooc = _step5_mooc_trace_admission(mooc_k, mooc_n, mooc_f, mooc_pre, mooc_pil, mooc_ho, 176816)

    out = {
        "models": {"wikipedia_val_ap": round(wiki_ap, 4), "mooc_val_ap": round(mooc_ap, 4)},
        "step3_codec": {"wikipedia": step3_wiki, "mooc": step3_mooc},
        "step4_heldout_100": {"wikipedia_generous": ho_wiki, "mooc_medium": ho_mooc},
        "step5_mooc_trace_admission": step5_mooc,
    }
    (OUT_DIR / "pb_opt_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "heldout_100_raw.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in (raw_w + raw_m)), encoding="utf-8"
    )
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
