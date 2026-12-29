"""Gate 1 (Read-Only) Overlap Audit & Exact Fixed-View Allocation Ceiling.

Zero modifications to src/erasure/ or any frozen submission/archive directory.
Outputs strictly to run/agy_out/overlap_gate1/.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from erasure.nbr_kernel import initial_writer_id, train_nbr_tgn
from erasure.provenance_blocks import (
    BlockRecord,
    CandidateNeighborIndex,
    _validate_block_record,
    block_id_for_position,
    block_span,
)
from erasure.service import ErasureService
from erasure.tgn import configure_deterministic_cpu
from erasure.tgn_attn import load_full_feature_dataset
from erasure.types import Event, ServiceConfig

OUT_DIR = Path("run/agy_out/overlap_gate1")
HORIZON_H = 384
BLOCK_L = 64
CKPT_INTERVAL = 64
TOP_K = 3
SHARD_SIZE = 32
N_SEQ = 30
CAND_CUTS = [192, 256, 320, 384, 448, 512, 576]
CAND_BIDS = [3, 4, 5, 6, 7, 8]  # spans [193..256]..[513..576]


def _prepare(ds_name: str, seed: int = 17):
    configure_deterministic_cpu(seed=seed, num_threads=1)
    dtr = load_full_feature_dataset(ds_name, data_dir="data", max_events=1200, train_frac=0.40, val_frac=0.10)
    k, _ = train_nbr_tgn(
        num_nodes=dtr.num_nodes, raw_feature_dim=dtr.raw_feature_dim,
        train_events=dtr.train_events, val_events=dtr.val_events, dest_node_ids=dtr.dest_node_ids,
        proj_feat_dim=min(8, dtr.raw_feature_dim), memory_dim=8, time_dim=4, hidden_dim=16,
        top_k=TOP_K, epochs=3, tbptt_window=32, seed=seed,
    )
    df = load_full_feature_dataset(ds_name, data_dir="data", max_events=3000, train_frac=0.40, val_frac=0.10)
    all_ev = sorted(df.prefix_events + df.post_events, key=lambda e: e.position)
    pre = [Event(-(1200 - i - 1), e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=False, edge_type=e.edge_type) for i, e in enumerate(all_ev[:1200])]
    post = [Event(i + 1, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=True, edge_type=e.edge_type) for i, e in enumerate(all_ev[1200:1800])]
    return k, df.num_nodes, df.raw_feature_dim, pre, post


def _schedule(post: list[Event], mode: str, n: int = N_SEQ, seed: int = 17) -> list[Event]:
    head = post[-1].position
    elig = [e for e in post if max(1, head - HORIZON_H + 1) <= e.position <= head]
    idxs = np.linspace(0, len(elig) - 1, n, dtype=int)
    if mode == "randomized":
        rng = np.random.default_rng(seed)
        rng.shuffle(idxs)
    return [elig[int(i)] for i in idxs]


def _counterfactual_a_fixed_view(
    ds_name: str, budget_b: int, sched_mode: str,
    kernel, num_nodes: int, feat_dim: int, pre: list[Event], post: list[Event],
) -> dict[str, Any]:
    """Build exact unconstrained DB at head=600, extract exact candidate fragment/writer-ID/block costs,
    validate every (request, candidate) against the true surviving prefix, and solve 2^13 exactly!
    """
    reqs = _schedule(post, sched_mode, n=N_SEQ, seed=17)
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "full.sqlite"
        cfg = ServiceConfig(
            model_id=kernel.model_id, policy="provenance_blocks", num_nodes=num_nodes,
            memory_dim=8, feature_dim=feat_dim, horizon_h=HORIZON_H, budget_b=50_000_000,
            shard_size=SHARD_SIZE, checkpoint_interval=CKPT_INTERVAL, anchor_rollover_chunk=1_000_000,
            top_k=TOP_K, block_size_l=BLOCK_L, provenance_budget_frac=0.9, block_codec="bin_v2",
        )
        svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=pre)
        for e in post:
            svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)

        st = svc.store.get_service_state()
        frag_bytes_map = {
            int(r["fragment_id"]): int(r["byte_length"])
            for r in svc.store.conn.execute("SELECT fragment_id, byte_length FROM fragments").fetchall()
        }
        # Mandatory bytes = service_state + anchor manifest/frags/mwid + prov_writer_ids + prov_anchor_writer_ids
        #                   + head manifest/frags/mwid (conservative upper bound matching delete()) + 1 receipt (~165 B)
        def _man_info(mid: int) -> tuple[set[int], int]:
            frags = {int(r["fragment_id"]) for r in svc.store.conn.execute("SELECT fragment_id FROM manifest_fragments WHERE manifest_id = ?", (mid,)).fetchall()}
            m_b = int(svc.store.conn.execute("SELECT byte_length FROM manifests WHERE manifest_id = ?", (mid,)).fetchone()[0])
            mw_c = int(svc.store.conn.execute("SELECT COUNT(*) FROM prov_manifest_writer_ids WHERE manifest_id = ?", (mid,)).fetchone()[0])
            return frags, m_b + mw_c * 24

        anc_frags, anc_meta = _man_info(st.anchor_manifest_id)
        head_frags, head_meta_raw = _man_info(st.head_manifest_id)
        # Note: delete() adds head's prov_manifest_writer_ids (24 * N) if not yet written by append()
        head_mwid_c = int(svc.store.conn.execute("SELECT COUNT(*) FROM prov_manifest_writer_ids WHERE manifest_id = ?", (st.head_manifest_id,)).fetchone()[0])
        head_meta = head_meta_raw + (0 if head_mwid_c == num_nodes else num_nodes * 24)
        mand_frags = anc_frags | head_frags
        mand_bytes = 160 + anc_meta + head_meta + num_nodes * 16 * 2 + 165 + sum(frag_bytes_map[f] for f in mand_frags)
        opt_cap = budget_b - mand_bytes

        # Extract candidate checkpoints (cuts 192..576) with exact fragment sets & meta bytes
        ck_by_cut = {}
        for m in svc.store.list_valid_manifests(kind="checkpoint"):
            if m.cut in CAND_CUTS:
                frags, meta = _man_info(m.manifest_id)
                ck_by_cut[int(m.cut)] = (frags, meta)
        assert set(ck_by_cut.keys()) == set(CAND_CUTS)

        # Extract candidate complete bin_v2 prov_blocks (bid 3..8) with exact stored byte_length
        all_blocks = svc.store.load_prov_blocks()
        pb_bytes = {
            int(r["block_id"]): int(r["byte_length"])
            for r in svc.store.conn.execute("SELECT block_id, byte_length FROM prov_blocks").fetchall()
        }
        # Preload checkpoint states (memories, timestamps, writer_ids) at anchor & cuts 128/192..576
        ckpt_states = {}
        for m in svc.store.list_valid_manifests(kind="checkpoint"):
            if m.cut in ([128] + CAND_CUTS):
                mm, tt, _ = svc.store.load_manifest_state(m.manifest_id, cfg)
                ww = svc.store.load_manifest_writer_ids(m.manifest_id, num_nodes)
                ckpt_states[int(m.cut)] = (mm, tt, ww)
        # Anchor state
        a_mm, a_tt, _ = svc.store.load_manifest_state(st.anchor_manifest_id, cfg)
        a_ww = svc.store.load_manifest_writer_ids(st.anchor_manifest_id, num_nodes) or [initial_writer_id(n) for n in range(num_nodes)]

        # Precompute per-request block costs, eligible cuts, and proven-valid trace blocks (3..8)!
        # Note: for fixed single-target view from head=600, every candidate cut c < target_pos is eligible!
        # And for each block b in 3..8, check exact _validate_block_record when entering b with surviving events
        # up to lo-1 (using clean checkpoint state at lo-1, which is exact for single target >= 217!).
        # For a block b AFTER target_pos (so target tainted state entering b), replay from lo-1 of target's block
        # is exact — we check exact _validate_block_record against true counterfactual state entering b!
        req_data = []
        for ev in reqs:
            tpos = ev.position
            elig_cuts = frozenset(c for c in CAND_CUTS if c < tpos)
            # Surviving events strictly excluding tpos
            surv_pre = pre
            surv_post = [e for e in post if e.position != tpos]
            costs = {}
            for b in CAND_BIDS:
                lo, hi = block_span(b, BLOCK_L)
                costs[b] = sum(1 for e in surv_post if lo <= e.position <= hi)
            # Validate every block b in 3..8 against exact surviving prefix entering b!
            valid_blocks = set()
            tbid = block_id_for_position(tpos, BLOCK_L)
            # Prefix state at cut 128/192 is strictly unaffected because tpos >= 217 > 192
            cur_mm, cur_tt, cur_ww = ckpt_states[192][0].copy(), ckpt_states[192][1].copy(), list(ckpt_states[192][2])
            nbr_idx = CandidateNeighborIndex(surv_pre + [e for e in surv_post if e.position <= 192])
            for b in CAND_BIDS:
                lo, hi = block_span(b, BLOCK_L)
                span_ev = [e for e in surv_post if lo <= e.position <= hi]
                rec = all_blocks.get(b)
                if b < tbid:
                    # Strictly before target block -> clean! Still verify via _validate_block_record!
                    ok, _, _ = _validate_block_record(
                        rec, block_id=b, lo=lo, hi=hi, kernel_id=kernel.model_id,
                        feature_dim=feat_dim, top_k=TOP_K, query_edge_type="all",
                        expected_epoch=0, span_events=span_ev,
                        memories=cur_mm, timestamps=cur_tt, writer_ids=cur_ww,
                        nbr_index=nbr_idx, is_partial=False,
                    )
                    if ok:
                        valid_blocks.add(b)
                    # Advance exact state using clean saved checkpoint at hi
                    cur_mm, cur_tt, cur_ww = ckpt_states[hi][0].copy(), ckpt_states[hi][1].copy(), list(ckpt_states[hi][2])
                    for e in span_ev:
                        nbr_idx.add(e)
                else:
                    # Block contains target or is downstream -> must run exact replay to know true entering state!
                    ok, _, _ = _validate_block_record(
                        rec, block_id=b, lo=lo, hi=hi, kernel_id=kernel.model_id,
                        feature_dim=feat_dim, top_k=TOP_K, query_edge_type="all",
                        expected_epoch=0, span_events=span_ev,
                        memories=cur_mm, timestamps=cur_tt, writer_ids=cur_ww,
                        nbr_index=nbr_idx, is_partial=False,
                    )
                    if ok and rec is not None:
                        valid_blocks.add(b)
                        for nid, wid, mb, ts in rec.output_patch:
                            cur_mm[nid] = np.frombuffer(mb, dtype=np.float32).copy()
                            cur_tt[nid] = float(ts)
                            cur_ww[nid] = tuple(wid)
                        for e in span_ev:
                            nbr_idx.add(e)
                    else:
                        from erasure.nbr_kernel import event_writer_id
                        from erasure.types import NodeState
                        for e in span_ev:
                            sn = nbr_idx.top_k(e.source, TOP_K)
                            dn = nbr_idx.top_k(e.destination, TOP_K)
                            ps = NodeState(cur_mm[e.source].copy(), float(cur_tt[e.source]))
                            pd = NodeState(cur_mm[e.destination].copy(), float(cur_tt[e.destination]))
                            sns = [NodeState(cur_mm[x.neighbor_id].copy(), float(cur_tt[x.neighbor_id])) for x in sn]
                            dns = [NodeState(cur_mm[x.neighbor_id].copy(), float(cur_tt[x.neighbor_id])) for x in dn]
                            ns, nd = kernel.transition_nbr(e, ps, pd, sn, dn, sns, dns)
                            cur_mm[e.source], cur_tt[e.source], cur_ww[e.source] = ns.memory, ns.last_timestamp, event_writer_id(e.position, 0)
                            cur_mm[e.destination], cur_tt[e.destination], cur_ww[e.destination] = nd.memory, nd.last_timestamp, event_writer_id(e.position, 1)
                            nbr_idx.add(e)
            req_data.append({"target_pos": tpos, "elig_cuts": elig_cuts, "valid_blocks": frozenset(valid_blocks), "costs": costs})
        svc.close()

    # Define 13 candidate artifacts: indices 0..6 = checkpoints 192..576; 7..12 = blocks 3..8
    items = [("ckpt", c) for c in CAND_CUTS] + [("prov", b) for b in CAND_BIDS]
    n_items = len(items)

    def _subset_bytes(mask: int) -> int:
        frags = set(mand_frags)
        extra = 0
        for i, (kind, val) in enumerate(items):
            if not (mask & (1 << i)):
                continue
            if kind == "ckpt":
                cf, cm = ck_by_cut[val]
                frags |= cf
                extra += cm
            else:
                extra += pb_bytes[val]
        # Incremental bytes above mandatory!
        return (sum(frag_bytes_map[f] for f in frags) - sum(frag_bytes_map[f] for f in mand_frags)) + extra

    def _subset_saved(mask: int) -> tuple[int, int]:
        """Return (distinct_transitions_saved_above_anchor, overlap_transitions_double_covered)."""
        # Universe: blocks 3..8 (plus blocks 0..2 = 192 events covered by cut 192!)
        saved = 0
        overlap = 0
        sel_cuts = [CAND_CUTS[i] for i in range(7) if mask & (1 << i)]
        sel_blks = [CAND_BIDS[j] for j in range(6) if mask & (1 << (7 + j))]
        for rd in req_data:
            best_c = max((c for c in sel_cuts if c in rd["elig_cuts"]), default=0)
            # Transitions saved by best_c: blocks 0..2 (192 if best_c >= 192) + blocks 3..8 with hi <= best_c
            if best_c >= 192:
                saved += 192
            for b in CAND_BIDS:
                _, hi = block_span(b, BLOCK_L)
                c_b = rd["costs"][b]
                if hi <= best_c:
                    saved += c_b
                    if b in sel_blks and b in rd["valid_blocks"]:
                        overlap += c_b
                elif b in sel_blks and b in rd["valid_blocks"]:
                    saved += c_b
        return saved, overlap

    # Exact exhaustive enumeration over all 2^13 = 8,192 subsets!
    opt_saved, opt_mask, opt_b, opt_ov = -1, 0, 0, 0
    ck_saved, ck_mask, ck_b = -1, 0, 0
    pb_saved, pb_mask, pb_b = -1, 0, 0
    n_feasible = 0
    ckpt_only_bits = (1 << 7) - 1
    prov_only_bits = ((1 << 6) - 1) << 7

    for mask in range(1 << n_items):
        sb = _subset_bytes(mask)
        if sb > opt_cap:
            continue
        n_feasible += 1
        sv, ov = _subset_saved(mask)
        if sv > opt_saved or (sv == opt_saved and sb < opt_b):
            opt_saved, opt_mask, opt_b, opt_ov = sv, mask, sb, ov
        if (mask & ~ckpt_only_bits) == 0 and (sv > ck_saved or (sv == ck_saved and sb < ck_b)):
            ck_saved, ck_mask, ck_b = sv, mask, sb
        if (mask & ~prov_only_bits) == 0 and (sv > pb_saved or (sv == pb_saved and sb < pb_b)):
            pb_saved, pb_mask, pb_b = sv, mask, sb

    # Standalone greedy (scores each item in isolation by saved(item) / bytes(item))
    solo_scores = []
    for i in range(n_items):
        b_i = _subset_bytes(1 << i)
        s_i, _ = _subset_saved(1 << i)
        solo_scores.append((s_i / max(1, b_i), -b_i, i))
    solo_scores.sort(reverse=True)
    solo_mask = 0
    for _, _, i in solo_scores:
        cand = solo_mask | (1 << i)
        if _subset_bytes(cand) <= opt_cap:
            solo_mask = cand
    solo_saved, solo_ov = _subset_saved(solo_mask)
    solo_b = _subset_bytes(solo_mask)

    # Marginal greedy (scores each remaining item by additional saved / incremental bytes)
    marg_mask = 0
    cur_sv, cur_b = 0, 0
    while True:
        best_r, best_i, best_sv, best_b = 0.0, -1, cur_sv, cur_b
        for i in range(n_items):
            if marg_mask & (1 << i):
                continue
            cand = marg_mask | (1 << i)
            cb = _subset_bytes(cand)
            if cb > opt_cap:
                continue
            csv, _ = _subset_saved(cand)
            gain = csv - cur_sv
            inc_b = max(1, cb - cur_b)
            ratio = gain / inc_b
            if ratio > best_r:
                best_r, best_i, best_sv, best_b = ratio, i, csv, cb
        if best_i < 0:
            break
        marg_mask |= (1 << best_i)
        cur_sv, cur_b = best_sv, best_b
    marg_saved, marg_ov = _subset_saved(marg_mask)

    def _fmt(mask: int) -> list[str]:
        return [f"{k}:{v}" for i, (k, v) in enumerate(items) if mask & (1 << i)]

    best_fixed = max(ck_saved, pb_saved)
    headroom_pct = ((opt_saved - best_fixed) / max(1, best_fixed)) * 100.0
    # Mean valid blocks per request & per-block cost summary
    valid_counts = [len(rd["valid_blocks"]) for rd in req_data]
    return {
        "dataset": ds_name,
        "budget_b": budget_b,
        "schedule": sched_mode,
        "mandatory_bytes": mand_bytes,
        "optional_cap_bytes": opt_cap,
        "feasible_subsets_of_8192": n_feasible,
        "mean_valid_cand_blocks_of_6": round(float(np.mean(valid_counts)), 2),
        "cand_prov_block_bytes_mean": round(float(np.mean([pb_bytes[b] for b in CAND_BIDS])), 1),
        "cand_ckpt_isolated_bytes_mean": round(float(np.mean([_subset_bytes(1 << i) for i in range(7)])), 1),
        "opt_fixed": {"saved": opt_saved, "overlap": opt_ov, "bytes": opt_b, "items": _fmt(opt_mask)},
        "best_ckpt_only": {"saved": ck_saved, "bytes": ck_b, "items": _fmt(ck_mask)},
        "best_prov_only": {"saved": pb_saved, "bytes": pb_b, "items": _fmt(pb_mask)},
        "standalone_greedy": {"saved": solo_saved, "overlap": solo_ov, "bytes": solo_b, "items": _fmt(solo_mask)},
        "marginal_greedy": {"saved": marg_saved, "overlap": marg_ov, "bytes": cur_b, "items": _fmt(marg_mask)},
        "opt_headroom_over_best_fixed_pct": round(headroom_pct, 2),
        "marg_vs_standalone_delta_trans": marg_saved - solo_saved,
    }


def _counterfactual_b_live_cumulative(
    ds_name: str, budget_b: int, sched_mode: str,
    kernel, num_nodes: int, feat_dim: int, pre: list[Event], post: list[Event],
) -> dict[str, Any]:
    """Run S1, P0, P1 live on fresh DBs and measure exact per-request overlap below start_cut."""
    reqs = _schedule(post, sched_mode, n=N_SEQ, seed=17)
    arms_out = {}
    with tempfile.TemporaryDirectory() as td:
        for arm, pol, rf, pf in [
            ("S1", "suffix_replay", True, 0.0),
            ("P0", "provenance_blocks", False, 0.6),
            ("P1", "provenance_blocks", True, 0.6),
        ]:
            db = Path(td) / f"live_{ds_name}_{sched_mode}_{arm}.sqlite"
            cfg = ServiceConfig(
                model_id=kernel.model_id, policy=pol, num_nodes=num_nodes,
                memory_dim=8, feature_dim=feat_dim, horizon_h=HORIZON_H, budget_b=budget_b,
                shard_size=SHARD_SIZE, checkpoint_interval=CKPT_INTERVAL, anchor_rollover_chunk=1_000_000,
                top_k=TOP_K, block_size_l=BLOCK_L, provenance_budget_frac=pf,
                block_codec="bin_v2", checkpoint_refresh=rf,
            )
            svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=pre)
            for e in post:
                svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
            svc.store.wal_checkpoint_truncate()

            rows = []
            for ri, ev in enumerate(reqs):
                # Inspect stored blocks & byte sizes BEFORE delete (and distinguish missing = unknown!)
                pre_blocks_bytes = {
                    int(r["block_id"]): int(r["byte_length"])
                    for r in svc.store.conn.execute("SELECT block_id, byte_length FROM prov_blocks").fetchall()
                }
                st_b = svc.store.get_service_state()
                cand_cuts = sorted(
                    m.cut for m in svc.store.list_valid_manifests(kind="checkpoint")
                    if st_b.anchor_cut < m.cut <= ev.position - 1
                )
                pred_start_cut = cand_cuts[-1] if cand_cuts else st_b.anchor_cut
                # Classify stored blocks with hi <= pred_start_cut (redundant if valid!)
                stored_below = [b for b in sorted(pre_blocks_bytes) if block_span(b, BLOCK_L)[1] <= pred_start_cut and block_span(b, BLOCK_L)[0] > st_b.anchor_cut]
                missing_below = [b for b in range(block_id_for_position(st_b.anchor_cut + 1, BLOCK_L), block_id_for_position(pred_start_cut, BLOCK_L) + 1) if pred_start_cut > st_b.anchor_cut and b not in pre_blocks_bytes] if pred_start_cut > st_b.anchor_cut else []
                # Note: blocks strictly <= pred_start_cut are unaffected by ev (since ev.position > pred_start_cut)
                # Verify byte count of stored blocks <= pred_start_cut; treat evicted/missing as unknown!
                ov_bytes_below = sum(pre_blocks_bytes[b] for b in stored_below)
                # Surviving event count inside stored_below blocks
                surv_below_trans = 0
                if stored_below:
                    surv_ev = svc.store.read_range(1, pred_start_cut)
                    s_set = set(stored_below)
                    surv_below_trans = sum(1 for e in surv_ev if block_id_for_position(e.position, BLOCK_L) in s_set)

                dres = svc.delete(f"{arm}-{ri:03d}", ev.event_id)
                bm = svc.last_block_metrics
                rm = dres.metrics
                assert bm is not None and dres.budget.within_budget
                rows.append({
                    "req_idx": ri,
                    "target_pos": ev.position,
                    "start_cut": bm.start_cut,
                    "cand_cuts_count": len(cand_cuts),
                    "stored_blocks_below_cut": len(stored_below),
                    "missing_blocks_unknown": len(missing_below),
                    "overlap_trans_below_cut": surv_below_trans,
                    "overlap_prov_bytes_below_cut": ov_bytes_below,
                    "blocks_reused": bm.blocks_reused,
                    "transitions_executed": bm.transitions_executed,
                    "transitions_skipped": bm.transitions_skipped,
                    "rn_kept": len(bm.ckpts_renewed_kept),
                    "rn_ev": len(bm.ckpts_renewed_evicted),
                    "val_ms": round(bm.selector_validation_ms, 3),
                    "trans_or_trace_ms": round(bm.transition_ms + bm.tracing_ms, 3),
                    "patch_build_ms": round(bm.patch_build_ms, 3),
                    "renewal_io_ms": round(bm.renewal_io_ms, 3),
                    "commit_ms": round(rm.commit_ms, 3),
                    "checkpoint_io_ms": round(rm.checkpoint_io_ms, 3),
                    "latency_ms": round(dres.latency_ms, 3),
                    "total_repair_bytes": dres.budget.total_repair_bytes,
                    "prov_block_bytes": dres.budget.prov_block_bytes,
                    "writer_id_bytes": dres.budget.writer_id_bytes,
                })
            svc.close()
            arms_out[arm] = {
                "total_ms": round(sum(r["latency_ms"] for r in rows), 2),
                "p95_ms": round(float(np.percentile([r["latency_ms"] for r in rows], 95)), 2),
                "mean_start_cut": round(float(np.mean([r["start_cut"] for r in rows])), 1),
                "total_exec": sum(r["transitions_executed"] for r in rows),
                "total_skip": sum(r["transitions_skipped"] for r in rows),
                "total_overlap_trans_below_cut": sum(r["overlap_trans_below_cut"] for r in rows),
                "mean_overlap_prov_bytes_below_cut": round(float(np.mean([r["overlap_prov_bytes_below_cut"] for r in rows])), 1),
                "total_rn_kept": sum(r["rn_kept"] for r in rows),
                "total_rn_ev": sum(r["rn_ev"] for r in rows),
                "sum_val_ms": round(sum(r["val_ms"] for r in rows), 2),
                "sum_trans_or_trace_ms": round(sum(r["trans_or_trace_ms"] for r in rows), 2),
                "sum_patch_build_ms": round(sum(r["patch_build_ms"] for r in rows), 2),
                "sum_renewal_io_ms": round(sum(r["renewal_io_ms"] for r in rows), 2),
                "sum_ckpt_io_ms": round(sum(r["checkpoint_io_ms"] for r in rows), 2),
                "sum_commit_ms": round(sum(r["commit_ms"] for r in rows), 2),
                "mean_repair_bytes": round(float(np.mean([r["total_repair_bytes"] for r in rows])), 1),
                "mean_prov_bytes": round(float(np.mean([r["prov_block_bytes"] for r in rows])), 1),
                "mean_wid_bytes": round(float(np.mean([r["writer_id_bytes"] for r in rows])), 1),
            }
    return {"dataset": ds_name, "budget_b": budget_b, "schedule": sched_mode, "arms": arms_out}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    wiki = _prepare("wikipedia", seed=17)
    mooc = _prepare("mooc", seed=17)

    cases = [
        ("wikipedia", 419711, "ascending", wiki),
        ("wikipedia", 419711, "randomized", wiki),
        ("wikipedia", 280992, "ascending", wiki),
        ("mooc", 176816, "ascending", mooc),
        ("mooc", 176816, "randomized", mooc),
    ]
    cf_a = []
    cf_b = []
    for ds_name, b_val, sc, pack in cases:
        print(f"[Gate 1] {ds_name} B={b_val} {sc}", flush=True)
        ra = _counterfactual_a_fixed_view(ds_name, b_val, sc, *pack)
        cf_a.append(ra)
        print(
            f"  A(OPT): opt={ra['opt_fixed']['saved']} ckpt={ra['best_ckpt_only']['saved']} prov={ra['best_prov_only']['saved']} "
            f"headroom={ra['opt_headroom_over_best_fixed_pct']}% | solo={ra['standalone_greedy']['saved']} marg={ra['marginal_greedy']['saved']} "
            f"(ov_opt={ra['opt_fixed']['overlap']}, ov_solo={ra['standalone_greedy']['overlap']})",
            flush=True,
        )
        rb = _counterfactual_b_live_cumulative(ds_name, b_val, sc, *pack)
        cf_b.append(rb)
        p1 = rb["arms"]["P1"]
        s1 = rb["arms"]["S1"]
        p0 = rb["arms"]["P0"]
        print(
            f"  B(LIVE): S1={s1['total_ms']} P0={p0['total_ms']} P1={p1['total_ms']} | "
            f"P1_ov_trans={p1['total_overlap_trans_below_cut']} P1_ov_B={p1['mean_overlap_prov_bytes_below_cut']} "
            f"P1_rn_io={p1['sum_renewal_io_ms']} P1_val={p1['sum_val_ms']} P1_commit={p1['sum_commit_ms']}",
            flush=True,
        )

    out = {
        "protocol": "docs/overlap_gate1_protocol.md",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "counterfactual_a_fixed_view": cf_a,
        "counterfactual_b_live_cumulative": cf_b,
    }
    (OUT_DIR / "gate1_overlap_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {out['elapsed_s']}s -> {OUT_DIR}/gate1_overlap_summary.json", flush=True)


if __name__ == "__main__":
    main()
