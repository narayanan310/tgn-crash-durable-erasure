"""Gate 1 Follow-up Check (Read-Only):
1. Full 18-item fixed-view optimum: ckpt:{64..576} U prov:{0..8} (2^18 exact subsets via factored exact search).
2. Diagnostic comparison of static prov_frac=0.6 vs 1.0 on P0 (zero src/erasure/ edits).
3. Exact per-block byte & validity table for prov:0..8 and ckpt:64..576 at head=600.
4. Also captures exact P1 renewal-evicted checkpoint count & cost breakdown.

Outputs strictly to run/agy_out/overlap_gate1/gate1_prefix_check.json.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from erasure.nbr_kernel import event_writer_id, initial_writer_id
from erasure.provenance_blocks import (
    CandidateNeighborIndex,
    _validate_block_record,
    block_id_for_position,
    block_span,
)
from erasure.service import ErasureService
from erasure.types import Event, NodeState, ServiceConfig
from experiments.overlap_gate1_audit import (
    BLOCK_L,
    CKPT_INTERVAL,
    HORIZON_H,
    N_SEQ,
    SHARD_SIZE,
    TOP_K,
    _prepare,
    _schedule,
)

OUT_DIR = Path("run/agy_out/overlap_gate1")
FULL_CUTS = [64, 128, 192, 256, 320, 384, 448, 512, 576]  # 9 cuts
FULL_BIDS = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # 9 blocks covering [1..576]


def _full_fixed_view(
    ds_name: str,
    budget_b: int,
    sched_mode: str,
    kernel,
    num_nodes: int,
    feat_dim: int,
    pre: list[Event],
    post: list[Event],
) -> dict[str, Any]:
    reqs = _schedule(post, sched_mode, n=N_SEQ, seed=17)
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "full18.sqlite"
        cfg = ServiceConfig(
            model_id=kernel.model_id,
            policy="provenance_blocks",
            num_nodes=num_nodes,
            memory_dim=8,
            feature_dim=feat_dim,
            horizon_h=HORIZON_H,
            budget_b=50_000_000,
            shard_size=SHARD_SIZE,
            checkpoint_interval=CKPT_INTERVAL,
            anchor_rollover_chunk=1_000_000,
            top_k=TOP_K,
            block_size_l=BLOCK_L,
            provenance_budget_frac=0.9,
            block_codec="bin_v2",
        )
        svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=pre)
        for e in post:
            svc.append(
                event_id=e.event_id,
                timestamp=e.timestamp,
                source=e.source,
                destination=e.destination,
                features=e.features,
            )

        st = svc.store.get_service_state()
        frag_bytes_map = {
            int(r["fragment_id"]): int(r["byte_length"])
            for r in svc.store.conn.execute("SELECT fragment_id, byte_length FROM fragments").fetchall()
        }

        def _man_info(mid: int) -> tuple[set[int], int]:
            frags = {
                int(r["fragment_id"])
                for r in svc.store.conn.execute(
                    "SELECT fragment_id FROM manifest_fragments WHERE manifest_id = ?", (mid,)
                ).fetchall()
            }
            m_b = int(
                svc.store.conn.execute(
                    "SELECT byte_length FROM manifests WHERE manifest_id = ?", (mid,)
                ).fetchone()[0]
            )
            mw_c = int(
                svc.store.conn.execute(
                    "SELECT COUNT(*) FROM prov_manifest_writer_ids WHERE manifest_id = ?", (mid,)
                ).fetchone()[0]
            )
            return frags, m_b + mw_c * 24

        anc_frags, anc_meta = _man_info(st.anchor_manifest_id)
        head_frags, head_meta_raw = _man_info(st.head_manifest_id)
        head_mwid_c = int(
            svc.store.conn.execute(
                "SELECT COUNT(*) FROM prov_manifest_writer_ids WHERE manifest_id = ?",
                (st.head_manifest_id,),
            ).fetchone()[0]
        )
        head_meta = head_meta_raw + (0 if head_mwid_c == num_nodes else num_nodes * 24)
        mand_frags = anc_frags | head_frags
        # Exact service_state + anchor + head (as protected by delete()) + prov_writer_ids + prov_anchor_writer_ids + 1 receipt (~165 B)
        mand_bytes_incl_head = (
            160
            + anc_meta
            + head_meta
            + num_nodes * 16 * 2
            + 165
            + sum(frag_bytes_map[f] for f in mand_frags)
        )
        opt_cap = budget_b - mand_bytes_incl_head

        # Also measure exact anchor-only mandatory bytes (what store.enforce_prov_budget uses to compute optional_cap)
        svc_row_b = 160
        anc_only_mand = svc_row_b + anc_meta + num_nodes * 16 * 2 + 165 + sum(frag_bytes_map[f] for f in anc_frags)
        store_opt_cap = max(0, budget_b - anc_only_mand)

        ck_by_cut: dict[int, tuple[set[int], int]] = {}
        ckpt_states: dict[int, tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]] = {}
        for m in svc.store.list_valid_manifests(kind="checkpoint"):
            if m.cut in FULL_CUTS:
                ck_by_cut[int(m.cut)] = _man_info(m.manifest_id)
                mm, tt, _ = svc.store.load_manifest_state(m.manifest_id, cfg)
                ww = svc.store.load_manifest_writer_ids(m.manifest_id, num_nodes)
                ckpt_states[int(m.cut)] = (mm, tt, ww)
        assert set(ck_by_cut.keys()) == set(FULL_CUTS)

        all_blocks = svc.store.load_prov_blocks()
        pb_bytes = {
            int(r["block_id"]): int(r["byte_length"])
            for r in svc.store.conn.execute("SELECT block_id, byte_length FROM prov_blocks").fetchall()
        }
        assert set(FULL_BIDS).issubset(pb_bytes.keys())

        a_mm, a_tt, _ = svc.store.load_manifest_state(st.anchor_manifest_id, cfg)
        a_ww = svc.store.load_manifest_writer_ids(st.anchor_manifest_id, num_nodes) or [
            initial_writer_id(n) for n in range(num_nodes)
        ]

        # Precompute per-request validity for all 9 blocks 0..8 and eligible cuts among 64..576
        # Every req.position >= 217, so blocks 0, 1, 2 (positions 1..192) are strictly before target.
        # Still verify via _validate_block_record!
        req_valid_masks = np.zeros(len(reqs), dtype=np.int32)
        req_costs = np.zeros((len(reqs), 9), dtype=np.int32)
        req_elig_cut_idx = np.zeros(len(reqs), dtype=np.int32)  # max index+1 in FULL_CUTS with c < tpos
        valid_counts_by_bid = [0] * 9

        for ri, ev in enumerate(reqs):
            tpos = ev.position
            assert tpos > 192, f"Expected tpos > 192, got {tpos}"
            elig_idx = [i for i, c in enumerate(FULL_CUTS) if c < tpos]
            req_elig_cut_idx[ri] = max(elig_idx) + 1 if elig_idx else 0
            surv_post = [e for e in post if e.position != tpos]
            tbid = block_id_for_position(tpos, BLOCK_L)

            cur_mm, cur_tt, cur_ww = a_mm.copy(), a_tt.copy(), list(a_ww)
            nbr_idx = CandidateNeighborIndex(pre)
            vmask = 0
            for b in FULL_BIDS:
                lo, hi = block_span(b, BLOCK_L)
                span_ev = [e for e in surv_post if lo <= e.position <= hi]
                req_costs[ri, b] = len(span_ev)
                rec = all_blocks.get(b)
                ok, _, _ = _validate_block_record(
                    rec,
                    block_id=b,
                    lo=lo,
                    hi=hi,
                    kernel_id=kernel.model_id,
                    feature_dim=feat_dim,
                    top_k=TOP_K,
                    query_edge_type="all",
                    expected_epoch=0,
                    span_events=span_ev,
                    memories=cur_mm,
                    timestamps=cur_tt,
                    writer_ids=cur_ww,
                    nbr_index=nbr_idx,
                    is_partial=False,
                )
                if ok and rec is not None:
                    vmask |= (1 << b)
                    valid_counts_by_bid[b] += 1
                    if b < tbid:
                        cur_mm, cur_tt, cur_ww = (
                            ckpt_states[hi][0].copy(),
                            ckpt_states[hi][1].copy(),
                            list(ckpt_states[hi][2]),
                        )
                    else:
                        for nid, wid, mb, ts in rec.output_patch:
                            cur_mm[nid] = np.frombuffer(mb, dtype=np.float32).copy()
                            cur_tt[nid] = float(ts)
                            cur_ww[nid] = tuple(wid)
                    for e in span_ev:
                        nbr_idx.add(e)
                else:
                    for e in span_ev:
                        sn = nbr_idx.top_k(e.source, TOP_K)
                        dn = nbr_idx.top_k(e.destination, TOP_K)
                        ps = NodeState(cur_mm[e.source].copy(), float(cur_tt[e.source]))
                        pd = NodeState(cur_mm[e.destination].copy(), float(cur_tt[e.destination]))
                        sns = [NodeState(cur_mm[x.neighbor_id].copy(), float(cur_tt[x.neighbor_id])) for x in sn]
                        dns = [NodeState(cur_mm[x.neighbor_id].copy(), float(cur_tt[x.neighbor_id])) for x in dn]
                        ns, nd = kernel.transition_nbr(e, ps, pd, sn, dn, sns, dns)
                        cur_mm[e.source], cur_tt[e.source], cur_ww[e.source] = (
                            ns.memory,
                            ns.last_timestamp,
                            event_writer_id(e.position, 0),
                        )
                        cur_mm[e.destination], cur_tt[e.destination], cur_ww[e.destination] = (
                            nd.memory,
                            nd.last_timestamp,
                            event_writer_id(e.position, 1),
                        )
                        nbr_idx.add(e)
            req_valid_masks[ri] = vmask

        svc.close()

    # Exact fragment-deduplicated byte tables: ck_mask in [0..511], pb_mask in [0..511]
    mand_frag_sum = sum(frag_bytes_map[f] for f in mand_frags)
    ck_bytes = np.zeros(512, dtype=np.int64)
    for cm in range(512):
        frags = set(mand_frags)
        extra = 0
        for i in range(9):
            if cm & (1 << i):
                cf, cmeta = ck_by_cut[FULL_CUTS[i]]
                frags |= cf
                extra += cmeta
        ck_bytes[cm] = (sum(frag_bytes_map[f] for f in frags) - mand_frag_sum) + extra

    pb_arr = np.array([pb_bytes[b] for b in FULL_BIDS], dtype=np.int64)
    pb_bytes_table = np.zeros(512, dtype=np.int64)
    for pm in range(512):
        s = 0
        for b in range(9):
            if pm & (1 << b):
                s += int(pb_arr[b])
        pb_bytes_table[pm] = s

    # Precompute for each cutoff level k in 0..9 (0 = anchor, 1..9 = FULL_CUTS[k-1]):
    # - ck_saved_at_k[k] summed later over reqs with best_k == k
    # - prov_extra_gain[k, pm]: transitions saved by pm in blocks b >= k (i.e. strictly above cut FULL_CUTS[k-1])
    # Wait: for each req ri, best_k = max([i+1 for i in range(9) if cm & (1<<i) and i+1 <= req_elig_cut_idx[ri]], default=0)
    # Better: precompute prov_gain_req[ri, k, pm] using prefix sums over b -> wait 30*10*512 = 153k!
    # Even faster: sort pb_bytes_table by cost and store Pareto frontier of (bytes, pm) per ck_mask?
    # Wait: for a given cm, we have exact vector best_k[ri] (length 30).
    # Prov saved strictly above best_k for block b is sum_{ri: b >= best_k[ri] and valid(ri,b)} cost(ri,b)!
    # That is just a 9-element vector w[b]!!
    # So total saved for (cm, pm) = ck_base(cm) + dot(w(cm), bits(pm))!
    # And overlap for (cm, pm) = dot(ov_w(cm), bits(pm)) where ov_w[b] = sum_{ri: b < best_k[ri] and valid(ri,b)} cost(ri,b)!
    # Oh that is SO clean, exact, and instant!!
    bits_mat = np.array([[(pm >> b) & 1 for b in range(9)] for pm in range(512)], dtype=np.int64)  # (512, 9)
    n_reqs = len(reqs)
    valid_mat = np.array([[(int(req_valid_masks[ri]) >> b) & 1 for b in range(9)] for ri in range(n_reqs)], dtype=np.int64)
    cost_valid_mat = req_costs.astype(np.int64) * valid_mat  # (30, 9)

    # Precompute ck_base, w (9,), ov_w (9,) for each cm in 0..511
    # Note: ckpt at cut FULL_CUTS[k-1] covers blocks 0..k-1 regardless of whether block is valid!
    # Prov block b covers block b only when valid!
    opt_saved, opt_cm, opt_pm, opt_b, opt_ov = -1, 0, 0, 0, 0
    ck_saved, ck_cm, ck_b = -1, 0, 0
    pb_saved, pb_pm, pb_b = -1, 0, 0
    n_feasible = 0

    def _eval_cm_vec(cm: int) -> tuple[int, np.ndarray, np.ndarray]:
        ck_base = 0
        w = np.zeros(9, dtype=np.int64)
        ov_w = np.zeros(9, dtype=np.int64)
        for ri in range(n_reqs):
            bk = 0
            ec = int(req_elig_cut_idx[ri])
            for i in range(ec):
                if cm & (1 << i):
                    bk = i + 1
            if bk > 0:
                ck_base += int(req_costs[ri, :bk].sum())
            for b in range(bk):
                ov_w[b] += cost_valid_mat[ri, b]
            for b in range(bk, 9):
                w[b] += cost_valid_mat[ri, b]
        return ck_base, w, ov_w

    # Track prov-only (cm=0)
    _, w0, _ = _eval_cm_vec(0)
    pv0 = bits_mat @ w0
    for pm in range(512):
        b_tot = int(pb_bytes_table[pm])
        if b_tot <= opt_cap:
            sv = int(pv0[pm])
            if sv > pb_saved or (sv == pb_saved and b_tot < pb_b):
                pb_saved, pb_pm, pb_b = sv, pm, b_tot

    for cm in range(512):
        cb = int(ck_bytes[cm])
        if cb > opt_cap:
            continue
        rem = opt_cap - cb
        feas_pm = np.nonzero(pb_bytes_table <= rem)[0]
        n_feasible += int(feas_pm.size)
        ck_base, w, ov_w = _eval_cm_vec(cm)
        if ck_base > ck_saved or (ck_base == ck_saved and cb < ck_b):
            ck_saved, ck_cm, ck_b = ck_base, cm, cb
        extra = bits_mat[feas_pm] @ w
        best_pos = int(np.argmax(extra))
        best_extra = int(extra[best_pos])
        # Break ties by smallest total bytes
        tied = feas_pm[extra == best_extra]
        pm_best = int(tied[np.argmin(pb_bytes_table[tied])])
        tot_sv = ck_base + best_extra
        tot_b = cb + int(pb_bytes_table[pm_best])
        if tot_sv > opt_saved or (tot_sv == opt_saved and tot_b < opt_b):
            opt_saved, opt_cm, opt_pm, opt_b = tot_sv, cm, pm_best, tot_b
            opt_ov = int(bits_mat[pm_best] @ ov_w)

    def _eval_pair(cm: int, pm: int) -> tuple[int, int, int]:
        ck_base, w, ov_w = _eval_cm_vec(cm)
        return (
            ck_base + int(bits_mat[pm] @ w),
            int(bits_mat[pm] @ ov_w),
            int(ck_bytes[cm]) + int(pb_bytes_table[pm]),
        )

    # Standalone greedy over all 18 items
    solo_scores = []
    for i in range(9):
        sv, _, bi = _eval_pair(1 << i, 0)
        solo_scores.append((sv / max(1, bi), -bi, "ckpt", i))
    for b in range(9):
        sv, _, bi = _eval_pair(0, 1 << b)
        solo_scores.append((sv / max(1, bi), -bi, "prov", b))
    solo_scores.sort(reverse=True)
    scm, spm = 0, 0
    for _, _, kind, idx in solo_scores:
        ncm = scm | (1 << idx) if kind == "ckpt" else scm
        npm = spm | (1 << idx) if kind == "prov" else spm
        if int(ck_bytes[ncm]) + int(pb_bytes_table[npm]) <= opt_cap:
            scm, spm = ncm, npm
    solo_sv, solo_ov, solo_b = _eval_pair(scm, spm)

    # Marginal greedy over all 18 items
    mcm, mpm = 0, 0
    cur_sv, cur_ov, cur_b = _eval_pair(0, 0)
    while True:
        best_r, best_kind, best_idx = 0.0, "", -1
        best_tuple = (cur_sv, cur_ov, cur_b)
        for i in range(9):
            if mcm & (1 << i):
                continue
            ncm = mcm | (1 << i)
            nb = int(ck_bytes[ncm]) + int(pb_bytes_table[mpm])
            if nb > opt_cap:
                continue
            nsv, nov, _ = _eval_pair(ncm, mpm)
            r = (nsv - cur_sv) / max(1, nb - cur_b)
            if r > best_r:
                best_r, best_kind, best_idx, best_tuple = r, "ckpt", i, (nsv, nov, nb)
        for b in range(9):
            if mpm & (1 << b):
                continue
            npm = mpm | (1 << b)
            nb = int(ck_bytes[mcm]) + int(pb_bytes_table[npm])
            if nb > opt_cap:
                continue
            nsv, nov, _ = _eval_pair(mcm, npm)
            r = (nsv - cur_sv) / max(1, nb - cur_b)
            if r > best_r:
                best_r, best_kind, best_idx, best_tuple = r, "prov", b, (nsv, nov, nb)
        if best_idx < 0:
            break
        if best_kind == "ckpt":
            mcm |= (1 << best_idx)
        else:
            mpm |= (1 << best_idx)
        cur_sv, cur_ov, cur_b = best_tuple

    def _fmt(cm: int, pm: int) -> list[str]:
        return [f"ckpt:{FULL_CUTS[i]}" for i in range(9) if cm & (1 << i)] + [
            f"prov:{b}" for b in range(9) if pm & (1 << b)
        ]

    best_single = max(ck_saved, pb_saved)
    headroom_pct = ((opt_saved - best_single) / max(1, best_single)) * 100.0
    # Per-item isolated cost & savings summary
    return {
        "dataset": ds_name,
        "budget_b": budget_b,
        "schedule": sched_mode,
        "mandatory_bytes_incl_head": mand_bytes_incl_head,
        "optional_cap_bytes": opt_cap,
        "store_optional_cap_anchor_only": store_opt_cap,
        "feasible_subsets_of_262144": n_feasible,
        "prov_0_to_2_bytes": int(pb_arr[:3].sum()),
        "prov_0_to_8_bytes": int(pb_arr.sum()),
        "ckpt_192_isolated_bytes": int(ck_bytes[1 << 2]),
        "prov_bytes_by_bid": {str(b): int(pb_arr[b]) for b in range(9)},
        "valid_counts_of_30_by_bid": {str(b): int(valid_counts_by_bid[b]) for b in range(9)},
        "opt_fixed_18": {"saved": opt_saved, "overlap": opt_ov, "bytes": opt_b, "items": _fmt(opt_cm, opt_pm)},
        "best_ckpt_only_9": {"saved": ck_saved, "bytes": ck_b, "items": _fmt(ck_cm, 0)},
        "best_prov_only_9": {"saved": pb_saved, "bytes": pb_b, "items": _fmt(0, pb_pm)},
        "standalone_greedy_18": {"saved": solo_sv, "overlap": solo_ov, "bytes": solo_b, "items": _fmt(scm, spm)},
        "marginal_greedy_18": {"saved": cur_sv, "overlap": cur_ov, "bytes": cur_b, "items": _fmt(mcm, mpm)},
        "opt_headroom_over_best_single_pct": round(headroom_pct, 2),
        "opt_minus_best_prov_trans": opt_saved - pb_saved,
        "opt_minus_best_ckpt_trans": opt_saved - ck_saved,
        "marg_vs_standalone_delta_trans": cur_sv - solo_sv,
    }


def _diagnostic_p0_split(
    ds_name: str,
    budget_b: int,
    sched_mode: str,
    kernel,
    num_nodes: int,
    feat_dim: int,
    pre: list[Event],
    post: list[Event],
) -> dict[str, Any]:
    """Compare P0 (prov_frac=0.6) vs P0 (prov_frac=1.0) vs S1 vs P1 (read-only diagnostic; zero src edits)."""
    reqs = _schedule(post, sched_mode, n=N_SEQ, seed=17)
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for arm, pol, rf, pf in [
            ("P0_frac0.6", "provenance_blocks", False, 0.6),
            ("P0_frac1.0", "provenance_blocks", False, 1.0),
            ("P1_frac0.6", "provenance_blocks", True, 0.6),
            ("S1", "suffix_replay", True, 0.0),
        ]:
            db = Path(td) / f"diag_{ds_name}_{budget_b}_{sched_mode}_{arm}.sqlite"
            cfg = ServiceConfig(
                model_id=kernel.model_id,
                policy=pol,
                num_nodes=num_nodes,
                memory_dim=8,
                feature_dim=feat_dim,
                horizon_h=HORIZON_H,
                budget_b=budget_b,
                shard_size=SHARD_SIZE,
                checkpoint_interval=CKPT_INTERVAL,
                anchor_rollover_chunk=1_000_000,
                top_k=TOP_K,
                block_size_l=BLOCK_L,
                provenance_budget_frac=pf,
                block_codec="bin_v2",
                checkpoint_refresh=rf,
            )
            svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=pre)
            for e in post:
                svc.append(
                    event_id=e.event_id,
                    timestamp=e.timestamp,
                    source=e.source,
                    destination=e.destination,
                    features=e.features,
                )
            svc.store.wal_checkpoint_truncate()
            init_pb = sorted(
                int(r["block_id"])
                for r in svc.store.conn.execute("SELECT block_id FROM prov_blocks").fetchall()
            )
            init_ck = sorted(m.cut for m in svc.store.list_valid_manifests(kind="checkpoint"))
            lat, ex, sk, rnk, rne, rep_b, pb_b, rn_io, com_ms, val_ms, tr_ms, pat_ms = (
                [], 0, 0, 0, 0, [], [], 0.0, 0.0, 0.0, 0.0, 0.0
            )
            for ri, ev in enumerate(reqs):
                dres = svc.delete(f"{arm}-{ri:03d}", ev.event_id)
                bm = svc.last_block_metrics
                rm = dres.metrics
                assert bm is not None and dres.budget.within_budget
                lat.append(dres.latency_ms)
                ex += bm.transitions_executed
                sk += bm.transitions_skipped
                rnk += len(bm.ckpts_renewed_kept)
                rne += len(bm.ckpts_renewed_evicted)
                rep_b.append(dres.budget.total_repair_bytes)
                pb_b.append(dres.budget.prov_block_bytes)
                rn_io += bm.renewal_io_ms
                com_ms += rm.commit_ms
                val_ms += bm.selector_validation_ms
                tr_ms += bm.transition_ms + bm.tracing_ms
                pat_ms += bm.patch_build_ms
            svc.close()
            out[arm] = {
                "init_pb": init_pb,
                "init_ck": init_ck,
                "total_ms": round(sum(lat), 2),
                "p50_ms": round(float(np.percentile(lat, 50)), 2),
                "p95_ms": round(float(np.percentile(lat, 95)), 2),
                "total_exec": ex,
                "total_skip": sk,
                "total_rn_kept": rnk,
                "total_rn_ev": rne,
                "mean_repair_bytes": round(float(np.mean(rep_b)), 1),
                "mean_prov_bytes": round(float(np.mean(pb_b)), 1),
                "sum_val_ms": round(val_ms, 2),
                "sum_trans_or_trace_ms": round(tr_ms, 2),
                "sum_patch_build_ms": round(pat_ms, 2),
                "sum_renewal_io_ms": round(rn_io, 2),
                "sum_commit_ms": round(com_ms, 2),
            }
    return {"dataset": ds_name, "budget_b": budget_b, "schedule": sched_mode, "arms": out}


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
    full_18 = []
    split_diag = []
    for ds_name, b_val, sc, pack in cases:
        print(f"[PrefixCheck] {ds_name} B={b_val} {sc}", flush=True)
        r18 = _full_fixed_view(ds_name, b_val, sc, *pack)
        full_18.append(r18)
        print(
            f"  18-item: OPT={r18['opt_fixed_18']['saved']} ({r18['opt_fixed_18']['bytes']} B, ov={r18['opt_fixed_18']['overlap']}) "
            f"| ckpt9={r18['best_ckpt_only_9']['saved']} | prov9={r18['best_prov_only_9']['saved']} ({r18['best_prov_only_9']['bytes']} B) "
            f"| headroom={r18['opt_headroom_over_best_single_pct']}% | solo={r18['standalone_greedy_18']['saved']} marg={r18['marginal_greedy_18']['saved']}",
            flush=True,
        )
        print(
            f"    prov:0..2={r18['prov_0_to_2_bytes']} B vs ckpt:192={r18['ckpt_192_isolated_bytes']} B | "
            f"prov:0..8={r18['prov_0_to_8_bytes']} B vs opt_cap={r18['optional_cap_bytes']} B",
            flush=True,
        )
        sd = _diagnostic_p0_split(ds_name, b_val, sc, *pack)
        split_diag.append(sd)
        a06, a10 = sd["arms"]["P0_frac0.6"], sd["arms"]["P0_frac1.0"]
        print(
            f"  P0 split: frac=0.6 ms={a06['total_ms']} exec={a06['total_exec']} pb={a06['init_pb']} repB={a06['mean_repair_bytes']} "
            f"| frac=1.0 ms={a10['total_ms']} exec={a10['total_exec']} pb={a10['init_pb']} repB={a10['mean_repair_bytes']}",
            flush=True,
        )

    out = {
        "protocol": "docs/overlap_gate1_protocol.md (corrected full prov:0..8 & ckpt:64..576 pool)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "full_18_fixed_view": full_18,
        "p0_static_split_diagnostic": split_diag,
    }
    (OUT_DIR / "gate1_prefix_check.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {out['elapsed_s']}s -> {OUT_DIR}/gate1_prefix_check.json", flush=True)


if __name__ == "__main__":
    main()
