# Gate 1 Preregistered Protocol — Overlap-Aware Allocation Audit

**Status:** Preregistered *before* executing [overlap_gate1_audit.py](file:///Users/varshinisubramanian/Desktop/DP/experiments/overlap_gate1_audit.py).  
**Target repo:** `narayanan310/tgn-crash-durable-erasure` (`HEAD 49e80540c2eb6df7c3e3c3d2ebd676d09350d492` + frozen local unified worktree).  
**Provenance reference:** `divyansh-rawat241/Provenance-Guided-Counterfactual-Replay-for-Event-Level-Unlearning` (`24e02dd7f2d08bef9c6631275ca42a0950837de6`).  
**Frozen artifacts (do NOT modify):** `docs/unified_manuscript.md`, `dist/submission_package/`, `dist/cheops27_anon/`, `dist/cheops27_anon_v2/`, `run/agy_out/unified_manuscript/`, `run/archive_original/`, `run/agy_out/phase11_remediation/`, `run/agy_out/pb_opt_pass/`.

---

## 1. Existing Raw-Log Gap Check

Checked `run/agy_out/unified_manuscript/unified_raw_rows.jsonl` (`27` keys per row). Existing rows record `start_cut`, `blocks_reused`, `transitions_skipped`, `transitions_executed`, `renewal_io_ms`, and byte breakdowns, **but do NOT record**:
- per-request eligibility of every candidate checkpoint cut,
- which stored `prov_blocks` at or below `start_cut` were proven valid (double-covered overlap) vs invalid vs missing/evicted (`unknown`),
- separate decode, validation, neural replay, renewal I/O, and SQLite commit latencies.

## 2. Two Separate Counterfactuals

1. **Counterfactual A — Fixed Candidates & Fixed Request View (`OPT_fixed`):**
   - Evaluates exact post-ingest state at `head=600` (`H=384`, `L=64`, `checkpoint_interval=64`, `bin_v2`, `seed=17`) on `5` cases:
     - `Wiki W1` (`B=419,711` logical, `ascending` & `randomized`) — measured `P1` churn regime
     - `Wiki W1` (`B=280,992` logical, `ascending`) — medium cap where `P0` beats `S1`/`P1`
     - `MOOC W1` (`B=176,816` logical, `ascending` & `randomized`) — dense regime where `S1` wins
   - Candidate optional pool `C`: `7` aligned checkpoints (`cuts = 192, 256, 320, 384, 448, 512, 576`) + `6` complete `bin_v2` provenance blocks (`bid = 3..8`, spans `[193..256]..[513..576]`), **`|C| = 13` (`2^13 = 8,192` exact subsets)** using exact fragment-deduplicated logical byte accounting (`fragments + manifests + writer_id_bytes + prov_block_bytes <= B_opt`).
   - Also tests `best_ckpt_only`, `best_prov_only`, `standalone_greedy` (ignoring overlap), `marginal_greedy` (overlap-aware), and `OPT_fixed` (exhaustive optimum).
   - **Important scope note:** Fixed-view transition savings are a static work ceiling on single-target deletions from `head=600`, **not** a cumulative multi-delete policy or a latency bound.

2. **Counterfactual B — Live Cumulative Replay (`S1`, `P0`, `P1`):**
   - Runs `S1`, `P0`, and `P1` on fresh DB copies (`30` sequential deletes) for `Wiki W1 B=419,711 (asc, rand)` and `MOOC W1 B=176,816 (asc, rand)`.
   - Logs per request: `start_cut`, eligible checkpoint cuts, stored `prov_blocks` at/below `start_cut` classified strictly as `valid_overlap`, `invalid`, or `missing_unknown` (never assuming evicted blocks are valid), overlapped transitions and charged bytes, plus separated `validation_ms`, `transition_or_trace_ms`, `patch_build_ms`, `renewal_io_ms`, `commit_ms`, and total `latency_ms`.

## 3. Preregistered GO / NO-GO Decision Criterion

Proceed to **Phase 2 (implementing an opt-in overlap-aware allocator)** **ONLY IF ALL** hold:
1. **Actionable oracle headroom:** On at least one realistic regime (`Wiki W1` or `MOOC W1`), `OPT_fixed` saves **`≥ 10%` more distinct transitions** than the stronger single-mechanism optimum (`max(best_ckpt_only, best_prov_only)`) under the exact same enforced logical budget `B`.
2. **Marginal vs standalone gap:** Overlap-aware `marginal_greedy` beats `standalone_greedy` on at least one non-trivial real workload (showing double-counting actually misleads allocation, not just synthetic toys).
3. **Not dominated by non-transition overhead:** In live cumulative replay (`Counterfactual B`), operational costs (`renewal_io_ms`, `commit_ms`, `validation_ms`, `patch_build_ms`, eviction churn) leave realistic room for saved transitions to improve end-to-end latency over the best fixed arm (`P0` on Wiki, `S1` on MOOC).

Otherwise, return **NO-GO**, stop before modifying any production code path, and report what actually dominates.
