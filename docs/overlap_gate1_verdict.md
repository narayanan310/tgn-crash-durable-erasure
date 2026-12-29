# Gate 1 Verdict — Overlap-Aware Allocation Audit

**Decision: NO-GO for Phase 2 (stop before modifying `src/erasure/`).**  
**Scope:** Distinct follow-up audit; does **not** reopen or modify the frozen CHEOPS ’27 submission (`dist/cheops27_anon_v2/`, `dist/cheops27_anon/`, `dist/submission_package/`, `docs/unified_manuscript.md`).

![Gate 1 Overlap Ceiling and Live Overhead Decomposition](../run/agy_out/overlap_gate1/gate1_overlap_and_overhead.png)

---

## 1. Preregistered Gate 1 Decision Matrix

Evaluated against [overlap_gate1_protocol.md](file:///Users/varshinisubramanian/Desktop/DP/docs/overlap_gate1_protocol.md) using the corrected **full 18-item candidate pool** (`ckpt:{64,128,192,256,320,384,448,512,576} ∪ prov:{0..8}`, `2^18 = 262,144` exact subsets).

| Criterion | Preregistered Requirement | Measured Result | Verdict |
|---|---|---|---|
| **1. Actionable oracle headroom** | `OPT_fixed` saves `≥ 10%` more distinct transitions than `max(best_ckpt_only, best_prov_only)` on ≥ 1 regime | `0.00%` on `Wiki 419.7K` (asc & rand), `0.00%` on `MOOC 176.8K` (asc & rand), **`+7.54%`** on `Wiki 281.0K` (asc) | **FAIL (0/5)** |
| **2. Marginal vs. standalone gap** | Overlap-aware `marginal_greedy` beats `standalone_greedy` on ≥ 1 real workload | `+2,880` (`Wiki 419.7K`), `+3,392` (`Wiki 281.0K`), `+320` (`MOOC 176.8K`) | **PASS (5/5)** |
| **3. Not dominated by non-transition overhead** | Live operational costs leave realistic room for saved transitions to beat best fixed arm (`P0` on Wiki, `S1` on MOOC) | `P1` loses `+285` to `+543 ms` vs. `P0` largely from redundant renewal I/O + eviction churn (`rn_ev = 108` or `270`), including **`+542.9 ms` at `0` overlap** on `Wiki 281.0K`; `S1` beats `P0(frac=1.0)` on `MOOC` despite more transitions executed | **FAIL** |

Because **all three** criteria were required to pass before implementing an overlap-aware allocator in `src/erasure/`, Phase 2 is **halted cleanly**.

> [!IMPORTANT]
> **Candidate-pool correction (transparent self-audit).** The initial 13-item run ([gate1_overlap_summary.json](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/overlap_gate1/gate1_overlap_summary.json)) restricted `CAND_BIDS` to `[3..8]` while crediting `ckpt:192` for blocks `0..2`, artificially inflating headroom to `+21.59%` (`Wiki 419.7K`), `+35.44%` (`Wiki 281.0K`), and `+1.70%` (`MOOC 176.8K`). Live inspection caught that `P0` already retained and reused `prov:0..2`. Expanding to all 18 items ([gate1_prefix_check.json](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/overlap_gate1/gate1_prefix_check.json)) eliminated that artifact (`0.00%` / `+7.54%` / `0.00%`).

---

## 2. Anchored Causal Ledger

- **Revision:** `narayanan310/tgn-crash-durable-erasure` `HEAD 49e80540c2eb6df7c3e3c3d2ebd676d09350d492` + existing local unified worktree (zero edits made to `src/erasure/`). Provenance concepts attributed to `divyansh-rawat241/Provenance-Guided-Counterfactual-Replay-for-Event-Level-Unlearning` (`24e02dd7f2d08bef9c6631275ca42a0950837de6`).
- **Fixed settings:** `head=600`, `H=384`, `L=64`, `checkpoint_interval=64`, `shard_size=32`, `top_k=3`, `block_codec="bin_v2"`, `seed=17`, `N=30` matched deletions, single-host SQLite WAL + `synchronous=FULL`.
- **Two distinct counterfactuals:**
  - *Counterfactual A (`OPT_fixed`)* evaluates single-target views from the frozen `head=600` state; it is a **static work ceiling**, not a cumulative multi-delete policy or latency bound. Ascending and randomized schedules hit the same 30 targets from `head=600`, yielding identical fixed-view counts.
  - *Counterfactual B (live cumulative)* executes 30 sequential deletes on fresh DBs, classifying evicted/absent blocks below `start_cut` strictly as `missing_unknown` (never assumed valid).
- **Byte-accounting note:** Counterfactual A charges `service_state + anchor + head (incl. 24·N writer-ID bytes) + prov_writer_ids + prov_anchor_writer_ids + 1 receipt` (`mandatory_bytes_incl_head`), yielding `optional_cap_bytes` (`282,994` / `144,275` / `123,499 B`). Live `store.enforce_prov_budget()` (`src/erasure/store.py:1852–1860`) computes a slightly looser `optional_cap` using `anchor` only (`330,186` / `191,467` / `142,491 B`), then unconditionally caps `prov_blocks` to `int(optional_cap * provenance_budget_frac)` (`0.6`) **even when checkpoints leave the remaining 40% unused**.
- **Nested-timer note:** In `src/erasure/service.py:1084–1211`, `renewal_io_ms` is recorded *inside* `commit_ms` (`t_rn0` falls inside `t_commit_total0`). Therefore the figure and Table 2 report `commit_excl_renewal = commit_ms - renewal_io_ms` so phases are never double-counted.

---

## 3. Table 1 — Corrected Full 18-Item Fixed-View Ceiling

Source: [gate1_prefix_check.json](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/overlap_gate1/gate1_prefix_check.json) (`full_18_fixed_view`).

| Case | `opt_cap` (B) | `OPT_fixed_18` saved (B, ov) | `best_prov_only_9` saved (B) | `best_ckpt_only_9` saved (B) | `marginal_greedy_18` saved (ov) | `standalone_greedy_18` saved (ov) | Headroom vs. `max(prov9, ckpt9)` | `prov:0..2` vs. `ckpt:192` (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Wiki 419.7K` (asc & rand) | `282,994` | `13,696` (`140,533`, `0`) | `13,696` (`144,590`) | `11,264` (`282,392`) | `13,696` (`2,816`) | `10,816` (`8,832`) | **`0.00%`** | `46,065` vs. `42,008` |
| `Wiki 281.0K` (asc) | `144,275` | `13,696` (`140,533`, `0`) | `12,736` (`127,954`) | `10,112` (`127,320`) | `12,800` (`2,816`) | `9,408` (`1,664`) | **`+7.54%`** | `46,065` vs. `42,008` |
| `MOOC 176.8K` (asc & rand) | `123,499` | `11,456` (`93,741`, `0`) | `11,456` (`115,874`) | `11,264` (`117,392`) | `11,456` (`2,944`) | `11,136` (`0`) | **`0.00%`** | `38,533` vs. `16,400` |

Why `OPT_fixed_18` shows almost no transition headroom over `best_prov_only_9`:
- All 30 target requests have `position >= 217`, so `prov:0`, `prov:1`, and `prov:2` are valid in `30/30` requests (`valid_counts_of_30_by_bid`).
- On `Wiki 419.7K` and `MOOC 176.8K`, all 9 provenance blocks fit inside `opt_cap`, so replacing `prov:0..2` with `ckpt:192` saves **zero** extra transitions—only **`4,057 B`** (`Wiki`) or **`22,133 B`** (`MOOC`) of bytes that are already sitting inside the budget.
- On `Wiki 281.0K`, `prov:0..8` (`144,590 B`) misses the conservative `head`-charged `opt_cap` (`144,275 B`) by just `315 B`, dropping one block (`960` transitions, `+7.54%`). Against the live `store.enforce_prov_budget()` cap (`191,467 B` anchor-only), all 9 blocks fit without `ckpt:192`.
- Meanwhile, `standalone_greedy_18` indeed loses `320–3,392` transitions to `marginal_greedy_18` (and accumulates `8,832` overlapped transitions on `Wiki 419.7K`), confirming the conceptual overlap trap—yet a pure-provenance or pure-checkpoint policy avoids that mix penalty without a dynamic knapsack allocator.

---

## 4. Table 2 — What Actually Dominates Live Cumulative Replay

Sources: latency/work/renewal columns from [gate1_prefix_check.json](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/overlap_gate1/gate1_prefix_check.json) (`p0_static_split_diagnostic`); `ov_trans` / `ov_B` overlap below `start_cut` from [gate1_overlap_summary.json](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/overlap_gate1/gate1_overlap_summary.json) (`counterfactual_b_live_cumulative`).

| Case | Arm | Total (ms) | `exec` / `skip` | `rn_ev` (`rn_kept`) | `rn_io` (ms) | `commit_excl_rn` (ms) | `val+pat` (ms) | `ov_trans` (`ov_B` mean) | `repB` mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Wiki 419.7K asc` | `S1` | `1,437.02` | `6,653 / 0` | `0 (94)` | `93.59` | `134.38` | `0.00` | `0 (0)` | `387,372` |
| | `P0 (0.6)` | **`1,204.06`** | `4,221 / 13,314` | `0 (0)` | `0.00` | `155.79` | `66.75` | `0 (0)` | `280,408` |
| | `P0 (1.0)` | `1,272.47` | `4,221 / 13,314` | `0 (0)` | `0.00` | `213.23` | `68.39` | n/a | `280,408` |
| | `P1 (0.6)` | `1,489.04` | `4,221 / 7,623` | **`108`** `(69)` | `177.37` | `293.66` | `54.57` | `548 (4,617)` | `358,889` |
| `Wiki 419.7K rand` | `S1` | `1,484.99` | `7,018 / 0` | `9 (94)` | `98.02` | `140.64` | `0.00` | `0 (0)` | `387,372` |
| | `P0 (0.6)` | `1,254.71` | `4,492 / 12,019` | `0 (0)` | `0.00` | `148.22` | `67.29` | `512 (4,265)` | `278,211` |
| | `P0 (1.0)` | **`1,232.64`** | `4,492 / 12,019` | `0 (0)` | `0.00` | `149.11` | `66.88` | n/a | `278,211` |
| | `P1 (0.6)` | `1,790.95` | `6,315 / 5,375` | **`108`** `(69)` | `174.87` | `258.70` | `69.03` | **`3,391 (28,249)`** | `358,194` |
| `Wiki 281.0K asc` | `S1` | `2,244.85` | `11,844 / 0` | `108 (69)` | `172.87` | `205.71` | `0.00` | `0 (0)` | `265,165` |
| | `P0 (0.6)` | `1,819.32` | `8,061 / 9,474` | `0 (0)` | `0.00` | `156.86` | `94.16` | `0 (0)` | `249,500` |
| | `P0 (1.0)` | **`1,259.24`** | `4,413 / 13,122` | `0 (0)` | `0.00` | `153.02` | `68.70` | n/a | `278,884` |
| | `P1 (0.6)` | `2,362.23` | `8,061 / 9,474` | **`270`** `(0)` | `266.37` | `377.61` | `92.18` | **`0 (0)`** | `249,500` |
| `MOOC 176.8K asc` | `S1` | **`1,260.55`** | `6,653 / 0` | `0 (94)` | `35.49` | `59.75` | `0.00` | `0 (0)` | `173,055` |
| | `P0 (0.6)` | `2,436.29` | `12,221 / 5,314` | `0 (0)` | `0.00` | `112.28` | `136.16` | `0 (0)` | `130,809` |
| | `P0 (1.0)` | `1,491.12` | `6,461 / 11,074` | `0 (0)` | `0.00` | `106.54` | `69.98` | n/a | `169,342` |
| | `P1 (0.6)` | `2,352.10` | `10,877 / 3,117` | **`161`** `(51)` | `80.69` | `147.20` | `89.91` | `356 (2,438)` | `149,877` |
| `MOOC 176.8K rand` | `S1` | **`1,223.11`** | `6,442 / 0` | `0 (94)` | `34.10` | `61.52` | `0.00` | `0 (0)` | `173,055` |
| | `P0 (0.6)` | `2,361.67` | `11,638 / 4,873` | `0 (0)` | `0.00` | `111.34` | `102.21` | `320 (2,146)` | `129,136` |
| | `P0 (1.0)` | `1,487.66` | `6,262 / 11,273` | `0 (0)` | `0.00` | `107.15` | `97.39` | n/a | `169,688` |
| | `P1 (0.6)` | `2,351.94` | `10,991 / 2,873` | **`161`** `(51)` | `80.21` | `150.73` | `120.77` | `1,071 (7,225)` | `150,641` |

Two concrete non-overlap mechanisms dominate the live measurements:
1. **Write-before-evict checkpoint renewal churn in `P1`:** On `Wiki 281.0K asc`, `P1` has **`0` overlapped transitions**, identical `exec`/`skip` (`8,061 / 9,474`), and identical `repB` (`249,500 B`) to `P0 (0.6)`, yet runs **`+542.9 ms` (`+29.8%`) slower** solely because `270` renewed checkpoints are written and immediately evicted inside `COMMIT` (`rn_io = 266.37 ms`, `commit_excl_rn = 377.61 ms` vs. `156.86 ms`). On `Wiki 419.7K rand`, overlap *compounds* this penalty (`3,391` overlapped transitions, `28.2 KB` mean overlap, `+1,823` extra executed transitions vs. `P0`).
2. **Static `provenance_budget_frac = 0.6` starvation + oldest-first eviction:** Capping `prov_blocks` to `60%` of `optional_cap` left `31.5 KB` empty on `Wiki 281.0K` and `46.0–47.7 KB` empty on `MOOC`, forcing eviction of `prov:0..1` (`Wiki 281.0K`) and `prov:0..2` (`MOOC`). Simply setting `provenance_budget_frac = 1.0` on `P0` (no allocator, no code edits) cut:
   - `Wiki 281.0K asc`: `1,819.32 → 1,259.24 ms` (`-30.8%`), `exec: 8,061 → 4,413` (`-45.3%`), beating `S1` (`2,244.85 ms`) by `43.9%`.
   - `MOOC 176.8K asc/rand`: `2,436.29 → 1,491.12 ms` (`-38.8%`) and `2,361.67 → 1,487.66 ms` (`-37.0%`), closing `~80%` of the gap to `S1`—**but `S1` still wins `MOOC`** (`1,260.55` / `1,223.11 ms`) because `MOOC` checkpoint reads are compact (`16.4 KB` vs. `38.5 KB` for `prov:0..2`) and avoid provenance validation/patch overhead.

*(Note: `P0 (1.0)` on `Wiki 281.0K` and `MOOC` is a single-window, `head=600`, `N=30` diagnostic finding—not a retroactive change to the frozen CHEOPS ’27 study.)*

---

## 5. Prior-Art & Novelty Check

- **LateGraph** (Li & Zhou, Dec 18, 2026, Stanford CS224W Medium report; companion code `CS224_Final_Project_LateGraph/lategraph/dyrep.py`): already covers dependency-cone repair, historical neighbor dependencies, and replay-vs.-repair routing.
- **Self-adjusting computation** (Acar, Blume & Donham, *A Consistent Semantics of Self-Adjusting Computation*, `arXiv:1106.0478`, full version of ESOP 2007): establishes memoization + change propagation over execution dependencies.
- **Intermediate data caching** (Yang, Jia, Ioannidis, Mi & Sheng, *Intermediate Data Caching Optimization for Multi-Stage and Parallel Big Data Frameworks*, IEEE CLOUD 2018, `arXiv:1804.10563`): already formulates DAG work-reduction caching under memory constraints; marginal-density / submodular knapsack scoring alone is not novel.
- **Spark lineage management** (`CMU-PDL-18-101`): cited in the follow-up prompt; note that standalone title/author catalog metadata could not be independently verified during this session’s web lookup, so no bibliographic details are asserted beyond its standard topic (lineage truncation via checkpointing vs. recomputation).
- **Content-addressed fragment interning** (OpenZFS / DP shard deduplication): already handles shared-fragment byte accounting for checkpoints.

Combined with the `NO-GO` headroom result (`0.00%` on 4/5 cases, `+7.54%` on 1/5), pursuing a standalone overlap-aware allocation paper is **not supported** on these workloads.

---

## 6. What *Would* Justify Reopening (or Be a Better Simple Fix)

1. **Simpler non-overlap fixes (separate future PR, not started here):** Check admission *before* writing renewed checkpoints in `P1` (eliminating `rn_ev = 108–270` wasted writes/fsyncs), and let `prov_blocks` borrow unused checkpoint budget instead of idling `31.5–47.7 KB` behind a hard `0.6` fraction.
2. **Conditions required to revisit overlap-aware allocation:** Longer deletion horizons (`W >> 600`, where a single early checkpoint replaces dozens of provenance blocks rather than just `prov:0..2`), tighter budgets where `prov:0..k` and checkpoints genuinely cannot both fit, and multi-seed / multi-window timing validation showing end-to-end latency gains beyond `P0 (frac=1.0)` and `S1`.

---

## 7. Reproduction & Integrity Checks

```bash
# Gate 1 initial audit (13-item pool + live Counterfactual B overlap metrics)
PYTHONPATH=src:. python3 -m experiments.overlap_gate1_audit

# Gate 1 corrected full 18-item fixed-view ceiling + P0 static-split diagnostic
PYTHONPATH=src:. python3 -m experiments.overlap_gate1_prefix_check

# Regenerate Gate 1 figure
PYTHONPATH=src:. python3 -m experiments.plot_overlap_gate1

# Verify preserved archives remain intact
shasum -a 256 -c run/agy_out/original_sha256.txt
(cd dist/submission_package && shasum -a 256 -c PACKAGE_SHA256.txt)
```

Verified: `run/agy_out/original_sha256.txt` **12/12 OK**; `dist/submission_package/PACKAGE_SHA256.txt` **3/3 OK**; `dist/cheops27_anon/` and `dist/cheops27_anon_v2/` untouched; zero edits made to `src/erasure/`.
