# Pass 1 — Evidence & Causal Audit Ledger

**Target repo:** `narayanan310/tgn-crash-durable-erasure` (`HEAD 49e80540c2eb6df7c3e3c3d2ebd676d09350d492`, dirty local worktree with Stage 0–5 merge + `PGB2`/`bin_v2` codec + `pb_opt_pass` uncommitted).  
**Provenance reference:** `divyansh-rawat241/Provenance-Guided-Counterfactual-Replay-for-Event-Level-Unlearning` (`24e02dd7f2d08bef9c6631275ca42a0950837de6`). *Note: PGCR is not accessible as a local sibling checkout inside this sandbox; comparisons rely on the documented mapping in [provenance_blocks_report.md](file:///Users/varshinisubramanian/Desktop/DP/docs/provenance_blocks_report.md).*  
**Code changes in Pass 1:** None (inspection & reproduction only).  
**Preserved checksums:** `original_sha256.txt` (`12/12 OK`), `phase11_remediation/sha256.txt` (`29/29 OK`), `pb_opt_pass/baseline_sha256.txt` (`4/4 OK`).

---

## 1. Dirty-State Identity

- Tracked modifications (`git diff --stat`): `docs/manuscript.md`, `src/erasure/cli.py`, `src/erasure/concurrency.py`, `src/erasure/service.py`, `src/erasure/store.py`, `src/erasure/types.py` (`624` insertions, `49` deletions).
- Untracked additions: `docs/pb_opt_verdict.md`, `docs/provenance_blocks_report.md`, `experiments/pb_opt_eval.py`, `experiments/provenance_blocks_study.py`, `run/agy_out/cycle_n_plus_1/iterative_audit_handoff.json`, `run/agy_out/pb_opt_pass/`, `run/agy_out/provenance_blocks/`, `src/erasure/nbr_kernel.py`, `src/erasure/nbr_oracle.py`, `src/erasure/provenance_blocks.py`, `tests/test_pb_codec_v2.py`, `tests/test_provenance_blocks.py`.
- No `AGENTS.md` present in workspace.

---

## 2. Call-Site Trace of All Four Core Operations

| Operation | Exact Call Site | Actual Behavior |
|---|---|---|
| **1. Select replay start checkpoint** | [service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L918-L930) | Initializes `start_cut = st.anchor_cut`. Scans `store.list_valid_manifests(kind="checkpoint")` for the largest `m.cut` with `st.anchor_cut < m.cut <= earliest_pos - 1` that also has saved `prov_manifest_writer_ids`. Falls back to anchor if none exist. |
| **2. Checkpoint retirement on delete** | [service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L1045-L1052) | Inside the atomic delete transaction, writes **only** `new_head_mid` (`kind="head"`, `cut=st.head_position`) and runs `DELETE FROM manifests WHERE kind != 'anchor' AND cut >= ? AND manifest_id != ?` with `earliest_pos`. All intermediate checkpoints at or after the earliest deleted position are permanently deleted. |
| **3. Checkpoint refresh during delete** | [service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L540-L555) | **Absent by design** across all durable policies. Checkpoints (`kind="checkpoint"`) are written **only** inside `append()` when `pos % checkpoint_interval == 0`, never inside `delete()`. |
| **4. Provenance validation & promotion** | [provenance_blocks.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/provenance_blocks.py#L590-L667), [L741-L826](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/provenance_blocks.py#L741-L826); [service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L1058-L1066) | `_validate_block_record` checks non-partial span, decode+SHA-256, `format_version`, `(kernel_id, feature_dim, top_k, query_edge_type)`, `epoch == incoming_epoch`, `events_sig`, `external_inputs` `(writer_id, memory_bytes, ts)`, and reissues every recorded selector query against the exact candidate surviving prefix. On hit, `blocks_reused += 1`, `events_in_reused_blocks += len(span_events)`, `transitions_skipped += len(span_events)`, patch is applied, and the record is re-stamped with `new_epoch` and upserted. Any block left at `epoch != new_epoch` is purged via `DELETE FROM prov_blocks WHERE epoch != ?`. |

**Policy branch differences (`NBR_POLICIES`):**
- `suffix_replay`: `stored_blocks = {}`, `reuse_enabled = False`, `record_new_blocks = False`; skips `prov_blocks` upsert/purge on commit.
- `provenance_blocks`: `stored_blocks = load_prov_blocks()`, `reuse_enabled = True`, `record_new_blocks = True`; re-promotes hits and writes fresh complete blocks on replay.
- `provenance_blocks_noreuse`: `stored_blocks = load_prov_blocks()`, `reuse_enabled = False`, `record_new_blocks = True`; pays decode + trace + upsert overhead without applying patches.

**PGCR vs DP distinction:** In PGCR's in-memory model, repair rebuilds affected updates from retained versioned reads (`msg_read_vid`, `upd_read_vid`, `extra_read_vid`) without persistent checkpoints, budgets, or crash recovery. In DP, `suffix_replay` consumes persistent checkpoints (`kind="checkpoint"`) at `cut <= earliest_pos - 1`, whereas `provenance_blocks` consumes persistent `BlockRecord`s aligned to fixed `L`-position spans `[lo, hi]` with SHA-256 integrity, epoch tagging, and full SQLite transactional promotion.

---

## 3. Raw Data Verification & Metric Audits

- `run/agy_out/provenance_blocks/raw_results.jsonl`: **`540` rows**, **`0` duplicate keys** (`3` policies × `3` budgets × `2` datasets × `30` requests).
- `run/agy_out/pb_opt_pass/heldout_100_raw.jsonl`: **`600` rows**, **`0` duplicate keys** (`3` arms × `2` datasets × `100` requests); verified identical paired `event_id` sets across all 3 arms on both datasets.
- **Counter semantics check (`provenance_blocks.py:766-768`):** `blocks_reused` increments **only** when a block passes full validation and its `output_patch` replaces neural execution (`transitions_skipped += len(span_events)`). It is a genuine skipped-transition hit, not a lookup-only hit.
- **Stopwatch scope mismatch found:**
  - Under `suffix_replay` (`record_new_blocks=False`), PyTorch GRU forward time goes into `transition_ms`.
  - Under `provenance_blocks` (`record_new_blocks=True`), full-block PyTorch GRU forward time goes inside **`tracing_ms`** (`run_nbr_step_with_trace`), while `transition_ms` only counts the **partial** block (`bid=9`). Thus `tracing_ms` is **not** pure trace overhead — it includes model forward compute!
- **Budget-accounting gap found ([store.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/store.py#L1294-L1350)):**
  - `measure_budget()` and `enforce_prov_budget()` count `SERVICE_STATE_FIXED_BYTES`, `fragments`, `manifests`, `deletion_receipts`, `journal_entries`, `journal_index`, and `prov_blocks` (`byte_length`), **but do NOT count `prov_writer_ids` or `prov_manifest_writer_ids` rows.** Both `suffix_replay` and `provenance_blocks` write these rows for `NBR_POLICIES`, so `total_repair_bytes` under-reports metadata bytes proportionally to `num_manifests * num_nodes`. Must be accounted for or explicitly held constant and reported in Pass 2/3.

---

## 4. Direct Reproduction: First Two MOOC Sequential Deletions (`budget_b = 176,816`, `H = 384`, `L = 64`, `checkpoint_interval = 64`, `bin_v2`)

Executed in a disposable `TemporaryDirectory` using the exact setup from [pb_opt_eval.py](file:///Users/varshinisubramanian/Desktop/DP/experiments/pb_opt_eval.py) (`req0: pos=217, mooc-0001416`; `req1: pos=223, mooc-0001422`):

| Arm | Req | Target | Cand ckpt cuts | Start cut | Manifests before → after | `prov_blocks` before → after | Reused / Replayed / Inval | Exec / Skip | `transition_ms` / `tracing_ms` / `val_ms` / `patch_ms` | Total lat | Repair B (`prov_B`) |
|---|---:|---:|---|---:|---|---|---|---:|---|---:|---:|
| `suffix_replay` | 0 | 217 | `[64,128,192]` | **192** | `0,64,128,192,256,320,384,448,512,576,600` → `0,64,128,192,600` | `[] → []` | `0 / 7 / 0` | `407 / 0` | `57.27 / 0.00 / 0.00 / 0.00` | `70.36 ms` | `43,024 (0)` |
| `suffix_replay` | 1 | 223 | `[64,128,192]` | **192** | `0,64,128,192,600` → `0,64,128,192,600` | `[] → []` | `0 / 7 / 0` | `406 / 0` | `57.47 / 0.00 / 0.00 / 0.00` | `68.28 ms` | `43,184 (0)` |
| `always_trace_bin_v2` | 0 | 217 | `[128,192]` *(64 evicted)* | **192** | `0,128,192,256,320,384,448,512,576,600` → `0,128,192,600` | `2..8 (ep 0)` → `3..8 (ep 1)` | `0 / 7 / 6` | `407 / 0` | `3.32 / 60.05 / 0.42 / 3.08` | `82.47 ms` | `112,273 (77,201)` |
| `always_trace_bin_v2` | 1 | 223 | `[128,192]` | **192** | `0,128,192,600` → `0,128,192,600` | `3..8 (ep 1)` → `3..8 (ep 2)` | `0 / 7 / 6` | `406 / 0` | `3.36 / 60.46 / 0.26 / 3.07` | `80.95 ms` | `112,293 (77,061)` |

**First 15 requests of `always_trace_bin_v2` (`pos 217..307`):**
- `req 0..6` (`pos 217..255`, all inside block `3` `[193..256]`): `reused=0`, `exec=407→401`, `lat=78.8–109.2 ms`.
- **`req 7` (`pos 262`, first delete strictly past cut `256`):** **`reused=1` (`bids=[3]`), `skip=57`, `exec=343`, `lat=70.92 ms`**!
- `req 8..14` (`pos 268..307`): `reused=1` (`bids=[3]`), `skip=57`, `exec=342→336`, `lat=67.5–71.1 ms`.

---

## 5. Independent Tests of the Two Competing Explanations

### Question 1: Does `suffix_replay` lack checkpoint refresh only in this configuration or by design?
- **Answer: By design (`VERIFIED`).** [service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L540-L555) writes `kind="checkpoint"` **only** during `append()`, and [service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L1045-L1052) permanently deletes every checkpoint `cut >= earliest_pos` during `delete()`. No config flag enables deletion-time checkpoint renewal. Once `req=0` deletes `pos=217`, `suffix_replay` is structurally starved at `start_cut=192` for the entire rest of the 60-delete sequence.

### Question 2: Does the miss-streak controller (`K=2, P=16`) merely disable construction of new traces, or also suppress reading, revalidating, and promoting already useful records?
- **Answer: It suppresses reading, validation, AND promotion (`VERIFIED`).** In [pb_opt_eval.py](file:///Users/varshinisubramanian/Desktop/DP/experiments/pb_opt_eval.py#L397-L412), pausing switches `svc.config = cfg_sf` (`policy = "suffix_replay"`). That sets `stored_blocks = {}` and `reuse_enabled = False` ([service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L937-L941)) and skips the `prov_blocks` epoch-promotion block ([service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L1058-L1066)). Thus already-valid prefix blocks are never re-promoted across epochs during a pause, and when the controller finally probes after 16 deletes, existing blocks fail with `obsolete_epoch` (`epoch != incoming_epoch`).

---

## 6. Compact Audit Ledger

| Finding | Evidence | Competing Explanation | Next Discriminating Experiment |
|---|---|---|---|
| Ascending MOOC `-22.91%` win (`2,948.36` vs `3,824.38 ms`, `172` hits) | `req=0` retires checkpoints `256..576`; `req=7` (`pos=262`) reuses block `3` (`skip=57`), while `suffix_replay` stays at `cut=192` | Provenance reuse saves work via **implicit checkpoint renewal** at block boundaries (`256, 320, ...`), NOT via bypassing affected downstream nodes | **S0 vs S1 vs P0 vs P1** with identical checkpoint renewal rules on ascending, descending/random, and clustered MOOC + Wiki sequences |
| Held-out Wiki generous `p50 -1.44 ms [-10.25, -0.19]`, `p95 -5.08 ms [-15.34, +7.43]` | `heldout_100_raw.jsonl` (`n=100`, single window `[1200..1800)`, single seed `17`, `63/100` reqs reuse blocks) | Single window/seed tail CI crosses zero; codec size effect vs checkpoint placement still coupled at tight caps | Multi-window, counterbalanced S1 vs P1 (+ optional reuse-disabled ablation) under matched total `B` |
| Isolated MOOC `bin_v2` slower (`p50 +9.18 ms`, `p95 +20.32 ms`) | `heldout_100_raw.jsonl` (`1/100` reqs reuse blocks) | True dense-graph negative regime; pure tracing/build/upsert overhead dominates | Keep isolated MOOC cell in S0/S1/P0/P1 table to verify crossover |
| `adaptive_trace_bin_v2` (`K=2, P=16`) lost to both arms (`3,928.13 ms`) | `pb_opt_eval.py:397-412` switches to `suffix_replay`, preventing epoch promotion | Pause rule killed both tracing AND read/promotion of prefix blocks, not merely new trace construction | Disabled by default; do not study learned admission until S1 vs P1 settles whether a residual gap exists |
| `prov_writer_ids` / `prov_manifest_writer_ids` omitted from `BudgetBreakdown` | `store.py:1294-1350` sums `prov_blocks`, `manifests`, `fragments`, `receipts`, not writer-ID tables | Minor constant-per-manifest bias favoring checkpoint-heavy arms (S1!) if ignored | Add explicit `writer_id_bytes` accounting (or measure & report alongside `total_repair_bytes`) in Pass 2/3 |
| `tracing_ms` includes PyTorch GRU forward on full blocks | `provenance_blocks.py:798-810` | Prior Stage 5 interpretation overstated serialization overhead | Separate `transition_ms` inside `run_nbr_step_with_trace` or document split explicitly in Pass 3 diagnostics |

## 7. Answer for Pass 2
**Verified mechanisms:** Checkpoint starvation in `suffix_replay` is structural (by design), `blocks_reused` accurately reflects skipped neural transitions, `always_trace_bin_v2`'s ascending MOOC win begins precisely when `target_pos` crosses `256` (where surviving block `3` acts as a regenerated checkpoint), and the miss-streak pause rule suppressed epoch promotion as well as new tracing.  
**Unidentified cause:** **No existing comparison separates checkpoint renewal from dependency-block provenance reuse.** Pass 2 must preregister S0/S1/P0/P1 (+ reuse-disabled ablation) with matched renewal rules, equal total `B`, and writer-ID byte visibility.
