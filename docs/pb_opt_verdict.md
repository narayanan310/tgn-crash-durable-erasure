# Provenance Blocks Optimization Pass — Decision Verdict

**Baseline:** `49e80540c2eb6df7c3e3c3d2ebd676d09350d492` + local Stage 0–5 merge (diff saved in [baseline_worktree.txt](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/pb_opt_pass/baseline_worktree.txt)).  
**Preserved Checksums:** `original_sha256.txt` (`12/12 OK`), `phase11_remediation/sha256.txt` (`29/29 OK`), `pb_opt_pass/baseline_sha256.txt` (`4/4 OK`).  
**Raw Outputs:** [pb_opt_summary.json](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/pb_opt_pass/pb_opt_summary.json), [heldout_100_raw.jsonl](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/pb_opt_pass/heldout_100_raw.jsonl) (`600` rows), [pb_opt_eval.py](file:///Users/varshinisubramanian/Desktop/DP/experiments/pb_opt_eval.py).  
**Scope:** Single-host serialized `ErasureService`, SQLite WAL + `synchronous=FULL`, `FrozenNbrTGNKernel` (`wikipedia_val_ap=0.8054`, `mooc_val_ap=0.6446`). Concurrent serving for `NBR_POLICIES` and the 20k-event sweep remain outside this pass.

---

## 1. Decision Table (Single Summary Verdict)

| Change | What improved | What it cost | Evidence | Enable? |
|---|---|---|---|---|
| **Binary block codec `PGB2` (`bin_v2`)** | Cuts retained block bytes **`-30.3%`** (Wiki) / **`-32.1%`** (MOOC); cuts encode time **`-39.7%`** / **`-28.5%`**; holds more blocks under tight/medium caps (`3→5` Wiki tight, `6→9` Wiki medium, `5→8` MOOC medium); raises Wiki tight reuse **`1.47→2.60`**; frees `11.8 KB` on MOOC tight (`p50 110.33→46.00 ms` with `0.00` reuse); reduces held-out `prov_block_bytes` **`-30.1%`** (Wiki) / **`-29.1%`** (MOOC); keeps `json_v1` read compat. | Pure-Python LEB128 varint decode is slower than C `json.loads()`: **`+42.1%`** (Wiki: `3.176→4.514 ms`) and **`+52.7%`** (MOOC: `2.721→4.156 ms`) across 9 blocks. No statistically significant held-out latency gain over `json_v1` at generous/medium caps (both CIs cross 0). | Step 3A identical 9 blocks; Step 3B pilot (`n=30`/cell, `0` budget violations); Step 4 held-out (`n=100`/cell, single window/seed); `tests/test_pb_codec_v2.py` + full suite `193 passed`. | **Conditional (Yes for tight budgets / byte-constrained deployments)** — keep `json_v1` readable (mixed-format safe) and defaultable if pure-Python decode latency ever dominates. |
| **Always-on block provenance (`provenance_blocks`) vs `suffix_replay`** | On held-out Wiki generous (`100` paired reqs, single window/seed), **`p50 -1.441 ms [-10.245, -0.187]`** (skips `87.68` transitions/delete, `63/100` reqs reuse blocks). On sequential MOOC (`60` ascending deletes), **`-22.91%` total time** (`2,948.36` vs `3,824.38 ms`, `172` blocks reused) — *note Step 5 confound below*. | On held-out MOOC medium (isolated single deletes), **`p50 +9.183 [+8.646, +15.317] ms`**, **`p95 +20.316 [+10.762, +40.777] ms`** (`1/100` reqs reuse blocks). Uses extra storage (`+51.3 KB` Wiki, `+40.2 KB` MOOC `prov_block_bytes`). Held-out Wiki **`p95`** CI crosses 0 (`[-15.336, +7.432] ms`). | Step 4 held-out `[1200..1800)`, single seed `17`, `2,000`-resample paired bootstrap; Step 5 sequential MOOC (`60` ascending deletes). | **Conditional** — use on sparse/high-reuse or cumulative-delete workloads; use `suffix_replay` when isolated dense single deletes dominate. |
| **Frozen MOOC trace-admission rule (`K=2, P=16`)** | Nothing — did not beat either baseline. | **`+33.23%`** total time vs `always_trace_bin_v2` (`3,928.13` vs `2,948.36 ms`) and **`+2.71%`** vs `suffix_replay` (`3,824.38 ms`); `p95 82.061 ms` (worst of all 3 arms); `0` blocks reused across `60` deletes (`5` traced / `55` paused). | Step 5 sequential MOOC (`60` ascending deletes `pos 217..600`, gate + probe work charged to latency). | **No (do not enable)** — isolated-delete pilot tuning misfired on cumulative sequential deletes and lost all `172` prefix block hits. |
| **Split profiling timers (`transition_ms` / `tracing_ms` / `patch_build_ms`) & removing double-encode of promoted blocks** | Isolated PyTorch GRU forward as the dominant cost (~`79%`), not JSON/base64 (~`3.2–3.6%`), and eliminated redundant re-encoding of promoted blocks. | Minimal code complexity in [provenance_blocks.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/provenance_blocks.py). | Initial `req10` micro-profile (279 events); full regression suite `193 passed`. | **Yes** — keep enabled. |

---

## 2. Micro-Profile Context (`req10`, `279` events — Initial Profile)

During the initial profiling run separating `BlockRepairMetrics` sub-phases, PyTorch GRU forward calls — not JSON/base64 serialization — accounted for ~79% of trace time (`transition_ms` `37.71 ms` / `78.7%` on Wikipedia generous; `44.90 ms` / `79.1%` on MOOC medium), while encoding was `1.72 ms` (`3.6%`) and `1.79 ms` (`3.2%`), respectively. *(Recorded from the earlier profiling pass prior to `pb_opt_summary.json`; not re-serialized in JSON.)*

---

## 3. Codec Verification: Isolated (`3A`) vs Same Byte Cap (`3B`)

All codec experiments ran on the pilot window `[600..1200)` with seed `17` (`0` budget violations).

### 3A. Isolated codec — exact same `9` retained blocks per dataset (5-run mean)

| Dataset | Codec | Blocks | Total bytes | Mean block B | Encode all (ms) | Decode all (ms) |
|---|---|---:|---:|---:|---:|---:|
| Wikipedia | `json_v1` | `9` | `199,671` | `22,185.7` | `3.908` | **`3.176`** |
| Wikipedia | `bin_v2` | `9` | **`139,243` (`-30.3%`)** | **`15,471.4`** | **`2.356` (`-39.7%`)** | `4.514` (`+42.1%`) |
| MOOC | `json_v1` | `9` | `163,991` | `18,221.2` | `3.352` | **`2.721`** |
| MOOC | `bin_v2` | `9` | **`111,422` (`-32.1%`)** | **`12,380.2`** | **`2.396` (`-28.5%`)** | `4.156` (`+52.7%`) |

### 3B. Same byte cap `B` — pilot `[600..1200)`, `30` paired requests/cell, randomized order

| Dataset | Budget (`B`) | Codec | Blocks init | Prov B init | `p50` (ms) | `p95` (ms) | Reuse mean | Repair B mean |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Wikipedia | Tight (`156,560`) | `json_v1` | `3` | `67,975` | `89.546` | **`111.766`** | `1.47` | **`106,427.7`** |
| Wikipedia | Tight (`156,560`) | `bin_v2` | **`5` (`+66.7%`)** | `77,810` | **`77.521`** | `115.149` | **`2.60`** | `113,523.7` |
| Wikipedia | Medium (`280,992`) | `json_v1` | `6` | `134,317` | **`36.079`** | `62.172` | `1.53` | `168,418.0` |
| Wikipedia | Medium (`280,992`) | `bin_v2` | **`9` (`+50.0%`)** | `139,747` | `38.335` | **`60.123`** | `1.53` | **`145,364.3`** |
| Wikipedia | Generous (`419,711`) | `json_v1` | `9` | `200,175` | `40.340` | `61.365` | `1.53` | `191,154.0` |
| Wikipedia | Generous (`419,711`) | `bin_v2` | `9` | **`139,747`** | **`39.484`** | **`60.615`** | `1.53` | **`168,100.3`** |
| MOOC | Tight (`72,008`) | `json_v1` | `2` | `36,912` | `110.328` | `115.254` | `0.00` | `52,578.8` |
| MOOC | Tight (`72,008`) | `bin_v2` | `2` | **`25,096`** | **`46.001` (`2.40×`)** | **`115.023`** | `0.00` | **`47,538.5`** |
| MOOC | Medium (`176,816`) | `json_v1` | `5` | `92,404` | `51.836` | **`79.951`** | `0.00` | `111,243.7` |
| MOOC | Medium (`176,816`) | `bin_v2` | **`8` (`+60.0%`)** | `100,119` | **`49.155`** | `80.787` | `0.00` | **`93,716.7`** |
| MOOC | Generous (`299,479`) | `json_v1` | `9` | `164,495` | `52.915` | **`80.506`** | `0.00` | `113,643.3` |
| MOOC | Generous (`299,479`) | `bin_v2` | `9` | **`111,926`** | **`47.211`** | `80.940` | `0.00` | **`93,716.7`** |

**Key nuance:** `bin_v2` clearly retained more blocks under tight/medium caps (`5 vs 3`, `9 vs 6`, `8 vs 5`) and skipped more transitions on Wiki tight (`2.60 vs 1.47` reused). On MOOC tight, both codecs stored `2` blocks with `0.00` reuse, yet `bin_v2` freed `11,816 B` of the shared cap `B` for checkpoints, cutting `p50` from `110.328 → 46.001 ms` while `p95` remained flat (`115.254 → 115.023 ms`).

---

## 4. Held-Out Evaluation (`[1200..1800)`) & `p95` Evidence Scoping

- **Pilot vs Held-Out separation:** Model trained strictly on `[0..600)`, pilot evaluated on `[600..1200)` (Section 3), held-out evaluated on `[1200..1800)` (pre-warmed with `[0..1200)` shifted to `<= 0` and `[1200..1800)` shifted to `1..600`).
- **Sample & scope limitation:** **1 chronological window per dataset, 1 seed (`17`), `n = 100` paired requests/cell** (verified identical `event_id` pairing across all 3 arms in `heldout_100_raw.jsonl`), `2,000`-resample paired bootstrap 95% CIs, `0` fallbacks, `0` budget violations, `3` independent oracle spot-checks per arm (`0` mismatches). Because results come from a single window and seed, conclusions are scoped to those windows — not claimed as universal thresholds.

| Dataset / Budget | Arm | `p50` (ms) | `p95` (ms) | Mean (ms) | Repair B | Prov B | Reqs w/ reuse | Reuse mean | Skip mean | Ingest ms/ev |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wiki generous (`419,711`) | `suffix_replay__json_v1` | `43.815` | `69.487` | `44.682` | `151,175.6` | `0.0` | `0/100` | `0.00` | `0.00` | `1.087` |
| Wiki generous (`419,711`) | `provenance_blocks__json_v1` | **`41.181`** | `65.375` | **`40.796`** | `224,506.4` | `73,330.8` | `63/100` | `1.37` | `87.68` | `1.116` |
| Wiki generous (`419,711`) | `provenance_blocks__bin_v2` | `42.374` | **`64.408`** | `41.611` | `202,442.2` | **`51,266.7` (`-30.1%`)** | `63/100` | `1.37` | `87.68` | `1.117` |
| MOOC medium (`176,816`) | `suffix_replay__json_v1` | **`39.096`** | **`68.618`** | **`41.556`** | **`67,245.5`** | `0.0` | `0/100` | `0.00` | `0.00` | `0.790` |
| MOOC medium (`176,816`) | `provenance_blocks__json_v1` | `48.566` | `82.802` | `51.262` | `108,079.8` | `56,738.2` | `1/100` | `0.01` | `0.64` | `0.698` |
| MOOC medium (`176,816`) | `provenance_blocks__bin_v2` | `48.279` | `88.933` | `53.452` | `99,506.8` | **`40,213.3` (`-29.1%`)** | `1/100` | `0.01` | `0.64` | `0.782` |

Paired bootstrap 95% CIs (`ms`):
- **Wikipedia generous (`bin_v2 - suffix_replay`):** `p50` **`-1.441 [-10.245, -0.187]`** (strictly `< 0` on this window/seed); **`p95` `-5.079 [-15.336, +7.432]`** (crosses 0 — **directional only**).
- **Wikipedia generous (`bin_v2 - json_v1`):** `p50` `+1.193 [-5.980, +2.166]`, `p95` `-0.967 [-15.084, +13.173]` (both cross 0; `-30.1%` `prov_block_bytes`, `-9.8%` `committed_repair_bytes`).
- **MOOC medium (`bin_v2 - suffix_replay`):** `p50` **`+9.183 [+8.646, +15.317]`**, `p95` **`+20.316 [+10.762, +40.777]`** (both strictly `> 0`; `suffix_replay` wins cleanly).
- **MOOC medium (`bin_v2 - json_v1`):** `p50` `-0.287 [-5.400, +1.935]`, `p95` `+6.132 [-5.360, +27.147]` (both cross 0; `-29.1%` `prov_block_bytes`, `-7.9%` `committed_repair_bytes`).

---

## 5. Frozen MOOC Trace-Admission Rule (`K=2, P=16`) — Audited Root Cause

Rule fitted on single-delete pilot (`reuse == 0.00`) and frozen before held-out: after `K=2` consecutive zero-reuse deletes, route to `suffix_replay` for `P=16` deletes before probing again. All policy-switching SQL updates and probe executions were charged to latency; all 3 arms matched the independent oracle at the end of `60` cumulative deletes (`final_oracle_exact_match: true`).

| Arm | `p50` (ms) | `p95` (ms) | Mean (ms) | Total (ms) | Traced / Paused | Total blocks reused |
|---|---:|---:|---:|---:|---:|---:|
| `suffix_replay` | `63.577` | **`69.417`** | `63.740` | `3,824.38` | `0 / 60` | `0` |
| **`always_trace_bin_v2`** | **`46.524`** | `79.123` | **`49.139`** | **`2,948.36` (`-22.91%` vs suffix)** | `60 / 0` | **`172`** |
| `adaptive_trace_bin_v2` (`K=2, P=16`) | `63.994` | `82.061` | `65.469` | `3,928.13` (`+33.23%` vs always, `+2.71%` vs suffix) | `5 / 55` | `0` |

**Mechanistic audit (important caveat):**
- In [pb_opt_eval.py](file:///Users/varshinisubramanian/Desktop/DP/experiments/pb_opt_eval.py), the `60` cumulative deletes run in **ascending position order** (`pos 217 → 600`, where `max(1, 600 - 384 + 1) = 217`).
- On delete `0` (`pos = 217`), [service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L1045-L1052) retires every non-anchor manifest with `cut >= 217` (`DELETE FROM manifests WHERE kind != 'anchor' AND cut >= ? AND manifest_id != ?`) with no checkpoint replenishment on delete. With `checkpoint_interval = 64`, `suffix_replay` falls back to `start_cut <= 192` on every subsequent delete.
- By contrast, `always_trace_bin_v2` retains and re-promotes untouched **prefix** `prov_blocks` strictly before the deleted position ([service.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/service.py#L1058-L1066), [provenance_blocks.py](file:///Users/varshinisubramanian/Desktop/DP/src/erasure/provenance_blocks.py#L724-L733)). Thus the `-22.91%` advantage of `always_trace_bin_v2` reflects **prefix block survival after checkpoint retirement**, not solely sparse downstream independence.
- `adaptive_trace_bin_v2` **neither beats `suffix_replay` (`+2.71%`) nor reduces the penalty of always tracing (`+33.23%`)**: two early misses paused tracing for `55/60` deletes and threw away all `172` prefix block hits.

---

## 6. Full Regression Verification

- Command: `PYTHONPATH=src:. python3 -m pytest tests/ -q`
- Result: **`193 passed in 119.12s`** (exit code `0`).
- Includes [test_mixed_format_eviction_cumulative_deletes_sigkill_and_restart](file:///Users/varshinisubramanian/Desktop/DP/tests/test_pb_codec_v2.py#L222-L315), exercising an older `json_v1` block (block `1`) and newer `bin_v2` blocks (`2`, `3`) after evicting block `0` (`json_v1`), two cumulative deletions, a real barrier `SIGKILL` (`rc=-9`) strictly after `COMMIT`, restart, idempotent receipt replay, independent oracle bitwise match, and exact `byte_length == 56 + len(record_blob)` budget accounting.
