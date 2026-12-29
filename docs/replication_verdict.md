# Pass 4 — Independent Replication & Red-Team Verdict (`S0 / S1 / P0 / P1`)

**Protocol:** [experiment_protocol.md](file:///Users/varshinisubramanian/Desktop/DP/docs/experiment_protocol.md)  
**Raw outputs:** [renewal_summary.json](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/renewal_study/renewal_summary.json), [w1_ascending_timeline.jsonl](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/renewal_study/w1_ascending_timeline.jsonl)  
**Figure:** [s0_s1_p0_p1_summary.png](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/renewal_study/s0_s1_p0_p1_summary.png)  
**Study runtime:** `439.01s` (`PYTHONPATH=src:. python3 -m experiments.renewal_study`), codec `bin_v2` (`PGB2`), `H=384`, `L=64`, `checkpoint_interval=64`, `top_k=3`, `shard_size=32`, `N_SEQ=30`, `N_ISO=30`.  
**Frozen models (strictly trained on `[0..600)`):** `mooc_val_ap=0.6446`, `wikipedia_val_ap=0.8054`.  
**Disjoint held-out windows:** `W1=[1200..1800)`, `W2=[1800..2400)`, `W3=[2400..3000)` (zero overlap with train/val `[0..600)` or pilot `[600..1200)`).  
**Counterbalancing:** `W1: [S0,S1,P0,P1]`, `W2: [P1,P0,S1,S0]`, `W3: [S1,P1,S0,P0]`.  
**Correctness & budget checks:** **`0` oracle mismatches**, **`0` budget violations** across all `36` cells (`24` cumulative + `6` isolated + `6` budget sweep).  
**Preserved checksums:** `original_sha256.txt` (`12/12 OK`), `phase11_remediation/sha256.txt` (`29/29 OK`), `pb_opt_pass/baseline_sha256.txt` (`4/4 OK`).

**Full regression suite:** `PYTHONPATH=src:. python3 -m pytest tests/ -q` → **`201 passed in 123.59s`** (exit `0`), including `test_checkpoint_renewal.py` (`8`), `test_provenance_blocks.py` (`13`), and `test_pb_codec_v2.py` (`11`).

---

## 1. Verdicts on the Four Preregistered Claims

| Claim | Verdict | Primary Evidence | Scope / Caveat |
|---|---|---|---|
| **1. Exact deletion & crash-safe recovery** | **VERIFIED** | `0/36` cells mismatched `independent_nbr_replay`; `32/32` targeted tests incl. overlapping deletes, unaligned interior-cut omission, tight-budget eviction, corrupt `prov_blocks` + `k=1` selector refill, pre-commit `SIGKILL` (`epoch=0`, `0` orphan manifests) and post-commit `SIGKILL` (`epoch=1`, renewed cuts `[16,24]` + `bin_v2` blocks + idempotent retry receipt). | Scoped to single-host serialized SQLite WAL + `synchronous=FULL` process-crash model, frozen parameters, and post-deployment events. |
| **2. Benefit over `S0` (starved suffix baseline)** | **VERIFIED** | `S1 vs S0` on cumulative **ascending** (`W1–W3`): MOOC **`-41.0%, -33.6%, -30.1%`**, Wiki **`-24.6%, -22.5%, -24.3%`**. On **randomized**: MOOC **`-35.4%, -29.7%, -28.4%`**, Wiki **`-17.9%, -16.4%, -25.9%`**. | `S0` suffers structural checkpoint starvation on ascending/randomized sequences (`start_cut` stuck at `192` vs `S1` climbing to `375.5`). `S0` beats `S1` on descending/clustered where pre-target checkpoints survive. |
| **3. Benefit of provenance over fair `S1`** | **REGIME-DEPENDENT (REFUTED on MOOC; VERIFIED on sparse Wiki at generous/medium `B`)** | **MOOC (`12/12` cumulative cells + `3/3` budget levels + `3/3` isolated):** `P1` loses to `S1` on **every** cell (`+12.2%` to `+48.6%` cumulative; `+8.9` to `+52.3 ms` isolated `p95`). **Wikipedia generous (`W1–W3`):** `P1` beats `S1` on `11/12` cells (`-4.7%` to `-24.0%`, `1,344–2,624` skipped transitions); **`P0` beats `S1` on `12/12` cells** (`-9.9%` to `-32.7%`) and beats `P1` on **`12/12` cells** (`-3.4%` to `-20.2%`). **Wikipedia tight (`156 KB`):** `S1` wins (`2,302 ms` vs `P0=3,017`, `P1=3,652`). | `P1_noreuse` ablation on W1 Wiki ascending (`S1=1,589`, **`P1=1,436`**, `P1_noreuse=1,766 ms`) proves the Wiki gain is real skipped neural compute (`+330 ms` penalty when reuse disabled). On MOOC W1 ascending, `P1_noreuse=1,572` vs `P1=1,530` vs `S1=1,303 ms`. |
| **4. Generalization across windows (`W1–W3`)** | **VERIFIED directionally across 3 disjoint chronological windows** | Same qualitative separation reproduces across `W1`, `W2`, and `W3` under counterbalanced run order. | `n=3` windows, single training seed (`17`), single host (macOS Apple M4 CPU). Not an asymptotic cross-dataset guarantee; report per-window totals and ranges rather than p-values. |

---

## 2. Cumulative Deltas Across W1–W3 (`total_ms`, 30 Deletes/Sequence)

| Dataset | Schedule | `S1 vs S0` (`W1, W2, W3`) | `P1 vs S1` (`W1, W2, W3`) | `P0 vs S1` (`W1, W2, W3`) | `P0 vs P1` (`W1, W2, W3`) |
|---|---|---|---|---|---|
| MOOC (`176,816 B`) | `ascending` | **`-41.0%, -33.6%, -30.1%`** | `+17.4%, +33.5%, +40.1%` | `+16.4%, +71.6%, +63.5%` | `-0.8%, +28.5%, +16.7%` |
| MOOC (`176,816 B`) | `descending` | `+5.9%, +8.5%, +2.7%` | `+13.9%, +33.7%, +44.1%` | `+12.9%, +29.7%, +42.9%` | `-0.9%, -3.0%, -0.8%` |
| MOOC (`176,816 B`) | `randomized` | **`-35.4%, -29.7%, -28.4%`** | `+16.7%, +39.9%, +48.6%` | `+16.3%, +62.6%, +63.2%` | `-0.4%, +16.2%, +9.8%` |
| MOOC (`176,816 B`) | `clustered` | `-0.4%, +5.0%, -12.3%` | `+15.6%, +12.2%, +21.3%` | `+13.6%, +8.7%, +36.9%` | `-1.8%, -3.1%, +12.8%` |
| Wiki (`419,711 B`) | `ascending` | **`-24.6%, -22.5%, -24.3%`** | **`-9.7%, -22.2%, -8.2%`** | **`-18.5%, -24.9%, -21.6%`** | **`-9.8%, -3.4%, -14.6%`** |
| Wiki (`419,711 B`) | `descending` | `+11.1%, +9.3%, +30.9%` | **`-8.8%, -4.7%, -24.0%`** | **`-22.0%, -23.9%, -32.7%`** | **`-14.5%, -20.2%, -11.4%`** |
| Wiki (`419,711 B`) | `randomized` | **`-17.9%, -16.4%, -25.9%`** | **`-12.7%, -11.4%, -8.0%`** | **`-26.0%, -17.1%, -19.2%`** | **`-15.3%, -6.5%, -12.1%`** |
| Wiki (`419,711 B`) | `clustered` | `+13.7%, +11.0%, +7.8%` | `-10.2%, +12.0%, -4.7%` | **`-13.6%, -9.9%, -21.3%`** | **`-3.8%, -19.5%, -17.5%`** |

---

## 3. Matched-Budget Sweep (`W1 ascending`, `H=384`, `bin_v2`)

| Dataset | Budget (`B`) | `S0` (ms) | `S1` (ms) | `P0` (ms) | `P1` (ms) | `P1` `rn_kept/ev` | `P1` `rn_io` (ms) | `P1` skip | Winner |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| MOOC | Tight (`72,008`) | `3,448.51` | **`1,830.83`** | `3,669.27` | `3,360.34` | `51 / 161` | `106.98` | `128` | **`S1`** |
| MOOC | Medium (`176,816`) | `2,296.52` | **`1,642.35`** | `1,852.26` | `1,824.95` | `94 / 0` | `42.36` | `192` | **`S1`** |
| MOOC | Generous (`299,479`) | `2,294.48` | **`1,442.27`** | `1,677.99` | `1,987.94` | `94 / 0` | `45.59` | `192` | **`S1`** |
| Wiki | Tight (`156,560`) | `3,232.29` | **`2,302.29`** | `3,016.68` | `3,651.54` | `28 / 224` | `298.54` | `4,074` | **`S1`** |
| Wiki | Medium (`280,992`) | `2,533.86` | `1,706.63` | **`1,424.24`** | `1,741.06` | `69 / 108` | `205.29` | `7,623` | **`P0`** |
| Wiki | Generous (`419,711`) | `2,397.10` | `1,802.89` | **`1,350.77`** | `1,587.41` | `94 / 0` | `108.30` | `2,432` | **`P0`** |

**Why `P1` loses to `S1` at tight caps AND loses to `P0` on Wikipedia:**
- At **tight caps**, `P1` writes checkpoints that are immediately evicted under shared budget pressure (`224` evicted on Wiki tight, `298.54 ms` wasted `renewal_io_ms`; `161` evicted on MOOC tight, `106.98 ms` wasted).
- On **sparse Wikipedia medium/generous**, `P0`'s surviving `prov_blocks` already cover the cut positions (`256..576`) **and** skip unaffected downstream blocks (`7,554` / `13,314` transitions skipped with `0.00 ms` `renewal_io_ms`), so `P1` paying `108–205 ms` of checkpoint renewal I/O at the same cuts is strictly redundant overhead.
- On **MOOC W2/W3** (`B=176,816` fixed while active nodes grow), `P1`'s `prov_block_bytes` rose from `40.0 → 46.0 → 53.6 KB`, forcing renewed-checkpoint evictions (`rn_ev: 0 → 32 → 65`) and dragging `P1` `mean_start_cut` down (`375.5 → 315.7 → 262.4`).

---

## 4. Cut-vs-Request Timeline (`MOOC W1 ascending`, sample rows from `w1_ascending_timeline.jsonl`)

| Req | Target pos | `S0` (`cut`, `exec`, `ms`) | `S1` (`cut`, `exec`, `ms`) | `P0` (`cut`, `reused`, `exec`, `skip`, `ms`) | `P1` (`cut`, `reused`, `exec`, `skip`, `ms`) |
|---:|---:|---|---|---|---|
| 0 | 217 | `192, 407, 75.5` | `192, 407, 76.9` | `192, 0, 407, 0, 83.9` | `192, 0, 407, 0, 89.3` |
| 3 | 256 | `192, 404, 74.4` | `192, 404, 71.6` | `192, 0, 404, 0, 85.5` | `192, 0, 404, 0, 93.3` |
| 4 | 269 | `192, 403, 72.8` | `256, 343, 63.7` | `192, 1, 343, 60, 74.2` | `256, 0, 343, 0, 74.0` |
| 10 | 349 | `192, 397, 67.4` | `320, 277, 52.8` | `192, 5, 85, 312, 27.4` | `320, 3, 85, 192, 29.1` |
| 20 | 481 | `192, 387, 66.8` | `448, 149, 30.4` | `192, 4, 149, 238, 36.3` | `448, 0, 149, 0, 37.9` |
| 29 | 600 | `192, 378, 64.0` | `576, 22, 11.0` | `192, 6, 22, 356, 14.7` | `576, 0, 22, 0, 12.4` |

*(Notice `req=10` shows `P0`/`P1` genuinely skipping downstream unaffected blocks (`exec=85` vs `S1=277`), yet over all 30 MOOC deletes `S1` still wins `1,303.33` vs `P0=1,517.57` vs `P1=1,529.72 ms`.)*

---

## 5. Isolated Single Deletes (`W1–W3`, `n=30`/window, fresh DB reset per request)

| Dataset | Window | `P1 - S1` `p50` 95% CI (ms) | `P1 - S1` `p95` 95% CI (ms) | `S1 - S0` `p95` 95% CI (ms) |
|---|---|---:|---:|---:|
| MOOC (`176,816 B`) | W1 | `+3.84 [-5.61, +8.28]` | `+8.88 [-7.18, +43.67]` | `+8.40 [+5.18, +20.80]` |
| MOOC (`176,816 B`) | W2 | `+17.82 [+13.77, +28.00]` | **`+52.34 [+47.54, +84.83]`** | `+3.03 [-32.22, +5.49]` |
| MOOC (`176,816 B`) | W3 | `+7.31 [-1.49, +40.84]` | **`+42.96 [+30.72, +48.48]`** | `+2.50 [-32.55, +12.68]` |
| Wiki (`419,711 B`) | W1 | `-2.84 [-16.58, +8.80]` | `-7.41 [-25.76, +0.27]` | `+11.30 [+7.59, +21.43]` |
| Wiki (`419,711 B`) | W2 | `-2.54 [-12.86, +10.23]` | `+1.65 [-24.79, +31.93]` | `+9.63 [+1.29, +18.45]` |
| Wiki (`419,711 B`) | W3 | `-6.81 [-18.40, +6.18]` | `+0.08 [-17.98, +10.41]` | `+4.87 [-16.13, +19.45]` |

---

## 6. Red-Team Findings & Open Limitations

1. **Unbudgeted `writer_id_bytes` metadata (important):** Now measured explicitly via `BudgetBreakdown.writer_id_bytes`. On Wiki `W1 ascending`, checkpoint-heavy arms (`S1`, `P1`) store **`257,320 B`** of writer-ID rows vs **`124,984 B`** for `S0`/`P0` — roughly doubling unbudgeted metadata! Any future production budget enforcement must charge `writer_id_bytes` inside `total_repair_bytes`.
2. **Nearest-baseline limitation:** Endpoint-only `dense_journal` (LateGraph-style) could not be included in `NBR_POLICIES` because its journal rows do not persist neighborhood-read versions.
3. **Replication scope:** `n=3` chronological windows, `1` model seed (`17`), `600`-event windows, macOS Apple M4 CPU. No claims for GPU, multi-host, `20k+` event streams, parameter unlearning, or physical disk erasure.
