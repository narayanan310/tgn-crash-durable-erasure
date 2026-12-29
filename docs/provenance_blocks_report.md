# Crash-Durable Event Erasure with Budgeted Provenance — Convergence Report

**Target repository:** `narayanan310/tgn-crash-durable-erasure` (baseline `49e80540c2eb6df7c3e3c3d2ebd676d09350d492`)  
**Reference repository (attributed, no code copied):** `divyansh-rawat241/Provenance-Guided-Counterfactual-Replay-for-Event-Level-Unlearning` (PGCR, `24e02dd7f2d08bef9c6631275ca42a0950837de6`)  
**Environment:** macOS Apple M4 (16 GB RAM), Python `3.12.12`, PyTorch `2.12.0`, NumPy `2.4.6`, SQLite `3.51.1`, `pytest 9.1.1`.

---

## 1. Scope & Non-Goals

All claims apply strictly to **single-host, serialized, frozen-parameter post-deployment serving state** under SQLite `WAL` + `synchronous=FULL` process-crash semantics. Parameter-level unlearning, full retraining equivalence, physical SSD/page erasure, differential privacy, multi-host replication, GPU execution, and regulatory compliance remain outside scope.

Existing endpoint-only kernels (`ToyKernel`, `FrozenTGNKernel`, `ProperFrozenTGNKernel`), policies (`DURABLE_POLICIES`), defaults, and `ConcurrentErasureService` remain unchanged; `ConcurrentErasureService` explicitly rejects `NBR_POLICIES` (`suffix_replay`, `provenance_blocks`, `provenance_blocks_noreuse`) until concurrent publication is implemented in a separate milestone.

---

## 2. Architecture Mapping (Target APIs ← PGCR Concepts)

| Concept | PGCR Reference (`24e02dd`) | Converged DP Implementation |
|---|---|---|
| Stable write identity | `2*i` / `2*i+1`, initial `-(w+1)` | `WriterId = (position, 0|1)`, initial `(-1, node_id)` (`src/erasure/nbr_kernel.py`) |
| Neighborhood-dependent update | `NeighborAttnTGNN` (warm-up neighbors) | `NbrToyKernel` & `NbrTGNModule`/`FrozenNbrTGNKernel` reading strictly-before-`p` top-`k` prior retained neighbors inside the message/GRU update itself |
| Execution provenance trace | `msg_read_vid`, `upd_read_vid`, `extra_read_vid` | `EventTrace` with event identity, `feature_sha256`, `read_cut`, ordered `QueryRecord`s (incl. empty `()`), `ExternalRead`s, and `WrittenNode`s |
| Forward dependency reuse | In-memory BFS cone + version-indexed lookup | Fixed `L`-position evictable `BlockRecord` (`L=64` default) with SHA-256 checksum, `external_inputs`, `queries`, and `output_patch` (`src/erasure/provenance_blocks.py`) |
| Durable purging & hard budget `B` | None (in-memory, deleted values retained) | Single atomic SQLite transaction updating `prov_blocks`, `prov_writer_ids`, `prov_manifest_writer_ids`, manifests, tombstones, and receipt under `enforce_prov_budget()` (`src/erasure/store.py`, `src/erasure/service.py`) |
| Suffix checkpoint baseline | In-memory suffix replay | Durable checkpoint-only `suffix_replay` policy sharing the exact same kernel & oracle |
| Independent oracle | Tolerance `1e-4` / `1e-6` | Zero-store/service-import `src/erasure/nbr_oracle.py` checking bitwise `0.0` equality across memories, timestamps, **writer IDs**, neighbors, and probes |

---

## 3. Soundness Induction Argument

1. **Base case:** Repair starts at `start_cut`, the newest trusted clean checkpoint `<= min(earliest_new_delete - 1, head)` with saved `prov_manifest_writer_ids`, or the clean anchor. The candidate `(memories, timestamps, writer_ids, surviving_prefix)` entering the first block is exact.
2. **Inductive step:** For block `b` with fixed span `[lo, hi]`, a complete stored record `R` is reused **only** when:
   - `R` decodes cleanly, passes SHA-256 integrity check, and has `format_version == 1`.
   - `R` is complete, non-partial (`start_cut < lo` and `head >= hi`), and matches `(kernel_id, feature_dim, top_k, query_edge_type)`.
   - `R.epoch == incoming_epoch` (stale/obsolete-epoch records are never trusted).
   - `R.events_sig` equals the exact ordered surviving events in `[lo, hi]`.
   - Every `(node_id, writer_id, memory_bytes, ts)` in `R.external_inputs` matches the candidate state entering `b`.
   - Every recorded selector `(event_pos, node_id, k, edge_type)` reissued against the exact candidate surviving event prefix strictly before `event_pos` yields the identical `ordered_nbr_event_ids` (including empty `()`).
   If all hold, deterministic local execution inside `b` reads identical values and produces identical writes, so applying `R.output_patch` is exact. Otherwise `b` is replayed chronologically from the verified candidate prefix (emitting a replacement record only if budget allows).
3. **Termination & crash safety:** Inducting over blocks reaches the exact counterfactual state at `W`. One atomic SQLite transaction publishes the new event view, epoch, manifests, `prov_writer_ids`, promoted/new blocks, retired obsolete blocks (`DELETE FROM prov_blocks WHERE epoch != ?`), and receipt. A pre-commit `SIGKILL` leaves the old valid generation; a post-commit `SIGKILL` recovers the new valid generation and returns the saved receipt on retry.

---

## 4. Acceptance Evidence

| Check | Command | Verified Result |
|---|---|---|
| Stage 1–4 acceptance suite (`13` tests: indirect input, `k=1` selection refill, 5-field oracle falsification, mixed block hit/miss, corrupt/obsolete bypass, `frac=0.0` replay, `BudgetInfeasibleError`, incompatible rejections, 48-step cumulative fuzz × 3 policies, barrier `SIGKILL` `rc=-9`, trained `FrozenNbrTGNKernel`) | `PYTHONPATH=src:. python3 -m pytest tests/test_provenance_blocks.py -v` | **`13 passed in 2.74s`** |
| End-to-end demo (`run/agy_out/provenance_blocks/demo_output.json`) | `PYTHONPATH=src:. python3 -m experiments.provenance_blocks_study` | Block `2` replayed, block `3` reused (`8` transitions skipped vs `0` in `noreuse`), evicted `1` block, post-commit `SIGKILL` (`rc=-9`), recovered `epoch=2`, `retry_replayed_receipt=true`, bitwise exact match |
| Original archive integrity | `shasum -a 256 -c run/agy_out/original_sha256.txt` | **`12/12 OK`** |
| Phase 11 archive integrity | `shasum -a 256 -c run/agy_out/phase11_remediation/sha256.txt` | **`29/29 OK`** |

---

## 5. Matched Study: `FrozenNbrTGNKernel` on Wikipedia & MOOC (`run/agy_out/provenance_blocks/`)

- **Setup:** `1,200` chronological events per dataset (`train=480`, `val=120`, `post=600` strictly after training), `H=384`, `L=64`, `checkpoint_interval=64`, `top_k=3`, `memory_dim=8`, `3` epochs (`val_ap`: Wikipedia `0.8054`, MOOC `0.6446`), `30` paired deletions/cell, **randomized policy order**, `0` oracle mismatches across all spot checks, `0` budget violations, peak RSS `311.1 MB`.
- **Excluded baseline note:** Existing endpoint-only `dense_journal` (LateGraph-style) is excluded from the main arms because its record format does not store neighborhood-read versions.
- **Figure:** `run/agy_out/provenance_blocks/p95_vs_budget.png`

| Dataset | Budget | Policy | `p50` (ms) | `p95` (ms) | Repair B (mean) | Prov B (mean) | Blk reused | Skip trans | Val (ms) | Trace (ms) | Restart (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wikipedia | Tight (`156 KB`) | `suffix_replay` | **40.28** | **64.87** | 106,979 | 0 | 0.00 | 0.0 | 0.00 | 0.00 | 1.08 |
| Wikipedia | Tight (`156 KB`) | `provenance_blocks` | 81.15 | 114.71 | 100,214 | 56,269 | 1.30 | 83.2 | 0.31 | 52.29 | 1.00 |
| Wikipedia | Tight (`156 KB`) | `noreuse` | 106.17 | 110.15 | 100,214 | 56,269 | 0.00 | 0.0 | 0.00 | 61.19 | 1.01 |
| Wikipedia | Medium (`281 KB`) | `suffix_replay` | 44.48 | **65.95** | 106,979 | 0 | 0.00 | 0.0 | 0.00 | 0.00 | 1.09 |
| Wikipedia | Medium (`281 KB`) | `provenance_blocks` | **38.05** | 72.52 | 151,536 | 79,069 | **1.67** | **106.7** | 0.40 | 20.55 | 1.10 |
| Wikipedia | Medium (`281 KB`) | `noreuse` | 46.23 | 110.49 | 151,536 | 79,069 | 0.00 | 0.0 | 0.00 | 35.29 | 1.04 |
| Wikipedia | Generous (`420 KB`) | `suffix_replay` | 39.62 | 65.72 | 106,979 | 0 | 0.00 | 0.0 | 0.00 | 0.00 | 1.50 |
| Wikipedia | Generous (`420 KB`) | `provenance_blocks` | **38.27** | **61.17** | 183,063 | 76,084 | **1.53** | **98.1** | 0.39 | 17.73 | 1.33 |
| Wikipedia | Generous (`420 KB`) | `noreuse` | 59.67 | 81.71 | 183,063 | 76,084 | 0.00 | 0.0 | 0.00 | 33.43 | 1.18 |
| MOOC | Tight (`72 KB`) | `suffix_replay` | **38.09** | **70.14** | 47,849 | 0 | 0.00 | 0.0 | 0.00 | 0.00 | 0.93 |
| MOOC | Tight (`72 KB`) | `provenance_blocks` | 113.93 | 131.12 | 51,729 | 33,774 | 0.00 | 0.0 | 0.11 | 68.89 | 0.91 |
| MOOC | Tight (`72 KB`) | `noreuse` | 113.48 | 117.97 | 51,729 | 33,774 | 0.00 | 0.0 | 0.00 | 66.46 | 0.95 |
| MOOC | Medium (`177 KB`) | `suffix_replay` | **40.07** | **66.72** | 47,849 | 0 | 0.00 | 0.0 | 0.00 | 0.00 | 0.84 |
| MOOC | Medium (`177 KB`) | `provenance_blocks` | 50.17 | 82.73 | 108,012 | 60,162 | 0.00 | 0.0 | 0.16 | 35.70 | 0.87 |
| MOOC | Medium (`177 KB`) | `noreuse` | 49.57 | 95.46 | 108,012 | 60,162 | 0.00 | 0.0 | 0.00 | 36.60 | 1.05 |
| MOOC | Generous (`299 KB`) | `suffix_replay` | **38.26** | **65.73** | 47,849 | 0 | 0.00 | 0.0 | 0.00 | 0.00 | 0.96 |
| MOOC | Generous (`299 KB`) | `provenance_blocks` | 57.61 | 83.74 | 110,411 | 62,562 | 0.00 | 0.0 | 0.19 | 35.98 | 0.89 |
| MOOC | Generous (`299 KB`) | `noreuse` | 52.11 | 81.74 | 110,411 | 62,562 | 0.00 | 0.0 | 0.00 | 33.83 | 0.88 |

---

## 6. Key Findings & Next Optimizations

1. **Block reuse pays off only when budget leaves checkpoint density intact AND the graph is sparse:** At Wikipedia generous (`420 KB`), `provenance_blocks` skips `98.1 / 240.6` (`40.8%`) transitions and beats `suffix_replay` on both `p50` (`38.27` vs `39.62 ms`) and `p95` (`61.17` vs `65.72 ms`).
2. **Tight budgets punish provenance allocation:** On Wikipedia tight (`156 KB`) and MOOC tight (`72 KB`), reserving `prov_blocks` steals budget from checkpoints, increasing replayed blocks (`4.4 → 7.5`) and latency (`~2–3×` slower than `suffix_replay`).
3. **Dense MOOC achieves `0.0` reusable blocks at `L=64`:** Every 64-event block contains at least one upstream change, so `provenance_blocks` pays pure tracing overhead (`35.7–68.9 ms`) for zero skipped work.
4. **Profiling pinpoints the real bottleneck:** Selector validation costs only **`0.11–0.40 ms`**, whereas **JSON/base64 trace recording** (`tracing_ms`: `17.7–68.9 ms`) dominates! Switching `BlockRecord` to compact binary encoding, skipping trace emission when a dataset's hit rate is near zero, and adding a reverse selected-event index are the clearest next optimizations before scaling to `lastfm`, multi-seed (`5` seeds), and `20k`-event windows.

---

## 7. Reproduction Commands

```bash
PYTHONPATH=src:. python3 -m pytest tests/test_provenance_blocks.py -v
PYTHONPATH=src:. python3 -m experiments.provenance_blocks_study
```
