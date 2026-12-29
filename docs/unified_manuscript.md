# Checkpoint Renewal and Budgeted Provenance for Repeatedly Erased Temporal Graph Networks

**Authors:** Narayanan Subramanian and Divyansh Rawat  
**Target implementation:** `narayanan310/tgn-crash-durable-erasure` (`HEAD 49e80540c2eb6df7c3e3c3d2ebd676d09350d492` + local uncommitted convergence patch)  
**Provenance reference (attributed, no code copied):** `divyansh-rawat241/Provenance-Guided-Counterfactual-Replay-for-Event-Level-Unlearning` (`24e02dd7f2d08bef9c6631275ca42a0950837de6`)  
**Environment:** macOS Apple M4 (16 GB RAM), Python `3.12.12`, PyTorch `2.12.0`, NumPy `2.4.6`, SQLite `3.51.1` (`WAL`, `synchronous=FULL`, `foreign_keys=ON`).

---

## Abstract

When a deployed Temporal Graph Network (TGN) acknowledges historical event erasure and subsequently crashes, restoring a pre-repair checkpoint resurrects the deleted interaction. Prior work leaves open how two storage-backed repair mechanisms compete under a single durable byte budget once successive deletions invalidate checkpoints: periodic *checkpoint renewal* during repair versus evictable *dependency-block provenance*. Using a unified, crash-safe SQLite implementation with enforced **logical** metadata accounting—including per-node and per-manifest writer-ID tables (`writer_id_bytes`)—we execute a four-arm causal study (`S0` starved suffix replay, `S1` suffix replay with deletion-time checkpoint renewal, `P0` budgeted provenance without renewal, `P1` both) across disjoint chronological windows of MOOC and Wikipedia (`5,520` raw request rows across `53` cells, `0` oracle mismatches, `0` budget violations), plus a second-seed replication (`seed=29`) scoped specifically to Wikipedia `S1` versus `P1` at `B=419,711` logical repair bytes. Closing the budget gap exposes two decisive effects. First, enabling checkpoint renewal (`S0 → S1`) reverses an earlier MOOC provenance advantage: `S1` cuts MOOC ascending latency by `36.5–49.9%` over `S0` and beats both `P0` and `P1` on all `12/12` cumulative cells (`+52.3%` to `+128.9%` slower for `P1`, `seed=17`, `W1–W3`). Second, on sparse Wikipedia (`seed=17`, `W1–W3`), provenance without redundant renewal (`P0`) wins across `280,992`, `419,711`, and `640,000` logical repair bytes (`11/12` cumulative cells at `B=419,711`, beating `S1` by up to `27.8%` and `P1` by `14.8–35.1%`), whereas combining both mechanisms (`P1`) triggers eviction churn once `writer_id_bytes` are charged—losing to `S1` on randomized and clustered schedules across *both* model seeds (`+11.8%` to `+38.8%`) and outperforming `S1` only at `B=640,000` logical repair bytes (`seed=17`, `W1` ascending), where eviction churn hits zero (`1,289` vs `1,487 ms`).

---

## 1. Project Progression and Scope

This paper unifies two independent lines of work into a single crash-durable system and controlled experiment: **PGCR** contributed version-level dependency tracking—stable per-node write identities, explicit read phases, and neighborhood-dependent counterfactual reuse in memory—while **DP** contributed crash-durable event erasure backed by atomic SQLite transactions, rolling clean anchors, idempotent deletion receipts, hard storage budgets, and process-kill verification; the **merged study** puts both mechanisms inside one serialized service with a neighborhood-dependent frozen TGN kernel (`FrozenNbrTGNKernel`) and tests how deletion-time checkpoint renewal and evictable provenance blocks compete under the same strictly enforced repair-byte budget.

**Explicit scope & non-goals.** Every correctness guarantee applies strictly to:
1. **Frozen post-deployment serving state** (node memories, last timestamps, writer IDs, ordered top-`k` retained neighbors, and fixed probe scores) under deterministic single-threaded CPU execution;
2. **The declared logical repair-storage budget `B`** (`service_state + fragments + manifests + receipts + journal + journal_index + prov_blocks + writer_id_bytes`); and
3. **Single-host process-crash recovery** on the same persistent SQLite store (`WAL`, `synchronous=FULL`, `foreign_keys=ON`).

Parameter-level unlearning, retraining equivalence, physical SSD/disk-page erasure, whole-store rollback, differential privacy, multi-host replication, GPU execution, concurrent serving for `NBR_POLICIES`, and regulatory compliance claims are explicitly outside scope.

---

## 2. System Architecture & Enforced Storage Accounting

### 2.1 Neighborhood-Dependent Kernel and Block Provenance
`FrozenNbrTGNKernel` (`src/erasure/nbr_kernel.py`, `memory_dim=8`, `top_k=3`, `proj_feat_dim=min(8, raw_feature_dim)`, `epochs=3`, trained strictly on `[0..600)`) reads strictly-prior top-`k` retained neighbors inside the message/GRU update itself, making temporal neighborhood dependencies explicit. Each node carries a deterministic `WriterId = (position, 0|1)` (initial `(-1, node_id)`). Post-deployment events are grouped into fixed `L=64`-position blocks (`block_span(bid, 64) = (64*bid+1, 64*(bid+1))`). Each complete `BlockRecord` (`PGB2`/`bin_v2` compact binary codec with `json_v1` kept readable) stores: exact surviving `events_sig` (with feature SHA-256), `external_inputs` `(node_id, writer_id, memory_bytes, timestamp)`, every recorded selector query `(event_pos, node_id, k, edge_type, ordered_nbr_event_ids)` (including empty `()`), end-of-block `output_patch`, epoch tag, and SHA-256 checksum trailer.

A stored block `R` is reused **only** if all conditions hold: clean decode + SHA-256 check, complete non-partial span, matching `(kernel_id, feature_dim, top_k, query_edge_type)`, `R.epoch == incoming_epoch`, exact `events_sig` match, exact `external_inputs` match, and exact replay of every recorded selector query against the candidate surviving event prefix (`src/erasure/provenance_blocks.py:593-678`). On hit, `R.output_patch` replaces neural execution (`transitions_skipped += len(span_events)`) and `R` is re-stamped to `new_epoch`; any unpromoted block is purged via `DELETE FROM prov_blocks WHERE epoch != ?`.

### 2.2 Opt-In Checkpoint Renewal Contract (`checkpoint_refresh`)
Previously, checkpoints (`kind="checkpoint"`) were written **only** during `append()` (`src/erasure/service.py:540-555`), while `delete()` permanently retired all non-anchor manifests with `cut >= earliest_pos` (`src/erasure/service.py:1056-1063`). An ascending delete at `pos=217` wiped out checkpoints `256..576`, starving `suffix_replay` (`S0`) at `start_cut=192`.

We add an opt-in, default-off `checkpoint_refresh: bool = False` flag (`src/erasure/types.py`, preserving legacy `config_hash()` when `False`):
- During repair in `plan_nbr_block_repair`, after block `bid` completes (via validated reuse or replay), if `not is_partial`, `hi > start_cut`, `hi < head_position`, and `hi % checkpoint_interval == 0`, the exact candidate `(memories, timestamps, writer_ids)` snapshot at `hi` is staged.
- **Shared interior-cut invariant:** A reused block never synthesizes an interior cut `lo <= c < hi`. When `checkpoint_interval` does not align with `L`, unaligned interior cuts are omitted under one shared rule across `S1` and `P1` and logged in `unaligned_cuts_omitted`.
- **Atomic publication:** Staged checkpoints, `prov_manifest_writer_ids`, updated `prov_blocks`, tombstones, retired manifests, `new_epoch`, and the deletion receipt all commit inside one SQLite write transaction. Snapshot serialization, writer-ID writes, eviction, and commit are timed synchronously inside the deleting request.

### 2.3 Closing the `writer_id_bytes` Budget Gap
Pass 1 of our audit uncovered that `measure_budget()` and `enforce_prov_budget()` omitted `prov_writer_ids`, `prov_anchor_writer_ids`, and `prov_manifest_writer_ids` from `total_repair_bytes`. Because each checkpoint saves a `num_nodes`-row `prov_manifest_writer_ids` table (`24 B/row` logical estimate, adding `8.4 KB` per checkpoint on MOOC `N=350` and `22.1 KB` on Wikipedia `N=919`—`60.0%` of the raw `40 B/node` float32[8]+float64[1] memory+timestamp payload, excluding shard headers), ignoring writer IDs severely undercharged checkpoint-heavy arms (`S1`, `P1`).

**Fix enforced in code (`src/erasure/types.py`, `src/erasure/store.py`):**
- Declared `WRITER_ID_ROW_BYTES = 16` (`(node_id, writer_pos, writer_slot)`) and `MANIFEST_WRITER_ID_ROW_BYTES = 24` (`(manifest_id, node_id, writer_pos, writer_slot)`), consistent with existing `MANIFEST_ENTRY_FIXED_BYTES = 16` and `JOURNAL_INDEX_ENTRY_BYTES = 16`.
- Added `writer_id_bytes` directly into `measure_budget().total_repair_bytes` (covering all three tables: `prov_writer_ids`, `prov_anchor_writer_ids`, and `prov_manifest_writer_ids`). Legacy endpoint-only policies have `0` rows in these tables and are unaffected.
- Added mandatory writer-ID rows (`prov_writer_ids`, `prov_anchor_writer_ids`, and anchor's `prov_manifest_writer_ids`) into `mandatory_b` in `enforce_prov_budget()`. Because `PRAGMA foreign_keys = ON` is verified on connection open (`src/erasure/store.py:372-384`) and `prov_manifest_writer_ids` uses `ON DELETE CASCADE`, evicting an optional manifest immediately reclaims both its snapshot bytes and its writer-ID bytes.
- Verified via boundary regression `test_writer_id_bytes_enforced_boundary_changes_optional_fit` (`tests/test_checkpoint_renewal.py`): setting `B` strictly between `legacy_total` and `legacy_total + writer_id_bytes` forces eviction of optional checkpoint(s), leaves `0` orphaned writer-ID rows, satisfies `total_repair_bytes <= B`, and matches the independent oracle bitwise.

---

## 3. Experimental Design

- **Four causal arms** (all routed through the same `FrozenNbrTGNKernel`, `bin_v2` codec, `WAL` + `synchronous=FULL` store, and independent oracle `src/erasure/nbr_oracle.py`):
  - **`S0`**: `suffix_replay`, `checkpoint_refresh=False`, `prov_frac=0.0` (existing baseline, no renewal).
  - **`S1`**: `suffix_replay`, `checkpoint_refresh=True`, `prov_frac=0.0` (fair checkpoint-only baseline with renewal).
  - **`P0`**: `provenance_blocks`, `checkpoint_refresh=False`, `prov_frac=0.6` (evictable provenance, no renewal).
  - **`P1`**: `provenance_blocks`, `checkpoint_refresh=True`, `prov_frac=0.6` (both mechanisms).
  - **`P1_noreuse`**: `provenance_blocks_noreuse`, `checkpoint_refresh=True`, `prov_frac=0.6` (ablation on W1 ascending disabling patch reuse while retaining trace/renewal overhead).
- **Datasets & splits:** Frozen models trained strictly on `[0..600)` (`mooc_s17 val_ap=0.6446`, `wiki_s17 val_ap=0.8054`, `wiki_s29 val_ap=0.8753`). Three disjoint held-out chronological windows strictly after pilot `[600..1200)`: `W1=[1200..1800)`, `W2=[1800..2400)`, `W3=[2400..3000)`. Pre-warm events `[0..lo)` are indexed `<= 0`; active post-deployment events `[lo..hi)` are indexed `1..600`.
- **Schedules & caps:** `H=384`, `L=64`, `checkpoint_interval=64`, `shard_size=32`, `top_k=3`. Four cumulative schedules (`ascending`, `descending`, `randomized`, `clustered`, `30` sequential deletes each, identical DB restored per arm, counterbalanced order across W1–W3), isolated single deletes (`30`/window, fresh DB copy/request), and W1 ascending budget sweeps (`MOOC: 72K/177K/299K/330K`, `Wiki: 157K/281K/420K/640K`).
- **Second-seed replication:** Only the primary Wikipedia `S1 vs P1` comparison at `B=419,711` logical repair bytes (`W1–W3`) was repeated with `seed=29` (`val_ap=0.8753`), holding windows, schedules, timing boundaries, and durability fixed. `S0`, `P0`, MOOC, and the W1 budget sweep were run on `seed=17` only.
- **Note on prior-art baseline:** Endpoint-only `dense_journal` (LateGraph-style) does not persist neighborhood-read versions and cannot safely run on `FrozenNbrTGNKernel` without format redesign; this remains a disclosed limitation.

---

## 4. Results (Lead: Four-Arm Enforced-Budget Comparison)

All numbers below are generated directly from `5,520` verified raw rows (`53` cells, `0` duplicate keys, `0` unpaired cells) in `run/agy_out/unified_manuscript/unified_raw_rows.jsonl` via `experiments/build_unified_artifacts.py` (`0` budget violations, `0` oracle mismatches; note that `iso` rows omit per-component `unique_fragment_bytes`/`manifest_bytes` while retaining `total_repair_bytes`, `prov_block_bytes`, and `writer_id_bytes` on all `5,520` rows). All caps `B` denote **logical repair bytes**.

![Main four-arm enforced-budget comparison, W1 budget sweep, and two-seed Wikipedia replication](../run/agy_out/unified_manuscript/fig_main_four_arm.png)

### 4.1 Cumulative Four-Arm Comparison (`W1–W3`, Seed 17, Enforced Budget)

| Dataset (`Cap B`) | Schedule | `S0` mean (W1/W2/W3) ms | `S1` mean (W1/W2/W3) ms | `P0` mean (W1/W2/W3) ms | `P1` mean (W1/W2/W3) ms | `S1 vs S0` (%) | `P1 vs S1` (%) | `P0 vs P1` (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MOOC (`176,816`) | ascending | 2584 (1995/2842/2916) | **1457** (1268/1423/1682) | 2668 (2542/2721/2742) | 2487 (2426/2473/2561) | `[-36.5, -49.9, -42.3]` | `[+91.4, +73.8, +52.3]` | `[+4.7, +10.1, +7.1]` |
| MOOC (`176,816`) | descending | **1369** (1184/1348/1575) | 1430 (1244/1421/1626) | 2228 (1981/2323/2380) | 2360 (2178/2395/2507) | `[+5.0, +5.4, +3.2]` | `[+75.1, +68.5, +54.2]` | `[-9.0, -3.0, -5.1]` |
| MOOC (`176,816`) | randomized | 2355 (1885/2491/2689) | **1452** (1257/1422/1677) | 2632 (2527/2525/2843) | 2584 (2424/2562/2767) | `[-33.3, -42.9, -37.6]` | `[+92.9, +80.1, +64.9]` | `[+4.2, -1.4, +2.8]` |
| MOOC (`176,816`) | clustered | **1180** (1129/1129/1283) | 1281 (1171/1264/1407) | 2509 (2409/2439/2679) | 2725 (2681/2658/2837) | `[+3.8, +11.9, +9.6]` | `[+128.9, +110.3, +101.7]` | `[-10.2, -8.2, -5.6]` |
| Wikipedia (`419,711`) | ascending | 2682 (2139/2850/3059) | 1641 (1460/1609/1855) | **1343** (1239/1328/1461) | 1589 (1461/1591/1714) | `[-31.7, -43.5, -39.4]` | `[+0.1, -1.1, -7.6]` | `[-15.2, -16.5, -14.8]` |
| Wikipedia (`419,711`) | descending | 1517 (1277/1434/1841) | 1693 (1520/1729/1830) | **1290** (1259/1289/1322) | 1564 (1482/1565/1645) | `[+19.0, +20.6, -0.6]` | `[-2.5, -9.5, -10.1]` | `[-15.0, -17.6, -19.7]` |
| Wikipedia (`419,711`) | randomized | 2380 (1853/2611/2676) | 1662 (1487/1642/1857) | **1398** (1456/1367/1370) | 1997 (1810/2104/2076) | `[-19.7, -37.1, -30.6]` | `[+21.7, +28.2, +11.8]` | `[-19.6, -35.1, -34.0]` |
| Wikipedia (`419,711`) | clustered | **1346** (1293/1398/1346) | 1462 (1464/1430/1493) | 1369 (1198/1467/1441) | 1823 (1637/1975/1856) | `[+13.2, +2.3, +11.0]` | `[+11.8, +38.1, +24.3]` | `[-26.8, -25.7, -22.4]` |

**Key findings from Table 1:**
1. **Renewal reverses the earlier MOOC result completely.** On MOOC ascending and randomized, `S0 → S1` slashes latency by `33.3–49.9%`. Against fair `S1`, both `P0` and `P1` lose on all `12/12` MOOC cumulative cells (`P1` is `+52.3%` to `+128.9%` slower). Earlier claims that provenance beat suffix replay on sequential MOOC were an artifact of structural checkpoint starvation in `S0`.
2. **On sparse Wikipedia (`seed=17`, `W1–W3`), `P0`—not `P1`—wins.** At `B=419,711` logical repair bytes, `P0` wins `11/12` cumulative cells against `S1` (losing only slightly on `W2` clustered: `1,467` vs `1,430 ms`) and beats `P1` on **`12/12`** cells (`-14.8%` to `-35.1%`). These `P0` results are scoped strictly to `seed=17` and windows `W1–W3`.
3. **Storing both (`P1`) creates eviction churn and writer-ID overhead.** Charging `writer_id_bytes` causes `P1` to lose to `S1` on all Wikipedia `randomized` (`+11.8%` to `+28.2%`) and `clustered` (`+11.8%` to `+38.1%`) cells at `B=419,711`.

### 4.2 Mechanism: `P1_noreuse` Ablation, Budget Sweep, and Byte Breakdown

![MOOC W1 ascending start_cut timeline and Wikipedia W1 ascending repair-byte stack](../run/agy_out/unified_manuscript/fig_timeline_and_bytes.png)

**`W1` ascending `P1_noreuse` ablation (Seed 17, enforced budget):**

| Dataset (`B`) | Arm | Total ms | `p95` ms | Mean `start_cut` | Exec | Skip | `rn_kept/ev` | Mean Repair B | `prov` B | `writer_id` B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MOOC (`176,816`) | `S0` | 1994.92 | 72.90 | 192.0 | 11,775 | 0 | 0/0 | 72,063.0 | 0.0 | 36,400.0 |
| MOOC (`176,816`) | **`S1`** | **1267.55** | **69.75** | 375.5 | 6,653 | 0 | 94/0 | 173,055.0 | 0.0 | 86,800.0 |
| MOOC (`176,816`) | `P0` | 2541.54 | 124.77 | 0.0 | 12,221 | 5,314 | 0/0 | 130,684.8 | 75,021.8 | 28,000.0 |
| MOOC (`176,816`) | `P1` | 2426.32 | 123.52 | 123.7 | 10,877 | 3,117 | 51/161 | 149,753.0 | 59,994.0 | 44,800.0 |
| MOOC (`176,816`) | `P1_noreuse` | 2935.48 | 139.43 | 123.7 | 13,994 | 0 | 51/161 | 149,877.0 | 59,994.0 | 44,800.0 |
| Wiki (`419,711`) | `S0` | 2138.68 | 99.12 | 192.0 | 11,775 | 0 | 0/0 | 181,148.5 | 0.0 | 95,576.0 |
| Wiki (`419,711`) | `S1` | 1460.34 | 77.53 | 375.5 | 6,653 | 0 | 94/0 | 387,372.0 | 0.0 | 208,796.8 |
| Wiki (`419,711`) | **`P0`** | **1238.98** | **63.86** | 0.0 | **4,221** | **13,314** | 0/0 | 280,284.1 | 141,143.6 | **73,520.0** |
| Wiki (`419,711`) | `P1` | 1461.40 | 74.20 | 198.4 | 4,221 | 7,623 | 69/108 | 358,765.0 | 93,600.5 | 139,688.0 |
| Wiki (`419,711`) | `P1_noreuse` | 2817.02 | 164.47 | 198.4 | 11,844 | 0 | 69/108 | 358,889.0 | 93,600.5 | 139,688.0 |

Notice the dramatic contrast on Wikipedia: `P0` executes the *exact same* `4,221` transitions as `P1` while consuming **`107 KB` less repair storage than `S1`** (`280.3 KB` vs `387.4 KB`) and **`2.8×` fewer `writer_id_bytes`** (`73.5 KB` vs `208.8 KB`), finishing `221 ms` faster than `S1` and `222 ms` faster than `P1`. Disabling patch reuse (`P1_noreuse`) doubles `P1`'s latency (`1,461.4 → 2,817.0 ms`), isolating real skipped neural compute as the mechanism behind provenance's win.

**`W1` ascending enforced budget sweep (`H=384`, `bin_v2`):**

| Dataset | Tier (`B`) | `S0` ms | `S1` ms | `P0` ms | `P1` ms | `P1` skip | `P1` `rn_kept/ev` | Winner |
|---|---|---:|---:|---:|---:|---:|---:|---|
| MOOC | tight (`72,008`) | **2957.30** | 2968.12 | 3322.12 | 3439.43 | 182 | 0/270 | **`S0`** |
| MOOC | medium (`176,816`) | 1947.34 | **1249.27** | 2464.34 | 2329.98 | 3,117 | 51/161 | **`S1`** |
| MOOC | generous (`299,479`) | 1984.41 | **1295.32** | 1473.98 | 1520.98 | 192 | 94/0 | **`S1`** |
| MOOC | enforced_full (`330,000`) | 2064.37 | **1270.67** | 1492.24 | 1461.17 | 192 | 94/0 | **`S1`** |
| Wiki | tight (`156,560`) | **2724.05** | 3243.93 | 3285.91 | 3584.74 | 832 | 0/270 | **`S0`** |
| Wiki | medium (`280,992`) | 2737.28 | 2278.40 | **1839.42** | 2320.60 | 9,474 | 0/270 | **`P0`** |
| Wiki | generous (`419,711`) | 2009.40 | 1411.02 | **1249.04** | 1476.24 | 7,623 | 69/108 | **`P0`** |
| Wiki | enforced_full (`640,000`) | 2045.72 | 1486.82 | **1209.12** | 1288.74 | 2,432 | 94/0 | **`P0`** |

This sweep cleanly maps every operating regime:
- **Very tight caps (`MOOC 72K`, `Wiki 157K`):** **`S0` wins** — once `writer_id_bytes` are enforced, even `S1`'s renewed checkpoints immediately evict (`rn_ev=270` for `P1`), making deletion-time renewal net-negative.
- **Dense MOOC (`177K–330K`):** **`S1` wins decisively** at every feasible non-tight tier.
- **Sparse Wikipedia (`281K–640K`):** **`P0` wins decisively** at every non-tight tier; `P1` beats `S1` **only** at `enforced_full=640,000 B` where eviction churn hits zero (`rn_ev=0`: `1,288.74` vs `1,486.82 ms`).

**Measured physical SQLite storage (reported separately from logical repair budget `B`):** On Wikipedia `W1` (`B=419,711` logical repair bytes, after `1` delete at `pos=217`), physical files include the common event store, incidence table, model weights, B-tree pages, and free-list overhead:

| Arm | Logical repair B | Pre-checkpoint `.sqlite` / `-wal` / `-shm` (B) | Post-`TRUNCATE` `.sqlite` / `-wal` / `-shm` (B) |
|---|---:|---:|---:|
| `S0` | `178,727` (`wid=95,576`, `prov=0`) | `2,596,864` / `4,218,912` / `32,768` | `2,596,864` / `0` / `32,768` |
| `S1` | `419,111` (`wid=227,912`, `prov=0`) | `2,596,864` / `4,218,912` / `32,768` | `2,596,864` / `0` / `32,768` |
| `P0` | `281,213` (`wid=73,520`, `prov=144,494`) | `2,539,520` / `4,202,432` / `32,768` | `2,539,520` / `0` / `32,768` |
| `P1` | `407,237` (`wid=139,688`, `prov=144,494`) | `2,539,520` / `4,202,432` / `32,768` | `2,781,184` / `0` / `32,768` |

### 4.3 Two-Seed Replication of Primary Wikipedia `S1 vs P1` (`B=419,711` Logical Repair Bytes)

*Scope:* `seed=29` (`val_ap=0.8753`) repeats **only** Wikipedia `S1` versus `P1` at `B=419,711` logical repair bytes across `W1–W3`.

| Seed (`val_ap`) | Schedule | `S1` (W1/W2/W3) ms | `P1` (W1/W2/W3) ms | `(P1−S1)/S1` % | `P1` skip (W1/W2/W3) |
|---|---|---:|---:|---:|---:|
| `17` (`0.8054`) | ascending | 1460/1609/1855 | 1461/1591/1714 | `[+0.1, -1.1, -7.6]` | 7623/7751/9965 |
| `17` (`0.8054`) | descending | 1520/1729/1830 | 1482/1565/1645 | `[-2.5, -9.5, -10.1]` | 7232/7289/7350 |
| `17` (`0.8054`) | randomized | 1487/1642/1857 | 1810/2104/2076 | `[+21.7, +28.2, +11.8]` | 5375/4442/7887 |
| `17` (`0.8054`) | clustered | 1464/1430/1493 | 1637/1975/1856 | `[+11.8, +38.1, +24.3]` | 13632/12864/13568 |
| `29` (`0.8753`) | ascending | 1393/1630/1881 | 1589/1591/1774 | `[+14.1, -2.4, -5.6]` | 7623/7751/10093 |
| `29` (`0.8753`) | descending | 1470/1574/1821 | 1485/1558/1625 | `[+1.0, -1.0, -10.8]` | 7232/7289/7468 |
| `29` (`0.8753`) | randomized | 1532/1616/1980 | 1798/2043/2323 | `[+17.3, +26.5, +17.3]` | 5375/4442/8010 |
| `29` (`0.8753`) | clustered | 1339/1373/1611 | 1856/1906/1881 | `[+38.6, +38.8, +16.8]` | 13632/12864/13568 |

Both seeds reproduce the **exact same pattern** (even with different `val_ap`: `0.8054` vs `0.8753`): once `writer_id_bytes` are enforced at `B=419,711` logical repair bytes, `P1` does **not** hold a robust advantage over `S1`—it matches/edges `S1` on most `ascending`/`descending` windows (`-10.8%` to `+14.1%`) and **loses consistently on `12/12` `(seed, window)` pairs** across `randomized` and `clustered` (`+11.8%` to `+38.8%`).

**Isolated single deletes (`W1–W3`, `n=30`/window, fresh DB copy per request):**

| Seed | Dataset (`B`) | Window | `S0` p95 | `S1` p95 | `P0` p95 | `P1` p95 | `P1−S1` p50 95% CI | `P1−S1` p95 95% CI |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 17 | MOOC (`176,816`) | W1 | 68.67 | 71.08 | 115.89 | 120.91 | `[47.633, 7.238, 50.794]` | `[49.831, 48.127, 79.817]` |
| 17 | MOOC (`176,816`) | W2 | 97.90 | 103.86 | 117.81 | 122.59 | `[46.976, 40.114, 53.709]` | `[18.73, 17.355, 51.843]` |
| 17 | MOOC (`176,816`) | W3 | 100.10 | 105.51 | 120.65 | 126.01 | `[47.947, 46.592, 57.522]` | `[20.497, 18.816, 53.464]` |
| 17 | Wiki (`419,711`) | W1 | 69.09 | 83.56 | 64.96 | 75.94 | `[2.508, -8.157, 11.963]` | `[-7.627, -21.226, 2.383]` |
| 17 | Wiki (`419,711`) | W2 | 98.77 | 111.16 | 71.75 | 87.78 | `[1.62, -8.705, 10.99]` | `[-23.376, -39.062, 20.619]` |
| 17 | Wiki (`419,711`) | W3 | 103.14 | 114.53 | 73.95 | 86.83 | `[2.928, -8.004, 12.842]` | `[-27.699, -37.862, 3.772]` |
| 29 | Wiki (`419,711`) | W1 | — | 76.43 | — | 80.68 | `[4.06, -7.785, 10.88]` | `[4.249, -7.082, 18.723]` |
| 29 | Wiki (`419,711`) | W2 | — | 113.19 | — | 82.43 | `[2.311, -7.497, 10.469]` | `[-30.755, -41.7, 10.04]` |
| 29 | Wiki (`419,711`) | W3 | — | 116.26 | — | 90.09 | `[4.711, -4.449, 13.229]` | `[-26.172, -53.796, 16.419]` |

`MOOC` `P1 − S1` `p95` is strictly positive in all 3 windows (`+18.7` to `+49.8 ms`), while `Wikipedia` `P1 − S1` `p95` tilts negative on `5/6` `(seed, window)` pairs (with wide CIs crossing `0` at `n=30`).

---

## 5. Claim-to-Evidence Table

| Claim | Status | Exact Scope | Evidence Artifact |
|---|---|---|---|
| Crash-durable exact erasure across restart & pre-/post-`COMMIT` `SIGKILL` (incl. renewed checkpoints, mixed `json_v1`/`bin_v2` blocks, retry receipts) | **VERIFIED** | Frozen post-deploy state, declared budget `B`, single-host SQLite `WAL` + `synchronous=FULL` | Full suite **`202 passed in 103.66s`** (`tests/test_checkpoint_renewal.py`, `tests/test_pb_codec_v2.py`, `tests/test_provenance_blocks.py`), `unified_raw_rows.jsonl` (`0` mismatches) |
| `writer_id_bytes` enforced inside `total_repair_bytes` and `mandatory_b`; omitting them hides ~60% of per-checkpoint cost | **VERIFIED** | `prov_writer_ids` + `prov_anchor_writer_ids` (`16 B/row`) + `prov_manifest_writer_ids` (`24 B/row`); `ON DELETE CASCADE` verified | `src/erasure/store.py`, `test_writer_id_bytes_enforced_boundary_changes_optional_fit` |
| Earlier MOOC ascending provenance win was caused by `S0` checkpoint starvation; `S1` wins `12/12` MOOC cumulative cells | **VERIFIED** | MOOC `W1–W3`, `B=176,816` enforced, seed `17` | `unified_summary.json`, `results_tables.md` Table 1 |
| Sparse Wikipedia `P0` beats `S1` and `P1` at non-tight budgets (`281K–640K` logical repair B) via real skipped neural transitions | **VERIFIED** *(scoped to Wiki `seed=17`, `W1–W3`)* | `W1–W3` (`600` active events/window), `4` schedules, `seed=17` only; `P1_noreuse` confirms `+1,356 ms` penalty without patch reuse | `results_tables.md` Tables 1–3 |
| Combining both (`P1`) beats `S1` at `B=419,711` logical repair B on Wikipedia | **REFUTED** *(under enforced logical budget; `seed=17` & `seed=29` scoped to `S1 vs P1`)* | `P1` loses `12/12` on `randomized`/`clustered` across seeds `17` & `29` (`W1–W3`); wins only at `B=640,000` (`seed=17`, `W1` asc, `rn_ev=0`) | `results_tables.md` Tables 3–4, `fig_main_four_arm.png` Panel C |
| At tight enforced caps (`MOOC 72K`, `Wiki 157K`), renewal hurts due to immediate eviction churn (`S0` wins) | **VERIFIED** *(W1 ascending, seed `17`)* | Single window, `H=384`, `bin_v2` | `results_tables.md` Table 3 |
| Frozen miss-streak rule (`K=2, P=16`) improves sequential MOOC | **REFUTED** | Pause rule suppressed epoch promotion (`3,928` vs `2,948 ms`) | `docs/evidence_ledger.md`, `docs/pb_opt_verdict.md` |
| `PGB2` (`bin_v2`) cuts block bytes ~30–32% vs `json_v1` with slower pure-Python decode | **VERIFIED** *(sampled 9-block comparison)* | `-30.3%`/`-32.1%` bytes, `+42.1%`/`+52.7%` decode time | `run/agy_out/pb_opt_pass/pb_opt_summary.json` |
| Neighborhood-aware LateGraph journal baseline, `20k+` streams, multi-host, GPU, parameter unlearning, physical erasure, compliance | **UNMEASURED / OUT OF SCOPE** | Explicitly excluded | — |

---

## 6. Related Work & Limitations

- **LateGraph (`dyrep.py`):** Already establishes neighborhood-aware dependency repair and repair/replay routing for temporal GNNs. Our contribution is not dependency tracking itself, but crash-durable transactional integration under a unified logical byte budget (including writer-ID metadata) and the empirical characterization of checkpoint-renewal vs provenance eviction churn.
- **Self-adjusting computation (Acar et al., `arXiv:1106.0478`):** Establishes general dependency-tracked memoization and reuse.
- **Key limitations:** (1) `n=3` chronological windows (`600` active events each) and `2` model seeds only for Wikipedia `S1 vs P1` (other arms seed `17`); (2) endpoint-only `dense_journal` excluded from `NBR_POLICIES` because it lacks neighborhood-read versions; (3) single-host Apple M4 CPU measurements; (4) `prov_writer_ids` is duplicated in `delete()` via `save_manifest_writer_ids(new_head_mid)` conservatively (reducing that redundancy is future engineering work); (5) budget checks use logical SQLite byte estimates rather than filesystem allocation blocks.

---

## 7. Exact Reproduction Commands

```bash
# 1. Targeted renewal, writer_id_bytes boundary, codec, and provenance acceptance tests
PYTHONPATH=src:. python3 -m pytest tests/test_checkpoint_renewal.py tests/test_provenance_blocks.py tests/test_pb_codec_v2.py -v

# 2. Full regression suite
PYTHONPATH=src:. python3 -m pytest tests/ -q

# 3. Unified enforced-budget four-arm study + Wikipedia seed-29 S1 vs P1 replication
PYTHONPATH=src:. python3 -m experiments.unified_manuscript_study

# 4. Generate figures and Markdown results tables directly from verified raw rows
PYTHONPATH=src:. python3 -m experiments.build_unified_artifacts

# 5. Verify preserved historical artifact checksums
shasum -a 256 -c run/agy_out/original_sha256.txt
shasum -a 256 -c run/agy_out/phase11_remediation/sha256.txt
shasum -a 256 -c run/agy_out/pb_opt_pass/baseline_sha256.txt
```
