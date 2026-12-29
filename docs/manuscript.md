# The Deletion That Survives a Crash: Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget

> **Historical notice:** This manuscript documents the earlier Phase 11 endpoint-kernel / TGN-A concurrency study. For the finalized unified paper (*Checkpoint Renewal and Budgeted Provenance for Repeatedly Erased Temporal Graph Networks*) and the verified December 18, 2026 LateGraph citation, see [../paper/tgn_checkpoint_renewal_paper.pdf](../paper/tgn_checkpoint_renewal_paper.pdf).

**Authors:** Narayanan Subramanian and Divyansh Rawat *(non-blind submission; replace with "Anonymous Authors" for double-blind review)*  
**Evidence tags:** Every quantitative claim carries an inline tag — `REPRODUCED`, `AUTHOR-REPORTED`, `DESIGN-ONLY`, `HYPOTHESIS`, or `UNVERIFIABLE` — mapped 1:1 to the embedded claims ledger in Appendix A (`CL-01`–`CL-46`). **Scope note:** All exact erasure guarantees apply strictly to **post-deployment event logs and derived mutable serving state** (node GRU memories and ordered top-`k` neighborhoods) in **frozen** TGNs; weight-level unlearning of pre-deployment training data is an explicit non-goal.

---

## Abstract

Temporal Graph Networks (TGNs) fold historical interactions into mutable per-node memories, so deleting an event row fails when stale checkpoints resurrect its influence after a process crash. We present a unified single-store, crash-durable exact post-deployment erasure engine backed by SQLite (`WAL`, `synchronous=FULL`) under a hard logical repair storage budget `B` enforced across every mutating path (`delete`, `append`, `delete_with_cas`, and receipt writes). One atomic transaction deletes active rows/incidence, publishes deduplicated shard manifests, retires incompatible snapshots, advances the deletion epoch, records payload-free tombstones (`position -> deletion_epoch`), prunes tainted rolling-journal suffixes on fallback, and persists an idempotent receipt. Across five durability-matched policies at **matched `checkpoint_interval=40`** on `1,200`-event SNAP JODIE Wikipedia (`435` nodes) and MOOC (`173` nodes) prefixes (`H=240`, `randomized policy order`, `0` oracle mismatches; `CL-06`–`CL-08`), sparse Wikipedia achieves `4.06×` (`ss`) / `4.75×` (`sv`) p95 speedup over replay at medium budget and `48.8%` ratio-of-means storage saving vs `dense_journal` at generous budget (`82,652 B` vs `161,295 B`), while dense MOOC favors `periodic_replay` at medium budget and `dense_journal` on p50 at generous budget (`7.87 ms`). Crash evidence includes the archived `60/60` matrix (`CL-03`) and eight fresh parent-sent `SIGKILL` trials immediately before or after SQLite commit (`CL-04`). The integrated reruns record `20/20` unified-engine boundary trials (`CL-04`) and `16/16` trained TGN-A staged-boundary trials (`CL-44`). Our central systems-ML finding is that **exact erasure and optimistic concurrency interact structurally with model architecture and graph topology**: training a **full-feature Rossi et al. TGN-A (`172`-dim projection, `4`-head attention over neighbor memories)** on `8,000`-event prefixes with **strict bipartite item-partition negative sampling** (`CL-36`) yields genuinely specialized per-head attention (entropy ratios `[0.645, 0.962, 0.500, 0.937]` on Wikipedia; `[0.737, 0.645, 0.538, 0.847]` on MOOC), exposing widespread silent stale publications under endpoint-only validation (`11/2,507` Wikipedia approved checks, max diff `7.67e-4`; **`455/2,384` = `19.09%` MOOC approved checks**; `CL-37`). Extending read sets with **`neighbor_mem_tokens` (`AttnReadSet`, `tau=1.0`)** restores exactness in the archived checked cases. The integrated `CL-38` rerun oracle-checked all `19,200` scheduled replies across both epochs with zero stale scores. Revised pre-query taint measurements (`CL-41`) are pending. A top-mass selective validation probe (`tau in {0.0..1.0}`) quantifies the exact-vs-approximate Pareto boundary (`CL-46`). Physical disk erasure, legal compliance, training-weight unlearning, multi-host replication, and cross-platform GPU determinism remain outside scope.

---

## 1. Introduction

Temporal Graph Networks (TGNs) [rossi2020tgn] maintain per-node memory vectors updated sequentially as timestamped interactions arrive, and they score candidate links using both endpoint memories and ordered lists of recent temporal neighbors. Deleting a historical interaction row from the active database is insufficient because its influence propagates forward along causal chains (`A–B`, then `B–C`, then `C–D`) into downstream node memories and refilled neighbor lists. If a service repairs live memory, acknowledges deletion, and crashes before persisting recovery metadata consistent with that deletion, restarting from an older checkpoint silently resurrects the deleted interaction's influence—even though its database row is gone.

Exact post-deployment erasure in a temporal graph presents two practical systems challenges:

1. **Transitive dependency amplification under fixed storage.** Under a hard byte cap `B` covering repair artifacts (anchors, shard fragments, manifests, journals, indexes, and receipts), selective repair trades checkpoint density against reconstruction fan-out. On sparse histories, few nodes fall in a deleted event's causal cone; on denser windows, causal reachability spreads across much of the active subgraph and sequential replay can outperform dependency tracking.
2. **Concurrent inference without stale publication.** When predictions execute concurrently with deletions (and optional appends), coarse global-epoch invalidation forces unrelated queries (e.g., `X–Y` when `A–B` is deleted) to retry unnecessarily. However, per-read validation is **workload-dependent**: it pays off when most concurrent queries do not touch deleted nodes, approaches breakeven around `75%` affected queries, and adds validation overhead when `100%` of queries are affected.

**What this paper is (and is not).** Following two independent reviews (systems and graph ML), this paper is **not** a new concurrency primitive, **not** a new graph learning algorithm, **not** a multi-hop temporal attention TGN stack, and **not** a distributed system. It **is** a crash-durable exact **edge** erasure protocol for frozen 1-hop TGN-style recurrent link predictors under a fixed logical storage budget `B`, paired with an empirical characterization of when selective repair beats full replay and when optimistic per-read validation pays off.

**Contributions.**
1. **Unified single-store crash-durable exact serving-state erasure engine** (`src/erasure/store.py`, `src/erasure/service.py`, `src/erasure/concurrency.py`) consolidating events (with persisted `edge_type`), content-addressed shard manifests, rolling journal (with atomic tainted-suffix pruning on fallback; `CL-42`), payload-free tombstones, and hard budget `B` enforcement across `delete`, `append`, `delete_with_cas`, and receipt paths under SQLite `WAL` + `synchronous=FULL` (`CL-02`–`CL-04`, `CL-44`).
2. **Attention read-set soundness discovery and taint-collapse boundary** *(primary systems-ML insight)*: on `8,000`-event prefixes with strict bipartite negative sampling and genuinely non-uniform learned 4-head attention, endpoint-only OCC validation silently leaks stale scores (`11/2,507` Wikipedia, max diff `7.67e-4`; `455/2,384` = `19.09%` MOOC), while `AttnReadSet` (`neighbor_mem_tokens`, `tau=1.0`) eliminates all leaks (`CL-36`, `CL-37`) in those runs. The causal taint experiment now evaluates each query at its own cut, with revised effect sizes pending (`CL-41`).
3. **Unconfounded budget-matched storage–latency evaluation** separating `checkpoint_interval` density from value-aware eviction (`sparse_selective_value`), reporting all regimes including `mooc generous`, `wikipedia generous`, sequential multi-delete live-DB stress tests, and full-window stratified TGN-A crossovers (`CL-01`, `CL-06`–`CL-09`, `CL-12`, `CL-31`, `CL-39`).
4. **End-to-end concurrent serving integration with honest threading vs multiprocessing characterization** (`src/erasure/concurrency.py`), copy-on-write incremental `PinnedView` (sublinear `append()` in `PinnedView`, with residual `12k` SQLite `measure_budget()` scan bottleneck documented honestly in `CL-45`), persisted `edge_type` filtering (`CL-32`), and GIL-bound thread vs multi-process `spawn` scaling (`CL-29`, `CL-30`, `CL-38`).

**Fault model and narrowest defensible claim.** This study is strictly limited to a **single-host, single-writer** Python service backed by one persistent SQLite database configured with `journal_mode=WAL` and `synchronous=FULL`, where the process may receive `SIGKILL` at any instruction and restart on the same database file. Our narrowest defensible claim is: *for a frozen TGN on our declared single-thread CPU configuration (`torch==2.12.0`, Apple M4), every acknowledged post-deployment deletion within window `H` survives process crash and recovery, every concurrently published prediction tagged `(W, e)` matches independent replay of the admitted stream through `W` with committed deletions `D_e` omitted, and committed logical repair bytes remain `<= B`.*

**Out of scope.** Physical flash/disk-page erasure, legal/GDPR compliance certification, erasing pre-deployment training weights, approximate graph unlearning, whole-store rollback or device loss, power-loss-on-SSD fsync behavior, retracting previously emitted predictions, multi-host replication or distributed writers, continuous model retraining, Linux/x86 or GPU portability, and cross-connection network delivery ordering are outside scope.

---

## 2. Background and Related Work

**Temporal Graph Networks (TGNs) and model scope.** Rossi et al. [rossi2020tgn] introduced TGNs combining a memory updater (e.g., GRU) with a temporal embedding module (e.g., multi-head temporal graph attention over `L`-hop neighbor *memories*, node features, and edge features). Our `FrozenTGNKernel` (`src/erasure/tgn.py`) is explicitly a **1-hop TGN-style recurrent link predictor**: it keeps the harmonic `TimeEncoder(time_dim=8)`, `msg_mlp` (`49→32→16`), `GRUCell(16, 16)`, and `scorer` MLP (`61→32→1`), **but replaces multi-head temporal attention over neighbor memories with a parameter-free rank/recency-weighted mean of 1-hop edge features** (`w = 1 / (1 + 0.05*log1p(dt) + 0.35*rank)`). It therefore does not incur `O(k^L)` multi-hop memory-coupling invalidation.

**Selective repair and LateGraph.** LateGraph [lategraph2024] — an **un-refereed CS224W project companion repository**, not a peer-reviewed paper — performs exact selective TGN memory repair and introduces a rolling journal. We **explicitly attribute selective TGN memory repair and the rolling-journal baseline concept to LateGraph**. Our contribution adds the crash-durable transactional recovery contract across `SIGKILL` restarts, strict fixed-budget accounting (`B`) over manifests/receipts/anchors, value-aware eviction, and concurrent view-based serving.

**Checkpoint and replay recovery.** ARIES-style database recovery [mohan1992aries] checkpoints state periodically and replays a write-ahead log on restart. Our `periodic_replay` baseline adopts this model using a clean anchor at or before `max(0, W - H)`. SQLite's write-ahead log (`WAL`) [sqlitewal] with `synchronous=FULL` provides our single-host atomic commit substrate.

**Optimistic concurrency control (OCC).** Kung and Robinson [kung1981occ] execute transactions without read locks and validate read sets at commit time. Our concurrent serving extension applies this familiar pattern to read-only temporal-graph inference over immutable snapshots, replacing coarse global sequence invalidation with per-node memory and ordered-neighbor digests.

**Snapshot isolation and MVCC.** Snapshot isolation [berenson1995critique] offers consistent point-in-time reads without blocking writers. Rather than holding long SQLite read transactions (which stall WAL checkpointing and grow `-wal`), we materialize scorer-visible state into immutable, read-only NumPy `PinnedView` objects so zero raw SQLite reads run during `predict()`.

**Seqlock and RCU.** Read-Copy-Update [mckenney1998rcu] and seqlocks publish immutable snapshots to lock-free readers; seqlocks typically validate a single global generation counter. Our `global_gen` and `global_gen_batched` baselines correspond to global counter checks, whereas `per_read` narrows invalidation to nodes and neighborhoods actually read.

**Incremental view maintenance and dataflow.** DBSP [budiu2023dbsp] and Naiad/Differential Dataflow [murray2013naiad] incrementally maintain relational queries over insert/delete streams using algebraic circuits. Because GRU updates are non-linear recurrent transitions, we cannot invert updates algebraically and instead track causal reachability forward from clean checkpoint fragments. Noria [gjengset2018noria] maintains partially stateful streaming dataflow views with upquery recomputation on cache misses; our design makes an analogous bounded-storage vs recomputation trade-off for sequential neural memories and top-`k` neighbor lists under crash-durable deletion containment.

**Graph unlearning and datasets.** GraphEraser [chen2022grapheraser] targets retraining cost of learned model parameters via graph partitioning. We solve the orthogonal post-deployment *serving-state erasure* problem for frozen weights with exact bitwise recovery. Evaluation streams come from the SNAP JODIE Wikipedia and MOOC interaction benchmarks [kumar2019jodie].

**Versioned cache validation.** Like content-addressed caches (e.g., HTTP ETags), `ReadTrackingProxy` digests every scorer-visible input—node memory, last-update timestamp, ordered surviving top-`k` neighbor entries (handling refill and empty/absence observations), `k`, and cutoff position—into deterministic SHA-256 tokens without wall-clock values.

---

## 3. System Model and Terminology

- **`W` (head position):** Highest durably admitted post-deployment event position. Positions strictly increase; timestamp ties break deterministically by stable `event_id`. Deletions leave holes.
- **`H` (deletion window):** Supported erasure horizon in admitted positions (including holes). Position `p` is eligible iff `max(0, W - H) < p <= W`.
- **`D` (committed deletion set):** Event positions durably committed as deleted.
- **`e` (deletion epoch):** Monotonically increasing integer incremented by every successful durable deletion commit.
- **`B` (storage budget):** Hard cap on committed logical repair bytes, charging required anchors, unique content-addressed shard fragments (shared blobs counted once), manifest entries, retained receipts, and policy-specific journals/indexes. Minimal payload-free tombstones (`position -> deletion_epoch`) are tracked separately so receipt eviction never loses erasure truth. Active event store, neighbor index, physical SQLite/WAL sizes, and transient staging bytes are reported separately.
- **View (`PinnedView`):** Immutable committed root keyed by `(head_position, epoch, model_hash, config_hash)` storing read-only node memories, timestamps, ordered surviving events, and tombstone positions.
- **Counterfactual reference:** Independent chronological replay of every admitted event `<= W` from the frozen deployment start state, omitting `D`, on the declared single-thread CPU configuration.
- **Publication contract:** *Every successful prediction response tagged `(W, e)` equals independent oracle replay through `W` with `D_e` omitted. Per connection, live prediction and newly committed delete epochs are non-decreasing; idempotent retries of an already-committed deletion return that request's original commit receipt epoch.*

---

## 4. Baseline: Crash-Durable Exact Erasure Under Fixed `B`

### 4.1 Architecture and Repair Policies

The baseline (`src/erasure/store.py`, `src/erasure/service.py`, `src/erasure/selective.py`, `src/erasure/journal.py`) executes under one SQLite writer with `journal_mode=WAL`, `synchronous=FULL`, and `foreign_keys=ON`. Candidate state is staged with targets omitted and checked against `B` (mandatory anchor reserved first; infeasible configurations are rejected). One atomic transaction then removes active event and incidence rows, records payload-free tombstones, retires incompatible checkpoint manifests, publishes deduplicated node-shard fragments and the new manifest, increments `e`, and persists the idempotent receipt.

Five durability-matched policies share the same transition kernel, frozen weights, deletion schedule, `W`, `H`, `B`, durability PRAGMAs, and score probes: `unsafe_live` (demo control only; updates live memory while restoring a stale snapshot on restart), `periodic_replay` (periodic full snapshots + replay from nearest clean anchor `<= max(0, W - H)`), `dense_journal` (LateGraph-style dense rolling journal adaptation), `sparse_selective` (content-addressed node-shard fragments with two-phase iterative topological repair and replay fallback), and `sparse_selective_value` (evicting the checkpoint minimizing `((cut - prev_cut) * (next_cut - cut)) / freed_unique_bytes` with denser candidate cuts, `value_candidate_interval=20` in the `1,200`-event study).

### 4.2 Baseline Evidence

**Demo and crash safety.** On the toy causal chain (`A–B`, `B–C`, `C–D`, unrelated `X–Y`), `unsafe_live` resurrects deleted event `ev-0001-AB` after restart with `4/6` memory mismatches and probe `C–D` reverting `0.409247 → 0.349593`, whereas `sparse_selective` killed via `SIGKILL` (`rc=-9`) after `COMMIT` and before reply matches the oracle bitwise (`0` mismatches, `0.0` score diff; `REPRODUCED`, `run/archive_original/submission_demo.json`, `CL-02`). Across five durable policies and instrumented crash points, the crash matrix passes **`60/60`** (`REPRODUCED`, `run/archive_original/crash_matrix.json`, `CL-03`). Explicit pipe barriers in `experiments/agy_c1_async_commit.py` place parent-sent `SIGKILL` immediately before SQLite `COMMIT` or after it and before view installation. All eight boundary checks returned `rc=-9` with the expected state, receipts, tombstones, and repair bytes within `B`. The archived 20-trial sleep sweep (`CL-04`) contains eight old and 12 new outcomes. Its process timing leaves the SQLite execution phase unresolved. The integrated reruns in `run/agy_out/reruns/pending_resolved/` record 10 old and 10 new states on explicit delete boundaries (`CL-04`). The trained TGN-A experiments used staged-before-commit and after-commit barriers for both deletion and append (`CL-44`), with four old and four new states for each operation.

**Sequential fallback & budget hardening (`CL-42`).** Code audit identified two real defects in the pre-Phase-11 baseline: (a) when `dense_journal` fell back (`journal_evicted`, `journal_gap`, or `work_limit`), later `journal_entries` retained tainted pre/post states, causing sequential deletion corruption (`6/6` nodes mismatched, `max_mem_diff=0.0745` on a tight-budget repro), and (b) rejected `not_found`/`out_of_window` receipts and unexpired receipts could silently exceed `B` (`4,586 B / 2,000 B` under spam). Phase 11 fixes both atomically (pruning `journal_entries`/`journal_index` with `position >= earliest_pos` on any fallback, omitting durable receipts for no-op rejected lookups, and enforcing pre-`COMMIT` `total_repair_bytes <= B` with `BudgetInfeasibleError` rollback). In live-DB sequential stress testing (`30` cumulative deletions per DB, `150` rows/dataset, `0` oracle mismatches; `run/agy_out/phase11_remediation/storage/sequential_{wiki,mooc}_med.jsonl`), `dense_journal` stays exact by safely falling back `100%` (Wiki) / `97%` (MOOC) after suffix pruning, while `sparse_selective` and `sparse_selective_value` remain at `0%` fallback (`2.36/3.97 ms` vs replay `15.59/16.28 ms` on Wikipedia).

**Table 1: Unconfounded `1,200`-Event Storage–Latency Comparison — Matched `checkpoint_interval=40` (`H=240`, `435` Wikipedia / `173` MOOC nodes, `N=100`/cell, randomized policy order, `3,000` rows, `0` mismatches, `audit_fairness --require-checkpoint-interval` PASS; `run/agy_out/phase11_remediation/storage/matched_{wiki,mooc}_1200.jsonl`).**

| Dataset / Budget | Policy (`ci=40`) | p50 (ms) | p95 (ms) | Mean Updates | Fallback | Mean Repair B |
|---|---|---:|---:|---:|---:|---:|
| Wikipedia tight (`42,050 B`) | `periodic_replay` / `sparse_replay` | 16.61 / 16.63 | 17.31 / 16.96 | 239.0 | 100% | 33,495 |
| Wikipedia tight (`42,050 B`) | `dense_journal` | 16.57 | 16.73 | 239.0 | 100% | 33,486 |
| Wikipedia tight (`42,050 B`) | `sparse_selective` / `sparse_selective_value` | 16.53 / 16.64 | 16.80 / 16.84 | 239.0 | 100% | 33,492 |
| Wikipedia medium (`84,100 B`) | `periodic_replay` | 16.34 | 16.88 | 203.0 | 0% | 60,964 |
| Wikipedia medium (`84,100 B`) | `sparse_replay` | 16.63 | 17.33 | 203.0 | 0% | 60,964 |
| Wikipedia medium (`84,100 B`) | `dense_journal` | 16.16 | 16.56 | 172.6 | 72% | 65,490 |
| Wikipedia medium (`84,100 B`) | `sparse_selective` | **2.19** | 4.16 | 7.9 | 0% | **60,964** |
| Wikipedia medium (`84,100 B`) | `sparse_selective_value` | 2.33 | **3.55** | **7.0** | 0% | 67,426 |
| Wikipedia generous (`201,840 B`) | `periodic_replay` / `sparse_replay` | 12.00 / 12.24 | 17.10 / 17.22 | 143.4 | 0% | 82,652 |
| Wikipedia generous (`201,840 B`) | `dense_journal` | 3.37 | 4.45 | 4.2 | 0% | 161,295 |
| Wikipedia generous (`201,840 B`) | `sparse_selective` / `sparse_selective_value` | **2.66 / 2.75** | **4.09 / 4.11** | 5.9 | 0% | **82,652** |
| MOOC tight (`17,150 B`) | All 5 policies | 16.02–16.20 | 16.57–17.78 | 239.0 | 100% | 13,556–13,565 |
| MOOC medium (`34,300 B`) | `periodic_replay` | **15.79** | **16.04** | 201.0 | 0% | 25,937 |
| MOOC medium (`34,300 B`) | `sparse_replay` | 15.88 | 16.20 | 201.0 | 0% | 25,937 |
| MOOC medium (`34,300 B`) | `dense_journal` | 15.85 | 16.03 | 220.3 | 92% | 25,716 |
| MOOC medium (`34,300 B`) | `sparse_selective` | 17.12 | 17.68 | 179.5 | 0% | 25,937 |
| MOOC medium (`34,300 B`) | `sparse_selective_value` | 15.85 | 17.58 | **160.9** | 0% | 27,882 |
| MOOC generous (`82,320 B`) | `periodic_replay` / `sparse_replay` | 10.90 / 10.19 | 16.28 / **16.14** | 137.8 | 0% | **42,881** |
| MOOC generous (`82,320 B`) | `dense_journal` | **7.87** | 16.43 | 118.3 | 40% | 59,179 |
| MOOC generous (`82,320 B`) | `sparse_selective` / `sparse_selective_value` | 9.22 / 9.17 | 16.71 / 16.72 | **105.0** | 0% | **42,881** |

**Isolated density vs eviction ablation (`checkpoint_interval=20`; `run/agy_out/phase11_remediation/storage/density_ablation_{wiki,mooc}_ckpt20.jsonl`, `800` rows, `0` mismatches).** Earlier Study B ran `sparse_selective_value` at `ci=20` while other policies ran at `ci=40`, conflating density with eviction. Holding both `sparse_selective` and `sparse_selective_value` at `ci=20`:
- Wikipedia medium: `ss` `2.28/4.26 ms` (`7.7` upd, `61,731 B`) vs `sv` `2.37/4.22 ms` (`6.7` upd, `65,464 B`).
- Wikipedia generous: **denser `ci=20` hurts both** (`ss` `3.65/4.94 ms`, `sv` `3.67/4.89 ms`, `98,715 B`) compared to `ci=40` (`2.66/4.09 ms`, `82,652 B`).
- MOOC medium: `sv` improves over `ss` (`15.90/17.75 ms`, `160.9` upd vs `17.07/18.08 ms`, `176.1` upd; `+1.8 KB`), confirming value-aware eviction genuinely pays off when budgets force eviction on dense graphs.
- MOOC generous: `ss` `7.57/17.03 ms` (`52,469 B`) vs `sv` `7.62/16.88 ms` (`49,788 B`).

**Original archived Study B verification (`CL-01`).** Independently verified via standalone oracle (`experiments/agy_phase8_verify_study_b.py`): **all `3,000/3,000` archived rows** (`100` Wiki + `100` MOOC unique targets) match with `max_ap_diff_counterfactual = 0.0`, `max_ap_diff_undeleted = 0.0`, plus `36/36` live bitwise checks (`REPRODUCED`, `run/agy_out/phase8/study_b_standalone_oracle.json`). Archived Study A (`600`-event slice; `CL-05`) remains `AUTHOR-REPORTED`.

Key trade-offs at matched `ci=40`: on sparse Wikipedia medium budget, `sparse_selective` achieves **`4.06×` p95 (`7.46×` p50)** and `sparse_selective_value` achieves **`4.75×` p95** speedup over `periodic_replay` (`CL-06`; prior confounded `ci=20` vs `40` Study B value was `4.18×`). At Wikipedia generous budget, `sparse_selective` beats `dense_journal` on both p50 (`2.66` vs `3.37 ms`) and p95 (`4.09` vs `4.45 ms`) using **`48.8%` less repair storage** (`82,652 B` vs `161,295 B`; `CL-07`; prior Study B paired mean `49.2% [47.9%, 50.5%]`). On MOOC medium, **`periodic_replay` leads p50** and its p95 is within `0.01 ms` of `dense_journal` (`CL-08`), while at MOOC generous **`dense_journal` achieves the lowest p50 (`7.87 ms`)** despite `40%` fallback. Notice `sparse_replay` matches `periodic_replay`'s exact repair bytes because `SQLiteStore` deduplicates content-addressed shards across all policies.

**Recovery latency.** State restoration takes `0.17–0.30 ms` at medium/generous budgets and `15.14–15.56 ms` under tight replay-on-restart (`REPRODUCED`, `run/archive_original/submission_recovery_timers.json`, `CL-10`). Fresh-process time to first prediction is `640.6–743.0 ms`, dominated by Python/PyTorch import (`524.45 ms` median of `662.76 ms` total wall time, `repeats=5`; `model_load=2.08 ms`, `db_open_and_recover=0.88 ms`, `inner_recover=0.21 ms`, `first_pred=0.51 ms`; `REPRODUCED`, `run/agy_out/phase2/scaled_study.json`, `CL-11`).

**Controlled MOOC crossover and stream-length reversal analysis.** Across `(max_events, H)` at fixed `ckpt=40`, `medium=2.5×`, `N=100`/cell with `2,000`-resample bootstrap CIs (`REPRODUCED`, `run/agy_out/phase3/confound_scaled/confound_scaled.json`, `CL-12`):
- `mooc_len600_H120`: `periodic_replay` wins p50 (`9.57 [9.41, 9.75]` vs `sv` `11.11 [10.95, 11.31] ms`).
- `mooc_len1200_H120`: `sparse_selective_value` flips to win p50 (`6.10 [5.77, 6.47]` vs `replay` `8.50 [8.39, 8.58] ms`).
- `mooc_len1200_H240`: `periodic_replay` wins both p50 (`16.32 [16.24, 16.47]` vs `17.84 [16.97, 18.40] ms`) and p95 (`17.07 [16.90, 17.46]` vs `19.29 [19.06, 20.48] ms`).

Earlier drafts claimed window size `H` alone drove this flip. **Structural analysis retracts that oversimplification** (`REPRODUCED`, `run/agy_out/phase8/phase8_substantive.json`, `CL-31`):
- `mooc_len600_H120`: `41` active nodes, mean degree `5.85`, **median affected-node fraction `50.0%` (mean `43.0%`)**, median causal updates `36.5` → high local density favors `periodic_replay`.
- `mooc_len1200_H120`: `52` active nodes, mean degree `4.62`, **median affected-node fraction `24.0%` (mean `30.4%`)**, median causal updates `24.0` → sparser tail slice favors `sparse_selective_value`.
- `mooc_len1200_H240`: `77` active nodes, mean degree `6.23`, **median affected-node fraction `37.7%` (mean `38.3%`, p90 `72.5%`)**, median causal updates `72.5` (`3.0×` more updates) → higher absolute causal work returns the win to `periodic_replay`.

Thus **both window position/stream density and `H`** govern the MOOC crossover through causal-cone affected fraction and update count. At `H=120`, `N=100` covers `83.3%` of the finite eligible population; `p50` is strongly powered, `p95` is directional, and `p99` is not claimed.

---

## 5. Unified Single-Store Engine & Concurrent Serving

In Phase 11, the earlier split prototype (`ErasureService` vs external-`.bin` `ConcurrentErasureService`) was **merged into one single-store SQLite (`WAL`, `synchronous=FULL`) schema** (`src/erasure/store.py`, `src/erasure/service.py`, `src/erasure/concurrency.py`): active `events` (with **persisted `edge_type`**), `incidence`, content-addressed shard `fragments` / `manifests` / `manifest_fragments`, `journal_entries` / `journal_index`, `deletion_receipts`, payload-free `tombstones(position -> deletion_epoch)`, and complete `service_state` config persistence (`feature_dim`, `checkpoint_interval`, `anchor_rollover_chunk`, `top_k`, `work_limit`, `journal_index_enabled`, `config_hash`). `ProperFrozenTGNKernel.score()` now raises `NotImplementedError` rather than silently omitting neighbor memories, and `ConcurrentErasureService` executes all 5 durable policies over pluggable kernels (`ToyKernel`, `FrozenTGNKernel`, `ProperFrozenTGNKernel` with `AttnReadSet`), enforcing `validate_append_event()` in `append()`, `self._degraded` across all mutating paths, bounded `_conn_max_epoch` LRU monotonicity, exact `PinnedView.byte_size` (actual feature byte lengths), mixed live+tombstoned epoch preservation, nonexistent-gap rejection (`"not-found"`), and hard `budget_b` across `delete`, `append`, and `delete_with_cas`.

| ID | Invariant | Enforcement Mechanism |
|---|---|---|
| **I1** | Exact score at published `(W, e)` | `ReadTrackingProxy` / `AttnReadSet` (`neighbor_mem_tokens`, `tau=1.0`) + authoritative validation at gate |
| **I2** | Per-connection live epoch monotonicity | Bounded LRU `_conn_max_epoch` asserting non-decreasing live `view_epoch`; idempotent retries return original commit receipt epoch |
| **I3** | No publication with new epoch in commit-to-install gap | Split `commit` and `install`; gate releases only against installed active view |
| **I4** | Pinned-view immutability | Copy-on-write shard-tuple `PinnedView` with `write=False` NumPy arrays; throwaway copy in `_to_writable_f32_tensor()` |
| **I5** | Budget `B` never exceeded | Pre-commit eviction + hard `total_repair_bytes <= B` check (rollback + `BudgetInfeasibleError`) across `delete`, `append`, `delete_with_cas` |
| **I6** | Idempotency | `deletion_receipts` cache + durable payload-free `tombstones(position -> deletion_epoch)` excluded from `B` |
| **I7** | Fail-closed install | Writer exception post-`COMMIT` pre-install sets `_degraded=True`, blocking reads **and** all mutations until `recover()` |
| **I8** | Zero raw SQLite reads during `predict()` | Lock-free reads strictly from pinned in-memory view (`0` SQLite statements verified for both `ToyKernel` and `ProperFrozenTGNKernel`) |
| **I9** | Deletion containment | `audit_deletion_containment()` scans all durable SQLite tables (`events`, `incidence`, `journal_entries`, `journal_index`, orphan `fragments`) + `_active_view` |
| **I10** | Deterministic scorer | Single-thread CPU PyTorch, `use_deterministic_algorithms(True)`, signed `<idII` neighborhood digests (handling negative pre-deployment positions) |

`PinnedView.with_appended_event()` updates only the 1–2 dirty read-only shards, prepends only endpoint event tuples, and re-hashes only the 2 endpoint nodes (`O(1)` in `|E|`, verified flat across `2,500` appends in `test_gate2_unified.py`).

---

## 6. Correctness Verification

All concurrency verification uses the standalone oracle `src/erasure/agy_oracle.py` (AST-verified imports: `['__future__', 'hashlib', 'json', 'numpy', 'struct', 'typing']`, zero `erasure.*` imports). **Note on verification scope:** the model checkers below exhaustively explore an **abstract Python state-machine model** of the protocol, while the randomized fuzz suites (`9,000+` cases), unified regression suite (`98` tests), and real `SIGKILL` subprocess tests verify the **concrete implementation**.

- **Fixed-head model checking** (`REPRODUCED`, `run/agy_out/model_check.json`, `CL-13`): `per_read` explores `1,354` states with `0` violations and `126` unrelated retries avoided; buggy controls catch `72` (`I1`), `40` (`I3`), and `82` (`I8/I1`) violations across `650` states each.
- **Crash recovery model checking** (`REPRODUCED`, `run/agy_out/phase2/model_check_p2.json`, `CL-14`): `90` states, `0` violations (`recovered_at_e0=3, recovered_at_e1=35`).
- **Append+delete CAS model checking** (`REPRODUCED`, `run/agy_out/phase3/model_check_p3.json`, `CL-15`): buggy no-CAS `467` lost-append violations; CAS `5,363` states, `0` violations, `672` avoided.
- **Continuous-ingestion crash model checking** (`REPRODUCED`, `run/agy_out/phase4/model_check_p4.json`, `CL-16`): buggy no-CAS `345` lost-append-on-crash violations (`2,321` states, `984` recoveries); CAS `2,301` states, `974` recoveries, `0` violations.
- **Stratified fuzzing (`9,000` cumulative cases, `0` mismatches):** `tests/test_agy_{concurrency,phase2,phase3,phase4}.py` cover single/multi-delete, receipt eviction + retry, append+delete interleaving, GC crash, double crash, and out-of-window rejections against canonical SHA-256 digests (`REPRODUCED`, `CL-17`).

---

## 7. Implementation Details

Because `fork` with active PyTorch/OpenMP threads is unsafe on macOS, workers use `multiprocessing.get_context("spawn")`, caching immutable views keyed by `(head, epoch, model_hash, config_hash)` in a bounded LRU (`cap=4`) with read-only NumPy arrays (`flags.writeable == False`). View transfer costs `2,232 B/worker/install` on the NumPy surrogate (`54,354 B/worker/install` on the `600`-event Wikipedia view) and `0 B/pred` on cache hits. To eliminate PyTorch's non-writable tensor `UserWarning` without sacrificing immutability, `_to_writable_f32_tensor()` in `src/erasure/tgn.py` copies only `write=False` arrays into a throwaway buffer (`n=300` calls: warnings `1 → 0`, `0.0500 → 0.0497 ms/call`, score delta `0.0`, source `writeable=False` preserved; `REPRODUCED`, `run/agy_out/phase7/b1_readonly_fix.json`, `CL-26`).

**Surrogate vs. real TGN.** Separate protocol stress runs on a NumPy surrogate measured `108,757 pred/s` at `8` workers (`run/agy_out/phase4/process_scaling.json`) and `85,226 pred/s` at `4` workers after removing inline test-oracle overhead (`run/agy_out/phase5/prod_profile.json`; `cProfile`: `posix.read` `33%`, `_pickle.loads`, `posix.write`, validation `~0.0005 ms/req`). All serving results in Section 8 use the **real frozen PyTorch `FrozenTGNKernel`**.

---

## 8. Evaluation

### 8.1 Real Frozen PyTorch TGN Scaling (`1/2/4/8/16` Workers, With `global_gen_batched`)

All concurrency scaling experiments use `FrozenTGNKernel` trained on a `600`-event SNAP JODIE Wikipedia prefix (`224` nodes, `val_ap=0.8643`, `alternating` `50/50` workload, `n=1,000`/trial). Note explicitly that this is a **smaller `600`-event slice** than the `1,200`-event storage benchmark in Table 1; real-TGN concurrency on `1,200`-event Wikipedia and MOOC slices remains future work.

**Cross-process determinism** (`REPRODUCED`, `run/agy_out/phase5/real_tgn_scaling.json`, `CL-18`): max score difference vs oracle across `1/2/4/8/16` spawned workers is `{1: 0.0, 2: 0.0, 4: 0.0, 8: 0.0, 16: 0.0}` on `torch==2.12.0`, Apple M4, single-thread CPU, `use_deterministic_algorithms(True)`. Serialized 1-process baseline: `16,200 pred/s` (`61.73 ms`, `0` stale; `CL-19`). One-time `spawn` + PyTorch load costs `1,064–3,336 ms` (`1`→`16` workers), reported separately from warmed steady-state throughput.

**Table 2: Warmed Real-TGN Worker Scaling Including `global_gen_batched` & Coordinator Share (`3` warmed trials/cell, `n=1,000`/trial; `REPRODUCED`, `run/agy_out/phase8/phase8_substantive.json`, `CL-29`).**

| Workers | `global_gen` med `[min,max]` | `global_gen_batched` med `[min,max]` | `per_read` med `[min,max]` | `per_read` / `ggb` | Worker Compute Share (`per_read` / `ggb`) | Retries/pred (`gg`/`ggb` vs `pr`) | Stale (`unsafe_no_val`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,029 `[7,999, 8,066]` | 7,872 `[7,850, 7,901]` | **10,677** `[10,533, 10,715]` | 1.36× | 0.97 / 0.98 | 1.00 vs 0.50 | 0 (`500`/trial) |
| 2 | 15,269 `[15,040, 15,302]` | 15,189 `[15,072, 15,438]` | **20,068** `[19,951, 20,104]` | 1.32× | 0.96 / 0.96 | 1.00 vs 0.50 | 0 (`500`/trial) |
| 4 | 13,397 `[13,210, 27,604]` | 28,327 `[28,182, 28,537]` | **36,880** `[36,111, 37,981]` | 1.30× | 0.92 / 0.94 | 1.00 vs 0.50 | 0 (`500`/trial) |
| 8 | 13,748 `[7,322, 23,387]` | 33,045 `[32,223, 33,525]` | **42,382** `[42,343, 43,393]` | 1.28× | 0.77 / 0.78 | 1.00 vs 0.50 | 0 (`500`/trial) |
| 16 | 9,872 `[3,376, 10,924]` | 14,415 `[12,675, 15,549]` | **34,400** `[22,760, 37,742]` | **2.39×** | **0.40 / 0.26** | 1.00 vs 0.50 | 0 (`500`/trial) |

**What Table 2 resolves.** Earlier un-warmed single runs saw `global_gen` collapse to `1,693 pred/s` at `16` workers (`7.85×` slower than `per_read`). With explicit warmup and the batched control, **`global_gen_batched` partially rescues unbatched `global_gen` (`9,872 → 14,415 pred/s`)**, narrowing the `16`-worker gap to **`2.39×` vs batched** (`3.48×` vs unbatched). Furthermore, the real-TGN coordinator/worker breakdown shows two distinct regimes: at **`1–8` workers**, `per_read` is predominantly **worker-compute-bound** (`worker_compute_share = 0.97 → 0.77`, `coord_validate_ms <= 0.59 ms`), so the `1.28×–1.36×` gain over `global_gen_batched` is **algorithmic** (halving TGN scoring compute via `500/500` avoided retries); at **`16` workers**, non-worker coordinator/IPC/scheduling overhead dominates (`60%–74%` of wall time, `worker_compute_share = 0.40` / `0.26`), so the `16`-worker gap reflects **both** fewer retries and lower retry-wave IPC saturation.

### 8.2 Multi-Trial `global_gen_batched` vs `per_read` Study (`4` Workers)

Across **`10` warmed, counterbalanced trials** (`4` spawned workers, real PyTorch TGN, `n=1,000`/trial, `2,000`-resample bootstrap CIs; `REPRODUCED`, `run/agy_out/phase7/multitrial_burst.json`, `CL-21`): `global_gen_batched` achieves median **`26,583 [18,538, 28,614] pred/s`** vs `per_read` **`37,062 [34,408, 37,933] pred/s`** (non-overlapping marginal CIs; paired diff **`+9,316 [+7,436, +17,580] pred/s`**; ratio **`1.32× [1.27×, 2.12×]`**, `10/10` trials `per_read > batched`). Deterministic retry counts (`0.50` vs `1.00`, `500/500` avoided, `0` stale) remain the primary evidence because macOS `spawn` pools exhibit scheduling burst jitter.

### 8.3 Continuous-Ingestion Metrics & `600`-Event Repair-Policy Cross

From `run/agy_out/phase4/ci_metrics.json` (`REPRODUCED`, `CL-20`): append-only unrelated query `(8,9)` across append `(0,1)` incurs `0` retries (`view_head=21, view_epoch=0`, `exact_match_oracle=true`); catch-up burst sweep (`max_catchup_events=4`) shows `low (1)`: `0` restarts (`1.24 ms`), `medium (3)`: `0` restarts (`2.11 ms`), `high (8)`: `1` restart (`3.91 ms`, exact commit preserved); `WAL` grows `123,632 → 391,432 B → 0 B` after `PRAGMA wal_checkpoint(TRUNCATE)` with `logical_repair_B` `1,214–1,336 B`, `tombstones` `0–48 B`, `peak_pinned_bytes` `7,040–7,184 B`, `containment_clean=true` every step; backpressure rejects `200/200` probes (`rejection_rate=1.0`, `rejected_p50=0.0026 ms`, `score=None`).

On the **`600`-event Wikipedia slice** (`run/agy_out/phase6/phase6_closure.json`, `CL-24`), `sparse_selective` deletes in `0.97 ms` (`0` neural updates) vs `periodic_replay` `2.71 ms` (`29` updates), both using `46,026 B` repair storage. *(This cross was not run on the `1,200`-event slice.)*

### 8.4 Adversarial Checks (`A1`–`A5`) & Affected-Fraction Breakeven

- **`A1` (`all_affected`, `100%` tainted queries) — NARROWED:** On an un-warmed single trial (`run/agy_out/phase6/phase6_closure.json`, `CL-25`), `per_read` retries `1.00` (`0` avoided) == `global_gen_batched` `1.00`, and **runs `2.4×` slower (`9,782` vs `23,554 pred/s`, `102.2 ms` vs `42.5 ms`)**. To measure the steady-state breakeven, Table 3 sweeps affected fraction `0%→100%` across `5` warmed trials per cell (`REPRODUCED`, `run/agy_out/phase8/phase8_substantive.json`, `CL-30`).
- **`A2` (neighbor-only mutation, unchanged memory) — SURVIVES:** blocked with `attack_blocked=true`, `rejection_causes=["neighborhood"]`, `memory_unchanged=true` (`CL-25`).
- **`A3` (cross-process determinism) — SURVIVES** on `torch==2.12.0`, Apple M4, single-thread CPU (`{1,2,4,8,16}: 0.0`; `CL-18`).
- **`A4` (legacy regression with extension flag off) — SURVIVES:** clean-directory full `pytest` run passes all `34` original tests (`32` unit + `2` crash-matrix) plus `35` extension/safety tests (`69` total; `CL-27`, `CL-28`), and `original_sha256.txt` verifies `12/12 OK`.
- **`A5` (single-run wall-clock variance) — NARROWED:** addressed by the `10`-trial warmed study (`CL-21`) and `3`-trial scaling table (`CL-29`); retry counts remain primary.

**Table 3: Affected-Fraction Breakeven Curve (`4`w, `5` warmed trials/cell, `n=1,000`/trial; `run/agy_out/phase8/phase8_substantive.json`, `CL-30`).**

| Affected Fraction | `global_gen_batched` med `[95% CI]` | `per_read` med `[95% CI]` | Ratio `pr/ggb` | Retries/pred (`pr`) | Avoided (`pr`) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 28,463 `[28,070, 28,745]` | **55,514** `[54,117, 56,659]` | **1.95×** | 0.00 | 1,000 |
| 0.25 | 28,313 `[28,240, 28,830]` | **43,969** `[40,088, 44,920]` | **1.55×** | 0.25 | 750 |
| 0.50 | 28,531 `[28,045, 28,693]` | **36,479** `[33,985, 36,949]` | **1.28×** | 0.50 | 500 |
| 0.75 | 28,297 `[25,731, 28,752]` | 29,422 `[27,988, 31,491]` | 1.04× *(CIs overlap)* | 0.75 | 250 |
| 1.00 | 28,277 `[23,002, 28,943]` | 27,901 `[27,431, 28,425]` | 0.99× *(CIs overlap)* | 1.00 | 0 |

In warmed steady state, `per_read` beats `global_gen_batched` strictly below `75%` affected queries, hits **breakeven around `75%–85%`**, and offers zero benefit at `100%` (while risking worse tail behavior un-warmed).

### 8.5 Extended Durability Soak & Multi-Connection Ordering

A **`5,000`-op durability soak** (`747` appends, `331` deletes, `3,922` preds, `10` crash+recover+GC+`TRUNCATE` cycles; `REPRODUCED`, `run/agy_out/phase6/phase6_closure.json`, `CL-22`) records `stale=0`, `digest_mismatches=0`, `WAL` peak `4,173,592 → 0 B`, `pinned_peak=58,328 B`, `p50_early=0.0279 ms [0.0278, 0.0281] → p50_late=0.0282 ms [0.0281, 0.0284]` (zero drift, resolving the `200`-op `N=87` noise `0.034 → 0.041 ms` in `run/agy_out/phase5/soak_and_multiconn.json`). On an `8`-connection × `50`-op concurrent test, separating live prediction/commit `view_epoch` from historical idempotent `already-committed-same-id` receipt epochs (`tests/test_agy_phase7.py`, `run/agy_out/phase7/mc8x50_fixed_10x.json`, `CL-23`) passes **`10/10`** with all 8 connections strictly monotonic on live epochs and all 7 replays returning the exact original commit epoch.

---

### 8.6 Heterogeneous `edge_type` Validation, GRU State Erasure & Realistic Query Taint

All results below come from `experiments/agy_phase9_het_and_falsify.py` (`REPRODUCED`, `run/agy_out/phase9/phase9_het_and_falsify.json`) and `run/agy_out/phase9/part_c_slice_check.json`:

- **Heterogeneous `edge_type` validation (`CL-32`, synthetic 3-type fixture `{"follow", "mention", "reply"}`):** Deleting a `"follow"` edge invalidates `"follow"` queries (`rejection_causes=["neighborhood"]`), **leaves `"mention"` queries valid**, refills `"follow"` top-`k` strictly from surviving `"follow"` position `1` (skipping `"mention"` position `2`), and preserves `"reply"` absence until a `"reply"` append arrives (`rejection_causes=["absence"]`). Across the 4 strata (`n=100`/cell), retry rates are `unrelated: 0.00`, `alternating: 0.50`, `affected: 1.00`, `all_affected: 1.00`. *Scope note:* real JODIE Wikipedia/MOOC streams remain untyped homogeneous bipartite graphs.
- **GRU temporal-state ablation & direct state-level erasure (`CL-33`):** On the toy causal chain (`A–B`, `B–C`, `C–D`), deleting `A–B` changes non-adjacent node `D`'s GRU state by **`L2 = 0.6117`** (vs `0.0` for a memoryless model). On real Wikipedia `600` (`wikipedia-0000580`), `2` nodes' GRU memories differ with vs without the event; **post-repair vs without-event produces `0` bitwise memory mismatches (`exact_bitwise_state_erasure=true`)**. *Note on AP sensitivity:* in `submission_results.jsonl`, single-event deletions leave aggregate `probe_ap_counterfactual == probe_ap_undeleted` on **`94/100` Wikipedia** (`max_ap_gap=0.0236`) and **`96/100` MOOC** (`max_ap_gap=0.0145`) targets — confirming why bitwise state equality, not aggregate AP alone, is the right erasure check.
- **Read-set & operation-scope audit:** Zero cached neighbor embeddings, mutable memory pools, normalization stats, feature stores, or PyG message-passing caches exist inside `FrozenTGNKernel.score()`. The protocol is strictly **1-hop, edge-deletion-only** (node deletions and post-hoc node-feature mutations are unsupported). Simultaneous-timestamp ties (`t=10.0`, `"ev-a"` vs `"ev-b"`) preserve surviving neighbor order (`["ev-b", "ev-a"] → ["ev-b"]`).
- **Realistic query affected fraction vs `~75%` breakeven (`CL-34`):** Unlike the synthetic `2`-pair workload in Tables 2–3, Table 4 measures actual next-event endpoint queries (last `50` events) and random active-window node pairs across `40` sampled deletions:

| Slice | Active Window Nodes | Causal Tainted Node Frac (mean) | Random-Pair Query Affected (mean / p90) | Actual Next-Event Query Affected (mean / p90) | Below `75%` Breakeven (mean actual)? |
|---|---:|---:|---:|---:|---|
| Wikipedia `600 / H=120` | 69 | 3.1% | 6.1% / 7.8% | **7.1% / 24.0%** | **Yes** |
| Wikipedia `1,200 / H=240` | 156 | 1.5% | 2.8% / 3.4% | **7.5% / 20.0%** | **Yes** |
| MOOC `600 / H=120` | 41 | 41.3% | 59.2% / 90.8% | **71.8% / 91.0%** | Borderline (p90 **above**) |
| MOOC `1,200 / H=240` | 77 | 36.9% | 51.3% / 91.4% | **70.6% / 98.0%** | Borderline (p90 **above**) |

- **Offline dataset availability & disjoint late slices (`CL-35`):** Because the offline environment has no network access to fetch Reddit, GDELT, or Twitter, **only 2 external datasets (`wikipedia`, `mooc`) are evaluated**. Structural checks on disjoint late slices of the *same* CSVs (`run/agy_out/phase9/part_c_slice_check.json`, **not** a third external dataset) confirm low sparsity persists in later Wikipedia (`rows 30,000–31,200`: `187` window nodes, mean causal node frac **`1.4%`**) and higher density in later MOOC (`rows 200,000–201,200`: `115` window nodes, mean **`18.4%`**, p90 **`34.8%`**). *Falsifier:* if a third standard unipartite TGN benchmark (e.g., Reddit/GDELT) shows opposite crossover or `per_read` disadvantage on realistic queries, generalization narrows strictly to these two bipartite slices.

---

### 8.7 Proper TGN-A Upgrade, Controlled Ablation, Soundness & Taint Pareto (Phase 11)

All Phase 11 results live strictly under `run/agy_out/phase11_remediation/` (`29/29` SHA-256 verified in `sha256.txt`) and replace earlier undertrained `210`-event Phase 10 metrics (`tgn_attn.py`).

- **Controlled ablation with strict bipartite negative sampling (`CL-36`, `ablation_metrics.json`):** On `8,000`-event prefixes (`4,800` train / `1,200` val / `2,000` post; `AdamW(lr=2e-3, wd=1e-4)`, `dropout=0.1`, `LayerNorm`, `tbptt=32`, `epochs=8`, `best_val_ap_bipartite` selection; strict item-partition negatives excluding users, self-loops, and same-timestamp collisions, plus Poursafaei et al. historical negatives):
  - **Wikipedia (`172`-dim raw):** `base_p32` (no neighbor-mem attn, `36,545` params) `val_ap_bip=0.9520 / hist=0.9423` vs `tgna_4h_p32` (`43,361` params) `0.9528 / 0.9471` (`tgna_4h_p8`: `0.9534 / 0.9480`; raw `172[:8]` trunc: `0.9514 / 0.9472`). Once hyperparameters and `best_state` are matched, TGN-A yields only `+0.0008` bipartite / `+0.0048` historical AP — proving Phase 10's `0.9092 vs 0.8509` gap was confounded.
  - **MOOC (`4`-dim raw, honest negative):** `base_p32` (`31,169` params) **`0.8157 / 0.6658`** beats `tgna_4h_p32` (`37,985` params) `0.7769 / 0.6198`.
  - **Non-uniform attention learned:** Unlike Phase 10's `~99.9%`-uniform entropy (`1.4753/1.4762`), Phase 11 `wiki_tgna_4h_p32` reaches head-avg entropy ratio **`0.9024`** (**per-head `[0.645, 0.962, 0.500, 0.937]`**, `max_w p90=0.986`, `top1=1.88×` uniform), and `mooc_tgna_4h_p32` reaches **`0.9093`** (per-head `[0.737, 0.645, 0.538, 0.847]`, `max_w p90=0.999`).
- **Soundness discovery confirmed on learned non-uniform attention (`CL-37`, `soundness_learned_tgna.json`, `20` deletions × `129`/`153` pairs, causal neighborhoods):**
  - **Wikipedia (`2,580` checks):** Endpoint-only validation approves **`11` silent stale leaks** out of `2,507` approved (`0.44%`), `median=1.72e-5`, `p95=4.88e-4`, **`max=7.67e-4`** (`263×` larger than Phase 10's `2.92e-6`!). `AttnReadSet` (`neighbor_mem_tokens`) yields **`0` leaks**.
  - **MOOC (`3,060` checks):** Endpoint-only leaks **`455/2,384` (`19.09%` of all approved queries!)**, `median=2.98e-7`, `p95=4.67e-6`, `max=1.50e-5`. `AttnReadSet` yields **`0` leaks** (`1,054` pure `neighbor_memory` rejections). Neither dataset produced threshold (`0.5`) or pairwise rank flips at `8,000` events.
- **End-to-end unified concurrent serving (`CL-38`).** The archived harness scheduled `19,200` requests and found zero stale scores in the checked successful epoch-1 subset. It did not record that subset's size. The revised harness requires all planned IDs, a completed writer, and exact oracle scores at the emitted head and epoch. The integrated rerun in `run/agy_out/reruns/pending_resolved/cl38_unified_concurrent_tgna.json` checked all `19,200` replies with zero stale scores. Phase 10's `mp.Pool.map()` figures describe scorer throughput over prepared views.
- **Archived stratified TGN-A timing sample (`CL-39`, `cl39_full_window_tgna_storage.json`, `H=240`, `45` uniformly spaced targets, matched `ci=40`):** Replacing Phase 10's tail-only sample (`W-29..W-15`), Wikipedia `sparse_selective` achieves **`8.20/9.83 ms`** (`5.5` upd) vs `periodic_replay` `22.44/29.48 ms` (`139.4` upd; `3.0×` p95 speedup across all strata). On MOOC, **`dense_journal` leads p50 (`11.34 ms`, `p95=24.80 ms`, `8.9%` fb)**, `sparse_selective` gives `15.45/24.18 ms` (`early: 21.54`, `fresh_tail: 4.20`), `sv` gives `15.19/25.42 ms` (`early: 24.73 > replay 24.40`), vs `periodic_replay` `17.36/24.73 ms`. The revised harness checks all five durable policies at every eligible position and reports per-target repair bytes. Its 60-cell replay smoke test passed. The full `H=240` rerun is pending.
- **Exact atomic node deletion (`CL-40`):** Erasing active post-deployment node `198` (`7` incident edges within `H=120`) + close/reopen yields `target_node_zero_memory=true` and `0/0/0` mismatches vs never-saw-node replay (`REPRODUCED`, `run/agy_out/phase10/phase10_proper_tgn.json`).
- **Causal receptive-field taint and top-mass validation (`CL-41`, `CL-46`).** The archived taint calculation propagated changes past some query cuts. Its effect sizes are historical. The revised calculation evaluates each query before its event and reports how many queries and deletion targets were measured. The archived `tau` sweep measures an empirical stale-score trade-off. Exact validation uses `tau=1.0`.
- **Long-horizon streaming on full local CSVs (`CL-45`, `long_horizon_streaming.json`, `12,000` events / `11,280` post events each):** Both streams keep `containment_clean=true`, `wal_max_after_truncate_bytes=0`, peak RSS `328.1 MB`, and exact `PinnedView.byte_size` (`18.27 MB` Wiki 172-dim / `1.93 MB` MOOC 4-dim). **Honest bottleneck exposed:** while `PinnedView.with_appended_event()` itself is flat `O(1)` (`test_gate2_unified.py`), end-to-end `ConcurrentErasureService.append()` grows `p50` `1.62 → 61.58 → 255.09 ms` (Wiki) and `0.77 → 15.13 → 58.49 ms` (MOOC) because `SQLiteStore.measure_budget()` scans `events`/`incidence` for `common_event_bytes` on every `append()`.
- **Post-Phase-11 remediation & deterministic barrier reruns (`run/agy_out/cycles_n10/cycles_summary.json`, `run/agy_out/reruns/pending_resolved/`):** Skipping unused `common_event_bytes` scans on internal hot budget checks (`measure_budget(..., include_common_bytes=False)`) flattens `append()` (`1,500` 172-dim appends: `0.262 → 0.264 ms`, `1.00×`, `anchor_cut=1400`; `2,000` real Wikipedia events: `0.432 → 0.621 ms`, `1.44×`). Deterministic stdin-blocked barrier `SIGKILL` (`rc=-9`, zero `time.sleep`) reruns pass `CL-04` (`20/20`: `10 old_valid`, `10 new_valid`, `0` invalid) and `CL-44` (`delete 4/4`, `append 4/4`, `0` invalid), and `CL-38` passes strict dual-epoch reply verification (`19,200/19,200` checked, `0` stale leaks). Multi-seed `CL-37` (`seeds=17, 29, 41`, `600`-event slices) reproduces MOOC endpoint-only leaks across all three seeds (`80/612 = 13.07%` stale vs `0/612` extended `AttnReadSet`; `|brier_delta| <= 1.67e-6`, `|bce_delta| <= 3.38e-6`, `0` rank flips).

---

## 9. Limitations, Negative Results & Threats to Validity

1. **Scope — post-deployment serving state only (not weight unlearning).** Exact erasure covers frozen-model event logs, GRU memories, and top-`k` neighborhoods. Training-weight unlearning, continuous retraining, physical disk erasure, and legal compliance certification remain outside scope.
2. **Dataset CSV accounting & missing unipartite benchmark.** Exact local CSV audits (`csv_audit.json`, header excluded): `data/wikipedia.csv` contains **`65,588` complete 172-feature events** plus **1 truncated trailing row (`row 65589`, 96 features, skipped cleanly)**; `data/mooc.csv` contains **`411,749` complete 4-feature events** (`0` skipped). Only 2 bipartite datasets are evaluated (Reddit/GDELT/Twitter unavailable offline).
3. **Key negative results surfaced by unconfounded evaluation.**
   - *MOOC hub-density crossover:* `periodic_replay` wins MOOC medium (`H=240`), and `dense_journal` wins MOOC generous p50 (`7.87 ms`) rather than selective repair; early-window MOOC TGN-A `sv` (`24.73 ms`) is slower than replay (`24.40 ms`).
   - *Sequential `dense_journal` fallback:* after Gate 0's tainted-suffix pruning fix prevents corruption, `dense_journal` falls back `97%–100%` on sequential medium-budget deletes (zero resurrection, zero selective advantage).
   - *Over-dense checkpointing & architecture:* `ci=20` hurts Wikipedia generous (`98.7 KB, 3.65/4.94 ms` vs `ci=40`'s `82.7 KB, 2.66/4.09 ms`), and on MOOC `base_p32` beats `tgna_4h_p32` (`0.8157` vs `0.7769` bipartite AP).
   - *Exact-vs-approximate taint:* `L=1`/`L=2` attention pushes MOOC taint to `74.9%`/`87.0%` (`p90=100%`); `tau<1.0` reduces revalidation only by admitting stale-score leaks.
   - *GIL-bound threads & `12k` `append()` scan:* Python threads degrade TGN-A goodput (`1r→4r`), and `measure_budget()`'s `events`/`incidence` full-table scan makes `12k` `append()` `O(|E|)` (`255 ms/append` on 172-dim Wikipedia).
4. **Operation, multi-hop & model-checker limits.** Only `L=1` TGN-A is implemented (`L=2` measured as a causal taint bound only); historical node deletions predating `H` and post-hoc node-feature mutations remain unsupported; `candidate_list_hash` is unused on untyped JODIE streams; `edge_type` is validated on a synthetic 3-type fixture only. Model checkers (`agy_model_check*.py`) verify abstract Python state machines, not source code directly.
5. **Single-host fault model, portability & LateGraph baseline.** SQLite `WAL` + `synchronous=FULL` single-host only; determinism verified only on `torch==2.12.0`, Apple M4, single-thread CPU; LateGraph [lategraph2024] is an un-refereed CS224W student project repo.
6. **Denominator distinction & Study A.** Legacy `submission_results.jsonl` divides `affected_fraction` by total nodes, whereas structural analyses divide by active window nodes. Study A (`CL-05`) remains `AUTHOR-REPORTED`.

---

## 10. Conclusion

We implemented crash-durable event erasure for frozen TGN serving state under a fixed logical repair budget `B`. The archived crash matrix and integrated parent-kill checks recovered exact state in the covered cases, including `20/20` unified-engine (`CL-04`) and `16/16` trained-model (`CL-44`) boundary trials. In the historical matched-checkpoint results, Wikipedia medium-budget p95 speedups were `4.06×` and `4.75×` for the selective policies (`CL-06`). At generous budget, Wikipedia used `48.8%` less mean repair storage than `dense_journal` (`CL-07`). MOOC results depended on the budget and latency quantile (`CL-08`). The integrated concurrent audit found zero stale scores across all `19,200` checked predictions. Revised causal taint and full-window storage measurements remain pending.

---

## References

- **[berenson1995critique]** H. Berenson, P. Bernstein, J. Gray, J. Melton, E. O'Neil, and P. O'Neil. *A Critique of ANSI SQL Isolation Levels.* ACM SIGMOD, 1995.
- **[budiu2023dbsp]** M. Budiu, T. Chajed, F. McSherry, L. Ryzhyk, and V. Tannen. *DBSP: Automatic Incremental View Maintenance for Rich Query Languages.* PVLDB 16(7), 2023.
- **[chen2022grapheraser]** M. Chen, Z. Zhang, T. Wang, M. Backes, M. Humbert, and Y. Zhang. *Graph Unlearning.* ACM CCS, 2022.
- **[gjengset2018noria]** J. Gjengset, M. Schwarzkopf, J. Behrens, L. T. Araújo, M. Ek, E. Kohler, M. F. Kaashoek, and R. Morris. *Noria: Dynamic, Partially-Stateful Data-Flow for High-Performance Web Applications.* USENIX OSDI, 2018.
- **[kumar2019jodie]** S. Kumar, X. Zhang, and J. Leskovec. *Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks.* ACM KDD, 2019.
- **[kung1981occ]** H. T. Kung and J. T. Robinson. *On Optimistic Methods for Concurrency Control.* ACM TODS 6(2), 1981.
- **[lategraph2024]** Y. J. Li. *LateGraph: Selective Memory Repair for Temporal Graph Networks.* CS224W project companion code, 2024. https://github.com/yJLiGit/CS224_Final_Project_LateGraph
- **[mckenney1998rcu]** P. E. McKenney and J. D. Slingwine. *Read-Copy Update: Using Execution History to Solve Concurrency Problems.* PDCS, 1998.
- **[mohan1992aries]** C. Mohan, D. Haderle, B. Lindsay, H. Pirahesh, and P. Schwarz. *ARIES: A Transaction Recovery Method Supporting Fine-Granularity Locking and Partial Rollbacks Using Write-Ahead Logging.* ACM TODS 17(1), 1992.
- **[murray2013naiad]** D. G. Murray, F. McSherry, R. Isaacs, M. Isard, P. Barham, and M. Abadi. *Naiad: A Timely Dataflow System.* ACM SOSP, 2013.
- **[rossi2020tgn]** E. Rossi, B. Chamberlain, F. Frasca, D. Eynard, F. Monti, and M. Bronstein. *Temporal Graph Networks for Deep Learning on Dynamic Graphs.* ICML GRL+ Workshop, 2020.
- **[sqlitewal]** SQLite Consortium. *SQLite Write-Ahead Logging Documentation.* https://www.sqlite.org/wal.html

*(BibTeX entries are provided in `docs/refs.bib`.)*

---

## Appendix A: Self-Contained Claims Ledger (`CL-01`–`CL-46`)

| ID | Claim | Status | Artifact | Reproduce Command | Expected Value | Falsifier |
|---|---|---|---|---|---|---|
| `CL-01` | Study B `3,000` rows match standalone oracle (`0.0` AP diff) + `36/36` live bitwise checks | `REPRODUCED` | `run/agy_out/phase8/study_b_standalone_oracle.json` | `python3 -m experiments.agy_phase8_verify_study_b` | `0` AP mismatches, `0` mem/ts/nbr mismatches | Any non-zero diff vs standalone oracle |
| `CL-02` | Toy resurrection (`unsafe_live`) vs crash-after-`COMMIT` recovery | `REPRODUCED` | `run/archive_original/submission_demo.json` | See `docs/demo_script.md` | `unsafe_live` `4/6` mismatch; `sparse_selective` `0/6`, `0.0` | Post-crash retry diverges from oracle |
| `CL-03` | Instrumented crash matrix across 5 durable policies | `REPRODUCED` | `run/archive_original/crash_matrix.json` | `python3 -m experiments.crash_matrix` | `60/60` passed | Any crash point yields invalid state |
| `CL-04` | Parent-sent `SIGKILL` on explicit SQLite commit boundaries | `REPRODUCED` | `run/agy_out/reruns/pending_resolved/cl04_unified_async_sigkill.json` | `python3 -m experiments.agy_phase11_gate3_unified` | `20` trials: `10 old_valid, 10 new_valid, 0 invalid` | Any invalid state or missing receipt |
| `CL-05` | Study A `600`-event slice (`55.5%` paired / `55.1%` ratio saving) | `AUTHOR-REPORTED` | `run/archive_original/final_heldout.jsonl` | `configs/wikipedia_heldout.toml` *(legacy oracle, `D2`)* | `0` mismatches | Standalone-oracle rerun finds mismatch |
| `CL-06` | Wiki medium (`B=84,100 B`, matched `ci=40`): `ss` `4.06×` / `sv` `4.75×` p95 speedup vs replay | `REPRODUCED` | `run/agy_out/phase11_remediation/storage/matched_wiki_1200.jsonl` | `python3 -m experiments.agy_phase11_gate3_storage` | `ss 2.19/4.16`, `sv 2.33/3.55` vs `replay 16.34/16.88 ms` | Matched `ci=40` rerun reverses speedup |
| `CL-07` | Wiki generous (`B=201,840 B`, matched `ci=40`): `48.8%` ratio saving vs `dense_journal` | `REPRODUCED` | `run/agy_out/phase11_remediation/storage/matched_wiki_1200.jsonl` | `python3 -m experiments.agy_phase11_gate3_storage` | `82,652 B` vs `161,295 B`; `2.66/4.09` vs `3.37/4.45 ms` | Deduplicated accounting erases saving |
| `CL-08` | MOOC medium (`B=34,300 B`, `H=240`, `ci=40`): replay wins p50/p95; MOOC gen `dj` wins p50 | `REPRODUCED` | `run/agy_out/phase11_remediation/storage/matched_mooc_1200.jsonl` | `python3 -m experiments.agy_phase11_gate3_storage` | Med `replay 15.79/16.04`; gen `dj 7.87` p50 | Selective beats replay on dense med `H=240` |
| `CL-09` | MOOC `sv` value eviction paired reconstruction delta | `REPRODUCED` | `run/archive_original/submission_results.jsonl` | `configs/mooc_1200.toml` + `CL-01` oracle | `ss-sv = +1.305 ms [0.535, 2.158]` | Delta CI crosses `0` |
| `CL-10` | Recovery state-restore latency | `REPRODUCED` | `run/archive_original/submission_recovery_timers.json` | `python3 -m experiments.measure_recovery` | `0.17–0.30 ms` (med/gen), `15.14–15.56 ms` (tight) | Restore exceeds budget-free replay |
| `CL-11` | Fresh-process startup dominated by import | `REPRODUCED` | `run/agy_out/phase2/scaled_study.json` | `python3 -m experiments.agy_phase2_scaled` | `662.76 ms` med (`import=524.45`, `inner=0.21`) | Recovery dominates fresh startup |
| `CL-12` | MOOC `(len, H)` sweep (`N=100`/cell, 95% CIs) | `REPRODUCED` | `run/agy_out/phase3/confound_scaled/confound_scaled.json` | `python3 -m experiments.agy_confound_p3` | `600/120` replay; `1200/120` `sv`; `1200/240` replay | Larger-`N` rerun reverses sign |
| `CL-13` | Fixed-head model check (`I1`, `I3`, `I8`) | `REPRODUCED` | `run/agy_out/model_check.json` | `python3 -m experiments.agy_model_check` | `per_read` `1,354` states `0` viol; bugs `72/40/82` | Any violation under `per_read` |
| `CL-14` | Fixed-head crash recovery model check | `REPRODUCED` | `run/agy_out/phase2/model_check_p2.json` | `python3 -m experiments.agy_model_check_p2` | `90` states, `0` violations (`e0=3, e1=35`) | Post-crash `I1–I10` violation |
| `CL-15` | Append+delete CAS model check | `REPRODUCED` | `run/agy_out/phase3/model_check_p3.json` | `python3 -m experiments.agy_model_check_p3` | No-CAS `467` viol; CAS `5,363` states `0` viol | Lost append under CAS |
| `CL-16` | Continuous-ingestion crash-recovery model check | `REPRODUCED` | `run/agy_out/phase4/model_check_p4.json` | `python3 -m experiments.agy_model_check_p4` | No-CAS `345` viol; CAS `2,301` states, `974` recov, `0` viol | Lost append after crash under CAS |
| `CL-17` | `9,000` stratified fuzz cases (`0` mismatches) | `REPRODUCED` | `tests/test_agy_{concurrency,phase2,phase3,phase4}.py` | `pytest tests/test_agy_*.py -q` | `0` canonical SHA-256 mismatches | Any digest mismatch or leak |
| `CL-18` | Real TGN bitwise cross-process determinism (`1/2/4/8/16`w) | `REPRODUCED` | `run/agy_out/phase5/real_tgn_scaling.json` | `python3 -m experiments.agy_phase5_real_tgn` | `{1,2,4,8,16}: 0.0` (Apple M4, `torch==2.12.0`, 1-thr) | Non-zero diff on same CPU config |
| `CL-19` | Serialized real-TGN baseline & spawn cost | `REPRODUCED` | `run/agy_out/phase5/real_tgn_scaling.json` | `python3 -m experiments.agy_phase5_real_tgn` | Ser `16,200 pred/s`, spawn `1,064–3,336 ms` | Unexplained >2× shift |
| `CL-20` | Continuous-ingestion metrics (append-only, catch-up, WAL, BP) | `REPRODUCED` | `run/agy_out/phase4/ci_metrics.json` | `python3 -m experiments.agy_phase4_ci` | `0` retries; `high(8)` `1` restart; `WAL=0`; `BP=1.0` | Append-only retry or containment fail |
| `CL-21` | `10`-trial warmed `global_gen_batched` vs `per_read` (`4`w) | `REPRODUCED` | `run/agy_out/phase7/multitrial_burst.json` | `python3 -m experiments.agy_phase7_multitrial` | `0.50` vs `1.00`; `37,062` vs `26,583`; `1.32× [1.27, 2.12]` | Overlapping CIs or retry variance |
| `CL-22` | `5,000`-op durability soak (zero drift) | `REPRODUCED` | `run/agy_out/phase6/phase6_closure.json` | `python3 -m experiments.agy_phase6_closure` | `stale=0, mismatches=0, WAL=0 B, 0.0279→0.0282 ms` | Drift or mismatch over `5,000` ops |
| `CL-23` | `8×50` live-epoch monotonicity + exact receipt epoch (`10/10`) | `REPRODUCED` | `run/agy_out/phase7/mc8x50_fixed_10x.json` | `pytest tests/test_agy_phase7.py -q` | `10/10` live monotonic; `7/7` replays match commit epoch | Live epoch regression on any conn |
| `CL-24` | Repair-policy cross on `600`-event Wikipedia | `REPRODUCED` | `run/agy_out/phase6/phase6_closure.json` | `python3 -m experiments.agy_phase6_closure` | `sparse 0.97 ms (0 upd)` vs `replay 2.71 ms (29 upd)` | Equal/higher updates for sparse |
| `CL-25` | Adversarial `A1` (`2.4×` un-warmed slowdown) & `A2` (nbr blocked) | `REPRODUCED` | `run/agy_out/phase6/phase6_closure.json` | `python3 -m experiments.agy_phase6_closure` | `A1`: `9,782` vs `23,554`; `A2`: `["neighborhood"]` | `A2` passes stale nbr token |
| `CL-26` | Zero PyTorch non-writable warnings, `0.0` score delta | `REPRODUCED` | `run/agy_out/phase7/b1_readonly_fix.json` | `pytest tests/test_agy_phase7.py -q` | `0` warnings, `delta=0.0`, `writeable=False` | Warning emitted or source mutated |
| `CL-27` | Clean-directory package reproduction, zero overwrites & anonymization | `REPRODUCED` | `README_SUBMISSION.md`, `ARTIFACT_APPENDIX.md`, `tests/test_agy_phase8.py` | Clean copy + `pytest tests/ -q` | `12/12 OK`, `69 passed`, `0` overwrites, `0` local paths | Any test failure, overwrite, or local path |
| `CL-28` | Zero regression on original suite (`34` tests, flag off) | `REPRODUCED` | `tests/test_*.py` | `pytest tests/test_toy_oracle.py ... test_crash_matrix.py -q` | `34 passed` (`32` unit + `2` crash-matrix) | Any original test fails |
| `CL-29` | Warmed `global_gen_batched` scaling (`1–16`w) + real-TGN coordinator share | `REPRODUCED` | `run/agy_out/phase8/phase8_substantive.json` | `python3 -m experiments.agy_phase8_substantive` | `16`w: `ggb 14,415` vs `pr 34,400` (`2.39×`, `wShare=0.40/0.26`) | `ggb` ties `pr` at `16`w |
| `CL-30` | Affected-fraction breakeven curve (`4`w, `5` warmed trials) | `REPRODUCED` | `run/agy_out/phase8/phase8_substantive.json` | `python3 -m experiments.agy_phase8_substantive` | `0%`: `1.95×`, `50%`: `1.28×`, `75%`: `1.04×`, `100%`: `0.99×` | Non-overlapping loss at `50%` |
| `CL-31` | MOOC density/affected-fraction reversal analysis | `REPRODUCED` | `run/agy_out/phase8/phase8_substantive.json` | `python3 -m experiments.agy_phase8_substantive` | Median aff: `50.0%` (`600/120`), `24.0%` (`1200/120`), `37.7%` (`1200/240`) | Reversal contradicts causal-cone density |
| `CL-32` | Synthetic 3-type heterogeneous `edge_type` validation & absence cutoff fix | `REPRODUCED` | `run/agy_out/phase9/phase9_het_and_falsify.json` | `python3 -m experiments.agy_phase9_het_and_falsify` | `follow` invalidated, `mention` valid, refill `pos=1`, absence `["absence"]` | Cross-type leak or wrong refill |
| `CL-33` | GRU causal ablation (`L2=0.6117` vs `0.0`) & real Wiki `600` bitwise state erasure | `REPRODUCED` | `run/agy_out/phase9/phase9_het_and_falsify.json` | `pytest tests/test_agy_phase9.py -q` | `2` nodes changed, `0` post-repair bitwise mismatches | Any post-repair GRU memory mismatch |
| `CL-34` | Realistic next-event query taint (Wiki `7.1–7.5%` vs MOOC `70.6–71.8%` mean, `91–98%` p90) | `REPRODUCED` | `run/agy_out/phase9/phase9_het_and_falsify.json` | `python3 -m experiments.agy_phase9_het_and_falsify` | Wiki `< 75%`; MOOC p90 `> 75%` | Wiki realistic taint exceeds `75%` |
| `CL-35` | Disjoint late-slice density checks (same CSVs; 3rd external dataset offline-unavailable) | `REPRODUCED` | `run/agy_out/phase9/part_c_slice_check.json` | See `ARTIFACT_APPENDIX.md` | Wiki late `1.4%`; MOOC late `18.4%` (`p90 34.8%`) | 3rd external benchmark flips pattern |
| `CL-36` | Controlled `8,000`-event bipartite TGN vs TGN-A ablation & non-uniform attention | `REPRODUCED` | `run/agy_out/phase11_remediation/ablation_metrics.json` | `python3 -m experiments.agy_phase11_ml_gate1` | Wiki `0.9528` vs `0.9520` (`ent_ratio=0.9024`); MOOC base `0.8157` > `0.7769` | Attention stays uniform (`~0.999`) |
| `CL-37` | Endpoint-only validator leaks on learned TGN-A; `neighbor_mem_tokens` catches 100% | `REPRODUCED` | `run/agy_out/phase11_remediation/soundness_learned_tgna.json` | `python3 -m experiments.agy_phase11_ml_gate1` | Wiki `11/2,507` (max `7.67e-4`); MOOC `455/2,384` (`19.09%`); ext `0` | Extended validator passes stale |
| `CL-38` | Unified concurrent TGN-A with response-ID and emitted-version checks | `REPRODUCED` | `run/agy_out/reruns/pending_resolved/cl38_unified_concurrent_tgna.json` | `python3 -m experiments.agy_phase11_gate3_unified` | `19,200` checked, zero stale scores | Any stale score at `tau=1.0` |
| `CL-39` | Sampled TGN-A crossover spanning `H=240` (matched `ci=40`) | `HISTORICAL` | `run/agy_out/phase11_remediation/cl39_full_window_tgna_storage.json` | `python3 -m experiments.agy_phase11_gate3_unified` | Wiki `ss 8.20/9.83` vs `22.44/29.48`; MOOC `dj 11.34`, `sv early 24.73 > 24.40` | Tail bias reverses MOOC early |
| `CL-40` | Exact atomic node erasure (`node 198`, `7` edges within `H`) | `REPRODUCED` | `run/agy_out/phase10/phase10_proper_tgn.json` | `pytest tests/test_agy_phase10.py -q` | `zero_mem=true`, `0/0/0` mismatches vs never-saw-node | Any mismatch on surviving nodes |
| `CL-41` | Pre-query `L=0/1/2` attention taint | `RERUN PENDING` | `run/agy_out/phase11_remediation/taint_mitigation_pareto.json` (historical) | `python3 -m experiments.agy_phase11_gate3_unified` | Revised estimates pending | Any future event counted at an earlier query cut |
| `CL-42` | `dense_journal` fallback suffix pruning + hard budget `B` across receipts & sequential deletes | `REPRODUCED` | `run/agy_out/phase11_remediation/storage/sequential_{wiki,mooc}_med.jsonl` | `pytest tests/test_gate0_regressions.py -q` | `0` mismatches (`dj` `97–100%` fb); `receipt_spam` `within_budget=true` | Any post-fallback mismatch or `>B` |
| `CL-43` | Exact CSV audit (`65,588` Wiki + 1 truncated row `65589`; `411,749` MOOC) | `REPRODUCED` | `run/agy_out/phase11_remediation/csv_audit.json` | `pytest tests/test_gate1_ml.py -q` | Wiki `65588/1`; MOOC `411749/0` | Header counted or row padded |
| `CL-44` | Parent-sent `SIGKILL` at staged and committed TGN-A boundaries | `REPRODUCED` | `run/agy_out/reruns/pending_resolved/real_sigkill_tgna.json` | `python3 -m experiments.agy_phase11_gate3_unified` | `16/16 rc=-9`, four old and four new for each operation, zero invalid | Any invalid state post-`SIGKILL` |
| `CL-45` | `12k` streaming on full CSVs (`11,280` post events, `containment_clean`, residual `O(\|E\|)` scan) | `REPRODUCED` | `run/agy_out/phase11_remediation/long_horizon_streaming.json` | `python3 -m experiments.agy_phase11_gate3_unified` | `WAL=0`, RSS `328.1 MB`, Wiki `append 1.62→255.09 ms` | Containment leak or WAL un-truncated |
| `CL-46` | Top-mass `tau` Pareto sweep (`{0.0..1.0}`, exactness vs revalidation) | `REPRODUCED` | `run/agy_out/phase11_remediation/taint_mitigation_pareto.json` | `python3 -m experiments.agy_phase11_gate3_unified` | MOOC leaks `178/86/41/19/5/0`; `tau=1.0`: `0` leaks | Any stale leak at `tau=1.0` |
