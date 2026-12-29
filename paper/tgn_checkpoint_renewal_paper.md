# Checkpoint Renewal and Budgeted Provenance for Repeatedly Erased Temporal Graph Networks

<div class="anon-authors">Narayanan Subramanian and Divyansh Rawat &mdash; <a href="https://github.com/narayanan310/tgn-crash-durable-erasure">github.com/narayanan310/tgn-crash-durable-erasure</a></div>

<div class="abstract-block">
<div class="abs-title">Abstract</div>

Repeated deletion from a deployed Temporal Graph Network can invalidate checkpoints and increase the cost of later repairs. We compare checkpoint renewal and reusable provenance blocks under a shared logical repair-storage budget in a crash-durable SQLite service with frozen model parameters. Across 5,520 request rows in 53 experimental cells, we observed no mismatches against independent replay and no budget violations. On MOOC, checkpoint renewal reversed the earlier cumulative-latency advantage of provenance. On Wikipedia, provenance without renewal beat renewing checkpoint-only replay in 11 of 12 cumulative cells at a 419,711-byte cap across three windows using seed 17. At that cap, combining both mechanisms lost to checkpoint-only replay with renewal on randomized and clustered sequences across both tested model seeds. The results show why repair policies should be evaluated under the same budget with their metadata charged: retaining more repair state can increase eviction and slow deletion.
</div>

## 1. Introduction and Scope

Memory-based Temporal Graph Networks (TGNs) [6] absorb past interactions into per-node memory (e.g., deleting A–B affects later B–C and C–D updates). Deleting a row alone leaves older checkpoints tainted; crashing after live repair resurrects the deleted interaction. Li and Zhou (LateGraph, Dec. 18, 2026) [4] introduced dependency-cone repair with a rolling journal. Under repeated deletions and a fixed durable budget, a key systems question remains: **should optional repair bytes buy refreshed checkpoints or evictable provenance blocks—and does provenance still help once checkpoint-only replay can renew checkpoints during repair?**

This paper unifies two prototypes into one crash-durable SQLite [7] service (<a href="https://github.com/narayanan310/tgn-crash-durable-erasure">DP</a>, base 49e8054): <a href="https://github.com/divyansh-rawat241/Provenance-Guided-Counterfactual-Replay-for-Event-Level-Unlearning">PGCR</a> (commit 24e02dd) contributed per-node write identities, explicit read phases, and neighborhood-dependent reuse, while DP contributed ARIES-inspired [5] atomic commits, rolling anchors, idempotent receipts, hard logical budgets, and process-kill tests. Both compete under one enforced logical repair-byte budget *B*.

**Scope & non-goals.** Unlike training-time unlearning (GraphEraser [2]), every guarantee applies strictly to: (1) frozen post-deployment serving state (memories, timestamps, writer IDs, ordered top-*k* retained neighbors, and probe scores) under deterministic single-threaded CPU execution; (2) the logical repair budget *B* (service state, fragments, manifests, receipts, journal, index, provenance blocks, and writer-ID metadata); and (3) single-host crash recovery on SQLite WAL (`synchronous=FULL`, `foreign_keys=ON`). Parameter unlearning, physical disk erasure, whole-store rollback, multi-host replication, GPU execution, concurrent `NBR_POLICIES`, and compliance are out of scope.

## 2. System Design & Enforced Accounting

### 2.1 Neighborhood Kernel & Block Provenance

`FrozenNbrTGNKernel` (memory_dim=8, top_k=3, projected dim min(8, raw_dim), 3 epochs trained strictly on [0..600)) reads strictly prior top-*k* retained neighbors inside its message/GRU update. Every node carries a deterministic WriterId = (pos, 0|1) (initial (-1, node_id)). Post-deployment events partition into L=64-position blocks. Each complete `BlockRecord` uses PGB2/bin_v2 binary encoding (json_v1 stays readable; 30.3–32.1% smaller on sampled 9-block checks, 42.1–52.7% slower pure-Python decode) storing `events_sig` (with feature SHA-256), `external_inputs`, every selector query (pos, node, k, edge_type, nbr_ids), end-of-block `output_patch`, epoch tag, and SHA-256 trailer.

A block *R* is reused only if decoding, SHA-256, span completeness, (kernel_id, feature_dim, top_k, query_edge_type), *R*.epoch, `events_sig`, `external_inputs`, and every selector query match the surviving prefix (provenance_blocks.py:593–678). Hits apply `R.output_patch` and promote *R* to `new_epoch`; unpromoted blocks are purged atomically (`DELETE FROM prov_blocks WHERE epoch != ?`).

### 2.2 Opt-In Checkpoint Renewal

Previously, checkpoints were written only in `append()`, while `delete()` retired every non-anchor manifest with cut >= earliest_pos. Deleting pos=217 erased cuts 256..576, pinning starved suffix replay (S0) at start_cut=192 for subsequent ascending deletes. Opt-in `checkpoint_refresh` (default False, preserving legacy `config_hash()`) adds three rules: (i) after completing non-partial block bid, stage (memories, timestamps, writer_ids) at hi if hi > start_cut, hi < head_position, and hi % checkpoint_interval = 0; (ii) reused blocks never synthesize interior cuts lo ≤ c < hi (matching S1 and P1); and (iii) renewed checkpoints, writer-ID tables, provenance updates, tombstones, retired manifests, `new_epoch`, and the receipt commit atomically inside the timed deletion transaction.

### 2.3 Enforced `writer_id_bytes` Accounting

Audit found `measure_budget()` and `enforce_prov_budget()` omitted `prov_writer_ids`, `prov_anchor_writer_ids`, and `prov_manifest_writer_ids`. Each checkpoint stores *N* manifest writer-ID rows (24 B/row: 8.4 KB/ckpt on MOOC N=350, 22.1 KB/ckpt on Wikipedia N=919—60.0% of the raw 40 B/node memory+timestamp payload). We charge 16 B/row for node writer IDs and 24 B/row for manifest writer IDs in `total_repair_bytes`, count mandatory tables in `mandatory_b`, and rely on `ON DELETE CASCADE` (`foreign_keys=ON`) to reclaim writer-ID bytes upon eviction. Test <em>test_writer_id_bytes_<wbr>enforced_boundary_<wbr>changes_optional_fit</em> sets *B* between legacy and charged totals, confirming forced eviction, zero orphan rows, total_repair_bytes ≤ *B*, and bitwise oracle equality.

## 3. Experimental Methodology

Four causal arms share identical `FrozenNbrTGNKernel`, bin_v2, WAL (`synchronous=FULL`), and zero-store-import oracle nbr_oracle.py: **S0** (suffix_replay, refresh=False), **S1** (suffix_replay, refresh=True), **P0** (provenance_blocks, refresh=False, prov_frac=0.6), and **P1** (provenance_blocks, refresh=True, prov_frac=0.6). **P1_noreuse** disables patch reuse on W1 ascending while keeping tracing and renewal overhead.

We evaluate JODIE Wikipedia and MOOC [3] on macOS Apple M4 (16 GB, Python 3.12.12, PyTorch 2.12.0, NumPy 2.4.6, SQLite 3.51.1). Models train strictly on [0..600) (mooc_s17 val_ap=0.6446, wiki_s17 val_ap=0.8054, wiki_s29 val_ap=0.8753). Disjoint evaluation windows follow pilot [600..1200): W1=[1200..1800), W2=[1800..2400), and W3=[2400..3000) (H=384, L=64, checkpoint_interval=64, shard_size=32, top_k=3). Schedules (ascending, descending, randomized, clustered) execute 30 sequential deletes on restored DB copies in counterbalanced order. Isolated single deletes run 30/window on fresh copies; W1 ascending sweeps test four logical caps per dataset. Second seed (seed=29) repeats only Wikipedia S1 vs P1 at B=419,711 logical bytes. Endpoint-only `dense_journal` [4] omits neighborhood-read versions and is excluded from `NBR_POLICIES`.

## 4. Results

All numbers derive from 5,520 frozen raw rows (53 cells, 0 duplicates, 0 budget violations, 0 oracle mismatches). Per-window breakdowns, isolated CIs, and full tables reside in `run/agy_out/unified_manuscript/results_tables.md`. Every cap *B* denotes **logical repair bytes**. Figures 1–2 are grayscale-safe 10 pt presentation derivatives generated directly from the same frozen raw rows.

<figure class="full-span">
<img src="figures/fig1_main_four_arm.png" alt="Grayscale-safe four-arm comparison, budget sweep, and two-seed replication"/>
<figcaption><strong>Figure 1:</strong> (A) Cumulative W1–W3 latency (30 deletes, bars = mean, dots = W1/W2/W3, seed 17, logical cap). (B) W1 ascending budget sweep (seed 17, H=384, bin_v2). (C) Two-seed Wikipedia S1 vs P1 at 419,711 logical repair bytes (dots = W1/W2/W3; tick = mean).</figcaption>
</figure>

<div class="full-span">

**Table 1. Cumulative Four-Arm Results (M = MOOC, W = Wikipedia; W1–W3 Mean ms & Min..Max % Delta, Seed 17, 30 Deletes/Seq).**

| Dataset (B) | Sched. | S0 | S1 | P0 | P1 | S1 vs S0 (%) | P1 vs S1 (%) | P0 vs P1 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M (176,816) | Asc. | 2,584 | **1,457** | 2,668 | 2,487 | −49.9..−36.5 | +52.3..+91.4 | +4.7..+10.1 |
| M (176,816) | Desc. | **1,369** | 1,430 | 2,228 | 2,360 | +3.2..+5.4 | +54.2..+75.1 | −9.0..−3.0 |
| M (176,816) | Rand. | 2,355 | **1,452** | 2,632 | 2,584 | −42.9..−33.3 | +64.9..+92.9 | −1.4..+4.2 |
| M (176,816) | Clust. | **1,180** | 1,281 | 2,509 | 2,725 | +3.8..+11.9 | +101.7..+128.9 | −10.2..−5.6 |
| W (419,711) | Asc. | 2,682 | 1,641 | **1,343** | 1,589 | −43.5..−31.7 | −7.6..+0.1 | −16.5..−14.8 |
| W (419,711) | Desc. | 1,517 | 1,693 | **1,290** | 1,564 | −0.6..+20.6 | −10.1..−2.5 | −19.7..−15.0 |
| W (419,711) | Rand. | 2,380 | 1,662 | **1,398** | 1,997 | −37.1..−19.7 | +11.8..+28.2 | −35.1..−19.6 |
| W (419,711) | Clust. | **1,346** | 1,462 | 1,369 | 1,823 | +2.3..+13.2 | +11.8..+38.1 | −26.8..−22.4 |

</div>

Table 1 establishes three findings: **(1)** Renewal reverses MOOC: `S0→S1` cuts latency 33.3–49.9% on ascending and randomized schedules, and `S1` beats `P0` and `P1` on all 12/12 cumulative MOOC cells (`P1`: +52.3% to +128.9%). **(2)** On sparse Wikipedia (419,711 logical repair bytes, seed=17, W1–W3), `P0` beats `S1` on 11/12 cells (up to −27.8%; only W2 clustered edges `P0`: 1,467 vs 1,430 ms) and beats `P1` on 12/12 (−14.8% to −35.1%). **(3)** Storing both (`P1`) triggers eviction churn once writer IDs are charged, losing to `S1` on all Wikipedia randomized and clustered cells (+11.8% to +38.1%).

<figure class="full-span">
<img src="figures/fig2_mechanism.png" alt="Grayscale-safe MOOC start_cut timeline and Wiki repair-byte stack"/>
<figcaption><strong>Figure 2:</strong> (A) MOOC W1 ascending (B=176,816 enforced) loaded start_cut timeline. (B) Wikipedia W1 ascending mean committed bytes (fragments+manifests, writer IDs, bin_v2 provenance; tiny fixed state+receipts omitted).</figcaption>
</figure>

### 4.1 Mechanism: Reuse Ablation, Sweep & Physical Size

In Figure 2, MOOC `S0` stays pinned at `start_cut=192` while `S1` climbs (`192→576`); `P1` stays at 0 until late deletes free space for cut 512. On Wikipedia `W1`, `S1` spends `203.9 KiB` on writer IDs (53.9% of `378.3 KiB`), whereas `P0` spends `71.8 KiB` (`273.7 KiB` total).

<div class="full-span">

**Table 2. W1 Ascending `P1_noreuse` (`P1_nr`) Ablation (Seed 17, Logical Repair Bytes; KiB = B/1,024; `rn k/ev` = Kept/Evicted).**

| DS (B) | Arm | ms | Cut | Exec | Skip | rn k/ev | Rep. | Prov | WID |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M (177K) | S0 | 1,995 | 192 | 11,775 | 0 | 0/0 | 70.4 | 0.0 | 35.5 |
| M (177K) | **S1** | **1,268** | 376 | 6,653 | 0 | 94/0 | 169.0 | 0.0 | 84.8 |
| M (177K) | P0 | 2,542 | 0 | 12,221 | 5,314 | 0/0 | 127.6 | 73.3 | 27.3 |
| M (177K) | P1 | 2,426 | 124 | 10,877 | 3,117 | 51/161 | 146.2 | 58.6 | 43.8 |
| M (177K) | P1_nr | 2,935 | 124 | 13,994 | 0 | 51/161 | 146.4 | 58.6 | 43.8 |
| W (420K) | S0 | 2,139 | 192 | 11,775 | 0 | 0/0 | 176.9 | 0.0 | 93.3 |
| W (420K) | S1 | 1,460 | 376 | 6,653 | 0 | 94/0 | 378.3 | 0.0 | 203.9 |
| W (420K) | **P0** | **1,239** | 0 | **4,221** | **13,314** | 0/0 | 273.7 | 137.8 | **71.8** |
| W (420K) | P1 | 1,461 | 198 | 4,221 | 7,623 | 69/108 | 350.4 | 91.4 | 136.4 |
| W (420K) | P1_nr | 2,817 | 198 | 11,844 | 0 | 69/108 | 350.5 | 91.4 | 136.4 |

</div>

Table 2 isolates reuse: `P0` matches `P1` at 4,221 transitions with 0 renewal evictions (222 ms faster), while disabling reuse (`P1_nr`) nearly doubles `P1` latency (1,461→2,817 ms). In the `W1` ascending budget sweep (`seed=17`, Table 3), `S0` wins tight caps (72,008 / 156,560 B, `rn_ev=270`), `S1` wins MOOC (176,816–330,000 B), and `P0` wins Wikipedia (280,992–640,000 B); within that sweep, `P1` beats `S1` only at 640,000 logical repair bytes (0 evictions, 1,289 vs. 1,487 ms). Across non-randomized, non-clustered schedules at 419,711 logical repair bytes, `P1` also beats `S1` in 9/24 (seed, schedule, window) cells (Tables 1 and 5).

<div class="full-span">

**Table 3. W1 Ascending Logical Budget Sweep (Seed 17, H=384, bin_v2; B = Logical Repair Bytes).**

| DS | Tier (B) | S0 ms | S1 ms | P0 ms | P1 ms | P1 skip | rn k/ev | Win |
|---|---|---:|---:|---:|---:|---:|---:|---|
| M | tight (72,008) | **2,957** | 2,968 | 3,322 | 3,439 | 182 | 0/270 | **S0** |
| M | med. (176,816) | 1,947 | **1,249** | 2,464 | 2,330 | 3,117 | 51/161 | **S1** |
| M | gen. (299,479) | 1,984 | **1,295** | 1,474 | 1,521 | 192 | 94/0 | **S1** |
| M | full (330,000) | 2,064 | **1,271** | 1,492 | 1,461 | 192 | 94/0 | **S1** |
| W | tight (156,560) | **2,724** | 3,244 | 3,286 | 3,585 | 832 | 0/270 | **S0** |
| W | med. (280,992) | 2,737 | 2,278 | **1,839** | 2,321 | 9,474 | 0/270 | **P0** |
| W | gen. (419,711) | 2,009 | 1,411 | **1,249** | 1,476 | 7,623 | 69/108 | **P0** |
| W | full (640,000) | 2,046 | 1,487 | **1,209** | 1,289 | 2,432 | 94/0 | **P0** |

</div>

Table 4 reports physical SQLite files separately from logical `B` (Wiki `W1`, after one delete at `pos=217`): physical footprints (2.5–2.8 MB post-`TRUNCATE`) are 6–14× larger than logical repair bytes due to shared events, incidence, weights, and B-tree pages.

<div class="full-span">

**Table 4. Logical Repair Bytes vs. Physical SQLite Sizes (Wiki W1, B=419,711, After 1 Delete).**

| Arm | Logical B | WID B | Prov B | Pre-ckpt MB (db/wal/shm) | Post-TRUNC MB |
|---|---:|---:|---:|---:|---:|
| S0 | 178,727 | 95,576 | 0 | 2.60 / 4.22 / 0.03 | 2.60 / 0 / 0.03 |
| S1 | 419,111 | 227,912 | 0 | 2.60 / 4.22 / 0.03 | 2.60 / 0 / 0.03 |
| P0 | 281,213 | 73,520 | 144,494 | 2.54 / 4.20 / 0.03 | 2.54 / 0 / 0.03 |
| P1 | 407,237 | 139,688 | 144,494 | 2.54 / 4.20 / 0.03 | 2.78 / 0 / 0.03 |

</div>

### 4.2 Two-Seed Replication & Isolated Deletes

Table 5 scopes `seed=29` (`val_ap=0.8753`) strictly to Wikipedia `S1` vs `P1` at `B=419,711` logical bytes. Across both seeds, `P1` loses 12/12 randomized and clustered cells (+11.8% to +38.8%) and spans −10.8% to +14.1% on ascending/descending. On isolated single deletes (`n=30`/window; full CIs in artifact), MOOC `P1−S1` p95 is positive in all 3 windows (+18.7 to +49.8 ms, `seed=17`), while Wikipedia tilts negative on 5/6 pairs (−30.8 to +4.2 ms, CIs crossing 0).

<div class="full-span">

**Table 5. Two-Seed Wikipedia S1 vs. P1 Only (B=419,711 Logical Repair Bytes, W1–W3) & Isolated p95 (ms).**

| Seed (AP) | Asc. (%) | Desc. (%) | Rand. (%) | Clust. (%) | Iso. W1/W2/W3 |
|---|---:|---:|---:|---:|---:|
| 17 (0.805) | −7.6..+0.1 | −10.1..−2.5 | +11.8..+28.2 | +11.8..+38.1 | −7.6/−23.4/−27.7 |
| 29 (0.875) | −5.6..+14.1 | −10.8..+1.0 | +17.3..+26.5 | +16.8..+38.8 | +4.2/−30.8/−26.2 |

</div>

## 5. Related Work, Verification & Limitations

**Related work.** LateGraph (Li and Zhou, Dec. 18, 2026) [4] introduces dependency-cone TGN memory repair and replay routing. Self-adjusting computation [1] formalizes dynamic dependency tracking and memoized reuse. GraphEraser [2] performs training-time unlearning via partitioning, whereas we preserve frozen serving state. ARIES [5] and SQLite WAL [7] underpin crash-consistent logging. Our contribution is crash-durable integration under a unified logical repair-byte budget (including `writer_id_bytes`) and characterizing renewal versus provenance eviction churn.

**Verification & negative results.** The full suite passes `202 passed in 103.66s`. Fresh extraction of the anonymized review artifact verified all checksums listed in its manifest and reproduced the archived tables and figures byte-for-byte. The extracted copy also passed 3/3 writer-ID boundary and pre-/post-`COMMIT` `SIGKILL` tests (1.80s). A prior `K=2, P=16` miss-streak gate was refuted (3,928 vs 2,948 ms on MOOC because pausing suppressed epoch promotion). A separate Gate 1 overlap-allocation audit (`docs/overlap_gate1_verdict.md`) returned NO-GO (`0.00%`–`7.54%` fixed-view headroom vs. pure provenance).

**Limitations.** (1) n=3 windows (600 active events); `P0` tested on seed=17 only; seed=29 covers only Wiki `S1` vs `P1` at B=419,711 logical repair bytes. (2) Endpoint-only `dense_journal` [4] cannot serve `FrozenNbrTGNKernel` safely. (3) Single-host Apple M4 CPU only. (4) `delete()` duplicates `prov_manifest_writer_ids` on `new_head_mid`. (5) *B* caps logical repair bytes, not physical SQLite files (Table 4).

## 6. Disclosure of Generative AI Assistance

Consistent with ACM’s May 2026 Authorship Policy and EuroSys 2027 guidance, an agentic LLM coding assistant helped implement opt-in `checkpoint_refresh` and `writer_id_bytes` enforcement; write regression, boundary, and `SIGKILL` tests; build experiment, plotting, and audit scripts; and edit manuscript prose and citations. No AI tool is an author. All numbers, tables, and figures derive from deterministic local runs verified by independent replay, SHA-256 manifests, and clean-directory checks. The human authors reviewed all claims and citations and assume full responsibility for the submission.

<h2 class="refs-heading">References</h2>

<div class="refs">

<p>[1] Umut A. Acar, Matthias Blume, and Jacob Donham. 2011. A Consistent Semantics of Self-Adjusting Computation. <em>arXiv:1106.0478 [cs.PL]</em>. Full version of ESOP 2007.</p>

<p>[2] Min Chen, Zhikun Zhang, Tianhao Wang, Michael Backes, Mathias Humbert, and Yang Zhang. 2022. Graph Unlearning. In <em>Proceedings of the 2022 ACM SIGSAC Conference on Computer and Communications Security (CCS ’22)</em>, 499–513. doi:10.1145/3548606.3559352</p>

<p>[3] Srijan Kumar, Xikun Zhang, and Jure Leskovec. 2019. Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks. In <em>Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD ’19)</em>, 1269–1278.</p>

<p>[4] Yijin Li and Lexi Zhou. 2026. You Deleted the User. Your GNN Didn’t: How to Make the Memory of a Temporal Graph Network Forget Deleted Data, with PyTorch Geometric. Stanford CS224W Project Report, Medium (December 18, 2026). <a href="https://medium.com/stanford-cs224w/you-deleted-the-user-your-gnn-didnt-a6a26c9948c5">https://medium.com/stanford-cs224w/you-deleted-the-user-your-gnn-didnt-a6a26c9948c5</a> (companion code: <a href="https://github.com/yJLiGit/CS224_Final_Project_LateGraph">https://github.com/yJLiGit/CS224_Final_Project_LateGraph</a>).</p>

<p>[5] C. Mohan, Don Haderle, Bruce Lindsay, Hamid Pirahesh, and Peter Schwarz. 1992. ARIES: A Transaction Recovery Method Supporting Fine-Granularity Locking and Partial Rollbacks Using Write-Ahead Logging. <em>ACM Transactions on Database Systems (TODS)</em> 17, 1 (1992), 94–162.</p>

<p>[6] Emanuele Rossi, Ben Chamberlain, Fabrizio Frasca, Davide Eynard, Federico Monti, and Michael Bronstein. 2020. Temporal Graph Networks for Deep Learning on Dynamic Graphs. In <em>ICML Workshop on Graph Representation Learning and Beyond (GRL+)</em>. arXiv:2006.10637.</p>

<p>[7] SQLite Consortium. SQLite Write-Ahead Logging Documentation. <a href="https://www.sqlite.org/wal.html">https://www.sqlite.org/wal.html</a> (accessed 2026).</p>

</div>
