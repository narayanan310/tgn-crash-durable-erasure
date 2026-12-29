# Pass 5 — Research Synthesis & Originality Decision

**Target repo:** `narayanan310/tgn-crash-durable-erasure` (`HEAD 49e80540c2eb6df7c3e3c3d2ebd676d09350d492` + local uncommitted Stage 0–5 merge, `PGB2`, and opt-in `checkpoint_refresh`).  
**Provenance reference (attributed, no code copied):** `divyansh-rawat241/Provenance-Guided-Counterfactual-Replay-for-Event-Level-Unlearning` (`24e02dd7f2d08bef9c6631275ca42a0950837de6`).  
**Inputs:** [evidence_ledger.md](file:///Users/varshinisubramanian/Desktop/DP/docs/evidence_ledger.md), [experiment_protocol.md](file:///Users/varshinisubramanian/Desktop/DP/docs/experiment_protocol.md), [replication_verdict.md](file:///Users/varshinisubramanian/Desktop/DP/docs/replication_verdict.md), [renewal_summary.json](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/renewal_study/renewal_summary.json).

---

## 1. Unified Claims Table

| Claim | Status | Exact Arm / Workload / Scope | Source |
|---|---|---|---|
| Crash-durable exact erasure across restart & post-COMMIT `SIGKILL` (incl. renewed checkpoints + mixed `json_v1`/`bin_v2` blocks + retry receipt) | **VERIFIED** | `S0, S1, P0, P1`, `NbrToyKernel` & `FrozenNbrTGNKernel`, single-host SQLite WAL + `synchronous=FULL`, `0/36` mismatches | `test_checkpoint_renewal.py`, `test_pb_codec_v2.py`, `renewal_summary.json` |
| Earlier MOOC ascending `-22.91%` provenance win was baseline checkpoint starvation | **VERIFIED** | `S0 vs S1` on MOOC `W1–W3` ascending (`-41.0% / -33.6% / -30.1%`) and randomized (`-35.4% / -29.7% / -28.4%`) | `evidence_ledger.md`, `renewal_summary.json` |
| Provenance outperforms fair checkpoint renewal (`S1`) on dense MOOC | **REFUTED** | `P1` loses to `S1` on `12/12` MOOC cumulative cells (`+12.2%` to `+48.6%`), `3/3` W1 budgets, and `3/3` isolated `p95` windows | `renewal_summary.json` |
| Provenance outperforms fair checkpoint renewal (`S1`) on sparse Wikipedia at medium/generous budgets via skipped neural transitions | **VERIFIED** *(scoped to Wiki W1–W3, seed 17)* | `P1` beats `S1` on `11/12` generous cumulative cells (`-4.7%` to `-24.0%`); `P0` beats `S1` on `12/12` (`-9.9%` to `-32.7%`); `P1_noreuse` ablation confirms `+330 ms` loss without patch reuse | `renewal_summary.json` |
| Combining deletion-time checkpoint renewal **plus** provenance (`P1`) beats provenance alone (`P0`) | **REFUTED** *(at generous/medium Wiki & tight caps)* | `P0` beats `P1` on **`12/12`** Wiki generous cumulative cells (`-3.4%` to `-20.2%`) and Wiki medium (`1,424` vs `1,741 ms`); at tight caps, `S1` beats both `P0` and `P1` | `renewal_summary.json` |
| `PGB2` (`bin_v2`) cuts block storage ~30–32% vs `json_v1` with slower pure-Python decode | **VERIFIED** *(sampled 9-block comparison)* | `json_v1 → bin_v2`: `-30.3%` Wiki / `-32.1%` MOOC bytes; `+42.1%` / `+52.7%` decode time | `pb_opt_summary.json`, `pb_opt_verdict.md` |
| Frozen miss-streak admission rule (`K=2, P=16`) improves MOOC sequential deletions | **REFUTED** | `3,928.13 ms` vs `2,948.36 ms` (`always_trace`) and `3,824.38 ms` (`suffix_replay`); pause rule suppressed epoch promotion | `evidence_ledger.md`, `pb_opt_summary.json` |
| `writer_id_bytes` equals negligible constant overhead | **REFUTED** | Checkpoint renewal (`S1`, `P1`) doubles `writer_id_bytes` on Wiki (`124,984 → 257,320 B`), currently outside legacy `total_repair_bytes` | `replication_verdict.md`, `renewal_summary.json` |
| Generalization to `20k+` streams, multi-seed, GPU, LateGraph neighborhood-aware baseline, or concurrent `NBR_POLICIES` | **UNMEASURED** | Out of scope for this pass | — |

*(Note: Historical DP endpoint-only studies and PGCR in-memory Windows timings remain separate prior evidence and are NOT mixed with the unified measurements above.)*

---

## 2. Prior-Art Positioning & Candidate Novelty

- **LateGraph (`dyrep.py`):** Already introduces neighborhood-aware dependency repair and repair/replay routing for temporal GNNs.
- **Self-adjusting computation / memoization (Acar et al., `arXiv:1106.0478`):** Already establishes dynamic dependency tracking and computation reuse.
- **What remains a defensible candidate contribution here:**
  1. **Crash-durable, fixed-budget exact erasure** unifying versioned neighborhood-read provenance (`PGCR`-inspired `WriterId` + selector validation) with DP's atomic SQLite publication, epoch promotion, tombstones, and idempotent lost-reply receipts.
  2. **Empirical identification of the checkpoint-renewal vs provenance-reuse trade-off** across deletion orders and budgets — exposing **two non-obvious failure modes**:
     - *Baseline starvation* in non-renewing suffix replay (`S0`), which manufactured a phantom `-22.9%` provenance win on dense MOOC that completely reversed (`S1` winning by `30–41%`) once renewal was enabled.
     - *Redundant renewal & eviction churn* (`P1` losing to `P0` on `12/12` sparse Wikipedia cells and losing to `S1` under tight caps while doubling unbudgeted `writer_id_bytes`).

---

## 3. Paper Decision & Recommended Thesis

**Selected outcome: Outcome 1 + Outcome 2 hybrid (stronger, sharper paper than either alone!).**
Do **not** claim provenance universally beats checkpoints, and do **not** invent a complex learned admission policy. Instead, center the paper on the exact measured boundary revealed by `S0 / S1 / P0 / P1`:

> **Recommended Thesis:** *Under fixed durable storage and crash-safe exact erasure in neighborhood-dependent TGNs, checkpoint renewal and budgeted dependency-block provenance are **complementary rather than strictly additive**: deletion-time checkpoint renewal eliminates suffix starvation on dense graphs and tight budgets (reversing MOOC's apparent provenance win), whereas evictable provenance blocks without redundant renewal (`P0`) dominate sparse graphs with adequate budget by skipping unaffected downstream blocks while avoiding checkpoint-write and writer-ID metadata overhead.*

- **Main Figure:** [s0_s1_p0_p1_summary.png](file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/renewal_study/s0_s1_p0_p1_summary.png) (3-panel: W1–W3 cumulative `S0/S1/P0/P1`, W1 ascending budget crossover, and MOOC W1 `start_cut` timeline).
- **Strongest Counterargument a Reviewer Will Raise:** *"You compared `P0`/`P1` against a checkpoint baseline (`S1`) without accounting for `writer_id_bytes` inside `B`, and without a neighborhood-aware LateGraph-style journal on the same kernel across more than 2 datasets / 1 seed / 600-event windows."*
- **At Most One Next Experiment (Only If Moving Beyond Workshop Scope):** Fold `writer_id_bytes` into `total_repair_bytes` and run **one** common-budget `S1 vs P0 vs P1` replication across `5` training seeds on a third sparse dataset (`lastfm`) and one `20k`-event slice — verifying whether `P0` still beats `S1` on sparse graphs once `writer_id_bytes` is strictly charged against `B` (which should actually **help** `P0` relative to `S1`/`P1` because `P0` uses half as many `writer_id_bytes`!).

**Non-negotiable scope qualifiers (keep verbatim in manuscript):** Single-host serialized serving, frozen post-deployment parameters, SQLite `WAL` + `synchronous=FULL` process-crash model, logical repair-byte budget (with `writer_id_bytes` explicitly disclosed). No claims of parameter unlearning, physical SSD/page erasure, differential privacy, multi-host safety, or regulatory compliance.
