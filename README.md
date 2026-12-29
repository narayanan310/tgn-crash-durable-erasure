# Crash-Durable Event Erasure in Temporal Graph Networks

**Authors:** Narayanan Subramanian and Divyansh Rawat  
**Final Paper (un-anonymized, readable copy):** [paper/tgn_checkpoint_renewal_paper.pdf](paper/tgn_checkpoint_renewal_paper.pdf) ([Markdown](paper/tgn_checkpoint_renewal_paper.md) · [LaTeX](paper/tgn_checkpoint_renewal_paper.tex) · [BibTeX](paper/references.bib))  
**Anonymous CHEOPS ’27 v3 Review Package:** `dist/cheops27_anon_v3/` (manifest verified; `13/13 OK`)

---

## Plain-English Overview

A **Temporal Graph Network (TGN)** remembers past interactions (for example, `A–B`) inside per-node memory vectors. Later interactions absorb that memory (`B–C`, then `C–D`). Simply deleting row `A–B` from the database does **not** erase its influence from older checkpoints: if the server repairs live memory, says "deleted," and crashes, restarting from an old checkpoint silently **resurrects** `A–B`.

This repository builds a single-host, CPU-first **Python / PyTorch / SQLite (`WAL`, `synchronous=FULL`)** service that guarantees exact post-deployment event erasure across `SIGKILL` crashes under a fixed **logical repair-storage budget `B`**, and studies a central systems question:

> When repeated deletions invalidate older checkpoints under a fixed budget `B`, should repair storage buy **refreshed checkpoints** (*checkpoint renewal*) or **reusable dependency-block provenance**?

### Key Findings (5,520 Raw Rows, 53 Study Cells, 0 Oracle Mismatches, 0 Budget Violations)
1. **Renewal reverses MOOC:** Enabling deletion-time checkpoint renewal (`S0 → S1`) cuts MOOC ascending latency by `36.5–49.9%` and beats provenance (`P0`, `P1`) on all `12/12` MOOC cumulative cells (`seed=17`, `B=176,816` logical repair bytes, `W1–W3`).
2. **Sparse Wikipedia favors provenance without renewal (`P0`):** At `B=419,711` logical repair bytes (`seed=17`, `W1–W3`), `P0` beats `S1` on `11/12` cumulative cells (up to `−27.8%`) and beats `P1` on `12/12` (`−14.8%` to `−35.1%`).
3. **Combining both (`P1`) causes eviction churn:** Once writer-ID metadata (`writer_id_bytes`) is charged inside `B`, `P1` loses to `S1` on all `12/12` randomized and clustered Wikipedia `(seed, window)` pairs (`+11.8%` to `+38.8%` across `seed=17` and `seed=29`). In the `W1` ascending sweep (`seed=17`), `P1` beats `S1` only at `640,000 B` (`0` evictions); across other schedules at `419,711 B`, `P1` wins `9/24` cells.
4. **Follow-up overlap-allocation audit = NO-GO:** A preregistered Gate 1 audit ([docs/overlap_gate1_verdict.md](docs/overlap_gate1_verdict.md)) found `0.00%`–`7.54%` fixed-view headroom over pure provenance (`< 10%` threshold) and identified write-before-evict renewal churn plus the static `provenance_budget_frac=0.6` cap as the dominant live overheads.

**Scope:** Guarantees apply strictly to frozen post-deployment serving state, logical repair bytes `B`, and single-host process-crash recovery on SQLite WAL. Training-weight unlearning, physical disk erasure, whole-store rollback, multi-host replication, GPU execution, and regulatory compliance are out of scope.

---

## Attribution

- **Target repository (this repo):** `narayanan310/tgn-crash-durable-erasure` — crash-durable SQLite storage, atomic commits, rolling anchors, receipts, hard budget enforcement, `SIGKILL` crash harness, and unified checkpoint-renewal vs. provenance study.
- **Provenance concepts adapted from:** [PGCR](https://github.com/divyansh-rawat241/Provenance-Guided-Counterfactual-Replay-for-Event-Level-Unlearning) (`divyansh-rawat241`, commit `24e02dd`) — per-node write identities, explicit read phases, and neighborhood-dependent reuse.
- **Selective TGN memory repair prior art:** Yijin Li & Lexi Zhou, *LateGraph* (Stanford CS224W, Medium report, **December 18, 2026**; [report](https://medium.com/stanford-cs224w/you-deleted-the-user-your-gnn-didnt-a6a26c9948c5), [code](https://github.com/yJLiGit/CS224_Final_Project_LateGraph)).

---

## Repository Structure

```text
paper/                    # Final un-anonymized paper (PDF, Markdown, LaTeX, BibTeX, 10pt 300-DPI figures)
docs/                     # Index (docs/README.md), protocols, verdicts, overlap Gate 1 audit, historical reports
src/erasure/              # Core service, SQLite store, frozen kernels, provenance blocks, independent oracles
tests/                    # Regression, codec, writer-ID boundary, and SIGKILL crash tests
experiments/              # Benchmark runners, artifact builders, and Gate 1 diagnostic scripts
configs/                  # Experiment TOML configs
data/                     # JODIE mooc.csv (wikipedia.csv exceeds 100 MB; download separately, gitignored)
run/agy_out/              # Frozen raw rows (5,520 rows / 53 cells), summaries, figures, and preserved archives
dist/cheops27_anon_v3/    # Verified double-blind CHEOPS '27 v3 package (PDF, abstract, artifact tarball, manifests)
dist/submission_package/  # Preserved original verified submission bundle
```

---

## Quickstart & Reproduction

Tested on Apple Silicon M4 (macOS, `16 GB RAM`, Python `3.12.12`, PyTorch `2.12.0`, NumPy `2.4.6`, SQLite `3.51.1`).

```bash
# 1. Run regression tests (includes writer-ID boundary & SIGKILL crash tests)
PYTHONPATH=src:. python3 -m pytest tests/test_checkpoint_renewal.py tests/test_pb_codec_v2.py tests/test_provenance_blocks.py -q

# 2. Regenerate tables & frozen figures directly from the 5,520 raw rows
PYTHONPATH=src:. python3 -m experiments.build_unified_artifacts

# 3. Verify SHA-256 manifests for final packages and preserved original archives
shasum -a 256 -c run/agy_out/original_sha256.txt
(cd dist/submission_package && shasum -a 256 -c PACKAGE_SHA256.txt)
(cd dist/cheops27_anon_v3 && shasum -a 256 -c SHA256SUMS_V3.txt)

# 4. Run the classic resurrection -> crash-after-COMMIT -> retry demo
PYTHONPATH=src:. python3 -m erasure.cli demo --db run/demo.sqlite --policy sparse_selective
```

Note: `data/wikipedia.csv` (`222 MB`) is gitignored; download SNAP JODIE Wikipedia separately if re-running raw training/benchmarks from scratch. See [docs/README.md](docs/README.md) for the full documentation map.
