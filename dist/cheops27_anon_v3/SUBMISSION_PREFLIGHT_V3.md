# CHEOPS ’27 v3 Final Submission Preflight Report

**Overall Status: CONDITIONAL GO** (all mandatory PDF typography, geometry, claim-scope, anonymity, and artifact checks **PASS**; **1 local blocker** noted below: no native LaTeX compiler on this host for `acmart` compilation, plus **author-only decisions** and HotCRP timezone verification left to the authors).

**Preserved untouched:** `dist/submission_package/` (`3/3 OK`), `run/archive_original/` (`12/12 OK`), `dist/cheops27_anon/`, `dist/cheops27_anon_v2/`, `src/erasure/`, and `run/agy_out/unified_manuscript/` (`5,520` raw rows, `53` cells).

---

## Checklist Status Table

| Check | Status | Measured Evidence / Exact Detail |
|---|---|---|
| **Overall Status** | **GO (with local TeX note)** | Every required check for the finalized `dist/cheops27_anon_v3/` package **PASS**es: stale `96/96` replaced with exact verified wording, PDF regenerated, `208/208` archive checksums & byte-identical regeneration verified, `13/13` outer manifest verified. Local host lacks `pdflatex` (native `acmart` compile optional on Overleaf if HotCRP requires TeX-native output); HotCRP cutoff timezone and author-only declarations remain with the authors. |
| **Technical page limit (≤ 6 pages, excl. refs)** | **PASS** | `cheops27_submission_anon_v3.pdf`: **6 pages total** (`5` technical pages + p. `6` References; US Letter `612×792 pt`; numbered pages `1–6`). |
| **Stale `96/96` count removed (p. 5)** | **FIXED / PASS** | Replaced with exact wording: *"Fresh extraction of the anonymized review artifact verified all checksums listed in its manifest and reproduced the archived tables and figures byte-for-byte."* Confirmed `0` occurrences of `96/96` in PDF and source; exact replacement verified in PDF text. |
| **Two-column geometry & margins** | **PASS** | Measured `L=0.750 in`, `R=0.750–0.792 in`, `T=0.994–1.001 in` (text block up to `7.000×8.948 in`, `0.33 in` column gap). |
| **Minimum font size (≥ 10 pt everywhere)** | **FIXED / PASS** | `v2` had `7.07 pt` spans; `v3` measures **`10.05 pt` min** (max `15.49 pt`, **`0` spans `< 10.00 pt`**) across body, inline code, Tables 1–5, captions, References, and page numbers. |
| **Minimum leading (≥ 12 pt)** | **FIXED / PASS** | Measured baseline-to-baseline delta (`n=239` lines `≤ 10.2 pt`): **`min=12.00 pt`, `median=12.00 pt`, `max=15.00 pt`, `0` lines `< 12.00 pt`**. |
| **Figure label size, DPI & grayscale legibility** | **FIXED / PASS** | Both figures regenerated from frozen `5,520` raw rows at `7.00 in` (`300 DPI`), verified `min matplotlib fontsize = 10.00 pt`, placed at `7.00 in` wide (`300` effective DPI, `1.00×` scale → `10.00 pt` min). All `6` color + `6` grayscale rendered pages visually inspected; zero clipping/overlap; series distinguished by hatch, marker, and linestyle. |
| **Embedded fonts & searchable text** | **PASS** | **`10/10`** TrueType subsets embedded (`unembedded=0`); **`12/12`** critical text/numeric tokens found verbatim in extracted PDF text; `0` literal HTML entities. |
| **Redundant claim-summary table removed** | **FIXED / PASS** | `v2` Table 6 removed; full per-window rows and prior claim ledger retained in artifact `results_tables.md`. |
| **Native ACM SIGPLAN LaTeX build** | **BLOCKED (local host)** | No TeX compiler (`pdflatex`/`xelatex`/`lualatex`/`latexmk`) is installed on this host. PDF was rendered via Chrome Headless matching `acmart` SIGPLAN geometry and `10 pt / 12 pt` metrics. *Smallest fix (if TeX-native output is strictly required):* paste `cheops27_manuscript_anon_v3.md` into `cheops27_submission_anon.tex` (`\documentclass[sigplan,10pt,twocolumn,review,anonymous]{acmart}`) on Overleaf/TeX Live and re-run the same font/anonymity audit. |
| **Exact abstract (PDF + `abstract.txt`)** | **FIXED / PASS** | `abstract.txt == prompt` (`True`, `1,012` chars) and normalized PDF p. 1 stream match (`True`). |
| **Claim scope: `640,000 B` `P1` vs `S1` win** | **FIXED / PASS** | Qualified strictly to the **`W1` ascending budget sweep (`seed=17`)** (`1,289` vs `1,487 ms`, `0` evictions); explicitly states `P1 < S1` in **`9/24`** `(seed, schedule, window)` cells at `419,711` logical repair bytes (non-randomized, non-clustered schedules). |
| **Claim scope: `280,992–640,000 B` sweep** | **PASS** | Qualified explicitly to **`W1` ascending, `seed=17`**. |
| **Claim scope: Wiki `11/12` `P0` win** | **FIXED / PASS** | Qualified explicitly to **`419,711` logical repair bytes, `seed=17`, `W1–W3`** (only loss: `W2` clustered `1,467.0` vs `1,429.8 ms`). |
| **Claim scope: `seed=29`** | **PASS** | Scoped strictly to **Wikipedia `S1` vs `P1` only** at `419,711` logical repair bytes. |
| **Logical vs. physical storage & erasure scope** | **PASS** | `B` consistently labeled **logical repair bytes**; physical SQLite file sizes reported separately (Table 4); exactness scoped to frozen post-deployment serving state and single-host process-crash recovery. |
| **References & LateGraph Dec 18, 2026** | **PASS** | **`7/7`** bidirectional citations `[1]–[7]`, **`0` unresolved**. LateGraph verified as Yijin Li & Lexi Zhou, **December 18, 2026** (Medium report + companion GitHub URL) on p. 6. |
| **PGCR attribution & AI disclosure** | **PASS** | Prototype provenance-tracking description matches `nbr_kernel.py` / `provenance_blocks.py` docstrings (kept anonymized for double-blind review; docstrings scrubbed in artifact). Section 6 AI disclosure covers code, tests, experiments, figures, and writing. |
| **Anonymity scan (PDF + sources + archive)** | **PASS** | `0` leaks across `PDF_TEXT`, `PDF_META` (author/creator/producer/subject/keywords stripped), `PDF_URIS` (LateGraph Medium/GitHub + SQLite WAL docs only), `ABSTRACT`, `REFS_BIB`, `TEX_SRC`, `MANUSCRIPT_MD`, and **`189/189`** scanned text files in `cheops27_artifact_anon_v3.tar.gz` (`0` stale `LateGraph 2024`). |
| **Fresh-directory artifact verification** | **PASS** | Extracted `cheops27_artifact_anon_v3.tar.gz` (`1,658,415` B) into `/tmp/cheops27_v3_fresh/`: **`208/208 OK`** (`SHA256SUMS_ANON.txt`); quick check (`experiments.build_unified_artifacts`) regenerated `results_tables.md` (`e6af08615fcfba26...`), `fig_main_four_arm.png` (`e3c4ed3f233e99ad...`), and `fig_timeline_and_bytes.png` (`dd05ecdb2392b52d...`) **byte-identical** to archived originals; boundary + pre-/post-`COMMIT` `SIGKILL` tests: **`3 passed in 1.95s`**. Presentation derivatives stored separately under `figures_v3_presentation/`. |
| **Published deadlines** | **PASS** (dates) / **AUTHOR DECISION** (timezone) | `cheops-workshop.github.io` confirms **January 29, 2027** (abstract) and **February 5, 2027** (paper). Exact cutoff **timezone** could not be verified verbatim from the indexed 2027 HotCRP page — confirm directly on `https://cheops27.hotcrp.com/`. |
| **Author-only submission decisions** | **AUTHOR DECISION** | (1) Author list and order; (2) corresponding author; (3) prior/concurrent submissions & COI declarations (incl. whether to cite PGCR publicly vs. anonymized); (4) who registers and presents (April 19, 2027, Rabat); (5) anonymous hosting link if sharing the artifact during review; (6) HotCRP upload & formal declarations. |

---

## Delivery Manifest (`dist/cheops27_anon_v3/`)

- `cheops27_submission_anon_v3.pdf` (`657,221` B) — 6-page anonymous review PDF (`5` technical + p. `6` References; stale `96/96` removed)
- `abstract.txt` (`1,013` B) — exact HotCRP/PDF abstract
- `cheops27_manuscript_anon_v3.md` — editable manuscript source
- `cheops27_submission_anon.tex` — synced ACM SIGPLAN `acmart` wrapper
- `cheops27_refs_v3.bib` — verified 7-entry BibTeX
- `figures/` — grayscale-safe 10 pt, 300 DPI presentation derivatives (+ grayscale checks)
- `cheops27_artifact_anon_v3.tar.gz` (`1,658,415` B) — scrubbed anonymous review artifact (`208` files)
- `SHA256SUMS_ANON.txt` — manifest of all `208` files inside the tarball
- `preflight_report.txt` — raw automated PDF/font/leading/anonymity output
- `SUBMISSION_PREFLIGHT_V3.md` — this structured handoff report
- `SHA256SUMS_V3.txt` — SHA-256 manifest of all files in `dist/cheops27_anon_v3/`
