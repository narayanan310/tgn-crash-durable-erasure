# Pass 2 — Preregistered Experiment Protocol & Invariant Contract

**Status:** Preregistered *before* implementing Pass 3 or executing Pass 4.  
**Target repo:** `narayanan310/tgn-crash-durable-erasure` (`HEAD 49e80540c2eb6df7c3e3c3d2ebd676d09350d492` + local dirty merge).  
**Input audit:** [evidence_ledger.md](file:///Users/varshinisubramanian/Desktop/DP/docs/evidence_ledger.md).  
**Model & codec frozen:** `FrozenNbrTGNKernel` (`memory_dim=8`, `top_k=3`, `proj_feat_dim=min(8, raw_feature_dim)`, `epochs=3`, `seed=17`, trained strictly on `[0..600)`), `PGB2` (`bin_v2`) block codec for provenance arms (with `json_v1` kept readable). No kernel or learned admission changes.

---

## 1. Minimum Causal Comparison Matrix

| Arm | `checkpoint_refresh` | `provenance_enabled` | `reuse_enabled` | `provenance_budget_frac` | Purpose |
|---|---|---|---|---:|---|
| **S0** | `False` | `False` | `False` | `0.0` | Existing `suffix_replay` baseline (retires checkpoints `>= earliest_pos`, no renewal) |
| **S1** | `True` | `False` | `False` | `0.0` | **Fair checkpoint-only baseline** (renews eligible checkpoints during delete replay) |
| **P0** | `False` | `True` | `True` | `0.6` *(or matched cap)* | Existing `provenance_blocks` without deletion-time checkpoint renewal |
| **P1** | `True` | `True` | `True` | `0.6` *(or matched cap)* | Budgeted provenance block reuse with **identical** renewal opportunity as S1 |
| **P1_noreuse** *(ablation)* | `True` | `True` | `False` | `0.6` | Same trace/patch persistence & renewal rule as P1, patch application disabled |

**Key causal contrasts:**
- `S0 → S1`: Effect of giving checkpoint-only replay deletion-time checkpoint renewal.
- `P0 → P1`: Effect of the same renewal policy change when provenance blocks are enabled.
- **`S1 vs P1`**: **Primary deployment comparison** under matched total storage budget `B` and matched durability.
- `P1_noreuse vs P1`: Narrow ablation isolating what patch application saves while trace construction, serialization, and renewal overhead remain charged.

**Budget parity rule:** All deployment arms (`S0, S1, P0, P1`) receive the exact same total byte budget `B`, mandatory-state rules, and eligible checkpoint boundaries. Checkpoint-only arms (`S0, S1`) may spend all optional bytes on checkpoints. Every mutation records both `total_repair_bytes` (legacy formula) and **separate `writer_id_bytes`** (`prov_writer_ids` + `prov_manifest_writer_ids` estimated row bytes, addressing the gap flagged in Pass 1!) plus unused capacity `B - total_repair_bytes`.

---

## 2. Exact Checkpoint Renewal Contract

During `delete()`, as `plan_nbr_block_repair` advances chronologically from `start_cut` to `head_position`:

1. **Eligibility rule:** A cut `c` is eligible for renewal iff:
   - `c > start_cut` and `c < head_position`,
   - `c % checkpoint_interval == 0` (same schedule as `append()`),
   - `c` was reached strictly from surviving admitted events up to `c` using only information available at the current request (no future-request lookahead),
   - `c` aligns to the end of a completed block `hi` (`block_span(bid, L) = (bid*L+1, (bid+1)*L)`). When `checkpoint_interval == L == 64`, every scheduled cut is exactly a block upper bound `hi`.
2. **Interior-cut rule (shared across all arms):** If `checkpoint_interval` does not align with `L` and a reused block skips an interior scheduled cut `c` (`lo <= c < hi`), **do NOT synthesize an interior checkpoint from a block patch** (a block patch contains only end-of-block state, not interior state). Omit unaligned interior cuts under this single rule; an explicit regression verifies reused blocks never emit interior checkpoints.
3. **Materialization & atomic publication:**
   - Capture the complete candidate `(memories, timestamps, writer_ids)` snapshot at eligible cut `c` into an in-memory staging list during repair.
   - Inside the existing single SQLite write transaction (after deleting target rows, writing tombstones, and writing `new_head_mid`), write staged checkpoints with `kind="checkpoint"`, `cut=c`, `epoch=new_epoch`, and save `prov_manifest_writer_ids(mid, wids)`.
   - Never relabel an affected old checkpoint (`cut >= earliest_pos`) as current. Old pre-target checkpoints (`cut <= earliest_pos - 1`) remain valid because their prefix is unaffected by every target in the request.
   - Run the existing deterministic budget enforcer (`enforce_prov_budget` / `enforce_budget`) before commit so committed state strictly satisfies `total_repair_bytes <= B`. Mandatory state (`service_state`, anchor manifest + fragments, receipts, `new_head_mid` fallback policy) is always retained.
   - If budget pressure evicts a newly staged optional checkpoint, eviction is deterministic (FIFO oldest non-anchor checkpoint first; for `provenance_blocks`, `prov_cap = int(optional_cap * provenance_budget_frac)` enforced identically).
4. **Synchronous cost charging:** Snapshot serialization, writer-ID writes, eviction, and SQLite commit time are all timed inside the deleting request's end-to-end stopwatch. No background thread or deferred maintenance.
5. **No crash-safety weakening:** Staged checkpoints live only inside the uncommitted SQLite transaction until `COMMIT` publishes `new_epoch`, `head_manifest_id`, `prov_writer_ids`, `prov_blocks`, and the deletion receipt atomically. A pre-commit `SIGKILL` leaves the old generation intact; a post-commit `SIGKILL` recovers the new generation including all committed renewed checkpoints and blocks.

---

## 3. Experimental Regimes & Replication Plan

- **Freeze `H = 384`**, `L = 64`, `checkpoint_interval = 64`, `shard_size = 32`, `top_k = 3`, `anchor_rollover_chunk = 1_000_000`.
- **Non-overlapping chronological windows** (zero train/val/pilot leakage into held-out):
  - Train/Val: `[0..600)` (strictly frozen)
  - Pilot (tuning/sanity only — excluded from held-out claims): `[600..1200)`
  - Held-out **W1**: `[1200..1800)`
  - Held-out **W2**: `[1800..2400)`
  - Held-out **W3**: `[2400..3000)`
- **Phase order (per author guidance):**
  1. **First discriminating probe (pilot/W1):** MOOC cumulative ascending (`S0 vs S1` + `P0, P1`) and Wikipedia sparse (`S1 vs P1`). Check immediately whether renewal explains the MOOC gap!
  2. **Full 4-arm (+ `P1_noreuse` on W1 key cells) matched study:**
     - **Cumulative stateful sequences** (`30` sequential deletes each, identical initial DB restored per arm, counterbalanced arm order across windows):
       - **Ascending targets** (reproduces starvation regime)
       - **Descending targets** (repeatedly invalidates full suffix, tests renewal when later cuts get wiped)
       - **Randomized targets** (fixed seeded permutation)
       - **Clustered burst** (all targets inside 1–2 contiguous blocks)
     - **Isolated single deletes** (`30` paired targets per window, fresh DB copy per request) on Wikipedia generous (`419,711 B`) and MOOC medium (`176,816 B`).
  - **Budget sweep** (fixed `H=384`): MOOC tight (`72,008 B`), medium (`176,816 B`), generous (`299,479 B`); Wikipedia tight (`156,560 B`), medium (`280,992 B`), generous (`419,711 B`).

---

## 4. Outcomes & Statistical Analysis

- **Primary outcomes (preregistered):**
  1. **Cumulative sequences:** Total durable sequence latency (`sum(latency_ms)` across the 30 deletes) and sequence-level `p95` latency (`ms`).
  2. **Isolated single deletes:** Matched-cap `p95` difference (`P1 - S1` ms) and `p50` difference.
- **Secondary / mechanistic outcomes:**
  - `actual_start_cut`, `candidate_ckpt_cuts`, `ckpts_retired`, `ckpts_renewed`
  - `transitions_executed`, `transitions_skipped`, `blocks_reused`, `blocks_replayed`, `blocks_invalid`
  - `selector_validation_ms`, `model_forward_ms` (separated from pure trace/build overhead!), `patch_build_ms`, `checkpoint_io_ms`, `commit_ms`
  - `total_repair_bytes`, `prov_block_bytes`, `manifest_bytes`, `unique_fragment_bytes`, `writer_id_bytes` (reported separately!), `unused_budget_bytes`
  - Exactness (`compare_nbr_states` bitwise `0.0` vs independent `nbr_oracle.py`) and crash/restart verification.
- **Unit of inference:**
  - For **stateful cumulative sequences**, each sequence is dependent across requests — **never** bootstrap individual requests inside a sequence as i.i.d. Report per-window/per-sequence totals directly and pair across arms by `(window, schedule)` (`n=3` windows: report all 3 individual deltas + mean/range honestly as limited replication, NOT asymptotic p-values!).
  - For **isolated single deletes** (fresh DB reset per request), report paired request-level bootstrap 95% CIs (`2,000` resamples) *per window*, plus across-window consistency across W1/W2/W3.
- **Run-order detection & stopping rule:** Counterbalance arm order across W1/W2/W3 (`(S0,S1,P0,P1)`, `(P1,P0,S1,S0)`, `(S1,P1,S0,P0)`). Stop once W1–W3 complete cleanly with zero correctness failures; do not cherry-pick or drop negative cells.

---

## 5. Proof Sketch & Adversarial Counterexamples

**Invariant:** After every committed delete producing `new_epoch`, every valid checkpoint `m` (`kind in {"anchor", "checkpoint"}`) with `m.cut` has `(memories, timestamps, writer_ids)` bitwise identical to `independent_nbr_replay` over all surviving admitted events with `position <= m.cut`. Every valid `prov_blocks` record with `epoch == new_epoch` matches the exact counterfactual execution over its span `[lo, hi]`.

| Hazard / Counterexample | Failure Mode if Naive | Required Invariant / Mitigation |
|---|---|---|
| **1. Rolling anchor** | Deleting/renewing past an advancing anchor leaves stale `prov_blocks` or checkpoints below `anchor_cut` | Only renew `c > start_cut >= anchor_cut`; anchor rollover retires checkpoints `<= new_anchor_cut` and prunes blocks with `span_lo <= new_anchor_cut`. |
| **2. Two overlapping deletes** | Delete 1 renews checkpoint at `cut=256`; Delete 2 targets `pos=200` (`< 256`) | Delete 2 chooses `start_cut <= 199` (`192`), retires `cut=256` inside the atomic transaction, and never reuses it. |
| **3. Event-prefix & selector equivalence** | Reusing block `b` when a deleted event before `b` changed a top-`k` neighbor refill inside `b` | `_validate_block_record` reissues every recorded selector `(ev_pos, nid, k, edge_type)` against the candidate surviving prefix (incl. empty `()`). |
| **4. Writer IDs** | Checkpoint renewed without `prov_manifest_writer_ids` silently loads stale writer IDs or skips | Always save `prov_manifest_writer_ids(mid, wids)` inside the same transaction; `service.py` ignores any checkpoint missing exact `num_nodes` writer IDs. |
| **5. Stale snapshots / unaligned interior cut** | Reused block `b` `[193..256]` synthesizes an interior checkpoint at `224` using stale state or end-of-block patch | Never emit a checkpoint inside a reused block; emit checkpoints only at exact verified prefix states reached chronologically at `c == hi` (or exact event cut during replay). |
| **6. Budget exhaustion** | Renewing checkpoints pushes `total_repair_bytes > B` | Enforce `enforce_prov_budget` / `enforce_budget` *after* staging renewed checkpoints inside the transaction; evict optional checkpoints/blocks deterministically; never commit above `B` (except infeasible mandatory state raising `BudgetInfeasibleError`). |
| **7. Post-commit lost reply (`SIGKILL`)** | Process dies after `COMMIT` containing renewed checkpoints + updated `prov_blocks`, before replying | Restart opens recovered `new_epoch`, finds consistent renewed checkpoints/blocks, returns saved deletion receipt on identical retry, and matches independent oracle bitwise. |
| **8. Pre-commit crash (`SIGKILL`)** | Process dies mid-transaction after inserting renewed checkpoints | SQLite rollback leaves zero orphan renewed checkpoints; old generation stays intact and matches oracle with target retained. |

---

## 6. Falsification Criteria

The claim *"provenance blocks add meaningful latency value beyond fair checkpoint renewal"* is **refuted** for a workload regime if:
1. `S1` matches or beats `P1` on sequence total time and `p95` across W1–W3 (`P1 - S1 >= 0` across matched `B`), OR
2. Any apparent `P1 < S1` advantage disappears when `S1` and `P1` hold equal checkpoint budgets/cuts, meaning it came purely from checkpoint placement/retention rather than skipped block computation.

Conversely, provenance earns a scoped performance claim **only** where `P1` consistently beats `S1` across multiple independent windows with verified `transitions_skipped > 0`, exact oracle match, and full budget compliance.
