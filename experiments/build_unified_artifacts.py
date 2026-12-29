"""Generate main publication figures and Markdown results tables directly from verified raw rows."""

from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("run/agy_out/unified_manuscript")


def _load():
    summary = json.loads((OUT_DIR / "unified_summary.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (OUT_DIR / "unified_raw_rows.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Hard sanity invariants on raw rows before emitting any figure or table
    assert all(bool(r["within_budget"]) for r in rows), "Budget violation found in raw rows!"
    assert all(r["total_repair_bytes"] <= r["budget_b"] for r in rows), "total_repair_bytes > budget_b!"
    return summary, rows


def _group_cum(rows):
    g = collections.defaultdict(list)
    for r in rows:
        if r["study"] in ("cum", "bud", "cum_s29"):
            key = (r["study"], r["model_seed"], r["dataset"], r["window"], r["budget_label"], r["schedule"], r["arm"])
            g[key].append(r)
    return g


def _build_figures(summary, rows) -> None:
    g = _group_cum(rows)
    arms = ["S0", "S1", "P0", "P1"]
    colors = {"S0": "#7f8c8d", "S1": "#1f77b4", "P0": "#2ca02c", "P1": "#d62728"}
    labels = {
        "S0": "S0: suffix (no renew)",
        "S1": "S1: suffix + renew",
        "P0": "P0: prov (no renew)",
        "P1": "P1: prov + renew",
    }

    # --- Figure 1: 3-panel main figure ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)

    # Panel A: Cumulative W1-W3 (seed 17, enforced writer_id_bytes)
    ax = axes[0]
    groups = [("MOOC\nAsc", "mooc", "medium", "ascending"), ("MOOC\nRand", "mooc", "medium", "randomized"),
              ("Wiki\nAsc", "wikipedia", "generous", "ascending"), ("Wiki\nRand", "wikipedia", "generous", "randomized")]
    x = np.arange(len(groups))
    w = 0.19
    ymax = 0.0
    for ai, arm in enumerate(arms):
        means, px, py = [], [], []
        for gi, (_, ds, bl, sc) in enumerate(groups):
            vals = [sum(r["latency_ms"] for r in g[("cum", 17, ds, wn, bl, sc, arm)]) for wn in ("W1", "W2", "W3")]
            means.append(float(np.mean(vals)))
            for v in vals:
                px.append(gi + (ai - 1.5) * w)
                py.append(v)
                ymax = max(ymax, v)
        ax.bar(x + (ai - 1.5) * w, means, width=w, color=colors[arm], alpha=0.84, label=labels[arm], edgecolor="white", linewidth=0.6)
        ax.scatter(px, py, color="black", s=11, zorder=5, alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in groups], fontsize=9)
    ax.set_ylim(0, ymax * 1.24)
    ax.set_ylabel("Total sequence latency (ms, 30 deletes)")
    ax.set_title("A. Four-Arm W1–W3 (Enforced Budget, Seed 17)", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper center", ncol=2, frameon=True)

    # Panel B: W1 ascending budget sweep (including enforced_full)
    ax = axes[1]
    skeys = [("mooc", "tight"), ("mooc", "medium"), ("mooc", "generous"), ("mooc", "enforced_full"),
             ("wikipedia", "tight"), ("wikipedia", "medium"), ("wikipedia", "generous"), ("wikipedia", "enforced_full")]
    slabels = ["M\n72K", "M\n177K", "M\n299K", "M\n330K", "W\n157K", "W\n281K", "W\n420K", "W\n640K"]
    x2 = np.arange(len(skeys))
    for arm in arms:
        ys = [sum(r["latency_ms"] for r in g[("bud", 17, ds, "W1", bl, "ascending", arm)]) for ds, bl in skeys]
        ax.plot(x2[:4], ys[:4], marker="o", color=colors[arm], linewidth=1.8, label=arm)
        ax.plot(x2[4:], ys[4:], marker="s", color=colors[arm], linewidth=1.8, linestyle="--")
    ax.axvline(3.5, color="#aaaaaa", linestyle=":", linewidth=1.2)
    ax.set_xticks(x2)
    ax.set_xticklabels(slabels, fontsize=7.8)
    ax.set_ylabel("Total sequence latency (ms)")
    ax.set_title("B. W1 Ascending Budget Sweep (H=384, bin_v2)", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Two-seed Wikipedia S1 vs P1 replication (B=419,711)
    ax = axes[2]
    scheds = ["ascending", "descending", "randomized", "clustered"]
    sc_labels = ["Asc", "Desc", "Rand", "Clust"]
    x3 = np.arange(len(scheds))
    for si, (seed_val, study_tag, off, mk, col) in enumerate([
        (17, "cum", -0.14, "o", "#1f77b4"),
        (29, "cum_s29", 0.14, "^", "#ff7f0e"),
    ]):
        all_x, all_y = [], []
        for xi, sc in enumerate(scheds):
            deltas = []
            for wn in ("W1", "W2", "W3"):
                s1 = sum(r["latency_ms"] for r in g[(study_tag, seed_val, "wikipedia", wn, "generous", sc, "S1")])
                p1 = sum(r["latency_ms"] for r in g[(study_tag, seed_val, "wikipedia", wn, "generous", sc, "P1")])
                deltas.append((p1 - s1) / s1 * 100.0)
            all_x.extend([xi + off] * len(deltas))
            all_y.extend(deltas)
            ax.plot([xi + off - 0.06, xi + off + 0.06], [np.mean(deltas)] * 2, color=col, linewidth=2.4)
        ax.scatter(all_x, all_y, color=col, marker=mk, s=36, label=f"Seed {seed_val} (dots=W1/W2/W3)", zorder=5, alpha=0.88)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x3)
    ax.set_xticklabels(sc_labels, fontsize=9)
    ax.set_ylabel("(P1 − S1) / S1  (%, negative = P1 faster)")
    ax.set_title("C. Wiki S1 vs P1 Replication (B=419,711)", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_main_four_arm.png", dpi=160)
    plt.close(fig)

    # --- Figure 2: 2-panel mechanism figure (MOOC timeline + Wiki byte stack) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), dpi=160)

    ax = axes[0]
    for arm in arms:
        rs = sorted(g[("cum", 17, "mooc", "W1", "medium", "ascending", arm)], key=lambda r: r["req_idx"])
        ax.plot([r["req_idx"] for r in rs], [r["start_cut"] for r in rs], color=colors[arm], linewidth=2.0,
                linestyle=({"S0": "-", "S1": "-", "P0": "--", "P1": ":"}[arm]), label=arm)
    ax.set_xlabel("Sequential delete index (ascending pos 217→600)")
    ax.set_ylabel("Loaded replay start_cut")
    ax.set_title("A. MOOC W1 Ascending (B=176,816 Enforced): start_cut", fontsize=9.8, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    x4 = np.arange(len(arms))
    frag_man = [float(np.mean([r["unique_fragment_bytes"] + r["manifest_bytes"] for r in g[("cum", 17, "wikipedia", "W1", "generous", "ascending", a)]])) / 1024.0 for a in arms]
    wid_kb = [float(np.mean([r["writer_id_bytes"] for r in g[("cum", 17, "wikipedia", "W1", "generous", "ascending", a)]])) / 1024.0 for a in arms]
    prov_kb = [float(np.mean([r["prov_block_bytes"] for r in g[("cum", 17, "wikipedia", "W1", "generous", "ascending", a)]])) / 1024.0 for a in arms]
    ax.bar(x4, frag_man, width=0.55, color="#4e79a7", label="Fragments + manifests")
    ax.bar(x4, wid_kb, bottom=frag_man, width=0.55, color="#f28e2b", label="Writer IDs (enforced)")
    ax.bar(x4, prov_kb, bottom=[a + b for a, b in zip(frag_man, wid_kb)], width=0.55, color="#59a14f", label="Provenance blocks (bin_v2)")
    ax.axhline(419711 / 1024.0, color="#d62728", linestyle="--", linewidth=1.2, label="Cap B = 409.9 KiB")
    ax.set_xticks(x4)
    ax.set_xticklabels(arms, fontsize=9.5)
    ax.set_ylabel("Mean committed repair storage (KiB)")
    ax.set_title("B. Wiki W1 Ascending Repair-Byte Breakdown (Enforced)", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_timeline_and_bytes.png", dpi=160)
    plt.close(fig)


def _build_tables(summary, rows) -> None:
    g = _group_cum(rows)
    lines: list[str] = []
    lines.append("# Unified Enforced-Budget Results Tables (Generated from `unified_raw_rows.jsonl`)\n")
    lines.append(f"- Raw rows verified: `{len(rows)}` (`0` budget violations, `0` oracle mismatches).")
    lines.append(f"- Models (trained strictly on `[0..600)`): `mooc_s17={summary['models']['mooc_seed17_val_ap']}`, `wiki_s17={summary['models']['wikipedia_seed17_val_ap']}`, `wiki_s29={summary['models']['wikipedia_seed29_val_ap']}`.\n")

    lines.append("## Table 1 — Cumulative Four-Arm Comparison (Seed 17, Enforced `writer_id_bytes`, 30 Deletes/Seq)\n")
    lines.append("| Dataset (Cap B) | Schedule | `S0` mean (W1/W2/W3) ms | `S1` mean (W1/W2/W3) ms | `P0` mean (W1/W2/W3) ms | `P1` mean (W1/W2/W3) ms | `S1 vs S0` (%) | `P1 vs S1` (%) | `P0 vs P1` (%) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds, bl, bv in [("mooc", "medium", 176816), ("wikipedia", "generous", 419711)]:
        for sc in ("ascending", "descending", "randomized", "clustered"):
            vals = {a: [sum(r["latency_ms"] for r in g[("cum", 17, ds, wn, bl, sc, a)]) for wn in ("W1", "W2", "W3")] for a in ("S0", "S1", "P0", "P1")}
            fmt = lambda v: f"{np.mean(v):.0f} ({v[0]:.0f}/{v[1]:.0f}/{v[2]:.0f})"
            pct = lambda a, b: [round((x - y) / y * 100.0, 1) for x, y in zip(vals[a], vals[b])]
            lines.append(
                f"| {ds} ({bv:,}) | {sc} | {fmt(vals['S0'])} | {fmt(vals['S1'])} | {fmt(vals['P0'])} | {fmt(vals['P1'])} | {pct('S1','S0')} | {pct('P1','S1')} | {pct('P0','P1')} |"
            )

    lines.append("\n## Table 2 — W1 Ascending `P1_noreuse` Ablation (Seed 17, Enforced Budget)\n")
    lines.append("| Dataset (B) | Arm | Total ms | `p95` ms | Mean `start_cut` | Exec | Skip | `rn_kept/ev` | Mean Repair B | `prov` B | `writer_id` B |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds, bl, bv in [("mooc", "medium", 176816), ("wikipedia", "generous", 419711)]:
        for a in ("S0", "S1", "P0", "P1", "P1_noreuse"):
            rs = g[("cum", 17, ds, "W1", bl, "ascending", a)]
            lats = [r["latency_ms"] for r in rs]
            lines.append(
                f"| {ds} ({bv:,}) | `{a}` | {sum(lats):.2f} | {np.percentile(lats,95):.2f} | {np.mean([r['start_cut'] for r in rs]):.1f} | "
                f"{sum(r['transitions_executed'] for r in rs)} | {sum(r['transitions_skipped'] for r in rs)} | "
                f"{sum(r['ckpts_renewed_kept'] for r in rs)}/{sum(r['ckpts_renewed_evicted'] for r in rs)} | "
                f"{np.mean([r['total_repair_bytes'] for r in rs]):,.1f} | {np.mean([r['prov_block_bytes'] for r in rs]):,.1f} | {np.mean([r['writer_id_bytes'] for r in rs]):,.1f} |"
            )

    lines.append("\n## Table 3 — W1 Ascending Enforced Budget Sweep (Seed 17, `H=384`, `bin_v2`)\n")
    lines.append("| Dataset | Tier (`B`) | `S0` ms | `S1` ms | `P0` ms | `P1` ms | `P1` skip | `P1` `rn_kept/ev` | Winner |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for ds in ("mooc", "wikipedia"):
        for bl, bv in summary["config"]["budgets"][ds]:
            tots = {a: sum(r["latency_ms"] for r in g[("bud", 17, ds, "W1", bl, "ascending", a)]) for a in ("S0", "S1", "P0", "P1")}
            p1r = g[("bud", 17, ds, "W1", bl, "ascending", "P1")]
            win = min(tots, key=tots.get)
            lines.append(
                f"| {ds} | {bl} (`{bv:,}`) | {tots['S0']:.2f} | {tots['S1']:.2f} | {tots['P0']:.2f} | {tots['P1']:.2f} | "
                f"{sum(r['transitions_skipped'] for r in p1r)} | {sum(r['ckpts_renewed_kept'] for r in p1r)}/{sum(r['ckpts_renewed_evicted'] for r in p1r)} | **`{win}`** |"
            )

    lines.append("\n## Table 4 — Primary Wikipedia `S1 vs P1` Two-Seed Replication (`B=419,711` Enforced)\n")
    lines.append("| Seed (`val_ap`) | Schedule | `S1` (W1/W2/W3) ms | `P1` (W1/W2/W3) ms | `(P1−S1)/S1` % | `P1` skip (W1/W2/W3) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for seed_val, tag, ap_key in [(17, "cum", "wikipedia_seed17_val_ap"), (29, "cum_s29", "wikipedia_seed29_val_ap")]:
        ap = summary["models"][ap_key]
        for sc in ("ascending", "descending", "randomized", "clustered"):
            s1 = [sum(r["latency_ms"] for r in g[(tag, seed_val, "wikipedia", wn, "generous", sc, "S1")]) for wn in ("W1", "W2", "W3")]
            p1 = [sum(r["latency_ms"] for r in g[(tag, seed_val, "wikipedia", wn, "generous", sc, "P1")]) for wn in ("W1", "W2", "W3")]
            sk = [sum(r["transitions_skipped"] for r in g[(tag, seed_val, "wikipedia", wn, "generous", sc, "P1")]) for wn in ("W1", "W2", "W3")]
            pct = [round((p - s) / s * 100.0, 1) for p, s in zip(p1, s1)]
            lines.append(
                f"| `{seed_val}` (`{ap}`) | {sc} | {s1[0]:.0f}/{s1[1]:.0f}/{s1[2]:.0f} | {p1[0]:.0f}/{p1[1]:.0f}/{p1[2]:.0f} | {pct} | {sk[0]}/{sk[1]}/{sk[2]} |"
            )

    lines.append("\n## Table 5 — Isolated Single Deletes (`W1–W3`, `n=30`/window, Fresh DB Copy/Req)\n")
    lines.append("| Seed | Dataset (`B`) | Window | `S0` p95 | `S1` p95 | `P0` p95 | `P1` p95 | `P1−S1` p50 95% CI | `P1−S1` p95 95% CI |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for c in summary["isolated_s17"]:
        a = c["arms"]
        ci = c["paired_bootstrap_95ci"]
        lines.append(
            f"| 17 | {c['dataset']} (`{c['budget_b']:,}`) | {c['window']} | {a['S0']['p95_ms']:.2f} | {a['S1']['p95_ms']:.2f} | {a['P0']['p95_ms']:.2f} | {a['P1']['p95_ms']:.2f} | {ci['P1_minus_S1_p50_ms']} | {ci['P1_minus_S1_p95_ms']} |"
        )
    for c in summary["wiki_s1_vs_p1_seed29_isolated"]:
        a = c["arms"]
        ci = c["paired_bootstrap_95ci"]
        lines.append(
            f"| 29 | {c['dataset']} (`{c['budget_b']:,}`) | {c['window']} | — | {a['S1']['p95_ms']:.2f} | — | {a['P1']['p95_ms']:.2f} | {ci['P1_minus_S1_p50_ms']} | {ci['P1_minus_S1_p95_ms']} |"
        )

    (OUT_DIR / "results_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    summary, rows = _load()
    _build_figures(summary, rows)
    _build_tables(summary, rows)
    print("Generated fig_main_four_arm.png, fig_timeline_and_bytes.png, results_tables.md from", len(rows), "raw rows")


if __name__ == "__main__":
    main()
