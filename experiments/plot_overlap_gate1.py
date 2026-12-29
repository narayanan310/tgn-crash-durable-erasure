"""Generate the single Gate 1 summary figure directly from verified JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("run/agy_out/overlap_gate1")
PREFIX_JSON = OUT_DIR / "gate1_prefix_check.json"
FIG_PATH = OUT_DIR / "gate1_overlap_and_overhead.png"


def main() -> None:
    data = json.loads(PREFIX_JSON.read_text(encoding="utf-8"))
    f18 = data["full_18_fixed_view"]
    split = data["p0_static_split_diagnostic"]

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.0, 1.38]}
    )

    # ------------------------------------------------------------------
    # Panel A: Full 18-item fixed-view saved transitions (head=600, N=30)
    # ------------------------------------------------------------------
    # Note: ascending & randomized share the exact same 30 single-target views from head=600
    a_cases = [
        ("Wiki 419.7K\n(asc & rand)", f18[0]),
        ("Wiki 281.0K\n(asc)", f18[2]),
        ("MOOC 176.8K\n(asc & rand)", f18[3]),
    ]
    series = [
        ("OPT_fixed (18)", "opt_fixed_18", "#1b4332", ""),
        ("best_prov_only (9)", "best_prov_only_9", "#40916c", "//"),
        ("best_ckpt_only (9)", "best_ckpt_only_9", "#74c69d", ".."),
        ("marginal_greedy (18)", "marginal_greedy_18", "#2d6a8c", "xx"),
        ("standalone_greedy (18)", "standalone_greedy_18", "#b5b5b5", "\\\\"),
    ]
    x = np.arange(len(a_cases))
    w = 0.165
    for idx, (label, key, color, hatch) in enumerate(series):
        vals = [c[1][key]["saved"] / 1000.0 for c in a_cases]
        offset = (idx - 2.0) * w
        bars = ax_a.bar(
            x + offset, vals, width=w * 0.94, label=label,
            color=color, edgecolor="#222222", linewidth=0.55, hatch=hatch,
        )
        # Compact annotation on OPT_fixed for headroom vs best single mechanism
        if key == "opt_fixed_18":
            for gi, bar in enumerate(bars):
                hdr = a_cases[gi][1]["opt_headroom_over_best_single_pct"]
                tag = f"+{hdr:.1f}%" if hdr > 0 else "0.0%"
                ax_a.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.25,
                    tag,
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                    color="#8c1d18" if hdr < 10.0 else "#1b4332",
                )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([c[0] for c in a_cases])
    ax_a.set_ylabel("Distinct transitions saved (thousands)")
    ax_a.set_ylim(0, 18.8)
    ax_a.grid(axis="y", linestyle=":", alpha=0.55, color="#888888")
    ax_a.set_axisbelow(True)
    ax_a.set_title("A. Full 18-Item Fixed-View Ceiling (vs. 10% GO bar)\nHeadroom labels compare OPT_fixed to max(prov9, ckpt9)")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

    # ------------------------------------------------------------------
    # Panel B: Live cumulative latency decomposition (non-overlapping!)
    # renewal_io_ms is nested inside commit_ms -> plot commit_excl_renewal
    # ------------------------------------------------------------------
    arm_order = [
        ("S1", "S1"),
        ("P0_frac0.6", "P0\n0.6"),
        ("P0_frac1.0", "P0\n1.0"),
        ("P1_frac0.6", "P1\n0.6"),
    ]
    case_labels = [
        "Wiki 419.7K\nasc",
        "Wiki 419.7K\nrand",
        "Wiki 281.0K\nasc",
        "MOOC 176.8K\nasc",
        "MOOC 176.8K\nrand",
    ]
    bar_x = []
    bar_meta = []
    pos = 0.0
    group_centers = []
    for ci, sd in enumerate(split):
        g_start = pos
        for ak, albl in arm_order:
            bar_x.append(pos)
            bar_meta.append((sd["arms"][ak], albl, ak))
            pos += 1.0
        group_centers.append((g_start + pos - 1.0) / 2.0)
        pos += 0.85

    bx = np.array(bar_x)
    trans_vals = np.array([m[0]["sum_trans_or_trace_ms"] for m in bar_meta])
    val_pat_vals = np.array([m[0]["sum_val_ms"] + m[0]["sum_patch_build_ms"] for m in bar_meta])
    rn_vals = np.array([m[0]["sum_renewal_io_ms"] for m in bar_meta])
    com_excl_vals = np.array([max(0.0, m[0]["sum_commit_ms"] - m[0]["sum_renewal_io_ms"]) for m in bar_meta])
    known = trans_vals + val_pat_vals + rn_vals + com_excl_vals
    other_vals = np.array([max(0.0, m[0]["total_ms"] - known[i]) for i, m in enumerate(bar_meta)])

    bw = 0.80
    b1 = ax_b.bar(bx, trans_vals, width=bw, color="#264653", edgecolor="#222222", linewidth=0.45, label="Replay / trace")
    b2 = ax_b.bar(bx, val_pat_vals, width=bw, bottom=trans_vals, color="#2a9d8f", edgecolor="#222222", linewidth=0.45, hatch="//", label="Validation + patch")
    b3 = ax_b.bar(bx, rn_vals, width=bw, bottom=trans_vals + val_pat_vals, color="#e9c46a", edgecolor="#222222", linewidth=0.45, hatch="..", label="Renewal I/O (nested)")
    b4 = ax_b.bar(bx, com_excl_vals, width=bw, bottom=trans_vals + val_pat_vals + rn_vals, color="#d66853", edgecolor="#222222", linewidth=0.45, hatch="xx", label="Commit excl. renewal")
    b5 = ax_b.bar(bx, other_vals, width=bw, bottom=trans_vals + val_pat_vals + rn_vals + com_excl_vals, color="#cfcfcf", edgecolor="#222222", linewidth=0.45, label="Scan / index / misc")

    # Small arm tags inside/below tick baseline and rn_ev callouts on P1/S1 bars where rn_ev > 0
    for i, (arm_d, albl, ak) in enumerate(bar_meta):
        short = "S1" if ak == "S1" else ("P0(0.6)" if ak == "P0_frac0.6" else ("P0(1.0)" if ak == "P0_frac1.0" else "P1(0.6)"))
        ax_b.text(bx[i], -62, short, ha="center", va="top", fontsize=5.6, color="#333333", rotation=45)
        if arm_d["total_rn_ev"] > 0:
            ax_b.text(
                bx[i], arm_d["total_ms"] + 40,
                f"ev={arm_d['total_rn_ev']}",
                ha="center", va="bottom", fontsize=5.8, color="#8c1d18", fontweight="bold",
            )

    ax_b.set_xticks(group_centers)
    ax_b.set_xticklabels(case_labels, fontsize=7.6)
    ax_b.tick_params(axis="x", pad=26)
    ax_b.set_ylabel("Total latency over 30 sequential deletes (ms)")
    ax_b.set_ylim(0, 3000)
    ax_b.grid(axis="y", linestyle=":", alpha=0.55, color="#888888")
    ax_b.set_axisbelow(True)
    ax_b.set_title("B. Live Cumulative Replay: Renewal Churn & Static 0.6 Cap\n(P0(0.6)/P0(1.0) = prov_frac 0.6 / 1.0; ev = renewed ckpts evicted)")
    ax_b.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_PATH}", flush=True)


if __name__ == "__main__":
    main()
