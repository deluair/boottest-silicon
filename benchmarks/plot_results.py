"""Generate publication-quality benchmark figure `assets/benchmark_boottest.png`.

Reads real measured JSON from `benchmarks/results_stata_m4.json` (same-machine Apple M4
head-to-head vs StataNow 19.5 SE boottest 4.5.5) and `benchmarks/results_apple_m5.json`
(Apple M5 interleaved 5-way comparison: Raw ARM64+NEON, Specialized K<=6 C -O3 1-core,
Generic runtime-K C -O3 1-core, C -O3 MT, Python NumPy).
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
M4_JSON = REPO_ROOT / "benchmarks" / "results_stata_m4.json"
M5_JSON = REPO_ROOT / "benchmarks" / "results_apple_m5.json"
OUT_PNG = REPO_ROOT / "assets" / "benchmark_boottest.png"


def main() -> None:
    m4 = json.loads(M4_JSON.read_text(encoding="utf-8"))
    m5 = json.loads(M5_JSON.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#F8FAFC",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=220)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.20, wspace=0.22)

    # Colorblind-safe palette
    c_arm = "#0F6B5E"  # Deep teal (Raw ARM64+NEON)
    c_ck6 = "#1D4ED8"  # Royal blue (Specialized K<=6 C -O3 1-core)
    c_cgen = "#64748B"  # Slate (Generic runtime-K C -O3 1-core)
    c_cmt = "#7C3AED"  # Violet (Specialized C -O3 multi-core; serial on exact)
    c_py = "#D97706"  # Amber (Python NumPy)
    c_st = "#B84A39"  # Brick red (StataNow SE boottest)

    workloads = ["nlsw88_exact_4096", "portwatch_80k_b9999", "portwatch_80k_b99999"]
    labels = [
        "nlsw88 (N=1,855, G=12)\nExact 2^12 = 4,096 Gray",
        "PortWatch 80k (G=28)\nB = 9,999 Rademacher",
        "PortWatch 80k (G=28)\nB = 99,999 Rademacher",
    ]
    x = np.arange(len(workloads))
    w = 0.16

    # ---------------- Panel A: Same-Machine Apple M4 End-to-End vs StataNow SE ----------------
    m4_arm = [m4["workloads"][k]["silicon_arm64"]["e2e_median_ms"] for k in workloads]
    m4_ck6 = [m4["workloads"][k]["c_o3_k6_1core"]["e2e_median_ms"] for k in workloads]
    m4_cgen = [m4["workloads"][k]["c_o3_generic_1core"]["e2e_median_ms"] for k in workloads]
    m4_cmt = [m4["workloads"][k]["c_o3_mt"]["e2e_median_ms"] for k in workloads]
    m4_st = [m4["workloads"][k]["stata_boottest"]["e2e_median_ms"] for k in workloads]

    b1 = ax1.bar(x - 2.0 * w, m4_arm, w, label="Raw ARM64+NEON (16.25 KiB, 1-core)", color=c_arm, zorder=3)
    b2 = ax1.bar(x - 1.0 * w, m4_ck6, w, label="Specialized K<=6 C -O3 (1-core)", color=c_ck6, zorder=3)
    b3 = ax1.bar(x + 0.0 * w, m4_cgen, w, label="Generic runtime-K C -O3 (1-core)", color=c_cgen, zorder=3)
    b4 = ax1.bar(x + 1.0 * w, m4_cmt, w, label="C -O3 multi-core (serial on exact)", color=c_cmt, zorder=3)
    b5 = ax1.bar(x + 2.0 * w, m4_st, w, label="StataNow 19.5 SE boottest 4.5.5", color=c_st, zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(0.8, 2600)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylabel("End-to-End Subprocess Median Latency (ms, log scale)", fontweight="bold", color="#1E293B")
    ax1.set_title(
        "A. Same-Machine Apple M4: End-to-End vs. Live StataNow SE",
        fontsize=10.6,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#94A3B8", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bars in (b1, b2, b3, b4, b5):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.0f}" if h >= 100 else (f"{h:.1f}" if h >= 10 else f"{h:.2f}")
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.13,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.7,
                fontweight="bold",
                color="#1E293B",
            )

    for idx in range(len(workloads)):
        sp = m4_st[idx] / m4_arm[idx]
        ax1.text(
            x[idx],
            1450,
            f"{sp:.0f}x faster e2e vs. Stata",
            ha="center",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color=c_arm,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ECFDF5", "edgecolor": "#0F6B5E", "lw": 0.9},
        )

    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=7.6)

    # ---------------- Panel B: Apple M5 Interleaved Compute-Only Latency ----------------
    m5_arm = [m5["workloads"][k]["silicon_arm64"]["compute_median_ms"] for k in workloads]
    m5_ck6 = [m5["workloads"][k]["c_o3_k6_1core"]["compute_median_ms"] for k in workloads]
    m5_cgen = [m5["workloads"][k]["c_o3_generic_1core"]["compute_median_ms"] for k in workloads]
    m5_cmt = [m5["workloads"][k]["c_o3_mt"]["compute_median_ms"] for k in workloads]
    m5_py = [m5["workloads"][k]["python_numpy"]["compute_median_ms"] for k in workloads]

    p1 = ax2.bar(x - 2.0 * w, m5_arm, w, label="Raw ARM64+NEON (1-core)", color=c_arm, zorder=3)
    p2 = ax2.bar(x - 1.0 * w, m5_ck6, w, label="Specialized K<=6 C -O3 (1-core)", color=c_ck6, zorder=3)
    p3 = ax2.bar(x + 0.0 * w, m5_cgen, w, label="Generic runtime-K C -O3 (1-core)", color=c_cgen, zorder=3)
    p4 = ax2.bar(x + 1.0 * w, m5_cmt, w, label="C -O3 multi-core (serial on exact)", color=c_cmt, zorder=3)
    p5 = ax2.bar(x + 2.0 * w, m5_py, w, label="Python NumPy (vectorized)", color=c_py, zorder=3)

    ax2.set_yscale("log")
    ax2.set_ylim(0.03, 140)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_ylabel("Compute-Only Median Latency (ms, log scale)", fontweight="bold", color="#1E293B")
    ax2.set_title(
        "B. Apple M5 (Interleaved): Compute-Only (Aligned Timers)",
        fontsize=10.6,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#94A3B8", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bars in (p1, p2, p3, p4, p5):
        for bar in bars:
            h = bar.get_height()
            txt = f"{int(h * 1000.0 + 0.5)}µs" if h < 0.1 else (f"{h:.2f}" if h < 10 else f"{h:.1f}")
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.15,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#1E293B",
            )

    # Honest callout: matches equally specialized K<=6 C within 0.8%, beats generic C by 2.29x
    gen_ratio = m5_cgen[2] / m5_arm[2]
    ax2.text(
        x[2] - 0.10,
        66.0,
        f"B=99,999: {gen_ratio:.2f}x vs. generic C\nParity (~0.8%) vs. K<=6 C -O3",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#1D4ED8",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EFF6FF", "edgecolor": "#2563EB", "lw": 0.9},
    )

    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=7.6)

    fig.suptitle(
        "boottest-silicon: Wild Cluster Bootstrap in 16.25 KiB of Raw ARM64 + 128-bit NEON Machine Code",
        fontsize=12.8,
        fontweight="bold",
        color="#0F172A",
        y=0.955,
    )
    fig.text(
        0.5,
        0.885,
        "0.00e+00 exact p-value error on nlsw88 vs. StataNow 19.5 SE boottest 4.5.5 "
        "(<=1.2e-14 nlsw88 / <=1.0e-11 PortWatch OLS/CRV1) | "
        "O(NK^2 + GK^2) collapse + Gray-code & SplitMix64",
        ha="center",
        fontsize=8.8,
        color="#475569",
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
