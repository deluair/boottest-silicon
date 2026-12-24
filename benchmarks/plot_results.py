"""Generate publication-quality benchmark figure `assets/benchmark_boottest.png`.

Reads real measured JSON from `benchmarks/results_stata_m4.json` (same-machine Apple M4
head-to-head vs StataNow 19.5 SE boottest 4.5.5) and `benchmarks/results_apple_m5.json`
(Apple M5 4-way comparison: Raw ARM64+NEON, C -O3 1-core, C -O3 MT, Python NumPy).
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
            "font.size": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#F8FAFC",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=220)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.81, bottom=0.17, wspace=0.23)

    # Color palette (high contrast, colorblind-safe)
    c_arm = "#0F6B5E"  # Deep teal (Raw ARM64+NEON)
    c_c1 = "#2563EB"  # Royal blue (C -O3 1-core)
    c_cmt = "#7C3AED"  # Violet (C -O3 multi-core)
    c_py = "#D97706"  # Amber (Python NumPy)
    c_st = "#B84A39"  # Brick red (StataNow SE boottest)

    workloads = ["nlsw88_exact_4096", "portwatch_80k_b9999", "portwatch_80k_b99999"]
    labels = [
        "nlsw88 (N=1,855, G=12)\nExact 2^12 = 4,096 Gray",
        "PortWatch 80k (G=28)\nB = 9,999 Rademacher",
        "PortWatch 80k (G=28)\nB = 99,999 Rademacher",
    ]
    x = np.arange(len(workloads))
    w = 0.20

    # ---------------- Panel A: Same-Machine Apple M4 End-to-End vs StataNow SE ----------------
    m4_arm = [m4["workloads"][k]["silicon_arm64"]["e2e_median_ms"] for k in workloads]
    m4_c1 = [m4["workloads"][k]["c_o3_1core"]["e2e_median_ms"] for k in workloads]
    m4_cmt = [m4["workloads"][k]["c_o3_mt"]["e2e_median_ms"] for k in workloads]
    m4_st = [m4["workloads"][k]["stata_boottest"]["e2e_median_ms"] for k in workloads]

    b1 = ax1.bar(x - 1.5 * w, m4_arm, w, label="Raw ARM64+NEON (16.25 KiB, 1-core)", color=c_arm, zorder=3)
    b2 = ax1.bar(x - 0.5 * w, m4_c1, w, label="Matched C -O3 (1-core)", color=c_c1, zorder=3)
    b3 = ax1.bar(x + 0.5 * w, m4_cmt, w, label="Matched C -O3 (multi-core)", color=c_cmt, zorder=3)
    b4 = ax1.bar(x + 1.5 * w, m4_st, w, label="StataNow 19.5 SE boottest 4.5.5", color=c_st, zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(0.8, 2200)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("End-to-End Subprocess Median Latency (ms, log scale)", fontweight="bold", color="#1E293B")
    ax1.set_title(
        "A. Same-Machine Apple M4: End-to-End vs. Live StataNow SE",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#94A3B8", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.0f}" if h >= 100 else (f"{h:.1f}" if h >= 10 else f"{h:.2f}")
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.14,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color="#1E293B",
            )

    # Speedup callout badges cleanly placed above all bar value labels
    for idx in range(len(workloads)):
        sp = m4_st[idx] / m4_arm[idx]
        ax1.text(
            x[idx],
            1250,
            f"{sp:.0f}x faster vs. Stata",
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=c_arm,
            bbox={"boxstyle": "round,pad=0.30", "facecolor": "#ECFDF5", "edgecolor": "#0F6B5E", "lw": 0.9},
        )

    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False, fontsize=8.1)

    # ---------------- Panel B: Apple M5 Compute-Only Latency (Internal Timer) ----------------
    m5_arm = [m5["workloads"][k]["silicon_arm64"]["compute_median_ms"] for k in workloads]
    m5_c1 = [m5["workloads"][k]["c_o3_1core"]["compute_median_ms"] for k in workloads]
    m5_cmt = [m5["workloads"][k]["c_o3_mt"]["compute_median_ms"] for k in workloads]
    m5_py = [m5["workloads"][k]["python_numpy"]["compute_median_ms"] for k in workloads]

    p1 = ax2.bar(x - 1.5 * w, m5_arm, w, label="Raw ARM64+NEON (1-core)", color=c_arm, zorder=3)
    p2 = ax2.bar(x - 0.5 * w, m5_c1, w, label="Matched C -O3 (1-core)", color=c_c1, zorder=3)
    p3 = ax2.bar(x + 0.5 * w, m5_cmt, w, label="Matched C -O3 (multi-core)", color=c_cmt, zorder=3)
    p4 = ax2.bar(x + 1.5 * w, m5_py, w, label="Python NumPy (vectorized)", color=c_py, zorder=3)

    ax2.set_yscale("log")
    ax2.set_ylim(0.03, 95)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("Compute-Only Median Latency (ms, log scale)", fontweight="bold", color="#1E293B")
    ax2.set_title(
        "B. Apple M5: Pure Compute Time (NEON Branchless Sign-Flip)",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#94A3B8", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bars in (p1, p2, p3, p4):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.3f}" if h < 0.1 else (f"{h:.2f}" if h < 10 else f"{h:.1f}")
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.15,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.0 if h < 0.1 else 7.4,
                fontweight="bold",
                color="#1E293B",
            )

    # Highlight the 2.20x win over single-core clang -O3 on B=99,999
    c_ratio = m5_c1[2] / m5_arm[2]
    ax2.text(
        x[2] - 0.15,
        48.0,
        f"{c_ratio:.2f}x faster than\n1-core clang -O3",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#1D4ED8",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#EFF6FF", "edgecolor": "#2563EB", "lw": 0.9},
    )

    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False, fontsize=8.1)

    fig.suptitle(
        "boottest-silicon: Wild Cluster Bootstrap in 16.25 KiB of Raw ARM64 + 128-bit NEON Machine Code",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.955,
    )
    fig.text(
        0.5,
        0.888,
        "Exact 17-digit parity vs. StataNow 19.5 SE boottest 4.5.5 (0.00e+00 p-value error on nlsw88) | "
        "O(N*K + G*K^2) collapse + Gray-code & SplitMix64 NEON",
        ha="center",
        fontsize=9.1,
        color="#475569",
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
