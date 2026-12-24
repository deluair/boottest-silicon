"""Interleaved apples-to-apples benchmark harness for boottest-silicon on Apple Silicon.

Measures BOTH compute-only median/min ms (identical internal timer boundaries: started AFTER
file mmap, input validation, and workspace allocation; stopped BEFORE stdout printing) and
end-to-end subprocess median/min ms plus peak RSS (`/usr/bin/time -l`) across 5 engines:
  - Raw ARM64+NEON `build/silicon_boottest` (16.25 KiB, 1-core, K<=6 fast path)
  - Specialized C `-O3 -mcpu=native -DSPECIALIZE_K6` `build/c_boottest` (1-core, apples-to-apples K<=6)
  - Generic C `-O3 -mcpu=native` `build/c_boottest_generic` (1-core, runtime-K loops)
  - Specialized C `-O3 -mcpu=native -DSPECIALIZE_K6 -DUSE_PTHREADS` `build/c_boottest_mt` (multi-core)
  - Vectorized NumPy `baselines/python/bench_boottest.py` (direct venv Python, no uv wrapper)

Trials are strictly interleaved across all engines per workload to eliminate thermal/DVFS drift.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

WARMUPS = 3
TRIALS = 15


def _parse_kv(stdout: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv


def _measure_rss_mib(cmd: list[str]) -> float:
    proc = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
    m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    if not m:
        return 0.0
    return int(m.group(1)) / (1024.0 * 1024.0)


def _cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or "Apple Silicon"


def _default_out_path(brand: str) -> pathlib.Path:
    slug = re.sub(r"[^a-z0-9]+", "_", brand.lower()).strip("_") or "apple_silicon"
    return REPO_ROOT / "benchmarks" / f"results_{slug}.json"


def _bench_interleaved(
    engine_cmds: list[tuple[str, list[str]]],
    warmups: int = WARMUPS,
    trials: int = TRIALS,
) -> dict[str, dict]:
    """Run warmups then strictly interleaved trials across all engines (rotating order each round)."""
    n_eng = len(engine_cmds)
    for _ in range(warmups):
        for _, cmd in engine_cmds:
            subprocess.run(cmd, capture_output=True, text=True, check=True)

    e2e_samples: dict[str, list[float]] = {name: [] for name, _ in engine_cmds}
    comp_samples: dict[str, list[float]] = {name: [] for name, _ in engine_cmds}
    last_kv: dict[str, dict[str, str]] = {}

    for t in range(trials):
        offset = t % n_eng
        for idx in range(n_eng):
            name, cmd = engine_cmds[(offset + idx) % n_eng]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            kv = _parse_kv(proc.stdout)
            e2e_samples[name].append(e2e_ms)
            comp_samples[name].append(float(kv["COMPUTE_MS"]))
            last_kv[name] = kv

    out: dict[str, dict] = {}
    for name, cmd in engine_cmds:
        rss_mib = _measure_rss_mib(cmd)
        kv = last_kv[name]
        out[name] = {
            "e2e_median_ms": round(statistics.median(e2e_samples[name]), 4),
            "e2e_min_ms": round(min(e2e_samples[name]), 4),
            "compute_median_ms": round(statistics.median(comp_samples[name]), 4),
            "compute_min_ms": round(min(comp_samples[name]), 4),
            "peak_rss_mib": round(rss_mib, 3),
            "p_value": float(kv["P_VALUE"]),
            "exceed_count": int(kv["EXCEED_COUNT"]),
            "b_draws": int(kv["B_DRAWS"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run interleaved boottest-silicon benchmarks.")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Output JSON path")
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--warmups", type=int, default=WARMUPS)
    cli = parser.parse_args()

    brand = _cpu_brand()
    out_json = cli.out or _default_out_path(brand)
    py_exe = sys.executable

    silicon_bin = str(REPO_ROOT / "build" / "silicon_boottest")
    c_k6_bin = str(REPO_ROOT / "build" / "c_boottest")
    c_gen_bin = str(REPO_ROOT / "build" / "c_boottest_generic")
    c_mt_bin = str(REPO_ROOT / "build" / "c_boottest_mt")
    py_script = str(REPO_ROOT / "baselines" / "python" / "bench_boottest.py")

    workloads = [
        ("nlsw88_exact_4096", [str(REPO_ROOT / "data" / "nlsw88_union.bin")]),
        ("portwatch_80k_b9999", [str(REPO_ROOT / "data" / "portwatch_80k.bin"), "9999"]),
        ("portwatch_80k_b99999", [str(REPO_ROOT / "data" / "portwatch_80k.bin"), "99999"]),
    ]

    results: dict = {
        "machine": brand,
        "os": platform.platform(),
        "trials": cli.trials,
        "warmups": cli.warmups,
        "interleaved": True,
        "timer_boundary": "after_mmap_validation_and_workspace_alloc_before_stdout",
        "binary_bytes": {
            "silicon_boottest": (REPO_ROOT / "build" / "silicon_boottest").stat().st_size,
            "c_boottest": (REPO_ROOT / "build" / "c_boottest").stat().st_size,
            "c_boottest_generic": (REPO_ROOT / "build" / "c_boottest_generic").stat().st_size,
            "c_boottest_mt": (REPO_ROOT / "build" / "c_boottest_mt").stat().st_size,
        },
        "workloads": {},
    }

    for name, args in workloads:
        print(f"Benchmarking {name} (interleaved, {cli.trials} trials, {cli.warmups} warmups)...")
        engine_cmds = [
            ("silicon_arm64", [silicon_bin, *args]),
            ("c_o3_k6_1core", [c_k6_bin, *args]),
            ("c_o3_generic_1core", [c_gen_bin, *args]),
            ("c_o3_mt", [c_mt_bin, *args]),
            ("python_numpy", [py_exe, py_script, *args]),
        ]
        w_res = _bench_interleaved(engine_cmds, warmups=cli.warmups, trials=cli.trials)
        results["workloads"][name] = w_res
        for eng, m in w_res.items():
            print(
                f"  {eng:20s}: compute={m['compute_median_ms']:7.4f} ms (min {m['compute_min_ms']:7.4f}) | "
                f"e2e={m['e2e_median_ms']:7.3f} ms | rss={m['peak_rss_mib']:6.2f} MiB | "
                f"exceed={m['exceed_count']}"
            )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
