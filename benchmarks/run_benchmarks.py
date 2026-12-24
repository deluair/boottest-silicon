"""Apples-to-apples benchmark harness for boottest-silicon on Apple Silicon.

Measures BOTH compute-only median ms (internal timer) and end-to-end subprocess median ms
plus peak RSS (`/usr/bin/time -l`) across:
  - Raw ARM64+NEON `build/silicon_boottest` (16.25 KiB, single-core)
  - Matched `clang -O3 -mcpu=native` `build/c_boottest` (single-core)
  - Matched `clang -O3 -mcpu=native` `build/c_boottest_mt` (multi-core pthreads)
  - Vectorized NumPy `baselines/python/bench_boottest.py` (direct venv Python, no uv wrapper)

Workloads:
  A. Stata `nlsw88` (N=1,855, G=12 clusters, exact 2^12 = 4,096 Gray-code WCR)
  B. IMF PortWatch 80k (N=80,332, G=28 chokepoints, B=9,999 Rademacher WCR)
  C. IMF PortWatch 80k (N=80,332, G=28 chokepoints, B=99,999 Rademacher WCR)
"""

from __future__ import annotations

import json
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_JSON = REPO_ROOT / "benchmarks" / "results_apple_m5.json"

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


def _bench_cmd(cmd: list[str], warmups: int = WARMUPS, trials: int = TRIALS) -> dict:
    for _ in range(warmups):
        subprocess.run(cmd, capture_output=True, text=True, check=True)

    e2e_samples: list[float] = []
    comp_samples: list[float] = []
    last_kv: dict[str, str] = {}
    for _ in range(trials):
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        kv = _parse_kv(proc.stdout)
        last_kv = kv
        e2e_samples.append(e2e_ms)
        comp_samples.append(float(kv["COMPUTE_MS"]))

    rss_mib = _measure_rss_mib(cmd)
    return {
        "e2e_median_ms": round(statistics.median(e2e_samples), 4),
        "e2e_min_ms": round(min(e2e_samples), 4),
        "compute_median_ms": round(statistics.median(comp_samples), 4),
        "compute_min_ms": round(min(comp_samples), 4),
        "peak_rss_mib": round(rss_mib, 3),
        "p_value": float(last_kv["P_VALUE"]),
        "exceed_count": int(last_kv["EXCEED_COUNT"]),
        "b_draws": int(last_kv["B_DRAWS"]),
    }


def _cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or "Apple Silicon"


def main() -> None:
    py_exe = sys.executable
    silicon_bin = str(REPO_ROOT / "build" / "silicon_boottest")
    c_bin = str(REPO_ROOT / "build" / "c_boottest")
    c_mt_bin = str(REPO_ROOT / "build" / "c_boottest_mt")
    py_script = str(REPO_ROOT / "baselines" / "python" / "bench_boottest.py")

    workloads = [
        ("nlsw88_exact_4096", [str(REPO_ROOT / "data" / "nlsw88_union.bin")]),
        ("portwatch_80k_b9999", [str(REPO_ROOT / "data" / "portwatch_80k.bin"), "9999"]),
        ("portwatch_80k_b99999", [str(REPO_ROOT / "data" / "portwatch_80k.bin"), "99999"]),
    ]

    results: dict = {
        "machine": _cpu_brand(),
        "os": platform.platform(),
        "trials": TRIALS,
        "warmups": WARMUPS,
        "binary_bytes": {
            "silicon_boottest": (REPO_ROOT / "build" / "silicon_boottest").stat().st_size,
            "c_boottest": (REPO_ROOT / "build" / "c_boottest").stat().st_size,
            "c_boottest_mt": (REPO_ROOT / "build" / "c_boottest_mt").stat().st_size,
        },
        "workloads": {},
    }

    for name, args in workloads:
        print(f"Benchmarking {name}...")
        w_res = {
            "silicon_arm64": _bench_cmd([silicon_bin, *args]),
            "c_o3_1core": _bench_cmd([c_bin, *args]),
            "c_o3_mt": _bench_cmd([c_mt_bin, *args]),
            "python_numpy": _bench_cmd([py_exe, py_script, *args]),
        }
        results["workloads"][name] = w_res
        for eng, m in w_res.items():
            print(
                f"  {eng:15s}: compute={m['compute_median_ms']:7.3f} ms | "
                f"e2e={m['e2e_median_ms']:7.3f} ms | rss={m['peak_rss_mib']:6.2f} MiB | "
                f"exceed={m['exceed_count']}"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
