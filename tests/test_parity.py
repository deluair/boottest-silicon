"""Strict numerical parity & safety tests for build/silicon_boottest vs StataNow 19.5 SE, C, and Python."""

from __future__ import annotations

import json
import pathlib
import struct
import subprocess

import numpy as np

from baselines.python.bench_boottest import run_boottest as py_run_boottest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = REPO_ROOT / "build" / "silicon_boottest"
C_BIN = REPO_ROOT / "build" / "c_boottest"
C_GENERIC_BIN = REPO_ROOT / "build" / "c_boottest_generic"
C_MT_BIN = REPO_ROOT / "build" / "c_boottest_mt"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAGIC_U64 = struct.unpack("<Q", b"C2SWCB01")[0]
TOL = 1e-10
EXACT_P_TOL = 1e-12


def _parse_kv(stdout: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv


def _run_bin(binary: pathlib.Path, *args: str) -> dict[str, str]:
    proc = subprocess.run([str(binary), *args], capture_output=True, text=True, check=True, timeout=30)
    return _parse_kv(proc.stdout)


def _manifest_entry(rel_path: str) -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        if entry["file"] == rel_path:
            return entry
    raise KeyError(rel_path)


def _write_fixture(
    path: pathlib.Path,
    y: np.ndarray,
    X: np.ndarray,
    cl: np.ndarray,
    *,
    G: int | None = None,
    test_col: int = 0,
    flags: int = 1,
    B: int = 200,
    seed: int = 12345,
) -> pathlib.Path:
    y64 = np.ascontiguousarray(y, dtype="<f8")
    X64 = np.ascontiguousarray(X.T, dtype="<f8")
    cl32 = np.ascontiguousarray(cl, dtype="<u4")
    N = int(y64.shape[0])
    K = int(X64.shape[0])
    n_clusters = int(cl32.max()) + 1 if G is None else G
    hdr = struct.pack("<QQQQQQQQ", MAGIC_U64, N, K, n_clusters, test_col, flags, B, seed)
    path.write_bytes(hdr + y64.tobytes() + X64.tobytes() + cl32.tobytes())
    return path


def test_nlsw88_union_exact_parity_vs_statanow_boottest() -> None:
    entry = _manifest_entry("data/nlsw88_union.bin")
    oracle = entry["oracle_stata"]
    data_path = str(REPO_ROOT / entry["file"])

    # WCR exact 2^12 = 4,096 Gray-code enumeration
    kv_wcr = _run_bin(SILICON_BIN, data_path)
    c_wcr = _run_bin(C_BIN, data_path)
    cg_wcr = _run_bin(C_GENERIC_BIN, data_path)
    assert kv_wcr["MODE"] == "WCR" and kv_wcr["METHOD"] == "EXACT_GRAY"
    assert int(kv_wcr["B_DRAWS"]) == 4096 and int(kv_wcr["EXCEED_COUNT"]) == 178
    assert abs(float(kv_wcr["BETA_TEST"]) - oracle["beta_test"]) < TOL
    assert abs(float(kv_wcr["SE_CRV1"]) - oracle["se_crv1"]) < TOL
    assert abs(float(kv_wcr["T_ORIG"]) - oracle["t_orig"]) < TOL
    assert abs(float(kv_wcr["P_EXACT_GRAY"]) - oracle["p_exact_wcr"]) < EXACT_P_TOL
    assert abs(float(kv_wcr["P_EXACT_GRAY"]) - float(c_wcr["P_EXACT_GRAY"])) < EXACT_P_TOL
    assert abs(float(kv_wcr["P_EXACT_GRAY"]) - float(cg_wcr["P_EXACT_GRAY"])) < EXACT_P_TOL

    # WCU exact 2^12 = 4,096 Gray-code enumeration (test both lowercase wcu and uppercase WCU)
    kv_wcu = _run_bin(SILICON_BIN, data_path, "0", "wcu")
    c_wcu = _run_bin(C_BIN, data_path, "0", "WCU")
    assert kv_wcu["MODE"] == "WCU" and c_wcu["MODE"] == "WCU"
    assert kv_wcu["METHOD"] == "EXACT_GRAY"
    assert int(kv_wcu["B_DRAWS"]) == 4096 and int(kv_wcu["EXCEED_COUNT"]) == 146
    assert int(c_wcu["EXCEED_COUNT"]) == 146
    assert abs(float(kv_wcu["P_EXACT_GRAY"]) - oracle["p_exact_wcu"]) < EXACT_P_TOL
    assert abs(float(kv_wcu["P_EXACT_GRAY"]) - float(c_wcu["P_EXACT_GRAY"])) < EXACT_P_TOL


def test_nlsw88_tenure_exact_parity_vs_statanow_boottest() -> None:
    entry = _manifest_entry("data/nlsw88_tenure.bin")
    oracle = entry["oracle_stata"]
    data_path = str(REPO_ROOT / entry["file"])

    kv_wcr = _run_bin(SILICON_BIN, data_path)
    assert kv_wcr["MODE"] == "WCR" and kv_wcr["METHOD"] == "EXACT_GRAY"
    assert int(kv_wcr["B_DRAWS"]) == 4096 and int(kv_wcr["EXCEED_COUNT"]) == 246
    assert abs(float(kv_wcr["BETA_TEST"]) - oracle["beta_test"]) < TOL
    assert abs(float(kv_wcr["SE_CRV1"]) - oracle["se_crv1"]) < TOL
    assert abs(float(kv_wcr["T_ORIG"]) - oracle["t_orig"]) < TOL
    assert abs(float(kv_wcr["P_EXACT_GRAY"]) - oracle["p_exact_wcr"]) < EXACT_P_TOL

    kv_wcu = _run_bin(SILICON_BIN, data_path, "0", "WCU")
    c_wcu = _run_bin(C_BIN, data_path, "0", "WCU")
    assert kv_wcu["MODE"] == "WCU" and c_wcu["MODE"] == "WCU"
    assert int(kv_wcu["B_DRAWS"]) == 4096 and int(kv_wcu["EXCEED_COUNT"]) == 16
    assert int(c_wcu["EXCEED_COUNT"]) == 16
    assert abs(float(kv_wcu["P_EXACT_GRAY"]) - oracle["p_exact_wcu"]) < EXACT_P_TOL


def test_portwatch_80k_class_c_shared_rng_parity() -> None:
    entry = _manifest_entry("data/portwatch_80k.bin")
    oracle_stata = entry["oracle_stata"]
    oracle_9999_wcr = entry["oracle_shared_rng_mc9999_wcr"]
    oracle_9999_wcu = entry["oracle_shared_rng_mc9999_wcu"]
    oracle_99999_wcr = entry["oracle_shared_rng_mc99999_wcr"]
    data_path = str(REPO_ROOT / entry["file"])

    # B = 9,999 WCR across ARM64, specialized C, and generic C
    kv9 = _run_bin(SILICON_BIN, data_path, "9999")
    c9 = _run_bin(C_BIN, data_path, "9999")
    cg9 = _run_bin(C_GENERIC_BIN, data_path, "9999")
    assert kv9["MODE"] == "WCR" and kv9["METHOD"] == "MC_RADEMACHER"
    assert int(kv9["N_OBS"]) == 80332 and int(kv9["N_CLUSTERS"]) == 28 and int(kv9["B_DRAWS"]) == 9999
    assert abs(float(kv9["BETA_TEST"]) - oracle_stata["beta_test"]) < TOL
    assert abs(float(kv9["SE_CRV1"]) - oracle_stata["se_crv1"]) < TOL
    assert abs(float(kv9["T_ORIG"]) - oracle_stata["t_orig"]) < TOL
    assert int(kv9["EXCEED_COUNT"]) == oracle_9999_wcr["exceed_count"]
    assert int(kv9["EXCEED_COUNT"]) == int(c9["EXCEED_COUNT"]) == int(cg9["EXCEED_COUNT"])
    assert abs(float(kv9["P_MC_9999"]) - oracle_9999_wcr["p_mc"]) < EXACT_P_TOL

    # B = 9,999 WCU verified against C (uppercase WCU) AND NumPy live reference
    kv9u = _run_bin(SILICON_BIN, data_path, "9999", "wcu")
    c9u = _run_bin(C_BIN, data_path, "9999", "WCU")
    py9u = py_run_boottest(REPO_ROOT / entry["file"], 9999, "wcu")
    assert kv9u["MODE"] == "WCU" and c9u["MODE"] == "WCU" and py9u["MODE"] == "WCU"
    assert (
        int(kv9u["EXCEED_COUNT"])
        == int(c9u["EXCEED_COUNT"])
        == int(py9u["EXCEED_COUNT"])
        == oracle_9999_wcu["exceed_count"]
    )
    assert abs(float(kv9u["P_MC_9999"]) - oracle_9999_wcu["p_mc"]) < EXACT_P_TOL

    # B = 99,999 WCR verified across ARM64, C K<=6 1-core, C generic 1-core, AND C multi-core
    kv99 = _run_bin(SILICON_BIN, data_path, "99999")
    c99_k6 = _run_bin(C_BIN, data_path, "99999")
    c99_gen = _run_bin(C_GENERIC_BIN, data_path, "99999")
    c99_mt = _run_bin(C_MT_BIN, data_path, "99999")
    assert int(kv99["B_DRAWS"]) == 99999
    assert (
        int(kv99["EXCEED_COUNT"])
        == int(c99_k6["EXCEED_COUNT"])
        == int(c99_gen["EXCEED_COUNT"])
        == int(c99_mt["EXCEED_COUNT"])
        == oracle_99999_wcr["exceed_count"]
    )
    assert abs(float(kv99["P_MC"]) - oracle_99999_wcr["p_mc"]) < EXACT_P_TOL


def test_general_k_gt_6_fallback_mc_and_exact_gray(tmp_path: pathlib.Path) -> None:
    """Exercise 7 <= K <= 16 NEON path for BOTH Monte Carlo AND exact Gray-code enumeration."""
    raw = (REPO_ROOT / "data" / "nlsw88_union.bin").read_bytes()
    _, N, K, G, _, _, _, seed = struct.unpack_from("<QQQQQQQQ", raw, 0)
    off = 64
    y = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += N * 8
    X5 = np.frombuffer(raw, dtype="<f8", count=N * K, offset=off).reshape(K, N).T.copy()
    off += N * K * 8
    cl = np.frombuffer(raw, dtype="<u4", count=N, offset=off).copy()

    # Expand K=5 -> K=8 with real scaled nonlinear regressors (tenure^2, ttl_exp^2, tenure*ttl_exp)
    t_s = X5[:, 0] / 10.0
    e_s = X5[:, 1] / 10.0
    X8 = np.column_stack([X5[:, 0], X5[:, 1], X5[:, 2], X5[:, 3], t_s**2, e_s**2, t_s * e_s, X5[:, 4]])

    # 1) MC path with K=8
    out_mc = _write_fixture(
        tmp_path / "nlsw88_k8_mc.bin", y, X8, cl, G=G, test_col=2, flags=1, B=2000, seed=seed
    )
    kv = _run_bin(SILICON_BIN, str(out_mc))
    c_kv = _run_bin(C_BIN, str(out_mc))
    py_kv = py_run_boottest(out_mc)
    assert int(kv["K_REGS"]) == 8 and kv["METHOD"] == "MC_RADEMACHER"
    assert abs(float(kv["BETA_TEST"]) - float(py_kv["BETA_TEST"])) < TOL
    assert abs(float(kv["SE_CRV1"]) - float(py_kv["SE_CRV1"])) < TOL
    assert abs(float(kv["T_ORIG"]) - float(py_kv["T_ORIG"])) < TOL
    assert int(kv["EXCEED_COUNT"]) == int(c_kv["EXCEED_COUNT"]) == int(py_kv["EXCEED_COUNT"])
    assert abs(float(kv["P_VALUE"]) - float(py_kv["P_VALUE"])) < EXACT_P_TOL

    # 2) Exact Gray-code path with K=8 and G=8 (2^8 = 256 draws; merge industries mod 8)
    cl8 = (cl % 8).astype(np.uint32)
    out_ex = _write_fixture(
        tmp_path / "nlsw88_k8_exact.bin", y, X8, cl8, G=8, test_col=2, flags=3, B=999, seed=seed
    )
    kv_ex = _run_bin(SILICON_BIN, str(out_ex))
    c_ex = _run_bin(C_BIN, str(out_ex))
    py_ex = py_run_boottest(out_ex)
    assert int(kv_ex["K_REGS"]) == 8 and kv_ex["METHOD"] == "EXACT_GRAY"
    assert int(kv_ex["B_DRAWS"]) == 256
    assert int(kv_ex["EXCEED_COUNT"]) == int(c_ex["EXCEED_COUNT"]) == int(py_ex["EXCEED_COUNT"])
    assert abs(float(kv_ex["P_EXACT_GRAY"]) - float(py_ex["P_VALUE"])) < EXACT_P_TOL


def test_multi_chunk_g_gt_64_parity(tmp_path: pathlib.Path) -> None:
    """Exercise G > 64 (n_chunks = 2 SplitMix64 chunks per draw) across ARM64, C, and NumPy."""
    raw = (REPO_ROOT / "data" / "nlsw88_union.bin").read_bytes()
    _, N, K, _, _, _, _, seed = struct.unpack_from("<QQQQQQQQ", raw, 0)
    off = 64
    y = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += N * 8
    X5 = np.frombuffer(raw, dtype="<f8", count=N * K, offset=off).reshape(K, N).T.copy()

    # Partition real nlsw88 observations into G=70 deterministic clusters (> 64 bits -> 2 SplitMix64 chunks)
    cl70 = (np.arange(N, dtype=np.uint32) % 70).astype(np.uint32)
    out = _write_fixture(
        tmp_path / "nlsw88_g70.bin", y, X5, cl70, G=70, test_col=2, flags=1, B=1500, seed=seed
    )

    kv = _run_bin(SILICON_BIN, str(out))
    c_k6 = _run_bin(C_BIN, str(out))
    c_gen = _run_bin(C_GENERIC_BIN, str(out))
    c_mt = _run_bin(C_MT_BIN, str(out))
    py_kv = py_run_boottest(out)

    assert int(kv["N_CLUSTERS"]) == 70 and kv["METHOD"] == "MC_RADEMACHER"
    assert (
        int(kv["EXCEED_COUNT"])
        == int(c_k6["EXCEED_COUNT"])
        == int(c_gen["EXCEED_COUNT"])
        == int(c_mt["EXCEED_COUNT"])
        == int(py_kv["EXCEED_COUNT"])
    )
    assert abs(float(kv["BETA_TEST"]) - float(py_kv["BETA_TEST"])) < TOL
    assert abs(float(kv["P_VALUE"]) - float(py_kv["P_VALUE"])) < EXACT_P_TOL


def test_singularity_and_input_validation_guards(tmp_path: pathlib.Path) -> None:
    """Verify collinear X, zero V0, OOB cluster ID, truncated file, and invalid headers exit cleanly."""
    rng = np.random.default_rng(42)
    N = 120
    G = 10
    cl = (np.arange(N, dtype=np.uint32) % G).astype(np.uint32)
    x0 = rng.standard_normal(N)
    y = 1.5 + 0.5 * x0 + rng.standard_normal(N)

    # 1. Exact collinearity (column 1 == column 0) -> must exit non-zero (6), NEVER hang!
    X_sing = np.column_stack([x0, x0, np.ones(N)])
    p_sing = _write_fixture(tmp_path / "singular.bin", y, X_sing, cl, G=G, test_col=0, flags=1, B=100)
    for binary in (SILICON_BIN, C_BIN, C_GENERIC_BIN):
        res = subprocess.run([str(binary), str(p_sing)], capture_output=True, text=True, timeout=5)
        assert res.returncode == 6, f"{binary.name} expected exit 6 on singular X, got {res.returncode}"

    # 2. Zero original clustered variance (y == 0 -> exact zero residuals -> V0 == 0.0 -> exit 7)
    X_ok = np.column_stack([x0, rng.standard_normal(N), np.ones(N)])
    y_zero = np.zeros(N, dtype=np.float64)
    p_v0 = _write_fixture(tmp_path / "zero_v0.bin", y_zero, X_ok, cl, G=G, test_col=0, flags=1, B=100)
    for binary in (SILICON_BIN, C_BIN, C_GENERIC_BIN):
        res = subprocess.run([str(binary), str(p_v0)], capture_output=True, text=True, timeout=5)
        assert res.returncode == 7, f"{binary.name} expected exit 7 on zero V0, got {res.returncode}"

    # 3. Out-of-range cluster ID (cl[0] == G) -> must exit 7 cleanly without OOB memory access
    cl_bad = cl.copy()
    cl_bad[0] = G
    p_oob = _write_fixture(tmp_path / "bad_cluster.bin", y, X_ok, cl_bad, G=G, test_col=0, flags=1, B=100)
    for binary in (SILICON_BIN, C_BIN, C_GENERIC_BIN):
        res = subprocess.run([str(binary), str(p_oob)], capture_output=True, text=True, timeout=5)
        assert res.returncode == 7, f"{binary.name} expected exit 7 on cl[i]>=G, got {res.returncode}"

    # 4. Truncated file -> must exit 3 cleanly without SIGBUS/SIGSEGV
    p_trunc = tmp_path / "truncated.bin"
    p_trunc.write_bytes(p_oob.read_bytes()[:200])
    for binary in (SILICON_BIN, C_BIN, C_GENERIC_BIN):
        res = subprocess.run([str(binary), str(p_trunc)], capture_output=True, text=True, timeout=5)
        assert res.returncode == 3, f"{binary.name} expected exit 3 on truncated file, got {res.returncode}"

    # 5. Header B = 0 in MC mode -> must exit 5 cleanly (never divide by 0 / hang)
    p_b0 = _write_fixture(tmp_path / "b_zero.bin", y, X_ok, cl, G=G, test_col=0, flags=1, B=0)
    for binary in (SILICON_BIN, C_BIN, C_GENERIC_BIN):
        res = subprocess.run([str(binary), str(p_b0)], capture_output=True, text=True, timeout=5)
        assert res.returncode == 5, f"{binary.name} expected exit 5 on B=0 MC, got {res.returncode}"

    # 6. Header N <= K -> must exit 5 cleanly (never divide by N - K == 0)
    p_nk = _write_fixture(
        tmp_path / "n_le_k.bin",
        y[:3],
        X_ok[:3],
        np.array([0, 1, 0], dtype=np.uint32),
        G=2,
        test_col=0,
        flags=1,
        B=10,
    )
    for binary in (SILICON_BIN, C_BIN, C_GENERIC_BIN):
        res = subprocess.run([str(binary), str(p_nk)], capture_output=True, text=True, timeout=5)
        assert res.returncode == 5, f"{binary.name} expected exit 5 on N<=K, got {res.returncode}"


def test_cli_error_handling() -> None:
    for binary in (SILICON_BIN, C_BIN):
        no_args = subprocess.run([str(binary)], capture_output=True, text=True, timeout=5)
        assert no_args.returncode == 1

        missing = REPO_ROOT / "data" / "nonexistent_fixture.bin"
        bad_path = subprocess.run([str(binary), str(missing)], capture_output=True, text=True, timeout=5)
        assert bad_path.returncode == 2
