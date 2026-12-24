"""Strict numerical parity tests (< 1e-10) for build/silicon_boottest vs StataNow 19.5 SE, C, and Python."""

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
C_MT_BIN = REPO_ROOT / "build" / "c_boottest_mt"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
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
    proc = subprocess.run([str(binary), *args], capture_output=True, text=True, check=True)
    return _parse_kv(proc.stdout)


def _manifest_entry(rel_path: str) -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        if entry["file"] == rel_path:
            return entry
    raise KeyError(rel_path)


def test_nlsw88_union_exact_parity_vs_statanow_boottest() -> None:
    entry = _manifest_entry("data/nlsw88_union.bin")
    oracle = entry["oracle_stata"]
    data_path = str(REPO_ROOT / entry["file"])

    # WCR exact 2^12 = 4,096 Gray-code enumeration
    kv_wcr = _run_bin(SILICON_BIN, data_path)
    c_wcr = _run_bin(C_BIN, data_path)
    assert kv_wcr["MODE"] == "WCR" and kv_wcr["METHOD"] == "EXACT_GRAY"
    assert int(kv_wcr["B_DRAWS"]) == 4096 and int(kv_wcr["EXCEED_COUNT"]) == 178
    assert abs(float(kv_wcr["BETA_TEST"]) - oracle["beta_test"]) < TOL
    assert abs(float(kv_wcr["SE_CRV1"]) - oracle["se_crv1"]) < TOL
    assert abs(float(kv_wcr["T_ORIG"]) - oracle["t_orig"]) < TOL
    assert abs(float(kv_wcr["P_EXACT_GRAY"]) - oracle["p_exact_wcr"]) < EXACT_P_TOL
    assert abs(float(kv_wcr["P_EXACT_GRAY"]) - float(c_wcr["P_EXACT_GRAY"])) < EXACT_P_TOL

    # WCU exact 2^12 = 4,096 Gray-code enumeration
    kv_wcu = _run_bin(SILICON_BIN, data_path, "0", "wcu")
    c_wcu = _run_bin(C_BIN, data_path, "0", "wcu")
    assert kv_wcu["MODE"] == "WCU" and kv_wcu["METHOD"] == "EXACT_GRAY"
    assert int(kv_wcu["B_DRAWS"]) == 4096 and int(kv_wcu["EXCEED_COUNT"]) == 146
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

    kv_wcu = _run_bin(SILICON_BIN, data_path, "0", "wcu")
    assert kv_wcu["MODE"] == "WCU" and kv_wcu["METHOD"] == "EXACT_GRAY"
    assert int(kv_wcu["B_DRAWS"]) == 4096 and int(kv_wcu["EXCEED_COUNT"]) == 16
    assert abs(float(kv_wcu["P_EXACT_GRAY"]) - oracle["p_exact_wcu"]) < EXACT_P_TOL


def test_portwatch_80k_class_c_shared_rng_parity() -> None:
    entry = _manifest_entry("data/portwatch_80k.bin")
    oracle_stata = entry["oracle_stata"]
    oracle_9999_wcr = entry["oracle_shared_rng_mc9999_wcr"]
    oracle_9999_wcu = entry["oracle_shared_rng_mc9999_wcu"]
    oracle_99999_wcr = entry["oracle_shared_rng_mc99999_wcr"]
    data_path = str(REPO_ROOT / entry["file"])

    # B = 9,999 WCR
    kv9 = _run_bin(SILICON_BIN, data_path, "9999")
    c9 = _run_bin(C_BIN, data_path, "9999")
    assert kv9["MODE"] == "WCR" and kv9["METHOD"] == "MC_RADEMACHER"
    assert int(kv9["N_OBS"]) == 80332 and int(kv9["N_CLUSTERS"]) == 28 and int(kv9["B_DRAWS"]) == 9999
    assert abs(float(kv9["BETA_TEST"]) - oracle_stata["beta_test"]) < TOL
    assert abs(float(kv9["SE_CRV1"]) - oracle_stata["se_crv1"]) < TOL
    assert abs(float(kv9["T_ORIG"]) - oracle_stata["t_orig"]) < TOL
    assert int(kv9["EXCEED_COUNT"]) == oracle_9999_wcr["exceed_count"]
    assert int(kv9["EXCEED_COUNT"]) == int(c9["EXCEED_COUNT"])
    assert abs(float(kv9["P_MC_9999"]) - oracle_9999_wcr["p_mc"]) < EXACT_P_TOL

    # B = 9,999 WCU
    kv9u = _run_bin(SILICON_BIN, data_path, "9999", "wcu")
    assert kv9u["MODE"] == "WCU" and int(kv9u["EXCEED_COUNT"]) == oracle_9999_wcu["exceed_count"]
    assert abs(float(kv9u["P_MC_9999"]) - oracle_9999_wcu["p_mc"]) < EXACT_P_TOL

    # B = 99,999 WCR vs C single-core & C multi-core
    kv99 = _run_bin(SILICON_BIN, data_path, "99999")
    c99_mt = _run_bin(C_MT_BIN, data_path, "99999")
    assert int(kv99["B_DRAWS"]) == 99999
    assert int(kv99["EXCEED_COUNT"]) == oracle_99999_wcr["exceed_count"]
    assert int(kv99["EXCEED_COUNT"]) == int(c99_mt["EXCEED_COUNT"])
    assert abs(float(kv99["P_MC"]) - oracle_99999_wcr["p_mc"]) < EXACT_P_TOL


def test_general_k_gt_6_fallback_path(tmp_path: pathlib.Path) -> None:
    """Exercise the general 7 <= K <= 16 NEON path (derived from real nlsw88 + polynomial terms)."""
    raw = (REPO_ROOT / "data" / "nlsw88_union.bin").read_bytes()
    _, N, K, G, _, _, _, seed = struct.unpack_from("<QQQQQQQQ", raw, 0)
    off = 64
    y = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += N * 8
    X5 = np.frombuffer(raw, dtype="<f8", count=N * K, offset=off).reshape(K, N).T.copy()
    off += N * K * 8
    cl = np.frombuffer(raw, dtype="<u4", count=N, offset=off).copy()

    # Expand K=5 -> K=8 with real nonlinear regressors (tenure^2, ttl_exp^2, tenure*ttl_exp)
    X8 = np.column_stack(
        [X5[:, 0], X5[:, 1], X5[:, 2], X5[:, 3], X5[:, 0] ** 2, X5[:, 1] ** 2, X5[:, 0] * X5[:, 1], X5[:, 4]]
    )
    out = tmp_path / "nlsw88_k8.bin"
    hdr = struct.pack("<QQQQQQQQ", struct.unpack("<Q", b"C2SWCB01")[0], N, 8, G, 2, 1, 2000, seed)
    out.write_bytes(hdr + y.tobytes() + np.ascontiguousarray(X8.T, dtype="<f8").tobytes() + cl.tobytes())

    kv = _run_bin(SILICON_BIN, str(out))
    c_kv = _run_bin(C_BIN, str(out))
    py_kv = py_run_boottest(out)

    assert int(kv["K_REGS"]) == 8 and kv["METHOD"] == "MC_RADEMACHER"
    assert abs(float(kv["BETA_TEST"]) - float(py_kv["BETA_TEST"])) < TOL
    assert abs(float(kv["SE_CRV1"]) - float(py_kv["SE_CRV1"])) < TOL
    assert abs(float(kv["T_ORIG"]) - float(py_kv["T_ORIG"])) < TOL
    assert int(kv["EXCEED_COUNT"]) == int(c_kv["EXCEED_COUNT"]) == int(py_kv["EXCEED_COUNT"])
    assert abs(float(kv["P_VALUE"]) - float(py_kv["P_VALUE"])) < EXACT_P_TOL


def test_cli_error_handling() -> None:
    no_args = subprocess.run([str(SILICON_BIN)], capture_output=True, text=True)
    assert no_args.returncode == 1

    missing = REPO_ROOT / "data" / "nonexistent_fixture.bin"
    bad_path = subprocess.run([str(SILICON_BIN), str(missing)], capture_output=True, text=True)
    assert bad_path.returncode == 2
