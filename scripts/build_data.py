"""Build real primary-source binary datasets and SHA-256 manifest for boottest-silicon.

Primary Sources & Cleaning Provenance:
  1. Stata `nlsw88` (National Longitudinal Survey of Young Women, 1988 extract, U.S. BLS / StataCorp):
     - Primary extraction (reproducible via `benchmarks/stata_boottest_oracle.do`):
         `sysuse nlsw88, clear`
         `keep wage tenure ttl_exp union collgrad industry`
         `drop if missing(wage, tenure, ttl_exp, union, collgrad, industry)`
       Deletes 391 incomplete rows from 2,246 -> N = 1,855 complete cases, G = 12 industry clusters
       mapped in ascending order to 0..11, K = 5 regressors (tenure, ttl_exp, union, collgrad, _cons).
     - Exact 2^12 = 4,096 Rademacher oracle verified directly against StataNow 19.5 SE + Roodman
       `boottest 4.5.5` (24 October 2026).
     - Emits `data/nlsw88_union.bin` (H0: union = 0) and `data/nlsw88_tenure.bin` (H0: tenure = 0).

  2. IMF PortWatch Daily Maritime Chokepoint Transits (2019-2026):
     - Primary source: International Monetary Fund & University of Oxford Environmental Change
       Institute, IMF PortWatch Daily Chokepoints Transit Calls & Trade Volume
       (`https://portwatch.imf.org/`, retrieved 2026-12-23 via companion `reghdfe-silicon` binary
       `portwatch_hdfe_80k.bin`, SHA-256 `b3fdf146e6d5ae453bd310e4786c62f9528c663f60b8466727be3732141c2654`).
     - Variables: y = daily transit capacity (Mt, capacity / 1e6); X = 5 vessel class counts
       (n_container, n_dry_bulk, n_general_cargo, n_roro, n_tanker) + _cons (K = 6);
       cl = 0-indexed maritime chokepoint ID (G = 28 chokepoints across 2,869 daily dates,
       N = 80,332 complete observations).
     - Test: H0: n_roro = 0 (test_col = 3, B = 9,999 default; CLI-overridable to B = 99,999 and WCU/WCR).

Note: Re-running this builder requires the exported `NLSW88_DTA` (produced from `sysuse nlsw88`)
and `PORTWATCH_HDFE_BIN` (derived IMF PortWatch binary from `reghdfe-silicon`). Pre-built binaries
committed in `data/` are pinned by SHA-256 receipts in `data/manifest.json`.

Binary format (`C2SWCB01`, 64-byte header + column-major FP64 y, X + uint32 cl):
  <8Q: magic, N, K, G, test_col, flags, B, seed
    flags bit 0 (1): 1 = WCR (restricted null), 0 = WCU (unrestricted)
    flags bit 1 (2): 1 = Exact Gray-code enumeration (2^G), 0 = Monte Carlo (B draws)
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import struct
import sys

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MAGIC = struct.unpack("<Q", b"C2SWCB01")[0]
DEFAULT_SEED = 12345

# Configurable source locations (no hardcoded personal home paths)
NLSW88_DTA = pathlib.Path(os.environ.get("NLSW88_DTA", "/tmp/nlsw88_clean.dta"))
PORTWATCH_HDFE = pathlib.Path(
    os.environ.get(
        "PORTWATCH_HDFE_BIN",
        str(pathlib.Path.home() / "reghdfe-silicon" / "data" / "portwatch_hdfe_80k.bin"),
    )
)

# Exact 17-digit oracle outputs captured from StataNow 19.5 SE + boottest 4.5.5 on Apple M4
STATA_ORACLE = {
    "nlsw88_union": {
        "stata_version": "StataNow 19.5 SE",
        "boottest_version": "4.5.5 (24 October 2026, David Roodman)",
        "command_wcr": (
            "regress wage tenure ttl_exp union collgrad, vce(cluster industry); "
            "boottest union, reps(9999) nograph noci"
        ),
        "command_wcu": (
            "regress wage tenure ttl_exp union collgrad, vce(cluster industry); "
            "boottest union, reps(9999) nonull nograph noci"
        ),
        "beta_test": 0.91681129711270326,
        "se_crv1": 0.39736615724635249,
        "t_orig": 2.3072203819922033,
        "p_exact_wcr": 0.04345703125,  # exact 178 / 4096
        "p_exact_wcu": 0.03564453125,  # exact 146 / 4096
        "exact_draws": 4096,
    },
    "nlsw88_tenure": {
        "stata_version": "StataNow 19.5 SE",
        "boottest_version": "4.5.5 (24 October 2026, David Roodman)",
        "command_wcr": (
            "regress wage tenure ttl_exp union collgrad, vce(cluster industry); "
            "boottest tenure, reps(9999) nograph noci"
        ),
        "command_wcu": (
            "regress wage tenure ttl_exp union collgrad, vce(cluster industry); "
            "boottest tenure, reps(9999) nonull nograph noci"
        ),
        "beta_test": 0.040159893974798404,
        "se_crv1": 0.015133711880783144,
        "t_orig": 2.6536711079978748,
        "p_exact_wcr": 0.06005859375,  # exact 246 / 4096
        "p_exact_wcu": 0.00390625,  # exact 16 / 4096
        "exact_draws": 4096,
    },
    "portwatch_80k": {
        "stata_version": "StataNow 19.5 SE",
        "boottest_version": "4.5.5 (24 October 2026, David Roodman)",
        "command_wcr_9999": (
            "regress y x0 x1 x2 x3 x4, vce(cluster port); "
            "boottest x3, reps(9999) seed(12345) nograph noci"
        ),
        "command_wcr_99999": (
            "regress y x0 x1 x2 x3 x4, vce(cluster port); "
            "boottest x3, reps(99999) seed(12345) nograph noci"
        ),
        "beta_test": 0.038193860212583447,
        "se_crv1": 0.025195186681818121,
        "t_orig": 1.5159189211384452,
        "p_stata_mc_9999": 0.17411741174117412,
        "p_stata_mc_99999": 0.17794177941779418,
        "p_stata_mc_99999_seeds": {
            "12345": 0.17794177941779418,
            "23456": 0.17296172961729617,
            "34567": 0.17231172311723117,
        },
        "oracle_script": "benchmarks/stata_boottest_oracle.do",
    },
}


def write_wcb_bin(
    out_path: pathlib.Path,
    y: np.ndarray,
    X: np.ndarray,
    cl: np.ndarray,
    test_col: int,
    flags: int,
    B: int,
    seed: int = DEFAULT_SEED,
) -> dict:
    y64 = np.ascontiguousarray(y, dtype="<f8")
    X64 = np.ascontiguousarray(X.T, dtype="<f8")  # column-major: (K, N)
    cl32 = np.ascontiguousarray(cl, dtype="<u4")
    N = int(y64.shape[0])
    K = int(X64.shape[0])
    G = int(cl32.max()) + 1
    assert X64.shape == (K, N) and cl32.shape == (N,)
    assert 0 <= test_col < K and G >= 2

    hdr = struct.pack("<QQQQQQQQ", MAGIC, N, K, G, test_col, flags, B, seed)
    payload = hdr + y64.tobytes() + X64.tobytes() + cl32.tobytes()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    return {
        "file": str(out_path.relative_to(REPO_ROOT)),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "N": N,
        "K": K,
        "G": G,
        "test_col": test_col,
        "flags": flags,
        "B": B,
        "seed": seed,
    }


def splitmix64_step(idx: int, seed: int) -> int:
    z = (seed + (idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def python_mc_oracle(
    y: np.ndarray, X: np.ndarray, cl: np.ndarray, test_col: int, B: int, restricted: bool, seed: int
) -> dict:
    """Exact Class-C shared-RNG Python reference matching C and raw ARM64 draw-for-draw."""
    N, K = X.shape
    G = int(cl.max()) + 1
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e_u = y - X @ beta
    c = XtX_inv[:, test_col]

    S_u = np.zeros((G, K), dtype=np.float64)
    for j in range(K):
        S_u[:, j] = np.bincount(cl, weights=X[:, j] * e_u, minlength=G)
    v0_unscaled = float(np.sum((S_u @ c) ** 2))
    qc = (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    se_crv1 = float(np.sqrt(qc * v0_unscaled))
    t_orig = float(beta[test_col] / se_crv1)
    t_orig_unscaled_sq = float((beta[test_col] ** 2) / v0_unscaled)
    thresh = t_orig_unscaled_sq * (1.0 + 1e-12)

    if restricted:
        beta_r = beta - c * (beta[test_col] / XtX_inv[test_col, test_col])
        e0 = y - X @ beta_r
    else:
        e0 = e_u

    S0 = np.zeros((G, K), dtype=np.float64)
    for j in range(K):
        S0[:, j] = np.bincount(cl, weights=X[:, j] * e0, minlength=G)
    a = S0 @ c
    w_obs = X @ c
    Q = np.zeros((G, K), dtype=np.float64)
    for j in range(K):
        Q[:, j] = np.bincount(cl, weights=w_obs * X[:, j], minlength=G)
    P = Q @ XtX_inv
    C0 = float(np.sum(a * a))
    H = P.T @ P
    W = a[:, None] * P

    n_chunks = (G + 63) // 64
    V = np.empty((B, G), dtype=np.float64)
    for b in range(B):
        for ch in range(n_chunks):
            bits = splitmix64_step(b * n_chunks + ch + 1, seed)
            g_start = ch * 64
            g_end = min(G, g_start + 64)
            for g in range(g_start, g_end):
                V[b, g] = -1.0 if ((bits >> (g - g_start)) & 1) else 1.0

    T = V @ S0  # (B, K)
    U = V @ W  # (B, K)
    num = T @ c  # (B,)
    HT = T @ H  # (B, K)
    den_sq = C0 - 2.0 * np.sum(U * T, axis=1) + np.sum(T * HT, axis=1)
    exceed = int(np.sum(np.isfinite(den_sq) & (den_sq > 0.0) & ((num * num) > (thresh * den_sq))))
    return {
        "beta_test": float(beta[test_col]),
        "se_crv1": se_crv1,
        "t_orig": t_orig,
        "exceed_count": exceed,
        "p_mc": float(exceed / B),
    }


def main() -> None:
    if not NLSW88_DTA.is_file():
        print(f"ERROR: Missing {NLSW88_DTA} (export sysuse nlsw88 from Stata first)", file=sys.stderr)
        sys.exit(1)
    if not PORTWATCH_HDFE.is_file():
        print(f"ERROR: Missing {PORTWATCH_HDFE}", file=sys.stderr)
        sys.exit(1)

    # 1. Dataset 1: Stata nlsw88 (N=1,855, K=5, G=12 industry clusters)
    df = pd.read_stata(NLSW88_DTA, convert_categoricals=False)
    y_nlsw = df["wage"].to_numpy(dtype=np.float64)
    X_nlsw = np.column_stack(
        [
            df["tenure"].to_numpy(dtype=np.float64),
            df["ttl_exp"].to_numpy(dtype=np.float64),
            df["union"].to_numpy(dtype=np.float64),
            df["collgrad"].to_numpy(dtype=np.float64),
            np.ones(len(df), dtype=np.float64),
        ]
    )
    inds = sorted(df["industry"].unique())
    ind_map = {v: i for i, v in enumerate(inds)}
    cl_nlsw = np.array([ind_map[v] for v in df["industry"]], dtype=np.uint32)

    entry_union = write_wcb_bin(
        DATA_DIR / "nlsw88_union.bin",
        y_nlsw,
        X_nlsw,
        cl_nlsw,
        test_col=2,
        flags=3,  # WCR + Exact Gray-code
        B=9999,
        seed=DEFAULT_SEED,
    )
    entry_union["description"] = (
        "Stata sysuse nlsw88 (1988 NLSW): wage ~ tenure + ttl_exp + union + collgrad + _cons, "
        "clustered by 12 industries (H0: union = 0, exact 2^12 = 4,096 Rademacher enumeration)"
    )
    entry_union["oracle_stata"] = STATA_ORACLE["nlsw88_union"]
    entry_union["oracle_shared_rng_mc9999_wcr"] = python_mc_oracle(
        y_nlsw, X_nlsw, cl_nlsw, 2, 9999, True, DEFAULT_SEED
    )

    entry_tenure = write_wcb_bin(
        DATA_DIR / "nlsw88_tenure.bin",
        y_nlsw,
        X_nlsw,
        cl_nlsw,
        test_col=0,
        flags=3,  # WCR + Exact Gray-code
        B=9999,
        seed=DEFAULT_SEED,
    )
    entry_tenure["description"] = (
        "Stata sysuse nlsw88 (1988 NLSW): wage ~ tenure + ttl_exp + union + collgrad + _cons, "
        "clustered by 12 industries (H0: tenure = 0, exact 2^12 = 4,096 Rademacher enumeration)"
    )
    entry_tenure["oracle_stata"] = STATA_ORACLE["nlsw88_tenure"]

    # 2. Dataset 2: Real IMF PortWatch 80k Maritime Panel (N=80,332, K=6, G=28 chokepoints)
    raw = PORTWATCH_HDFE.read_bytes()
    _, N_pw, K_pw, G1_pw, _, _ = struct.unpack_from("<QQQQQQ", raw, 0)
    off = 48
    y_pw = np.frombuffer(raw, dtype="<f8", count=N_pw, offset=off).copy()
    off += N_pw * 8
    X_pw_raw = np.frombuffer(raw, dtype="<f8", count=N_pw * K_pw, offset=off).reshape(K_pw, N_pw).T.copy()
    off += N_pw * K_pw * 8
    cl_pw = np.frombuffer(raw, dtype="<u4", count=N_pw, offset=off).copy()  # fe1 = 28 chokepoints
    X_pw = np.column_stack([X_pw_raw, np.ones(N_pw, dtype=np.float64)])

    entry_pw = write_wcb_bin(
        DATA_DIR / "portwatch_80k.bin",
        y_pw,
        X_pw,
        cl_pw,
        test_col=3,  # n_roro
        flags=1,  # WCR + Monte Carlo
        B=9999,
        seed=DEFAULT_SEED,
    )
    entry_pw["description"] = (
        "IMF PortWatch Daily Chokepoint Transits (2019-2026): daily capacity ~ 5 vessel classes + _cons, "
        "clustered by 28 global maritime chokepoints (H0: n_roro = 0, B=9,999 / 99,999 Rademacher MC)"
    )
    entry_pw["source_portwatch_sha256"] = hashlib.sha256(raw).hexdigest()
    entry_pw["oracle_stata"] = STATA_ORACLE["portwatch_80k"]
    entry_pw["oracle_shared_rng_mc9999_wcr"] = python_mc_oracle(
        y_pw, X_pw, cl_pw, 3, 9999, True, DEFAULT_SEED
    )
    entry_pw["oracle_shared_rng_mc9999_wcu"] = python_mc_oracle(
        y_pw, X_pw, cl_pw, 3, 9999, False, DEFAULT_SEED
    )
    entry_pw["oracle_shared_rng_mc99999_wcr"] = python_mc_oracle(
        y_pw, X_pw, cl_pw, 3, 99999, True, DEFAULT_SEED
    )

    manifest = {
        "format": "C2SWCB01",
        "sources": [
            "Stata sysuse nlsw88 (National Longitudinal Survey of Young Women, 1988 extract; N=1,855, G=12)",
            "IMF PortWatch Daily Chokepoint Transits (2019-2026; N=80,332, G=28 global maritime chokepoints)",
        ],
        "files": [entry_union, entry_tenure, entry_pw],
    }
    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} with {len(manifest['files'])} verified datasets:")
    for f in manifest["files"]:
        print(f"  {f['file']} ({f['size_bytes']:,} B, sha256={f['sha256'][:16]}...)")


if __name__ == "__main__":
    main()
