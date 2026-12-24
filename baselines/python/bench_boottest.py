"""NumPy reference implementation of Roodman-Nielsen-MacKinnon-Webb (2019) Wild Cluster Bootstrap.

Reads `C2SWCB01` binaries and implements the exact same cluster-sufficient-statistic collapse,
Gray-code Rademacher enumeration, and SplitMix64 counter-based Rademacher Monte Carlo as
`build/silicon_boottest` and `build/c_boottest`.
"""

from __future__ import annotations

import pathlib
import struct
import sys
import time

import numpy as np

MAGIC = struct.unpack("<Q", b"C2SWCB01")[0]


def splitmix64_vec(indices: np.ndarray, seed: int) -> np.ndarray:
    """Vectorized 64-bit unsigned SplitMix64 matching C and ARM64 bit-for-bit."""
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + indices.astype(np.uint64) * c1
        z = (z ^ (z >> np.uint64(30))) * c2
        z = (z ^ (z >> np.uint64(27))) * c3
        return z ^ (z >> np.uint64(31))


def run_boottest(path: pathlib.Path, b_override: int = 0, mode_arg: str = "") -> dict[str, object]:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Truncated header in {path}")
    magic, N, K, G, test_col, flags, B, seed = struct.unpack_from("<QQQQQQQQ", raw, 0)
    if magic != MAGIC:
        raise ValueError(f"Bad magic in {path}")
    if K == 0 or K > 16 or G < 2 or test_col >= K or N <= K:
        raise ValueError(f"Invalid header dimensions in {path}")
    if b_override > 0:
        B = b_override
        flags &= ~2
    if mode_arg:
        ml = mode_arg.lower()
        ch = ml[2] if ml.startswith("w") and len(ml) >= 3 else ml[0]
        if ch in ("u", "0"):
            flags &= ~1
        elif ch in ("r", "1"):
            flags |= 1
        elif ch == "e":
            flags |= 2
    use_exact = bool(flags & 2) and G <= 16
    if not use_exact and B == 0:
        raise ValueError("B must be > 0 for Monte Carlo mode")
    expected_bytes = 64 + (K + 1) * N * 8 + N * 4
    if len(raw) < expected_bytes:
        raise ValueError(f"Truncated payload in {path}: {len(raw)} < {expected_bytes}")

    off = 64
    y = np.frombuffer(raw, dtype="<f8", count=N, offset=off)
    off += N * 8
    X = np.frombuffer(raw, dtype="<f8", count=N * K, offset=off).reshape(K, N).T
    off += N * K * 8
    cl = np.frombuffer(raw, dtype="<u4", count=N, offset=off)
    if int(cl.max()) >= G:
        raise ValueError("Cluster ID out of bounds [0, G)")

    t0 = time.perf_counter()

    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e_u = y - X @ beta
    c = XtX_inv[:, test_col]

    S_u = np.zeros((G, K), dtype=np.float64)
    for j in range(K):
        S_u[:, j] = np.bincount(cl, weights=X[:, j] * e_u, minlength=G)
    v0_unscaled = float(np.sum((S_u @ c) ** 2))
    if not np.isfinite(v0_unscaled) or v0_unscaled <= 0.0:
        raise ValueError("Non-positive or non-finite original clustered variance")
    qc = (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    se_crv1 = float(np.sqrt(qc * v0_unscaled))
    t_orig = float(beta[test_col] / se_crv1)
    thresh = float((beta[test_col] ** 2) / v0_unscaled) * (1.0 + 1e-12)

    restricted = bool(flags & 1)
    if restricted:
        beta_r = beta - c * (beta[test_col] / XtX_inv[test_col, test_col])
        e0 = y - X @ beta_r
        S0 = np.zeros((G, K), dtype=np.float64)
        for j in range(K):
            S0[:, j] = np.bincount(cl, weights=X[:, j] * e0, minlength=G)
    else:
        S0 = S_u

    a = S0 @ c
    w_obs = X @ c
    Q = np.zeros((G, K), dtype=np.float64)
    for j in range(K):
        Q[:, j] = np.bincount(cl, weights=w_obs * X[:, j], minlength=G)
    P = Q @ XtX_inv
    C0 = float(np.sum(a * a))
    H = P.T @ P
    W = a[:, None] * P

    if use_exact:
        half_draws = 1 << (G - 1)
        total_draws = 1 << G
        masks = np.arange(half_draws, dtype=np.uint64)[:, None]
        shifts = np.arange(G, dtype=np.uint64)[None, :]
        # Exact enumeration over v_{G-1} = +1 (matches Gray-code universe identically)
        V = np.where((masks >> shifts) & np.uint64(1), -1.0, 1.0)
        T = V @ S0
        U = V @ W
        num = T @ c
        den_sq = C0 - 2.0 * np.sum(U * T, axis=1) + np.sum(T * (T @ H), axis=1)
        exceed = int(np.sum(np.isfinite(den_sq) & (den_sq > 0.0) & ((num * num) > (thresh * den_sq)))) * 2
    else:
        total_draws = B
        n_chunks = (G + 63) // 64
        exceed = 0
        block = 10_000
        for b0 in range(0, B, block):
            b1 = min(B, b0 + block)
            nb = b1 - b0
            V = np.empty((nb, G), dtype=np.float64)
            b_idx = np.arange(b0, b1, dtype=np.uint64)
            for ch in range(n_chunks):
                bits = splitmix64_vec(b_idx * np.uint64(n_chunks) + np.uint64(ch + 1), seed)
                g0 = ch * 64
                g1 = min(G, g0 + 64)
                shifts = np.arange(g1 - g0, dtype=np.uint64)[None, :]
                V[:, g0:g1] = np.where((bits[:, None] >> shifts) & np.uint64(1), -1.0, 1.0)
            T = V @ S0
            U = V @ W
            num = T @ c
            den_sq = C0 - 2.0 * np.sum(U * T, axis=1) + np.sum(T * (T @ H), axis=1)
            exceed += int(np.sum(np.isfinite(den_sq) & (den_sq > 0.0) & ((num * num) > (thresh * den_sq))))

    compute_ms = (time.perf_counter() - t0) * 1000.0
    p_val = exceed / total_draws
    return {
        "N_OBS": N,
        "K_REGS": K,
        "N_CLUSTERS": G,
        "TEST_COL": test_col,
        "MODE": "WCR" if restricted else "WCU",
        "METHOD": "EXACT_GRAY" if use_exact else "MC_RADEMACHER",
        "B_DRAWS": total_draws,
        "EXCEED_COUNT": exceed,
        "BETA_TEST": float(beta[test_col]),
        "SE_CRV1": se_crv1,
        "T_ORIG": t_orig,
        "P_VALUE": p_val,
        "COMPUTE_MS": compute_ms,
    }


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(1)
    b_ov = int(sys.argv[2]) if len(sys.argv) >= 3 else 0
    mode_arg = sys.argv[3] if len(sys.argv) >= 4 else ""
    res = run_boottest(pathlib.Path(sys.argv[1]), b_ov, mode_arg)
    for k, v in res.items():
        if isinstance(v, float):
            print(f"{k}={v:.16e}")
        else:
            print(f"{k}={v}")
    if res["METHOD"] == "EXACT_GRAY":
        print(f"P_EXACT_GRAY={res['P_VALUE']:.16e}")
    elif res["B_DRAWS"] == 9999:
        print(f"P_MC_9999={res['P_VALUE']:.16e}")
    else:
        print(f"P_MC={res['P_VALUE']:.16e}")


if __name__ == "__main__":
    main()
