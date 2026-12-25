<div align="center">

# boottest-silicon

**Roodman-Nielsen-MacKinnon-Webb (2019) Wild Cluster Bootstrap (`boottest`) in Pure Raw ARM64 + 128-bit NEON Machine Code — Zero Compiler, Zero `libc` Calls, Zero `libm` Calls, `16.25 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#5-inside-the-16637-byte-binary-raw-hex-mach-o--live-disassembly)
[![Binary Size](https://img.shields.io/badge/Executable-16.25%20KiB%20(1%2C724%20instrs)-C78B2B?style=flat-square)](#5-inside-the-16637-byte-binary-raw-hex-mach-o--live-disassembly)
[![Stata Parity](https://img.shields.io/badge/StataNow%20boottest%204.5.5-0.00e%2B00%20Exact%20p--Value-1E2924?style=flat-square)](#3-numerical-verification-against-live-statanow-195-se-boottest-455)
[![Speedup](https://img.shields.io/badge/vs.%20StataNow%20SE-59%C3%97%E2%80%93195%C3%97%20E2E-B84A39?style=flat-square)](#1-headline-benchmarks-same-machine-apple-m4--apple-m5)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![boottest-silicon](assets/header.jpg)

</div>

**What happens when you compile the Roodman-Nielsen-MacKinnon-Webb (2019) Wild Cluster Bootstrap (`boottest`) directly from linear algebra to raw 32-bit Apple Silicon ARM64 + 128-bit NEON machine code?**

No Stata (`2,594 MiB`). No `clang`, `as`, `ld`, or `codesign`. Just **one `16,637-byte` (`16.25 KiB`) standalone Apple Silicon Mach-O executable** (`1,724` raw 32-bit AArch64 words: `167` NEON vector ALU/SIMD opcodes + `98` 128-bit `q`-register loads/stores = `265` combined NEON/Q-register instructions; zero `eor.16b v,v,v` non-zeroing stalls; signed inline with raw SHA-256 `LC_CODE_SIGNATURE` bytes; minimal macOS `dyld`/`libSystem.B.dylib` load command required by XNU with **zero imported symbols** in `nm -u`; zero `mov x*, sp`; direct XNU `svc #0x80` syscalls) that:

- **Matches live `StataNow 19.5 SE` + David Roodman's `boottest 4.5.5` (24 Oct 2026) with `0.00e+00` exact p-value error** on Stata's published `nlsw88` industry-clustered benchmark (`G = 12` clusters -> `2^12 = 4,096` exact Gray-code Rademacher enumerations) across all four WCR & WCU tests (`178/4096`, `146/4096`, `246/4096`, `16/4096`), with OLS/CRV1 agreement `<= 1.20e-14` on `nlsw88` and `3.42e-13` (`beta`) / `1.01e-11` (`t_orig`) on `PortWatch 80k`.
- **Runs `58.7×–195×` faster end-to-end than cold-batch `StataNow 19.5 SE` `boottest 4.5.5`** on the exact same Apple M4 (`1.61 ms` vs. `314.69 ms` on `nlsw88`; `7.55 ms` vs. `443.55 ms` on `PortWatch 80k, B = 99,999`) with **`7.8×–25.0×` less RAM**, and **`10.6×–12.6×` faster compute-only** against an already-warm interactive Stata session (`2.83 ms` vs. `30.0 ms` at `B = 9,999`; `5.81 ms` vs. `73.0 ms` at `B = 99,999` after Mata initialization).
- **Matches an equally specialized `K <= 6` single-core `clang -O3 -mcpu=native` baseline to within `0.8%–2.0%` at `B = 99,999`** (`5.81 ms` vs. `5.70 ms` on Apple M4; `7.11 ms` vs. `7.05 ms` on Apple M5, interleaved with identical timer boundaries) while beating generic runtime-`K` `clang -O3 -mcpu=native` by **`2.20×–2.29×`** compute (`12.79 ms` M4 / `16.26 ms` M5). On `B = 9,999`, specialized `K <= 6` C wins by `21%–23%` due to lower Stage 1/2 fixed cost, even though raw ARM64's branchless `eor.16b` sign-flipping loop has `~15%` lower marginal cost per draw (`33.2` vs. `39.2 ns/draw` on M4; `39.2` vs. `46.9 ns/draw` on M5).

```stata
* Exact StataNow 19.5 SE command (314.7 ms cold batch on Apple M4, 35.9 MiB RAM):
regress wage tenure ttl_exp union collgrad, vce(cluster industry)
boottest union, reps(9999) nograph noci
```

```bash
# Exact 16.25 KiB raw ARM64+NEON equivalent (0.057 ms compute / 1.61 ms e2e on the same M4):
./build/silicon_boottest data/nlsw88_union.bin
```

---

## Contents

1. [Headline Benchmarks: Same-Machine Apple M4 & Apple M5](#1-headline-benchmarks-same-machine-apple-m4--apple-m5)
2. [Algorithmic Architecture: O(NK² + GK²) Collapse + Gray-Code + Branchless NEON](#2-algorithmic-architecture-onk--gk-collapse--gray-code--branchless-neon)
3. [Numerical Verification Against Live StataNow 19.5 SE (`boottest 4.5.5`)](#3-numerical-verification-against-live-statanow-195-se-boottest-455)
4. [Real Economic Applications (`nlsw88` & IMF PortWatch 80k)](#4-real-economic-applications-nlsw88--imf-portwatch-80k)
5. [Inside the `16,637-Byte` Binary: Raw Hex, Mach-O & Live Disassembly](#5-inside-the-16637-byte-binary-raw-hex-mach-o--live-disassembly)
6. [Scope, Limitations & Where We Lose](#6-scope-limitations--where-we-lose)
7. [Reproduce Everything (Local 6-Gate CI, Zero Hosted Minutes)](#7-reproduce-everything-local-6-gate-ci-zero-hosted-minutes)

---

## 1. Headline Benchmarks: Same-Machine Apple M4 & Apple M5

![boottest-silicon Benchmarks](assets/benchmark_boottest.png)

**Measurement discipline:** All binary trials are strictly **interleaved** (rotating engine order each round, `15` trials after `3` warmups) with **identical compute-timer boundaries** in ARM64 (`CNTVCT_EL0`) and C (`CLOCK_MONOTONIC_RAW`): timers start strictly **after** `mmap`, header/bounds/cluster-ID validation, and workspace allocation, and stop strictly **before** stdout printing. Both **Specialized `K <= 6` C `-O3`** (`-DSPECIALIZE_K6`, register-resident accumulators + padded interleaved `SW` table matching ARM64) and **Generic runtime-`K` C `-O3`** are reported separately so compiler-vs-specialization effects are completely transparent.

### Panel A: Same-Machine Apple M4 Head-to-Head vs. Live `StataNow 19.5 SE` (`boottest 4.5.5`)

Measured on the exact same Apple M4 (`benchmarks/results_stata_m4.json`; `15` interleaved binary trials; `5` cold batch & `5` warm-session Stata trials via `benchmarks/stata_boottest_oracle.do`; Peak RSS via `/usr/bin/time -l`):

| Workload (Exact Same Apple M4) | Raw ARM64+NEON (`16.25 KiB`, 1-core) | Specialized `K<=6` C `-O3` (`33.5 KiB`, 1-core) | Generic C `-O3` (`33.5 KiB`, 1-core) | Specialized C `-O3` MT (`33.7 KiB`) | Live `StataNow 19.5 SE` `boottest 4.5.5` | Speedup vs. Stata (E2E / Warm Comp) |
|---|---:|---:|---:|---:|---:|---:|
| **A. Stata `nlsw88` Exact Enumeration**<br>`N = 1,855` · `K = 5` · `G = 12` · `2^12 = 4,096` WCR | 0.0573 ms comp<br>**1.61 ms** e2e<br>*(1.44 MiB)* | 0.0588 ms comp<br>1.68 ms e2e<br>*(1.42 MiB)* | 0.0589 ms comp<br>1.67 ms e2e<br>*(1.41 MiB)* | **0.0557 ms** comp*<br>1.68 ms e2e<br>*(1.42 MiB)* | 278.0 ms batch†<br>314.69 ms e2e<br>*(35.94 MiB)* | **195×** e2e<br>*(4,852× vs. batch†)* |
| **B. IMF PortWatch 80k (`B = 9,999`)**<br>`N = 80,332` · `K = 6` · `G = 28` · WCR | 2.83 ms comp<br>4.50 ms e2e<br>*(7.77 MiB)* | 2.17 ms comp<br>3.80 ms e2e<br>*(5.95 MiB)* | 2.91 ms comp<br>4.56 ms e2e<br>*(5.92 MiB)* | **1.95 ms** comp<br>**3.63 ms** e2e<br>*(6.14 MiB)* | 30.0 ms warm<br>367.0 ms batch†<br>399.78 ms e2e *(60.39 MiB)* | **88.8×** e2e<br>**10.6×** warm comp |
| **C. IMF PortWatch 80k (`B = 99,999`)**<br>`N = 80,332` · `K = 6` · `G = 28` · WCR | 5.81 ms comp<br>7.55 ms e2e<br>*(7.77 MiB)* | 5.70 ms comp<br>7.43 ms e2e<br>*(5.95 MiB)* | 12.79 ms comp<br>14.54 ms e2e<br>*(5.92 MiB)* | **2.64 ms** comp<br>**4.37 ms** e2e<br>*(6.13 MiB)* | 73.0 ms warm<br>409.0 ms batch†<br>443.55 ms e2e *(141.05 MiB)* | **58.7×** e2e<br>**12.6×** warm comp |

\* Exact Gray-code enumeration runs serially in `c_boottest_mt`.
† Cold Stata batch `timer` (`278–409 ms`) includes `regress` plus Mata initialization of `boottest`. Warm-session `boottest`-only medians (`30.0 ms` for `B = 9,999`, trials `[33, 30, 30, 30, 32]`; `73.0 ms` for `B = 99,999`, trials `[73, 75, 73, 72, 71]`) were measured inside a warm Stata session after Mata initialization via `benchmarks/stata_boottest_oracle.do` and recorded in `benchmarks/results_stata_m4.json`.

### Panel B: Apple M5 Interleaved 5-Way Comparison

Measured on Apple M5 (`24 GB`, `benchmarks/results_apple_m5.json`, 15 interleaved trials after 3 warmups; binary sizes `16.25 KiB` ARM64, `33.5 KiB` `c_boottest`, `33.5 KiB` `c_boottest_generic`, `33.7 KiB` `c_boottest_mt`; Python uses direct `.venv/bin/python` with zero `uv` wrapper overhead):

| Workload (Apple M5, interleaved) | Raw ARM64+NEON (`16.25 KiB`, 1-core) | Specialized `K<=6` C `-O3` (1-core) | Generic C `-O3` (1-core) | Specialized C `-O3` MT | Python NumPy (vectorized) | ARM64 vs. Specialized / Generic 1-core C |
|---|---:|---:|---:|---:|---:|---:|
| **A. `nlsw88` Exact `4,096` Gray** | 0.0688 ms comp<br>2.51 ms e2e *(1.48 MiB)* | 0.0745 ms comp<br>2.45 ms e2e *(1.48 MiB)* | 0.0773 ms comp<br>2.46 ms e2e *(1.47 MiB)* | **0.0680 ms** comp*<br>**2.32 ms** e2e *(1.48 MiB)* | 0.3888 ms comp<br>49.74 ms e2e *(29.19 MiB)* | **1.08×** vs. K<=6 C<br>**1.12×** vs. generic C |
| **B. PortWatch 80k (`B = 9,999`)** | 3.58 ms comp<br>6.37 ms e2e *(7.81 MiB)* | 2.84 ms comp<br>5.41 ms e2e *(6.02 MiB)* | 3.75 ms comp<br>6.25 ms e2e *(5.98 MiB)* | **2.55 ms** comp<br>**5.00 ms** e2e *(6.20 MiB)* | 10.77 ms comp<br>64.15 ms e2e *(44.42 MiB)* | 0.79× vs. K<=6 C<br>**1.05×** vs. generic C |
| **C. PortWatch 80k (`B = 99,999`)** | 7.11 ms comp<br>10.15 ms e2e *(7.81 MiB)* | 7.05 ms comp<br>9.86 ms e2e *(6.02 MiB)* | 16.26 ms comp<br>18.91 ms e2e *(5.98 MiB)* | **3.35 ms** comp<br>**5.92 ms** e2e *(6.20 MiB)* | 18.39 ms comp<br>73.51 ms e2e *(44.47 MiB)* | **0.99×** (tie) vs. K<=6 C<br>**2.29×** vs. generic C |

**Why the `2.2×` generic-C gap vanishes under equal specialization:** Taking the marginal Monte Carlo cost per draw (`Δcompute / 90,000` from `B = 9,999` to `99,999`), generic runtime-`K` C spends `109.8 ns/draw` (M4) / `139.0 ns/draw` (M5) reloading memory accumulators across runtime-bounded loops. Giving C the same `K <= 6` register-accumulator specialization cuts C to `39.2 ns/draw` (M4) / `46.9 ns/draw` (M5), while raw ARM64's branchless `eor.16b` sign-flipping loop runs at `33.2 ns/draw` (M4) / `39.2 ns/draw` (M5)—about `15%` faster per draw, which offsets ARM64's higher Stage 1/2 fixed cost right around `B = 99,999`. After symmetric Dec 25, 2026 unhandicapping on Apple M5 Max (Panel C below), both sides converge to **`22.86 ns/draw`** and **`~3.00 ms` vs. `2.97 ms`** (`0.989×`).

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

Audited symmetrically on **Apple M5 Max** (`macOS-27.3.1-arm64`, `benchmarks/results_apple_m5_max.json`, `25` strictly interleaved trials after `5` warmups, `clang -O3 -mcpu=native` strict IEEE-754 with **zero `-ffast-math`**):

| Census Field | Value |
|---|---|
| **Primary Workload** | IMF PortWatch 80k WCR (`N = 80,332`, `K = 6`, `G = 28`, `B = 99,999`) |
| **`arm64_ms`** | **`3.0049 ms`** compute median (`min 2.9373 ms`; `5.498 ms` e2e; `6.17 MiB` RSS; pre-fix M5 Max `5.2105 ms` -> `1.73×` faster) |
| **`fair_c_ms`** | **`2.9727 ms`** compute median (`min 2.9349 ms`; `5.214 ms` e2e; `6.19 MiB` RSS; pre-fix M5 Max `5.1698 ms` -> `1.74×` faster) |
| **`live_ratio` (`fair_c_ms / arm64_ms`)** | **`0.989×`** (`0.99×` rounded; `min` ratio `0.999×`; 31-trial 2-way head-to-head `2.8907 / 2.8833 = 1.003×`; `3.70×` vs. generic runtime-`K` C `11.1218 ms`; `2.39×` slower than multi-core NEON-C `1.2552 ms`) |
| **`prior_ratio`** | `0.99×` (Apple M5: `7.0534 / 7.1091 = 0.992×`; pre-fix M5 Max: `5.1698 / 5.2105 = 0.992×`) |
| **`handicap_fixed`** | **Symmetric both sides:** ARM64: replaced all 21 `eor.16b v,v,v` non-zeroing stalls with `movi.2d #0`, converted 2-branch loops (`_mcf_b`, `_mcg_b`, `_gray_loop`) to 1-branch + branchless `cset` exceedance, hoisted all 18 `H` vectors into `v5..v7, v16..v30`, upgraded `_dot_neon` to 4-acc 8-wide NEON, and fused 2-row NEON Stage 1B scatter (removing `e_u/e0/w_obs` temp buffers & cutting RSS `8.02 -> 6.17 MiB`). NEON-C (`-DSPECIALIZE_K6`): added `<arm_neon.h>` strict IEEE-754 4-acc 8-wide Gram dot, 2-row NEON Stage 1B scatter, NEON `veorq_u64` sign-flip MC loop + branchless exceedance, `restrict` qualifiers, and removed dead `e_u/e0` allocations. |
| **`c_ffast_math_check`** | **PASS — ZERO `-ffast-math` / `-Ofast`** (`clang -O3 -mcpu=native` strict IEEE-754 verified in `scripts/verify.sh` and repo grep; `0.00e+00` diff on `BETA_TEST`, `SE_CRV1`, `P_VALUE`, `<= 2.22e-16` on `T_ORIG`, `0/99,999` draw mismatch) |
| **`verdict`** | **STATISTICAL TIE (`0.989×`)** — both raw ARM64+NEON and matched strict-IEEE-754 NEON-C hit identical Apple M5 Max hardware throughput (`22.86 ns/draw`; `nlsw88` exact 4,096 Gray: `0.0344` vs. `0.0395 ms` = `1.15×`; `PortWatch B=9,999`: `0.9104` vs. `0.8726 ms` = `0.96×`). |

| Workload (Apple M5 Max, 25 interleaved trials) | Raw ARM64+NEON (`16.25 KiB`, 1-core) | Matched NEON-C `-O3 -mcpu=native` (1-core) | Generic C `-O3` (1-core) | Matched NEON-C MT | Python NumPy | `fair_c / arm64` |
|---|---:|---:|---:|---:|---:|---:|
| **A. `nlsw88` Exact `4,096` Gray** | **0.0344 ms** comp *(1.66 MiB)* | 0.0395 ms comp *(1.67 MiB)* | 0.0555 ms comp | 0.0439 ms comp* | 0.3120 ms comp | **1.15×** |
| **B. PortWatch 80k (`B = 9,999`)** | 0.9104 ms comp *(6.17 MiB)* | **0.8726 ms** comp *(6.19 MiB)* | 2.6289 ms comp | 1.1003 ms comp | 7.5186 ms comp | **0.96×** |
| **C. PortWatch 80k (`B = 99,999`)** | 3.0049 ms comp *(6.17 MiB)* | 2.9727 ms comp *(6.19 MiB)* | 11.1218 ms comp | **1.2552 ms** comp | 12.5483 ms comp | **0.989×** (tie) |

---

## 2. Algorithmic Architecture: O(NK² + GK²) Collapse + Gray-Code + Branchless NEON

```mermaid
flowchart LR
    A["C2SWCB01 Binary<br/>(y, X, cl)"] -->|"XNU svc #0x80<br/>open + lseek + mmap"| B["Stage 1: 4-Wide NEON<br/>O(NK^2) X'X, X'y & Gauss-Jordan<br/>OLS + CRV1 SE + t_orig"]
    B --> C["Stage 2: O(NK + GK^2)<br/>Cluster Collapse<br/>S_g, W_g, C0, H = P'P"]
    C -->|"G <= 16 (Exact)"| D["Stage 3A: Gray-Code<br/>2^(G-1) Symmetric Pairs<br/>RBIT+CLZ + 64-Step Refresh"]
    C -->|"Monte Carlo (B draws)"| E["Stage 3B: SplitMix64 +<br/>Branchless NEON Sign-Flip<br/>lsl #63 + dup.2d + eor.16b"]
    D --> F["Stage 4: CNTVCT_EL0 Timer<br/>+ 17-Digit FP64 stdout<br/>(zero libc / snprintf)"]
    E --> F
```

Naive wild cluster bootstrap costs $O(B N K)$ per test because it regenerates observation-level residuals $e^*_i = v_{g(i)} e_{0,i}$ on every draw. Following Roodman, Nielsen, MacKinnon, and Webb (2019), we pay $O(N K^2 + G K^2)$ total one-time preprocessing ($O(N K^2)$ for the $K \times K$ Gram matrix $X^\top X$ and $O(N K + G K^2)$ for the cluster collapse), then run every bootstrap draw in $O(G K + K^2)$ independent of $N$:

1. **$O(N K + G K^2)$ Cluster-Projection Collapse:** Let $c = [(X^\top X)^{-1}]_{:, j_0} \in \mathbb{R}^K$ and let $e_0$ be either the closed-form restricted-null residuals $y - X\hat\beta_r$ (**WCR**) or unrestricted residuals $e_u$ (**WCU**). Define per-cluster score $s_g = \sum_{i \in g} X_i e_{0,i}$, scalar projection $a_g = c^\top s_g$, and cluster leverage row:
   $$P_g = c^\top (X_g^\top X_g) (X^\top X)^{-1} = \Big(\sum_{i \in g} \underbrace{(c^\top X_i)}_{w_i} X_i^\top\Big) (X^\top X)^{-1}$$
   Computing $w_i = c^\top X_i$ once via vectorized NEON AXPY reduces observation scatter work from $O(N K^2)$ to $O(N K)$ and avoids forming $G$ separate $K \times K$ matrices.

2. **Rademacher Variance Quadratic Identity ($v_g^2 \equiv 1$):** For any Rademacher vector $v \in \{-1, +1\}^G$, let $T(v) = \sum_g v_g s_g$ and $W_g = a_g P_g$, $U(v) = \sum_g v_g W_g$. Since $v_g^2 = 1$, the bootstrap CRV1 denominator collapses from an $O(G K)$ per-draw cluster loop to an $O(K^2)$ quadratic form:
   $$\sum_{g=0}^{G-1} \big(v_g a_g - P_g^\top T(v)\big)^2 = \underbrace{\sum_{g=0}^{G-1} a_g^2}_{C_0} \;-\; 2\, U(v)^\top T(v) \;+\; T(v)^\top \underbrace{\Big(\sum_{g=0}^{G-1} P_g P_g^\top\Big)}_{H} T(v)$$
   We require strictly positive finite `den_sq > 0` and compare $\text{num}^2 > \text{thresh} \cdot \text{den}^2$ with zero divisions and zero square roots in the inner loop (using $\text{thresh} = t^2_{\text{unscaled}}(1 + 10^{-12})$ to match Roodman's strict `>` tie convention so WCR identity draws $v = \pm \mathbf{1}_G$ are not miscounted by 1-ULP rounding; NaN or non-positive denominators are never counted as exceedances).

3. **Exact Gray-Code Enumeration (`G <= 16`) & Branchless NEON Sign-Flipping (`MC`):**
   - Because $t^2(-v) \equiv t^2(v)$, exact enumeration sweeps $2^{G-1}$ symmetric pairs in binary-reflected Gray code (`gflip = ctz(m)` via 2-cycle `rbit` + `clz`), updating $T, U$ in $O(K)$ via `fmla.2d` and refreshing from scratch every 64 steps to bound floating-point accumulation drift.
   - For Monte Carlo (`B = 9,999` / `99,999`), deterministic counter-based SplitMix64 generates 64 Rademacher bits in 6 arithmetic instructions (plus 1 index increment); `lsl x6, x8, #63` + `dup.2d v7, x6` + `eor.16b` flips IEEE-754 sign bits across 2 FP64 lanes simultaneously with zero branches and zero FP multiplies, accumulating directly into register-resident NEON vectors `v16..v21` (for $K \le 6$, with a general NEON fallback for $7 \le K \le 16$).

---

## 3. Numerical Verification Against Live `StataNow 19.5 SE` (`boottest 4.5.5`)

**Empirical Parity Summary (reproducible via `benchmarks/stata_boottest_oracle.do` and `pytest`):**
- **Exact Gray-Code Rademacher (`nlsw88`, `G = 12`, `2^12 = 4,096` draws):** **Class A / Exact Rational**, `0.00e+00` p-value error (`0` draws difference out of `4,096`) across all 4 WCR/WCU tests vs. live `StataNow 19.5 SE` `boottest 4.5.5`.
- **OLS / CRV1 (`BETA_TEST`, `SE_CRV1`, `T_ORIG`):** **Class A** (closed-form linear), `<= 1.20e-14` absolute error on `nlsw88` (`K = 5, N = 1,855`) and `3.42e-13` (`beta`), `5.87e-14` (`SE_CRV1`), `1.01e-11` (`t_orig`) on `PortWatch 80k` (`K = 6, N = 80,332`). (Note: our standalone ARM64 float printer uses iterative base-10 scaling rather than correctly-rounded Ryu/Dragonbox, which can introduce 1–2 ULPs in the 17th printed digit.)
- **Monte Carlo Rademacher (`PortWatch 80k`, `B = 9,999` / `99,999`):** **Class C**, `0.00e+00` (`0` draws difference out of `99,999`) across `silicon_boottest`, `c_boottest` (`K <= 6`), `c_boottest_generic`, `c_boottest_mt`, and NumPy using identical SplitMix64 draws. Against Stata's independent Mersenne Twister stream at `B = 99,999`: seed `12345` gave `0.17794` vs. our `0.17407`—a gap of `0.00387`, which exceeds the two-independent-stream 95% bound of `±0.00334` (`z = 2.27`, two-sided `p = 0.023`). Running 3 independent Stata seeds via `benchmarks/stata_boottest_oracle.do` (`seed(12345) = 0.17794`, `seed(23456) = 0.17296`, `seed(34567) = 0.17231`, 3-seed mean `0.17441`) confirms seed `12345` was a normal tail draw: our `0.17407` sits `0.00033` (`z = -0.24`) from Stata's 3-seed mean.

### Panel A: Exact Enumeration on Stata `nlsw88` (`N = 1,855`, `K = 5`, `G = 12` Industry Clusters)

| Test Specification | Quantity | Live `StataNow 19.5 SE` `boottest 4.5.5` | Raw ARM64 `silicon_boottest` (`16.25 KiB`) | Abs Error |
|---|---|---:|---:|---:|
| `H0: union = 0` (**WCR**) | `BETA_TEST` | `0.91681129711270326` | `9.1681129711271524e-01` | `1.20e-14` |
| `H0: union = 0` (**WCR**) | `SE_CRV1` | `0.39736615724635249` | `3.9736615724635643e-01` | `3.94e-15` |
| `H0: union = 0` (**WCR**) | `T_ORIG` | `2.3072203819922033` | `2.3072203819922104e+00` | `7.11e-15` |
| `H0: union = 0` (**WCR**) | `P_EXACT_GRAY` (`178 / 4096`) | `0.04345703125` | `4.3457031250000000e-02` | **`0.00e+00`** |
| `H0: union = 0` (**WCU**) | `P_EXACT_GRAY` (`146 / 4096`) | `0.03564453125` | `3.5644531250000000e-02` | **`0.00e+00`** |
| `H0: tenure = 0` (**WCR**) | `BETA_TEST` | `0.040159893974798404` | `4.0159893974797571e-02` | `8.33e-16` |
| `H0: tenure = 0` (**WCR**) | `SE_CRV1` | `0.015133711880783144` | `1.5133711880782783e-02` | `3.61e-16` |
| `H0: tenure = 0` (**WCR**) | `T_ORIG` | `2.6536711079978748` | `2.6536711079978827e+00` | `7.99e-15` |
| `H0: tenure = 0` (**WCR**) | `P_EXACT_GRAY` (`246 / 4096`) | `0.06005859375` | `6.0058593750000000e-02` | **`0.00e+00`** |
| `H0: tenure = 0` (**WCU**) | `P_EXACT_GRAY` (`16 / 4096`) | `0.00390625` | `3.9062500000000000e-03` | **`0.00e+00`** |

### Panel B: IMF PortWatch 80k (`N = 80,332`, `K = 6`, `G = 28` Chokepoints, `H0: n_roro = 0`)

| Quantity | Live `StataNow 19.5 SE` | C `-O3` (`K<=6` / Generic / MT) & NumPy (Shared RNG) | Raw ARM64 `silicon_boottest` | Abs Error (vs. Oracle) |
|---|---:|---:|---:|---:|
| `BETA_TEST` | `0.038193860212583447` | `3.8193860212249825e-02` | `3.8193860212240994e-02` | `3.42e-13` (vs. Stata) |
| `SE_CRV1` | `0.025195186681818121` | `2.5195186681760056e-02` | `2.5195186681759399e-02` | `5.87e-14` (vs. Stata) |
| `T_ORIG` | `1.5159189211384452` | `1.5159189211286972e+00` | `1.5159189211283860e+00` | `1.01e-11` (vs. Stata) |
| `P_MC_9999` (**WCR**, `1,712 / 9,999`) | *(0.17412 indep. MT19937)* | `1.7121712171217121e-01` | `1.7121712171217120e-01` | **`0.00e+00`** (Class C) |
| `P_MC_9999` (**WCU**, `1,525 / 9,999`) | — | `1.5251525152515253e-01` | `1.5251525152515253e-01` | **`0.00e+00`** (Class C) |
| `P_MC_99999` (**WCR**, `17,407 / 99,999`) | *(3-seed mean `0.17441`; seeds `0.17794`, `0.17296`, `0.17231`)* | `1.7407174071740716e-01` | `1.7407174071740717e-01` | **`0.00e+00`** (Class C) |

---

## 4. Real Economic Applications (`nlsw88` & IMF PortWatch 80k)

All datasets carry full primary-source provenance and SHA-256 receipts in `data/manifest.json` and `scripts/build_data.py`:

1. **Stata `nlsw88` (National Longitudinal Survey of Young Women, 1988 extract, `N = 1,855`, `G = 12` industries):** Extracted via `sysuse nlsw88, clear; keep wage tenure ttl_exp union collgrad industry; drop if missing(...)` (`391` incomplete rows dropped from `2,246`, reproducible via `benchmarks/stata_boottest_oracle.do`). With only 12 industry clusters, conventional asymptotic CRV1 $t(11)$ gives $p = 0.022$ for `tenure`, whereas exact restricted-null Rademacher enumeration (**WCR**, `246/4096`) yields **`p = 0.0601`**—reversing significance at the 5% level. Meanwhile `union` stays significant under exact WCR (`178/4096 = 0.0435`), illustrating why imposing the null (WCR vs. WCU `0.0039` on `tenure`) matters in applied work.
2. **IMF PortWatch Global Maritime Chokepoints (`https://portwatch.imf.org/`, `2019–2026`, `N = 80,332`, `G = 28` chokepoints):** Packaged from the companion `reghdfe-silicon` derived binary `portwatch_hdfe_80k.bin` (retrieved `2026-12-23`, SHA-256 pinned in `data/manifest.json`). Regressing daily transit capacity (`Mt`) on 5 vessel classes (`container`, `dry_bulk`, `general_cargo`, `roro`, `tanker`) plus constant clustered across 28 chokepoints (Suez, Panama, Malacca, Hormuz, Bab el-Mandeb, etc.), asymptotic CRV1 reports `t = 1.5159` ($p = 0.141$) on Ro-Ro vessel transits (`n_roro`), while WCR wild cluster bootstrap (`B = 99,999`) widens inference to **`p = 0.1741`**.

---

## 5. Inside the `16,637-Byte` Binary: Raw Hex, Mach-O & Live Disassembly

`silicon/macho.py` writes a complete macOS ARM64 Mach-O executable directly from Python stdlib: `6,896 B` (`1,724` raw 32-bit instructions: `167` NEON vector ALU/SIMD opcodes + `98` 128-bit `q`-register loads/stores = `265` combined NEON/Q-register instructions; zero `eor.16b v,v,v` self-zeroing stalls) in `__TEXT,__text`, `396 B` in `__TEXT,__const`, and a `253 B` inline SHA-256 `CS_CodeDirectory` (`v=20400`, `flags=0x20002`) in `__LINKEDIT`. macOS `dyld` requires minimal `LC_LOAD_DYLINKER` (`/usr/lib/dyld`) and `LC_LOAD_DYLIB` (`/usr/lib/libSystem.B.dylib`) load commands to launch a user-space Mach-O on Apple Silicon, but `nm -u build/silicon_boottest` returns **zero undefined symbols** (zero `libc`/`libm` function calls—every syscall is a direct `svc #0x80` trap), and `codesign -vvv` verifies valid on disk.

### A. Entry Point & Direct XNU Syscall (`otool -tvj build/silicon_boottest`)

```text
  Virtual Addr      Raw 32-bit Hex  Disassembly                   Meaning
  ─────────────────────────────────────────────────────────────────────────────────────────────
  0000000100001000  f100081f        cmp     x0, #0x2              ; require argc >= 2
  0000000100001004  5400008a        b.ge    0x100001014           ; proceed if argv[1] present
  0000000100001008  d2800020        mov     x0, #0x1              ; exit code 1
  000000010000100c  d2800030        mov     x16, #0x1             ; XNU SYS_exit
  0000000100001010  d4001001        svc     #0x80                 ; direct kernel trap (no libc)
  0000000100001014  d10843ff        sub     sp, sp, #0x210        ; 528 B aligned state frame
  0000000100001018  910043fc        add     x28, sp, #0x10        ; STATE = SP + 16 (zero mov x*,sp)
  0000000100001024  f9400433        ldr     x19, [x1, #0x8]       ; x19 = argv[1]
  0000000100001034  d28000b0        mov     x16, #0x5             ; XNU SYS_open
  0000000100001038  d4001001        svc     #0x80                 ; open C2SWCB01 file directly
```

### B. Branchless Zero-Multiply 128-Bit NEON Sign-Flipping Inner Loop (`0x100001f58`)

```text
  Virtual Addr      Raw 32-bit Hex  Disassembly                   Meaning
  ─────────────────────────────────────────────────────────────────────────────────────────────
  0000000100001f58  d3410106        lsl     x6, x8, #63           ; bit 0 -> IEEE-754 sign bit
  0000000100001f5c  4e080cce        dup.2d  v14, x6               ; broadcast sign mask (2x FP64)
  0000000100001f60  d341fd08        lsr     x8, x8, #1            ; next cluster's Rademacher bit
  0000000100001f64  acc17d4f        ldp     q15, q31, [x10], #0x20; load S_g[0..3] (L1 hit)
  0000000100001f68  6e2e1def        eor.16b v15, v15, v14         ; zero-FMUL sign flip + accum
  0000000100001f6c  4e6fd508        fadd.2d v8, v8, v15           ; T[0..1]
  0000000100001f70  6e2e1fff        eor.16b v31, v31, v14
  0000000100001f74  4e7fd529        fadd.2d v9, v9, v31           ; T[2..3]
  0000000100001f78  acc17d4f        ldp     q15, q31, [x10], #0x20; load S_g[4..5], W_g[0..1]
  0000000100001f7c  6e2e1def        eor.16b v15, v15, v14
  0000000100001f80  4e6fd54a        fadd.2d v10, v10, v15         ; T[4..5]
  0000000100001f84  6e2e1fff        eor.16b v31, v31, v14
  0000000100001f88  4e7fd56b        fadd.2d v11, v11, v31         ; U[0..1]
  0000000100001f8c  acc17d4f        ldp     q15, q31, [x10], #0x20; load W_g[2..5]
  0000000100001f90  6e2e1def        eor.16b v15, v15, v14
  0000000100001f94  4e6fd58c        fadd.2d v12, v12, v15         ; U[2..3]
  0000000100001f98  6e2e1fff        eor.16b v31, v31, v14
  0000000100001f9c  4e7fd5ad        fadd.2d v13, v13, v31         ; U[4..5] (H hoisted v5..v7,v16..v30)
  0000000100001fa0  f10004e7        subs    x7, x7, #0x1          ; loop over chunk clusters
  0000000100001fa4  54fffda1        b.ne    0x100001f58
```

### C. Exact Gray-Code Cluster Flip (`0x100001d60`)

```text
  0000000100001d60  dac00349        rbit    x9, x26               ; reverse bits of Gray step m
  0000000100001d64  dac01129        clz     x9, x9                ; gflip = ctz(m) in 2 cycles
  0000000100001d68  fc697ac0        ldr     d0, [x22, x9, lsl #3] ; load sgn[gflip]
  0000000100001d6c  1e614000        fneg    d0, d0                ; flip single cluster sign
```

---

## 6. Scope, Limitations & Where We Lose

Every claim in this repository is scoped explicitly to what has been implemented and measured:

| Dimension | Supported / Measured | Not Supported / Where We Lose |
|---|---|---|
| **Matched `K <= 6` NEON-C `-O3` (1-core)** | Raw ARM64 (`16.25 KiB`) ties matched strict-IEEE-754 `<arm_neon.h>` `clang -O3 -mcpu=native` on Apple M5 Max at `B = 99,999` (`3.0049` vs. `2.9727 ms` = `0.989×`; both `22.86 ns/draw`), beats it on `nlsw88` exact Gray (`0.0344` vs. `0.0395 ms` = `1.15×`), and beats generic runtime-`K` C `-O3` by **`3.70×`** (`11.1218 ms`). | **Matched `K <= 6` NEON-C `-O3`** matches raw ARM64 at `B = 99,999` (`0.989×`) and edges it by `4%` at `B = 9,999` (`0.8726` vs. `0.9104 ms` on M5 Max) with full C portability. |
| **Multi-core C `-O3` (`c_boottest_mt`)** | Single-threaded raw ARM64 beats `c_boottest_mt` on `nlsw88` exact Gray-code (where `c_boottest_mt` runs serially). | **Loses to multi-core `clang -O3` (`c_boottest_mt`)** on `PortWatch 80k` (`3.00` vs. `1.26 ms` on M5 Max; `5.81` vs. `2.64 ms` on M4) because `silicon_boottest` is single-threaded (no `pthread_create` / `bsdthread_create`). |
| **Memory footprint (RSS)** | Uses **`7.8×–25.0×` less RAM than StataNow SE** (`1.44–7.77 MiB` vs. `35.94–141.05 MiB`), **`5.7×–19.7×` less than Python NumPy**, and **matches `c_boottest` RSS (`6.17` vs. `6.19 MiB`)** after fusing Stage 1B residuals + scatter. | Eliminating `e_u/e0/w_obs` temp buffers removed the earlier `1.8 MiB` RSS overhead on 80k rows; remaining RSS is dominated by the `4.6 MiB` mmap'd input binary. |
| **Small-workload launch overhead** | On M4 `nlsw88`, ARM64 wins e2e (`1.61` vs. `1.68 ms`). | On M5 `nlsw88`, e2e launch time is `2.51 ms` vs. `2.45 ms` for C `-O3` (OS `execve`/`mmap` dominates 69 µs compute). |
| **Numerical & input guards** | Validates `N > K`, `1 <= K <= 16`, `G >= 2`, `B > 0` (MC), `file_size >= expected`, `0 <= cl[i] < G`, `|pivot| >= 1e-18` (finite), `V0 > 0` (finite), finite `den_sq > 0`, and NaN/Inf-safe float printing. | Does not perform rank-revealing QR/SVD for near-collinear designs (`cond(X'X) > 10^14`); fails cleanly with exit code 6 when `|pivot| < 1e-18`. |
| **Statistical scope** | Single linear hypothesis $H_0: \beta_{j_0} = 0$, one-way clustering, WCR & WCU, Rademacher weights (exact Gray-code for $G \le 16$; SplitMix64 MC for arbitrary $G$), $1 \le K \le 16$. | **Not yet implemented:** Webb 6-point / Mammen / normal weights, confidence-interval test inversion (root-finding loop), multi-way clustering, multi-parameter $q > 1$ Wald $F$-tests, IV/WRE (`ivreg2`), absorbed HDFE (`reghdfe`+`boottest`), equal-tailed p-values. |
| **Statistical caveat** | Exact enumeration eliminates Monte Carlo error completely. | As Roodman et al. (2019) emphasize, very few treated clusters ($G_1 \le 3$) remain a fundamental statistical identification problem at any speed. |
| **Platform & Mach-O linkage** | Apple Silicon macOS (`arm64`) only. Zero `nm -u` symbols, direct `svc #0x80` syscalls. | Requires minimal `dyld`/`libSystem.B.dylib` Mach-O load commands for XNU launch; not portable to x86-64 or Linux without a separate ELF emitter. |

---

## 7. Reproduce Everything (Local 6-Gate CI, Zero Hosted Minutes)

```bash
# 1. Emit build/silicon_boottest (16,637 bytes, Python stdlib only, zero compiler)
PYTHONPATH=. python3 silicon/kernel_boottest.py

# 2. Run on Stata nlsw88 (exact 2^12 = 4,096 WCR & WCU) and IMF PortWatch 80k
./build/silicon_boottest data/nlsw88_union.bin
./build/silicon_boottest data/nlsw88_union.bin 0 wcu
./build/silicon_boottest data/portwatch_80k.bin 9999
./build/silicon_boottest data/portwatch_80k.bin 99999

# 3. Inspect raw ARM64/NEON disassembly, linkage, and inline SHA-256 signature
otool -tvj build/silicon_boottest | head -n 30
nm -u build/silicon_boottest
codesign -vvv build/silicon_boottest

# 4. Run full 6-gate local verification suite (emits binary, compiles specialized K<=6 C,
#    generic C, and multi-core C, runs ruff, runs parity + safety + hygiene pytest suite,
#    verifies SHA-256 manifest)
bash scripts/verify.sh

# 5. Re-run interleaved Apple Silicon benchmarks & regenerate benchmark figure
PYTHONPATH=. uv run --with numpy python3 benchmarks/run_benchmarks.py
PYTHONPATH=. uv run --with numpy,matplotlib python3 benchmarks/plot_results.py

# 6. Reproduce StataNow 19.5 SE oracle & warm-session timings (requires Stata + ssc install boottest)
# stata-se -b do benchmarks/stata_boottest_oracle.do
```

### References

- Roodman, D., Nielsen, M. Ø., MacKinnon, J. G., & Webb, M. D. (2019). *Fast and wild: Bootstrap inference in Stata using `boottest`*. The Stata Journal, 19(1), 4–60.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). *Bootstrap-based improvements for inference with clustered errors*. Review of Economics and Statistics, 90(3), 414–427.
- IMF PortWatch Daily Chokepoint Transits (2019–2026), International Monetary Fund & University of Oxford Environmental Change Institute (`https://portwatch.imf.org/`).

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (boottest-silicon — Apple M5 Max Census Dec 25, 2026):** **No for general production (`0.989×`, statistical tie vs. matched strict-IEEE-754 NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Dead heat (`3.0049 ms` vs. `2.9727 ms` = `0.989×`; `1.15×` on `nlsw88`, `0.96×` on `B=9,999`) after symmetric unhandicapping of both sides (which sped up BOTH ARM64 and NEON-C by `1.73×–1.74×` to identical `22.86 ns/draw`), while multi-core NEON-C (`1.26 ms`) beats 1-core ARM64 `2.39×`. Virtually all of the speedup over generic C (`3.70×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,637 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Generic C (`-O3` runtime-`K`) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload (Apple M5 Max)** (`IMF PortWatch 80k WCR, B=99,999`) | **`3.0049 ms`** (`1.00×`) | `2.9727 ms` (**`0.989×`**) | `11.1218 ms` (`3.70×`) | 12.55 ms (NumPy M5 Max) / 443.6 ms (Stata M4 e2e, `58.7×`) |
| **Binary Footprint & Imports** | **`16,637 B`**, `265` NEON/Q ops, **`0` libc/libm imports** | `34 KiB` (`clang`/LLVM; same backend as `rustc`) | `34 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
