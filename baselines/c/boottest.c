/*
 * C -O3 -mcpu=native baseline for Roodman-Nielsen-MacKinnon-Webb (2019)
 * Wild Cluster Bootstrap (`boottest`) on `C2SWCB01` binaries.
 *
 * Implements the same econometric algorithm as silicon/kernel_boottest.py:
 *   1. OLS + partial-pivot Gauss-Jordan (X'X)^-1 + CRV1 SE & t_orig
 *   2. WCR (restricted null) or WCU (unrestricted) residual formation
 *   3. O(N*K^2 + G*K^2) Gram + cluster-sufficient-statistic collapse (S_g, W_g, C0, H)
 *   4. Exact Gray-code Rademacher enumeration (2^(G-1) symmetric pairs, refresh every 64 steps)
 *      OR deterministic SplitMix64 counter-based Rademacher Monte Carlo (B draws)
 *
 * Build variants:
 *   Generic 1-core (runtime K):
 *     clang -O3 -mcpu=native -lm baselines/c/boottest.c -o build/c_boottest_generic
 *   Specialized K<=6 1-core (apples-to-apples with ARM64 K<=6 fast path):
 *     clang -O3 -mcpu=native -DSPECIALIZE_K6 -lm baselines/c/boottest.c -o build/c_boottest
 *   Specialized K<=6 multi-core (pthreads):
 *     clang -O3 -mcpu=native -DSPECIALIZE_K6 -DUSE_PTHREADS -pthread -lm baselines/c/boottest.c -o build/c_boottest_mt
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef USE_PTHREADS
#include <pthread.h>
#endif

#if defined(SPECIALIZE_K6) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#define MAGIC_U64 0x3130424357533243ULL /* "C2SWCB01" little-endian */
#define MAX_K 16
#define MAX_DIM (1ULL << 28)

#if defined(SPECIALIZE_K6) && defined(__aarch64__)
static inline double dot_neon_f64(const double *restrict a, const double *restrict b, uint64_t n) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i + 0), vld1q_f64(b + i + 0));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        acc2 = vfmaq_f64(acc2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        acc3 = vfmaq_f64(acc3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }
    acc0 = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
    if (i + 4 <= n) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i + 0), vld1q_f64(b + i + 0));
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        i += 4;
    }
    if (i + 2 <= n) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
        i += 2;
    }
    double s = vaddvq_f64(acc0);
    if (i < n) {
        s = fma(a[i], b[i], s);
    }
    return s;
}
#endif

static inline uint64_t splitmix64_step(uint64_t idx, uint64_t seed) {
    uint64_t z = seed + idx * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int invert_matrix(const double *restrict A, double *restrict Ainv, uint64_t K) {
    double aug[MAX_K][2 * MAX_K];
    for (uint64_t i = 0; i < K; ++i) {
        for (uint64_t j = 0; j < K; ++j) {
            aug[i][j] = A[i * K + j];
            aug[i][K + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (uint64_t col = 0; col < K; ++col) {
        uint64_t piv = col;
        double maxv = fabs(aug[col][col]);
        for (uint64_t r = col + 1; r < K; ++r) {
            double v = fabs(aug[r][col]);
            if (v > maxv) {
                maxv = v;
                piv = r;
            }
        }
        if (maxv < 1e-18 || !isfinite(maxv)) return -1;
        if (piv != col) {
            for (uint64_t j = 0; j < 2 * K; ++j) {
                double tmp = aug[col][j];
                aug[col][j] = aug[piv][j];
                aug[piv][j] = tmp;
            }
        }
        double inv_diag = 1.0 / aug[col][col];
        for (uint64_t j = 0; j < 2 * K; ++j) {
            aug[col][j] *= inv_diag;
        }
        for (uint64_t r = 0; r < K; ++r) {
            if (r == col) continue;
            double f = aug[r][col];
            for (uint64_t j = 0; j < 2 * K; ++j) {
                aug[r][j] -= f * aug[col][j];
            }
        }
    }
    for (uint64_t i = 0; i < K; ++i) {
        for (uint64_t j = 0; j < K; ++j) {
            Ainv[i * K + j] = aug[i][K + j];
        }
    }
    return 0;
}

typedef struct {
    const double *S0;
    const double *W;
    const double *SW_pad;
    const double *c;
    const double *H;
    double C0;
    double thresh;
    uint64_t G;
    uint64_t K;
    uint64_t seed;
    uint64_t b_start;
    uint64_t b_end;
    uint64_t exceed;
} mc_job_t;

#ifdef SPECIALIZE_K6
static void run_mc_range_k6(mc_job_t *restrict job) {
    const uint64_t G = job->G;
    const uint64_t n_chunks = (G + 63) / 64;
    const double *restrict SW = job->SW_pad;
    const double *restrict H = job->H;
    const double C0 = job->C0;
    const double thresh = job->thresh;
    const uint64_t seed = job->seed;

    uint64_t exceed = 0;
#if defined(__aarch64__)
    const float64x2_t c01 = vld1q_f64(job->c + 0);
    const float64x2_t c23 = vld1q_f64(job->c + 2);
    const float64x2_t c45 = vld1q_f64(job->c + 4);
    uint64_t rng_idx = job->b_start * n_chunks + 1;

    for (uint64_t b = job->b_start; b < job->b_end; ++b) {
        float64x2_t t01 = vdupq_n_f64(0.0);
        float64x2_t t23 = vdupq_n_f64(0.0);
        float64x2_t t45 = vdupq_n_f64(0.0);
        float64x2_t u01 = vdupq_n_f64(0.0);
        float64x2_t u23 = vdupq_n_f64(0.0);
        float64x2_t u45 = vdupq_n_f64(0.0);

        const double *restrict sw = SW;
        uint64_t rem_g = G;
        while (rem_g > 0) {
            uint64_t bits = splitmix64_step(rng_idx++, seed);
            uint64_t chunk_len = (rem_g < 64) ? rem_g : 64;
            rem_g -= chunk_len;
            for (uint64_t j = 0; j < chunk_len; ++j) {
                uint64x2_t smask = vdupq_n_u64((bits & 1ULL) << 63);
                bits >>= 1;
                t01 = vaddq_f64(
                    t01, vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vld1q_f64(sw + 0)), smask))
                );
                t23 = vaddq_f64(
                    t23, vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vld1q_f64(sw + 2)), smask))
                );
                t45 = vaddq_f64(
                    t45, vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vld1q_f64(sw + 4)), smask))
                );
                u01 = vaddq_f64(
                    u01, vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vld1q_f64(sw + 6)), smask))
                );
                u23 = vaddq_f64(
                    u23, vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vld1q_f64(sw + 8)), smask))
                );
                u45 = vaddq_f64(
                    u45, vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vld1q_f64(sw + 10)), smask))
                );
                sw += 12;
            }
        }

        double num = vaddvq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(c01, t01), c23, t23), c45, t45));
        double ut = vaddvq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(u01, t01), u23, t23), u45, t45));

        double h0 = vaddvq_f64(
            vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(H + 0), t01), vld1q_f64(H + 2), t23), vld1q_f64(H + 4), t45)
        );
        double h1 = vaddvq_f64(
            vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(H + 6), t01), vld1q_f64(H + 8), t23), vld1q_f64(H + 10), t45)
        );
        float64x2_t tht_v = vmulq_f64((float64x2_t){h0, h1}, t01);

        double h2 = vaddvq_f64(
            vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(H + 12), t01), vld1q_f64(H + 14), t23), vld1q_f64(H + 16), t45)
        );
        double h3 = vaddvq_f64(
            vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(H + 18), t01), vld1q_f64(H + 20), t23), vld1q_f64(H + 22), t45)
        );
        tht_v = vfmaq_f64(tht_v, (float64x2_t){h2, h3}, t23);

        double h4 = vaddvq_f64(
            vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(H + 24), t01), vld1q_f64(H + 26), t23), vld1q_f64(H + 28), t45)
        );
        double h5 = vaddvq_f64(
            vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(H + 30), t01), vld1q_f64(H + 32), t23), vld1q_f64(H + 34), t45)
        );
        tht_v = vfmaq_f64(tht_v, (float64x2_t){h4, h5}, t45);

        double tht = vaddvq_f64(tht_v);
        double den_sq = C0 - 2.0 * ut + tht;
        exceed += (uint64_t)((den_sq > 0.0) & ((num * num) > (thresh * den_sq)));
    }
#else
    const double c0 = job->c[0], c1 = job->c[1], c2 = job->c[2];
    const double c3 = job->c[3], c4 = job->c[4], c5 = job->c[5];

    for (uint64_t b = job->b_start; b < job->b_end; ++b) {
        double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0, t5 = 0.0;
        double u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0, u4 = 0.0, u5 = 0.0;

        for (uint64_t ch = 0; ch < n_chunks; ++ch) {
            uint64_t bits = splitmix64_step(b * n_chunks + ch + 1, seed);
            uint64_t g_start = ch * 64;
            uint64_t g_end = (g_start + 64 < G) ? (g_start + 64) : G;
            for (uint64_t g = g_start; g < g_end; ++g) {
                double sgn = (bits & 1ULL) ? -1.0 : 1.0;
                bits >>= 1;
                const double *restrict sw = SW + g * 12;
                t0 += sgn * sw[0];
                t1 += sgn * sw[1];
                t2 += sgn * sw[2];
                t3 += sgn * sw[3];
                t4 += sgn * sw[4];
                t5 += sgn * sw[5];
                u0 += sgn * sw[6];
                u1 += sgn * sw[7];
                u2 += sgn * sw[8];
                u3 += sgn * sw[9];
                u4 += sgn * sw[10];
                u5 += sgn * sw[11];
            }
        }
        double num = c0 * t0 + c1 * t1 + c2 * t2 + c3 * t3 + c4 * t4 + c5 * t5;
        double ut = u0 * t0 + u1 * t1 + u2 * t2 + u3 * t3 + u4 * t4 + u5 * t5;
        double h0 = H[0] * t0 + H[1] * t1 + H[2] * t2 + H[3] * t3 + H[4] * t4 + H[5] * t5;
        double h1 = H[6] * t0 + H[7] * t1 + H[8] * t2 + H[9] * t3 + H[10] * t4 + H[11] * t5;
        double h2 = H[12] * t0 + H[13] * t1 + H[14] * t2 + H[15] * t3 + H[16] * t4 + H[17] * t5;
        double h3 = H[18] * t0 + H[19] * t1 + H[20] * t2 + H[21] * t3 + H[22] * t4 + H[23] * t5;
        double h4 = H[24] * t0 + H[25] * t1 + H[26] * t2 + H[27] * t3 + H[28] * t4 + H[29] * t5;
        double h5 = H[30] * t0 + H[31] * t1 + H[32] * t2 + H[33] * t3 + H[34] * t4 + H[35] * t5;
        double tht = t0 * h0 + t1 * h1 + t2 * h2 + t3 * h3 + t4 * h4 + t5 * h5;
        double den_sq = C0 - 2.0 * ut + tht;
        exceed += (uint64_t)((den_sq > 0.0) & ((num * num) > (thresh * den_sq)));
    }
#endif
    job->exceed = exceed;
}
#endif

static void run_mc_range(mc_job_t *restrict job) {
#ifdef SPECIALIZE_K6
    if (job->K <= 6 && job->SW_pad != NULL) {
        run_mc_range_k6(job);
        return;
    }
#endif
    const uint64_t G = job->G;
    const uint64_t K = job->K;
    const uint64_t n_chunks = (G + 63) / 64;
    const double *restrict S0 = job->S0;
    const double *restrict W = job->W;
    const double *restrict c = job->c;
    const double *restrict H = job->H;
    const double C0 = job->C0;
    const double thresh = job->thresh;
    const uint64_t seed = job->seed;

    uint64_t exceed = 0;
    double T[MAX_K];
    double U[MAX_K];

    for (uint64_t b = job->b_start; b < job->b_end; ++b) {
        for (uint64_t k = 0; k < K; ++k) {
            T[k] = 0.0;
            U[k] = 0.0;
        }
        for (uint64_t ch = 0; ch < n_chunks; ++ch) {
            uint64_t bits = splitmix64_step(b * n_chunks + ch + 1, seed);
            uint64_t g_start = ch * 64;
            uint64_t g_end = (g_start + 64 < G) ? (g_start + 64) : G;
            for (uint64_t g = g_start; g < g_end; ++g) {
                double sgn = (bits & 1ULL) ? -1.0 : 1.0;
                bits >>= 1;
                const double *sg = S0 + g * K;
                const double *wg = W + g * K;
                for (uint64_t k = 0; k < K; ++k) {
                    T[k] += sgn * sg[k];
                    U[k] += sgn * wg[k];
                }
            }
        }
        double num = 0.0;
        double ut = 0.0;
        double tht = 0.0;
        for (uint64_t i = 0; i < K; ++i) {
            num += c[i] * T[i];
            ut += U[i] * T[i];
            double hi = 0.0;
            const double *Hrow = H + i * K;
            for (uint64_t j = 0; j < K; ++j) {
                hi += Hrow[j] * T[j];
            }
            tht += T[i] * hi;
        }
        double den_sq = C0 - 2.0 * ut + tht;
        if (isfinite(den_sq) && den_sq > 0.0 && (num * num) > (thresh * den_sq)) {
            exceed++;
        }
    }
    job->exceed = exceed;
}

#ifdef USE_PTHREADS
static void *mc_thread_fn(void *arg) {
    run_mc_range((mc_job_t *)arg);
    return NULL;
}
#endif

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;

    uint64_t hdr[8];
    if (read(fd, hdr, 64) != 64) {
        close(fd);
        return 3;
    }
    if (hdr[0] != MAGIC_U64) {
        close(fd);
        return 4;
    }

    uint64_t N = hdr[1];
    uint64_t K = hdr[2];
    uint64_t G = hdr[3];
    uint64_t test_col = hdr[4];
    uint64_t flags = hdr[5];
    uint64_t B = hdr[6];
    uint64_t seed = hdr[7];

    if (K == 0 || K > MAX_K || G < 2 || G > MAX_DIM || test_col >= K || N <= K || N > MAX_DIM) {
        close(fd);
        return 5;
    }

    if (argc >= 3) {
        uint64_t b_arg = strtoull(argv[2], NULL, 10);
        if (b_arg > 0) {
            B = b_arg;
            flags &= ~2ULL; /* switch to MC with B draws */
        }
    }
    if (argc >= 4) {
        const char *m = argv[3];
        char ch = m[0];
        if ((ch == 'w' || ch == 'W') && m[1] != '\0') {
            ch = m[2];
        }
        if (ch == 'u' || ch == 'U' || ch == '0') {
            flags &= ~1ULL; /* WCU */
        } else if (ch == 'r' || ch == 'R' || ch == '1') {
            flags |= 1ULL; /* WCR */
        } else if (ch == 'e' || ch == 'E') {
            flags |= 2ULL; /* exact Gray-code */
        }
    }

    int use_exact = ((flags & 2ULL) != 0) && (G <= 16);
    if (!use_exact && B == 0) {
        close(fd);
        return 5;
    }

    size_t file_size = 64 + (size_t)(K + 1) * (size_t)N * sizeof(double) + (size_t)N * sizeof(uint32_t);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)file_size) {
        close(fd);
        return 3;
    }

    const unsigned char *base = (const unsigned char *)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return 3;

    const double *restrict y = (const double *)(base + 64);
    const double *restrict X = y + N;
    const uint32_t *restrict cl = (const uint32_t *)(X + K * N);

    /* Validate cluster IDs 0 <= cl[i] < G before workspace allocation & compute timer */
    for (uint64_t i = 0; i < N; ++i) {
        if ((uint64_t)cl[i] >= G) {
            munmap((void *)base, file_size);
            return 7;
        }
    }

    /* Allocate workspace BEFORE compute timer (aligned identically with silicon_boottest!) */
    double *restrict S_u = (double *)calloc((size_t)(G * K), sizeof(double));
    double *restrict S0 = (double *)calloc((size_t)(G * K), sizeof(double));
    double *restrict Q = (double *)calloc((size_t)(G * K), sizeof(double));
    double *restrict P = (double *)calloc((size_t)(G * K), sizeof(double));
    double *restrict W = (double *)calloc((size_t)(G * K), sizeof(double));
    double *restrict a_vec = (double *)calloc((size_t)G, sizeof(double));
    double *restrict SW_pad = NULL;
#ifdef SPECIALIZE_K6
    if (K <= 6) {
        SW_pad = (double *)calloc((size_t)(G * 12), sizeof(double));
    }
#endif
    if (!S_u || !S0 || !Q || !P || !W || !a_vec
#ifdef SPECIALIZE_K6
        || (K <= 6 && !SW_pad)
#endif
    ) {
        free(S_u);
        free(S0);
        free(Q);
        free(P);
        free(W);
        free(a_vec);
        free(SW_pad);
        munmap((void *)base, file_size);
        return 6;
    }

    /* Start compute timer AFTER file mmap, input validation, and workspace allocation */
    double t0_ms = now_ms();

    /* Stage 1: Gram matrix X'X and X'y */
    double XtX[MAX_K * MAX_K];
    double Xty[MAX_K];
    for (uint64_t a = 0; a < K; ++a) {
        const double *restrict Xa = X + a * N;
#if defined(SPECIALIZE_K6) && defined(__aarch64__)
        Xty[a] = dot_neon_f64(Xa, y, N);
        for (uint64_t b = a; b < K; ++b) {
            const double *restrict Xb = X + b * N;
            double s = dot_neon_f64(Xa, Xb, N);
            XtX[a * K + b] = s;
            XtX[b * K + a] = s;
        }
#else
        double sy = 0.0;
        for (uint64_t i = 0; i < N; ++i) sy += Xa[i] * y[i];
        Xty[a] = sy;
        for (uint64_t b = a; b < K; ++b) {
            const double *restrict Xb = X + b * N;
            double s = 0.0;
            for (uint64_t i = 0; i < N; ++i) s += Xa[i] * Xb[i];
            XtX[a * K + b] = s;
            XtX[b * K + a] = s;
        }
#endif
    }

    double XtX_inv[MAX_K * MAX_K];
    if (invert_matrix(XtX, XtX_inv, K) != 0) {
        free(S_u);
        free(S0);
        free(Q);
        free(P);
        free(W);
        free(a_vec);
        free(SW_pad);
        munmap((void *)base, file_size);
        return 6;
    }

    double beta[MAX_K];
    double c[MAX_K];
    memset(c, 0, sizeof(c));
    for (uint64_t a = 0; a < K; ++a) {
        double s = 0.0;
        for (uint64_t b = 0; b < K; ++b) s += XtX_inv[a * K + b] * Xty[b];
        beta[a] = s;
        c[a] = XtX_inv[a * K + test_col];
    }

    double beta_r[MAX_K];
    int restricted = (flags & 1ULL) != 0;
    if (restricted) {
        double diag = XtX_inv[test_col * K + test_col];
        if (!(diag > 0.0) || !isfinite(diag)) {
            free(S_u);
            free(S0);
            free(Q);
            free(P);
            free(W);
            free(a_vec);
            free(SW_pad);
            munmap((void *)base, file_size);
            return 6;
        }
        double ratio = beta[test_col] / diag;
        for (uint64_t j = 0; j < K; ++j) beta_r[j] = beta[j] - ratio * c[j];
    } else {
        for (uint64_t j = 0; j < K; ++j) beta_r[j] = beta[j];
    }

#if defined(SPECIALIZE_K6) && defined(__aarch64__)
    if (K == 6) {
        const double *restrict X0 = X + 0 * N;
        const double *restrict X1 = X + 1 * N;
        const double *restrict X2 = X + 2 * N;
        const double *restrict X3 = X + 3 * N;
        const double *restrict X4 = X + 4 * N;
        const double *restrict X5 = X + 5 * N;
        const float64x2_t b01 = vld1q_f64(beta + 0);
        const float64x2_t b23 = vld1q_f64(beta + 2);
        const float64x2_t b45 = vld1q_f64(beta + 4);
        const float64x2_t c01 = vld1q_f64(c + 0);
        const float64x2_t c23 = vld1q_f64(c + 2);
        const float64x2_t c45 = vld1q_f64(c + 4);
        const float64x2_t br01 = vld1q_f64(beta_r + 0);
        const float64x2_t br23 = vld1q_f64(beta_r + 2);
        const float64x2_t br45 = vld1q_f64(beta_r + 4);

        uint64_t i = 0;
        for (; i + 2 <= N; i += 2) {
            float64x2_t yv = vld1q_f64(y + i);
            float64x2_t x0 = vld1q_f64(X0 + i);
            float64x2_t x1 = vld1q_f64(X1 + i);
            float64x2_t x2 = vld1q_f64(X2 + i);
            float64x2_t x3 = vld1q_f64(X3 + i);
            float64x2_t x4 = vld1q_f64(X4 + i);
            float64x2_t x5 = vld1q_f64(X5 + i);

            float64x2_t yhat = vmulq_laneq_f64(x0, b01, 0);
            yhat = vfmaq_laneq_f64(yhat, x1, b01, 1);
            yhat = vfmaq_laneq_f64(yhat, x2, b23, 0);
            yhat = vfmaq_laneq_f64(yhat, x3, b23, 1);
            yhat = vfmaq_laneq_f64(yhat, x4, b45, 0);
            yhat = vfmaq_laneq_f64(yhat, x5, b45, 1);
            float64x2_t ev = vsubq_f64(yv, yhat);

            float64x2_t wv = vmulq_laneq_f64(x0, c01, 0);
            wv = vfmaq_laneq_f64(wv, x1, c01, 1);
            wv = vfmaq_laneq_f64(wv, x2, c23, 0);
            wv = vfmaq_laneq_f64(wv, x3, c23, 1);
            wv = vfmaq_laneq_f64(wv, x4, c45, 0);
            wv = vfmaq_laneq_f64(wv, x5, c45, 1);

            float64x2_t e0v = ev;
            if (restricted) {
                float64x2_t yhat_r = vmulq_laneq_f64(x0, br01, 0);
                yhat_r = vfmaq_laneq_f64(yhat_r, x1, br01, 1);
                yhat_r = vfmaq_laneq_f64(yhat_r, x2, br23, 0);
                yhat_r = vfmaq_laneq_f64(yhat_r, x3, br23, 1);
                yhat_r = vfmaq_laneq_f64(yhat_r, x4, br45, 0);
                yhat_r = vfmaq_laneq_f64(yhat_r, x5, br45, 1);
                e0v = vsubq_f64(yv, yhat_r);
            }

            float64x2_t r0_01 = vtrn1q_f64(x0, x1);
            float64x2_t r1_01 = vtrn2q_f64(x0, x1);
            float64x2_t r0_23 = vtrn1q_f64(x2, x3);
            float64x2_t r1_23 = vtrn2q_f64(x2, x3);
            float64x2_t r0_45 = vtrn1q_f64(x4, x5);
            float64x2_t r1_45 = vtrn2q_f64(x4, x5);

            size_t off0 = (size_t)cl[i] * 6;
            double *su0 = S_u + off0;
            double *s00 = S0 + off0;
            double *q0 = Q + off0;
            vst1q_f64(su0 + 0, vfmaq_laneq_f64(vld1q_f64(su0 + 0), r0_01, ev, 0));
            vst1q_f64(su0 + 2, vfmaq_laneq_f64(vld1q_f64(su0 + 2), r0_23, ev, 0));
            vst1q_f64(su0 + 4, vfmaq_laneq_f64(vld1q_f64(su0 + 4), r0_45, ev, 0));
            vst1q_f64(s00 + 0, vfmaq_laneq_f64(vld1q_f64(s00 + 0), r0_01, e0v, 0));
            vst1q_f64(s00 + 2, vfmaq_laneq_f64(vld1q_f64(s00 + 2), r0_23, e0v, 0));
            vst1q_f64(s00 + 4, vfmaq_laneq_f64(vld1q_f64(s00 + 4), r0_45, e0v, 0));
            vst1q_f64(q0 + 0, vfmaq_laneq_f64(vld1q_f64(q0 + 0), r0_01, wv, 0));
            vst1q_f64(q0 + 2, vfmaq_laneq_f64(vld1q_f64(q0 + 2), r0_23, wv, 0));
            vst1q_f64(q0 + 4, vfmaq_laneq_f64(vld1q_f64(q0 + 4), r0_45, wv, 0));

            size_t off1 = (size_t)cl[i + 1] * 6;
            double *su1 = S_u + off1;
            double *s01 = S0 + off1;
            double *q1 = Q + off1;
            vst1q_f64(su1 + 0, vfmaq_laneq_f64(vld1q_f64(su1 + 0), r1_01, ev, 1));
            vst1q_f64(su1 + 2, vfmaq_laneq_f64(vld1q_f64(su1 + 2), r1_23, ev, 1));
            vst1q_f64(su1 + 4, vfmaq_laneq_f64(vld1q_f64(su1 + 4), r1_45, ev, 1));
            vst1q_f64(s01 + 0, vfmaq_laneq_f64(vld1q_f64(s01 + 0), r1_01, e0v, 1));
            vst1q_f64(s01 + 2, vfmaq_laneq_f64(vld1q_f64(s01 + 2), r1_23, e0v, 1));
            vst1q_f64(s01 + 4, vfmaq_laneq_f64(vld1q_f64(s01 + 4), r1_45, e0v, 1));
            vst1q_f64(q1 + 0, vfmaq_laneq_f64(vld1q_f64(q1 + 0), r1_01, wv, 1));
            vst1q_f64(q1 + 2, vfmaq_laneq_f64(vld1q_f64(q1 + 2), r1_23, wv, 1));
            vst1q_f64(q1 + 4, vfmaq_laneq_f64(vld1q_f64(q1 + 4), r1_45, wv, 1));
        }
        for (; i < N; ++i) {
            double yhat = 0.0, wi = 0.0, yhat_r = 0.0;
            for (uint64_t j = 0; j < 6; ++j) {
                double xij = X[j * N + i];
                yhat += xij * beta[j];
                wi += xij * c[j];
                yhat_r += xij * beta_r[j];
            }
            double ei = y[i] - yhat;
            double e0i = restricted ? (y[i] - yhat_r) : ei;
            size_t off = (size_t)cl[i] * 6;
            for (uint64_t j = 0; j < 6; ++j) {
                double xij = X[j * N + i];
                S_u[off + j] += xij * ei;
                S0[off + j] += xij * e0i;
                Q[off + j] += wi * xij;
            }
        }
    } else
#endif
    {
        for (uint64_t i = 0; i < N; ++i) {
            double yhat = 0.0;
            double wi = 0.0;
            for (uint64_t j = 0; j < K; ++j) {
                double xij = X[j * N + i];
                yhat += xij * beta[j];
                wi += xij * c[j];
            }
            double ei = y[i] - yhat;
            double e0i = ei;
            if (restricted) {
                double yhat_r = 0.0;
                for (uint64_t j = 0; j < K; ++j) yhat_r += X[j * N + i] * beta_r[j];
                e0i = y[i] - yhat_r;
            }
            uint32_t g = cl[i];
            double *su_g = S_u + (size_t)g * K;
            double *s0_g = S0 + (size_t)g * K;
            double *q_g = Q + (size_t)g * K;
            for (uint64_t j = 0; j < K; ++j) {
                double xij = X[j * N + i];
                su_g[j] += xij * ei;
                s0_g[j] += xij * e0i;
                q_g[j] += wi * xij;
            }
        }
    }

    double v0_unscaled = 0.0;
    for (uint64_t g = 0; g < G; ++g) {
        double sc = 0.0;
        for (uint64_t j = 0; j < K; ++j) sc += S_u[g * K + j] * c[j];
        v0_unscaled += sc * sc;
    }
    if (!(v0_unscaled > 0.0) || !isfinite(v0_unscaled)) {
        free(S_u);
        free(S0);
        free(Q);
        free(P);
        free(W);
        free(a_vec);
        free(SW_pad);
        munmap((void *)base, file_size);
        return 7;
    }

    double qc = ((double)G / (double)(G - 1)) * ((double)(N - 1) / (double)(N - K));
    double se_crv1 = sqrt(qc * v0_unscaled);
    double t_orig = beta[test_col] / se_crv1;
    double t_unscaled_sq = (beta[test_col] * beta[test_col]) / v0_unscaled;
    double thresh = t_unscaled_sq * (1.0 + 1e-12);

    /* Stage 2: Cluster-sufficient statistics P = Q * XtX_inv, a = S0 * c, C0, H = P'P, W = a * P */
    double C0 = 0.0;
    double H[MAX_K * MAX_K];
    double H_pad[36];
    memset(H, 0, sizeof(H));
    memset(H_pad, 0, sizeof(H_pad));
    for (uint64_t g = 0; g < G; ++g) {
        double ag = 0.0;
        for (uint64_t j = 0; j < K; ++j) ag += S0[g * K + j] * c[j];
        a_vec[g] = ag;
        C0 += ag * ag;
        double *pg = P + g * K;
        double *wg = W + g * K;
        const double *qg = Q + g * K;
        for (uint64_t j = 0; j < K; ++j) {
            double pj = 0.0;
            for (uint64_t m = 0; m < K; ++m) pj += qg[m] * XtX_inv[m * K + j];
            pg[j] = pj;
            wg[j] = ag * pj;
        }
        if (SW_pad != NULL) {
            double *swg = SW_pad + g * 12;
            for (uint64_t j = 0; j < K; ++j) {
                swg[j] = S0[g * K + j];
                swg[6 + j] = wg[j];
            }
            for (uint64_t i = 0; i < K; ++i) {
                for (uint64_t j = 0; j < K; ++j) {
                    H_pad[i * 6 + j] += pg[i] * pg[j];
                }
            }
        }
        for (uint64_t i = 0; i < K; ++i) {
            for (uint64_t j = 0; j < K; ++j) {
                H[i * K + j] += pg[i] * pg[j];
            }
        }
    }

    uint64_t total_draws = 0;
    uint64_t exceed_cnt = 0;

    if (use_exact) {
        /* Exact symmetric Gray-code Rademacher enumeration: 2^(G-1) steps with v_{G-1}=+1 */
        uint64_t half_draws = 1ULL << (G - 1);
        total_draws = 1ULL << G;
        double sgn[32];
        double T[MAX_K];
        double U[MAX_K];
        for (uint64_t g = 0; g < G; ++g) sgn[g] = 1.0;
        for (uint64_t k = 0; k < K; ++k) {
            T[k] = 0.0;
            U[k] = 0.0;
            for (uint64_t g = 0; g < G; ++g) {
                T[k] += S0[g * K + k];
                U[k] += W[g * K + k];
            }
        }
        for (uint64_t m = 0; m < half_draws; ++m) {
            if (m > 0) {
                uint64_t gflip = (uint64_t)__builtin_ctzll(m);
                sgn[gflip] = -sgn[gflip];
                if ((m & 63ULL) == 0) {
                    /* Periodic drift refresh */
                    for (uint64_t k = 0; k < K; ++k) {
                        double tk = 0.0, uk = 0.0;
                        for (uint64_t g = 0; g < G; ++g) {
                            tk += sgn[g] * S0[g * K + k];
                            uk += sgn[g] * W[g * K + k];
                        }
                        T[k] = tk;
                        U[k] = uk;
                    }
                } else {
                    double delta = 2.0 * sgn[gflip];
                    const double *sg = S0 + gflip * K;
                    const double *wg = W + gflip * K;
                    for (uint64_t k = 0; k < K; ++k) {
                        T[k] += delta * sg[k];
                        U[k] += delta * wg[k];
                    }
                }
            }
            double num = 0.0, ut = 0.0, tht = 0.0;
            for (uint64_t i = 0; i < K; ++i) {
                num += c[i] * T[i];
                ut += U[i] * T[i];
                double hi = 0.0;
                for (uint64_t j = 0; j < K; ++j) hi += H[i * K + j] * T[j];
                tht += T[i] * hi;
            }
            double den_sq = C0 - 2.0 * ut + tht;
            if (isfinite(den_sq) && den_sq > 0.0 && (num * num) > (thresh * den_sq)) {
                exceed_cnt += 2;
            }
        }
    } else {
        total_draws = B;
        const double *H_mc = (SW_pad != NULL) ? H_pad : H;
#ifdef USE_PTHREADS
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu < 1) ncpu = 1;
        if (ncpu > 16) ncpu = 16;
        uint64_t nthreads = (uint64_t)ncpu;
        if (B < 2000) nthreads = 1;
        pthread_t th[16];
        mc_job_t jobs[16];
        uint64_t base_chunk = B / nthreads;
        uint64_t rem = B % nthreads;
        uint64_t cur = 0;
        for (uint64_t t = 0; t < nthreads; ++t) {
            uint64_t cnt = base_chunk + (t < rem ? 1 : 0);
            jobs[t].S0 = S0;
            jobs[t].W = W;
            jobs[t].SW_pad = SW_pad;
            jobs[t].c = c;
            jobs[t].H = H_mc;
            jobs[t].C0 = C0;
            jobs[t].thresh = thresh;
            jobs[t].G = G;
            jobs[t].K = K;
            jobs[t].seed = seed;
            jobs[t].b_start = cur;
            jobs[t].b_end = cur + cnt;
            jobs[t].exceed = 0;
            cur += cnt;
            if (nthreads > 1) pthread_create(&th[t], NULL, mc_thread_fn, &jobs[t]);
            else run_mc_range(&jobs[t]);
        }
        for (uint64_t t = 0; t < nthreads; ++t) {
            if (nthreads > 1) pthread_join(th[t], NULL);
            exceed_cnt += jobs[t].exceed;
        }
#else
        mc_job_t job = {S0, W, SW_pad, c, H_mc, C0, thresh, G, K, seed, 0, B, 0};
        run_mc_range(&job);
        exceed_cnt = job.exceed;
#endif
    }

    double compute_ms = now_ms() - t0_ms;
    double p_val = (double)exceed_cnt / (double)total_draws;

    printf("N_OBS=%llu\n", (unsigned long long)N);
    printf("K_REGS=%llu\n", (unsigned long long)K);
    printf("N_CLUSTERS=%llu\n", (unsigned long long)G);
    printf("TEST_COL=%llu\n", (unsigned long long)test_col);
    printf("MODE=%s\n", restricted ? "WCR" : "WCU");
    printf("METHOD=%s\n", use_exact ? "EXACT_GRAY" : "MC_RADEMACHER");
    printf("B_DRAWS=%llu\n", (unsigned long long)total_draws);
    printf("EXCEED_COUNT=%llu\n", (unsigned long long)exceed_cnt);
    printf("BETA_TEST=%.16e\n", beta[test_col]);
    printf("SE_CRV1=%.16e\n", se_crv1);
    printf("T_ORIG=%.16e\n", t_orig);
    printf("P_VALUE=%.16e\n", p_val);
    if (use_exact) {
        printf("P_EXACT_GRAY=%.16e\n", p_val);
    } else if (total_draws == 9999) {
        printf("P_MC_9999=%.16e\n", p_val);
    } else {
        printf("P_MC=%.16e\n", p_val);
    }
    printf("COMPUTE_MS=%.16e\n", compute_ms);

    free(S_u);
    free(S0);
    free(Q);
    free(P);
    free(W);
    free(a_vec);
    free(SW_pad);
    munmap((void *)base, file_size);
    return 0;
}
