"""Pure raw ARM64 + NEON 128-bit FP64 SIMD Wild Cluster Bootstrap (`boottest`) kernel emitter.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`).

Implements the Roodman-Nielsen-MacKinnon-Webb (2019) Wild Cluster Bootstrap on `C2SWCB01`:
  1. Direct XNU open + read(64) + mmap(PROT_READ) + mmap(MAP_ANON) workspace
  2. 4-wide unrolled NEON 128-bit FP64 Gram matrix (X'X, X'y) + partial-pivot Gauss-Jordan
  3. Unrestricted OLS beta, CRV1 clustered SE, t_orig, and closed-form WCR/WCU residuals
  4. O(N*K + G*K^2) cluster-sufficient-statistic collapse into L1-friendly interleaved
     16-byte-aligned NEON table SW[g] = (S_g, W_g), scalar C0, and K x K matrix H = P'P
  5. Exact Gray-code Rademacher enumeration (2^(G-1) symmetric pairs via RBIT+CLZ with
     periodic 64-step drift refresh -> exact rational p-value with zero Monte Carlo error)
  6. 128-bit NEON branchless sign-flipping (`lsl #63` + `dup.2d` + `eor.16b` + `fadd.2d`)
     Rademacher Monte Carlo via deterministic SplitMix64 counter-based RNG (register-resident
     fast path for K <= 6; general NEON fallback for 7 <= K <= 16)
  7. Apple Silicon CNTVCT_EL0 / CNTFRQ_EL0 architectural compute timer + 17-digit FP64 stdout

Zero `mov x*, sp` anywhere in emitted machine code (always `movz(reg, 0)` and `SP + 16`).
"""

from __future__ import annotations

import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    SEEK_END,
    SYS_CLOSE,
    SYS_LSEEK,
    SYS_MMAP,
    SYS_MUNMAP,
    SYS_OPEN,
    SYS_READ,
    emit_exit,
    emit_mmap_anon,
    emit_parse_u64_subroutine,
    emit_print_f64_17_subroutine,
    emit_print_u64_subroutine,
    emit_write_literal,
)

# Magic header "C2SWCB01" as little-endian uint64
MAGIC_U64 = struct.unpack("<Q", b"C2SWCB01")[0]

# SplitMix64 constants
SM_GAMMA = 0x9E3779B97F4A7C15
SM_M1 = 0xBF58476D1CE4E5B9
SM_M2 = 0x94D049BB133111EB

# Stack control block base held in X28 = SP + 16 (never mov x28, sp!)
STATE_ALLOC = 528  # 16 + 512, 16-byte aligned
STATE = 28

# Header / CLI fields
S_FILE_PTR = 0
S_FILE_SIZE = 8
S_N = 16
S_K = 24
S_G = 32
S_TEST_COL = 40
S_FLAGS = 48
S_B = 56
S_SEED = 64
S_K_PAD = 72

S_IN_Y = 80
S_IN_X = 88
S_IN_CL = 96
S_WS_PTR = 104
S_WS_SIZE = 112
S_T0_TICKS = 120
S_T1_TICKS = 128
S_ARGC = 136
S_ARGV = 144

# Workspace pointer slots (relocated by adding S_WS_PTR)
S_XTX = 160
S_XTX_INV = 168
S_AUG = 176
S_XTY = 184
S_BETA = 192
S_BETA_R = 200
S_C_VEC = 208
S_H_MAT = 216
S_SU = 224
S_S0 = 232
S_Q = 240
S_P = 248
S_SW = 256
S_SGN = 264
S_T_VEC = 272
S_U_VEC = 280
WS_SLOT_FIRST = S_XTX
WS_SLOT_LAST = S_U_VEC

# Computed outputs
S_BETA_TEST = 320
S_SE_CRV1 = 328
S_T_ORIG = 336
S_V0_UNSCALED = 344
S_THRESH = 352
S_C0 = 360
S_P_VAL = 368
S_COMPUTE_MS = 376
S_TOTAL_DRAWS = 384
S_EXCEED_CNT = 392
S_USE_EXACT = 400


def _ld_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _ld_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.ldr_d(dreg, STATE, off)


def _st_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.str_d(dreg, STATE, off)


def _emit_reserve(asm: Arm64Asm, size_reg: int, slot_off: int) -> None:
    """Record current bump offset X21 into STATE[slot_off], advance by size_reg, align 16."""
    _st_s(asm, 21, slot_off)
    asm.add(21, 21, size_reg)
    asm.add_imm(21, 21, 15)
    asm.movn(9, 15)
    asm.and_reg(21, 21, 9)


# ---------------- Stage 0: CLI, Header, mmap, Workspace ----------------


def _emit_stage0_open_and_alloc(asm: Arm64Asm) -> None:
    """Parse argv, open+read+mmap C2SWCB01 file, and allocate anonymous RW workspace."""
    # Entry: X0 = argc, X1 = argv
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.sub_imm(SP, SP, STATE_ALLOC)
    asm.add_imm(STATE, SP, 16)  # X28 = SP + 16 (never mov x28, sp!)
    _st_s(asm, 0, S_ARGC)
    _st_s(asm, 1, S_ARGV)

    asm.ldr(19, 1, 8)  # argv[1] = path

    # SYS_open(path, O_RDONLY=0, 0)
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_ok")
    emit_exit(asm, 2)

    asm.label("_open_ok")
    asm.mov(20, 0)  # fd

    # Read 64-byte header into stack scratch at SP + 16 (sub 80 -> [SP+16 .. SP+79])
    asm.sub_imm(SP, SP, 80)
    asm.mov(0, 20)
    asm.add_imm(1, SP, 16)
    asm.movz(2, 64)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", "_read_ok")
    emit_exit(asm, 3)

    asm.label("_read_ok")
    asm.cmp_imm(0, 64)
    asm.b_cond("eq", "_hdr_len_ok")
    emit_exit(asm, 3)

    asm.label("_hdr_len_ok")
    asm.add_imm(10, SP, 16)
    asm.ldr(0, 10, 0)
    asm.mov_imm64(1, MAGIC_U64)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)

    asm.label("_magic_ok")
    asm.ldr(19, 10, 8)  # N
    asm.ldr(21, 10, 16)  # K
    asm.ldr(22, 10, 24)  # G
    asm.ldr(23, 10, 32)  # test_col
    asm.ldr(24, 10, 40)  # flags
    asm.ldr(25, 10, 48)  # B
    asm.ldr(26, 10, 56)  # seed
    asm.add_imm(SP, SP, 80)

    # Validate unsigned bounds: 1 <= K <= 16, 2 <= G <= 2^28, test_col < K, K < N <= 2^28
    asm.cbnz(21, "_k_nz")
    emit_exit(asm, 5)
    asm.label("_k_nz")
    asm.cmp_imm(21, 16)
    asm.b_cond("ls", "_k_ok")
    emit_exit(asm, 5)
    asm.label("_k_ok")
    asm.cmp_imm(22, 2)
    asm.b_cond("hs", "_g_ok")
    emit_exit(asm, 5)
    asm.label("_g_ok")
    asm.mov_imm64(9, 1 << 28)
    asm.cmp(22, 9)
    asm.b_cond("ls", "_g_hi_ok")
    emit_exit(asm, 5)
    asm.label("_g_hi_ok")
    asm.cmp(23, 21)
    asm.b_cond("lo", "_tc_ok")
    emit_exit(asm, 5)
    asm.label("_tc_ok")
    asm.cmp(19, 21)
    asm.b_cond("hi", "_n_gt_k_ok")
    emit_exit(asm, 5)
    asm.label("_n_gt_k_ok")
    asm.cmp(19, 9)
    asm.b_cond("ls", "_n_hi_ok")
    emit_exit(asm, 5)
    asm.label("_n_hi_ok")

    # Optional CLI override argv[2] = B_override (>0 sets B and switches to MC)
    _ld_s(asm, 9, S_ARGC)
    asm.cmp_imm(9, 3)
    asm.b_cond("lt", "_cli_done")
    _ld_s(asm, 10, S_ARGV)
    asm.ldr(0, 10, 16)  # argv[2]
    asm.bl("_parse_u64")
    asm.cbz(0, "_cli_check_mode")
    asm.mov(25, 0)  # B = parsed
    asm.movn(11, 2)  # ~2
    asm.and_reg(24, 24, 11)  # clear exact bit

    asm.label("_cli_check_mode")
    _ld_s(asm, 9, S_ARGC)
    asm.cmp_imm(9, 4)
    asm.b_cond("lt", "_cli_done")
    _ld_s(asm, 10, S_ARGV)
    asm.ldr(11, 10, 24)  # argv[3]
    asm.ldrb(12, 11, 0)  # first char
    # If 'w' or 'W', safely inspect argv[3][1] != 0 then argv[3][2] ("wcu"/"WCU"/"wcr"/"WCR")
    asm.cmp_imm(12, ord("w"))
    asm.b_cond("eq", "_cli_mode_w")
    asm.cmp_imm(12, ord("W"))
    asm.b_cond("ne", "_cli_mode_eval")
    asm.label("_cli_mode_w")
    asm.ldrb(13, 11, 1)
    asm.cbz(13, "_cli_done")
    asm.ldrb(12, 11, 2)

    asm.label("_cli_mode_eval")
    # 'u'/'U'/'0' -> WCU (clear bit 0)
    asm.cmp_imm(12, ord("u"))
    asm.b_cond("eq", "_cli_set_wcu")
    asm.cmp_imm(12, ord("U"))
    asm.b_cond("eq", "_cli_set_wcu")
    asm.cmp_imm(12, ord("0"))
    asm.b_cond("eq", "_cli_set_wcu")
    # 'r'/'R'/'1' -> WCR (set bit 0)
    asm.cmp_imm(12, ord("r"))
    asm.b_cond("eq", "_cli_set_wcr")
    asm.cmp_imm(12, ord("R"))
    asm.b_cond("eq", "_cli_set_wcr")
    asm.cmp_imm(12, ord("1"))
    asm.b_cond("eq", "_cli_set_wcr")
    # 'e'/'E' -> EXACT (set bit 1)
    asm.cmp_imm(12, ord("e"))
    asm.b_cond("eq", "_cli_set_exact")
    asm.cmp_imm(12, ord("E"))
    asm.b_cond("ne", "_cli_done")
    asm.label("_cli_set_exact")
    asm.movz(13, 2)
    asm.orr_reg(24, 24, 13)
    asm.b("_cli_done")

    asm.label("_cli_set_wcu")
    asm.movn(13, 1)  # ~1
    asm.and_reg(24, 24, 13)
    asm.b("_cli_done")

    asm.label("_cli_set_wcr")
    asm.movz(13, 1)
    asm.orr_reg(24, 24, 13)

    asm.label("_cli_done")
    # Require B > 0 whenever Monte Carlo mode will execute (not exact or G > 16)
    asm.tbz(24, 1, "_chk_b_nz")
    asm.cmp_imm(22, 16)
    asm.b_cond("ls", "_b_ok")
    asm.label("_chk_b_nz")
    asm.cbnz(25, "_b_ok")
    emit_exit(asm, 5)
    asm.label("_b_ok")

    _st_s(asm, 19, S_N)
    _st_s(asm, 21, S_K)
    _st_s(asm, 22, S_G)
    _st_s(asm, 23, S_TEST_COL)
    _st_s(asm, 24, S_FLAGS)
    _st_s(asm, 25, S_B)
    _st_s(asm, 26, S_SEED)

    # K_pad: 6 if K <= 6 (register-resident fast path!), else (K + 1) & ~1
    asm.cmp_imm(21, 6)
    asm.b_cond("hi", "_kpad_gt6")
    asm.movz(27, 6)
    asm.b("_kpad_done")
    asm.label("_kpad_gt6")
    asm.add_imm(27, 21, 1)
    asm.movn(9, 1)
    asm.and_reg(27, 27, 9)
    asm.label("_kpad_done")
    _st_s(asm, 27, S_K_PAD)

    # Exact file_size = 64 + (K + 1) * N * 8 + N * 4
    asm.add_imm(1, 21, 1)
    asm.mul(1, 1, 19)
    asm.lsl_imm(1, 1, 3)  # (K+1)*N*8
    asm.add(1, 1, 19, shift_lsl=2)  # + N*4
    asm.add_imm(1, 1, 64)
    _st_s(asm, 1, S_FILE_SIZE)

    # Validate actual file size via SYS_lseek(fd, 0, SEEK_END) >= expected file_size
    asm.mov(0, 20)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    asm.b_cond("cc", "_lseek_ok")
    emit_exit(asm, 3)
    asm.label("_lseek_ok")
    _ld_s(asm, 1, S_FILE_SIZE)
    asm.cmp(0, 1)
    asm.b_cond("hs", "_fsize_ok")
    emit_exit(asm, 3)
    asm.label("_fsize_ok")

    # SYS_mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 20)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_in_ok")
    emit_exit(asm, 3)

    asm.label("_mmap_in_ok")
    asm.mov(25, 0)  # file_ptr
    _st_s(asm, 25, S_FILE_PTR)

    # SYS_close(fd)
    asm.mov(0, 20)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Input pointers inside mapped file
    asm.add_imm(0, 25, 64)
    _st_s(asm, 0, S_IN_Y)
    asm.add(0, 0, 19, shift_lsl=3)
    _st_s(asm, 0, S_IN_X)
    asm.mul(1, 21, 19)
    asm.add(0, 0, 1, shift_lsl=3)
    _st_s(asm, 0, S_IN_CL)

    # Validate 0 <= cl[i] < G for all observations before workspace allocation & compute timer
    asm.movz(4, 0)
    asm.label("_cl_chk_loop")
    asm.cmp(4, 19)
    asm.b_cond("hs", "_cl_chk_done")
    asm.ldr_w_reg_lsl2(5, 0, 4)
    asm.cmp(5, 22)
    asm.b_cond("lo", "_cl_i_ok")
    emit_exit(asm, 7)
    asm.label("_cl_i_ok")
    asm.add_imm(4, 4, 1)
    asm.b("_cl_chk_loop")
    asm.label("_cl_chk_done")

    # Bump-allocate contiguous RW workspace (zero-initialized by XNU MAP_ANON!)
    # x19 = N, x20 = K, x22 = G, x27 = K_pad, x21 = bump offset
    asm.mov(20, 21)
    asm.movz(21, 0)

    asm.mul(10, 20, 20)
    asm.lsl_imm(10, 10, 3)  # K * K * 8
    _emit_reserve(asm, 10, S_XTX)
    _emit_reserve(asm, 10, S_XTX_INV)
    asm.lsl_imm(11, 10, 1)  # 2 * K * K * 8
    _emit_reserve(asm, 11, S_AUG)

    asm.lsl_imm(10, 20, 3)  # K * 8
    _emit_reserve(asm, 10, S_XTY)
    _emit_reserve(asm, 10, S_BETA)
    _emit_reserve(asm, 10, S_BETA_R)

    asm.lsl_imm(10, 27, 3)  # K_pad * 8
    _emit_reserve(asm, 10, S_C_VEC)
    _emit_reserve(asm, 10, S_T_VEC)
    _emit_reserve(asm, 10, S_U_VEC)

    asm.mul(10, 27, 27)
    asm.lsl_imm(10, 10, 3)  # K_pad * K_pad * 8
    _emit_reserve(asm, 10, S_H_MAT)

    asm.mul(10, 22, 20)
    asm.lsl_imm(10, 10, 3)  # G * K * 8
    _emit_reserve(asm, 10, S_SU)
    _emit_reserve(asm, 10, S_S0)
    _emit_reserve(asm, 10, S_Q)
    _emit_reserve(asm, 10, S_P)

    asm.mul(10, 22, 27)
    asm.lsl_imm(10, 10, 4)  # G * 2 * K_pad * 8
    _emit_reserve(asm, 10, S_SW)

    asm.lsl_imm(10, 22, 3)  # G * 8
    _emit_reserve(asm, 10, S_SGN)

    # Round total workspace size up to 16 KiB Apple Silicon page
    asm.mov_imm64(9, 16383)
    asm.add(21, 21, 9)
    asm.movn(10, 16383)
    asm.and_reg(21, 21, 10)
    _st_s(asm, 21, S_WS_SIZE)

    emit_mmap_anon(asm, 21, 23)
    asm.b_cond("cc", "_ws_ok")
    emit_exit(asm, 6)
    asm.label("_ws_ok")
    _st_s(asm, 23, S_WS_PTR)

    # Relocate all workspace slots by adding WS_PTR
    for off in range(WS_SLOT_FIRST, WS_SLOT_LAST + 8, 8):
        _ld_s(asm, 9, off)
        asm.add(9, 9, 23)
        _st_s(asm, 9, off)

    # Start architectural compute timer right after file mmap & workspace allocation
    asm.mrs_cntvct(9)
    _st_s(asm, 9, S_T0_TICKS)


# ---------------- Reusable NEON & Linear Algebra Subroutines ----------------


def _emit_dot_neon_subroutine(asm: Arm64Asm) -> None:
    """8-wide (4-accumulator) unrolled NEON 128-bit FP64 dot product: (x0=a, x1=b, x2=n) -> d0."""
    asm.label("_dot_neon")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(2)
    asm.movi_2d_zero(3)

    asm.lsr_imm(9, 2, 3)  # n / 8
    asm.cbz(9, "_dot_rem4")
    asm.label("_dot_loop8")
    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(0, 4, 6)
    asm.fmla_2d(1, 5, 7)
    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(2, 4, 6)
    asm.fmla_2d(3, 5, 7)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_dot_loop8")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(0, 0, 2)

    asm.label("_dot_rem4")
    asm.tbz(2, 2, "_dot_rem2")
    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(0, 4, 6)
    asm.fmla_2d(0, 5, 7)

    asm.label("_dot_rem2")
    asm.tbz(2, 1, "_dot_rem1")
    asm.ldr_q_post(4, 0, 16)
    asm.ldr_q_post(6, 1, 16)
    asm.fmla_2d(0, 4, 6)

    asm.label("_dot_rem1")
    asm.faddp_d(0, 0)
    asm.tbz(2, 0, "_dot_done")
    asm.ldr_d(4, 0, 0)
    asm.ldr_d(6, 1, 0)
    asm.fmadd_d(0, 4, 6, 0)

    asm.label("_dot_done")
    asm.ret()


def _emit_gauss_jordan_subroutine(asm: Arm64Asm) -> None:
    """Partial-pivot Gauss-Jordan inverse: (x0=A, x1=Ainv, x2=aug, x3=K). Exits 6 if singular."""
    asm.add_f64_const("_gj_one", 1.0)
    asm.add_f64_const("_gj_zero", 0.0)
    asm.add_f64_const("_gj_eps", 1e-18)

    asm.label("_gauss_jordan")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)

    asm.mov(19, 0)  # A
    asm.mov(20, 1)  # Ainv
    asm.mov(21, 2)  # aug (K x 2K)
    asm.mov(22, 3)  # K
    asm.lsl_imm(23, 22, 1)  # 2K

    # Build [A | I_K]
    asm.ldr_d_lit(6, "_gj_one")
    asm.ldr_d_lit(7, "_gj_zero")
    asm.movz(4, 0)  # i = 0
    asm.label("_gj_init_i")
    asm.cmp(4, 22)
    asm.b_cond("ge", "_gj_init_done")
    asm.movz(5, 0)  # j = 0
    asm.label("_gj_init_j")
    asm.cmp(5, 22)
    asm.b_cond("ge", "_gj_init_next_i")
    asm.madd(8, 4, 22, 5)
    asm.ldr_d_reg_lsl3(0, 19, 8)
    asm.madd(9, 4, 23, 5)
    asm.str_d_reg_lsl3(0, 21, 9)
    asm.add(9, 9, 22)
    asm.cmp(4, 5)
    asm.b_cond("eq", "_gj_set_one")
    asm.str_d_reg_lsl3(7, 21, 9)
    asm.b("_gj_init_j_inc")
    asm.label("_gj_set_one")
    asm.str_d_reg_lsl3(6, 21, 9)
    asm.label("_gj_init_j_inc")
    asm.add_imm(5, 5, 1)
    asm.b("_gj_init_j")
    asm.label("_gj_init_next_i")
    asm.add_imm(4, 4, 1)
    asm.b("_gj_init_i")

    asm.label("_gj_init_done")
    # Pivot loop col = 0..K-1
    asm.movz(4, 0)
    asm.label("_gj_col")
    asm.cmp(4, 22)
    asm.b_cond("ge", "_gj_extract")

    # Find max |aug[r, col]| for r >= col
    asm.mov(5, 4)  # piv = col
    asm.madd(8, 4, 23, 4)
    asm.ldr_d_reg_lsl3(0, 21, 8)
    asm.fabs_d(0, 0)  # maxv
    asm.add_imm(6, 4, 1)
    asm.label("_gj_piv_scan")
    asm.cmp(6, 22)
    asm.b_cond("ge", "_gj_piv_found")
    asm.madd(8, 6, 23, 4)
    asm.ldr_d_reg_lsl3(1, 21, 8)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_gj_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(5, 6)
    asm.label("_gj_piv_next")
    asm.add_imm(6, 6, 1)
    asm.b("_gj_piv_scan")

    asm.label("_gj_piv_found")
    # Reject singular / NaN / Inf pivot (|pivot| < 1e-18 or non-finite -> exit 6)
    asm.ldr_d_lit(1, "_gj_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_gj_piv_ge_eps")
    emit_exit(asm, 6)
    asm.label("_gj_piv_ge_eps")
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("ne", "_gj_piv_finite")
    emit_exit(asm, 6)
    asm.label("_gj_piv_finite")

    # Swap rows col and piv if piv != col
    asm.cmp(5, 4)
    asm.b_cond("eq", "_gj_no_swap")
    asm.movz(6, 0)
    asm.label("_gj_swap_loop")
    asm.cmp(6, 23)
    asm.b_cond("ge", "_gj_no_swap")
    asm.madd(8, 4, 23, 6)
    asm.madd(9, 5, 23, 6)
    asm.ldr_d_reg_lsl3(1, 21, 8)
    asm.ldr_d_reg_lsl3(2, 21, 9)
    asm.str_d_reg_lsl3(2, 21, 8)
    asm.str_d_reg_lsl3(1, 21, 9)
    asm.add_imm(6, 6, 1)
    asm.b("_gj_swap_loop")

    asm.label("_gj_no_swap")
    # Normalize pivot row by 1 / aug[col, col]
    asm.madd(8, 4, 23, 4)
    asm.ldr_d_reg_lsl3(0, 21, 8)
    asm.ldr_d_lit(1, "_gj_one")
    asm.fdiv_d(0, 1, 0)  # d0 = inv_diag
    asm.movz(6, 0)
    asm.label("_gj_norm_loop")
    asm.cmp(6, 23)
    asm.b_cond("ge", "_gj_elim_start")
    asm.madd(8, 4, 23, 6)
    asm.ldr_d_reg_lsl3(1, 21, 8)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 21, 8)
    asm.add_imm(6, 6, 1)
    asm.b("_gj_norm_loop")

    # Eliminate all other rows r != col
    asm.label("_gj_elim_start")
    asm.movz(5, 0)  # r = 0
    asm.label("_gj_elim_r")
    asm.cmp(5, 22)
    asm.b_cond("ge", "_gj_col_next")
    asm.cmp(5, 4)
    asm.b_cond("eq", "_gj_elim_r_next")
    asm.madd(8, 5, 23, 4)
    asm.ldr_d_reg_lsl3(0, 21, 8)  # f = aug[r, col]
    asm.movz(6, 0)
    asm.label("_gj_elim_j")
    asm.cmp(6, 23)
    asm.b_cond("ge", "_gj_elim_r_next")
    asm.madd(8, 5, 23, 6)
    asm.madd(9, 4, 23, 6)
    asm.ldr_d_reg_lsl3(1, 21, 8)
    asm.ldr_d_reg_lsl3(2, 21, 9)
    asm.fmsub_d(1, 0, 2, 1)  # aug[r, j] -= f * aug[col, j]
    asm.str_d_reg_lsl3(1, 21, 8)
    asm.add_imm(6, 6, 1)
    asm.b("_gj_elim_j")

    asm.label("_gj_elim_r_next")
    asm.add_imm(5, 5, 1)
    asm.b("_gj_elim_r")

    asm.label("_gj_col_next")
    asm.add_imm(4, 4, 1)
    asm.b("_gj_col")

    # Extract right half into Ainv
    asm.label("_gj_extract")
    asm.movz(4, 0)
    asm.label("_gj_ext_i")
    asm.cmp(4, 22)
    asm.b_cond("ge", "_gj_done")
    asm.movz(5, 0)
    asm.label("_gj_ext_j")
    asm.cmp(5, 22)
    asm.b_cond("ge", "_gj_ext_i_next")
    asm.madd(8, 4, 23, 5)
    asm.add(8, 8, 22)
    asm.ldr_d_reg_lsl3(0, 21, 8)
    asm.madd(9, 4, 22, 5)
    asm.str_d_reg_lsl3(0, 20, 9)
    asm.add_imm(5, 5, 1)
    asm.b("_gj_ext_j")
    asm.label("_gj_ext_i_next")
    asm.add_imm(4, 4, 1)
    asm.b("_gj_ext_i")

    asm.label("_gj_done")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ---------------- Stage 1: OLS, CRV1 & Restricted-Null Residuals ----------------


def _emit_stage1_ols_and_crv1(asm: Arm64Asm) -> None:
    """Compute X'X, X'y, (X'X)^-1, beta, beta_r, e_u, e0, w_obs, and cluster scores S_u, S0, Q."""
    asm.add_f64_const("_const_one", 1.0)
    asm.add_f64_const("_const_two", 2.0)
    asm.add_f64_const("_const_tie_factor", 1.0 + 1e-12)

    _ld_s(asm, 19, S_N)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_IN_X)
    _ld_s(asm, 22, S_IN_Y)
    _ld_s(asm, 23, S_XTX)
    _ld_s(asm, 24, S_XTY)

    # X'X and X'y using _dot_neon
    asm.movz(25, 0)  # a = 0..K-1
    asm.label("_gram_a")
    asm.cmp(25, 20)
    asm.b_cond("ge", "_gram_done")
    asm.mul(9, 25, 19)
    asm.add(0, 21, 9, shift_lsl=3)  # Xa
    asm.mov(1, 22)  # y
    asm.mov(2, 19)  # N
    asm.bl("_dot_neon")
    asm.str_d_reg_lsl3(0, 24, 25)  # Xty[a]

    asm.mov(26, 25)  # b = a..K-1
    asm.label("_gram_b")
    asm.cmp(26, 20)
    asm.b_cond("ge", "_gram_a_next")
    asm.mul(9, 25, 19)
    asm.add(0, 21, 9, shift_lsl=3)  # Xa
    asm.mul(10, 26, 19)
    asm.add(1, 21, 10, shift_lsl=3)  # Xb
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    asm.madd(11, 25, 20, 26)
    asm.str_d_reg_lsl3(0, 23, 11)
    asm.madd(12, 26, 20, 25)
    asm.str_d_reg_lsl3(0, 23, 12)
    asm.add_imm(26, 26, 1)
    asm.b("_gram_b")

    asm.label("_gram_a_next")
    asm.add_imm(25, 25, 1)
    asm.b("_gram_a")

    asm.label("_gram_done")
    # Invert X'X -> XtX_inv
    _ld_s(asm, 0, S_XTX)
    _ld_s(asm, 1, S_XTX_INV)
    _ld_s(asm, 2, S_AUG)
    asm.mov(3, 20)
    asm.bl("_gauss_jordan")

    # Compute beta = XtX_inv * Xty, and extract c = XtX_inv[:, test_col] into C_VEC (zero-padded to K_pad)
    _ld_s(asm, 21, S_XTX_INV)
    _ld_s(asm, 22, S_XTY)
    _ld_s(asm, 23, S_BETA)
    _ld_s(asm, 24, S_C_VEC)
    _ld_s(asm, 25, S_TEST_COL)

    asm.movz(4, 0)  # a = 0..K-1
    asm.label("_beta_a")
    asm.cmp(4, 20)
    asm.b_cond("ge", "_beta_done")
    asm.movi_2d_zero(0)  # d0 = 0.0
    asm.movz(5, 0)
    asm.label("_beta_b")
    asm.cmp(5, 20)
    asm.b_cond("ge", "_beta_store")
    asm.madd(8, 4, 20, 5)
    asm.ldr_d_reg_lsl3(1, 21, 8)
    asm.ldr_d_reg_lsl3(2, 22, 5)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_beta_b")
    asm.label("_beta_store")
    asm.str_d_reg_lsl3(0, 23, 4)
    # C_VEC[a] = XtX_inv[a * K + test_col]
    asm.madd(8, 4, 20, 25)
    asm.ldr_d_reg_lsl3(1, 21, 8)
    asm.str_d_reg_lsl3(1, 24, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_beta_a")

    asm.label("_beta_done")
    # Save beta[test_col]
    asm.ldr_d_reg_lsl3(0, 23, 25)
    _st_sd(asm, 0, S_BETA_TEST)

    # Compute beta_r = beta - (beta[test_col] / XtX_inv[tc, tc]) * c for WCR, or copy beta for WCU
    _ld_s(asm, 26, S_BETA_R)
    _ld_s(asm, 9, S_FLAGS)
    asm.tbz(9, 0, "_betar_copy_wcu")
    asm.madd(8, 25, 20, 25)
    asm.ldr_d_reg_lsl3(1, 21, 8)  # XtX_inv[tc, tc]
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_xtx_tc_pos")
    emit_exit(asm, 6)
    asm.label("_xtx_tc_pos")
    asm.fmov_x_d(9, 1)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("ne", "_xtx_tc_fin")
    emit_exit(asm, 6)
    asm.label("_xtx_tc_fin")
    asm.fdiv_d(2, 0, 1)  # d2 = ratio
    asm.movz(4, 0)
    asm.label("_betar_loop")
    asm.cmp(4, 20)
    asm.b_cond("ge", "_betar_done")
    asm.ldr_d_reg_lsl3(3, 23, 4)
    asm.ldr_d_reg_lsl3(4, 24, 4)
    asm.fmsub_d(3, 2, 4, 3)  # beta[j] - ratio * c[j]
    asm.str_d_reg_lsl3(3, 26, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_betar_loop")
    asm.b("_betar_done")

    asm.label("_betar_copy_wcu")
    asm.movz(4, 0)
    asm.label("_betar_wcu_loop")
    asm.cmp(4, 20)
    asm.b_cond("ge", "_betar_done")
    asm.ldr_d_reg_lsl3(3, 23, 4)
    asm.str_d_reg_lsl3(3, 26, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_betar_wcu_loop")

    asm.label("_betar_done")
    # Fused single-pass residual & cluster scatter into S_u, S0, Q (zero N-length temp buffers!)
    asm.cmp_imm(20, 6)
    asm.b_cond("ne", "_scat_general")

    # ---- K == 6 Fast Path: 2-row-at-a-time 128-bit NEON fused residual + cluster scatter ----
    _ld_s(asm, 4, S_BETA)
    asm.ldp_q(16, 17, 4, 0)
    asm.ldr_q(18, 4, 32)
    _ld_s(asm, 4, S_C_VEC)
    asm.ldp_q(19, 20, 4, 0)
    asm.ldr_q(21, 4, 32)
    _ld_s(asm, 4, S_BETA_R)
    asm.ldp_q(22, 23, 4, 0)
    asm.ldr_q(24, 4, 32)

    _ld_s(asm, 0, S_IN_Y)  # y cursor
    _ld_s(asm, 9, S_IN_X)  # X0 cursor
    asm.add(10, 9, 19, shift_lsl=3)  # X1
    asm.add(11, 10, 19, shift_lsl=3)  # X2
    asm.add(12, 11, 19, shift_lsl=3)  # X3
    asm.add(13, 12, 19, shift_lsl=3)  # X4
    asm.add(14, 13, 19, shift_lsl=3)  # X5
    _ld_s(asm, 15, S_IN_CL)  # cl cursor
    _ld_s(asm, 20, S_SU)
    _ld_s(asm, 21, S_S0)
    _ld_s(asm, 22, S_Q)

    asm.lsr_imm(23, 19, 1)  # pairs = N >> 1
    asm.cbz(23, "_scat_k6_tail")

    asm.label("_scat_k6_loop")
    asm.ldr_q_post(0, 0, 16)  # yv = y[i..i+1]
    asm.ldr_q_post(1, 9, 16)  # x0
    asm.ldr_q_post(2, 10, 16)  # x1
    asm.ldr_q_post(3, 11, 16)  # x2
    asm.ldr_q_post(4, 12, 16)  # x3
    asm.ldr_q_post(5, 13, 16)  # x4
    asm.ldr_q_post(6, 14, 16)  # x5

    # ev = yv - X * beta
    asm.fmul_2d_lane(7, 1, 16, 0)
    asm.fmla_2d_lane(7, 2, 16, 1)
    asm.fmla_2d_lane(7, 3, 17, 0)
    asm.fmla_2d_lane(7, 4, 17, 1)
    asm.fmla_2d_lane(7, 5, 18, 0)
    asm.fmla_2d_lane(7, 6, 18, 1)
    asm.fsub_2d(7, 0, 7)

    # wv = X * c
    asm.fmul_2d_lane(8, 1, 19, 0)
    asm.fmla_2d_lane(8, 2, 19, 1)
    asm.fmla_2d_lane(8, 3, 20, 0)
    asm.fmla_2d_lane(8, 4, 20, 1)
    asm.fmla_2d_lane(8, 5, 21, 0)
    asm.fmla_2d_lane(8, 6, 21, 1)

    # e0v = yv - X * beta_r
    asm.fmul_2d_lane(9, 1, 22, 0)
    asm.fmla_2d_lane(9, 2, 22, 1)
    asm.fmla_2d_lane(9, 3, 23, 0)
    asm.fmla_2d_lane(9, 4, 23, 1)
    asm.fmla_2d_lane(9, 5, 24, 0)
    asm.fmla_2d_lane(9, 6, 24, 1)
    asm.fsub_2d(9, 0, 9)

    # Transpose 2x6 columns -> row 0 (v10, v12, v14) and row 1 (v11, v13, v15)
    asm.zip1_2d(10, 1, 2)
    asm.zip2_2d(11, 1, 2)
    asm.zip1_2d(12, 3, 4)
    asm.zip2_2d(13, 3, 4)
    asm.zip1_2d(14, 5, 6)
    asm.zip2_2d(15, 5, 6)

    # Load g0, g1 and compute byte offsets g * 48 = (g * 3) << 4
    asm.ldr_w(5, 15, 0)
    asm.ldr_w(6, 15, 4)
    asm.add_imm(15, 15, 8)
    asm.add(5, 5, 5, shift_lsl=1)
    asm.lsl_imm(5, 5, 4)
    asm.add(6, 6, 6, shift_lsl=1)
    asm.lsl_imm(6, 6, 4)

    # Scatter row 0 (lane 0) into S_u[g0], S0[g0], Q[g0]
    asm.add(7, 20, 5)
    asm.ldp_q(0, 1, 7, 0)
    asm.ldr_q(2, 7, 32)
    asm.fmla_2d_lane(0, 10, 7, 0)
    asm.fmla_2d_lane(1, 12, 7, 0)
    asm.fmla_2d_lane(2, 14, 7, 0)
    asm.stp_q(0, 1, 7, 0)
    asm.str_q(2, 7, 32)

    asm.add(7, 21, 5)
    asm.ldp_q(3, 4, 7, 0)
    asm.ldr_q(5, 7, 32)
    asm.fmla_2d_lane(3, 10, 9, 0)
    asm.fmla_2d_lane(4, 12, 9, 0)
    asm.fmla_2d_lane(5, 14, 9, 0)
    asm.stp_q(3, 4, 7, 0)
    asm.str_q(5, 7, 32)

    asm.add(7, 22, 5)
    asm.ldp_q(25, 26, 7, 0)
    asm.ldr_q(27, 7, 32)
    asm.fmla_2d_lane(25, 10, 8, 0)
    asm.fmla_2d_lane(26, 12, 8, 0)
    asm.fmla_2d_lane(27, 14, 8, 0)
    asm.stp_q(25, 26, 7, 0)
    asm.str_q(27, 7, 32)

    # Scatter row 1 (lane 1) into S_u[g1], S0[g1], Q[g1]
    asm.add(7, 20, 6)
    asm.ldp_q(0, 1, 7, 0)
    asm.ldr_q(2, 7, 32)
    asm.fmla_2d_lane(0, 11, 7, 1)
    asm.fmla_2d_lane(1, 13, 7, 1)
    asm.fmla_2d_lane(2, 15, 7, 1)
    asm.stp_q(0, 1, 7, 0)
    asm.str_q(2, 7, 32)

    asm.add(7, 21, 6)
    asm.ldp_q(3, 4, 7, 0)
    asm.ldr_q(5, 7, 32)
    asm.fmla_2d_lane(3, 11, 9, 1)
    asm.fmla_2d_lane(4, 13, 9, 1)
    asm.fmla_2d_lane(5, 15, 9, 1)
    asm.stp_q(3, 4, 7, 0)
    asm.str_q(5, 7, 32)

    asm.add(7, 22, 6)
    asm.ldp_q(25, 26, 7, 0)
    asm.ldr_q(27, 7, 32)
    asm.fmla_2d_lane(25, 11, 8, 1)
    asm.fmla_2d_lane(26, 13, 8, 1)
    asm.fmla_2d_lane(27, 15, 8, 1)
    asm.stp_q(25, 26, 7, 0)
    asm.str_q(27, 7, 32)

    asm.subs_imm(23, 23, 1)
    asm.b_cond("ne", "_scat_k6_loop")

    asm.label("_scat_k6_tail")
    asm.tbz(19, 0, "_scat_k6_finish")
    asm.ldr_d(0, 0, 0)  # y[N-1]
    asm.ldr_d(10, 9, 0)
    asm.ldr_d(1, 10, 0)
    asm.ins_d_from_d0(10, 1, 1)  # r_01
    asm.ldr_d(12, 11, 0)
    asm.ldr_d(1, 12, 0)
    asm.ins_d_from_d0(12, 1, 1)  # r_23
    asm.ldr_d(14, 13, 0)
    asm.ldr_d(1, 14, 0)
    asm.ins_d_from_d0(14, 1, 1)  # r_45

    asm.fmul_2d(7, 10, 16)
    asm.fmla_2d(7, 12, 17)
    asm.fmla_2d(7, 14, 18)
    asm.faddp_d(7, 7)
    asm.fsub_d(7, 0, 7)  # d7 = e_u

    asm.fmul_2d(8, 10, 19)
    asm.fmla_2d(8, 12, 20)
    asm.fmla_2d(8, 14, 21)
    asm.faddp_d(8, 8)  # d8 = w

    asm.fmul_2d(9, 10, 22)
    asm.fmla_2d(9, 12, 23)
    asm.fmla_2d(9, 14, 24)
    asm.faddp_d(9, 9)
    asm.fsub_d(9, 0, 9)  # d9 = e0

    asm.ldr_w(5, 15, 0)
    asm.add(5, 5, 5, shift_lsl=1)
    asm.lsl_imm(5, 5, 4)

    asm.add(7, 20, 5)
    asm.ldp_q(0, 1, 7, 0)
    asm.ldr_q(2, 7, 32)
    asm.fmla_2d_lane(0, 10, 7, 0)
    asm.fmla_2d_lane(1, 12, 7, 0)
    asm.fmla_2d_lane(2, 14, 7, 0)
    asm.stp_q(0, 1, 7, 0)
    asm.str_q(2, 7, 32)

    asm.add(7, 21, 5)
    asm.ldp_q(3, 4, 7, 0)
    asm.ldr_q(5, 7, 32)
    asm.fmla_2d_lane(3, 10, 9, 0)
    asm.fmla_2d_lane(4, 12, 9, 0)
    asm.fmla_2d_lane(5, 14, 9, 0)
    asm.stp_q(3, 4, 7, 0)
    asm.str_q(5, 7, 32)

    asm.add(7, 22, 5)
    asm.ldp_q(25, 26, 7, 0)
    asm.ldr_q(27, 7, 32)
    asm.fmla_2d_lane(25, 10, 8, 0)
    asm.fmla_2d_lane(26, 12, 8, 0)
    asm.fmla_2d_lane(27, 14, 8, 0)
    asm.stp_q(25, 26, 7, 0)
    asm.str_q(27, 7, 32)

    asm.label("_scat_k6_finish")
    _ld_s(asm, 20, S_K)
    asm.b("_scat_done")

    # ---- General Fused Single-Pass Residual + Cluster Scatter (any 1 <= K <= 16) ----
    asm.label("_scat_general")
    _ld_s(asm, 21, S_IN_X)
    _ld_s(asm, 22, S_IN_Y)
    _ld_s(asm, 23, S_IN_CL)
    _ld_s(asm, 24, S_BETA)
    _ld_s(asm, 25, S_C_VEC)
    _ld_s(asm, 26, S_BETA_R)
    asm.lsl_imm(27, 19, 3)  # col stride = N * 8
    asm.lsl_imm(14, 20, 3)  # cluster row stride = K * 8

    asm.movz(15, 0)  # i = 0..N-1
    asm.label("_scat_gen_i")
    asm.movi_2d_zero(0)  # yhat
    asm.movi_2d_zero(1)  # wi
    asm.movi_2d_zero(2)  # yhat_r
    asm.add(9, 21, 15, shift_lsl=3)  # &X[0, i]
    asm.movz(4, 0)  # j = 0..K-1
    asm.label("_scat_gen_dot")
    asm.ldr_d(3, 9, 0)
    asm.add(9, 9, 27)
    asm.ldr_d_reg_lsl3(4, 24, 4)
    asm.ldr_d_reg_lsl3(5, 25, 4)
    asm.ldr_d_reg_lsl3(6, 26, 4)
    asm.fmadd_d(0, 3, 4, 0)
    asm.fmadd_d(1, 3, 5, 1)
    asm.fmadd_d(2, 3, 6, 2)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 20)
    asm.b_cond("lo", "_scat_gen_dot")

    asm.ldr_d_reg_lsl3(3, 22, 15)  # y[i]
    asm.fsub_d(0, 3, 0)  # d0 = ei
    asm.fsub_d(2, 3, 2)  # d2 = e0i (d1 = wi)

    asm.ldr_w_reg_lsl2(5, 23, 15)  # g = cl[i]
    asm.mul(5, 5, 14)  # g * K * 8
    _ld_s(asm, 10, S_SU)
    _ld_s(asm, 11, S_S0)
    _ld_s(asm, 12, S_Q)
    asm.add(10, 10, 5)
    asm.add(11, 11, 5)
    asm.add(12, 12, 5)

    asm.add(9, 21, 15, shift_lsl=3)
    asm.movz(4, 0)
    asm.label("_scat_gen_upd")
    asm.ldr_d(3, 9, 0)
    asm.add(9, 9, 27)
    asm.ldr_d_reg_lsl3(4, 10, 4)
    asm.fmadd_d(4, 3, 0, 4)
    asm.str_d_reg_lsl3(4, 10, 4)
    asm.ldr_d_reg_lsl3(5, 11, 4)
    asm.fmadd_d(5, 3, 2, 5)
    asm.str_d_reg_lsl3(5, 11, 4)
    asm.ldr_d_reg_lsl3(6, 12, 4)
    asm.fmadd_d(6, 3, 1, 6)
    asm.str_d_reg_lsl3(6, 12, 4)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 20)
    asm.b_cond("lo", "_scat_gen_upd")

    asm.add_imm(15, 15, 1)
    asm.cmp(15, 19)
    asm.b_cond("lo", "_scat_gen_i")

    asm.label("_scat_done")
    # Compute V0_unscaled = sum_g (c . S_u[g])^2
    _ld_s(asm, 21, S_G)
    _ld_s(asm, 22, S_SU)
    _ld_s(asm, 23, S_C_VEC)
    asm.movi_2d_zero(10)  # d10 = V0_unscaled = 0.0
    asm.movz(4, 0)  # g
    asm.label("_v0_g")
    asm.cmp(4, 21)
    asm.b_cond("ge", "_v0_done")
    asm.mul(8, 4, 20)
    asm.add(9, 22, 8, shift_lsl=3)  # S_u[g]
    asm.movi_2d_zero(0)
    asm.movz(5, 0)
    asm.label("_v0_j")
    asm.cmp(5, 20)
    asm.b_cond("ge", "_v0_g_acc")
    asm.ldr_d_reg_lsl3(1, 9, 5)
    asm.ldr_d_reg_lsl3(2, 23, 5)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_v0_j")
    asm.label("_v0_g_acc")
    asm.fmadd_d(10, 0, 0, 10)
    asm.add_imm(4, 4, 1)
    asm.b("_v0_g")

    asm.label("_v0_done")
    # Reject degenerate/zero/NaN/Inf original clustered variance V0_unscaled <= 0
    asm.fcmp_d_zero(10)
    asm.b_cond("gt", "_v0_pos")
    emit_exit(asm, 7)
    asm.label("_v0_pos")
    asm.fmov_x_d(9, 10)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("ne", "_v0_fin")
    emit_exit(asm, 7)
    asm.label("_v0_fin")
    _st_sd(asm, 10, S_V0_UNSCALED)

    # qc = (G / (G - 1)) * ((N - 1) / (N - K))
    asm.ucvtf_d_x(1, 21)  # G
    asm.sub_imm(6, 21, 1)
    asm.ucvtf_d_x(2, 6)  # G - 1
    asm.fdiv_d(1, 1, 2)
    asm.sub_imm(6, 19, 1)
    asm.ucvtf_d_x(3, 6)  # N - 1
    asm.sub(6, 19, 20)
    asm.ucvtf_d_x(4, 6)  # N - K
    asm.fdiv_d(3, 3, 4)
    asm.fmul_d(1, 1, 3)  # qc
    asm.fmul_d(2, 1, 10)  # V_crv1
    asm.fsqrt_d(2, 2)  # se_crv1
    _st_sd(asm, 2, S_SE_CRV1)

    _ld_sd(asm, 0, S_BETA_TEST)
    asm.fdiv_d(3, 0, 2)  # t_orig
    _st_sd(asm, 3, S_T_ORIG)

    # thresh = (beta_test^2 / V0_unscaled) * (1 + 1e-12)
    asm.fmul_d(4, 0, 0)
    asm.fdiv_d(4, 4, 10)
    asm.ldr_d_lit(5, "_const_tie_factor")
    asm.fmul_d(4, 4, 5)
    _st_sd(asm, 4, S_THRESH)


# ---------------- Stage 2: Cluster-Sufficient-Statistic Collapse ----------------


def _emit_stage2_collapse(asm: Arm64Asm) -> None:
    """Build P = Q * XtX_inv, C0 = sum a_g^2, H = P'P (K_pad x K_pad), and interleaved SW[g]."""
    _ld_s(asm, 19, S_G)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_K_PAD)
    _ld_s(asm, 22, S_S0)
    _ld_s(asm, 23, S_Q)
    _ld_s(asm, 24, S_P)
    _ld_s(asm, 25, S_XTX_INV)
    _ld_s(asm, 26, S_SW)
    _ld_s(asm, 27, S_H_MAT)

    asm.movi_2d_zero(10)  # d10 = C0 = 0.0
    _ld_s(asm, 15, S_C_VEC)

    asm.movz(4, 0)  # g = 0..G-1
    asm.label("_col_g")
    asm.cmp(4, 19)
    asm.b_cond("ge", "_col_done")

    # a_g = S0[g] . c
    asm.mul(8, 4, 20)
    asm.add(9, 22, 8, shift_lsl=3)  # S0[g]
    asm.movi_2d_zero(8)  # d8 = a_g
    asm.movz(5, 0)
    asm.label("_col_a")
    asm.cmp(5, 20)
    asm.b_cond("ge", "_col_a_done")
    asm.ldr_d_reg_lsl3(0, 9, 5)
    asm.ldr_d_reg_lsl3(1, 15, 5)
    asm.fmadd_d(8, 0, 1, 8)
    asm.add_imm(5, 5, 1)
    asm.b("_col_a")
    asm.label("_col_a_done")
    asm.fmadd_d(10, 8, 8, 10)  # C0 += a_g^2

    # Compute P[g] = Q[g] * XtX_inv and pack SW[g] = [S0[g] (K_pad), a_g * P[g] (K_pad)]
    asm.add(10, 23, 8, shift_lsl=3)  # Q[g]
    asm.add(11, 24, 8, shift_lsl=3)  # P[g]
    asm.mul(12, 4, 21)
    asm.add(12, 26, 12, shift_lsl=4)  # SW[g] base = SW + g * 2 * K_pad * 8
    asm.add(13, 12, 21, shift_lsl=3)  # SW[g] W-half = SW[g] + K_pad * 8

    asm.movz(5, 0)  # j = 0..K-1
    asm.label("_col_p_j")
    asm.cmp(5, 20)
    asm.b_cond("ge", "_col_h_update")
    # Copy S0[g, j] -> SW[g][j]
    asm.ldr_d_reg_lsl3(0, 9, 5)
    asm.str_d_reg_lsl3(0, 12, 5)
    # P[g, j] = sum_m Q[g, m] * XtX_inv[m * K + j]
    asm.movi_2d_zero(1)
    asm.movz(6, 0)
    asm.label("_col_p_m")
    asm.cmp(6, 20)
    asm.b_cond("ge", "_col_p_store")
    asm.ldr_d_reg_lsl3(2, 10, 6)
    asm.madd(7, 6, 20, 5)
    asm.ldr_d_reg_lsl3(3, 25, 7)
    asm.fmadd_d(1, 2, 3, 1)
    asm.add_imm(6, 6, 1)
    asm.b("_col_p_m")
    asm.label("_col_p_store")
    asm.str_d_reg_lsl3(1, 11, 5)  # P[g, j]
    asm.fmul_d(2, 8, 1)  # W[g, j] = a_g * P[g, j]
    asm.str_d_reg_lsl3(2, 13, 5)  # SW[g][K_pad + j]
    asm.add_imm(5, 5, 1)
    asm.b("_col_p_j")

    # Update H[i, j] += P[g, i] * P[g, j] (stride K_pad!)
    asm.label("_col_h_update")
    asm.movz(5, 0)
    asm.label("_col_h_i")
    asm.cmp(5, 20)
    asm.b_cond("ge", "_col_g_next")
    asm.ldr_d_reg_lsl3(0, 11, 5)
    asm.movz(6, 0)
    asm.label("_col_h_j")
    asm.cmp(6, 20)
    asm.b_cond("ge", "_col_h_i_next")
    asm.ldr_d_reg_lsl3(1, 11, 6)
    asm.madd(7, 5, 21, 6)  # i * K_pad + j
    asm.ldr_d_reg_lsl3(2, 27, 7)
    asm.fmadd_d(2, 0, 1, 2)
    asm.str_d_reg_lsl3(2, 27, 7)
    asm.add_imm(6, 6, 1)
    asm.b("_col_h_j")
    asm.label("_col_h_i_next")
    asm.add_imm(5, 5, 1)
    asm.b("_col_h_i")

    asm.label("_col_g_next")
    asm.add_imm(4, 4, 1)
    asm.b("_col_g")

    asm.label("_col_done")
    _st_sd(asm, 10, S_C0)


# ---------------- Stage 3: Evaluate Quadratic t^2 Helper (General K_pad) ----------------


def _emit_eval_tu_general_subroutine(asm: Arm64Asm) -> None:
    """Evaluate T, U in memory (S_T_VEC, S_U_VEC) -> X0 = 1 if |t*| > thresh else 0."""
    asm.label("_eval_tu_general")
    _ld_s(asm, 9, S_K_PAD)
    _ld_s(asm, 10, S_T_VEC)
    _ld_s(asm, 11, S_U_VEC)
    _ld_s(asm, 12, S_C_VEC)
    _ld_s(asm, 13, S_H_MAT)

    # num = c . T, ut = U . T (2-wide NEON)
    asm.movi_2d_zero(0)  # num_v
    asm.movi_2d_zero(1)  # ut_v
    asm.lsr_imm(4, 9, 1)  # K_pad / 2
    asm.mov(5, 10)
    asm.mov(6, 11)
    asm.mov(7, 12)
    asm.label("_evg_dot")
    asm.ldr_q_post(2, 5, 16)  # T
    asm.ldr_q_post(3, 6, 16)  # U
    asm.ldr_q_post(4, 7, 16)  # c
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 2, 3)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_evg_dot")
    asm.faddp_d(0, 0)  # d0 = num
    asm.faddp_d(1, 1)  # d1 = ut

    # tht = sum_i T[i] * (H[i, :] . T)
    asm.movi_2d_zero(5)  # d5 = tht
    asm.movz(4, 0)  # i = 0..K_pad-1
    asm.mov(6, 13)  # H_row ptr
    asm.label("_evg_hi")
    asm.cmp(4, 9)
    asm.b_cond("ge", "_evg_cmp")
    asm.movi_2d_zero(2)  # row_dot
    asm.lsr_imm(5, 9, 1)
    asm.mov(7, 10)  # T ptr
    asm.label("_evg_hj")
    asm.ldr_q_post(3, 6, 16)  # H[i, j..j+1]
    asm.ldr_q_post(4, 7, 16)  # T[j..j+1]
    asm.fmla_2d(2, 3, 4)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_evg_hj")
    asm.faddp_d(2, 2)  # hi
    asm.ldr_d_reg_lsl3(3, 10, 4)  # T[i]
    asm.fmadd_d(5, 3, 2, 5)
    asm.add_imm(4, 4, 1)
    asm.b("_evg_hi")

    asm.label("_evg_cmp")
    _ld_sd(asm, 6, S_C0)
    asm.fadd_d(1, 1, 1)  # 2 * ut
    asm.fsub_d(6, 6, 1)  # C0 - 2*ut
    asm.fadd_d(6, 6, 5)  # den_sq = C0 - 2*ut + tht
    asm.fmul_d(0, 0, 0)  # num^2
    _ld_sd(asm, 7, S_THRESH)
    asm.fmul_d(7, 7, 6)  # thresh * den_sq
    asm.fcmp_d_zero(6)
    asm.cset(0, "gt")
    asm.fcmp_d(0, 7)
    asm.cset(4, "gt")
    asm.and_reg(0, 0, 4)
    asm.ret()


# ---------------- Stage 3A: Exact Gray-Code Rademacher Enumeration ----------------


def _emit_stage3a_exact_gray(asm: Arm64Asm) -> None:
    """Exact 2^G Rademacher enumeration via symmetric Gray code (2^(G-1) steps, 64-step refresh)."""
    asm.label("_run_exact_gray")
    asm.movz(9, 1)
    _st_s(asm, 9, S_USE_EXACT)

    _ld_s(asm, 19, S_G)
    _ld_s(asm, 20, S_K_PAD)
    _ld_s(asm, 21, S_SW)
    _ld_s(asm, 22, S_SGN)
    _ld_s(asm, 23, S_T_VEC)
    _ld_s(asm, 24, S_U_VEC)

    # total_draws = 1 << G; half_draws = 1 << (G - 1)
    asm.movz(9, 1)
    asm.sub_imm(10, 19, 1)
    # Shift by register via loop (G <= 16 -> <= 16 iterations, avoids needing LSLV)
    asm.label("_gray_shl")
    asm.cbz(10, "_gray_shl_done")
    asm.lsl_imm(9, 9, 1)
    asm.sub_imm(10, 10, 1)
    asm.b("_gray_shl")
    asm.label("_gray_shl_done")
    asm.mov(25, 9)  # x25 = half_draws = 2^(G-1)
    asm.lsl_imm(9, 9, 1)
    _st_s(asm, 9, S_TOTAL_DRAWS)

    # Initialize sgn[0..G-1] = +1.0
    asm.ldr_d_lit(0, "_const_one")
    asm.movz(4, 0)
    asm.label("_gray_init_sgn")
    asm.cmp(4, 19)
    asm.b_cond("ge", "_gray_init_tu")
    asm.str_d_reg_lsl3(0, 22, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_gray_init_sgn")

    # Initial T = sum_g S0[g], U = sum_g W[g]
    asm.label("_gray_init_tu")
    asm.bl("_gray_refresh_tu")

    asm.movz(26, 0)  # m = 0..half_draws-1
    asm.movz(27, 0)  # exceed_cnt = 0

    asm.label("_gray_loop")
    asm.cbz(26, "_gray_eval")

    # gflip = ctz(m) via RBIT + CLZ (2 instructions!)
    asm.rbit(9, 26)
    asm.clz(9, 9)  # x9 = gflip
    # Flip sgn[gflip] = -sgn[gflip]
    asm.ldr_d_reg_lsl3(0, 22, 9)
    asm.fneg_d(0, 0)
    asm.str_d_reg_lsl3(0, 22, 9)

    # Every 64 steps, refresh T and U from scratch to guarantee zero FP64 drift
    asm.movz(10, 63)
    asm.and_reg(10, 26, 10)
    asm.cbnz(10, "_gray_inc_upd")
    asm.bl("_gray_refresh_tu")
    asm.b("_gray_eval")

    # O(K) incremental NEON update: T += (2*sgn[gflip]) * S[gflip], U += (2*sgn[gflip]) * W[gflip]
    asm.label("_gray_inc_upd")
    asm.fadd_d(0, 0, 0)  # d0 = 2 * sgn[gflip]
    asm.dup_2d_elem0(6, 0)  # v6.2d = delta
    asm.mul(10, 9, 20)
    asm.add(10, 21, 10, shift_lsl=4)  # SW[gflip] S-half
    asm.add(11, 10, 20, shift_lsl=3)  # SW[gflip] W-half
    asm.mov(12, 23)  # T
    asm.mov(13, 24)  # U
    asm.lsr_imm(14, 20, 1)  # K_pad / 2
    asm.label("_gray_upd_loop")
    asm.ldr_q(1, 12, 0)
    asm.ldr_q_post(2, 10, 16)
    asm.fmla_2d(1, 2, 6)
    asm.str_q_post(1, 12, 16)
    asm.ldr_q(3, 13, 0)
    asm.ldr_q_post(4, 11, 16)
    asm.fmla_2d(3, 4, 6)
    asm.str_q_post(3, 13, 16)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_gray_upd_loop")

    asm.label("_gray_eval")
    asm.bl("_eval_tu_general")
    asm.add(27, 27, 0, shift_lsl=1)  # exceed_cnt += 2 * exceed (symmetric ±v pair)
    asm.add_imm(26, 26, 1)
    asm.cmp(26, 25)
    asm.b_cond("lo", "_gray_loop")

    _st_s(asm, 27, S_EXCEED_CNT)
    asm.b("_stage3_done")

    # Helper: full refresh T = sum_g sgn[g]*S[g], U = sum_g sgn[g]*W[g]
    asm.label("_gray_refresh_tu")
    asm.movi_2d_zero(0)
    asm.mov(12, 23)
    asm.mov(13, 24)
    asm.lsr_imm(14, 20, 1)
    asm.label("_gref_zero")
    asm.str_q_post(0, 12, 16)
    asm.str_q_post(0, 13, 16)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_gref_zero")

    asm.movz(4, 0)  # g = 0..G-1
    asm.mov(10, 21)  # SW ptr
    asm.label("_gref_g")
    asm.cmp(4, 19)
    asm.b_cond("ge", "_gref_done")
    asm.ldr_d_reg_lsl3(0, 22, 4)  # sgn[g]
    asm.dup_2d_elem0(6, 0)
    asm.add(11, 10, 20, shift_lsl=3)  # W[g]
    asm.mov(12, 23)
    asm.mov(13, 24)
    asm.lsr_imm(14, 20, 1)
    asm.label("_gref_k")
    asm.ldr_q(1, 12, 0)
    asm.ldr_q_post(2, 10, 16)
    asm.fmla_2d(1, 2, 6)
    asm.str_q_post(1, 12, 16)
    asm.ldr_q(3, 13, 0)
    asm.ldr_q_post(4, 11, 16)
    asm.fmla_2d(3, 4, 6)
    asm.str_q_post(3, 13, 16)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_gref_k")
    asm.mov(10, 11)  # advance to SW[g+1]
    asm.add_imm(4, 4, 1)
    asm.b("_gref_g")
    asm.label("_gref_done")
    asm.ret()


# ---------------- Stage 3B: 128-bit NEON SplitMix64 Rademacher Monte Carlo ----------------


def _emit_splitmix64_inline(
    asm: Arm64Asm, dst: int, idx_reg: int, seed_reg: int, c1: int, c2: int, c3: int
) -> None:
    """Inline 6-instruction SplitMix64(idx_reg, seed_reg) -> dst (plus 1 index increment in caller)."""
    asm.madd(dst, idx_reg, c1, seed_reg)  # z = seed + idx * SM_GAMMA
    asm.eor_reg_lsr(dst, dst, dst, 30)
    asm.mul(dst, dst, c2)
    asm.eor_reg_lsr(dst, dst, dst, 27)
    asm.mul(dst, dst, c3)
    asm.eor_reg_lsr(dst, dst, dst, 31)


def _emit_stage3b_mc_neon(asm: Arm64Asm) -> None:
    """128-bit NEON branchless sign-flipping Rademacher Monte Carlo (fast path K<=6 + general K<=16)."""
    asm.label("_run_mc_neon")
    asm.movz(9, 0)
    _st_s(asm, 9, S_USE_EXACT)
    _ld_s(asm, 19, S_B)
    _st_s(asm, 19, S_TOTAL_DRAWS)

    _ld_s(asm, 20, S_G)
    _ld_s(asm, 21, S_K_PAD)
    _ld_s(asm, 22, S_SW)
    _ld_s(asm, 23, S_SEED)

    # Preload SplitMix64 multipliers into callee-saved x24, x25, x26
    asm.mov_imm64(24, SM_GAMMA)
    asm.mov_imm64(25, SM_M1)
    asm.mov_imm64(26, SM_M2)

    # n_chunks = (G + 63) >> 6 in x15 (preserved in x14 inside loops via stack/reg)
    # Branch to register-resident fast path if K_pad == 6 (covers all K <= 6!)
    asm.cmp_imm(21, 6)
    asm.b_cond("ne", "_mc_general")

    # ---- FAST PATH (K <= 6, K_pad == 6): ALL 18 vectors of H + c + C0 + thresh hoisted in v0..v30! ----
    #   d0=C0, d1=thresh, v2..v4=c[0..5], v5..v7 & v16..v30=H[0..35] (zero H memory loads in loop!),
    #   v8..v10=T[0..5], v11..v13=U[0..5], v14=smask/num, v15/v31=ldp scratch / ut / tht.
    _ld_sd(asm, 0, S_C0)
    _ld_sd(asm, 1, S_THRESH)
    _ld_s(asm, 9, S_C_VEC)
    asm.ldp_q(2, 3, 9, 0)
    asm.ldr_q(4, 9, 32)
    _ld_s(asm, 14, S_H_MAT)
    asm.ldp_q(5, 6, 14, 0)
    asm.ldp_q(7, 16, 14, 32)
    asm.ldp_q(17, 18, 14, 64)
    asm.ldp_q(19, 20, 14, 96)
    asm.ldp_q(21, 22, 14, 128)
    asm.ldp_q(23, 24, 14, 160)
    asm.ldp_q(25, 26, 14, 192)
    asm.ldp_q(27, 28, 14, 224)
    asm.ldp_q(29, 30, 14, 256)

    asm.movz(27, 0)  # exceed_cnt = 0
    asm.mov(12, 19)  # remaining draws b_rem = B (validated > 0)
    asm.movz(11, 1)  # rng_idx = 1 (increments by 1 per chunk!)
    asm.movz(13, 64)  # chunk cap = 64

    asm.label("_mcf_b")
    # Zero T (v8..v10) and U (v11..v13) via zero-latency movi.2d #0 (no false dependencies!)
    asm.movi_2d_zero(8)
    asm.movi_2d_zero(9)
    asm.movi_2d_zero(10)
    asm.movi_2d_zero(11)
    asm.movi_2d_zero(12)
    asm.movi_2d_zero(13)

    asm.mov(10, 22)  # x10 = SW cursor
    asm.mov(9, 20)  # x9 = remaining clusters G

    asm.label("_mcf_chunk")
    # Generate 64 Rademacher bits via SplitMix64(x11, seed=x23) -> x8
    _emit_splitmix64_inline(asm, 8, 11, 23, 24, 25, 26)
    asm.add_imm(11, 11, 1)

    # chunk_len = min(rem_G, 64) in x7
    asm.cmp(9, 13)
    asm.csel(7, 9, 13, "lt")
    asm.sub(9, 9, 7)

    asm.label("_mcf_g")
    # Branchless sign mask: bit 0 -> bit 63, broadcast across 2x FP64 lanes
    asm.lsl_imm(6, 8, 63)
    asm.dup_2d_gp(14, 6)  # v14.2d = sign flip mask (0x0 or 0x8000...)
    asm.lsr_imm(8, 8, 1)

    # Load 96-byte SW[g] = (S0[0..5], W[0..5]) in 3 paired 256-bit loads + branchless sign-flip add
    asm.ldp_q_post(15, 31, 10, 32)  # q15=S[0..1], q31=S[2..3]
    asm.eor_v16b(15, 15, 14)
    asm.fadd_2d(8, 8, 15)
    asm.eor_v16b(31, 31, 14)
    asm.fadd_2d(9, 9, 31)

    asm.ldp_q_post(15, 31, 10, 32)  # q15=S[4..5], q31=W[0..1]
    asm.eor_v16b(15, 15, 14)
    asm.fadd_2d(10, 10, 15)
    asm.eor_v16b(31, 31, 14)
    asm.fadd_2d(11, 11, 31)

    asm.ldp_q_post(15, 31, 10, 32)  # q15=W[2..3], q31=W[4..5]
    asm.eor_v16b(15, 15, 14)
    asm.fadd_2d(12, 12, 15)
    asm.eor_v16b(31, 31, 14)
    asm.fadd_2d(13, 13, 31)

    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_mcf_g")
    asm.cbnz(9, "_mcf_chunk")

    # Compute num = c . T (d14) and ut = U . T (d15)
    asm.fmul_2d(14, 2, 8)
    asm.fmla_2d(14, 3, 9)
    asm.fmla_2d(14, 4, 10)
    asm.faddp_d(14, 14)  # d14 = num

    asm.fmul_2d(15, 11, 8)
    asm.fmla_2d(15, 12, 9)
    asm.fmla_2d(15, 13, 10)
    asm.faddp_d(15, 15)  # d15 = ut

    # Compute tht = T' H T purely in registers (zero memory loads! v11..v13 free after ut!)
    h_rows = [
        ((5, 6, 7), (16, 17, 18), 8, True),
        ((19, 20, 21), (22, 23, 24), 9, False),
        ((25, 26, 27), (28, 29, 30), 10, False),
    ]
    for (r0a, r0b, r0c), (r1a, r1b, r1c), t_vreg, is_first in h_rows:
        asm.fmul_2d(11, r0a, 8)
        asm.fmla_2d(11, r0b, 9)
        asm.fmla_2d(11, r0c, 10)
        asm.faddp_d(11, 11)
        asm.fmul_2d(12, r1a, 8)
        asm.fmla_2d(12, r1b, 9)
        asm.fmla_2d(12, r1c, 10)
        asm.faddp_d(12, 12)
        asm.ins_d_from_d0(11, 1, 12)
        if is_first:
            asm.fmul_2d(31, 11, t_vreg)
        else:
            asm.fmla_2d(31, 11, t_vreg)

    asm.faddp_d(31, 31)  # d31 = tht

    # den_sq = C0 - 2*ut + tht; 100% branchless NaN/Inf-safe exceedance increment
    asm.fadd_d(15, 15, 15)  # 2*ut
    asm.fsub_d(11, 0, 15)  # C0 - 2*ut
    asm.fadd_d(11, 11, 31)  # d11 = den_sq
    asm.fmul_d(14, 14, 14)  # d14 = num^2
    asm.fmul_d(12, 1, 11)  # d12 = thresh * den_sq
    asm.fcmp_d_zero(11)
    asm.cset(4, "gt")
    asm.fcmp_d(14, 12)
    asm.cset(5, "gt")
    asm.and_reg(4, 4, 5)
    asm.add(27, 27, 4)

    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_mcf_b")

    _st_s(asm, 27, S_EXCEED_CNT)
    asm.b("_stage3_done")

    # ---- GENERAL FALLBACK PATH (7 <= K <= 16, K_pad even) ----
    asm.label("_mc_general")
    asm.movz(27, 0)  # exceed_cnt
    asm.mov(12, 19)  # b_rem = B (validated > 0)
    asm.movz(11, 1)  # rng_idx = 1

    asm.label("_mcg_b")
    # Zero T_VEC and U_VEC via movi.2d #0
    asm.movi_2d_zero(0)
    _ld_s(asm, 4, S_T_VEC)
    _ld_s(asm, 5, S_U_VEC)
    asm.lsr_imm(6, 21, 1)
    asm.label("_mcg_zero")
    asm.str_q_post(0, 4, 16)
    asm.str_q_post(0, 5, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_mcg_zero")

    asm.mov(10, 22)  # SW cursor
    asm.mov(9, 20)  # rem_G

    asm.label("_mcg_chunk")
    _emit_splitmix64_inline(asm, 8, 11, 23, 24, 25, 26)
    asm.add_imm(11, 11, 1)
    asm.movz(7, 64)
    asm.cmp(9, 7)
    asm.csel(7, 9, 7, "lt")
    asm.sub(9, 9, 7)

    asm.label("_mcg_g")
    asm.lsl_imm(6, 8, 63)
    asm.dup_2d_gp(7, 6)
    asm.lsr_imm(8, 8, 1)
    _ld_s(asm, 4, S_T_VEC)
    _ld_s(asm, 5, S_U_VEC)
    asm.add(13, 10, 21, shift_lsl=3)  # W[g]
    asm.lsr_imm(14, 21, 1)
    asm.label("_mcg_k")
    asm.ldr_q(0, 4, 0)
    asm.ldr_q_post(1, 10, 16)
    asm.eor_v16b(1, 1, 7)
    asm.fadd_2d(0, 0, 1)
    asm.str_q_post(0, 4, 16)
    asm.ldr_q(2, 5, 0)
    asm.ldr_q_post(3, 13, 16)
    asm.eor_v16b(3, 3, 7)
    asm.fadd_2d(2, 2, 3)
    asm.str_q_post(2, 5, 16)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_mcg_k")
    asm.mov(10, 13)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_mcg_g")
    asm.cbnz(9, "_mcg_chunk")

    # Preserve b_rem (x12) and rng_idx (x11) around _eval_tu_general
    asm.stp_pre(11, 12, SP, -16)
    asm.bl("_eval_tu_general")
    asm.ldp_post(11, 12, SP, 16)
    asm.add(27, 27, 0)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_mcg_b")

    _st_s(asm, 27, S_EXCEED_CNT)


# ---------------- Stage 4: Timing, Cleanup & 17-Digit Stdout ----------------


def _emit_stage4_output(asm: Arm64Asm) -> None:
    """Compute elapsed ms from CNTVCT_EL0/CNTFRQ_EL0, print 17-digit KEY=VALUE report, unmap & exit."""
    asm.add_f64_const("_const_1000", 1000.0)

    asm.label("_stage3_done")
    asm.mrs_cntvct(9)
    _st_s(asm, 9, S_T1_TICKS)
    _ld_s(asm, 10, S_T0_TICKS)
    asm.sub(9, 9, 10)  # delta_ticks
    asm.mrs_cntfrq(10)  # freq_hz
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 10)
    asm.ldr_d_lit(2, "_const_1000")
    asm.fmul_d(0, 0, 2)
    asm.fdiv_d(0, 0, 1)
    _st_sd(asm, 0, S_COMPUTE_MS)

    # p_val = exceed_cnt / total_draws
    _ld_s(asm, 9, S_EXCEED_CNT)
    _ld_s(asm, 10, S_TOTAL_DRAWS)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 10)
    asm.fdiv_d(0, 0, 1)
    _st_sd(asm, 0, S_P_VAL)

    def _emit_kv_u64(key: str, slot: int) -> None:
        emit_write_literal(asm, f"_k_{key}", f"{key}=".encode("ascii"))
        _ld_s(asm, 0, slot)
        asm.bl("_print_u64")
        emit_write_literal(asm, f"_nl_{key}", b"\n")

    def _emit_kv_f64(key: str, slot: int) -> None:
        emit_write_literal(asm, f"_k_{key}", f"{key}=".encode("ascii"))
        _ld_sd(asm, 0, slot)
        asm.bl("_print_f64_17")
        emit_write_literal(asm, f"_nl_{key}", b"\n")

    _emit_kv_u64("N_OBS", S_N)
    _emit_kv_u64("K_REGS", S_K)
    _emit_kv_u64("N_CLUSTERS", S_G)
    _emit_kv_u64("TEST_COL", S_TEST_COL)

    # MODE=WCR or MODE=WCU
    _ld_s(asm, 9, S_FLAGS)
    asm.tbz(9, 0, "_pr_mode_wcu")
    emit_write_literal(asm, "_mode_wcr", b"MODE=WCR\n")
    asm.b("_pr_mode_done")
    asm.label("_pr_mode_wcu")
    emit_write_literal(asm, "_mode_wcu", b"MODE=WCU\n")
    asm.label("_pr_mode_done")

    # METHOD=EXACT_GRAY or METHOD=MC_RADEMACHER
    _ld_s(asm, 9, S_USE_EXACT)
    asm.cbz(9, "_pr_meth_mc")
    emit_write_literal(asm, "_meth_gray", b"METHOD=EXACT_GRAY\n")
    asm.b("_pr_meth_done")
    asm.label("_pr_meth_mc")
    emit_write_literal(asm, "_meth_mc", b"METHOD=MC_RADEMACHER\n")
    asm.label("_pr_meth_done")

    _emit_kv_u64("B_DRAWS", S_TOTAL_DRAWS)
    _emit_kv_u64("EXCEED_COUNT", S_EXCEED_CNT)
    _emit_kv_f64("BETA_TEST", S_BETA_TEST)
    _emit_kv_f64("SE_CRV1", S_SE_CRV1)
    _emit_kv_f64("T_ORIG", S_T_ORIG)
    _emit_kv_f64("P_VALUE", S_P_VAL)

    # Conditional specific p-value key: P_EXACT_GRAY, P_MC_9999, or P_MC
    _ld_s(asm, 9, S_USE_EXACT)
    asm.cbz(9, "_pr_p_not_gray")
    _emit_kv_f64("P_EXACT_GRAY", S_P_VAL)
    asm.b("_pr_p_done")
    asm.label("_pr_p_not_gray")
    _ld_s(asm, 9, S_TOTAL_DRAWS)
    asm.mov_imm64(10, 9999)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_pr_p_mc_gen")
    _emit_kv_f64("P_MC_9999", S_P_VAL)
    asm.b("_pr_p_done")
    asm.label("_pr_p_mc_gen")
    _emit_kv_f64("P_MC", S_P_VAL)
    asm.label("_pr_p_done")

    _emit_kv_f64("COMPUTE_MS", S_COMPUTE_MS)

    # Clean up mappings via SYS_munmap
    _ld_s(asm, 0, S_WS_PTR)
    _ld_s(asm, 1, S_WS_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    _ld_s(asm, 0, S_FILE_PTR)
    _ld_s(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    asm.add_imm(SP, SP, STATE_ALLOC)
    emit_exit(asm, 0)


# ---------------- Top-Level Assembly & Mach-O Emission ----------------


def build_silicon_boottest(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # Main entry flow
    _emit_stage0_open_and_alloc(asm)
    _emit_stage1_ols_and_crv1(asm)
    _emit_stage2_collapse(asm)

    # Dispatch Exact Gray-code (if (flags & 2) and G <= 16) vs 128-bit NEON Monte Carlo
    _ld_s(asm, 9, S_FLAGS)
    asm.tbz(9, 1, "_run_mc_neon")
    _ld_s(asm, 10, S_G)
    asm.cmp_imm(10, 16)
    asm.b_cond("hi", "_run_mc_neon")
    asm.b("_run_exact_gray")

    _emit_stage3a_exact_gray(asm)
    _emit_stage3b_mc_neon(asm)
    _emit_stage4_output(asm)

    # Subroutines
    _emit_dot_neon_subroutine(asm)
    _emit_gauss_jordan_subroutine(asm)
    _emit_eval_tu_general_subroutine(asm)
    emit_print_f64_17_subroutine(asm, "_print_f64_17")
    emit_print_u64_subroutine(asm, "_print_u64")
    emit_parse_u64_subroutine(asm, "_parse_u64")

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_boottest")


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out = repo_root / "build" / "silicon_boottest"
    info = build_silicon_boottest(out)
    print(
        f"Emitted {info['binary']}: {info['total_bytes']:,} bytes "
        f"({info['code_bytes']:,} B code = {info['instruction_count']:,} instrs, "
        f"{info['rodata_bytes']:,} B rodata), sha256={info['sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
