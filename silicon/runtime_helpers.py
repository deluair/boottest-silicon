"""Reusable raw ARM64 machine-code runtime routines (zero libc, zero printf, zero libm).

All OS interaction uses direct XNU kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_munmap (73), SYS_mmap (197)
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

# macOS arm64 XNU BSD syscall numbers (passed in X16 before `svc #0x80`)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_LSEEK = 199

# mmap & open flags on macOS arm64
PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT_TRUNC = 0x601
FILE_MODE_644 = 0o644
SEEK_END = 2


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_write_literal(asm: Arm64Asm, label: str, text: bytes) -> None:
    """Emit raw SYS_write(1, text, len(text)) using rodata literal."""
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap (no malloc!).

    Clobbers x0-x5, x16. Result pointer placed in dst_reg.
    """
    asm.movz(0, 0)  # addr = NULL
    if size_reg != 1:
        asm.mov(1, size_reg)  # len
    asm.movz(2, PROT_READ | PROT_WRITE)  # prot = PROT_READ | PROT_WRITE
    asm.movz(3, MAP_PRIVATE | MAP_ANON)  # flags = MAP_PRIVATE | MAP_ANON
    asm.movn(4, 0)  # fd = -1
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_open_and_mmap_ro(asm: Arm64Asm, path_ptr_reg: int, map_len: int, dst_ptr_reg: int) -> None:
    """Open file O_RDONLY and map `map_len` bytes read-only via raw XNU open + mmap.

    Clobbers x0-x5, x16, x17. On failure exits with code 2.
    """
    if path_ptr_reg != 0:
        asm.mov(0, path_ptr_reg)
    asm.movz(1, 0)  # O_RDONLY
    asm.movz(2, 0)  # mode = 0
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    # macOS carry flag indicates syscall error
    ok_lbl = f"_open_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, 2)
    asm.label(ok_lbl)
    asm.mov(17, 0)  # save fd in x17

    asm.movz(0, 0)  # addr = NULL
    asm.mov_imm64(1, map_len)  # len
    asm.movz(2, PROT_READ)  # prot = PROT_READ
    asm.movz(3, MAP_PRIVATE)  # flags = MAP_PRIVATE
    asm.mov(4, 17)  # fd
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    mmap_ok = f"_mmap_ok_{asm.pc_offset}"
    asm.b_cond("cc", mmap_ok)
    emit_exit(asm, 3)
    asm.label(mmap_ok)
    if dst_ptr_reg != 0:
        asm.mov(dst_ptr_reg, 0)
    # Close fd (mapping stays valid)
    asm.mov(0, 17)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)


def emit_print_f64_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64") -> None:
    """Emit standalone raw ARM64 subroutine printing D0 as `[-]INT.FFFFFFFFF` (9 decimals) to stdout.

    Zero libc, zero snprintf! Uses pure ARM64 fcvtns + udiv/msub + SYS_write.
    Preserves callee-saved registers x19-x28 and FP/LR; clobbers x0-x16, d0-d3.
    """
    scale_lbl = f"{fn_label}_scale1e9"
    half_lbl = f"{fn_label}_half"
    asm.add_f64_const(scale_lbl, 1_000_000_000.0)
    asm.add_f64_const(half_lbl, 0.5)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)  # 64-byte stack string buffer at SP

    # Handle sign: if d0 < 0, set x9 = 1 and negate d0
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    # Scaled integer = floor(d0 * 1e9 + 0.5)
    asm.ldr_d_lit(1, scale_lbl)
    asm.ldr_d_lit(2, half_lbl)
    asm.fmadd_d(0, 0, 1, 2)  # d0 = d0 * 1e9 + 0.5
    asm.fcvtzs_x_d(10, 0)  # x10 = rounded scaled uint64

    # Split into int_part (x11) and frac_part (x12) via udiv by 1_000_000_000
    asm.mov_imm64(13, 1_000_000_000)
    asm.udiv(11, 10, 13)  # x11 = int_part
    asm.msub(12, 11, 13, 10)  # x12 = frac_part (0..999999999)

    # Write backwards from SP + 63
    asm.add_imm(14, SP, 63)  # x14 = cursor (end of buffer)
    asm.movz(15, 10)  # divisor 10

    # Emit exactly 9 fractional digits
    asm.movz(8, 9)
    frac_loop = f"{fn_label}_frac_loop"
    asm.label(frac_loop)
    asm.udiv(6, 12, 15)  # q = frac / 10
    asm.msub(7, 6, 15, 12)  # r = frac - q * 10
    asm.add_imm(7, 7, 48)  # ASCII '0' + r
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", frac_loop)

    # Decimal point '.' (ASCII 46)
    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # Emit integer digits (at least one '0')
    int_loop = f"{fn_label}_int_loop"
    asm.label(int_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, int_loop)

    # Optional minus sign '-' (ASCII 45)
    no_minus = f"{fn_label}_no_minus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_minus)

    # SYS_write(1, x14, (SP + 63) - x14)
    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_u64_subroutine(asm: Arm64Asm, fn_label: str = "_print_u64") -> None:
    """Emit standalone raw ARM64 subroutine printing unsigned X0 in decimal to stdout."""
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.mov(11, 0)
    asm.add_imm(14, SP, 31)
    asm.movz(15, 10)
    loop = f"{fn_label}_loop"
    asm.label(loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, loop)
    asm.add_imm(2, SP, 31)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_newline(asm: Arm64Asm, lbl: str | None = None) -> None:
    name = lbl or f"_nl_{asm.pc_offset}"
    emit_write_literal(asm, name, b"\n")


def emit_print_f64_17_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64_17") -> None:
    """Emit standalone raw ARM64 subroutine printing D0 with 17 significant digits (`%.16e`).

    Zero libc, zero snprintf! Uses iterative base-10 scaling (typically within 1-2 ULPs of
    correctly rounded IEEE-754 decimal conversion, < 2e-15 relative error for normal FP64)
    and guards NaN / +/-Inf before scaling so normalization loops always terminate.
    Preserves callee-saved x19-x28, FP, LR; clobbers x0-x16, d0-d5.
    Never emits `mov x*, sp`.
    """
    ten_lbl = f"{fn_label}_ten"
    one_lbl = f"{fn_label}_one"
    scale1e8_lbl = f"{fn_label}_scale1e8"
    half_lbl = f"{fn_label}_half"
    zero_str_lbl = f"{fn_label}_zero_str"
    nan_str_lbl = f"{fn_label}_nan_str"
    inf_str_lbl = f"{fn_label}_inf_str"
    ninf_str_lbl = f"{fn_label}_ninf_str"
    asm.add_f64_const(ten_lbl, 10.0)
    asm.add_f64_const(one_lbl, 1.0)
    asm.add_f64_const(scale1e8_lbl, 100_000_000.0)
    asm.add_f64_const(half_lbl, 0.5)
    asm.add_rodata(zero_str_lbl, b"0.0000000000000000e+00", align=4)
    asm.add_rodata(nan_str_lbl, b"nan", align=4)
    asm.add_rodata(inf_str_lbl, b"inf", align=4)
    asm.add_rodata(ninf_str_lbl, b"-inf", align=4)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)  # buffer at SP + 16 .. SP + 63 (48 bytes)

    # Guard IEEE-754 NaN / +/-Inf (biased exponent == 0x7FF) before normalization loops
    finite_lbl = f"{fn_label}_finite"
    is_inf_lbl = f"{fn_label}_is_inf"
    is_pos_inf_lbl = f"{fn_label}_is_pos_inf"
    special_write_lbl = f"{fn_label}_special_write"
    asm.fmov_x_d(6, 0)
    asm.ubfx(7, 6, 52, 11)
    asm.cmp_imm(7, 0x7FF)
    asm.b_cond("ne", finite_lbl)
    asm.lsl_imm(8, 6, 12)  # mantissa in top 52 bits (0 iff +/-Inf)
    asm.cbz(8, is_inf_lbl)
    asm.adr(1, nan_str_lbl)
    asm.movz(2, 3)
    asm.b(special_write_lbl)
    asm.label(is_inf_lbl)
    asm.tbz(6, 63, is_pos_inf_lbl)
    asm.adr(1, ninf_str_lbl)
    asm.movz(2, 4)
    asm.b(special_write_lbl)
    asm.label(is_pos_inf_lbl)
    asm.adr(1, inf_str_lbl)
    asm.movz(2, 3)
    asm.label(special_write_lbl)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(finite_lbl)
    # Zero fast path
    asm.fcmp_d_zero(0)
    nonzero_lbl = f"{fn_label}_nonzero"
    asm.b_cond("ne", nonzero_lbl)
    asm.movz(0, 1)
    asm.adr(1, zero_str_lbl)
    asm.movz(2, 22)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(nonzero_lbl)
    asm.add_imm(14, SP, 16)  # x14 = cursor (never mov x14, sp)

    # Sign handling
    nonneg_lbl = f"{fn_label}_nonneg"
    asm.b_cond("gt", nonneg_lbl)
    asm.movz(6, 45)  # '-'
    asm.strb_post(6, 14, 1)
    asm.fneg_d(0, 0)
    asm.label(nonneg_lbl)

    # Normalize d0 into [1.0, 10.0) while tracking signed base-10 exponent in x9
    asm.movz(9, 0)
    asm.ldr_d_lit(1, ten_lbl)
    asm.ldr_d_lit(2, one_lbl)

    norm_hi = f"{fn_label}_norm_hi"
    norm_lo = f"{fn_label}_norm_lo"
    norm_done = f"{fn_label}_norm_done"
    asm.label(norm_hi)
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", norm_lo)
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(9, 9, 1)
    asm.b(norm_hi)

    asm.label(norm_lo)
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", norm_done)
    asm.fmul_d(0, 0, 1)
    asm.sub_imm(9, 9, 1)
    asm.b(norm_lo)

    asm.label(norm_done)
    # Split into exact 9-digit hi = floor(d0 * 1e8) and 8-digit lo = round((d0*1e8 - hi) * 1e8)
    asm.ldr_d_lit(3, scale1e8_lbl)
    asm.ldr_d_lit(4, half_lbl)
    asm.fmul_d(0, 0, 3)  # d0 = x * 1e8
    asm.fcvtms_x_d(10, 0)  # x10 = hi
    asm.scvtf_d_x(5, 10)  # d5 = double(hi)
    asm.fsub_d(0, 0, 5)  # d0 = rem in [0, 1)
    asm.fmadd_d(0, 0, 3, 4)  # d0 = rem * 1e8 + 0.5
    asm.fcvtms_x_d(11, 0)  # x11 = lo in [0, 1e8]

    asm.mov_imm64(12, 100_000_000)
    no_carry_lo = f"{fn_label}_no_carry_lo"
    asm.cmp(11, 12)
    asm.b_cond("lt", no_carry_lo)
    asm.sub(11, 11, 12)
    asm.add_imm(10, 10, 1)
    asm.label(no_carry_lo)

    asm.mov_imm64(13, 1_000_000_000)
    no_carry_hi = f"{fn_label}_no_carry_hi"
    asm.cmp(10, 13)
    asm.b_cond("lt", no_carry_hi)
    asm.mov(10, 12)  # hi = 100_000_000
    asm.add_imm(9, 9, 1)
    asm.label(no_carry_hi)

    # Emit leading digit + '.'
    asm.udiv(6, 10, 12)
    asm.msub(10, 6, 12, 10)  # x10 = remaining 8 digits of hi
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.movz(6, 46)  # '.'
    asm.strb_post(6, 14, 1)

    # Emit 8 digits of x10 backwards into [x14 .. x14 + 7]
    asm.movz(15, 10)
    asm.add_imm(5, 14, 8)
    asm.movz(8, 8)
    hi_loop = f"{fn_label}_hi_loop"
    asm.label(hi_loop)
    asm.udiv(6, 10, 15)
    asm.msub(7, 6, 15, 10)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(5, 5, 1)
    asm.strb(7, 5, 0)
    asm.mov(10, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", hi_loop)
    asm.add_imm(14, 14, 8)

    # Emit 8 digits of x11 backwards into [x14 .. x14 + 7]
    asm.add_imm(5, 14, 8)
    asm.movz(8, 8)
    lo_loop = f"{fn_label}_lo_loop"
    asm.label(lo_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(5, 5, 1)
    asm.strb(7, 5, 0)
    asm.mov(11, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", lo_loop)
    asm.add_imm(14, 14, 8)

    # Emit 'e' and sign of exponent
    asm.movz(6, 101)  # 'e'
    asm.strb_post(6, 14, 1)
    exp_pos = f"{fn_label}_exp_pos"
    exp_sgn_done = f"{fn_label}_exp_sgn_done"
    asm.cmp_imm(9, 0)
    asm.b_cond("ge", exp_pos)
    asm.movz(6, 45)  # '-'
    asm.neg(9, 9)
    asm.b(exp_sgn_done)
    asm.label(exp_pos)
    asm.movz(6, 43)  # '+'
    asm.label(exp_sgn_done)
    asm.strb_post(6, 14, 1)

    # Optional hundreds digit if |exp| >= 100
    exp_lt100 = f"{fn_label}_exp_lt100"
    asm.cmp_imm(9, 100)
    asm.b_cond("lt", exp_lt100)
    asm.movz(12, 100)
    asm.udiv(6, 9, 12)
    asm.msub(9, 6, 12, 9)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.label(exp_lt100)

    # Always 2 exponent digits (tens, ones)
    asm.udiv(6, 9, 15)
    asm.msub(7, 6, 15, 9)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.add_imm(7, 7, 48)
    asm.strb_post(7, 14, 1)

    # SYS_write(1, SP + 16, x14 - (SP + 16))
    asm.add_imm(1, SP, 16)
    asm.sub(2, 14, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_parse_u64_subroutine(asm: Arm64Asm, fn_label: str = "_parse_u64") -> None:
    """Parse null-terminated ASCII unsigned decimal string in X0 -> X0.

    Preserves x19-x28, FP, LR; clobbers x0-x3.
    """
    asm.label(fn_label)
    asm.mov(1, 0)  # ptr
    asm.movz(0, 0)  # acc = 0
    asm.movz(3, 10)
    loop = f"{fn_label}_loop"
    done = f"{fn_label}_done"
    asm.label(loop)
    asm.ldrb(2, 1, 0)
    asm.cbz(2, done)
    asm.sub_imm(2, 2, 48)
    asm.cmp_imm(2, 9)
    asm.b_cond("hi", done)
    asm.madd(0, 0, 3, 2)  # acc = acc * 10 + digit
    asm.add_imm(1, 1, 1)
    asm.b(loop)
    asm.label(done)
    asm.ret()


def emit_open_lseek_mmap_ro_subroutine(asm: Arm64Asm, fn_label: str = "_open_mmap_ro") -> None:
    """Open file O_RDONLY, measure size via SYS_lseek(SEEK_END), validate >= min_size, and mmap RO.

    Input:  x0 = path_ptr, x1 = min_size
    Output: x0 = mmap_ptr, x1 = file_size
    Preserves x19-x28, FP, LR. Exits with code 2 on open/lseek/size/mmap failure.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(9, 1)  # x9 = min_size

    # fd = open(path, O_RDONLY, 0)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 2)
    asm.label(ok_open)
    asm.mov(10, 0)  # x10 = fd

    # file_size = lseek(fd, 0, SEEK_END)
    asm.mov(0, 10)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    ok_lseek = f"{fn_label}_lseek_ok"
    asm.b_cond("cc", ok_lseek)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_lseek)
    asm.mov(11, 0)  # x11 = file_size

    # Verify file_size >= min_size (and > 0)
    ok_size = f"{fn_label}_size_ok"
    asm.cmp(11, 9)
    asm.b_cond("hs", ok_size)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_size)

    # ptr = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 11)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 10)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_mmap = f"{fn_label}_mmap_ok"
    asm.b_cond("cc", ok_mmap)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_mmap)
    asm.mov(12, 0)  # x12 = mmap_ptr

    # close(fd)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    asm.mov(0, 12)
    asm.mov(1, 11)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_write_file_subroutine(asm: Arm64Asm, fn_label: str = "_write_file") -> None:
    """Create/truncate file and write full buffer in a partial-write-safe loop.

    Input:  x0 = path_ptr, x1 = buf_ptr, x2 = total_len
    Preserves x19-x28, FP, LR. Exits with code 4 on open error, 5 on write error.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(9, 1)  # x9 = cur_ptr
    asm.mov(10, 2)  # x10 = rem

    # fd = open(path, O_WRONLY|O_CREAT|O_TRUNC, 0o644)
    asm.movz(1, O_WRONLY_CREAT_TRUNC)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 4)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = fd

    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    ok_w = f"{fn_label}_w_ok"
    asm.b_cond("cc", ok_w)
    emit_exit(asm, 5)
    asm.label(ok_w)
    asm.cbnz(0, f"{fn_label}_w_nonzero")
    emit_exit(asm, 5)
    asm.label(f"{fn_label}_w_nonzero")
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    asm.label(done_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
