"""Verify raw ARM64 + NEON instruction encodings emitted by silicon/arm64.py against otool -tv."""

from __future__ import annotations

import pathlib
import subprocess

from silicon.arm64 import Arm64Asm
from silicon.macho import emit_macho_arm64


def test_boottest_critical_arm64_and_neon_encodings(tmp_path: pathlib.Path) -> None:
    asm = Arm64Asm()
    asm.movi_2d_zero(16)
    asm.rbit(9, 26)
    asm.clz(9, 9)
    asm.eor_reg_lsr(8, 8, 8, 30)
    asm.dup_2d_gp(7, 6)
    asm.ldp_q_post(0, 1, 10, 32)
    asm.eor_v16b(0, 0, 7)
    asm.fadd_2d(16, 16, 0)
    asm.fmla_2d(10, 6, 16)
    asm.fmla_2d_lane(0, 1, 16, 1)
    asm.fmul_2d_lane(2, 3, 24, 0)
    asm.zip1_2d(10, 1, 2)
    asm.zip2_2d(11, 1, 2)
    asm.faddp_d(10, 10)
    asm.ins_d_from_d0(6, 1, 7)
    asm.mrs_cntvct(9)
    asm.mrs_cntfrq(10)
    asm.svc(0x80)

    machine_bytes, code_len = asm.assemble()
    stub = tmp_path / "isa_probe"
    emit_macho_arm64(machine_bytes, code_len, stub, identifier="isa_probe")

    proc = subprocess.run(["otool", "-tv", str(stub)], capture_output=True, text=True, check=True)
    disasm = proc.stdout.lower()

    expected_tokens = [
        "movi.2d\tv16, #0000000000000000",
        "rbit\tx9, x26",
        "clz\tx9, x9",
        "eor\tx8, x8, x8, lsr #30",
        "dup.2d\tv7, x6",
        "ldp\tq0, q1, [x10], #0x20",
        "eor.16b\tv0, v0, v7",
        "fadd.2d\tv16, v16, v0",
        "fmla.2d\tv10, v6, v16",
        "fmla.2d\tv0, v1, v16[1]",
        "fmul.2d\tv2, v3, v24[0]",
        "zip1.2d\tv10, v1, v2",
        "zip2.2d\tv11, v1, v2",
        "faddp.2d\td10, v10",
        "mrs\tx9, cntvct_el0",
        "mrs\tx10, cntfrq_el0",
        "svc\t#0x80",
    ]
    for tok in expected_tokens:
        assert tok in disasm, f"Missing expected instruction {tok!r} in:\n{disasm}"
