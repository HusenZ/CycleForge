"""Assembler: pseudo-instructions, directives, constants and errors."""
import random

import pytest

from cycleforge import isa
from cycleforge.assembler import AsmError, assemble, li_sequence
from cycleforge.program import DATA_BASE, TEXT_BASE
from cycleforge.reference import run_reference

M64 = (1 << 64) - 1


def _li_value(value):
    prog = assemble(f"_start:\n li a0, {value}\n ecall\n")
    return run_reference(prog).harts[0].exit_code


@pytest.mark.parametrize("value", [0, 1, -1, 2047, -2048, 2048, -2049, 0x7FFFFFFF, -0x80000000,
                                   0x80000000, 0xFFFFFFFF, 0x123456789ABCDEF0, -0x123456789ABCDEF0,
                                   0x7FFFFFFFFFFFFFFF, -0x8000000000000000, 0xFFFFFFFFFFFFFFFF,
                                   0x8000000000000000, 0x00000FFF00000000])
def test_li_values(value):
    assert _li_value(value) == value & M64


def test_li_random_values():
    rng = random.Random(7)
    vals = [rng.getrandbits(rng.choice([8, 13, 20, 32, 33, 45, 63, 64])) for _ in range(60)]
    src = "_start:\n" + "".join(f" li a0, {v}\n sd a0, {8 * i}(s0)\n" for i, v in enumerate(vals))
    src = "_start:\n la s0, out\n" + src.split("_start:\n", 1)[1] + " ecall\n.data\nout: .zero " + str(8 * len(vals))
    prog = assemble(src)
    m = run_reference(prog)
    base = prog.symbol("out")
    for i, v in enumerate(vals):
        assert m.read_mem(base + 8 * i, 8) == v & M64


def test_li_sequence_length_bounds():
    assert len(li_sequence(5, 1)) == 1
    assert len(li_sequence(5, 0x12345)) == 2
    assert len(li_sequence(5, 0x123456789ABCDEF0)) <= 8


def test_sections_symbols_and_entry():
    prog = assemble("""
        .text
        nop
        _start: li a0, 3
        ecall
        .data
        a: .byte 1, 2
        .balign 8
        b: .dword 0x1122334455667788
        c: .word -1
        d: .half 0x1234
        e: .string "hi"
        .equ K, 4*8+2
        f: .zero K
    """)
    assert prog.entry == TEXT_BASE + 4
    assert prog.symbol("a") == DATA_BASE
    assert prog.symbol("b") == DATA_BASE + 8
    assert prog.data[8:16] == (0x1122334455667788).to_bytes(8, "little")
    assert prog.data[16:20] == b"\xff\xff\xff\xff"
    assert prog.data[20:22] == b"\x34\x12"
    assert prog.data[22:25] == b"hi\x00"
    assert prog.symbol("K") == 34
    assert len(prog.data) == 25 + 34


def test_pseudo_instructions_semantics():
    prog = assemble("""
    _start:
        li t0, 5
        li t1, -3
        mv s0, t0
        not s1, t0
        neg s2, t0
        seqz s3, zero
        snez s4, t0
        sltz s5, t1
        sgtz s6, t0
        sext.w s7, t1
        negw s8, t0
        li a0, 0
        bgt t0, t1, L1
        addi a0, a0, 1
    L1: ble t1, t0, L2
        addi a0, a0, 2
    L2: bgtu t1, t0, L3
        addi a0, a0, 4
    L3: bleu t0, t1, L4
        addi a0, a0, 8
    L4: beqz zero, L5
        addi a0, a0, 16
    L5: bnez zero, L6
        addi a0, a0, 32
    L6: blez t1, L7
        addi a0, a0, 64
    L7: bgez t0, L8
        addi a0, a0, 128
    L8: bltz t1, L9
        addi a0, a0, 256
    L9: bgtz t0, L10
        addi a0, a0, 512
    L10:
        call f
        j end
    f:  addi a0, a0, 1024
        ret
    end:
        la t2, end
        jalr ra, 16(t2)
        li a0, 77
        ecall
    """)
    h = run_reference(prog).harts[0]
    r = h.regs
    assert r[8] == 5 and r[9] == (~5) & M64 and r[18] == (-5) & M64
    assert r[19] == 1 and r[20] == 1 and r[21] == 1 and r[22] == 1
    assert r[23] == (-3) & M64 and r[24] == (-5) & M64
    # Only `bnez zero` falls through (+32); the call adds 1024; jalr skips `li a0, 77`.
    assert h.exit_code == 32 + 1024


def test_errors():
    with pytest.raises(AsmError, match="undefined symbol"):
        assemble("_start: j nowhere")
    with pytest.raises(AsmError, match="unknown instruction"):
        assemble("_start: mul a0, a1, a2")
    with pytest.raises(AsmError, match="out of range"):
        assemble("_start: beq a0, a1, far\n" + "nop\n" * 1100 + "far: ecall")
    with pytest.raises(AsmError, match="duplicate label"):
        assemble("a: nop\na: nop")
    with pytest.raises(AsmError, match="unknown register"):
        assemble("addi q0, a0, 1")
    with pytest.raises(AsmError, match=r"defined before"):
        assemble("li a0, LATER\n.equ LATER, 5")


def test_comments_and_hash_in_string():
    prog = assemble('_start: ecall # comment\n// another\n.data\ns: .string "a#b"\n')
    assert prog.data == b"a#b\x00"
    assert isa.decode(prog.fetch_word(prog.entry)).name == "ecall"
