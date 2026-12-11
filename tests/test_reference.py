"""The reference interpreter itself, checked against hand-computed results.

The reference is the oracle for everything else, so its semantics are pinned
here with values computed independently in Python.
"""
import pytest

from cycleforge import exceptions as exc
from cycleforge.assembler import assemble
from cycleforge.program import DATA_BASE, TEXT_BASE
from cycleforge.reference import ReferenceMachine, run_reference, sc_outcomes

M64 = (1 << 64) - 1


def s64(v):
    v &= M64
    return v - (1 << 64) if v >> 63 else v


def sx32(v):
    v &= 0xFFFFFFFF
    return (v - (1 << 32) if v >> 31 else v) & M64


A = 0xF0F0_1234_8765_ABCD
B = 0x0000_0000_0000_0024  # 36 -> shift amount 36 (64-bit) / 4 (32-bit)
NEG = (-12345) & M64

CASES = [
    ("add", A, B, (A + B) & M64), ("sub", A, B, (A - B) & M64),
    ("sll", A, B, (A << 36) & M64), ("srl", A, B, A >> 36), ("sra", A, B, (s64(A) >> 36) & M64),
    ("slt", NEG, A, int(s64(NEG) < s64(A))), ("sltu", NEG, A, int(NEG < A)),
    ("xor", A, NEG, A ^ NEG), ("or", A, NEG, A | NEG), ("and", A, NEG, A & NEG),
    ("addw", A, B, sx32(A + B)), ("subw", B, A, sx32(B - A)),
    ("sllw", A, B, sx32(A << 4)), ("srlw", A, B, sx32((A & 0xFFFFFFFF) >> 4)),
    ("sraw", A, B, sx32(((A & 0xFFFFFFFF) - (1 << 32)) >> 4)),
]


@pytest.mark.parametrize("op,a,b,expected", CASES, ids=[c[0] for c in CASES])
def test_register_ops(op, a, b, expected):
    prog = assemble(f"_start:\n li t0, {a}\n li t1, {b}\n {op} a0, t0, t1\n ecall\n")
    assert run_reference(prog).harts[0].exit_code == expected


IMM_CASES = [
    ("addi", A, -1, (A - 1) & M64), ("slti", NEG, -2048, 1), ("slti", 5, -1, 0), ("sltiu", 5, -1, 1),
    ("xori", A, -1, (~A) & M64), ("ori", A, 0x7F0, A | 0x7F0), ("andi", A, -16, A & (M64 - 15)),
    ("slli", A, 63, (A << 63) & M64), ("srli", A, 63, A >> 63), ("srai", A, 63, M64),
    ("addiw", 0x7FFFFFFF, 1, sx32(0x80000000)), ("slliw", A, 31, sx32(A << 31)),
    ("srliw", A, 31, sx32((A & 0xFFFFFFFF) >> 31)), ("sraiw", A, 31, M64),
]


@pytest.mark.parametrize("op,a,imm,expected", IMM_CASES, ids=[c[0] for c in IMM_CASES])
def test_immediate_ops(op, a, imm, expected):
    prog = assemble(f"_start:\n li t0, {a}\n {op} a0, t0, {imm}\n ecall\n")
    assert run_reference(prog).harts[0].exit_code == expected


def test_loads_sign_and_zero_extension():
    prog = assemble("""
    _start:
        la t0, d
        lb s0, 0(t0)
        lbu s1, 0(t0)
        lh s2, 0(t0)
        lhu s3, 0(t0)
        lw s4, 0(t0)
        lwu s5, 0(t0)
        ld s6, 0(t0)
        ecall
    .data
    d: .dword 0x80818283F4F5F6F7
    """)
    r = run_reference(prog).harts[0].regs
    assert r[8] == sx32(0xFFFFFFF7) and r[9] == 0xF7
    assert r[18] == (0xF6F7 - 0x10000) & M64 and r[19] == 0xF6F7
    assert r[20] == sx32(0xF4F5F6F7) and r[21] == 0xF4F5F6F7
    assert r[22] == 0x80818283F4F5F6F7


def test_stores_and_little_endian():
    prog = assemble("""
    _start:
        la t0, d
        li t1, 0x1122334455667788
        sd t1, 0(t0)
        sw t1, 8(t0)
        sh t1, 12(t0)
        sb t1, 14(t0)
        ecall
    .data
    d: .zero 16
    """)
    m = run_reference(prog)
    base = prog.symbol("d")
    assert m.read_mem(base, 8) == 0x1122334455667788
    assert m.read_mem(base + 8, 4) == 0x55667788
    assert m.read_mem(base + 12, 2) == 0x7788
    assert m.read_mem(base + 14, 1) == 0x88
    assert m.read_mem(base + 15, 1) == 0


def test_branches_and_jumps():
    prog = assemble("""
    _start:
        li t0, -1
        li t1, 1
        li a0, 0
        blt t0, t1, a      # signed: taken
        addi a0, a0, 1
    a:  bltu t0, t1, b     # unsigned: not taken
        addi a0, a0, 2
    b:  bge t1, t0, c      # taken
        addi a0, a0, 4
    c:  bgeu t1, t0, d     # not taken
        addi a0, a0, 8
    d:  jal ra, e
        addi a0, a0, 16
    e:  auipc t2, 0
        addi a1, ra, 0
        ecall
    """)
    h = run_reference(prog).harts[0]
    assert h.exit_code == 2 + 8
    assert h.regs[11] == h.regs[7] - 4  # ra = address of the skipped addi = e - 4


def test_initial_registers_per_hart():
    prog = assemble("_start: ecall")
    m = ReferenceMachine(prog, 3)
    assert [h.regs[10] for h in m.harts] == [0, 1, 2]
    assert m.harts[0].regs[2] == 0x100000 and m.harts[1].regs[2] == 0x100000 - 0x4000


@pytest.mark.parametrize("body,cause,tval", [
    ("li t0, 0x10001\n ld a0, 0(t0)", exc.LOAD_MISALIGNED, 0x10001),
    ("li t0, 0x10002\n sw a0, 0(t0)", exc.STORE_MISALIGNED, 0x10002),
    ("li t0, 0x800\n ld a0, 0(t0)", exc.LOAD_ACCESS_FAULT, 0x800),
    ("li t0, 0x100000\n lb a0, 0(t0)", exc.LOAD_ACCESS_FAULT, 0x100000),
    ("li t0, 0x1000\n sd a0, 0(t0)", exc.STORE_ACCESS_FAULT, 0x1000),     # text is read-only
    ("li t0, 0x200000\n sd a0, 0(t0)", exc.STORE_ACCESS_FAULT, 0x200000),
    ("ebreak", exc.BREAKPOINT, None),
    (".word 0x02b50533", exc.ILLEGAL_INSTRUCTION, 0x02B50533),             # mul
    ("li t0, 0x2002\n jalr zero, 0(t0)", exc.INSTR_MISALIGNED, 0x2002),
    ("li t0, 0x9000\n jr t0", exc.INSTR_ACCESS_FAULT, 0x9000),
])
def test_precise_traps(body, cause, tval):
    prog = assemble(f"_start:\n li s0, 42\n {body}\n li s0, 99\n ecall\n")
    h = run_reference(prog).harts[0]
    assert h.trap is not None and h.trap.cause == cause
    if tval is not None:
        assert h.trap.tval == tval
    assert h.regs[8] == 42  # older instruction committed, younger one not


def test_load_from_text_is_allowed():
    prog = assemble("_start:\n li t0, 0x1000\n lw a0, 0(t0)\n ecall\n")
    assert run_reference(prog).harts[0].exit_code == prog.fetch_word(TEXT_BASE)


def test_round_robin_multihart_and_data_base():
    prog = assemble("""
    _start:
        la t0, slots
        slli t1, a0, 3
        add t0, t0, t1
        addi t2, a0, 100
        sd t2, 0(t0)
        ecall
    .data
    slots: .zero 32
    """)
    m = run_reference(prog, 4)
    assert prog.symbol("slots") == DATA_BASE
    assert [m.read_mem(DATA_BASE + 8 * i, 8) for i in range(4)] == [100, 101, 102, 103]


def test_sc_enumeration_store_buffering():
    prog = assemble("""
    _start:
        la s0, x
        la s1, y
        bnez a0, h1
        li t0, 1
        sd t0, 0(s0)
        ld a1, 0(s1)
        ecall
    h1: li t0, 1
        sd t0, 0(s1)
        ld a1, 0(s0)
        ecall
    .data
    x: .dword 0
    y: .dword 0
    """)
    outs = sc_outcomes(prog, 2, lambda m: (m.harts[0].regs[11], m.harts[1].regs[11]))
    assert outs == {(0, 1), (1, 0), (1, 1)}   # (0, 0) is not sequentially consistent
