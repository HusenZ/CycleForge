"""Functional-unit semantics used by the out-of-order core.

Values are unsigned 64-bit Python ints.  (The reference interpreter has its
own, separately written implementation of the same semantics.)
"""
from __future__ import annotations

from ..isa import MASK64, sext


def _s(v: int) -> int:
    return v - (1 << 64) if v >> 63 else v


def _w(v: int) -> int:
    return sext(v, 32) & MASK64


_ALU = {
    "add": lambda a, b, i, pc: (a + b) & MASK64,
    "sub": lambda a, b, i, pc: (a - b) & MASK64,
    "sll": lambda a, b, i, pc: (a << (b & 63)) & MASK64,
    "slt": lambda a, b, i, pc: int(_s(a) < _s(b)),
    "sltu": lambda a, b, i, pc: int(a < b),
    "xor": lambda a, b, i, pc: a ^ b,
    "srl": lambda a, b, i, pc: a >> (b & 63),
    "sra": lambda a, b, i, pc: (_s(a) >> (b & 63)) & MASK64,
    "or": lambda a, b, i, pc: a | b,
    "and": lambda a, b, i, pc: a & b,
    "addi": lambda a, b, i, pc: (a + i) & MASK64,
    "slti": lambda a, b, i, pc: int(_s(a) < i),
    "sltiu": lambda a, b, i, pc: int(a < (i & MASK64)),
    "xori": lambda a, b, i, pc: (a ^ i) & MASK64,
    "ori": lambda a, b, i, pc: (a | i) & MASK64,
    "andi": lambda a, b, i, pc: a & i & MASK64,
    "slli": lambda a, b, i, pc: (a << i) & MASK64,
    "srli": lambda a, b, i, pc: a >> i,
    "srai": lambda a, b, i, pc: (_s(a) >> i) & MASK64,
    "addiw": lambda a, b, i, pc: _w(a + i),
    "slliw": lambda a, b, i, pc: _w(a << i),
    "srliw": lambda a, b, i, pc: _w((a & 0xFFFFFFFF) >> i),
    "sraiw": lambda a, b, i, pc: _w(sext(a, 32) >> i),
    "addw": lambda a, b, i, pc: _w(a + b),
    "subw": lambda a, b, i, pc: _w(a - b),
    "sllw": lambda a, b, i, pc: _w(a << (b & 31)),
    "srlw": lambda a, b, i, pc: _w((a & 0xFFFFFFFF) >> (b & 31)),
    "sraw": lambda a, b, i, pc: _w(sext(a, 32) >> (b & 31)),
    "lui": lambda a, b, i, pc: i & MASK64,
    "auipc": lambda a, b, i, pc: (pc + i) & MASK64,
}

_BRANCH = {
    "beq": lambda a, b: a == b,
    "bne": lambda a, b: a != b,
    "blt": lambda a, b: _s(a) < _s(b),
    "bge": lambda a, b: _s(a) >= _s(b),
    "bltu": lambda a, b: a < b,
    "bgeu": lambda a, b: a >= b,
}


def alu_op(name: str):
    return _ALU[name]


def branch_op(name: str):
    return _BRANCH[name]


def compute_alu(name: str, a: int, b: int, imm: int, pc: int) -> int:
    return _ALU[name](a, b, imm, pc)


def branch_taken(name: str, a: int, b: int) -> bool:
    return _BRANCH[name](a, b)
