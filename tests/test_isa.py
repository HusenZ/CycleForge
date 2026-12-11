"""Instruction encoding/decoding against known-good encodings."""
import random

import pytest

from cycleforge import isa

# (assembly, word) pairs; words as produced by the GNU RISC-V assembler.
KNOWN = [
    ("addi a0, a0, 1", 0x00150513, ("addi", 10, 10, 0, 1)),
    ("add a0, a1, a2", 0x00C58533, ("add", 10, 11, 12, 0)),
    ("sub t0, t1, t2", 0x407302B3, ("sub", 5, 6, 7, 0)),
    ("ld ra, 8(sp)", 0x00813083, ("ld", 1, 2, 0, 8)),
    ("sd ra, 8(sp)", 0x00113423, ("sd", 0, 2, 1, 8)),
    ("sw a5, -4(s0)", 0xFEF42E23, ("sw", 0, 8, 15, -4)),
    ("lbu a5, 0(a4)", 0x00074783, ("lbu", 15, 14, 0, 0)),
    ("beq a0, zero, +8", 0x00050463, ("beq", 0, 10, 0, 8)),
    ("bne a5, a4, -8", 0xFEE79CE3, ("bne", 0, 15, 14, -8)),
    ("jal ra, +16", 0x010000EF, ("jal", 1, 0, 0, 16)),
    ("jalr zero, 0(ra)", 0x00008067, ("jalr", 0, 1, 0, 0)),
    ("lui a0, 0x12345", 0x12345537, ("lui", 10, 0, 0, 0x12345000)),
    ("auipc t0, 0", 0x00000297, ("auipc", 5, 0, 0, 0)),
    ("slli a0, a0, 32", 0x02051513, ("slli", 10, 10, 0, 32)),
    ("srai a0, a0, 63", 0x43F55513, ("srai", 10, 10, 0, 63)),
    ("addiw a0, a0, -1", 0xFFF5051B, ("addiw", 10, 10, 0, -1)),
    ("sraw a0, a1, a2", 0x40C5D53B, ("sraw", 10, 11, 12, 0)),
    ("ecall", 0x00000073, ("ecall", 0, 0, 0, 0)),
    ("ebreak", 0x00100073, ("ebreak", 0, 0, 0, 0)),
]


@pytest.mark.parametrize("text,word,fields", KNOWN, ids=[k[0] for k in KNOWN])
def test_decode_known(text, word, fields):
    inst = isa.decode(word)
    name, rd, rs1, rs2, imm = fields
    assert inst.name == name
    assert (inst.rd, inst.rs1, inst.imm) == (rd, rs1, imm)
    if inst.uses_rs2:
        assert inst.rs2 == rs2


@pytest.mark.parametrize("text,word,fields", [k for k in KNOWN if k[2][0] not in ("ecall", "ebreak")],
                         ids=[k[0] for k in KNOWN if k[2][0] not in ("ecall", "ebreak")])
def test_encode_known(text, word, fields):
    name, rd, rs1, rs2, imm = fields
    if name == "lui":
        imm >>= 12
    assert isa.encode(name, rd, rs1, rs2, imm) == word


def test_fence_encoding():
    assert isa.decode(0x0FF0000F).name == "fence"


@pytest.mark.parametrize("word", [0x00000000, 0xFFFFFFFF, 0x30529073,  # csrrw
                                  0x02B50533,  # mul (M extension)
                                  0x0000100F,  # fence.i
                                  0x0000701B,  # OP-IMM-32 funct3=7
                                  0x02051513 | (1 << 25) | 0x18])  # garbage opcode
def test_illegal(word):
    assert isa.decode(word).kind == isa.ILLEGAL


def test_rv64_w_shift_with_shamt5_set_is_illegal():
    # slliw with shamt[5] = 1 is reserved in RV64I
    assert isa.decode(0x0205151B).kind == isa.ILLEGAL


def test_random_roundtrip():
    rng = random.Random(1)
    for name, spec in isa.SPECS.items():
        for _ in range(50):
            rd, rs1, rs2 = rng.randrange(32), rng.randrange(32), rng.randrange(32)
            fmt = spec.fmt
            if fmt in ("I", "S"):
                imm = rng.randint(-2048, 2047)
            elif fmt == "B":
                imm = rng.randint(-2048, 2047) * 2
            elif fmt == "J":
                imm = rng.randint(-(1 << 19), (1 << 19) - 1) * 2
            elif fmt == "U":
                imm = rng.randrange(1 << 20)
            elif fmt == "SHIFT64":
                imm = rng.randrange(64)
            elif fmt == "SHIFT32":
                imm = rng.randrange(32)
            else:
                imm = 0
            word = isa.encode(name, rd, rs1, rs2, imm)
            inst = isa.decode(word)
            assert inst.name == name
            if fmt in ("FENCE", "SYS"):
                continue
            if fmt == "U":
                assert inst.imm & 0xFFFFFFFF == imm << 12
            else:
                assert inst.imm == imm
            if inst.uses_rs1:
                assert inst.rs1 == rs1
            if inst.uses_rs2:
                assert inst.rs2 == rs2
            if fmt not in ("S", "B"):
                assert inst.rd == rd


def test_encode_range_errors():
    with pytest.raises(isa.EncodingError):
        isa.encode("addi", 1, 1, 0, 2048)
    with pytest.raises(isa.EncodingError):
        isa.encode("beq", 0, 1, 2, 4096)
    with pytest.raises(isa.EncodingError):
        isa.encode("beq", 0, 1, 2, 3)
    with pytest.raises(isa.EncodingError):
        isa.encode("slli", 1, 1, 0, 64)
    with pytest.raises(isa.EncodingError):
        isa.encode("slliw", 1, 1, 0, 32)


def test_dest_semantics():
    assert isa.decode(isa.encode("sd", 0, 2, 1, 0)).dest == 0
    assert isa.decode(isa.encode("beq", 0, 1, 2, 8)).dest == 0
    assert isa.decode(isa.encode("addi", 0, 1, 0, 1)).dest == 0   # write to x0 discarded
    assert isa.decode(isa.encode("jal", 1, 0, 0, 8)).dest == 1


def test_disassemble():
    assert isa.disassemble(isa.decode(0x00813083)) == "ld ra, 8(sp)"
    assert isa.disassemble(isa.decode(0x00113423)) == "sd ra, 8(sp)"
    assert isa.disassemble(isa.decode(0xFEE79CE3), pc=0x1010) == "bne a5, a4, 0x1008"
