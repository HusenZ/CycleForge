"""RV64I instruction-set definitions: encoding, decoding and disassembly.

This module is used by the assembler and by the out-of-order core.  The
reference interpreter (:mod:`cycleforge.reference`) deliberately does *not*
import it: it decodes raw instruction words with its own code, so a decoder
bug here shows up as a mismatch instead of being shared by both models.

Supported subset (documented in README.md):

* U-type: LUI, AUIPC
* Jumps: JAL, JALR
* Branches: BEQ, BNE, BLT, BGE, BLTU, BGEU
* Loads: LB, LH, LW, LD, LBU, LHU, LWU
* Stores: SB, SH, SW, SD
* OP-IMM: ADDI, SLTI, SLTIU, XORI, ORI, ANDI, SLLI, SRLI, SRAI
* OP: ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND
* OP-IMM-32: ADDIW, SLLIW, SRLIW, SRAIW
* OP-32: ADDW, SUBW, SLLW, SRLW, SRAW
* FENCE, ECALL, EBREAK

Everything else (CSR instructions, FENCE.I, M/A/F/D/C extensions) decodes as
an illegal instruction.
"""
from __future__ import annotations

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1

ABI_NAMES = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
    "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
    "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
]

REGISTER_NAMES: dict[str, int] = {f"x{i}": i for i in range(32)}
REGISTER_NAMES.update({name: i for i, name in enumerate(ABI_NAMES)})
REGISTER_NAMES["fp"] = 8


def sext(value: int, bits: int) -> int:
    """Sign-extend the low ``bits`` bits of ``value`` to a Python int."""
    value &= (1 << bits) - 1
    sign = 1 << (bits - 1)
    return (value ^ sign) - sign


def to_signed64(value: int) -> int:
    return sext(value, 64)


def u64(value: int) -> int:
    return value & MASK64


# Instruction kinds, used by the pipeline to route instructions.
ALU = "alu"
BRANCH = "branch"
JAL = "jal"
JALR = "jalr"
LOAD = "load"
STORE = "store"
FENCE = "fence"
ECALL = "ecall"
EBREAK = "ebreak"
ILLEGAL = "illegal"

OPC_LUI = 0x37
OPC_AUIPC = 0x17
OPC_JAL = 0x6F
OPC_JALR = 0x67
OPC_BRANCH = 0x63
OPC_LOAD = 0x03
OPC_STORE = 0x23
OPC_OP_IMM = 0x13
OPC_OP = 0x33
OPC_OP_IMM_32 = 0x1B
OPC_OP_32 = 0x3B
OPC_MISC_MEM = 0x0F
OPC_SYSTEM = 0x73


class Spec:
    """Static description of one instruction mnemonic."""

    __slots__ = ("name", "fmt", "opcode", "funct3", "funct7", "kind", "size", "signed")

    def __init__(self, name, fmt, opcode, funct3=0, funct7=0, kind=ALU, size=0, signed=False):
        self.name = name
        self.fmt = fmt
        self.opcode = opcode
        self.funct3 = funct3
        self.funct7 = funct7
        self.kind = kind
        self.size = size
        self.signed = signed


SPECS: dict[str, Spec] = {}


def _spec(*args, **kwargs) -> None:
    s = Spec(*args, **kwargs)
    SPECS[s.name] = s


_spec("lui", "U", OPC_LUI)
_spec("auipc", "U", OPC_AUIPC)
_spec("jal", "J", OPC_JAL, kind=JAL)
_spec("jalr", "I", OPC_JALR, 0, kind=JALR)
for _n, _f3 in (("beq", 0), ("bne", 1), ("blt", 4), ("bge", 5), ("bltu", 6), ("bgeu", 7)):
    _spec(_n, "B", OPC_BRANCH, _f3, kind=BRANCH)
for _n, _f3, _sz, _sg in (("lb", 0, 1, True), ("lh", 1, 2, True), ("lw", 2, 4, True), ("ld", 3, 8, True),
                           ("lbu", 4, 1, False), ("lhu", 5, 2, False), ("lwu", 6, 4, False)):
    _spec(_n, "I", OPC_LOAD, _f3, kind=LOAD, size=_sz, signed=_sg)
for _n, _f3, _sz in (("sb", 0, 1), ("sh", 1, 2), ("sw", 2, 4), ("sd", 3, 8)):
    _spec(_n, "S", OPC_STORE, _f3, kind=STORE, size=_sz)
for _n, _f3 in (("addi", 0), ("slti", 2), ("sltiu", 3), ("xori", 4), ("ori", 6), ("andi", 7)):
    _spec(_n, "I", OPC_OP_IMM, _f3)
# RV64 shift-immediates: 6-bit shamt, funct6 in bits 31:26 (stored here as funct7 >> 1).
_spec("slli", "SHIFT64", OPC_OP_IMM, 1, 0x00)
_spec("srli", "SHIFT64", OPC_OP_IMM, 5, 0x00)
_spec("srai", "SHIFT64", OPC_OP_IMM, 5, 0x10)
for _n, _f3, _f7 in (("add", 0, 0), ("sub", 0, 0x20), ("sll", 1, 0), ("slt", 2, 0), ("sltu", 3, 0),
                     ("xor", 4, 0), ("srl", 5, 0), ("sra", 5, 0x20), ("or", 6, 0), ("and", 7, 0)):
    _spec(_n, "R", OPC_OP, _f3, _f7)
_spec("addiw", "I", OPC_OP_IMM_32, 0)
_spec("slliw", "SHIFT32", OPC_OP_IMM_32, 1, 0x00)
_spec("srliw", "SHIFT32", OPC_OP_IMM_32, 5, 0x00)
_spec("sraiw", "SHIFT32", OPC_OP_IMM_32, 5, 0x20)
for _n, _f3, _f7 in (("addw", 0, 0), ("subw", 0, 0x20), ("sllw", 1, 0), ("srlw", 5, 0), ("sraw", 5, 0x20)):
    _spec(_n, "R", OPC_OP_32, _f3, _f7)
_spec("fence", "FENCE", OPC_MISC_MEM, 0, kind=FENCE)
_spec("ecall", "SYS", OPC_SYSTEM, 0, kind=ECALL)
_spec("ebreak", "SYS", OPC_SYSTEM, 0, kind=EBREAK)

_R_LOOKUP = {(s.opcode, s.funct3, s.funct7): s for s in SPECS.values() if s.fmt == "R"}
_I_LOOKUP = {(s.opcode, s.funct3): s for s in SPECS.values()
             if s.fmt in ("I",) and s.opcode in (OPC_OP_IMM, OPC_OP_IMM_32, OPC_LOAD, OPC_JALR)}
_SHIFT_LOOKUP = {(s.opcode, s.funct3, s.funct7): s for s in SPECS.values() if s.fmt in ("SHIFT64", "SHIFT32")}
_B_LOOKUP = {s.funct3: s for s in SPECS.values() if s.fmt == "B"}
_S_LOOKUP = {s.funct3: s for s in SPECS.values() if s.fmt == "S"}


class Inst:
    """A decoded instruction.

    ``dest`` is the architectural destination register, or 0 when the
    instruction writes no register (writes to x0 are discarded, so they also
    have ``dest == 0``).
    """

    __slots__ = ("name", "raw", "rd", "rs1", "rs2", "imm", "kind", "size", "signed",
                 "uses_rs1", "uses_rs2", "dest", "fmt")

    def __init__(self, name, raw, rd=0, rs1=0, rs2=0, imm=0, spec: Spec | None = None):
        self.name = name
        self.raw = raw
        self.rd = rd
        self.rs1 = rs1
        self.rs2 = rs2
        self.imm = imm
        if spec is None:
            self.kind = ILLEGAL
            self.size = 0
            self.signed = False
            self.fmt = "?"
        else:
            self.kind = spec.kind
            self.size = spec.size
            self.signed = spec.signed
            self.fmt = spec.fmt
        fmt = self.fmt
        self.uses_rs1 = fmt in ("R", "I", "S", "B", "SHIFT64", "SHIFT32")
        self.uses_rs2 = fmt in ("R", "S", "B")
        writes = fmt in ("R", "I", "U", "J", "SHIFT64", "SHIFT32")
        self.dest = rd if writes else 0

    def __repr__(self) -> str:
        return f"Inst({disassemble(self)!r}, raw=0x{self.raw:08x})"


def decode(word: int) -> Inst:
    """Decode a 32-bit instruction word.  Unknown encodings give kind ILLEGAL."""
    word &= MASK32
    opcode = word & 0x7F
    rd = (word >> 7) & 31
    f3 = (word >> 12) & 7
    rs1 = (word >> 15) & 31
    rs2 = (word >> 20) & 31
    f7 = word >> 25
    if opcode == OPC_OP or opcode == OPC_OP_32:
        s = _R_LOOKUP.get((opcode, f3, f7))
        if s:
            return Inst(s.name, word, rd, rs1, rs2, 0, s)
    elif opcode == OPC_OP_IMM:
        if f3 in (1, 5):
            s = _SHIFT_LOOKUP.get((opcode, f3, word >> 26))
            if s:
                return Inst(s.name, word, rd, rs1, 0, (word >> 20) & 63, s)
        else:
            s = _I_LOOKUP.get((opcode, f3))
            if s:
                return Inst(s.name, word, rd, rs1, 0, sext(word >> 20, 12), s)
    elif opcode == OPC_OP_IMM_32:
        if f3 in (1, 5):
            s = _SHIFT_LOOKUP.get((opcode, f3, f7))
            if s:
                return Inst(s.name, word, rd, rs1, 0, (word >> 20) & 31, s)
        else:
            s = _I_LOOKUP.get((opcode, f3))
            if s:
                return Inst(s.name, word, rd, rs1, 0, sext(word >> 20, 12), s)
    elif opcode == OPC_LOAD:
        s = _I_LOOKUP.get((opcode, f3))
        if s:
            return Inst(s.name, word, rd, rs1, 0, sext(word >> 20, 12), s)
    elif opcode == OPC_STORE:
        s = _S_LOOKUP.get(f3)
        if s:
            imm = sext(((word >> 25) << 5) | ((word >> 7) & 31), 12)
            return Inst(s.name, word, 0, rs1, rs2, imm, s)
    elif opcode == OPC_BRANCH:
        s = _B_LOOKUP.get(f3)
        if s:
            imm = sext(((word >> 31) << 12) | (((word >> 7) & 1) << 11)
                       | (((word >> 25) & 0x3F) << 5) | (((word >> 8) & 0xF) << 1), 13)
            return Inst(s.name, word, 0, rs1, rs2, imm, s)
    elif opcode == OPC_JAL:
        imm = sext(((word >> 31) << 20) | (((word >> 12) & 0xFF) << 12)
                   | (((word >> 20) & 1) << 11) | (((word >> 21) & 0x3FF) << 1), 21)
        return Inst("jal", word, rd, 0, 0, imm, SPECS["jal"])
    elif opcode == OPC_JALR:
        if f3 == 0:
            return Inst("jalr", word, rd, rs1, 0, sext(word >> 20, 12), SPECS["jalr"])
    elif opcode == OPC_LUI or opcode == OPC_AUIPC:
        name = "lui" if opcode == OPC_LUI else "auipc"
        return Inst(name, word, rd, 0, 0, sext(word & 0xFFFFF000, 32), SPECS[name])
    elif opcode == OPC_MISC_MEM:
        if f3 == 0:
            return Inst("fence", word, 0, 0, 0, 0, SPECS["fence"])
    elif opcode == OPC_SYSTEM:
        if word == 0x00000073:
            return Inst("ecall", word, 0, 0, 0, 0, SPECS["ecall"])
        if word == 0x00100073:
            return Inst("ebreak", word, 0, 0, 0, 0, SPECS["ebreak"])
    return Inst("illegal", word)


class EncodingError(ValueError):
    pass


def _check_reg(r: int) -> int:
    if not 0 <= r < 32:
        raise EncodingError(f"register out of range: {r}")
    return r


def _check_simm(value: int, bits: int, what: str) -> int:
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if not lo <= value <= hi:
        raise EncodingError(f"{what} immediate {value} out of range [{lo}, {hi}]")
    return value & ((1 << bits) - 1)


def encode(name: str, rd: int = 0, rs1: int = 0, rs2: int = 0, imm: int = 0) -> int:
    """Encode one instruction into a 32-bit word."""
    s = SPECS.get(name)
    if s is None:
        raise EncodingError(f"unknown instruction {name!r}")
    rd, rs1, rs2 = _check_reg(rd), _check_reg(rs1), _check_reg(rs2)
    fmt = s.fmt
    if fmt == "R":
        return (s.funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (s.funct3 << 12) | (rd << 7) | s.opcode
    if fmt == "I":
        v = _check_simm(imm, 12, name)
        return (v << 20) | (rs1 << 15) | (s.funct3 << 12) | (rd << 7) | s.opcode
    if fmt == "SHIFT64":
        if not 0 <= imm < 64:
            raise EncodingError(f"shift amount {imm} out of range for {name}")
        return (s.funct7 << 26) | (imm << 20) | (rs1 << 15) | (s.funct3 << 12) | (rd << 7) | s.opcode
    if fmt == "SHIFT32":
        if not 0 <= imm < 32:
            raise EncodingError(f"shift amount {imm} out of range for {name}")
        return (s.funct7 << 25) | (imm << 20) | (rs1 << 15) | (s.funct3 << 12) | (rd << 7) | s.opcode
    if fmt == "S":
        v = _check_simm(imm, 12, name)
        return ((v >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (s.funct3 << 12) | ((v & 31) << 7) | s.opcode
    if fmt == "B":
        if imm & 1:
            raise EncodingError(f"branch offset {imm} is not 2-byte aligned")
        v = _check_simm(imm, 13, name)
        return (((v >> 12) & 1) << 31) | (((v >> 5) & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) \
            | (s.funct3 << 12) | (((v >> 1) & 0xF) << 8) | (((v >> 11) & 1) << 7) | s.opcode
    if fmt == "U":
        if not 0 <= imm < (1 << 20):
            raise EncodingError(f"U-type immediate {imm} out of range [0, 0xfffff]")
        return (imm << 12) | (rd << 7) | s.opcode
    if fmt == "J":
        if imm & 1:
            raise EncodingError(f"jump offset {imm} is not 2-byte aligned")
        v = _check_simm(imm, 21, name)
        return (((v >> 20) & 1) << 31) | (((v >> 1) & 0x3FF) << 21) | (((v >> 11) & 1) << 20) \
            | (((v >> 12) & 0xFF) << 12) | (rd << 7) | s.opcode
    if fmt == "FENCE":
        return 0x0FF0000F  # fence iorw, iorw
    if name == "ecall":
        return 0x00000073
    if name == "ebreak":
        return 0x00100073
    raise EncodingError(f"cannot encode {name}")


def reg_name(r: int) -> str:
    return ABI_NAMES[r]


def disassemble(inst: Inst, pc: int | None = None) -> str:
    """Human-readable assembly for a decoded instruction."""
    n = inst.name
    fmt = inst.fmt
    rd, rs1, rs2 = ABI_NAMES[inst.rd], ABI_NAMES[inst.rs1], ABI_NAMES[inst.rs2]
    if inst.kind == ILLEGAL:
        return f"illegal 0x{inst.raw:08x}"
    if fmt == "R":
        return f"{n} {rd}, {rs1}, {rs2}"
    if inst.kind == LOAD or n == "jalr":
        return f"{n} {rd}, {inst.imm}({rs1})"
    if fmt in ("I", "SHIFT64", "SHIFT32"):
        return f"{n} {rd}, {rs1}, {inst.imm}"
    if fmt == "S":
        return f"{n} {rs2}, {inst.imm}({rs1})"
    if fmt == "B":
        tgt = f"0x{(pc + inst.imm) & MASK64:x}" if pc is not None else f"{inst.imm:+d}"
        return f"{n} {rs1}, {rs2}, {tgt}"
    if fmt == "U":
        return f"{n} {rd}, 0x{(inst.imm >> 12) & 0xFFFFF:x}"
    if fmt == "J":
        tgt = f"0x{(pc + inst.imm) & MASK64:x}" if pc is not None else f"{inst.imm:+d}"
        return f"{n} {rd}, {tgt}"
    return n
