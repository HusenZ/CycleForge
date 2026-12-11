"""Architectural exception causes (RISC-V ``mcause`` numbering).

CycleForge implements no trap handlers or CSRs: an exception is *precise* and
stops the hart.  All instructions older than the faulting one are committed,
the faulting instruction and everything younger are not.

When an access is both misaligned and outside accessible memory, the
misaligned exception is reported (a documented, model-wide choice).
"""
INSTR_MISALIGNED = 0
INSTR_ACCESS_FAULT = 1
ILLEGAL_INSTRUCTION = 2
BREAKPOINT = 3
LOAD_MISALIGNED = 4
LOAD_ACCESS_FAULT = 5
STORE_MISALIGNED = 6
STORE_ACCESS_FAULT = 7

CAUSE_NAMES = {
    INSTR_MISALIGNED: "instruction address misaligned",
    INSTR_ACCESS_FAULT: "instruction access fault",
    ILLEGAL_INSTRUCTION: "illegal instruction",
    BREAKPOINT: "breakpoint",
    LOAD_MISALIGNED: "load address misaligned",
    LOAD_ACCESS_FAULT: "load access fault",
    STORE_MISALIGNED: "store address misaligned",
    STORE_ACCESS_FAULT: "store access fault",
}


class TrapInfo:
    """A precise exception taken by a hart."""

    __slots__ = ("cause", "pc", "tval")

    def __init__(self, cause: int, pc: int, tval: int):
        self.cause = cause
        self.pc = pc
        self.tval = tval

    def __eq__(self, other):
        return isinstance(other, TrapInfo) and (self.cause, self.pc, self.tval) == (other.cause, other.pc, other.tval)

    def __hash__(self):
        return hash((self.cause, self.pc, self.tval))

    def __repr__(self):
        return f"TrapInfo({CAUSE_NAMES.get(self.cause, self.cause)}, pc=0x{self.pc:x}, tval=0x{self.tval:x})"

    def as_dict(self) -> dict:
        return {"cause": self.cause, "name": CAUSE_NAMES.get(self.cause, "?"), "pc": self.pc, "tval": self.tval}
