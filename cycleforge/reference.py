"""Independent reference interpreter for the supported RV64I subset.

This is the golden model the cycle-level simulator is checked against.  It
is intentionally written separately from the simulator: it does its own bit
extraction from raw instruction words and its own arithmetic, and imports
nothing from :mod:`cycleforge.isa` or :mod:`cycleforge.core`.  It shares only
the address-map constants and exception cause numbers, which are part of the
specification rather than the implementation.

Execution model: every instruction executes atomically.  With several harts,
any interleaving of single instructions is a sequentially consistent (SC)
execution.  The machine can be driven

* round-robin (:meth:`ReferenceMachine.run`), for data-race-free programs
  whose result does not depend on the interleaving;
* hart by hart from outside (:meth:`ReferenceMachine.step`), which is how
  the simulator's co-simulation mode replays its global retirement order; and
* exhaustively (:func:`sc_outcomes`), enumerating every SC interleaving of a
  small litmus program to get the set of SC-permitted results.
"""
from __future__ import annotations

from . import exceptions as exc
from .program import DATA_BASE, DEFAULT_MEM_SIZE, NULL_LIMIT, Program, stack_top

_M64 = 0xFFFF_FFFF_FFFF_FFFF


def _sx(value: int, bits: int) -> int:
    """Sign-extend ``bits`` bits to a signed Python integer."""
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def _w(value: int) -> int:
    """Sign-extend a 32-bit result into a 64-bit register value."""
    return _sx(value, 32) & _M64


class RefMemory:
    """Byte-addressed memory: an immutable base image plus a dict of writes.

    The overlay makes cloning cheap, which the SC enumerator relies on.
    """

    __slots__ = ("base", "overlay", "size")

    def __init__(self, base: bytes, overlay: dict[int, int] | None = None):
        self.base = base
        self.overlay = {} if overlay is None else overlay
        self.size = len(base)

    def read(self, addr: int, size: int) -> int:
        ov, base = self.overlay, self.base
        v = 0
        for i in range(size - 1, -1, -1):
            a = addr + i
            v = (v << 8) | ov.get(a, base[a])
        return v

    def write(self, addr: int, size: int, value: int) -> None:
        ov = self.overlay
        for i in range(size):
            ov[addr + i] = (value >> (8 * i)) & 0xFF

    def clone(self) -> "RefMemory":
        return RefMemory(self.base, dict(self.overlay))


class StepRecord:
    """What one architecturally executed instruction did (for co-simulation)."""

    __slots__ = ("hart", "pc", "raw", "rd", "rd_value", "mem_addr", "mem_size", "store_value",
                 "load_value", "trap", "halted", "next_pc")

    def __init__(self, hart, pc, raw):
        self.hart = hart
        self.pc = pc
        self.raw = raw
        self.rd = 0
        self.rd_value = None
        self.mem_addr = None
        self.mem_size = 0
        self.store_value = None
        self.load_value = None
        self.trap = None
        self.halted = False
        self.next_pc = None

    def __repr__(self):
        parts = [f"hart{self.hart} pc=0x{self.pc:x} raw=0x{self.raw:08x}"]
        if self.rd:
            parts.append(f"x{self.rd}=0x{self.rd_value:x}")
        if self.store_value is not None:
            parts.append(f"mem[0x{self.mem_addr:x}]<-0x{self.store_value:x}")
        if self.load_value is not None:
            parts.append(f"load[0x{self.mem_addr:x}]=0x{self.load_value:x}")
        if self.trap:
            parts.append(repr(self.trap))
        if self.halted:
            parts.append("halt")
        return "Step(" + " ".join(parts) + ")"


class RefHart:
    __slots__ = ("hart_id", "pc", "regs", "halted", "exit_code", "trap", "retired")

    def __init__(self, hart_id: int, pc: int, sp: int):
        self.hart_id = hart_id
        self.pc = pc
        self.regs = [0] * 32
        self.regs[10] = hart_id   # a0 = hart id
        self.regs[2] = sp         # sp = stack top
        self.halted = False
        self.exit_code = None
        self.trap = None
        self.retired = 0

    def copy(self) -> "RefHart":
        h = RefHart.__new__(RefHart)
        h.hart_id, h.pc, h.regs = self.hart_id, self.pc, list(self.regs)
        h.halted, h.exit_code, h.trap, h.retired = self.halted, self.exit_code, self.trap, self.retired
        return h


class ReferenceMachine:
    def __init__(self, program: Program, num_harts: int = 1, mem_size: int = DEFAULT_MEM_SIZE):
        self.program = program
        self.mem_size = mem_size
        self.text_lo = program.text_base
        self.text_hi = program.text_end
        self.mem = RefMemory(bytes(program.initial_memory(mem_size, num_harts)))
        self.harts = [RefHart(h, program.entry, stack_top(h, mem_size)) for h in range(num_harts)]

    # ------------------------------------------------------------------ helpers
    def clone(self) -> "ReferenceMachine":
        m = ReferenceMachine.__new__(ReferenceMachine)
        m.program, m.mem_size = self.program, self.mem_size
        m.text_lo, m.text_hi = self.text_lo, self.text_hi
        m.mem = self.mem.clone()
        m.harts = [h.copy() for h in self.harts]
        return m

    def all_halted(self) -> bool:
        return all(h.halted for h in self.harts)

    def read_mem(self, addr: int, size: int = 8) -> int:
        return self.mem.read(addr, size)

    def reg(self, hart: int, r: int) -> int:
        return self.harts[hart].regs[r]

    def _fetch(self, pc: int) -> int | None:
        if pc & 3 or pc < self.text_lo or pc + 4 > self.text_hi:
            return None
        return self.mem.read(pc, 4)

    def next_is_memory_op(self, hart: int) -> bool:
        h = self.harts[hart]
        word = self._fetch(h.pc)
        return word is not None and (word & 0x7F) in (0x03, 0x23)

    def _data_fault(self, addr: int, size: int, store: bool) -> int | None:
        if addr % size:
            return exc.STORE_MISALIGNED if store else exc.LOAD_MISALIGNED
        if addr < NULL_LIMIT or addr + size > self.mem_size:
            return exc.STORE_ACCESS_FAULT if store else exc.LOAD_ACCESS_FAULT
        if store and addr < DATA_BASE:
            return exc.STORE_ACCESS_FAULT  # text segment is read-only
        return None

    # ------------------------------------------------------------------ step
    def step(self, hart_id: int) -> StepRecord:
        """Execute exactly one instruction on ``hart_id``."""
        h = self.harts[hart_id]
        if h.halted:
            raise RuntimeError(f"hart {hart_id} is halted")
        pc = h.pc
        x = h.regs
        word = self._fetch(pc)
        rec = StepRecord(hart_id, pc, word if word is not None else 0)
        if word is None:
            return self._trap(h, rec, exc.INSTR_ACCESS_FAULT, pc)

        op = word & 0x7F
        rd = (word >> 7) & 31
        f3 = (word >> 12) & 7
        a = x[(word >> 15) & 31]
        b = x[(word >> 20) & 31]
        f7 = word >> 25
        imm_i = _sx(word >> 20, 12)
        next_pc = (pc + 4) & _M64
        result = None

        if word & 3 != 3:
            return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
        if op == 0x13:  # OP-IMM
            sh = (word >> 20) & 63
            if f3 == 0:
                result = (a + imm_i) & _M64
            elif f3 == 2:
                result = int(_sx(a, 64) < imm_i)
            elif f3 == 3:
                result = int(a < (imm_i & _M64))
            elif f3 == 4:
                result = (a ^ imm_i) & _M64
            elif f3 == 6:
                result = (a | imm_i) & _M64
            elif f3 == 7:
                result = (a & imm_i) & _M64
            elif f3 == 1 and (word >> 26) == 0:
                result = (a << sh) & _M64
            elif f3 == 5 and (word >> 26) == 0:
                result = a >> sh
            elif f3 == 5 and (word >> 26) == 0x10:
                result = (_sx(a, 64) >> sh) & _M64
            else:
                return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
        elif op == 0x33:  # OP
            sh = b & 63
            if f7 == 0 and f3 == 0:
                result = (a + b) & _M64
            elif f7 == 0x20 and f3 == 0:
                result = (a - b) & _M64
            elif f7 == 0 and f3 == 1:
                result = (a << sh) & _M64
            elif f7 == 0 and f3 == 2:
                result = int(_sx(a, 64) < _sx(b, 64))
            elif f7 == 0 and f3 == 3:
                result = int(a < b)
            elif f7 == 0 and f3 == 4:
                result = a ^ b
            elif f7 == 0 and f3 == 5:
                result = a >> sh
            elif f7 == 0x20 and f3 == 5:
                result = (_sx(a, 64) >> sh) & _M64
            elif f7 == 0 and f3 == 6:
                result = a | b
            elif f7 == 0 and f3 == 7:
                result = a & b
            else:
                return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
        elif op == 0x1B:  # OP-IMM-32
            sh = (word >> 20) & 31
            if f3 == 0:
                result = _w(a + imm_i)
            elif f3 == 1 and f7 == 0:
                result = _w(a << sh)
            elif f3 == 5 and f7 == 0:
                result = _w((a & 0xFFFFFFFF) >> sh)
            elif f3 == 5 and f7 == 0x20:
                result = _w(_sx(a, 32) >> sh)
            else:
                return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
        elif op == 0x3B:  # OP-32
            sh = b & 31
            if f7 == 0 and f3 == 0:
                result = _w(a + b)
            elif f7 == 0x20 and f3 == 0:
                result = _w(a - b)
            elif f7 == 0 and f3 == 1:
                result = _w(a << sh)
            elif f7 == 0 and f3 == 5:
                result = _w((a & 0xFFFFFFFF) >> sh)
            elif f7 == 0x20 and f3 == 5:
                result = _w(_sx(a, 32) >> sh)
            else:
                return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
        elif op == 0x37:  # LUI
            result = _sx(word & 0xFFFFF000, 32) & _M64
        elif op == 0x17:  # AUIPC
            result = (pc + _sx(word & 0xFFFFF000, 32)) & _M64
        elif op == 0x6F:  # JAL
            off = _sx((((word >> 31) & 1) << 20) | (((word >> 12) & 0xFF) << 12)
                      | (((word >> 20) & 1) << 11) | (((word >> 21) & 0x3FF) << 1), 21)
            target = (pc + off) & _M64
            if target & 3:
                return self._trap(h, rec, exc.INSTR_MISALIGNED, target)
            result = next_pc
            next_pc = target
        elif op == 0x67:  # JALR
            if f3 != 0:
                return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
            target = ((a + imm_i) & _M64) & ~1
            if target & 3:
                return self._trap(h, rec, exc.INSTR_MISALIGNED, target)
            result = next_pc
            next_pc = target
        elif op == 0x63:  # BRANCH
            off = _sx((((word >> 31) & 1) << 12) | (((word >> 7) & 1) << 11)
                      | (((word >> 25) & 0x3F) << 5) | (((word >> 8) & 0xF) << 1), 13)
            sa, sb = _sx(a, 64), _sx(b, 64)
            if f3 == 0:
                taken = a == b
            elif f3 == 1:
                taken = a != b
            elif f3 == 4:
                taken = sa < sb
            elif f3 == 5:
                taken = sa >= sb
            elif f3 == 6:
                taken = a < b
            elif f3 == 7:
                taken = a >= b
            else:
                return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
            if taken:
                target = (pc + off) & _M64
                if target & 3:
                    return self._trap(h, rec, exc.INSTR_MISALIGNED, target)
                next_pc = target
        elif op == 0x03:  # LOAD
            if f3 == 7:
                return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
            size = 1 << (f3 & 3)
            addr = (a + imm_i) & _M64
            fault = self._data_fault(addr, size, store=False)
            if fault is not None:
                return self._trap(h, rec, fault, addr)
            raw = self.mem.read(addr, size)
            result = (_sx(raw, 8 * size) & _M64) if f3 < 4 else raw
            rec.mem_addr, rec.mem_size, rec.load_value = addr, size, result
        elif op == 0x23:  # STORE
            if f3 > 3:
                return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
            size = 1 << f3
            off = _sx(((word >> 25) << 5) | ((word >> 7) & 31), 12)
            addr = (a + off) & _M64
            fault = self._data_fault(addr, size, store=True)
            if fault is not None:
                return self._trap(h, rec, fault, addr)
            value = b & ((1 << (8 * size)) - 1)
            self.mem.write(addr, size, value)
            rec.mem_addr, rec.mem_size, rec.store_value = addr, size, value
        elif op == 0x0F:  # MISC-MEM
            if f3 != 0:
                return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
            # FENCE: every access is already sequentially consistent.
        elif op == 0x73:  # SYSTEM
            if word == 0x00000073:  # ECALL: terminate the hart, exit code in a0
                h.halted = True
                h.exit_code = x[10]
                h.retired += 1
                rec.halted = True
                rec.next_pc = next_pc
                return rec
            if word == 0x00100073:  # EBREAK
                return self._trap(h, rec, exc.BREAKPOINT, pc)
            return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)
        else:
            return self._trap(h, rec, exc.ILLEGAL_INSTRUCTION, word)

        if result is not None and rd != 0:
            x[rd] = result
            rec.rd, rec.rd_value = rd, result
        h.pc = next_pc
        h.retired += 1
        rec.next_pc = next_pc
        return rec

    def _trap(self, h: RefHart, rec: StepRecord, cause: int, tval: int) -> StepRecord:
        h.trap = exc.TrapInfo(cause, rec.pc, tval & _M64)
        h.halted = True
        rec.trap = h.trap
        rec.halted = True
        return rec

    # ------------------------------------------------------------------ runs
    def run(self, max_steps: int = 10_000_000) -> int:
        """Round-robin, one instruction per hart per turn.  Returns steps taken."""
        steps = 0
        while not self.all_halted():
            for h in self.harts:
                if not h.halted:
                    self.step(h.hart_id)
                    steps += 1
            if steps >= max_steps:
                raise RuntimeError(f"reference run exceeded {max_steps} steps")
        return steps

    def state_key(self):
        return (tuple(h.pc for h in self.harts), tuple(tuple(h.regs) for h in self.harts),
                tuple(h.halted for h in self.harts), tuple(sorted(self.mem.overlay.items())))


def run_reference(program: Program, num_harts: int = 1, mem_size: int = DEFAULT_MEM_SIZE,
                  max_steps: int = 10_000_000) -> ReferenceMachine:
    m = ReferenceMachine(program, num_harts, mem_size)
    m.run(max_steps)
    return m


class EnumerationLimit(RuntimeError):
    pass


def sc_outcomes(program: Program, num_harts: int, observe, mem_size: int = DEFAULT_MEM_SIZE,
                max_states: int = 200_000, max_local_steps: int = 100_000) -> set:
    """Every outcome ``observe(machine)`` reachable under sequential consistency.

    Explores all interleavings of the harts' memory operations.  Non-memory
    instructions only touch their own hart's registers, so they commute with
    other harts' steps and are executed eagerly (partial-order reduction);
    interleaving choices are made only before loads and stores.  Identical
    machine states are explored once.  Intended for small, loop-free litmus
    programs; raises :class:`EnumerationLimit` if the state space is too big.
    """
    outcomes: set = set()
    seen: set = set()
    stack = [ReferenceMachine(program, num_harts, mem_size)]

    def run_local(m: ReferenceMachine) -> None:
        for h in m.harts:
            steps = 0
            while not h.halted and not m.next_is_memory_op(h.hart_id):
                m.step(h.hart_id)
                steps += 1
                if steps > max_local_steps:
                    raise EnumerationLimit(f"hart {h.hart_id} ran {steps} local steps without a memory op")

    while stack:
        m = stack.pop()
        run_local(m)
        key = m.state_key()
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > max_states:
            raise EnumerationLimit(f"more than {max_states} SC states")
        if m.all_halted():
            outcomes.add(observe(m))
            continue
        for h in m.harts:
            if not h.halted:
                child = m.clone()
                child.step(h.hart_id)
                stack.append(child)
    return outcomes
