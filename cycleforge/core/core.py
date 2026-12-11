"""The out-of-order core.

Pipeline (each stage is evaluated once per cycle, in reverse pipeline order,
so a stage consumes what its predecessor produced in the *previous* cycle)::

    commit -> writeback -> issue -> LSQ -> rename/dispatch -> decode -> fetch

* **Fetch** reads up to ``fetch_width`` instructions per cycle from the text
  image, pre-decodes them and predicts control flow; a fetch block ends at a
  predicted-taken control instruction.
* **Decode** is a one-cycle latency stage between the fetch and decode queues.
* **Rename/dispatch** maps sources through the RAT, allocates a physical
  register, a ROB entry, an issue-queue entry, an LSQ entry and (for
  conditional branches and JALR) a RAT checkpoint, stalling when any is
  exhausted.
* **Issue** selects ready instructions oldest-first, subject to issue width
  and functional-unit counts (ALUs, branch units, AGUs).  Results are computed
  at issue and become visible at writeback, ``latency`` cycles later; a
  dependent instruction can issue in the writeback cycle of its producer.
* **LSQ**: loads with known addresses obtain values by store-to-load
  forwarding or from the L1 (oldest first, ``load_ports`` per cycle).
  Loads may bypass older stores whose address is unknown (memory-dependence
  speculation); a store whose address resolves later checks younger loads
  that already obtained a value and squashes from the first one that read
  stale data.  PCs that caused such violations wait for older store
  addresses from then on.
* **Commit** retires up to ``commit_width`` completed instructions in program
  order.  Stores write the L1 at commit (at most one per cycle) and need the
  line in M or E; otherwise they request it and stall commit.  Traps and
  ECALL are handled when they reach the ROB head.

Sequential consistency
----------------------
There is no post-retirement store buffer: a store is globally performed at
the cycle it retires.  A load is ordered at the cycle it retires, which is
only valid if the value it obtained is still the current memory value then.
The core therefore squashes (and re-executes) any load that has obtained a
value but not yet retired when the line it read is invalidated by another
core or evicted from the L1.  Because any other core's write to that address
must first invalidate this core's copy, every retired load returns the value
of the most recent store in the global order of retirement cycles (ties
within a cycle broken by core id), which is a single total order consistent
with every core's program order: sequential consistency.  Co-simulation
(``SimConfig.cosim``) checks exactly this claim on every retired instruction.

Forward progress: a load at the ROB head that performs when its miss
completes retires ``hit_latency + 1`` cycles later, and no other bus
transaction can complete in that window (``SimConfig.validate`` enforces the
latency bound), so the oldest load can always retire.
"""
from __future__ import annotations

import random
from collections import Counter, deque

from .. import exceptions as exc
from .. import isa
from ..config import SimConfig
from ..exceptions import TrapInfo
from ..isa import MASK64
from ..memory.cache import CacheListener, L1Cache
from ..program import DATA_BASE, NULL_LIMIT, Program, stack_top
from . import lsq as L
from .alu import alu_op, branch_op
from .predictor import BranchPredictor
from .rename import RenameError, RenameUnit

# functional-unit classes
FU_NONE, FU_ALU, FU_BR, FU_AGU = 0, 1, 2, 3
# writeback event kinds
EV_ALU, EV_BR, EV_AGU, EV_LOAD = 0, 1, 2, 3

_FETCH_FAULT_INST = isa.Inst("fetchfault", 0)


class InvariantError(AssertionError):
    pass


class Uop:
    __slots__ = ("seq", "pc", "inst", "pred_next", "pred_info", "psrcs", "pdest", "old_pdest",
                 "fu", "completed", "trap", "result", "actual_next", "taken", "mispredicted",
                 "checkpoint", "squashed", "mem", "addr",
                 "fetch_c", "rename_c", "issue_c", "complete_c")

    def __init__(self, seq: int, pc: int, inst, cycle: int):
        self.seq = seq
        self.pc = pc
        self.inst = inst
        self.pred_next = (pc + 4) & MASK64
        self.pred_info = None
        self.psrcs = ()
        self.pdest = 0
        self.old_pdest = 0
        self.fu = FU_NONE
        self.completed = False
        self.trap = None
        self.result = 0
        self.actual_next = None
        self.taken = False
        self.mispredicted = False
        self.checkpoint = None
        self.squashed = False
        self.mem = None
        self.addr = 0
        self.fetch_c = cycle
        self.rename_c = -1
        self.issue_c = -1
        self.complete_c = -1


class RetireInfo:
    """Architectural effect of one retired instruction (for co-simulation/trace)."""

    __slots__ = ("core", "cycle", "pc", "raw", "dest", "value", "mem_addr", "mem_size",
                 "store_value", "load_value", "trap", "halted")

    def __init__(self, core, cycle, pc, raw):
        self.core = core
        self.cycle = cycle
        self.pc = pc
        self.raw = raw
        self.dest = 0
        self.value = None
        self.mem_addr = None
        self.mem_size = 0
        self.store_value = None
        self.load_value = None
        self.trap = None
        self.halted = False


class Core(CacheListener):
    def __init__(self, core_id: int, config: SimConfig, program: Program, l1: L1Cache,
                 rng: random.Random, start_delay: int = 0, tracer=None, retire_hook=None):
        self.id = core_id
        self.config = config
        self.cfg = config.core
        self.program = program
        self.l1 = l1
        l1.listener = self
        self.faults = config.faults
        self.mem_size = config.memory.mem_size
        self.hit_latency = config.cache.hit_latency
        self.tracer = tracer
        self.retire_hook = retire_hook
        self.start_delay = start_delay

        self.rename = RenameUnit(self.cfg.num_pregs)
        self.rename.value[2] = stack_top(core_id, self.mem_size)  # sp
        self.rename.value[10] = core_id                            # a0 = hart id
        self.pred = BranchPredictor(self.cfg, rng)

        self.fetch_pc = program.entry
        self.fetch_blocked = False
        self.fetch_q: deque[Uop] = deque()
        self.decode_q: deque[Uop] = deque()
        self.rob: deque[Uop] = deque()
        self.iq: list[Uop] = []
        self.lsq: list[L.MemEntry] = []
        self.lq_count = 0
        self.sq_count = 0
        self.events: dict[int, list] = {}
        self.checkpoints = 0
        self.seq = 0
        self.wait_table: set[int] = set()
        self.decode_cache: dict[int, isa.Inst] = {}

        self.cycle = 0
        self.halted = False
        self.halt_cycle = None
        self.exit_code = None
        self.trap: TrapInfo | None = None
        self.last_retire_cycle = 0
        self.stats = Counter()

    # ================================================================ cycle
    def tick(self, cycle: int) -> None:
        if self.halted:
            return
        self.cycle = cycle
        if cycle < self.start_delay:
            return
        self.stats["cycles"] += 1
        self._commit()
        if self.halted:
            return
        self._writeback()
        self._issue()
        self._lsq_stage()
        self._rename()
        self._decode()
        self._fetch()

    # ================================================================ fetch / decode
    def _fetch(self) -> None:
        if self.fetch_blocked:
            return
        cfg = self.cfg
        fq = self.fetch_q
        n = 0
        while n < cfg.fetch_width and len(fq) < cfg.fetch_queue_size:
            pc = self.fetch_pc
            word = self.program.fetch_word(pc)
            seq = self.seq
            self.seq += 1
            if word is None:
                u = Uop(seq, pc, _FETCH_FAULT_INST, self.cycle)
                u.trap = TrapInfo(exc.INSTR_ACCESS_FAULT, pc, pc)
                fq.append(u)
                self.fetch_blocked = True
                self.stats["fetched"] += 1
                return
            inst = self.decode_cache.get(word)
            if inst is None:
                inst = isa.decode(word)
                self.decode_cache[word] = inst
            u = Uop(seq, pc, inst, self.cycle)
            nxt, info = self.pred.predict(pc, inst)
            u.pred_next = nxt
            u.pred_info = info
            kind = inst.kind
            fq.append(u)
            n += 1
            self.stats["fetched"] += 1
            self.fetch_pc = nxt
            if kind == isa.ILLEGAL:
                u.trap = TrapInfo(exc.ILLEGAL_INSTRUCTION, pc, word)
            elif kind == isa.EBREAK:
                u.trap = TrapInfo(exc.BREAKPOINT, pc, pc)
            if kind in (isa.ECALL, isa.EBREAK, isa.ILLEGAL):
                self.fetch_blocked = True  # serializing: wait for commit or a redirect
                return
            if nxt != pc + 4:
                return  # fetch block ends at a predicted-taken control transfer

    def _decode(self) -> None:
        cfg = self.cfg
        n = 0
        fq, dq = self.fetch_q, self.decode_q
        while n < cfg.decode_width and fq and len(dq) < cfg.decode_queue_size:
            dq.append(fq.popleft())
            n += 1

    # ================================================================ rename / dispatch
    def _rename(self) -> None:
        cfg = self.cfg
        dq = self.decode_q
        rn = self.rename
        n = 0
        while n < cfg.rename_width and dq:
            u = dq[0]
            inst = u.inst
            kind = inst.kind
            if u.trap is not None or kind in (isa.FENCE, isa.ECALL, isa.EBREAK, isa.ILLEGAL):
                fu = FU_NONE
            elif kind == isa.ALU:
                fu = FU_ALU
            elif kind in (isa.LOAD, isa.STORE):
                fu = FU_AGU
            else:
                fu = FU_BR
            needs_cp = fu == FU_BR and kind != isa.JAL
            reason = None
            if len(self.rob) >= cfg.rob_size:
                reason = "rob_full"
            elif fu != FU_NONE and len(self.iq) >= cfg.iq_size:
                reason = "iq_full"
            elif fu == FU_AGU and kind == isa.LOAD and self.lq_count >= cfg.lq_size:
                reason = "lq_full"
            elif fu == FU_AGU and kind == isa.STORE and self.sq_count >= cfg.sq_size:
                reason = "sq_full"
            elif fu != FU_NONE and inst.dest and rn.free_count() == 0:
                reason = "no_free_preg"
            elif needs_cp and self.checkpoints >= cfg.max_branch_checkpoints:
                reason = "no_checkpoint"
            if reason is not None:
                if n == 0:
                    self.stats["dispatch_stall_" + reason] += 1
                return
            dq.popleft()
            u.rename_c = self.cycle
            u.fu = fu
            if fu == FU_NONE:
                u.completed = True
                u.complete_c = self.cycle
            else:
                srcs = []
                if inst.uses_rs1:
                    srcs.append(inst.rs1)
                if inst.uses_rs2:
                    srcs.append(inst.rs2)
                u.psrcs, u.pdest, u.old_pdest = rn.rename(srcs, inst.dest)
                if needs_cp:
                    u.checkpoint = rn.checkpoint()
                    self.checkpoints += 1
                self.iq.append(u)
                if fu == FU_AGU:
                    e = L.MemEntry(u, kind == isa.STORE, inst.size, inst.signed)
                    u.mem = e
                    self.lsq.append(e)
                    if e.is_store:
                        self.sq_count += 1
                    else:
                        self.lq_count += 1
            self.rob.append(u)
            n += 1
        if n == 0:
            self.stats["dispatch_idle_frontend"] += 1

    # ================================================================ issue / execute
    def _issue(self) -> None:
        cfg = self.cfg
        ready = self.rename.ready
        value = self.rename.value
        budget = cfg.issue_width
        units = [0, cfg.num_alu, cfg.num_branch_units, cfg.num_agu]
        cycle = self.cycle
        keep = []
        for u in self.iq:
            fu = u.fu
            if budget == 0 or units[fu] == 0:
                keep.append(u)
                continue
            ok = True
            for p in u.psrcs:
                if not ready[p]:
                    ok = False
                    break
            if not ok:
                keep.append(u)
                continue
            budget -= 1
            units[fu] -= 1
            u.issue_c = cycle
            inst = u.inst
            ps = u.psrcs
            a = value[ps[0]] if len(ps) > 0 else 0
            b = value[ps[1]] if len(ps) > 1 else 0
            if fu == FU_ALU:
                u.result = alu_op(inst.name)(a, b, inst.imm, u.pc)
                self._schedule(cycle + cfg.alu_latency, u, EV_ALU)
            elif fu == FU_BR:
                self._execute_branch(u, a, b)
                self._schedule(cycle + cfg.branch_latency, u, EV_BR)
            else:
                u.addr = (a + inst.imm) & MASK64
                if inst.kind == isa.STORE:
                    u.result = b & ((1 << (8 * inst.size)) - 1)
                self._schedule(cycle + cfg.agu_latency, u, EV_AGU)
            self.stats["issued"] += 1
        self.iq = keep

    def _schedule(self, when: int, u: Uop, ev: int) -> None:
        lst = self.events.get(when)
        if lst is None:
            self.events[when] = [(u, ev)]
        else:
            lst.append((u, ev))

    @staticmethod
    def _execute_branch(u: Uop, a: int, b: int) -> None:
        inst = u.inst
        pc = u.pc
        kind = inst.kind
        u.result = (pc + 4) & MASK64  # link value (JAL/JALR)
        if kind == isa.BRANCH:
            taken = branch_op(inst.name)(a, b)
            target = (pc + inst.imm) & MASK64
        elif kind == isa.JAL:
            taken = True
            target = (pc + inst.imm) & MASK64
        else:
            taken = True
            target = ((a + inst.imm) & MASK64) & ~1
        u.taken = taken
        nxt = target if taken else (pc + 4) & MASK64
        if taken and target & 3:
            u.trap = TrapInfo(exc.INSTR_MISALIGNED, pc, target)
        u.actual_next = nxt

    # ================================================================ writeback
    def _writeback(self) -> None:
        evs = self.events.pop(self.cycle, None)
        if not evs:
            return
        if len(evs) > 1:
            evs.sort(key=lambda t: t[0].seq)
        rn = self.rename
        for u, ev in evs:
            if u.squashed:
                continue
            if ev == EV_ALU or ev == EV_LOAD:
                if u.pdest:
                    rn.value[u.pdest] = u.result
                    rn.ready[u.pdest] = True
                u.completed = True
                u.complete_c = self.cycle
            elif ev == EV_BR:
                if u.pdest:
                    rn.value[u.pdest] = u.result
                    rn.ready[u.pdest] = True
                u.completed = True
                u.complete_c = self.cycle
                if u.trap is None and u.actual_next != u.pred_next:
                    self._branch_mispredict(u)
            else:
                self._address_ready(u)

    def _data_fault(self, addr: int, size: int, store: bool) -> int | None:
        if addr % size:
            return exc.STORE_MISALIGNED if store else exc.LOAD_MISALIGNED
        if addr < NULL_LIMIT or addr + size > self.mem_size:
            return exc.STORE_ACCESS_FAULT if store else exc.LOAD_ACCESS_FAULT
        if store and addr < DATA_BASE:
            return exc.STORE_ACCESS_FAULT
        return None

    def _address_ready(self, u: Uop) -> None:
        e = u.mem
        addr = u.addr
        cause = self._data_fault(addr, e.size, e.is_store)
        if e.is_store:
            if cause is not None:
                e.fault = True
                u.trap = TrapInfo(cause, u.pc, addr)
            else:
                e.addr = addr
                e.data = u.result
            u.completed = True
            u.complete_c = self.cycle
            if cause is None and "no_mem_dep_check" not in self.faults:
                self._check_memory_order(e)
        else:
            if cause is not None:
                e.fault = True
                e.state = L.FAULT
                u.trap = TrapInfo(cause, u.pc, addr)
                u.completed = True
                u.complete_c = self.cycle
            else:
                e.addr = addr
                e.state = L.READY

    def _check_memory_order(self, st: L.MemEntry) -> None:
        """A store's address is now known: did a younger load read stale data?"""
        seen = False
        for e in self.lsq:
            if not seen:
                seen = e is st
                continue
            if e.is_store or e.state != L.DONE:
                continue
            if L.overlaps(st.addr, st.size, e.addr, e.size) and (e.fwd_seq is None or e.fwd_seq < st.seq):
                self.stats["memory_order_violations"] += 1
                self.wait_table.add(e.uop.pc)
                self._squash(e.seq, e.uop.pc, "mem_dependence")
                return

    # ================================================================ LSQ stage
    def _lsq_stage(self) -> None:
        ports = self.cfg.load_ports
        lsq = self.lsq
        i = 0
        while i < len(lsq) and ports > 0:
            e = lsq[i]
            if not e.is_store and e.state == L.READY:
                if self._try_load(e, i):
                    ports -= 1
            i += 1

    def _try_load(self, e: L.MemEntry, idx: int) -> bool:
        lsq = self.lsq
        la, lsz = e.addr, e.size
        conservative = not self.cfg.mem_dep_speculation or e.uop.pc in self.wait_table
        stale = "stale_forward" in self.faults
        fwd = None
        for j in range(idx - 1, -1, -1):
            s = lsq[j]
            if not s.is_store:
                continue
            if s.addr is None:
                if s.fault:
                    continue
                if conservative:
                    self.stats["load_wait_unknown_store"] += 1
                    return False
                continue
            if L.overlaps(s.addr, s.size, la, lsz):
                if L.contains(s.addr, s.size, la, lsz):
                    fwd = s
                    if not stale:
                        break
                elif not stale:
                    self.stats["load_wait_partial_overlap"] += 1
                    return False
        u = e.uop
        line = la & ~self.l1.offset_mask
        if fwd is not None:
            e.value = L.forward_value(fwd.addr, fwd.data, la, lsz, e.signed)
            e.fwd_seq = fwd.seq
            e.state = L.DONE
            e.line = line
            u.result = e.value
            self._schedule(self.cycle + self.cfg.forward_latency, u, EV_LOAD)
            self.stats["loads_forwarded"] += 1
            return True
        raw = self.l1.try_load(la, lsz)
        if raw is not None:
            if not e.accessed:
                e.accessed = True
                self.l1.stats["load_hits"] += 1
            e.value = L.extend(raw, lsz, e.signed)
            e.fwd_seq = None
            e.state = L.DONE
            e.line = line
            u.result = e.value
            self._schedule(self.cycle + self.hit_latency, u, EV_LOAD)
            return True
        if self.l1.request(line, exclusive=False):
            if not e.accessed:
                e.accessed = True
                self.l1.stats["load_misses"] += 1
            e.state = L.MISS
            e.line = line
            return True
        return False

    # ================================================================ cache listener
    def on_fill(self, line_addr: int) -> None:
        for e in self.lsq:
            if not e.is_store and e.state == L.MISS and e.line == line_addr:
                e.state = L.READY

    def on_line_lost(self, line_addr: int, reason: str) -> None:
        """Another core is about to write the line, or it was evicted.

        Any load that already obtained a value from this line but has not
        retired can no longer be guaranteed to return the value memory holds
        when it retires, so it (and everything younger) is squashed.
        """
        if "no_snoop_squash" in self.faults:
            return
        for e in self.lsq:
            if not e.is_store and e.state == L.DONE and e.line == line_addr:
                self.stats["squash_on_" + reason] += 1
                self._squash(e.seq, e.uop.pc, "snoop_" + reason)
                return

    # ================================================================ recovery
    def _branch_mispredict(self, u: Uop) -> None:
        u.mispredicted = True
        self.stats["recoveries_branch"] += 1
        self._squash(u.seq + 1, u.actual_next, "branch", checkpoint=u.checkpoint)
        if u.pred_info is not None:
            self.pred.recover(u.inst, u.pc, u.pred_info, u.taken)

    def _squash(self, from_seq: int, redirect_pc: int, reason: str, checkpoint=None) -> None:
        """Remove every instruction with seq >= from_seq and refetch at redirect_pc."""
        rn = self.rename
        rob = self.rob
        rat_before = list(rn.rat)
        oldest_info = None
        count = 0
        leak = "no_freelist_recovery" in self.faults
        while rob and rob[-1].seq >= from_seq:
            u = rob.pop()
            u.squashed = True
            count += 1
            if u.pdest:
                rn.rat[u.inst.dest] = u.old_pdest
                if not leak:
                    rn.release(u.pdest)
            if u.checkpoint is not None:
                self.checkpoints -= 1
            if u.pred_info is not None:
                oldest_info = u.pred_info
        if checkpoint is not None:
            if self.config.check_invariants and rn.rat != checkpoint:
                raise InvariantError(f"core {self.id}: RAT after ROB walk differs from branch checkpoint")
            rn.restore_checkpoint(checkpoint)
            if "no_rat_restore" in self.faults:
                rn.rat = rat_before
        if self.iq and self.iq[-1].seq >= from_seq:
            self.iq = [u for u in self.iq if u.seq < from_seq]
        if self.lsq and self.lsq[-1].seq >= from_seq:
            keep = []
            for e in self.lsq:
                if e.seq < from_seq:
                    keep.append(e)
                elif e.is_store:
                    self.sq_count -= 1
                else:
                    self.lq_count -= 1
            self.lsq = keep
        for q in (self.decode_q, self.fetch_q):
            for u in q:
                u.squashed = True
                count += 1
                if oldest_info is None and u.pred_info is not None:
                    oldest_info = u.pred_info
            q.clear()
        if oldest_info is not None:
            self.pred.restore(oldest_info)
        self.fetch_pc = redirect_pc
        self.fetch_blocked = False
        self.stats["squashed"] += count
        if self.tracer is not None and self.tracer.pipeline:
            self.tracer.emit({"c": self.cycle, "core": self.id, "ev": "squash", "reason": reason,
                              "from_seq": from_seq, "redirect": redirect_pc, "count": count})

    # ================================================================ commit
    def _commit(self) -> None:
        cfg = self.cfg
        rob = self.rob
        retired = 0
        stores = 0
        while retired < cfg.commit_width and rob:
            u = rob[0]
            if not u.completed:
                if "ooo_retire" in self.faults and self._faulty_ooo_retire():
                    retired += 1
                    continue
                break
            if u.trap is not None:
                self._take_trap(u)
                return
            kind = u.inst.kind
            if kind == isa.STORE:
                if stores:
                    break
                e = u.mem
                if not self.l1.try_store(e.addr, e.size, e.data):
                    if not e.accessed:
                        e.accessed = True
                        self.l1.stats["store_misses"] += 1
                    self.l1.request(e.addr & ~self.l1.offset_mask, exclusive=True)
                    self.stats["commit_stall_store_cycles"] += 1
                    break
                if not e.accessed:
                    e.accessed = True
                    self.l1.stats["store_hits"] += 1
                stores += 1
            self._retire(u)
            retired += 1
            if kind == isa.ECALL:
                self.exit_code = self.rename.arch_value(10)
                self._squash(u.seq + 1, u.pc, "halt")
                self._halt()
                return
        if retired == 0:
            self.stats["commit_idle_cycles"] += 1

    def _retire(self, u: Uop) -> None:
        self.rob.popleft()
        inst = u.inst
        kind = inst.kind
        self.rename.commit(inst.dest if u.pdest else 0, u.pdest, u.old_pdest)
        if u.checkpoint is not None:
            self.checkpoints -= 1
        e = u.mem
        if e is not None:
            if self.lsq[0] is not e:
                raise InvariantError(f"core {self.id}: retiring memory op is not the LSQ head")
            self.lsq.pop(0)
            if e.is_store:
                self.sq_count -= 1
            else:
                self.lq_count -= 1
        if u.pred_info is not None:
            self.pred.train(inst, u.pc, u.pred_info, u.taken, u.actual_next)
        st = self.stats
        st["retired"] += 1
        st["retired_" + kind] += 1
        if kind == isa.BRANCH:
            if u.mispredicted:
                st["branch_mispredicts"] += 1
        elif kind == isa.JALR and u.mispredicted:
            st["jalr_mispredicts"] += 1
        self.last_retire_cycle = self.cycle
        if self.retire_hook is not None or (self.tracer is not None and self.tracer.retire):
            info = self._retire_info(u)
            if self.retire_hook is not None:
                self.retire_hook(info)
            if self.tracer is not None and self.tracer.retire:
                self.tracer.retire_event(info, u)

    def _retire_info(self, u: Uop) -> RetireInfo:
        inst = u.inst
        r = RetireInfo(self.id, self.cycle, u.pc, inst.raw)
        if u.pdest:
            r.dest = inst.dest
            r.value = self.rename.value[u.pdest]
        e = u.mem
        if e is not None:
            r.mem_addr = e.addr
            r.mem_size = e.size
            if e.is_store:
                r.store_value = e.data
            else:
                r.load_value = e.value
        if inst.kind == isa.ECALL:
            r.halted = True
        return r

    def _take_trap(self, u: Uop) -> None:
        if "exception_commits_younger" in self.faults:
            for v in list(self.rob)[1:]:
                if not v.completed or v.trap is not None:
                    break
                if v.pdest:
                    self.rename.retire_rat[v.inst.dest] = v.pdest
                if v.mem is not None and v.mem.is_store:
                    self.l1.try_store(v.mem.addr, v.mem.size, v.mem.data)
        self.trap = u.trap
        self.stats["traps"] += 1
        if self.retire_hook is not None or (self.tracer is not None and self.tracer.retire):
            r = RetireInfo(self.id, self.cycle, u.pc, u.inst.raw)
            r.trap = u.trap
            r.halted = True
            if self.retire_hook is not None:
                self.retire_hook(r)
            if self.tracer is not None and self.tracer.retire:
                self.tracer.retire_event(r, u)
        self._squash(u.seq, u.pc, "trap")
        self._halt()

    def _faulty_ooo_retire(self) -> bool:
        """FAULT 'ooo_retire': retire a completed ALU op past an incomplete head."""
        for v in self.rob:
            if v.completed and v.trap is None and v.fu == FU_ALU:
                self.rob.remove(v)
                if v.pdest:
                    self.rename.retire_rat[v.inst.dest] = v.pdest
                self.stats["retired"] += 1
                self.last_retire_cycle = self.cycle
                if self.retire_hook is not None:
                    self.retire_hook(self._retire_info(v))
                return True
        return False

    def _halt(self) -> None:
        self.halted = True
        self.halt_cycle = self.cycle
        self.fetch_q.clear()
        self.decode_q.clear()
        self.events.clear()

    # ================================================================ inspection
    def arch_regs(self) -> list[int]:
        return self.rename.arch_regs()

    def check_invariants(self) -> None:
        """Structural invariants of the speculative state (debug mode)."""
        rn = self.rename
        prev = -1
        for u in self.rob:
            if u.seq <= prev:
                raise InvariantError(f"core {self.id}: ROB not in program order")
            prev = u.seq
        if len(self.rob) > self.cfg.rob_size:
            raise InvariantError(f"core {self.id}: ROB over capacity")
        rob_seqs = {u.seq for u in self.rob}
        for u in self.iq:
            if u.seq not in rob_seqs:
                raise InvariantError(f"core {self.id}: IQ entry {u.seq} not in ROB")
        prev = -1
        for e in self.lsq:
            if e.seq <= prev or e.seq not in rob_seqs:
                raise InvariantError(f"core {self.id}: LSQ out of order or orphaned")
            prev = e.seq
        if sum(1 for e in self.lsq if e.is_store) != self.sq_count or \
                sum(1 for e in self.lsq if not e.is_store) != self.lq_count:
            raise InvariantError(f"core {self.id}: LSQ occupancy counters wrong")
        if sum(1 for u in self.rob if u.checkpoint is not None) != self.checkpoints:
            raise InvariantError(f"core {self.id}: checkpoint counter wrong")
        # Speculative RAT == retirement RAT + in-flight renames, in order.
        rat = list(rn.retire_rat)
        live = [p for p in rn.retire_rat[1:]]
        for u in self.rob:
            if u.pdest:
                if rat[u.inst.dest] != u.old_pdest:
                    raise InvariantError(f"core {self.id}: old_pdest of seq {u.seq} inconsistent")
                rat[u.inst.dest] = u.pdest
                live.append(u.pdest)
        if rat != rn.rat:
            raise InvariantError(f"core {self.id}: speculative RAT inconsistent with ROB")
        # Every physical register (except p0) is either free or live, exactly once.
        free = rn.free_set()
        everything = sorted(live + free)
        if everything != list(range(1, rn.num_pregs)):
            raise InvariantError(f"core {self.id}: physical register leak or double allocation")

    def describe_head(self) -> str:
        if not self.rob:
            return "ROB empty"
        u = self.rob[0]
        return (f"head seq={u.seq} pc=0x{u.pc:x} {isa.disassemble(u.inst, u.pc)} completed={u.completed} "
                f"mem_state={getattr(u.mem, 'state', None)}")


__all__ = ["Core", "Uop", "RetireInfo", "InvariantError", "RenameError"]
