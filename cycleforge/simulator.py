"""Multicore simulator: cores + shared memory system, advanced cycle by cycle.

Each cycle: the memory system ticks first (a bus transaction may complete
and grant the next), then cores 0..N-1 tick in order.  The global order of
retirements -- (cycle, core id, order within the core) -- is the order in
which the co-simulation drives the reference interpreter; under the
documented SC memory model every retired instruction must produce exactly
the reference result at that point.
"""
from __future__ import annotations

import random

from .config import SimConfig
from .core.core import Core, RetireInfo
from .memory.coherence import MemorySystem
from .program import Program
from .reference import ReferenceMachine
from .stats import collect_stats


class SimulationError(RuntimeError):
    pass


class DeadlockError(SimulationError):
    pass


class CosimMismatch(SimulationError):
    pass


class SimResult:
    def __init__(self, sim: "Simulator", finished: bool):
        self.cycles = sim.cycle
        self.finished = finished  # every core halted (ECALL or trap)
        self.cores = sim.cores
        self.stats = collect_stats(sim)

    @property
    def retired(self) -> int:
        return sum(c.stats["retired"] for c in self.cores)

    @property
    def ipc(self) -> float:
        return self.retired / self.cycles if self.cycles else 0.0


class Simulator:
    def __init__(self, program: Program, config: SimConfig | None = None, tracer=None):
        config = config or SimConfig()
        config.validate()
        self.program = program
        self.config = config
        self.tracer = tracer
        n = config.num_cores
        seed = config.seed
        # Independent, string-seeded streams (string seeding is deterministic
        # across processes, unlike hash()).
        delay_rng = random.Random(f"cycleforge:{seed}:start")
        self.start_delays = [delay_rng.randint(0, config.max_start_delay) if config.max_start_delay else 0
                             for _ in range(n)]
        image = program.initial_memory(config.memory.mem_size, n)
        self.mem = MemorySystem(config, image, random.Random(f"cycleforge:{seed}:mem"), tracer)
        hook = self._cosim_check if config.cosim else None
        self.cores = [Core(i, config, program, self.mem.caches[i], random.Random(f"cycleforge:{seed}:pred:{i}"),
                           self.start_delays[i], tracer, hook) for i in range(n)]
        self.ref = ReferenceMachine(program, n, config.memory.mem_size) if config.cosim else None
        self.cycle = 0
        self.cosim_checked = 0

    # ---------------------------------------------------------------- running
    def step(self) -> None:
        c = self.cycle
        for core in self.cores:
            core.cycle = c
        self.mem.tick(c)
        for core in self.cores:
            core.tick(c)
        if self.config.check_invariants:
            self.mem.check_invariants()
            for core in self.cores:
                if not core.halted:
                    core.check_invariants()
        self.cycle = c + 1

    def all_halted(self) -> bool:
        return all(core.halted for core in self.cores)

    def run(self, max_cycles: int | None = None) -> SimResult:
        limit = self.config.max_cycles if max_cycles is None else max_cycles
        dl = self.config.deadlock_cycles
        while not self.all_halted():
            if self.cycle >= limit:
                return SimResult(self, finished=False)
            self.step()
            if self.cycle % 1024 == 0:
                for core in self.cores:
                    if not core.halted and self.cycle - max(core.last_retire_cycle, core.start_delay) > dl:
                        raise DeadlockError(
                            f"core {core.id}: no instruction retired for {dl} cycles "
                            f"(cycle {self.cycle}); {core.describe_head()}")
        if self.ref is not None:
            self._cosim_final()
        return SimResult(self, finished=True)

    # ---------------------------------------------------------------- co-simulation
    def _cosim_check(self, r: RetireInfo) -> None:
        ref = self.ref
        h = ref.harts[r.core]
        where = f"core {r.core} cycle {r.cycle} pc=0x{r.pc:x}"
        if h.halted:
            raise CosimMismatch(f"{where}: simulator retired an instruction after the reference hart halted")
        rec = ref.step(r.core)
        self.cosim_checked += 1
        if rec.pc != r.pc:
            raise CosimMismatch(f"{where}: reference executed pc=0x{rec.pc:x} next")
        if r.trap is not None or rec.trap is not None:
            if r.trap != rec.trap:
                raise CosimMismatch(f"{where}: trap mismatch sim={r.trap} ref={rec.trap}")
            return
        if rec.raw != r.raw:
            raise CosimMismatch(f"{where}: instruction word mismatch")
        if (rec.rd or 0) != r.dest or (rec.rd and rec.rd_value != r.value):
            raise CosimMismatch(f"{where}: register write sim=x{r.dest}={r.value!r} "
                                f"ref=x{rec.rd}={rec.rd_value!r}")
        if (rec.store_value, rec.mem_addr if rec.store_value is not None else None) != \
                (r.store_value, r.mem_addr if r.store_value is not None else None):
            raise CosimMismatch(f"{where}: store mismatch sim={r.mem_addr}<-{r.store_value} "
                                f"ref={rec.mem_addr}<-{rec.store_value}")
        if rec.load_value is not None and (rec.mem_addr != r.mem_addr or rec.load_value != r.load_value):
            raise CosimMismatch(f"{where}: load mismatch at 0x{rec.mem_addr:x}: sim={r.load_value!r} "
                                f"ref={rec.load_value!r} (memory-model violation or forwarding bug)")
        if rec.halted != r.halted:
            raise CosimMismatch(f"{where}: halt mismatch")

    def _cosim_final(self) -> None:
        for core, h in zip(self.cores, self.ref.harts):
            if not h.halted:
                raise CosimMismatch(f"core {core.id} halted but reference hart did not")
            if core.arch_regs() != h.regs:
                raise CosimMismatch(f"core {core.id}: final register file differs from reference")
            if core.trap != h.trap:
                raise CosimMismatch(f"core {core.id}: trap {core.trap} != reference {h.trap}")
        if self.memory_image() != self.reference_image(self.ref):
            raise CosimMismatch("final memory image differs from reference")

    # ---------------------------------------------------------------- inspection
    def memory_image(self) -> bytes:
        """Architecturally visible memory: main memory overlaid with M lines."""
        img = bytearray(self.mem.memory)
        ls = self.mem.line_size
        for c in self.mem.caches:
            for la, ln in c.lines.items():
                if ln.state == "M":
                    img[la:la + ls] = ln.data
        return bytes(img)

    @staticmethod
    def reference_image(ref: ReferenceMachine) -> bytes:
        img = bytearray(ref.mem.base)
        for a, v in ref.mem.overlay.items():
            img[a] = v
        return bytes(img)

    def read_mem(self, addr: int, size: int = 8) -> int:
        return self.mem.coherent_read(addr, size)

    def regs(self, core: int) -> list[int]:
        return self.cores[core].arch_regs()


def simulate(program: Program, config: SimConfig | None = None, tracer=None,
             max_cycles: int | None = None) -> tuple[Simulator, SimResult]:
    sim = Simulator(program, config, tracer)
    result = sim.run(max_cycles)
    return sim, result
