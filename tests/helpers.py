"""Shared helpers for the test suite."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cycleforge import SimConfig, Simulator, assemble, load_program
from cycleforge.reference import ReferenceMachine

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def example(name: str):
    return load_program(EXAMPLES / f"{name}.s")


def asm(src: str):
    return assemble(src, source="<test>")


def run_sim(program, cores: int = 1, cosim: bool = True, invariants: bool = False,
            config: SimConfig | None = None, **kw) -> Simulator:
    cfg = config or SimConfig()
    cfg = replace(cfg, num_cores=cores, cosim=cosim, check_invariants=invariants, **kw)
    sim = Simulator(program, cfg)
    res = sim.run()
    assert res.finished, "simulation hit the cycle limit"
    sim.result = res
    return sim


def run_ref(program, cores: int = 1) -> ReferenceMachine:
    m = ReferenceMachine(program, cores)
    m.run()
    return m


def assert_matches_reference(sim: Simulator, ref: ReferenceMachine) -> None:
    """Architectural state comparison (registers, traps, exit codes, memory)."""
    for i, h in enumerate(ref.harts):
        core = sim.cores[i]
        assert core.halted
        assert core.trap == h.trap, f"core {i}: trap {core.trap} != {h.trap}"
        assert core.exit_code == h.exit_code, f"core {i}: exit {core.exit_code} != {h.exit_code}"
        assert sim.regs(i) == h.regs, f"core {i}: registers differ"
    assert sim.memory_image() == Simulator.reference_image(ref), "memory differs"
