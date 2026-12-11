"""Mutation testing: deliberately incorrect mechanisms must be caught.

Each fault in ``SimConfig.faults`` (see ``cycleforge/config.py``) breaks one
mechanism.  For every fault there is a scenario that passes with the correct
implementation (the control) and fails with the fault, detected by the normal
checking machinery: co-simulation, final-state comparison with the reference
interpreter, the SC litmus outcome check, the invariant checker, the
retirement-map consistency check or the deadlock watchdog.
"""
from dataclasses import replace

import pytest

from cycleforge import CosimMismatch, DeadlockError, SimConfig, Simulator
from cycleforge.config import KNOWN_FAULTS
from cycleforge.core.core import InvariantError
from cycleforge.core.rename import RenameError
from cycleforge.litmus import LITMUS_TESTS, allowed_outcomes, litmus_config, run_litmus
from cycleforge.memory.coherence import CoherenceError
from helpers import asm, assert_matches_reference, example, run_ref
from test_multicore import INVALIDATE
from test_pipeline import MEMDEP, OOO_PROGRAM

DETECTED = (CosimMismatch, DeadlockError, InvariantError, RenameError, CoherenceError, AssertionError)

STALE_FORWARD = asm("""
_start:
    la s0, buf
    li t0, 1
    li t1, 2
    sd t0, 0(s0)
    sd t1, 0(s0)
    ld a0, 0(s0)          # must forward from the younger store (2)
    ecall
.data
buf: .dword 0
""")


def _single(prog, cfg):
    """Run and compare with the reference; raises on any detected error."""
    sim = Simulator(prog, cfg)
    res = sim.run()
    assert res.finished, "did not finish"
    assert_matches_reference(sim, run_ref(prog))
    return sim


def _multi(prog, cores, expected_symbol, expected, cfg):
    sim = Simulator(prog, replace(cfg, num_cores=cores))
    res = sim.run(max_cycles=60_000)
    assert res.finished, "did not finish (livelock)"
    assert sim.read_mem(prog.symbol(expected_symbol)) == expected, "wrong shared-memory result"
    return sim


# (fault, scenario name, runner, list of check modes)
SCENARIOS = {
    "no_rat_restore": ("bubble sort, random predictor",
                       lambda cfg: _single(example("bubble_sort"), cfg.with_core(predictor="random"))),
    "no_freelist_recovery": ("bubble sort, random predictor",
                             lambda cfg: _single(example("bubble_sort"), replace(
                                 cfg.with_core(predictor="random"), deadlock_cycles=4000))),
    "ooo_retire": ("load miss followed by independent ALU ops", lambda cfg: _single(asm(OOO_PROGRAM), cfg)),
    "exception_commits_younger": ("load access fault with executed younger work",
                                  lambda cfg: _single(example("exception_load_fault"), cfg)),
    "no_mem_dep_check": ("store with late address, younger aliasing load", lambda cfg: _single(asm(MEMDEP), cfg)),
    "stale_forward": ("two stores to one address, then a load", lambda cfg: _single(STALE_FORWARD, cfg)),
    "no_snoop_squash": ("Peterson lock (needs SC)",
                        lambda cfg: _multi(example("mc_peterson"), 2, "counter", 100, cfg)),
    "no_invalidate_sharers": ("token ring",
                              lambda cfg: _multi(example("mc_token_ring"), 4, "acc", 200, cfg)),
    "wrong_mesi_exclusive": ("bakery lock",
                             lambda cfg: _multi(example("mc_bakery"), 4, "counter", 40, cfg)),
}


def test_every_fault_has_a_scenario():
    assert set(SCENARIOS) == KNOWN_FAULTS


@pytest.mark.parametrize("fault", sorted(SCENARIOS))
def test_control_passes_without_fault(fault):
    _, run = SCENARIOS[fault]
    run(SimConfig(cosim=True))


@pytest.mark.parametrize("fault", sorted(SCENARIOS))
def test_fault_caught_by_cosimulation(fault):
    _, run = SCENARIOS[fault]
    with pytest.raises(DETECTED):
        run(SimConfig(cosim=True, faults=frozenset([fault])))


# Faults whose wrong behaviour is visible in the final architectural state or
# the program result even without per-instruction co-simulation.
FINAL_STATE_DETECTABLE = ["no_rat_restore", "no_freelist_recovery", "exception_commits_younger",
                          "no_mem_dep_check", "stale_forward", "no_invalidate_sharers", "wrong_mesi_exclusive"]


@pytest.mark.parametrize("fault", FINAL_STATE_DETECTABLE)
def test_fault_caught_without_cosimulation(fault):
    _, run = SCENARIOS[fault]
    with pytest.raises(DETECTED):
        run(SimConfig(cosim=False, faults=frozenset([fault])))


@pytest.mark.parametrize("fault,expected", [
    ("no_rat_restore", InvariantError),
    ("no_freelist_recovery", InvariantError),
    ("no_invalidate_sharers", CoherenceError),
    ("wrong_mesi_exclusive", CoherenceError),
])
def test_fault_caught_by_invariant_checker(fault, expected):
    _, run = SCENARIOS[fault]
    with pytest.raises(expected):
        run(SimConfig(check_invariants=True, faults=frozenset([fault])))


@pytest.mark.parametrize("fault", ["no_invalidate_sharers", "wrong_mesi_exclusive"])
def test_coherence_faults_expose_stale_data(fault):
    prog = asm(INVALIDATE)
    stale = 0
    for seed in range(4):
        sim = Simulator(prog, SimConfig(num_cores=2, seed=seed, max_start_delay=100, faults=frozenset([fault])))
        sim.run(max_cycles=30_000)
        stale += sim.regs(1)[12] != 42
    assert stale >= 1


@pytest.mark.parametrize("name", ["SB", "MP+delay", "R", "SB4"])
def test_snoop_squash_fault_caught_by_litmus(name):
    """Without squashing on invalidation, loads that ran ahead of older
    instructions return stale values: SC-forbidden outcomes appear."""
    t = LITMUS_TESTS[name].variant(True)
    allowed = allowed_outcomes(t)
    cfg = replace(litmus_config(t.num_harts), faults=frozenset(["no_snoop_squash"]))
    hist = run_litmus(t, range(100), cfg)
    assert any(o not in allowed for o in hist), f"fault not exposed: {dict(hist)}"
    correct = run_litmus(t, range(100))
    assert all(o in allowed for o in correct)
