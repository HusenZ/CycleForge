"""Random differential testing: simulator vs reference on generated programs.

Single-core programs are checked under aggressive configurations (random
branch predictor, tiny ROB/queues/register file, tiny caches).  Multicore
programs race freely on one shared buffer; because the co-simulation drives
the reference in the simulator's retirement order, every retired load is
checked against the sequentially consistent value, whatever the race.
"""
import random

import pytest

from cycleforge import SimConfig, assemble
from fuzzgen import random_program
from helpers import assert_matches_reference, run_ref, run_sim

CONFIGS = [
    SimConfig(),
    SimConfig().with_core(predictor="random"),
    SimConfig().with_core(rob_size=8, iq_size=4, lq_size=3, sq_size=2, num_pregs=40, predictor="random"),
    SimConfig().with_cache(size=128, assoc=1, line_size=32, mshrs=2),
    SimConfig().with_core(mem_dep_speculation=False, predictor="static"),
]


@pytest.mark.parametrize("seed", range(80))
def test_random_single_core(seed):
    rng = random.Random(seed)
    prog = assemble(random_program(rng, body_len=rng.randint(30, 80), iters=rng.randint(4, 20),
                                   trap=rng.random() < 0.25))
    cfg = CONFIGS[seed % len(CONFIGS)]
    sim = run_sim(prog, config=cfg, invariants=seed % 2 == 0)
    assert_matches_reference(sim, run_ref(prog))


@pytest.mark.parametrize("seed", range(48))
def test_random_racy_multicore(seed):
    rng = random.Random(1000 + seed)
    cores = 2 + seed % 3
    prog = assemble(random_program(rng, body_len=rng.randint(20, 50), iters=rng.randint(5, 15)))
    cfg = SimConfig(seed=seed, max_start_delay=rng.choice([0, 50, 200])).with_memory(latency_jitter=8)
    if seed % 4 == 1:
        cfg = cfg.with_cache(size=256, assoc=2, line_size=32)
    if seed % 4 == 2:
        cfg = cfg.with_core(predictor="random", rob_size=16)
    sim = run_sim(prog, cores=cores, config=cfg, invariants=seed % 3 == 0)
    assert sim.cosim_checked == sim.result.retired
