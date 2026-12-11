"""Example programs: simulator == reference == independently computed values."""
import pytest

from cycleforge import SimConfig
from helpers import assert_matches_reference, example, run_ref, run_sim

M64 = (1 << 64) - 1


def _fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _bubble():
    x, vals = 0x9E3779B97F4A7C15, []
    for _ in range(48):
        x ^= (x << 13) & M64
        x ^= x >> 7
        x ^= (x << 17) & M64
        vals.append(x)
    vals.sort()
    h = 0
    for v in vals[:-1]:
        h ^= v
        h = ((h << 1) | (h >> 63)) & M64
    return h ^ vals[-1]


def _matmul():
    A = [[i + j + 1 for j in range(8)] for i in range(8)]
    B = [[((i + 2 * j) & 7) + 1 for j in range(8)] for i in range(8)]
    return sum(A[i][k] * B[k][j] for i in range(8) for j in range(8) for k in range(8))


def _primes(n):
    return sum(1 for k in range(2, n) if all(k % d for d in range(2, int(k ** 0.5) + 1)))


EXPECTED = {
    "fibonacci": _fib(89) & M64,
    "fib_recursive": _fib(15),
    "bubble_sort": _bubble(),
    "matmul": _matmul(),
    "sieve": _primes(2048),
    "alu_mix": None,      # checked against the reference only
    "memory_ops": None,
}

CONFIGS = {
    "default": SimConfig(),
    "narrow": SimConfig().with_core(fetch_width=1, decode_width=1, rename_width=1, issue_width=1,
                                    commit_width=1, num_alu=1, num_agu=1, load_ports=1),
    "tiny-backend": SimConfig().with_core(rob_size=6, iq_size=3, lq_size=2, sq_size=2, num_pregs=40,
                                          max_branch_checkpoints=2),
    "random-predictor": SimConfig().with_core(predictor="random"),
    "tiny-cache": SimConfig().with_cache(size=256, assoc=2, line_size=32, mshrs=1),
    "slow-memory": SimConfig().with_memory(memory_latency=200, c2c_latency=90, upgrade_latency=30),
}


@pytest.mark.parametrize("cfg_name", list(CONFIGS))
@pytest.mark.parametrize("name", list(EXPECTED))
def test_example_matches_reference(name, cfg_name):
    prog = example(name)
    ref = run_ref(prog)
    if EXPECTED[name] is not None:
        assert ref.harts[0].exit_code == EXPECTED[name]   # reference vs Python
    sim = run_sim(prog, config=CONFIGS[cfg_name])          # cosim: every retirement
    assert_matches_reference(sim, ref)                      # final architectural state


def test_tiny_cache_causes_evictions():
    sim = run_sim(example("bubble_sort"), config=CONFIGS["tiny-cache"])
    l1 = sim.cores[0].l1.stats
    assert l1["evictions"] > 0 and l1["dirty_evictions"] > 0 and sim.mem.stats["writebacks"] > 0


def test_sorted_array_in_memory():
    prog = example("bubble_sort")
    sim = run_sim(prog)
    base = prog.symbol("array")
    vals = [sim.read_mem(base + 8 * i) for i in range(48)]
    assert vals == sorted(vals) and sim.regs(0)[11] == 1
