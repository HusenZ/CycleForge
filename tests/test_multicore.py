"""Cross-core communication, synchronisation and cache invalidation.

Every run co-simulates: the reference interpreter is stepped in the
simulator's global retirement order, so each retired load is checked against
the sequentially consistent value at that point.
"""
import pytest

from cycleforge import SimConfig
from helpers import asm, example, run_sim

MC = [
    ("mc_parallel_sum", 4, "total", 392960),
    ("mc_peterson", 2, "counter", 100),
    ("mc_bakery", 4, "counter", 40),
    ("mc_token_ring", 4, "acc", 200),
    ("mc_spsc_queue", 2, "result", 20100),
]


@pytest.mark.parametrize("name,cores,symbol,expected", MC, ids=[m[0] for m in MC])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_multicore_programs(name, cores, symbol, expected, seed):
    prog = example(name)
    cfg = SimConfig(seed=seed, max_start_delay=150).with_memory(latency_jitter=6)
    sim = run_sim(prog, cores=cores, config=cfg, invariants=(seed == 0))
    assert sim.read_mem(prog.symbol(symbol)) == expected
    assert sim.cosim_checked == sim.result.retired + sum(1 for c in sim.cores if c.trap)


@pytest.mark.parametrize("cores", [1, 2, 3, 4])
def test_spsc_queue_with_idle_extra_cores(cores):
    prog = example("mc_spsc_queue")
    if cores == 1:
        # the consumer never runs; the producer fills the queue and spins
        from cycleforge import Simulator
        sim = Simulator(prog, SimConfig(num_cores=1))
        res = sim.run(max_cycles=3000)
        assert not res.finished
        return
    sim = run_sim(prog, cores=cores)
    assert sim.read_mem(prog.symbol("result")) == 20100


INVALIDATE = """
_start:
    la s0, x
    la s1, ready
    la s2, done
    bnez a0, reader
    ld t2, 0(s0)             # writer also caches x: both copies end up Shared
writer:
    ld t0, 0(s1)
    beqz t0, writer          # wait until the reader has cached x
    li t1, 42
    sd t1, 0(s0)             # BusUpgr: must invalidate the reader's Shared copy
    li t1, 1
    sd t1, 0(s2)
    ecall
reader:
    ld a1, 0(s0)             # cache x (value 0)
    li t1, 1
    sd t1, 0(s1)
wait:
    ld t0, 0(s2)
    beqz t0, wait
    ld a2, 0(s0)             # must observe 42, not the stale cached 0
    ecall
.data
.balign 64
x: .dword 0
.balign 64
ready: .dword 0
.balign 64
done: .dword 0
"""


@pytest.mark.parametrize("seed", range(4))
def test_cache_invalidation_prevents_stale_reads(seed):
    prog = asm(INVALIDATE)
    sim = run_sim(prog, cores=2, config=SimConfig(seed=seed, max_start_delay=100), invariants=True)
    assert sim.regs(1)[11] == 0 and sim.regs(1)[12] == 42
    assert sim.cores[1].l1.stats["invalidations_received"] >= 1
    assert sim.mem.stats["invalidations"] >= 1 and sim.mem.stats["txn_BusUpgr"] >= 1


def test_coherence_traffic_statistics():
    prog = example("mc_token_ring")
    sim = run_sim(prog, cores=4)
    b = sim.mem.stats
    assert b["txn_BusRd"] > 0 and b["txn_BusUpgr"] + b["txn_BusRdX"] > 0
    assert b["invalidations"] > 0 and b["cache_to_cache_transfers"] > 0 and b["flushes"] > 0
    assert sim.result.stats["coherence_messages"] > 0
    # Each hop the next hart's mailbox line moves between caches.
    assert b["cache_to_cache_transfers"] >= 4 * 20


def test_false_sharing_generates_traffic():
    prog = example("mc_parallel_sum")
    sim = run_sim(prog, cores=4)
    assert sim.mem.stats["invalidations"] >= 3   # four harts write one 'partial' line


def test_halted_core_still_supplies_dirty_data():
    prog = asm("""
    _start:
        la s0, x
        la s1, flag
        bnez a0, consumer
        li t0, 1234
        sd t0, 0(s0)         # core 0 holds x in M ...
        li t0, 1
        sd t0, 0(s1)
        ecall                # ... and halts
    consumer:
        ld t0, 0(s1)
        beqz t0, consumer
        ld a1, 0(s0)         # served cache-to-cache from the halted core
        ecall
    .data
    .balign 64
    x: .dword 0
    .balign 64
    flag: .dword 0
    """)
    sim = run_sim(prog, cores=2, invariants=True)
    assert sim.regs(1)[11] == 1234
