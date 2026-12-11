"""MESI state transitions, data movement and invalidation, driven directly
through the memory system (no cores)."""
import random

import pytest

from cycleforge.config import SimConfig
from cycleforge.memory.cache import E, I, M, S, CacheListener
from cycleforge.memory.coherence import CoherenceError, MemorySystem

LINE = 0x10000


class Recorder(CacheListener):
    def __init__(self):
        self.lost = []
        self.fills = []

    def on_line_lost(self, line_addr, reason):
        self.lost.append((line_addr, reason))

    def on_fill(self, line_addr):
        self.fills.append(line_addr)


def make(cores=3, faults=frozenset(), **cache):
    cfg = SimConfig(num_cores=cores, faults=frozenset(faults))
    if cache:
        cfg = cfg.with_cache(**cache)
    image = bytearray(cfg.memory.mem_size)
    image[LINE:LINE + 8] = (0x1111).to_bytes(8, "little")
    ms = MemorySystem(cfg, image, random.Random(0))
    recs = []
    for c in ms.caches:
        r = Recorder()
        c.listener = r
        recs.append(r)
    ms.cycle_count = 0
    return ms, recs


def settle(ms, max_cycles=1000):
    """Tick until every request has completed."""
    for _ in range(max_cycles):
        ms.tick(ms.cycle_count)
        ms.cycle_count += 1
        if not ms.pending_requests() and all(not c.mshrs for c in ms.caches):
            ms.check_invariants()
            return
    raise AssertionError("bus did not drain")


def states(ms, line=LINE):
    return [c.state(line) for c in ms.caches]


def load(ms, core, addr=LINE, size=8):
    c = ms.caches[core]
    v = c.try_load(addr, size)
    if v is None:
        assert c.request(addr & ~63, exclusive=False)
        settle(ms)
        v = c.try_load(addr, size)
    return v


def store(ms, core, value, addr=LINE, size=8):
    c = ms.caches[core]
    for _ in range(3):
        if c.try_store(addr, size, value):
            ms.check_invariants()
            return
        assert c.request(addr & ~63, exclusive=True)
        settle(ms)
    raise AssertionError("store never obtained write permission")


def test_full_mesi_walk():
    ms, recs = make()
    assert states(ms) == [I, I, I]
    assert load(ms, 0) == 0x1111                 # BusRd, nobody else -> E
    assert states(ms) == [E, I, I]
    assert load(ms, 1) == 0x1111                 # BusRd, E owner -> both S
    assert states(ms) == [S, S, I]
    store(ms, 0, 0x2222)                         # BusUpgr: S -> M, other S -> I
    assert states(ms) == [M, I, I]
    assert recs[1].lost == [(LINE, "invalidate")]
    assert ms.memory[LINE] == 0x11               # memory is stale while core 0 holds M
    assert ms.coherent_read(LINE, 8) == 0x2222
    assert load(ms, 2) == 0x2222                 # BusRd: M owner flushes, M -> S
    assert states(ms) == [S, I, S]
    assert int.from_bytes(ms.memory[LINE:LINE + 8], "little") == 0x2222
    store(ms, 1, 0x3333)                         # BusRdX from I: everyone else invalidated
    assert states(ms) == [I, M, I]
    assert load(ms, 0) == 0x3333                 # c2c transfer from M owner
    assert states(ms) == [S, S, I]
    b = ms.stats
    assert b["txn_BusRd"] == 4 and b["txn_BusUpgr"] == 1 and b["txn_BusRdX"] == 1
    assert b["invalidations"] == 3 and b["flushes"] == 2
    assert b["cache_to_cache_transfers"] == 3


def test_exclusive_silent_upgrade():
    ms, _ = make()
    load(ms, 0)
    before = dict(ms.stats)
    assert ms.caches[0].try_store(LINE, 8, 0x55)  # E -> M without a bus transaction
    assert states(ms) == [M, I, I]
    assert dict(ms.stats) == before
    ms.check_invariants()


def test_dirty_eviction_writes_back():
    # direct-mapped, 2 sets: lines 0x10000 and 0x10080 conflict
    ms, recs = make(cores=1, size=128, assoc=1)
    store(ms, 0, 0xABCD)
    assert states(ms) == [M]
    load(ms, 0, LINE + 128)
    assert states(ms) == [I]
    assert recs[0].lost == [(LINE, "evict")]
    assert int.from_bytes(ms.memory[LINE:LINE + 8], "little") == 0xABCD
    assert ms.stats["writebacks"] == 1
    assert load(ms, 0) == 0xABCD


def test_lru_replacement():
    ms, recs = make(cores=1, size=128, assoc=2)  # one set, two ways
    load(ms, 0, LINE)
    load(ms, 0, LINE + 64)
    load(ms, 0, LINE)            # LINE is now most recently used
    load(ms, 0, LINE + 128)      # evicts LINE + 64
    assert recs[0].lost == [(LINE + 64, "evict")]


def test_round_robin_arbitration_and_mshr_merge():
    ms, _ = make()
    c0, c1 = ms.caches[0], ms.caches[1]
    assert c0.request(LINE, False) and c0.request(LINE, False)  # second one merges
    assert c0.stats["mshr_merges"] == 1
    assert c1.request(LINE + 64, False)
    assert c0.request(LINE + 128, False)
    order = []
    orig = ms._complete

    def spy(txn, cycle):
        order.append(txn.core)
        orig(txn, cycle)
    ms._complete = spy
    settle(ms)
    assert order == [0, 1, 0]


def test_mshr_limit():
    ms, _ = make(cores=1, mshrs=2)
    c = ms.caches[0]
    assert c.request(LINE, False) and c.request(LINE + 64, False)
    assert not c.request(LINE + 128, False)


def test_fault_no_invalidate_sharers_is_detected():
    ms, _ = make(faults={"no_invalidate_sharers"})
    load(ms, 0)
    load(ms, 1)
    with pytest.raises(CoherenceError):
        store(ms, 0, 0x9999)


def test_fault_wrong_exclusive_is_detected():
    ms, _ = make(faults={"wrong_mesi_exclusive"})
    load(ms, 0)
    c1 = ms.caches[1]
    c1.request(LINE, False)
    with pytest.raises(CoherenceError):
        settle(ms)


def test_stale_data_visible_with_fault():
    """Without invalidation a sharer keeps reading the old value."""
    ms, _ = make(faults={"no_invalidate_sharers"})
    load(ms, 0)
    load(ms, 1)
    c0 = ms.caches[0]
    c0.request(LINE, True)
    for _ in range(100):
        ms.tick(ms.cycle_count)
        ms.cycle_count += 1
    assert c0.try_store(LINE, 8, 0x7777)
    assert ms.caches[1].try_load(LINE, 8) == 0x1111  # stale!
