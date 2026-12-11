"""Shared memory subsystem: snooping bus, MESI protocol and main memory.

Model
-----
* One **atomic split-free bus**: at most one coherence transaction is in
  flight.  A transaction is granted, occupies the bus for its latency and
  then takes effect *atomically* in its completion cycle (snoops, data
  transfer, state changes in every cache).  Atomicity is what makes the
  protocol race-free: no other transaction can observe an intermediate state.
* Requests are queued per core (FIFO) and granted round-robin across cores.
* Two request types come from the L1s:

  ``GetS`` (load miss)  -> **BusRd**.  An M owner supplies the data, writes it
  back to memory (flush) and drops to S; an E owner drops to S.  The requester
  gets E if no other cache had the line, else S.

  ``GetM`` (store at commit without write permission) -> **BusUpgr** if the
  requester holds S (other S copies are invalidated, no data moves) or
  **BusRdX** if it holds nothing (an M owner supplies the data; every other
  copy is invalidated).  The requester ends in M.

* Installing a line may evict an LRU victim; a Modified victim is written back
  and the bus stays busy for ``writeback_latency`` extra cycles.

Latency of a transaction is chosen when it is granted: ``c2c_latency`` when a
cache owns the line in M/E, ``upgrade_latency`` for an upgrade, otherwise
``memory_latency``; plus optional seeded jitter.
"""
from __future__ import annotations

import random
from collections import Counter, deque

from ..config import SimConfig
from .cache import E, I, M, S, L1Cache


class BusTxn:
    __slots__ = ("core", "line", "kind", "enq_cycle", "grant_cycle", "done_cycle")

    def __init__(self, core, line, kind, enq_cycle, grant_cycle, done_cycle):
        self.core = core
        self.line = line
        self.kind = kind
        self.enq_cycle = enq_cycle
        self.grant_cycle = grant_cycle
        self.done_cycle = done_cycle


class CoherenceError(AssertionError):
    pass


class MemorySystem:
    def __init__(self, config: SimConfig, image: bytearray, rng: random.Random, tracer=None):
        self.config = config
        self.mcfg = config.memory
        self.line_size = config.cache.line_size
        self.memory = image
        self.rng = rng
        self.tracer = tracer
        self.faults = config.faults
        self.caches = [L1Cache(i, config.cache, self) for i in range(config.num_cores)]
        self.queues: list[deque] = [deque() for _ in range(config.num_cores)]
        self.current: BusTxn | None = None
        self.busy_until = 0
        self.rr = 0
        self.cycle = 0
        self.stats = Counter()

    # ------------------------------------------------------------ requests
    def enqueue(self, core: int, line_addr: int, kind: str) -> None:
        self.queues[core].append((line_addr, kind, self.cycle))
        self.stats["requests_" + kind] += 1

    def pending_requests(self) -> int:
        return sum(len(q) for q in self.queues) + (1 if self.current else 0)

    # ------------------------------------------------------------ cycle
    def tick(self, cycle: int) -> None:
        self.cycle = cycle
        cur = self.current
        if cur is not None and cur.done_cycle <= cycle:
            self.current = None
            self._complete(cur, cycle)
        if self.current is None and cycle >= self.busy_until:
            self._grant(cycle)

    def _grant(self, cycle: int) -> None:
        n = len(self.queues)
        for i in range(n):
            c = (self.rr + i) % n
            q = self.queues[c]
            if q:
                line, kind, enq = q.popleft()
                lat = self._latency(c, line, kind)
                if self.mcfg.latency_jitter:
                    lat += self.rng.randint(0, self.mcfg.latency_jitter)
                self.current = BusTxn(c, line, kind, enq, cycle, cycle + lat)
                self.rr = (c + 1) % n
                self.stats["bus_wait_cycles"] += cycle - enq
                self.stats["bus_busy_cycles"] += lat
                return

    def _latency(self, core: int, line: int, kind: str) -> int:
        m = self.mcfg
        mine = self.caches[core].state(line)
        owner = any(c.state(line) in (M, E) for c in self.caches if c.core_id != core)
        if kind == "GetM" and mine in (S, M, E):
            return m.upgrade_latency
        if kind == "GetS" and mine != I:
            return m.upgrade_latency
        return m.c2c_latency if owner else m.memory_latency

    def _read_memory_line(self, line: int) -> bytearray:
        return bytearray(self.memory[line:line + self.line_size])

    def _complete(self, txn: BusTxn, cycle: int) -> None:
        req = self.caches[txn.core]
        line = txn.line
        mine = req.state(line)
        others = [c for c in self.caches if c.core_id != txn.core]
        st = self.stats
        if txn.kind == "GetS":
            if mine != I:
                bus_op = "noop"
            else:
                bus_op = "BusRd"
                data = None
                shared = False
                for o in others:
                    os_ = o.state(line)
                    if os_ == M:
                        data = bytearray(o.lines[line].data)
                        self.memory[line:line + self.line_size] = data  # flush
                        o.downgrade(line)
                        st["flushes"] += 1
                        shared = True
                    elif os_ == E:
                        data = bytearray(o.lines[line].data)
                        o.downgrade(line)
                        shared = True
                    elif os_ == S:
                        shared = True
                if data is None:
                    data = self._read_memory_line(line)
                    st["memory_reads"] += 1
                else:
                    st["cache_to_cache_transfers"] += 1
                new_state = S if shared and "wrong_mesi_exclusive" not in self.faults else E
                self._install(req, line, new_state, data, cycle)
        else:  # GetM
            if mine in (M, E):
                bus_op = "noop"
            elif mine == S:
                bus_op = "BusUpgr"
                for o in others:
                    os_ = o.state(line)
                    if os_ == I:
                        continue
                    if os_ == S and "no_invalidate_sharers" in self.faults:
                        continue
                    o.invalidate(line)
                    st["invalidations"] += 1
                req.lines[line].state = M
            else:
                bus_op = "BusRdX"
                data = None
                for o in others:
                    os_ = o.state(line)
                    if os_ == I:
                        continue
                    if os_ == M:
                        data = bytearray(o.lines[line].data)
                    if os_ == S and "no_invalidate_sharers" in self.faults:
                        continue
                    o.invalidate(line)
                    st["invalidations"] += 1
                if data is None:
                    data = self._read_memory_line(line)
                    st["memory_reads"] += 1
                else:
                    st["cache_to_cache_transfers"] += 1
                self._install(req, line, M, data, cycle)
        st["txn_" + bus_op] += 1
        if self.tracer is not None and self.tracer.bus:
            self.tracer.emit({"c": cycle, "ev": "bus", "core": txn.core, "req": txn.kind, "op": bus_op,
                              "line": line, "grant": txn.grant_cycle, "enq": txn.enq_cycle,
                              "states": [c.state(line) for c in self.caches]})
        req.complete_mshr(line)

    def _install(self, cache: L1Cache, line: int, state: str, data: bytearray, cycle: int) -> None:
        victim = cache.install(line, state, data)
        if victim is not None and victim.state == M:
            self.memory[victim.addr:victim.addr + self.line_size] = victim.data
            self.stats["writebacks"] += 1
            self.stats["bus_busy_cycles"] += self.mcfg.writeback_latency
            self.busy_until = max(self.busy_until, cycle + self.mcfg.writeback_latency)

    # ------------------------------------------------------------ views
    def coherent_read(self, addr: int, size: int) -> int:
        """Architecturally visible memory contents (M copies override memory).

        Timing-free and side-effect-free: for inspection and result checking.
        """
        out = 0
        for i in range(size - 1, -1, -1):
            a = addr + i
            la = a & ~(self.line_size - 1)
            byte = self.memory[a]
            for c in self.caches:
                ln = c.lines.get(la)
                if ln is not None and ln.state == M:
                    byte = ln.data[a - la]
                    break
            out = (out << 8) | byte
        return out

    def coherent_bytes(self, addr: int, size: int) -> bytes:
        return bytes(self.coherent_read(addr + i, 1) for i in range(size))

    def check_invariants(self) -> None:
        """MESI single-writer / clean-copy invariants across all caches."""
        lines = set()
        for c in self.caches:
            lines.update(c.lines)
        for la in sorted(lines):
            holders = [(c.core_id, c.lines[la]) for c in self.caches if la in c.lines]
            owners = [h for h in holders if h[1].state in (M, E)]
            if len(owners) > 1:
                raise CoherenceError(f"line 0x{la:x}: multiple M/E holders {[(i, l.state) for i, l in holders]}")
            if owners and len(holders) > 1:
                raise CoherenceError(f"line 0x{la:x}: M/E copy coexists with others {[(i, l.state) for i, l in holders]}")
            mem = self.memory[la:la + self.line_size]
            for cid, ln in holders:
                if ln.state in (S, E) and ln.data != mem:
                    raise CoherenceError(f"line 0x{la:x}: clean {ln.state} copy in core {cid} differs from memory")
