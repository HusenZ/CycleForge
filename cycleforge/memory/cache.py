"""Private L1 data cache with MESI line states.

The cache holds real data.  Clean lines (S, E) must equal main memory; a
Modified line is the only up-to-date copy.  All coherence-visible state
changes caused by other cores happen through the bus
(:mod:`cycleforge.memory.coherence`), which calls :meth:`L1Cache.invalidate`,
:meth:`L1Cache.downgrade` and :meth:`L1Cache.install`.  Local state changes
are: hit reads, writes to M/E lines (E -> M is silent, as in MESI) and
evictions caused by installing a new line.

The core registers a *listener* that is told when a line leaves the cache
(invalidation or eviction) and when a miss completes, so the load/store queue
can enforce the memory model.
"""
from __future__ import annotations

from collections import Counter

from ..config import CacheConfig

M, E, S, I = "M", "E", "S", "I"


class CacheLine:
    __slots__ = ("addr", "state", "data", "lru")

    def __init__(self, addr: int, state: str, data: bytearray, lru: int):
        self.addr = addr
        self.state = state
        self.data = data
        self.lru = lru


class CacheListener:
    """Interface implemented by the core."""

    def on_line_lost(self, line_addr: int, reason: str) -> None:  # pragma: no cover - interface
        pass

    def on_fill(self, line_addr: int) -> None:  # pragma: no cover - interface
        pass


class L1Cache:
    def __init__(self, core_id: int, cfg: CacheConfig, memsys):
        self.core_id = core_id
        self.cfg = cfg
        self.line_size = cfg.line_size
        self.assoc = cfg.assoc
        self.num_sets = cfg.size // (cfg.line_size * cfg.assoc)
        self.offset_mask = cfg.line_size - 1
        self.lines: dict[int, CacheLine] = {}
        self.sets: list[list[CacheLine]] = [[] for _ in range(self.num_sets)]
        self.mshrs: dict[int, str] = {}  # line address -> "GetS" | "GetM"
        self.max_mshrs = cfg.mshrs
        self.clock = 0
        self.listener: CacheListener = CacheListener()
        self.memsys = memsys
        self.stats = Counter()

    # ------------------------------------------------------------ queries
    def line_addr(self, addr: int) -> int:
        return addr & ~self.offset_mask

    def set_index(self, line_addr: int) -> int:
        return (line_addr // self.line_size) % self.num_sets

    def state(self, line_addr: int) -> str:
        line = self.lines.get(line_addr)
        return line.state if line is not None else I

    def _touch(self, line: CacheLine) -> None:
        self.clock += 1
        line.lru = self.clock

    # ------------------------------------------------------------ core side
    def try_load(self, addr: int, size: int) -> int | None:
        """Read ``size`` bytes if the line is present (any valid state)."""
        line = self.lines.get(addr & ~self.offset_mask)
        if line is None:
            return None
        self._touch(line)
        off = addr & self.offset_mask
        return int.from_bytes(line.data[off:off + size], "little")

    def try_store(self, addr: int, size: int, value: int) -> bool:
        """Write if the line is held with write permission (M or E)."""
        line = self.lines.get(addr & ~self.offset_mask)
        if line is None or line.state not in (M, E):
            return False
        off = addr & self.offset_mask
        line.data[off:off + size] = value.to_bytes(size, "little")
        line.state = M
        self._touch(line)
        return True

    def request(self, line_addr: int, exclusive: bool) -> bool:
        """Ensure a miss request for the line is outstanding.

        Returns False only if a new request is needed but every MSHR is busy.
        If a request for the line is already outstanding, the caller waits for
        it (and asks again for exclusivity afterwards if it still needs it).
        """
        if line_addr in self.mshrs:
            self.stats["mshr_merges"] += 1
            return True
        if len(self.mshrs) >= self.max_mshrs:
            self.stats["mshr_full_events"] += 1
            return False
        kind = "GetM" if exclusive else "GetS"
        self.mshrs[line_addr] = kind
        self.memsys.enqueue(self.core_id, line_addr, kind)
        return True

    # ------------------------------------------------------------ bus side
    def invalidate(self, line_addr: int, reason: str = "invalidate") -> CacheLine:
        line = self.lines.pop(line_addr)
        self.sets[self.set_index(line_addr)].remove(line)
        self.stats["invalidations_received"] += 1
        self.listener.on_line_lost(line_addr, reason)
        return line

    def downgrade(self, line_addr: int) -> None:
        self.lines[line_addr].state = S
        self.stats["downgrades_received"] += 1

    def install(self, line_addr: int, state: str, data: bytearray) -> CacheLine | None:
        """Install a line, evicting the LRU line of the set if necessary.

        Returns the evicted line (the bus writes back a Modified victim).
        """
        line = self.lines.get(line_addr)
        if line is not None:
            line.state = state
            line.data = data
            self._touch(line)
            return None
        victim = None
        ways = self.sets[self.set_index(line_addr)]
        if len(ways) >= self.assoc:
            victim = min(ways, key=lambda ln: ln.lru)
            ways.remove(victim)
            del self.lines[victim.addr]
            self.stats["evictions"] += 1
            if victim.state == M:
                self.stats["dirty_evictions"] += 1
        self.clock += 1
        line = CacheLine(line_addr, state, data, self.clock)
        ways.append(line)
        self.lines[line_addr] = line
        if victim is not None:
            self.listener.on_line_lost(victim.addr, "evict")
        return victim

    def complete_mshr(self, line_addr: int) -> None:
        self.mshrs.pop(line_addr, None)
        self.listener.on_fill(line_addr)
