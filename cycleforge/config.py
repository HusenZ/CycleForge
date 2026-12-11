"""Simulator configuration."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

from .program import DEFAULT_MEM_SIZE

PREDICTORS = ("static", "bimodal", "gshare", "random")

# Deliberately incorrect mechanisms, used only to show that the test suite
# catches them (see cycleforge/faults.py and tests/test_mutations.py).
KNOWN_FAULTS = frozenset({
    "no_rat_restore",            # branch recovery keeps the wrong-path rename map
    "no_freelist_recovery",      # squashed physical registers are leaked
    "ooo_retire",                # completed instructions may retire past an incomplete head
    "exception_commits_younger", # younger completed instructions commit on a trap
    "no_mem_dep_check",          # store address resolution ignores younger performed loads
    "stale_forward",             # store-to-load forwarding uses the oldest matching store
    "no_snoop_squash",           # invalidations/evictions do not squash speculative loads
    "no_invalidate_sharers",     # GetM leaves other caches' Shared copies valid
    "wrong_mesi_exclusive",      # GetS always grants Exclusive, even with other sharers
})


@dataclass(frozen=True)
class CoreConfig:
    fetch_width: int = 4
    decode_width: int = 4
    rename_width: int = 4
    issue_width: int = 4
    commit_width: int = 4
    fetch_queue_size: int = 16
    decode_queue_size: int = 8
    rob_size: int = 64
    iq_size: int = 32
    lq_size: int = 16
    sq_size: int = 16
    num_pregs: int = 128
    num_alu: int = 2
    num_branch_units: int = 1
    num_agu: int = 2
    load_ports: int = 2
    alu_latency: int = 1
    branch_latency: int = 1
    agu_latency: int = 1
    forward_latency: int = 1
    max_branch_checkpoints: int = 16
    predictor: str = "gshare"
    ghr_bits: int = 10
    pht_entries: int = 1024
    btb_entries: int = 64
    ras_entries: int = 16
    mem_dep_speculation: bool = True


@dataclass(frozen=True)
class CacheConfig:
    size: int = 8 * 1024
    assoc: int = 4
    line_size: int = 64
    hit_latency: int = 2
    mshrs: int = 8


@dataclass(frozen=True)
class MemoryConfig:
    mem_size: int = DEFAULT_MEM_SIZE
    memory_latency: int = 40      # GetS/GetM served by main memory
    c2c_latency: int = 16         # served by another cache (M/E owner)
    upgrade_latency: int = 8      # BusUpgr: S -> M, no data
    writeback_latency: int = 10   # bus occupancy for a dirty-victim writeback
    latency_jitter: int = 0       # extra 0..jitter cycles per transaction, from the seed


@dataclass(frozen=True)
class SimConfig:
    num_cores: int = 1
    core: CoreConfig = field(default_factory=CoreConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    seed: int = 0
    max_start_delay: int = 0      # each core starts after 0..max_start_delay cycles (seeded)
    max_cycles: int = 5_000_000
    deadlock_cycles: int = 20_000  # no retirement on a running core for this long -> error
    check_invariants: bool = False
    cosim: bool = False
    faults: frozenset = frozenset()

    def validate(self) -> None:
        c, k, m = self.core, self.cache, self.memory
        if not 1 <= self.num_cores <= 4:
            raise ValueError("num_cores must be between 1 and 4")
        if c.predictor not in PREDICTORS:
            raise ValueError(f"predictor must be one of {PREDICTORS}")
        if c.num_pregs < 33:
            raise ValueError("num_pregs must be at least 33 (32 architectural + 1 rename)")
        for name in ("fetch_width", "decode_width", "rename_width", "issue_width", "commit_width",
                     "rob_size", "iq_size", "lq_size", "sq_size", "num_alu", "num_branch_units",
                     "num_agu", "load_ports", "max_branch_checkpoints", "alu_latency",
                     "branch_latency", "agu_latency", "forward_latency", "ras_entries", "btb_entries"):
            if getattr(c, name) < 1:
                raise ValueError(f"core.{name} must be >= 1")
        if c.pht_entries & (c.pht_entries - 1) or c.btb_entries & (c.btb_entries - 1):
            raise ValueError("pht_entries and btb_entries must be powers of two")
        ls = k.line_size
        if ls & (ls - 1) or ls < 8:
            raise ValueError("line_size must be a power of two >= 8")
        if k.size % (ls * k.assoc):
            raise ValueError("cache size must be a multiple of line_size * assoc")
        sets = k.size // (ls * k.assoc)
        if sets & (sets - 1):
            raise ValueError("number of cache sets must be a power of two")
        if k.hit_latency < 1 or k.mshrs < 1:
            raise ValueError("hit_latency and mshrs must be >= 1")
        # Forward-progress guarantee: a load at the ROB head that performs when its
        # line arrives must be able to retire before any other bus transaction can
        # complete and invalidate/evict that line (see docs in core.py).
        min_bus = min(m.memory_latency, m.c2c_latency, m.upgrade_latency)
        if min_bus < k.hit_latency + 3:
            raise ValueError("bus latencies must be >= hit_latency + 3 (forward-progress guarantee)")
        unknown = set(self.faults) - KNOWN_FAULTS
        if unknown:
            raise ValueError(f"unknown faults: {sorted(unknown)}")

    def with_core(self, **kw) -> "SimConfig":
        return replace(self, core=replace(self.core, **kw))

    def with_cache(self, **kw) -> "SimConfig":
        return replace(self, cache=replace(self.cache, **kw))

    def with_memory(self, **kw) -> "SimConfig":
        return replace(self, memory=replace(self.memory, **kw))

    def as_dict(self) -> dict:
        d = asdict(self)
        d["faults"] = sorted(self.faults)
        return d
