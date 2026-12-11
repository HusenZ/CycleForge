"""Statistics collection and formatting.

Every number here is a counter incremented by the mechanism it describes
during simulation; nothing is estimated after the fact.

Definitions
-----------
* ``cycles`` (per core): cycles from the core's start until it halted.
* ``ipc`` (per core): retired / cycles.  Aggregate IPC: total retired over
  total simulated cycles.
* ``branch_mispredicts``: retired conditional branches whose prediction was
  wrong (each caused a recovery).  ``recoveries_branch`` additionally counts
  recoveries triggered by wrong-path branches and JALRs.
* ``dispatch_stall_<reason>``: cycles in which rename/dispatch could not
  dispatch its first candidate instruction because of <reason>.
* ``commit_stall_store_cycles``: cycles the ROB head was a store waiting for
  write permission (M state).
* ``commit_idle_cycles``: cycles in which nothing retired.
* Cache: ``load_hits``/``load_misses`` classify each load's *first* L1 access
  (wrong-path loads included, since they really access the cache);
  ``store_hits``/``store_misses`` classify each store's first commit attempt.
* Bus: ``txn_BusRd/BusRdX/BusUpgr`` are completed transactions;
  ``invalidations`` lines invalidated in other caches; ``flushes`` M->S
  data supplies; ``writebacks`` dirty evictions; ``cache_to_cache_transfers``
  and ``memory_reads`` say where data came from.
"""
from __future__ import annotations


def _core_stats(core) -> dict:
    s = dict(core.stats)
    c = core.l1.stats
    s["l1"] = dict(c)
    loads = c["load_hits"] + c["load_misses"]
    stores = c["store_hits"] + c["store_misses"]
    s["l1"]["load_miss_rate"] = c["load_misses"] / loads if loads else 0.0
    s["l1"]["store_miss_rate"] = c["store_misses"] / stores if stores else 0.0
    cycles = core.stats["cycles"]
    s["ipc"] = core.stats["retired"] / cycles if cycles else 0.0
    br = core.stats["retired_branch"]
    s["branch_mispredict_rate"] = core.stats["branch_mispredicts"] / br if br else 0.0
    s["halted"] = core.halted
    s["exit_code"] = core.exit_code
    s["trap"] = core.trap.as_dict() if core.trap else None
    s["start_delay"] = core.start_delay
    return s


def collect_stats(sim) -> dict:
    cores = [_core_stats(c) for c in sim.cores]
    retired = sum(c.stats["retired"] for c in sim.cores)
    bus = dict(sim.mem.stats)
    coherence_traffic = (bus.get("txn_BusRd", 0) + bus.get("txn_BusRdX", 0) + bus.get("txn_BusUpgr", 0)
                         + bus.get("invalidations", 0) + bus.get("flushes", 0) + bus.get("writebacks", 0))
    return {
        "cycles": sim.cycle,
        "retired": retired,
        "ipc": retired / sim.cycle if sim.cycle else 0.0,
        "cores": cores,
        "bus": bus,
        "coherence_messages": coherence_traffic,
        "cosim_checked": sim.cosim_checked,
    }


def format_stats(stats: dict) -> str:
    out = []
    out.append(f"cycles={stats['cycles']}  retired={stats['retired']}  aggregate IPC={stats['ipc']:.3f}")
    for i, c in enumerate(stats["cores"]):
        l1 = c["l1"]
        state = "halted" if c["halted"] else "running"
        if c["trap"]:
            state = f"trap: {c['trap']['name']} at pc=0x{c['trap']['pc']:x} tval=0x{c['trap']['tval']:x}"
        elif c["halted"]:
            state = f"exit code {c['exit_code']}"
        out.append(f"core {i}: {state}")
        out.append(f"  cycles={c.get('cycles', 0)} retired={c.get('retired', 0)} IPC={c['ipc']:.3f} "
                   f"fetched={c.get('fetched', 0)} squashed={c.get('squashed', 0)}")
        out.append(f"  branches={c.get('retired_branch', 0)} mispredicts={c.get('branch_mispredicts', 0)} "
                   f"({100 * c['branch_mispredict_rate']:.1f}%) jalr_mispredicts={c.get('jalr_mispredicts', 0)} "
                   f"recoveries: branch={c.get('recoveries_branch', 0)} "
                   f"mem-dependence={c.get('memory_order_violations', 0)} "
                   f"snoop-invalidate={c.get('squash_on_invalidate', 0)} snoop-evict={c.get('squash_on_evict', 0)}")
        stalls = {k[len('dispatch_stall_'):]: v for k, v in c.items() if k.startswith("dispatch_stall_")}
        stall_txt = " ".join(f"{k}={v}" for k, v in sorted(stalls.items())) or "none"
        out.append(f"  dispatch stalls: {stall_txt}; frontend-empty={c.get('dispatch_idle_frontend', 0)}")
        out.append(f"  commit idle={c.get('commit_idle_cycles', 0)} store-permission stalls="
                   f"{c.get('commit_stall_store_cycles', 0)}")
        out.append(f"  L1: loads hit={l1.get('load_hits', 0)} miss={l1.get('load_misses', 0)} "
                   f"({100 * l1['load_miss_rate']:.1f}%) forwarded={c.get('loads_forwarded', 0)}; "
                   f"stores hit={l1.get('store_hits', 0)} miss={l1.get('store_misses', 0)}; "
                   f"evictions={l1.get('evictions', 0)} invalidations-received={l1.get('invalidations_received', 0)}")
    b = stats["bus"]
    out.append(f"bus: BusRd={b.get('txn_BusRd', 0)} BusRdX={b.get('txn_BusRdX', 0)} "
               f"BusUpgr={b.get('txn_BusUpgr', 0)} invalidations={b.get('invalidations', 0)} "
               f"flushes={b.get('flushes', 0)} writebacks={b.get('writebacks', 0)} "
               f"c2c={b.get('cache_to_cache_transfers', 0)} mem-reads={b.get('memory_reads', 0)} "
               f"busy-cycles={b.get('bus_busy_cycles', 0)} queue-wait-cycles={b.get('bus_wait_cycles', 0)}")
    if stats.get("cosim_checked"):
        out.append(f"co-simulation: {stats['cosim_checked']} retirements matched the reference interpreter")
    return "\n".join(out)
