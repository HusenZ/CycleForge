"""Benchmark suite: reproducible workloads, all verified, with measurements.

Every workload is run with co-simulation on (unless ``--quick``), so each
of the reported instructions was checked against the reference interpreter
at retirement.  Results are printed and written as JSON.
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import replace
from pathlib import Path

from .config import SimConfig
from .program import load_program
from .simulator import Simulator

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

# (workload, cores, seed, start delay)
SUITE = [
    ("fibonacci", 1, 0, 0),
    ("fib_recursive", 1, 0, 0),
    ("bubble_sort", 1, 0, 0),
    ("matmul", 1, 0, 0),
    ("sieve", 1, 0, 0),
    ("alu_mix", 1, 0, 0),
    ("memory_ops", 1, 0, 0),
    ("mc_parallel_sum", 4, 0, 0),
    ("mc_peterson", 2, 0, 0),
    ("mc_bakery", 4, 0, 0),
    ("mc_token_ring", 4, 0, 0),
    ("mc_spsc_queue", 2, 0, 0),
    ("mc_bakery", 4, 1, 200),
    ("mc_peterson", 2, 1, 200),
]

SWEEPS = {
    "predictor (bubble_sort)": ("bubble_sort", 1, [
        (p, SimConfig().with_core(predictor=p)) for p in ("static", "bimodal", "gshare", "random")]),
    "ROB size (matmul)": ("matmul", 1, [
        (f"rob={n}", SimConfig().with_core(rob_size=n)) for n in (8, 16, 32, 64, 128)]),
    "width (sieve)": ("sieve", 1, [
        (f"width={w}", SimConfig().with_core(fetch_width=w, decode_width=w, rename_width=w, issue_width=w,
                                             commit_width=w)) for w in (1, 2, 4)]),
    "L1 size (bubble_sort, 1-way, 32B lines)": ("bubble_sort", 1, [
        (f"{s}B", SimConfig().with_cache(size=s, assoc=1, line_size=32)) for s in (128, 256, 512, 8192)]),
    "memory latency (mc_token_ring)": ("mc_token_ring", 4, [
        (f"mem={m}", SimConfig().with_memory(memory_latency=m, c2c_latency=max(5, m // 3)))
        for m in (20, 40, 100)]),
}


def _row(name, cores, cfg, sim, res, wall):
    s = res.stats
    cores_s = s["cores"]
    tot = lambda key: sum(c.get(key, 0) for c in cores_s)  # noqa: E731
    l1 = lambda key: sum(c["l1"].get(key, 0) for c in cores_s)  # noqa: E731
    branches = tot("retired_branch")
    loads = l1("load_hits") + l1("load_misses")
    stalls = sum(v for c in cores_s for k, v in c.items() if k.startswith("dispatch_stall_"))
    b = s["bus"]
    return {
        "workload": name, "cores": cores, "seed": cfg.seed, "start_delay": cfg.max_start_delay,
        "verified_by_cosim": cfg.cosim, "cycles": res.cycles, "retired": res.retired,
        "ipc": round(res.ipc, 3),
        "branches": branches, "branch_mispredicts": tot("branch_mispredicts"),
        "mispredict_rate": round(tot("branch_mispredicts") / branches, 4) if branches else 0.0,
        "squashed": tot("squashed"),
        "mem_order_violations": tot("memory_order_violations"),
        "snoop_squashes": tot("squash_on_invalidate") + tot("squash_on_evict"),
        "l1_load_accesses": loads, "l1_load_misses": l1("load_misses"),
        "l1_load_miss_rate": round(l1("load_misses") / loads, 4) if loads else 0.0,
        "l1_store_misses": l1("store_misses"), "loads_forwarded": tot("loads_forwarded"),
        "dispatch_stall_cycles": stalls, "commit_idle_cycles": tot("commit_idle_cycles"),
        "store_permission_stall_cycles": tot("commit_stall_store_cycles"),
        "bus_BusRd": b.get("txn_BusRd", 0), "bus_BusRdX": b.get("txn_BusRdX", 0),
        "bus_BusUpgr": b.get("txn_BusUpgr", 0), "invalidations": b.get("invalidations", 0),
        "c2c_transfers": b.get("cache_to_cache_transfers", 0), "writebacks": b.get("writebacks", 0),
        "coherence_messages": s["coherence_messages"],
        "host_seconds": round(wall, 3), "host_instr_per_s": round(res.retired / wall) if wall else 0,
    }


def run_one(name, cores, cfg):
    prog = load_program(EXAMPLES / f"{name}.s")
    sim = Simulator(prog, replace(cfg, num_cores=cores))
    t0 = time.perf_counter()
    res = sim.run()
    wall = time.perf_counter() - t0
    if not res.finished:
        raise RuntimeError(f"{name} did not finish")
    return _row(name, cores, sim.config, sim, res, wall)


def main(output: str | None = "docs/benchmark_results.json", quick: bool = False) -> int:
    cosim = not quick
    rows = []
    hdr = (f"{'workload':18s} {'cores':>5s} {'seed':>4s} {'cycles':>8s} {'retired':>8s} {'IPC':>6s} "
           f"{'mispr%':>6s} {'L1ld-miss%':>10s} {'disp-stall':>10s} {'st-perm':>7s} "
           f"{'BusRd':>6s} {'RdX':>5s} {'Upgr':>5s} {'inval':>6s} {'c2c':>5s} {'kinstr/s':>8s}")
    print(f"CycleForge benchmark suite ({'co-simulated' if cosim else 'no co-simulation'})")
    print(hdr)
    t_all = time.perf_counter()
    for name, cores, seed, delay in SUITE:
        cfg = SimConfig(seed=seed, max_start_delay=delay, cosim=cosim)
        r = run_one(name, cores, cfg)
        rows.append(r)
        print(f"{name:18s} {cores:5d} {seed:4d} {r['cycles']:8d} {r['retired']:8d} {r['ipc']:6.2f} "
              f"{100 * r['mispredict_rate']:6.1f} {100 * r['l1_load_miss_rate']:10.1f} "
              f"{r['dispatch_stall_cycles']:10d} {r['store_permission_stall_cycles']:7d} {r['bus_BusRd']:6d} "
              f"{r['bus_BusRdX']:5d} {r['bus_BusUpgr']:5d} {r['invalidations']:6d} {r['c2c_transfers']:5d} "
              f"{r['host_instr_per_s'] / 1000:8.1f}")
    total = sum(r["retired"] for r in rows)
    cycles = sum(r["cycles"] for r in rows)
    wall = time.perf_counter() - t_all
    print(f"TOTAL: {total} instructions retired{' and co-simulated' if cosim else ''} in {cycles} simulated "
          f"cycles; host time {wall:.1f}s ({total / wall:,.0f} instr/s)")

    sweeps = {}
    for title, (name, cores, variants) in SWEEPS.items():
        print(f"\nsweep: {title}")
        out = []
        for label, cfg in variants:
            r = run_one(name, cores, replace(cfg, cosim=cosim))
            r["variant"] = label
            out.append(r)
            print(f"  {label:10s} cycles={r['cycles']:7d} IPC={r['ipc']:5.2f} "
                  f"mispredict={100 * r['mispredict_rate']:5.1f}% L1-load-miss={100 * r['l1_load_miss_rate']:5.1f}% "
                  f"dispatch-stalls={r['dispatch_stall_cycles']} writebacks={r['writebacks']}")
        sweeps[title] = out

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as fh:
            json.dump({"python": platform.python_version(), "machine": platform.machine(),
                       "cosim": cosim, "total_retired": total, "total_cycles": cycles,
                       "host_seconds": round(wall, 2), "suite": rows, "sweeps": sweeps}, fh, indent=2)
        print(f"\nresults written to {output}")
    return 0
