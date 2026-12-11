"""Command-line interface.

    cycleforge run PROGRAM [options]     cycle-level simulation
    cycleforge ref PROGRAM [options]     reference interpreter only
    cycleforge asm PROGRAM -o OUT.bin    assemble (optionally print a listing)
    cycleforge litmus [NAME ...]         litmus tests vs. SC-allowed outcomes
    cycleforge bench                     run the benchmark workload suite
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace

from . import isa
from .assembler import AsmError
from .config import KNOWN_FAULTS, PREDICTORS, SimConfig
from .program import load_program
from .reference import ReferenceMachine
from .simulator import SimulationError, Simulator
from .stats import format_stats
from .trace import LEVELS, Tracer


def _parse_mem_specs(specs, program):
    out = []
    for spec in specs or []:
        base, _, length = spec.partition(":")
        try:
            addr = int(base, 0)
        except ValueError:
            addr = program.symbol(base)
        out.append((spec, addr, int(length, 0) if length else 64))
    return out


def _dump_regs(regs, header):
    print(header)
    for row in range(0, 32, 4):
        print("  " + "  ".join(f"{isa.ABI_NAMES[r]:>4}=0x{regs[r]:016x}" for r in range(row, row + 4)))


def _dump_mem(read, specs):
    for spec, addr, length in specs:
        print(f"memory {spec} (0x{addr:x}, {length} bytes):")
        for off in range(0, length, 8):
            n = min(8, length - off)
            v = read(addr + off, n)
            print(f"  0x{addr + off:08x}: 0x{v:0{2 * n}x}  ({v if n == 8 else ''})")


def _config_from_args(a) -> SimConfig:
    cfg = SimConfig(num_cores=a.cores, seed=a.seed, max_start_delay=a.start_delay, max_cycles=a.max_cycles,
                    deadlock_cycles=a.deadlock_cycles, cosim=a.cosim, check_invariants=a.check_invariants,
                    faults=frozenset(a.fault or []))
    core_kw = {}
    for name in ("rob_size", "iq_size", "lq_size", "sq_size", "num_pregs", "predictor"):
        v = getattr(a, name)
        if v is not None:
            core_kw[name] = v
    if a.width is not None:
        core_kw.update(fetch_width=a.width, decode_width=a.width, rename_width=a.width,
                       issue_width=a.width, commit_width=a.width)
    if a.no_mem_dep_speculation:
        core_kw["mem_dep_speculation"] = False
    if core_kw:
        cfg = cfg.with_core(**core_kw)
    cache_kw = {k: v for k, v in (("size", a.l1_size), ("assoc", a.l1_assoc), ("line_size", a.line_size)) if v}
    if cache_kw:
        cfg = cfg.with_cache(**cache_kw)
    if a.jitter:
        cfg = cfg.with_memory(latency_jitter=a.jitter)
    return cfg


def cmd_run(a) -> int:
    program = load_program(a.program)
    cfg = _config_from_args(a)
    tracer = Tracer(a.trace_level, a.trace, keep=False) if a.trace else None
    sim = Simulator(program, cfg, tracer)
    t0 = time.perf_counter()
    try:
        res = sim.run()
    except SimulationError as e:
        print(f"SIMULATION ERROR: {e}", file=sys.stderr)
        return 3
    finally:
        if tracer:
            tracer.close()
    wall = time.perf_counter() - t0
    status = "all cores halted" if res.finished else f"cycle limit ({cfg.max_cycles}) reached"
    print(f"{program.source}: {status} after {res.cycles} cycles; {res.retired} instructions retired "
          f"(simulated {res.retired / wall:,.0f} instr/s host time {wall:.2f}s)")
    if a.stats or not (a.regs or a.mem):
        print(format_stats(res.stats))
    if a.regs:
        for i in range(cfg.num_cores):
            _dump_regs(sim.regs(i), f"core {i} architectural registers:")
    _dump_mem(sim.read_mem, _parse_mem_specs(a.mem, program))
    if a.json_stats:
        with open(a.json_stats, "w") as fh:
            json.dump({"program": program.source, "config": cfg.as_dict(), "stats": res.stats,
                       "trace_sha256": tracer.digest() if tracer else None}, fh, indent=2)
    if tracer:
        print(f"trace written to {a.trace} (sha256 {tracer.digest()})")
    return 0 if res.finished else 2


def cmd_ref(a) -> int:
    program = load_program(a.program)
    m = ReferenceMachine(program, a.cores)
    steps = m.run(a.max_steps)
    print(f"{program.source}: reference interpreter executed {steps} instructions on {a.cores} hart(s)")
    for h in m.harts:
        state = f"trap {h.trap}" if h.trap else f"exit code {h.exit_code}"
        print(f"hart {h.hart_id}: {state}, {h.retired} retired")
        if a.regs:
            _dump_regs(h.regs, f"hart {h.hart_id} registers:")
    _dump_mem(m.read_mem, _parse_mem_specs(a.mem, program))
    return 0


def cmd_asm(a) -> int:
    program = load_program(a.program)
    if a.output:
        with open(a.output, "wb") as fh:
            fh.write(program.text)
        print(f"wrote {len(program.text)} bytes of text to {a.output}"
              + (f" ({len(program.data)} data bytes not included in .bin)" if program.data else ""))
    if a.listing or not a.output:
        addr_to_label = {}
        for name, addr in program.symbols.items():
            addr_to_label.setdefault(addr, []).append(name)
        for off in range(0, len(program.text), 4):
            pc = program.text_base + off
            for lab in addr_to_label.get(pc, []):
                print(f"{lab}:")
            word = program.fetch_word(pc)
            print(f"  {pc:08x}: {word:08x}  {isa.disassemble(isa.decode(word), pc)}")
    return 0


def cmd_litmus(a) -> int:
    from .litmus import LITMUS_TESTS, allowed_outcomes, litmus_config, run_litmus
    names = a.names or list(LITMUS_TESTS)
    if a.emit:
        from pathlib import Path
        out = Path(a.emit)
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            for warm in (False, True):
                t = LITMUS_TESTS[name].variant(warm)
                fname = name.replace("+", "_") + ("_warm" if warm else "") + ".s"
                (out / fname).write_text(t.source())
        print(f"wrote {2 * len(names)} litmus programs to {out}")
        return 0
    failed = 0
    for name in names:
        base = LITMUS_TESTS[name]
        for warm in (False, True):
            t = base.variant(warm)
            allowed = allowed_outcomes(t)
            cfg = replace(litmus_config(t.num_harts), faults=frozenset(a.fault or []))
            hist = run_litmus(t, range(a.seeds), cfg)
            bad = {o: c for o, c in hist.items() if o not in allowed}
            label = f"{name}{'+warm' if warm else ''}"
            verdict = "FAIL" if bad else "ok"
            failed += bool(bad)
            print(f"{label:14s} {verdict:4s} SC-allowed={len(allowed):2d} observed-distinct={len(hist):2d} "
                  f"forbidden-by-SC={list(t.forbidden)} violations={bad or 'none'}")
    return 1 if failed else 0


def cmd_bench(a) -> int:
    from .bench import main as bench_main
    return bench_main(a.output, a.quick)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cycleforge", description="Cycle-accurate multicore RV64I simulator")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the cycle-level simulator")
    r.add_argument("program", help=".s assembly or .bin flat text image")
    r.add_argument("--cores", type=int, default=1, help="number of cores (1-4)")
    r.add_argument("--max-cycles", type=int, default=5_000_000, help="cycle limit")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--start-delay", type=int, default=0, help="max random per-core start delay (seeded)")
    r.add_argument("--jitter", type=int, default=0, help="max random extra bus latency (seeded)")
    r.add_argument("--predictor", choices=PREDICTORS)
    r.add_argument("--rob", dest="rob_size", type=int)
    r.add_argument("--iq", dest="iq_size", type=int)
    r.add_argument("--lq", dest="lq_size", type=int)
    r.add_argument("--sq", dest="sq_size", type=int)
    r.add_argument("--pregs", dest="num_pregs", type=int)
    r.add_argument("--width", type=int, help="fetch/decode/rename/issue/commit width")
    r.add_argument("--l1-size", type=int)
    r.add_argument("--l1-assoc", type=int)
    r.add_argument("--line-size", type=int)
    r.add_argument("--no-mem-dep-speculation", action="store_true")
    r.add_argument("--deadlock-cycles", type=int, default=20_000)
    r.add_argument("--cosim", action="store_true", help="check every retirement against the reference")
    r.add_argument("--check-invariants", action="store_true", help="check structural invariants every cycle")
    r.add_argument("--fault", action="append", choices=sorted(KNOWN_FAULTS),
                   help="enable a deliberately incorrect mechanism (testing only)")
    r.add_argument("--regs", action="store_true", help="print architectural registers")
    r.add_argument("--mem", action="append", metavar="ADDR|SYMBOL[:LEN]", help="print memory")
    r.add_argument("--stats", action="store_true", help="print pipeline/cache statistics")
    r.add_argument("--json-stats", metavar="FILE")
    r.add_argument("--trace", metavar="FILE", help="write a JSON Lines execution trace")
    r.add_argument("--trace-level", choices=LEVELS[1:], default="retire")
    r.set_defaults(func=cmd_run)

    f = sub.add_parser("ref", help="run the reference interpreter")
    f.add_argument("program")
    f.add_argument("--cores", type=int, default=1)
    f.add_argument("--max-steps", type=int, default=50_000_000)
    f.add_argument("--regs", action="store_true")
    f.add_argument("--mem", action="append", metavar="ADDR|SYMBOL[:LEN]")
    f.set_defaults(func=cmd_ref)

    s = sub.add_parser("asm", help="assemble a program")
    s.add_argument("program")
    s.add_argument("-o", "--output")
    s.add_argument("--listing", action="store_true")
    s.set_defaults(func=cmd_asm)

    lt = sub.add_parser("litmus", help="memory-model litmus tests")
    lt.add_argument("names", nargs="*")
    lt.add_argument("--seeds", type=int, default=100)
    lt.add_argument("--fault", action="append", choices=sorted(KNOWN_FAULTS))
    lt.add_argument("--emit", metavar="DIR", help="write the litmus programs as .s files instead of running")
    lt.set_defaults(func=cmd_litmus)

    b = sub.add_parser("bench", help="run the benchmark workloads")
    b.add_argument("--output", default="docs/benchmark_results.json")
    b.add_argument("--quick", action="store_true", help="skip co-simulation")
    b.set_defaults(func=cmd_bench)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (AsmError, ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
