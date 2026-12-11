# CycleForge: implementation plan (single milestone)

## Status

This is one milestone, **CycleForge 1.0: a working, verified multicore out-of-order RV64I simulator**.
It is complete: every acceptance criterion below is met and was measured on 2026-12-11.

There are no further phases planned. `HANDOFF.md` lists the known limitations.

## Goal

Build a processor simulation engine that models up to four out-of-order, speculative RV64I cores sharing
memory through private MESI-coherent L1 caches. Its central property: under speculation, out-of-order
execution and multicore interaction, the architectural state stays exactly that of a precise,
sequentially consistent machine.

## Architecture

```
Program (.s via built-in assembler, or flat .bin)
        |
        v
Simulator (cycle loop: memory tick, then core 0..N-1 tick; watchdog; co-simulation hook)
  |-- Core[i] (core/core.py)
  |     fetch(predecode + BranchPredictor) -> fetch queue -> decode -> decode queue
  |     -> rename/dispatch (RenameUnit, ROB, IQ, LSQ, branch checkpoints)
  |     -> issue (oldest-first, FU limits) -> writeback (wake-up, branch resolve,
  |        store address -> memory-order check) -> LSQ stage (forwarding, L1 access, MSHR)
  |     -> commit (in order; stores write L1 with M/E; precise traps; ECALL)
  |     CacheListener: on_line_lost -> squash performed loads; on_fill -> retry loads
  |-- MemorySystem (memory/coherence.py)
  |     L1Cache[i] (memory/cache.py): MESI lines with data, LRU, MSHRs
  |     atomic snooping bus, round-robin; BusRd / BusRdX / BusUpgr; flush; writeback
  |     main memory (bytearray)
  '-- ReferenceMachine (reference.py), driven in retirement order when cosim is on
```

## Implementation breakdown

| # | Component | Deliverable | Status |
|---|---|---|---|
| 1 | ISA | RV64I encoder, decoder and disassembler (`isa.py`) | done |
| 2 | Assembler | Two-pass assembler with directives and pseudo-instructions (`assembler.py`) | done |
| 3 | Program model | Address map, loader, hart initial state (`program.py`) | done |
| 4 | Reference | Independent interpreter, SC enumerator (`reference.py`) | done |
| 5 | Caches | L1 with MESI states, data, LRU and MSHRs (`memory/cache.py`) | done |
| 6 | Coherence | Atomic bus, MESI transactions, invariants (`memory/coherence.py`) | done |
| 7 | Front end | Fetch, predecode, gshare/bimodal/static/random predictors, BTB, RAS (`core/predictor.py`) | done |
| 8 | Rename | RAT, retirement RAT, free list, physical register file, checkpoints, ROB walk (`core/rename.py`) | done |
| 9 | Back end | ROB, IQ, functional units, writeback, in-order commit (`core/core.py`) | done |
| 10 | LSQ | Forwarding, memory-dependence speculation, violation detection, wait table, SC snoop squash | done |
| 11 | Recovery | Branch recovery, memory-order and snoop squashes, precise traps | done |
| 12 | Multicore | Simulator loop, co-simulation, deadlock watchdog (`simulator.py`) | done |
| 13 | Observability | Statistics, JSONL traces, CLI (`stats.py`, `trace.py`, `cli.py`) | done |
| 14 | Verification | Litmus suite, fuzz generator, mutation faults, 434 tests | done |
| 15 | Workloads | 13 example programs and 20 litmus programs; benchmark harness (`bench.py`) | done |

## Correctness invariants

Each invariant is listed with the mechanism that enforces it and the checks that would catch a violation.

1. **Wrongly predicted instructions never commit.**
   - Enforcement: a misprediction squashes every younger instruction from the ROB, IQ, LSQ, front-end
     queues and in-flight writeback events. Squashed operations are marked and their results are
     dropped.
   - Checks: co-simulation (any wrong-path retirement causes a PC mismatch);
     `test_wrong_path_traps_and_ecall_are_discarded`.
2. **Branch misprediction restores the correct rename state.**
   - Enforcement: the RAT checkpoint is restored, freed physical registers are reclaimed by a ROB walk,
     and global history and the RAS are restored from per-branch snapshots.
   - Checks: the invariant checker asserts checkpoint == ROB-walk RAT and speculative RAT == retirement
     RAT + in-flight renames; the retirement-map check; faults `no_rat_restore` and
     `no_freelist_recovery`.
3. **Instructions retire in program order.**
   - Enforcement: commit only ever takes the ROB head.
   - Checks: co-simulation; trace-ordering test; fault `ooo_retire`.
4. **Exceptions do not expose partially committed state.**
   - Enforcement: traps are taken only at the ROB head, everything younger is squashed by a ROB walk,
     and stores write memory only at commit.
   - Checks: per-cause tests against the reference; fault `exception_commits_younger`.
5. **Coherence prevents stale reads.**
   - Enforcement: MESI single-writer/multiple-reader.
   - Checks: invariant checker (at most one M/E holder, no M/E alongside other copies, clean copies
     equal memory); stale-read test; faults `no_invalidate_sharers` and `wrong_mesi_exclusive`.
6. **Shared-memory operations obey SC.**
   - Enforcement: stores perform at commit; performed but unretired loads are squashed when their line
     is invalidated or evicted.
   - Checks: co-simulation in global retirement order; litmus outcome sets from exhaustive enumeration;
     racy multicore fuzzing; fault `no_snoop_squash`.
7. **Reproducibility.**
   - Enforcement: all randomness comes from string-seeded `random.Random` streams; iteration order is
     deterministic.
   - Checks: identical trace hashes and statistics in-process and across processes with different
     `PYTHONHASHSEED`.

Forward progress is also guaranteed. `SimConfig.validate` requires every bus latency to be at least
`hit_latency + 3`, so a load at the ROB head that performs when its miss completes can retire before any
other transaction can invalidate it. A watchdog raises `DeadlockError` after 20,000 cycles without a
retirement.

## Acceptance criteria (measured)

| Criterion | Target | Result |
|---|---|---|
| Up to 4 cores, each OoO with the required structures | All present | Yes; examples run on 1–4 cores |
| RV64I subset documented and decoded | Every listed instruction | Known-encoding tests and a random encode/decode round trip |
| Reference interpreter independent of the simulator | No shared execution code | `reference.py` imports only `program.py` and `exceptions.py` |
| Simulator matches the reference | Every retirement, every test | 434 / 434 tests pass; co-simulation everywhere it applies |
| Litmus tests | No SC-forbidden outcome in 100 seeds × 20 variants | 0 violations; at least 2 outcomes explored per variant |
| Mutation detection | Every fault caught; every control passes | 9 / 9 faults caught (36 mutation tests) |
| Statistics | IPC, mispredicts, cache misses, stall cycles, coherence traffic | Reported by `run --stats`, `--json-stats` and `bench` |
| Instruction volume | ≥ 100,000 executed instructions over reproducible workloads | 241,671 retired, all co-simulated (`cycleforge bench`) |
| Determinism | Identical seed gives an identical trace | Trace SHA-256 is equal in-process and across processes |
| CLI | Load, cores, run, cycle limit, regs/mem, trace, stats | `cycleforge run/ref/asm/litmus/bench` |
| Runs locally, no frontend | Python stdlib only | Yes |

## Reproduce

```
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest                       # 434 passed
.venv/bin/cycleforge bench                       # 241,671 co-simulated instructions
.venv/bin/cycleforge litmus --seeds 100          # all variants "ok"
```
