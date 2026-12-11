# CycleForge: handoff

## Current state (2026-12-11)

- **Status:** the milestone in `PLAN.md` is complete.
  - The full test suite passes: 434 tests in about 25 s.
  - The benchmark suite retires 241,671 instructions, all co-simulated against the reference
    interpreter.
  - No known correctness bugs are open.
- **Requirements:** Python ≥ 3.10 and nothing else. pytest is needed only for the tests.

## Reproduce everything

```
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest -q                 # expect: 434 passed
.venv/bin/cycleforge bench                    # suite + sweeps -> docs/benchmark_results.json
.venv/bin/cycleforge litmus --seeds 100       # every variant prints "ok"
.venv/bin/cycleforge litmus SB --fault no_snoop_squash     # expect FAIL (exit 1): the fault is visible
.venv/bin/cycleforge run examples/mc_bakery.s --cores 4 --cosim --stats --mem counter
```

## How the pieces fit

- **`simulator.py`** owns the cycle loop. Each cycle it runs `MemorySystem.tick`, then `Core.tick` for
  cores 0..N−1 in order. With `cosim=True`, each `Core._retire` and trap calls
  `Simulator._cosim_check`. That function steps the `ReferenceMachine` for the same hart and compares
  the results.
- **`core/core.py`** contains the whole pipeline. The stages run in reverse order inside `tick`:
  commit, writeback, issue, LSQ, rename, decode, fetch. Recovery goes through `_squash(from_seq,
  redirect_pc, reason, checkpoint)`, which handles every cause:
  - branch mispredict
  - memory-dependence violation
  - snoop invalidation or eviction
  - trap
  - halt
- **The L1** calls `core.on_line_lost` when a line is invalidated or evicted, and `core.on_fill` when a
  miss completes. Those two callbacks plus "stores perform at commit" are the whole SC mechanism.
- **`memory/coherence.py`**: every protocol action happens in `_complete` at the transaction's
  completion cycle. The bus is atomic, so there are no transient states.

## Where to change things

| To change… | Edit | Then also |
|---|---|---|
| Add an instruction | `isa.py` (spec and decode), `core/alu.py`, `reference.py` (separately written!) | Add known-encoding tests and reference semantics tests; extend `tests/fuzzgen.py` |
| Change pipeline timing | `CoreConfig` / `CacheConfig` / `MemoryConfig` in `config.py` | Keep bus latencies ≥ `hit_latency + 3` (the forward-progress argument in `core.py`) |
| Add a statistic | Increment a `Counter` where the event happens | Surface it in `stats.format_stats` and `bench._row` |
| Add a litmus test | `LITMUS_TESTS` in `litmus.py` | Rerun `cycleforge litmus --emit examples/litmus` |
| Add a deliberate fault | `KNOWN_FAULTS` in `config.py` and a guarded branch in the code | Add a scenario in `tests/test_mutations.py`; `test_every_fault_has_a_scenario` fails while one is missing |

## Test map

| File | Tests | What it covers |
|---|---|---|
| `test_isa.py` | 49 | Known GNU encodings, illegal encodings, encode/decode round trip, disassembly |
| `test_assembler.py` | 24 | 64-bit `li` (run through the reference), directives, pseudo-instructions, errors |
| `test_reference.py` | 46 | Reference semantics vs Python-computed values, all trap causes, SC enumeration |
| `test_coherence.py` | 9 | Full MESI walk, silent E→M, dirty writeback, LRU, arbitration, MSHRs, coherence faults |
| `test_units.py` | 10 | Rename unit, checkpoint vs walk, predictors, RAS/GHR recovery, LSQ helpers |
| `test_pipeline.py` | 30 | Out-of-order completion vs in-order retirement, ROB/IQ/LQ/SQ/preg/checkpoint exhaustion, every predictor, rollback, wrong-path traps, memory dependences, precise exceptions |
| `test_examples.py` | 44 | 7 single-core examples × 6 configurations vs reference and Python-computed values |
| `test_multicore.py` | 26 | 5 multicore programs × 3 seeds, invalidation and stale reads, traffic statistics, halted-core supply |
| `test_litmus.py` | 23 | 20 litmus variants × 100 seeds against enumerated SC outcome sets |
| `test_fuzz.py` | 128 | Random single-core (80) and racy multicore (48) programs, co-simulated |
| `test_mutations.py` | 36 | Every fault caught (by co-simulation, final state, invariants or litmus) and its control passes |
| `test_determinism.py` | 3 | Same seed gives the same trace and statistics, including across processes |
| `test_cli.py` | 6 | Every subcommand, trace and JSON output, exit codes, error reporting |

## Known limitations and simplifications

These are honest boundaries of this version, not bugs.

### ISA and environment

- **Not implemented:** A (atomics), M, F, D, C, Zicsr, FENCE.I, privilege modes, interrupts and virtual
  memory.
- **Synchronisation** is done with SC-only algorithms (Peterson, bakery, flags) because there are no
  atomics.
- **Exceptions are precise but terminal.** The hart halts and the trap is recorded; there are no
  handlers.
- **`ECALL` always halts** with `a0` as the exit code. There are no other system calls.
- **Misaligned data accesses trap.**
- **Self-modifying code is impossible:** a store to the text segment is a store access fault.

### Memory model

- **Only SC is implemented.** RVWMO is not claimed, and there is no TSO, no store buffer and no
  relaxed mode.
- **`FENCE` has no effect.** It completes at dispatch.

### Microarchitecture

- **Fetch has no I-cache.** It reads the text image directly in the fetch cycle.
- **JAL targets** are computed by the fetch predecoder, so JAL never mispredicts.
- **Results** are computed at issue and published after the unit latency.
- **Functional units** are fully pipelined, and register-file ports are unlimited.
- **One store commits per cycle.** Loads use `load_ports` per cycle.
- **There is no memory-dependence predictor** beyond a sticky per-PC wait table (Alpha 21264 style)
  that is never cleared.

### Memory system

- **One atomic bus,** with no split transactions and no L2.
- **Latency** is decided at grant time from the line's current states, plus optional seeded jitter.
- **Dirty writebacks** add bus occupancy rather than going through a separate buffer.

### Statistics

- **Cache statistics include wrong-path accesses.**
- **`load_misses`** counts every load whose first access missed, including secondary misses merged
  into an existing MSHR.
- **Multicore aggregate IPC** includes spin-wait instructions.

### Timing and verification

- **Timing is not calibrated** against real hardware. Cycle counts are exact for the documented model
  only.
- **The SC enumerator handles small, loop-free programs.** It raises `EnumerationLimit` otherwise.
  Larger and looping programs are covered by co-simulation in retirement order instead.
- **Shared specification:** the reference and the simulator share only the address-map constants and
  exception-cause numbering. The decoder used by the simulator is cross-checked by the reference's own
  decoder through co-simulation and by known-encoding tests.

### Performance

- **Host speed is about 1–2.5 × 10⁵ simulated instructions per second.**

## Repository

The source lives at https://github.com/HusenZ/CycleForge.
