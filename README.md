# CycleForge

CycleForge is a multicore RISC-V (RV64I) processor simulator written from scratch in Python. It advances
every core cycle by cycle. Each core is out-of-order and speculative, with register renaming, a reorder
buffer, an issue queue, a load/store queue, branch prediction and misprediction recovery. The cores share
memory through private L1 data caches, which a snooping bus keeps coherent with the MESI protocol. The
memory model is sequential consistency (SC), defined precisely and enforced.

The simulator is checked against an independent reference interpreter. Co-simulation compares every
retired instruction on every core with the reference. Exhaustive SC enumeration supplies the allowed
outcomes for the litmus tests. Nine deliberately broken mechanisms show that the test suite catches real
bugs.

- **Cores:** 1 to 4
- **Python:** 3.10+, standard library only (pytest is needed only for the tests)
- **Runs:** locally; no Docker, cloud, GPU or RISC-V toolchain needed, because a built-in assembler is included

```
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/cycleforge run examples/fib_recursive.s --stats
.venv/bin/python -m pytest            # 434 tests, about 25 s
.venv/bin/cycleforge bench            # 241,671 instructions, all co-simulated
```

---

## Architecture

```
                 +------------------------- one core (x1..4) -------------------------+
  text image --> | FETCH (4/cyc, predecode, gshare/bimodal/static/random, BTB, RAS)   |
                 |   -> fetch queue -> DECODE -> decode queue                          |
                 | RENAME/DISPATCH: RAT + free list + PRF, ROB, IQ, LSQ, branch        |
                 |   checkpoints (stalls by reason: rob/iq/lq/sq/preg/checkpoint)      |
                 | ISSUE oldest-first: 2 ALU, 1 branch unit, 2 AGU (configurable)      |
                 | WRITEBACK: wake-up, branch resolve -> squash + RAT checkpoint       |
                 |            restore, store address -> memory-order violation check   |
                 | LSQ: forwarding, memory-dependence speculation + wait table,        |
                 |      2 load ports, MSHR misses; squash on invalidate/evict          |
                 | COMMIT in order (4/cyc): stores write L1 at commit (needs M/E),     |
                 |      precise traps, ECALL halts                                     |
                 +-----------------------------+---------------------------------------+
                                               | private L1D (MESI, LRU, MSHRs, data)
        ===============================  atomic snooping bus (round-robin)  ===========
                    BusRd / BusRdX / BusUpgr, flush, writeback      |
                                                             main memory (1 MiB)
```

| Component | File | Notes |
|---|---|---|
| ISA definitions, encoder, decoder | `cycleforge/isa.py` | RV64I subset below; everything else decodes as illegal |
| Assembler | `cycleforge/assembler.py` | Two-pass; directives, pseudo-instructions, `%hi/%lo`, full 64-bit `li` |
| Program image and address map | `cycleforge/program.py` | Null page, read-only text, data, per-hart stacks |
| Reference interpreter and SC enumerator | `cycleforge/reference.py` | Independent decoder and semantics (does not import `isa.py` or `core/`) |
| Out-of-order core | `cycleforge/core/core.py` | Pipeline, recovery, LSQ policy, commit, invariant checker |
| Rename unit | `cycleforge/core/rename.py` | RAT, retirement RAT, free list, physical register file |
| Branch predictor | `cycleforge/core/predictor.py` | Static, bimodal, gshare and random; BTB; RAS; speculative history with snapshots |
| LSQ helpers | `cycleforge/core/lsq.py` | Entry states, byte overlap, forwarding |
| ALU semantics | `cycleforge/core/alu.py` | Used only by the core |
| L1 cache | `cycleforge/memory/cache.py` | MESI states, real data, LRU, MSHRs, listener callbacks to the core |
| Bus and MESI protocol | `cycleforge/memory/coherence.py` | Atomic bus, round-robin arbitration, latencies, coherence invariant checker |
| Multicore simulator and co-simulation | `cycleforge/simulator.py` | Cycle loop, deadlock watchdog, co-simulation checks |
| Statistics, traces, CLI, litmus, benchmarks | `stats.py`, `trace.py`, `cli.py`, `litmus.py`, `bench.py` | |

### Supported instruction subset (RV64I)

Supported instructions:

- `LUI AUIPC JAL JALR`
- `BEQ BNE BLT BGE BLTU BGEU`
- `LB LH LW LD LBU LHU LWU SB SH SW SD`
- `ADDI SLTI SLTIU XORI ORI ANDI SLLI SRLI SRAI`
- `ADD SUB SLL SLT SLTU XOR SRL SRA OR AND`
- `ADDIW SLLIW SRLIW SRAIW ADDW SUBW SLLW SRLW SRAW`
- `FENCE ECALL EBREAK`

Not supported: the CSR instructions (Zicsr), FENCE.I, the M, A, F, D and C extensions, privilege modes
and interrupts. Their encodings raise an illegal-instruction exception.

### Execution environment

- **Address map:**
  - `0x0000–0x0FFF`: unmapped (every access faults)
  - `0x1000–0xFFFF`: text, executable and readable but not writable
  - `0x10000–mem_size`: data and stacks
- **Hart start state:** every hart starts at `_start` with `a0 = hart id` and
  `sp = mem_size − hart × 16 KiB`. All other registers are zero.
- **`ECALL`:** terminates the hart; `a0` is its exit code.
- **Exceptions are precise and stop the hart.** There are no trap handlers or CSRs. Every older
  instruction is committed; the faulting instruction and every younger instruction are not. The
  supported causes use RISC-V `mcause` numbering:
  - instruction address misaligned
  - instruction access fault
  - illegal instruction
  - breakpoint
  - load or store address misaligned (misaligned accesses trap)
  - load or store access fault
- **Fault priority:** if an access is both misaligned and out of range, the misaligned exception is
  reported.

### Memory model: sequential consistency

The memory model is SC: there is a single total order of all loads and stores on all harts, consistent
with each hart's program order, and every load returns the value of the latest store to its address in
that order.

The order is defined as follows:

- **Stores** are performed when they retire. There is no post-retirement store buffer; a store needs its
  line in M or E to retire.
- **Loads** are ordered at the cycle they retire.
- **Overall order:** retirement cycle, then core id, then order within the core.

A load may run speculatively, out of order and ahead of older stores. It may forward from an older store
or read the L1. To keep the ordering point valid, a core squashes every load that has obtained a value but
not yet retired when the line it read is invalidated by another core's write or evicted. The load is then
re-executed. Any other core's write must invalidate this core's copy first, so a retired load always
returns the current value in the order above. Co-simulation checks this claim on every run (see below).

`FENCE` is accepted and has no effect, because every access is already SC.

**This is not RVWMO.** The implementation does not claim RISC-V weak memory model compliance. SC is
strictly stronger than RVWMO, so every SC execution is RVWMO-legal, but the converse does not hold.

### Timing model (simplifications)

- **Cycle counts are exact for the modelled microarchitecture**, but the model is not calibrated against
  real hardware.
- **Instruction fetch** reads the text image directly; there is no I-cache.
- **Results** are computed at issue and become visible at writeback, after a latency set per unit.
  Functional units are fully pipelined.
- **The bus is atomic.** It handles one transaction at a time, and that transaction completes atomically.
  Latencies by kind:
  - memory: 40 cycles
  - cache-to-cache: 16 cycles
  - upgrade: 8 cycles
  - dirty writeback: adds 10 cycles of bus occupancy
  - optional seeded jitter can be added on top
- **There is no L2.** Main memory is flat.
- **One store commits per cycle.**

---

## How correctness is verified

1. **Independent reference interpreter** (`reference.py`). It has its own bit-level decoder and its own
   arithmetic. Its semantics are pinned by tests against values computed in Python.
2. **Co-simulation** (`--cosim`, used by nearly every test). Each time a core retires an instruction, the
   reference executes the same hart's next instruction, and the two results are compared:
   - PC
   - instruction word
   - destination register and value
   - store address and data
   - load value
   - trap cause, PC and tval
   - halting

   The reference is driven in the simulator's global retirement order, so every retired load on every
   core is checked against the SC value at its ordering point. This holds even for racy programs. At the
   end of the run the register files, traps and the full memory image are compared.
3. **SC litmus tests:** SB, MP, MP+delay, LB, IRIW, 2+2W, CoRR, WRC, R and SB4, each cold and with warm
   caches.
   - The reference enumerates every SC interleaving to get the allowed outcome set; partial-order
     reduction and state memoisation keep this tractable.
   - The simulator is run over 100 seeds, which randomise core start skew and bus jitter. Its outcomes
     must be a subset of the allowed set, and it must show at least 2 distinct outcomes.
   - Each test's classically forbidden outcome must be absent from the enumeration, which checks the
     reference itself.
4. **Invariant checker** (`--check-invariants`), run every cycle:
   - The ROB, issue queue and LSQ are ordered and consistent.
   - The speculative RAT equals the retirement RAT plus the in-flight renames.
   - Every physical register is free or live exactly once.
   - Each branch checkpoint equals the RAT reconstructed by walking the ROB.
   - MESI single-writer holds, and every clean copy equals memory.
5. **Mutation testing.** `SimConfig(faults=...)` turns on deliberately incorrect mechanisms. Each one must
   be caught, and its control run without the fault must pass:

   | Fault | Breaks | Caught by |
   |---|---|---|
   | `no_rat_restore` | RAT restore on mispredict | retirement-map check, invariant checker |
   | `no_freelist_recovery` | free-list recovery | invariant checker, deadlock watchdog |
   | `ooo_retire` | in-order retirement | co-simulation |
   | `exception_commits_younger` | precise exceptions | co-simulation, final-state comparison |
   | `no_mem_dep_check` | memory-order violation detection | co-simulation, final state |
   | `stale_forward` | store-to-load forwarding | co-simulation, final state |
   | `no_snoop_squash` | SC load squashing | litmus tests (SB, MP+delay, R, SB4), co-simulation |
   | `no_invalidate_sharers` | MESI invalidation | coherence invariants, stale-read test, wrong results |
   | `wrong_mesi_exclusive` | MESI E/S decision | coherence invariants, stale-read test, wrong results |
6. **Random differential testing.** Generated programs mix every ALU operation, loads and stores of every
   width at fixed and data-dependent addresses, data-dependent branches, and optional traps.
   - 80 single-core programs run under aggressive configurations: random predictor, tiny ROB, queues and
     register file, tiny caches, and conservative memory-dependence mode.
   - 48 racy 2-, 3- and 4-core programs run on a shared buffer, all co-simulated.

---

## Command-line interface

```
cycleforge run PROGRAM.s|.bin [--cores N] [--max-cycles N] [--seed S] [--start-delay N] [--jitter N]
               [--predictor static|bimodal|gshare|random] [--rob N] [--iq N] [--lq N] [--sq N]
               [--pregs N] [--width N] [--l1-size B] [--l1-assoc N] [--line-size B]
               [--no-mem-dep-speculation] [--cosim] [--check-invariants]
               [--regs] [--mem ADDR|SYMBOL[:LEN]] [--stats] [--json-stats FILE]
               [--trace FILE.jsonl] [--trace-level retire|pipeline|full] [--fault NAME]
cycleforge ref PROGRAM [--cores N] [--regs] [--mem ...]      # reference interpreter only
cycleforge asm PROGRAM [-o OUT.bin] [--listing]               # assemble / disassemble
cycleforge litmus [NAME ...] [--seeds N] [--fault NAME] [--emit DIR]
cycleforge bench [--quick] [--output FILE]
```

Examples:

```
cycleforge run examples/mc_bakery.s --cores 4 --cosim --stats --mem counter
cycleforge run examples/bubble_sort.s --predictor random --rob 8 --regs
cycleforge run examples/mc_token_ring.s --cores 4 --trace ring.jsonl --trace-level full
cycleforge run examples/exception_load_fault.s --regs --mem data:16
cycleforge litmus SB MP+delay --seeds 200
cycleforge litmus SB --fault no_snoop_squash      # shows the SC violation the fault causes
```

**Exit status of `run`:**

- `0`: every core halted
- `2`: the cycle limit was reached
- `3`: a simulation error (co-simulation mismatch or deadlock)
- `1`: bad input

**Traces** are JSON Lines and deterministic. `retire` records each retired instruction or trap with the
cycles at which it was fetched (`f`), renamed (`r`), issued (`i`), completed (`x`) and retired (`c`).
`pipeline` adds squash and recovery events. `full` adds every bus transaction with the resulting MESI
states of all caches.

### Statistics

All statistics are counters incremented by the mechanism they describe; see `cycleforge/stats.py`.

- **Per core:** cycles, retired, IPC, fetched, squashed, retired branches, mispredicts and their rate,
  JALR mispredicts.
- **Recoveries per core,** by cause: branch, memory dependence, snoop invalidation, snoop eviction.
- **Stall cycles per core:** dispatch stall cycles by reason, frontend-empty cycles, commit-idle cycles,
  store-permission stall cycles.
- **L1 statistics per core:** load hits, misses and forwards, store hits and misses, evictions, received
  invalidations.
- **Bus:** BusRd, BusRdX and BusUpgr; invalidations, flushes, writebacks, cache-to-cache transfers,
  memory reads; busy cycles and queue-wait cycles.

---

## Measured results

Measured with `cycleforge bench` (co-simulation on) on Python 3.14 on Apple Silicon. Full data is in
`docs/benchmark_results.json`.

| Workload | Cores | Cycles | Retired | IPC | Mispredict % | L1 load miss % | Invalidations | C2C |
|---|---|---|---|---|---|---|---|---|
| fibonacci | 1 | 655 | 626 | 0.96 | 18.2 | 0.0 | 0 | 0 |
| fib_recursive | 1 | 8,837 | 20,712 | 2.34 | 9.3 | 0.0 | 0 | 0 |
| bubble_sort | 1 | 5,530 | 9,731 | 1.76 | 15.6 | 0.1 | 0 | 0 |
| matmul | 1 | 9,725 | 18,748 | 1.93 | 11.8 | 0.0 | 0 | 0 |
| sieve | 1 | 15,128 | 29,636 | 1.96 | 5.4 | 0.2 | 0 | 0 |
| alu_mix | 1 | 6,016 | 10,213 | 1.70 | 6.5 | 0.0 | 0 | 0 |
| memory_ops | 1 | 151 | 180 | 1.19 | 52.0 | 36.4 | 0 | 0 |
| mc_parallel_sum | 4 | 3,154 | 6,811 | 2.16 | 12.5 | 4.3 | 5 | 7 |
| mc_peterson | 2 | 9,302 | 19,502 | 2.10 | 1.4 | 18.2 | 301 | 301 |
| mc_bakery | 4 | 11,403 | 31,483 | 2.76 | 1.7 | 10.8 | 306 | 132 |
| mc_token_ring | 4 | 5,781 | 35,101 | 6.07 | 1.1 | 7.5 | 161 | 158 |
| mc_spsc_queue | 2 | 3,351 | 9,748 | 2.91 | 7.2 | 32.2 | 104 | 104 |
| mc_bakery (seed 1, skew) | 4 | 11,422 | 32,398 | 2.84 | 1.7 | 10.5 | 306 | 132 |
| mc_peterson (seed 1, skew) | 2 | 8,099 | 16,782 | 2.07 | 1.7 | 18.3 | 260 | 260 |
| **Total** | | **98,554** | **241,671** | | | | | |

All 241,671 retired instructions were co-simulated in 2.1 s of host time (about 114k instructions per
second with co-simulation, and about 150–260k without).

Multicore IPC is aggregated over all cores and includes spin-wait instructions, so it measures pipeline
throughput rather than useful work.

**Parameter sweeps** (also in the JSON):

- **Predictor, on bubble_sort:**

  | Predictor | Mispredict rate | IPC |
  |---|---|---|
  | static | 72.5% | 0.79 |
  | bimodal | 16.6% | 1.67 |
  | gshare | 15.6% | 1.76 |
  | random | 50.2% | 1.00 |

- **ROB size, on matmul:**

  | ROB entries | IPC |
  |---|---|
  | 8 | 1.49 |
  | 16 | 1.74 |
  | 32 | 1.85 |
  | 64 | 1.93 |
  | 128 | 1.95 |

- **Pipeline width, on sieve:**

  | Width | IPC |
  |---|---|
  | 1 | 0.89 |
  | 2 | 1.49 |
  | 4 | 1.96 |

- **L1 size, on bubble_sort** (direct-mapped, 32-byte lines):

  | L1 size | Load miss rate | IPC | Dirty writebacks |
  |---|---|---|---|
  | 128 B | 62.1% | 0.69 | 223 |
  | 256 B | 23.9% | 1.11 | not reported |
  | 512 B | 0.1% | 1.69 | not reported |

- **Memory latency, on mc_token_ring:**

  | Memory latency | Cycles |
  |---|---|
  | 20 | 4,021 |
  | 40 | 5,295 |
  | 100 | 8,955 |

---

## Repository layout

```
cycleforge/          simulator package (core/, memory/, reference, assembler, CLI ...)
examples/            RISC-V workloads (*.s) and generated litmus programs (litmus/*.s)
tests/               pytest suite (434 tests) + random program generator
docs/                benchmark_results.json
PLAN.md              milestone plan, invariants, acceptance criteria (with status)
HANDOFF.md           current state, how to work on it, limitations
```

## Development

```
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest                    # full suite
.venv/bin/python -m pytest tests/test_mutations.py -v
.venv/bin/cycleforge bench                    # rewrites docs/benchmark_results.json
.venv/bin/cycleforge litmus --emit examples/litmus
```

## Limitations

These are known and deliberate in this version; `HANDOFF.md` has the details.

- **Memory model:** SC only, with no RVWMO and no TSO store buffer. `FENCE` has no effect.
- **ISA scope:** no atomics (A extension), M extension, CSRs, privilege modes, interrupts, virtual memory
  or trap handlers. Exceptions and ECALL halt the hart.
- **Memory hierarchy:** no I-cache, no L2, one atomic bus, flat main memory.
- **Text segment:** read-only, so there is no self-modifying code.
- **Timing:** not calibrated against real silicon.
- **Cache statistics** include wrong-path accesses, which really happen in the model.
- **Speed:** Python throughput is about 10⁵ instructions per second.

## License

MIT, see `LICENSE`.
