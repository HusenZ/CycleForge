"""Out-of-order pipeline behaviour: renaming, OoO completion with in-order
retirement, resource exhaustion, branch recovery, memory dependences and
precise exceptions.  Every run co-simulates against the reference."""
from dataclasses import replace

import pytest

from cycleforge import SimConfig, Simulator
from cycleforge.trace import Tracer
from helpers import asm, assert_matches_reference, example, run_ref, run_sim

OOO_PROGRAM = """
_start:
    la   s0, cold
    ld   t0, 0(s0)        # cache miss: tens of cycles
    addi t1, zero, 1      # independent of the load
    addi t2, zero, 2
    addi t3, t1, 3
    add  t4, t0, t1       # depends on the load
    addi t5, t4, 1
    ecall
.data
.balign 64
cold: .dword 41
"""


def test_out_of_order_completion_in_order_retirement():
    prog = asm(OOO_PROGRAM)
    tracer = Tracer("retire")
    sim = Simulator(prog, SimConfig(cosim=True, check_invariants=True), tracer)
    assert sim.run().finished
    recs = [r for r in tracer.records if r["ev"] == "retire"]
    load = next(r for r in recs if r["asm"].startswith("ld t0"))
    indep = [r for r in recs if r["asm"].startswith(("addi t1", "addi t2", "addi t3"))]
    # independent instructions complete long before the older load ...
    assert all(r["x"] < load["x"] for r in indep)
    # ... but retire after it: retirement is in program order
    assert all(r["c"] >= load["c"] for r in indep)
    seqs = [r["seq"] for r in recs]
    assert seqs == sorted(seqs)
    pcs = [r["pc"] for r in recs]
    assert pcs == sorted(pcs)  # straight-line program: retire order == address order
    assert sim.regs(0)[30] == 43
    assert recs[-1]["asm"] == "ecall"  # trace includes disassembly


def _stalls(sim, reason):
    return sim.cores[0].stats["dispatch_stall_" + reason]


def test_rob_exhaustion_and_recovery():
    body = "\n".join(f"    addi t{1 + i % 6}, zero, {i}" for i in range(40))
    prog = asm(f"_start:\n la s0, cold\n ld t0, 0(s0)\n{body}\n add a0, t0, t1\n ecall\n"
               ".data\n.balign 64\ncold: .dword 1\n")
    sim = run_sim(prog, config=SimConfig().with_core(rob_size=8), invariants=True)
    assert _stalls(sim, "rob_full") > 20      # ROB full behind the missing load
    assert sim.result.retired == 3 + 40 + 1 + 1  # la(2) ld, 40 addi, add, ecall


def test_rob_full_during_misprediction():
    prog = example("bubble_sort")
    cfg = SimConfig().with_core(rob_size=8, predictor="random")
    sim = run_sim(prog, config=cfg)
    st = sim.cores[0].stats
    assert st["dispatch_stall_rob_full"] > 0 and st["recoveries_branch"] > 100
    assert_matches_reference(sim, run_ref(prog))


@pytest.mark.parametrize("kw,reason", [
    (dict(iq_size=2), "iq_full"),
    (dict(lq_size=1), "lq_full"),
    (dict(sq_size=1), "sq_full"),
    (dict(num_pregs=34), "no_free_preg"),
    (dict(max_branch_checkpoints=1), "no_checkpoint"),
])
def test_resource_exhaustion_stalls_but_stays_correct(kw, reason):
    prog = example("matmul")
    sim = run_sim(prog, config=SimConfig().with_core(**kw))
    assert _stalls(sim, reason) > 0
    assert sim.cores[0].exit_code == 18560


def test_register_renaming_handles_waw_war_raw():
    prog = asm("""
    _start:
        li t0, 1
        add t1, t0, t0     # RAW
        add t0, t1, t1     # WAR on t0 (reads old t0 via t1), WAW on t0
        add t0, t0, t0     # RAW on the new t0
        mv t2, t0
        li t0, 100         # WAW while t2 still needs the old value
        add a0, t2, t0
        ecall
    """)
    sim = run_sim(prog, invariants=True)
    assert sim.cores[0].exit_code == 8 + 100


BRANCHY = """
_start:
    li s0, 200
    li a0, 0
loop:
    andi t0, s0, 3
    beqz t0, skip
    addi a0, a0, 7        # skipped when taken: wrong-path work on mispredict
    li s1, 12345
    li s2, 999
    add s3, s1, s2
skip:
    andi t1, s0, 5
    bnez t1, loop_end
    addi a0, a0, -1
loop_end:
    addi s0, s0, -1
    bnez s0, loop
    ecall
"""


@pytest.mark.parametrize("predictor", ["static", "bimodal", "gshare", "random"])
def test_branch_prediction_and_rollback(predictor):
    prog = asm(BRANCHY)
    sim = run_sim(prog, config=SimConfig().with_core(predictor=predictor), invariants=True)
    st = sim.cores[0].stats
    assert st["retired_branch"] > 0
    assert st["recoveries_branch"] > 0
    assert_matches_reference(sim, run_ref(prog))


def test_predictor_quality_ordering():
    prog = asm(BRANCHY)
    rates = {}
    for p in ("random", "gshare"):
        sim = run_sim(prog, config=SimConfig().with_core(predictor=p), cosim=False)
        rates[p] = sim.cores[0].stats["branch_mispredicts"]
    assert rates["gshare"] < rates["random"]


def test_wrong_path_traps_and_ecall_are_discarded():
    prog = asm("""
    _start:
        li t0, 1
        bnez t0, ok          # static predictor guesses not-taken
        ld a0, 0(zero)       # wrong path: would fault
        .word 0              # wrong path: illegal instruction
        ecall                # wrong path: would halt
    ok:
        li a0, 5
        ecall
    """)
    sim = run_sim(prog, config=SimConfig().with_core(predictor="static"), invariants=True)
    core = sim.cores[0]
    assert core.trap is None and core.exit_code == 5
    assert core.stats["recoveries_branch"] == 1 and core.stats["fetched"] > core.stats["retired"]


def test_return_address_stack_and_deep_recursion():
    prog = example("fib_recursive")
    sim = run_sim(prog, invariants=False)
    st = sim.cores[0].stats
    assert sim.cores[0].exit_code == 610
    assert st["retired_jalr"] > 900 and st["jalr_mispredicts"] < st["retired_jalr"] * 0.2


MEMDEP = """
_start:
    la   s0, buf
    la   s1, ptr
    li   s2, 20
loop:
    ld   t0, 0(s1)        # slow: the store address depends on this load
    xor  t0, t0, s3
    xor  t0, t0, s3
    addi t1, s2, 100
    sd   t1, 0(t0)        # store to buf, address unknown for a while
    ld   a0, 0(s0)        # younger load of the same address
    add  s4, s4, a0
    addi s2, s2, -1
    bnez s2, loop
    mv   a0, s4
    ecall
.data
.balign 64
buf: .dword 5
.balign 64
ptr: .dword buf
"""


def test_memory_dependence_speculation_and_violation_recovery():
    prog = asm(MEMDEP)
    expected = sum(i + 100 for i in range(1, 21))
    sim = run_sim(prog, invariants=True)
    st = sim.cores[0].stats
    assert sim.cores[0].exit_code == expected
    assert st["memory_order_violations"] >= 1
    # the wait table stops repeated violations from the same load
    assert st["memory_order_violations"] <= 3
    assert st["loads_forwarded"] > 0


def test_memory_dependence_conservative_mode():
    prog = asm(MEMDEP)
    sim = run_sim(prog, config=SimConfig().with_core(mem_dep_speculation=False))
    st = sim.cores[0].stats
    assert st["memory_order_violations"] == 0 and st["load_wait_unknown_store"] > 0
    assert sim.cores[0].exit_code == sum(i + 100 for i in range(1, 21))


def test_store_load_forwarding_and_partial_overlap():
    prog = example("memory_ops")
    sim = run_sim(prog, invariants=True)
    st = sim.cores[0].stats
    assert st["loads_forwarded"] > 0
    assert st["load_wait_partial_overlap"] > 0
    assert_matches_reference(sim, run_ref(prog))
    assert sim.regs(0)[11] == len("CycleForge")


TRAP_BODIES = [
    "li t0, 0x10001\n ld a0, 0(t0)",
    "li t0, 0x10002\n sw a0, 0(t0)",
    "li t0, 0x800\n ld a0, 0(t0)",
    "li t0, 0x1000\n sd a0, 0(t0)",
    "ebreak",
    ".word 0x02b50533",
    "li t0, 0x2002\n jalr zero, 0(t0)",
    "li t0, 0x9000\n jr t0",
]


@pytest.mark.parametrize("body", TRAP_BODIES)
def test_precise_exceptions_match_reference(body):
    # Younger independent work is fetched and executed before the trap is taken
    # at the ROB head; none of it may become architectural.
    younger = "\n".join(f" addi s{2 + i}, zero, {i + 1}" for i in range(8))
    prog = asm(f"""
    _start:
        la s0, data
        li s1, 42
        sd s1, 0(s0)
        {body}
        {younger}
        li t6, 7
        sd t6, 8(s0)
        ecall
    .data
    data: .dword 0, 0
    """)
    sim = run_sim(prog, invariants=True)
    core = sim.cores[0]
    assert core.trap is not None
    assert_matches_reference(sim, run_ref(prog))
    assert sim.read_mem(prog.symbol("data") + 8) == 0
    assert all(sim.regs(0)[r] == 0 for r in range(18, 26))


def test_exception_after_executed_younger_work():
    prog = example("exception_load_fault")
    sim = run_sim(prog)
    core = sim.cores[0]
    assert core.trap.cause == 5 and core.trap.tval == 0x100
    assert sim.regs(0)[18] == 12 and sim.regs(0)[19] == 0
    assert core.stats["issued"] > core.stats["retired"]   # younger work did execute
    assert_matches_reference(sim, run_ref(prog))


def test_cycle_limit_reports_unfinished():
    prog = asm("_start: j _start")
    sim = Simulator(prog, SimConfig())
    res = sim.run(max_cycles=500)
    assert not res.finished and res.cycles == 500 and res.retired > 100


def test_invariant_checks_on_examples():
    for name in ("fibonacci", "bubble_sort", "memory_ops", "alu_mix"):
        prog = example(name)
        sim = run_sim(prog, invariants=True,
                      config=replace(SimConfig().with_core(predictor="random", rob_size=16, num_pregs=48)))
        assert_matches_reference(sim, run_ref(prog))
