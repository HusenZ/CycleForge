"""Random RV64I program generator for differential testing.

Programs run a randomly generated loop body a fixed number of times, so they
always terminate.  Bodies mix every ALU operation, loads and stores of all
widths to a small shared buffer (fixed and data-dependent addresses, so
memory-dependence speculation and forwarding are exercised), and forward
conditional branches with data-dependent outcomes.  Optionally an access
that traps is placed at a random point.
"""
from __future__ import annotations

import random

R_OPS = ["add", "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and",
         "addw", "subw", "sllw", "srlw", "sraw"]
I_OPS = ["addi", "slti", "sltiu", "xori", "ori", "andi", "addiw"]
SH_OPS = [("slli", 64), ("srli", 64), ("srai", 64), ("slliw", 32), ("srliw", 32), ("sraiw", 32)]
LOADS = [("lb", 1), ("lbu", 1), ("lh", 2), ("lhu", 2), ("lw", 4), ("lwu", 4), ("ld", 8)]
STORES = [("sb", 1), ("sh", 2), ("sw", 4), ("sd", 8)]
BRANCHES = ["beq", "bne", "blt", "bge", "bltu", "bgeu"]

DEST = ["t0", "t1", "t2", "t3", "t4", "t5", "s1", "s2", "s3", "s4", "s5", "s6", "a1", "a2", "a3", "a4", "zero"]
SRC = DEST + ["a0", "s11"]
BUF = 256


def random_program(rng: random.Random, body_len: int = 40, iters: int = 6, trap: bool = False) -> str:
    out = ["_start:", "    la s11, buf", "    li s10, %d" % iters]
    for r in DEST[:-1]:
        out.append(f"    li {r}, {rng.getrandbits(rng.choice([4, 12, 32, 64]))}")
    out.append("loop:")
    label = 0
    pending = []  # (remaining instructions, label)
    trap_at = rng.randrange(body_len) if trap else -1
    for i in range(body_len):
        if i == trap_at:
            kind = rng.choice(["misaligned", "null", "text_store"])
            if kind == "misaligned":
                out.append(f"    ld t0, {rng.choice([1, 3, 5])}(s11)")
            elif kind == "null":
                out.append("    ld t0, 0(zero)")
            else:
                out.append("    la t6, _start\n    sd t0, 0(t6)")
        r = rng.random()
        rd, a, b = rng.choice(DEST), rng.choice(SRC), rng.choice(SRC)
        if r < 0.30:
            out.append(f"    {rng.choice(R_OPS)} {rd}, {a}, {b}")
        elif r < 0.45:
            out.append(f"    {rng.choice(I_OPS)} {rd}, {a}, {rng.randint(-2048, 2047)}")
        elif r < 0.52:
            op, w = rng.choice(SH_OPS)
            out.append(f"    {op} {rd}, {a}, {rng.randrange(w)}")
        elif r < 0.54:
            out.append(f"    lui {rd}, {rng.randrange(1 << 20)}")
        elif r < 0.68:
            op, size = rng.choice(LOADS)
            if rng.random() < 0.5:
                out.append(f"    {op} {rd}, {rng.randrange(0, BUF, size)}(s11)")
            else:  # data-dependent, aligned address inside buf
                out.append(f"    andi t6, {a}, {(BUF - 1) & ~(size - 1)}")
                out.append("    add t6, t6, s11")
                out.append(f"    {op} {rd}, 0(t6)")
        elif r < 0.82:
            op, size = rng.choice(STORES)
            if rng.random() < 0.5:
                out.append(f"    {op} {a}, {rng.randrange(0, BUF, size)}(s11)")
            else:
                out.append(f"    andi t6, {b}, {(BUF - 1) & ~(size - 1)}")
                out.append("    add t6, t6, s11")
                out.append(f"    {op} {a}, 0(t6)")
        else:
            label += 1
            out.append(f"    {rng.choice(BRANCHES)} {a}, {b}, L{label}")
            pending.append([rng.randint(1, 5), f"L{label}"])
        for p in pending:
            p[0] -= 1
        for p in [p for p in pending if p[0] <= 0]:
            out.append(f"{p[1]}:")
            pending.remove(p)
    for p in pending:
        out.append(f"{p[1]}:")
    out += ["    addi s10, s10, -1", "    bnez s10, loop", "    ecall",
            ".data", ".balign 64", f"buf: .zero {BUF}"]
    return "\n".join(out) + "\n"
