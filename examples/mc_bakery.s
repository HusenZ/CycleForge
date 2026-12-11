# Lamport's bakery lock on 4 cores (run with --cores 4): no atomic
# instructions, correct only under sequential consistency.
# Each hart enters the critical section ITERS times; counter = 4 * ITERS = 40.
.equ NHARTS, 4
.equ ITERS, 10
.text
_start:
    mv   s0, a0                 # i
    la   s1, choosing
    la   s2, number
    la   s3, counter
    slli t0, s0, 6
    add  s4, s1, t0             # &choosing[i]   (one cache line each)
    add  s5, s2, t0             # &number[i]
    li   s6, ITERS
acquire:
    li   t0, 1
    sd   t0, 0(s4)              # choosing[i] = 1
    li   t1, 0                  # max(number[])
    li   t2, 0
max_loop:
    slli t3, t2, 6
    add  t3, t3, s2
    ld   t4, 0(t3)
    bgeu t1, t4, max_next
    mv   t1, t4
max_next:
    addi t2, t2, 1
    li   t5, NHARTS
    blt  t2, t5, max_loop
    addi t1, t1, 1
    sd   t1, 0(s5)              # number[i] = max + 1
    sd   zero, 0(s4)            # choosing[i] = 0
    mv   s7, t1
    li   t2, 0                  # j
wait_j:
    beq  t2, s0, next_j
    slli t3, t2, 6
    add  t6, t3, s1
wait_choosing:
    ld   t4, 0(t6)
    bnez t4, wait_choosing
    add  t6, t3, s2
wait_number:
    ld   t4, 0(t6)              # number[j]
    beqz t4, next_j
    bltu t4, s7, wait_number    # j holds a smaller ticket
    bne  t4, s7, next_j         # j holds a larger ticket
    bltu t2, s0, wait_number    # equal tickets: lower hart id first
next_j:
    addi t2, t2, 1
    li   t5, NHARTS
    blt  t2, t5, wait_j
    ld   t0, 0(s3)              # critical section
    addi t0, t0, 1
    sd   t0, 0(s3)
    sd   zero, 0(s5)            # number[i] = 0
    addi s6, s6, -1
    bnez s6, acquire
    ecall
.data
.balign 64
choosing: .zero NHARTS*64
number:   .zero NHARTS*64
counter:  .dword 0
