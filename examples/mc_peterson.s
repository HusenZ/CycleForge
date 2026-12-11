# Peterson's mutual exclusion on 2 cores (run with --cores 2).
# Each hart increments a shared counter N times inside the critical section.
# Peterson's algorithm is only correct under sequential consistency: on a
# machine with store buffering (TSO) both harts could enter together.
# counter = 2N = 100.
.equ N, 50
.text
_start:
    la   s0, flag
    la   s1, turn
    la   s2, counter
    mv   s3, a0                 # me
    xori s4, a0, 1              # other
    slli t0, s3, 6
    add  s5, s0, t0             # &flag[me]
    slli t0, s4, 6
    add  s6, s0, t0             # &flag[other]
    li   s7, N
loop:
    li   t0, 1
    sd   t0, 0(s5)              # flag[me] = 1
    sd   s4, 0(s1)              # turn = other
wait:
    ld   t1, 0(s6)
    beqz t1, enter              # other not interested
    ld   t2, 0(s1)
    beq  t2, s4, wait           # other's turn: spin
enter:
    ld   t3, 0(s2)              # critical section
    addi t3, t3, 1
    sd   t3, 0(s2)
    sd   zero, 0(s5)            # flag[me] = 0
    addi s7, s7, -1
    bnez s7, loop
    ecall
.data
.balign 64
flag:    .zero 128
turn:    .dword 0
.balign 64
counter: .dword 0
