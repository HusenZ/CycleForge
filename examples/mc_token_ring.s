# Token ring on 4 cores (run with --cores 4).  A token travels
# 0 -> 1 -> 2 -> 3 -> 0 for ROUNDS rounds; the holder adds (hart id + 1)
# to a shared accumulator.  Exercises cache-to-cache transfers and
# invalidations every hop.  acc = ROUNDS * (1+2+3+4) = 200.
.equ NHARTS, 4
.equ ROUNDS, 20
.text
_start:
    mv   s0, a0
    la   s1, mailbox
    la   s2, acc
    slli t0, s0, 6
    add  s3, s1, t0             # my mailbox
    addi t1, s0, 1
    li   t2, NHARTS
    blt  t1, t2, nowrap
    li   t1, 0
nowrap:
    slli t1, t1, 6
    add  s4, s1, t1             # next hart's mailbox
    li   s5, 1                  # token value expected in this round
    li   s6, ROUNDS
round:
    ld   t0, 0(s3)
    bne  t0, s5, round          # spin until the token arrives
    ld   t1, 0(s2)
    addi t2, s0, 1
    add  t1, t1, t2
    sd   t1, 0(s2)
    mv   t3, s5
    li   t4, NHARTS-1
    bne  s0, t4, pass
    addi t3, t3, 1              # wrapping to hart 0 starts the next round
pass:
    sd   t3, 0(s4)
    addi s5, s5, 1
    addi s6, s6, -1
    bnez s6, round
    ecall
.data
.balign 64
mailbox: .dword 1
.zero NHARTS*64-8
acc:     .dword 0
