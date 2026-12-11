# Parallel reduction on 4 cores (run with --cores 4).
# Each hart fills and sums its own 128-element slice of array[i] = 3i + 1,
# publishes its partial sum and sets its done flag; hart 0 waits for every
# flag and combines.  total = sum_{i<512} (3i + 1) = 392960.
# The partial sums share one cache line (false sharing -> coherence traffic).
.equ NHARTS, 4
.equ CHUNK, 128
.text
_start:
    la   s0, array
    slli t0, a0, 10             # hart * CHUNK * 8
    add  s1, s0, t0             # my slice
    slli t1, a0, 7              # first index = hart * CHUNK
    li   t2, CHUNK
    mv   t3, s1
gen:
    slli t4, t1, 1
    add  t4, t4, t1
    addi t4, t4, 1              # 3i + 1
    sd   t4, 0(t3)
    addi t1, t1, 1
    addi t3, t3, 8
    addi t2, t2, -1
    bnez t2, gen
    li   t2, CHUNK
    mv   t3, s1
    li   s2, 0
sum:
    ld   t4, 0(t3)
    add  s2, s2, t4
    addi t3, t3, 8
    addi t2, t2, -1
    bnez t2, sum
    la   t0, partial
    slli t1, a0, 3
    add  t0, t0, t1
    sd   s2, 0(t0)              # publish partial sum ...
    la   t0, done
    slli t1, a0, 6
    add  t0, t0, t1
    li   t1, 1
    sd   t1, 0(t0)              # ... then the flag (SC keeps this order)
    bnez a0, finish
    li   t5, 1                  # hart 0: wait for harts 1..3
join:
    li   t6, NHARTS
    bge  t5, t6, combine
    la   t0, done
    slli t1, t5, 6
    add  t0, t0, t1
spin:
    ld   t2, 0(t0)
    beqz t2, spin
    addi t5, t5, 1
    j    join
combine:
    la   t0, partial
    li   t1, NHARTS
    li   a0, 0
comb:
    ld   t2, 0(t0)
    add  a0, a0, t2
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, comb
    la   t0, total
    sd   a0, 0(t0)
    ecall
finish:
    mv   a0, s2
    ecall
.data
.balign 64
array:   .zero NHARTS*CHUNK*8
.balign 64
partial: .zero 64
.balign 64
done:    .zero NHARTS*64
total:   .dword 0
