# Sieve of Eratosthenes over a byte array (lbu/sb).  a0 = number of
# primes below N (309 for N = 2048).
.equ N, 2048
.equ SQRT, 46               # floor(sqrt(N)) + 1
.text
_start:
    la   s0, composite
    li   s1, N
    li   t0, 2              # i
outer:
    li   t5, SQRT
    bge  t0, t5, count
    add  t1, s0, t0
    lbu  t2, 0(t1)
    bnez t2, next_i
    slli t3, t0, 1          # j = 2i
    li   t4, 1
mark:
    bge  t3, s1, next_i
    add  t1, s0, t3
    sb   t4, 0(t1)
    add  t3, t3, t0
    j    mark
next_i:
    addi t0, t0, 1
    j    outer
count:
    li   a0, 0
    li   t0, 2
count_loop:
    bge  t0, s1, done
    add  t1, s0, t0
    lbu  t2, 0(t1)
    bnez t2, not_prime
    addi a0, a0, 1
not_prime:
    addi t0, t0, 1
    j    count_loop
done:
    ecall
.data
composite: .zero N
