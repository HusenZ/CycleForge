# Bubble sort of N xorshift64 pseudo-random numbers (unsigned order).
# Many data-dependent branches and store->load forwarding in the inner loop.
# Returns a0 = rotate-xor checksum of the sorted array, a1 = 1 if sorted.
.equ N, 48
.text
_start:
    la   s0, array
    li   s1, N
    li   t0, 0x9E3779B97F4A7C15     # xorshift seed
    mv   t1, s0
    mv   t2, s1
gen:
    slli t3, t0, 13
    xor  t0, t0, t3
    srli t3, t0, 7
    xor  t0, t0, t3
    slli t3, t0, 17
    xor  t0, t0, t3
    sd   t0, 0(t1)
    addi t1, t1, 8
    addi t2, t2, -1
    bnez t2, gen

    addi s2, s1, -1                 # passes left
outer:
    beqz s2, done
    mv   t1, s0
    mv   t2, s2
    li   s3, 0                      # swapped?
inner:
    ld   t3, 0(t1)
    ld   t4, 8(t1)
    bgeu t4, t3, noswap
    sd   t4, 0(t1)
    sd   t3, 8(t1)
    li   s3, 1
noswap:
    addi t1, t1, 8
    addi t2, t2, -1
    bnez t2, inner
    addi s2, s2, -1
    bnez s3, outer
done:
    mv   t1, s0
    addi t2, s1, -1
    li   a1, 1
    li   a0, 0
check:
    ld   t3, 0(t1)
    ld   t4, 8(t1)
    bgeu t4, t3, ordered
    li   a1, 0
ordered:
    xor  a0, a0, t3
    slli t5, a0, 1
    srli t6, a0, 63
    or   a0, t5, t6
    addi t1, t1, 8
    addi t2, t2, -1
    bnez t2, check
    ld   t3, 0(t1)
    xor  a0, a0, t3
    ecall
.data
.balign 8
array: .zero N*8
