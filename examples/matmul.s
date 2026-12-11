# 8x8 integer matrix multiply C = A * B.  RV64I has no multiply
# instruction, so products use a shift-and-add subroutine.
# A[i][j] = i + j + 1,  B[i][j] = ((i + 2j) & 7) + 1.   a0 = sum of C.
.equ N, 8
.text
_start:
    la   s0, A
    la   s1, B
    la   s2, C
    li   s3, 0                  # i
init_i:
    li   s4, 0                  # j
init_j:
    slli t0, s3, 3
    add  t0, t0, s4
    slli t0, t0, 3              # byte offset of [i][j]
    add  t1, s3, s4
    addi t1, t1, 1
    add  t2, s0, t0
    sd   t1, 0(t2)
    slli t3, s4, 1
    add  t3, t3, s3
    andi t3, t3, 7
    addi t3, t3, 1
    add  t2, s1, t0
    sd   t3, 0(t2)
    addi s4, s4, 1
    li   t4, N
    blt  s4, t4, init_j
    addi s3, s3, 1
    blt  s3, t4, init_i

    li   s3, 0                  # i
mm_i:
    li   s4, 0                  # j
mm_j:
    li   s5, 0                  # k
    li   s6, 0                  # accumulator
mm_k:
    slli t0, s3, 3
    add  t0, t0, s5
    slli t0, t0, 3
    add  t0, t0, s0
    ld   a0, 0(t0)              # A[i][k]
    slli t0, s5, 3
    add  t0, t0, s4
    slli t0, t0, 3
    add  t0, t0, s1
    ld   a1, 0(t0)              # B[k][j]
    call mul
    add  s6, s6, a0
    addi s5, s5, 1
    li   t4, N
    blt  s5, t4, mm_k
    slli t0, s3, 3
    add  t0, t0, s4
    slli t0, t0, 3
    add  t0, t0, s2
    sd   s6, 0(t0)
    addi s4, s4, 1
    blt  s4, t4, mm_j
    addi s3, s3, 1
    blt  s3, t4, mm_i

    li   a0, 0
    mv   t0, s2
    li   t1, N*N
sum:
    ld   t2, 0(t0)
    add  a0, a0, t2
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, sum
    ecall

mul:                            # a0 = a0 * a1 (clobbers t0, t1)
    li   t0, 0
mul_loop:
    andi t1, a1, 1
    beqz t1, mul_skip
    add  t0, t0, a0
mul_skip:
    slli a0, a0, 1
    srli a1, a1, 1
    bnez a1, mul_loop
    mv   a0, t0
    ret
.data
.balign 64
A: .zero N*N*8
B: .zero N*N*8
C: .zero N*N*8
