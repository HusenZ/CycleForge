# Mixes every RV64I ALU operation, including the 32-bit "W" forms and
# edge-case shifts, into a running hash.  a0 = hash.
.equ ITERS, 200
.text
_start:
    li   s0, 0x0123456789ABCDEF
    li   s1, -7
    li   s2, ITERS
    li   a0, 0x5555
loop:
    addw  t0, s0, s1
    subw  t1, s1, s0
    sllw  t2, s0, s1
    srlw  t3, s0, s1
    sraw  t4, s1, s2
    addiw t5, s0, -2048
    slliw t6, s0, 31
    srliw a1, s1, 5
    sraiw a2, s1, 3
    sra   a3, s1, s2
    srl   a4, s1, s2
    slt   a5, s1, s0
    sltu  a6, s1, s0
    slti  a7, s0, -1
    xor   a0, a0, t0
    add   a0, a0, t1
    xor   a0, a0, t2
    sub   a0, a0, t3
    or    t2, t4, t5
    and   t3, t6, a1
    xor   a0, a0, t2
    add   a0, a0, t3
    xor   a0, a0, a2
    add   a0, a0, a3
    xor   a0, a0, a4
    add   a0, a0, a5
    add   a0, a0, a6
    add   a0, a0, a7
    sltiu t0, a0, 1000
    add   a0, a0, t0
    xori  t1, a0, -1
    ori   t2, t1, 0x7F
    andi  t3, t2, 0x3F0
    sll   t4, a0, s2
    srai  t5, a0, 61
    srli  t6, a0, 3
    slli  a1, a0, 17
    xor   a0, a1, t6
    add   a0, a0, t3
    xor   a0, a0, t4
    add   a0, a0, t5
    lui   t0, 0xFEDCB
    auipc t1, 0
    xor   a0, a0, t0
    slli  s0, s0, 1             # evolve the inputs
    srli  t2, a0, 63
    or    s0, s0, t2
    xor   s0, s0, a0
    addi  s1, s1, 3
    addi  s2, s2, -1
    bnez  s2, loop
    ecall
