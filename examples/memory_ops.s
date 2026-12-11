# Mixed-width loads and stores: store-to-load forwarding (full containment),
# partial overlaps (the load must wait for the stores to commit), sign/zero
# extension, strlen and memcpy.  a0 = checksum, a1 = strlen("CycleForge").
.text
_start:
    la   s0, buf
    li   t0, 0x1122334455667788
    sd   t0, 0(s0)
    lw   t1, 0(s0)              # forwarded from the sd (contained)
    lh   t2, 2(s0)
    lbu  t3, 7(s0)
    lwu  t4, 4(s0)
    li   t5, -1
    sb   t5, 1(s0)              # partial overwrite
    ld   t6, 0(s0)              # overlaps the sd and the sb: waits for commit
    sh   t5, 8(s0)
    sb   zero, 9(s0)
    lh   a2, 8(s0)              # partially overlapping halfword stores
    lb   a3, 8(s0)
    lhu  a4, 8(s0)
    add  a0, t1, t2
    xor  a0, a0, t3
    add  a0, a0, t4
    xor  a0, a0, t6
    add  a0, a0, a2
    xor  a0, a0, a3
    add  a0, a0, a4

    la   s1, msg                # strlen
    li   a1, 0
strlen:
    add  t0, s1, a1
    lbu  t1, 0(t0)
    beqz t1, copy_start
    addi a1, a1, 1
    j    strlen
copy_start:
    la   s2, copy               # byte memcpy including the terminator
    li   t2, 0
copy_loop:
    add  t0, s1, t2
    lbu  t1, 0(t0)
    add  t3, s2, t2
    sb   t1, 0(t3)
    addi t2, t2, 1
    bge  a1, t2, copy_loop
    li   t2, 0                  # checksum the copy word by word
    li   t4, 0
sum:
    add  t0, s2, t2
    lw   t1, 0(t0)
    xor  t4, t4, t1
    slli t4, t4, 3
    addi t2, t2, 4
    li   t5, 12
    blt  t2, t5, sum
    add  a0, a0, t4
    ecall
.data
.balign 8
buf:  .zero 16
msg:  .string "CycleForge"
.balign 8
copy: .zero 16
