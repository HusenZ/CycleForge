# Single-producer/single-consumer ring buffer (run with --cores 2; extra
# harts exit immediately).  Hart 0 produces 1..ITEMS, hart 1 consumes and
# sums them.  result = ITEMS * (ITEMS + 1) / 2 = 20100.
.equ ITEMS, 200
.equ QSIZE, 8
.text
_start:
    la   s0, queue
    la   s1, head               # written only by the consumer
    la   s2, tail               # written only by the producer
    beqz a0, producer
    li   t0, 1
    beq  a0, t0, consumer
    ecall
producer:
    li   s3, 1                  # next item
    li   s4, 0                  # local tail
prod_loop:
    ld   t0, 0(s1)
    sub  t1, s4, t0
    li   t2, QSIZE
    bgeu t1, t2, prod_loop      # queue full
    andi t3, s4, QSIZE-1
    slli t3, t3, 3
    add  t3, t3, s0
    sd   s3, 0(t3)              # write the slot ...
    addi s4, s4, 1
    sd   s4, 0(s2)              # ... then publish the new tail
    addi s3, s3, 1
    li   t4, ITEMS
    bleu s3, t4, prod_loop
    li   a0, 0
    ecall
consumer:
    li   s5, 0                  # local head
    li   s6, 0                  # sum
    li   s7, ITEMS
cons_loop:
    ld   t0, 0(s2)
    beq  t0, s5, cons_loop      # queue empty
    andi t3, s5, QSIZE-1
    slli t3, t3, 3
    add  t3, t3, s0
    ld   t4, 0(t3)
    add  s6, s6, t4
    addi s5, s5, 1
    sd   s5, 0(s1)              # free the slot
    addi s7, s7, -1
    bnez s7, cons_loop
    la   t0, result
    sd   s6, 0(t0)
    mv   a0, s6
    ecall
.data
.balign 64
queue:  .zero QSIZE*8
.balign 64
head:   .dword 0
.balign 64
tail:   .dword 0
.balign 64
result: .dword 0
