# Iterative Fibonacci: fills fib[0..N-1] in memory, returns fib(N-1) in a0.
.equ N, 90
.text
_start:
    la   t0, fib
    li   t1, 0              # f(i-2)
    li   t2, 1              # f(i-1)
    sd   t1, 0(t0)
    sd   t2, 8(t0)
    addi t0, t0, 16
    li   t3, N-2
loop:
    add  t4, t1, t2
    sd   t4, 0(t0)
    mv   t1, t2
    mv   t2, t4
    addi t0, t0, 8
    addi t3, t3, -1
    bnez t3, loop
    mv   a0, t2
    ecall
.data
fib: .zero N*8
