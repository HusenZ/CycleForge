# Recursive Fibonacci: exercises calls/returns (RAS), the stack and
# data-dependent branches.  a0 = fib(N) = 610 for N = 15.
.equ N, 15
.text
_start:
    li   a0, N
    call fib
    ecall

fib:                        # a0 = n  ->  a0 = fib(n)
    li   t0, 2
    blt  a0, t0, fib_base
    addi sp, sp, -24
    sd   ra, 0(sp)
    sd   s0, 8(sp)
    sd   s1, 16(sp)
    mv   s0, a0
    addi a0, s0, -1
    call fib
    mv   s1, a0
    addi a0, s0, -2
    call fib
    add  a0, a0, s1
    ld   ra, 0(sp)
    ld   s0, 8(sp)
    ld   s1, 16(sp)
    addi sp, sp, 24
fib_base:
    ret
