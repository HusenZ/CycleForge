# Precise exceptions: the load from the null page faults.  Every older
# instruction is committed (s2 = 12, data[0] = 12); the younger ones never
# become architectural even though they may already have executed
# (s3 stays 0 and data[1] stays 0).
.text
_start:
    li   s0, 5
    li   s1, 7
    add  s2, s0, s1
    la   t0, data
    sd   s2, 0(t0)
    li   t1, 0x100
    ld   t2, 0(t1)              # load access fault (0x100 is in the null page)
    li   s3, 99
    sd   s3, 8(t0)
    ecall
.data
data: .dword 0, 0
