"""Load/store queue entries and byte-overlap helpers."""
from __future__ import annotations

from ..isa import MASK64, sext

# Load states
WAIT_ADDR = 0   # address not computed yet
READY = 1       # address known, must (re)try to obtain a value
MISS = 2        # waiting for the L1 miss on ``line`` to complete
DONE = 3        # value obtained (forwarded or read from L1): "performed"
FAULT = 4       # address raised an exception; no memory access


class MemEntry:
    __slots__ = ("uop", "seq", "is_store", "size", "signed", "addr", "data", "fault", "state",
                 "value", "fwd_seq", "line", "accessed")

    def __init__(self, uop, is_store: bool, size: int, signed: bool):
        self.uop = uop
        self.seq = uop.seq
        self.is_store = is_store
        self.size = size
        self.signed = signed
        self.addr = None      # known after address generation
        self.data = 0         # store data
        self.fault = False
        self.state = WAIT_ADDR
        self.value = 0        # load result (already sign/zero-extended)
        self.fwd_seq = None   # seq of the store a load forwarded from; None = from cache
        self.line = None      # cache line address the load's value came from / waits on
        self.accessed = False  # load reached the cache at least once (hit/miss stats)


def overlaps(a_addr: int, a_size: int, b_addr: int, b_size: int) -> bool:
    return a_addr < b_addr + b_size and b_addr < a_addr + a_size


def contains(outer_addr: int, outer_size: int, inner_addr: int, inner_size: int) -> bool:
    return outer_addr <= inner_addr and inner_addr + inner_size <= outer_addr + outer_size


def extend(raw: int, size: int, signed: bool) -> int:
    return (sext(raw, 8 * size) & MASK64) if signed else raw


def forward_value(store_addr: int, store_data: int, load_addr: int, load_size: int, signed: bool) -> int:
    off = load_addr - store_addr
    raw = (store_data >> (8 * off)) & ((1 << (8 * load_size)) - 1)
    return extend(raw, load_size, signed)
