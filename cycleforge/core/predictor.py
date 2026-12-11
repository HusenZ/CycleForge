"""Branch prediction: direction predictors, BTB and return-address stack.

Prediction happens in fetch, which pre-decodes each instruction:

* JAL: always taken to its PC-relative target (computed from the word).
* Conditional branches: direction from the configured predictor; target is
  PC-relative (computed from the word).
* JALR: a return (``jalr x0, 0(ra|t0)``) pops the RAS; other JALRs use the
  BTB (falling back to PC+4 on a BTB miss).
* Calls (JAL/JALR with rd = ra or t0) push PC+4 onto the RAS.

Global history and the RAS are updated speculatively.  Every control
instruction carries a snapshot taken *before* its own update, so recovery
restores the snapshot and re-applies the instruction's actual effect.
Tables (PHT, BTB) are trained at retirement only, i.e. on correct-path
instructions.

Predictor kinds: ``static`` (not-taken), ``bimodal``, ``gshare`` and
``random`` (seeded coin flips; used to stress misprediction recovery).
"""
from __future__ import annotations

import random

from .. import isa
from ..config import CoreConfig


def is_call(inst) -> bool:
    return inst.kind in (isa.JAL, isa.JALR) and inst.rd in (1, 5)


def is_return(inst) -> bool:
    return inst.kind == isa.JALR and inst.rs1 in (1, 5) and inst.rd not in (1, 5) and inst.imm == 0


class PredInfo:
    """Snapshot stored with each predicted control instruction."""

    __slots__ = ("ghr", "ras", "pht_index", "pred_taken")

    def __init__(self, ghr, ras, pht_index, pred_taken):
        self.ghr = ghr
        self.ras = ras
        self.pht_index = pht_index
        self.pred_taken = pred_taken


class BranchPredictor:
    def __init__(self, cfg: CoreConfig, rng: random.Random):
        self.kind = cfg.predictor
        self.rng = rng
        self.ghr_bits = cfg.ghr_bits
        self.ghr_mask = (1 << cfg.ghr_bits) - 1
        self.pht_mask = cfg.pht_entries - 1
        self.pht = [1] * cfg.pht_entries  # 2-bit counters, start weakly not-taken
        self.btb_mask = cfg.btb_entries - 1
        self.btb: list[tuple[int, int] | None] = [None] * cfg.btb_entries  # (pc, target)
        self.ras_size = cfg.ras_entries
        self.ras: list[int] = []
        self.ghr = 0

    def _index(self, pc: int) -> int:
        i = pc >> 2
        if self.kind == "gshare":
            i ^= self.ghr
        return i & self.pht_mask

    def _ras_push(self, value: int) -> None:
        self.ras.append(value)
        if len(self.ras) > self.ras_size:
            self.ras.pop(0)

    def predict(self, pc: int, inst) -> tuple[int, PredInfo | None]:
        """Predicted next PC for a fetched instruction, plus recovery snapshot."""
        kind = inst.kind
        if kind not in (isa.BRANCH, isa.JAL, isa.JALR):
            return (pc + 4) & isa.MASK64, None
        info = PredInfo(self.ghr, tuple(self.ras), 0, False)
        if kind == isa.JAL:
            if is_call(inst):
                self._ras_push((pc + 4) & isa.MASK64)
            info.pred_taken = True
            return (pc + inst.imm) & isa.MASK64, info
        if kind == isa.BRANCH:
            if self.kind == "static":
                taken = False
            elif self.kind == "random":
                taken = self.rng.random() < 0.5
            else:
                info.pht_index = self._index(pc)
                taken = self.pht[info.pht_index] >= 2
            info.pred_taken = taken
            self.ghr = ((self.ghr << 1) | int(taken)) & self.ghr_mask
            return ((pc + inst.imm) if taken else (pc + 4)) & isa.MASK64, info
        # JALR
        target = None
        if is_return(inst) and self.ras:
            target = self.ras.pop()
        if self.kind == "random" and self.rng.random() < 0.25:
            target = (pc + 4) & isa.MASK64  # deliberately wrong sometimes
        if target is None:
            e = self.btb[(pc >> 2) & self.btb_mask]
            target = e[1] if e is not None and e[0] == pc else (pc + 4) & isa.MASK64
        if is_call(inst):
            self._ras_push((pc + 4) & isa.MASK64)
        info.pred_taken = True
        return target, info

    def recover(self, inst, pc: int, info: PredInfo, taken: bool) -> None:
        """Restore speculative state after ``inst`` was found mispredicted."""
        self.ghr = info.ghr
        self.ras = list(info.ras)
        if inst.kind == isa.BRANCH:
            self.ghr = ((self.ghr << 1) | int(taken)) & self.ghr_mask
        elif inst.kind == isa.JALR:
            if is_return(inst) and self.ras:
                self.ras.pop()
            if is_call(inst):
                self._ras_push((pc + 4) & isa.MASK64)

    def restore(self, info: PredInfo) -> None:
        """Rewind to the state before ``info``'s instruction was predicted."""
        self.ghr = info.ghr
        self.ras = list(info.ras)

    def train(self, inst, pc: int, info: PredInfo | None, taken: bool, target: int) -> None:
        if info is None:
            return
        if inst.kind == isa.BRANCH and self.kind in ("bimodal", "gshare"):
            i = info.pht_index
            c = self.pht[i]
            self.pht[i] = min(3, c + 1) if taken else max(0, c - 1)
        elif inst.kind == isa.JALR and not is_return(inst):
            self.btb[(pc >> 2) & self.btb_mask] = (pc, target)
