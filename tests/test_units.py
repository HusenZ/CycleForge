"""Unit tests for the rename unit, branch predictor and LSQ helpers."""
import random

import pytest

from cycleforge import isa
from cycleforge.config import CoreConfig
from cycleforge.core import lsq as L
from cycleforge.core.predictor import BranchPredictor
from cycleforge.core.rename import RenameError, RenameUnit


def test_rename_allocates_and_maps():
    rn = RenameUnit(40)
    psrcs, new, old = rn.rename([1, 2], 3)
    assert psrcs == [1, 2] and old == 3 and new == 32
    assert rn.rat[3] == 32 and not rn.ready[32]
    psrcs, new2, old2 = rn.rename([3], 3)        # RAW through the new mapping, WAW renamed
    assert psrcs == [32] and old2 == 32 and new2 == 33
    assert rn.free_count() == 40 - 32 - 2


def test_rename_x0_never_allocated():
    rn = RenameUnit(40)
    _, new, _ = rn.rename([0], 0)
    assert new == 0 and rn.free_count() == 8


def test_checkpoint_restore_and_walk_agree():
    rn = RenameUnit(48)
    rn.rename([], 5)
    cp = rn.checkpoint()
    log = [rn.rename([], d) + (d,) for d in (5, 6, 5, 7)]
    rn2_rat = list(rn.rat)
    for psrcs, new, old, d in reversed(log):
        rn.undo(d, new, old)
    assert rn.rat == cp and rn2_rat != cp
    assert rn.free_count() == 48 - 32 - 1


def test_commit_frees_old_and_checks_order():
    rn = RenameUnit(40)
    _, a, olda = rn.rename([], 4)
    _, b, oldb = rn.rename([], 4)
    with pytest.raises(RenameError):
        rn.commit(4, b, oldb)   # out of order
    rn.commit(4, a, olda)
    rn.commit(4, b, oldb)
    assert rn.retire_rat[4] == b
    assert olda in rn.free_set() and a in rn.free_set()


def test_free_list_exhaustion():
    rn = RenameUnit(34)
    rn.rename([], 1)
    rn.rename([], 2)
    with pytest.raises(RenameError):
        rn.rename([], 3)


def _branch(imm=-8):
    return isa.decode(isa.encode("bne", 0, 5, 0, imm))


def test_gshare_learns_loop_branch():
    bp = BranchPredictor(CoreConfig(predictor="gshare"), random.Random(0))
    inst = _branch()
    wrong = 0
    for i in range(200):
        nxt, info = bp.predict(0x2000, inst)
        taken = (i % 10) != 9
        if (nxt != 0x2000 + 4) != taken:
            wrong += 1
            bp.recover(inst, 0x2000, info, taken)
        bp.train(inst, 0x2000, info, taken, 0)
    assert wrong < 40   # far better than the 50% of random guessing


def test_bimodal_and_static():
    static = BranchPredictor(CoreConfig(predictor="static"), random.Random(0))
    assert static.predict(0x2000, _branch())[0] == 0x2004
    bim = BranchPredictor(CoreConfig(predictor="bimodal"), random.Random(0))
    inst = _branch()
    for _ in range(3):
        _, info = bim.predict(0x2000, inst)
        bim.train(inst, 0x2000, info, True, 0)
    assert bim.predict(0x2000, inst)[0] == 0x2000 - 8


def test_ras_predicts_returns_and_recovers():
    bp = BranchPredictor(CoreConfig(), random.Random(0))
    call = isa.decode(isa.encode("jal", 1, 0, 0, 0x100))
    ret = isa.decode(isa.encode("jalr", 0, 1, 0, 0))
    nxt, call_info = bp.predict(0x1000, call)
    assert nxt == 0x1100 and bp.ras == [0x1004]
    snapshot_before_ret = list(bp.ras)
    nxt, ret_info = bp.predict(0x1100, ret)
    assert nxt == 0x1004 and bp.ras == []
    bp.restore(ret_info)                      # squash of the return
    assert bp.ras == snapshot_before_ret


def test_ghr_recovery():
    bp = BranchPredictor(CoreConfig(), random.Random(0))
    inst = _branch()
    bp.ghr = 0b1010
    _, info = bp.predict(0x2000, inst)
    bp.predict(0x2004, inst)                  # wrong-path branch
    bp.recover(inst, 0x2000, info, taken=True)
    assert bp.ghr == 0b10101


def test_lsq_helpers():
    assert L.overlaps(0, 8, 7, 1) and not L.overlaps(0, 8, 8, 8)
    assert L.contains(0, 8, 4, 4) and not L.contains(4, 4, 0, 8)
    assert L.forward_value(0x100, 0x1122334455667788, 0x104, 4, False) == 0x11223344
    assert L.forward_value(0x100, 0x00000000000080FF, 0x101, 1, True) == (1 << 64) - 128
    assert L.extend(0xFF, 1, True) == (1 << 64) - 1 and L.extend(0xFF, 1, False) == 0xFF
