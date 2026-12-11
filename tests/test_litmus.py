"""Memory-ordering litmus tests: simulator outcomes must be a subset of the
outcomes permitted by sequential consistency (enumerated exhaustively by the
reference interpreter)."""
import pytest

from cycleforge.litmus import LITMUS_TESTS, all_variants, allowed_outcomes, run_litmus

VARIANTS = all_variants()
SEEDS = range(100)


@pytest.mark.parametrize("test", VARIANTS, ids=[f"{t.name}{'+warm' if t.warm else ''}" for t in VARIANTS])
def test_litmus_outcomes_are_sequentially_consistent(test):
    allowed = allowed_outcomes(test)
    for f in test.forbidden:
        assert f not in allowed, "reference enumerator allows an outcome SC forbids"
    hist = run_litmus(test, SEEDS)
    violations = {o: n for o, n in hist.items() if o not in allowed}
    assert not violations, f"non-SC outcomes observed: {violations}"
    # The seeds must actually explore different interleavings.
    assert len(hist) >= 2, f"only one outcome observed: {dict(hist)}"


def test_enumerator_finds_all_sc_outcomes_of_mp():
    t = LITMUS_TESTS["MP"]
    assert allowed_outcomes(t) == {(0, 0), (0, 1), (1, 1)}


def test_iriw_allowed_set_size():
    # 16 combinations of four bits, minus the single forbidden one.
    assert len(allowed_outcomes(LITMUS_TESTS["IRIW"])) == 15


def test_litmus_source_is_valid_assembly(tmp_path):
    t = LITMUS_TESTS["SB"]
    p = tmp_path / "sb.s"
    p.write_text(t.source())
    from cycleforge import load_program
    assert load_program(p).symbol("x") % 64 == 0
