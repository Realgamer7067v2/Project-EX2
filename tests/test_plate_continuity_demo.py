from plate_contamination_demo import PAIRS
from plate_continuity_demo import HOLDOUT, SCENARIOS, make_case, veto


def test_temporal_veto_distinguishes_development_switch_and_severe_blur():
    seed, target, foreign = PAIRS[0]
    assert veto(make_case(seed, target, foreign, "gain_and_pose"))[0] == "no_veto"
    assert veto(make_case(seed, target, foreign, "balanced_takeover"))[0] == "local_change"
    assert veto(make_case(seed, target, foreign, "severe"))[0] == "insufficient_detail"


def test_holdout_is_disjoint_and_switch_is_balanced():
    assert {seed for seed, *_ in PAIRS}.isdisjoint(seed for seed, *_ in HOLDOUT)
    assert {text for _, *values in PAIRS for text in values}.isdisjoint(
        text for _, *values in HOLDOUT for text in values)
    assert SCENARIOS["balanced_takeover"] == tuple(range(6, 12))
