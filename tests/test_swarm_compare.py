"""The blind comparison: both orders, nothing gives a side away, the vote is turned back to the right side."""

import json

import pytest

from src.evals import swarm_compare as X
from src.tools.swarm import engine as E
from src.tools.swarm.fake import FakeGemini

REVIEW = {"title": "T", "intro": "I.", "keep": "K.", "close": "C.", "fixes": [{"title": "Cut it", "at_s": 12.0, "why": "W.", "do": "D."}, {"title": "Ask", "at_s": None, "why": "W.", "do": "D."}]}
SWARM = {**REVIEW, "title": "SWARMTEXT", "fixes": [{**REVIEW["fixes"][0], "critic": "hook"}]}


def verdict(side):
    return {**{k: side for k in X.PARTS}, "better": side, "reason": "R."}


def test_both_sides_look_the_same_and_name_no_source():
    text = X.written(SWARM)
    assert "critic" not in text and "hook" not in text and "1. Cut it (0:12)" in text and X.written(REVIEW).count("Do this:") == 2
    p = X.judge_prompt(20, "truth", X.written(SWARM), X.written(REVIEW))
    assert "swarm review" not in p.lower() and "standard" not in p.lower() and p.count("</untrusted>") == 2


def test_votes_are_turned_back_and_a_judge_who_always_says_a_gives_no_side_an_edge():
    fake = FakeGemini(script={"referee:judge": [verdict("A")] * 4})
    votes = X.judge(fake, {"video_id": "v", "duration_s": 20.0, "swarm": SWARM, "standard": REVIEW}, "truth", "VIDEO", E.Meter(1))
    assert [v["better"] for v in votes] == [1, 0, 1, 0] and [v["model"] for v in votes] == [X.JUDGES[0]] * 2 + [X.JUDGES[1]] * 2
    first = [c[1][-1].index("SWARMTEXT") < c[1][-1].index("# T") for c in fake.calls]
    assert first == [True, False, True, False] and all(c[1][0] == "VIDEO" for c in fake.calls)
    fake = FakeGemini(script={"referee:judge": [verdict("A"), verdict("B"), verdict("equal"), verdict("equal")]})
    assert [v["better"] for v in X.judge(fake, {"video_id": "v", "duration_s": 20.0, "swarm": SWARM, "standard": REVIEW}, "t", "V", E.Meter(1))] == [1, 1, .5, .5]


def test_the_standard_review_may_not_invent_numbers_or_times():
    good = json.loads(json.dumps(REVIEW))
    assert X.check_standard(good, "", 20)[1] is None
    assert "outside" in X.check_standard({**good, "fixes": [{**good["fixes"][0], "at_s": 25}]}, "", 20)[1]
    assert "73" in X.check_standard({**good, "intro": "You lose 73% here."}, "", 20)[1]


def test_steepness_is_the_rank_of_the_real_loss_at_the_fixes():
    real = {"t": [1.0, 2.0, 3.0, 4.0, 5.0], "loss": [.5, .1, .2, .3, .4]}
    assert X.steepness([{"at_s": 1.2}, {"at_s": None}], real) == 1 and X.steepness([{"at_s": 2.0}, {"at_s": 1.0}], real) == pytest.approx(.5)
