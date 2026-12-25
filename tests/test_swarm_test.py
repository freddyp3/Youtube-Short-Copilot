"""The scoring rules of the improvement test, on made-up viewers."""

import numpy as np

from src.evals import swarm_test as X

INF = np.inf


def test_viewers_only_overrule_gemini_when_enough_leave_elsewhere():
    crowd = np.array([8.0] * 6 + [INF] * 15)
    assert X.voted_moment(crowd, 3.0, 12.0, 20) in (7.0, 7.5, 8.0, 8.5, 9.0)
    assert X.voted_moment(np.array([8.0] * 2 + [INF] * 19), 3.0, 12.0, 20) == 3.0
    assert X.voted_moment(np.array([12.1] * 6 + [INF] * 15), 3.0, 12.0, 20) == 12.0
    assert X.voted_moment(np.full(21, INF), 3.0, 12.0, 20) == 3.0, "nobody left: Gemini's first moment stays"


def test_shape_columns_see_the_crowd_where_it_leaves():
    c = X.shape_columns(np.array([5.0, 5.5, 10.0, INF]), np.array([1.0, 5.0, 10.0]))
    assert c[:, 0].tolist() == [0, .5, .25] and c[2, 1] == .5


def test_middle_kept_and_holm():
    assert X.middle_kept(np.array([1.0, 6.0, 18.0, INF]), 20) == 2.5 / 3.5
    assert X.holm({"A": .01, "B": .04, "C": .03}) == {"A": .03, "C": .06, "B": .06}


def test_sign_flip_finds_a_real_gain_and_not_noise():
    rng = np.random.default_rng(0)
    assert X.flip_p(rng.normal(.5, 1, 100), rng) < .01 < X.flip_p(rng.normal(0, 1, 100) * 0 + np.tile([1, -1], 50), rng)
