"""The runner for the swarm on past Shorts: what it refuses and how it compares (no data, no network)."""

import json

import numpy as np
import pytest

from src.evals import swarm_run as R


def test_only_development_videos_may_be_used(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/models/judge").mkdir(parents=True)
    (tmp_path / "data/models/judge/split.json").write_text(json.dumps({"pilot": ["a"], "validation": ["b"]}))
    with pytest.raises(SystemExit, match="not a development video"):
        R.case("gate_video")


def test_share_watching_counts_who_is_still_there():
    assert R.share_watching([2.0, 5.0, None, None], np.array([1, 3, 6])).tolist() == [1.0, .75, .5]
