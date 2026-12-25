"""The predicted curve with the simulated viewers in it: the one place where the swarm changes a prediction.

    ./venv/bin/python -m src.tools.swarm.curve            # collect the paid answers into one table (free)

Two columns, the share of viewers leaving around a moment and the same among those still there, are added to the per-second ridge
(``models/hazard.py``). The test and its rules are in ``evals/swarm_test.py``. Only the shape changes, i.e. where inside the opening, the
middle and the ending viewers leave; how much each part holds, the verdicts, the drop moments and the rewatch level stay as they are.

The ridge learns from all 235 labelled Shorts. 145 of them have simulated viewers; the others get the average of the two columns.
Why, measured 2026-12-24 on the 142 development Shorts not used for writing prompts (rank correlation within a video, three repeats):
    curve in use before (235 Shorts, no viewers)            0.448 0.450 0.447
    with viewers, learning only from the Shorts that have them  0.458 0.461 0.458
    with viewers, learning from all 235                     0.476 0.479 0.475   used here; gain 0.028, 95 % 0.015 to 0.044
The last line was chosen for its larger training set before it was scored, and scored once. The distance between the drawn and the real curve
hardly moves (5.19 to 5.17 viewers per 100): the gain is in when people leave, not in how many.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

TABLE = Path("data/swarm/viewers.json")
NEAR_S = 1.0


def shape_columns(left: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``left``: the second each viewer left, infinity for those who stayed. One row per moment in ``t``."""
    near = np.abs(left[None, :] - t[:, None]) <= NEAR_S
    there = (left[None, :] > t[:, None] - NEAR_S).sum(axis=1)
    return np.column_stack([near.mean(axis=1), near.sum(axis=1) / np.maximum(there, 1)])


def seconds(values) -> np.ndarray:
    return np.array([np.inf if v is None else v for v in values], dtype=float)


@lru_cache(maxsize=1)
def table() -> dict[str, list[float | None]]:
    with open(TABLE, encoding="utf-8") as fh:
        return json.load(fh)


def training_columns(st, viewers: dict[str, list[float | None]]) -> np.ndarray:
    """The two columns for every row of the library's per-second data, the average where a Short has no viewers."""
    r = st.seg.r[: st.seg.per_video]
    df = st.lib.df
    out = np.full((len(df), len(r), 2), np.nan)
    for i, (v, dur) in enumerate(zip(df["video_id"], df["duration_s"].astype(float))):
        if v in viewers:
            out[i] = shape_columns(seconds(viewers[v]), r * dur)
    out = out.reshape(-1, 2)
    known = ~np.isnan(out[:, 0])
    if not known.any():
        raise ValueError("no Short of the library has simulated viewers")
    out[~known] = out[known].mean(axis=0)
    return out


def redraw(result: dict, artifacts: dict, left_s: list[float | None], st, viewers: dict | None = None) -> dict:
    """``result["curve"]`` with the simulated viewers in the per-second model. Reads only, returns a new curve."""
    from src.models import hazard as H
    from src.models.judge import simulator as M

    dur, s, old = float(artifacts["duration_s"]), artifacts["structure"], result["curve"]
    r = M.GRID[:-1]
    loud = s.get("t_loudness_peak_s")
    cov = H.segment_covariates(r * dur, dur / 100, artifacts["payoffs"], float(s["t_premise_clear_s"]), float("nan") if loud is None else float(loud))
    draft = np.column_stack([H.baseline_features(r, dur, float(dur <= 20.0)), cov, shape_columns(seconds(left_s), r * dur)])
    train = np.column_stack([st.seg.base, st.seg.cov, training_columns(st, table() if viewers is None else viewers)])
    loss = H.fit_predict("ridge", train, st.seg.y, draft)
    before, ref = np.array(old["viewers_per_100"], dtype=float), np.array(result["reference"]["viewers_per_100"], dtype=float)
    new = M.assemble(ref, dict(zip(M.SEGMENTS, M.ratios(before))), loss)          # each part holds as much as before
    move = lambda key: np.maximum(new + np.array(old[key], dtype=float) - before, 0).round(1).tolist()
    return {**old, "viewers_per_100": new.round(1).tolist(), "lower": move("lower"), "upper": move("upper")}


def collect() -> dict[str, list[float | None]]:
    """The leaving times of prompt version p3: the improvement test's Shorts and the three the prompts were written on."""
    out = {}
    for f in sorted(Path("data/swarm/viewers_p3").glob("*.json")):
        d = json.loads(f.read_text())
        if "viewers" in d:
            out[d["video_id"]] = [x["left_s"] for g in d["viewers"].values() for x in g]
    for f in sorted(Path("data/swarm/runs/p3").glob("*.json")):
        d = json.loads(f.read_text())
        out[d["video_id"]] = [x["left_s"] for x in d["review"]["viewers"]]
    return out


if __name__ == "__main__":
    found = collect()
    TABLE.write_text(json.dumps(found))
    print(f"{len(found)} Shorts with simulated viewers -> {TABLE}")
