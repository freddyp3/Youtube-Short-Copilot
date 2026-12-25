"""Do the simulated viewers make a prediction better? (plan/11 section 5, step 3.) Rules fixed on 2026-12-24, before any viewer ran on these videos.

    ./venv/bin/python -m src.evals.swarm_test run --set pilot --cap 2.00        # paid: 7 viewer calls per Short, nothing else
    ./venv/bin/python -m src.evals.swarm_test score --set pilot                 # free: go on or stop
    ./venv/bin/python -m src.evals.swarm_test score --set all                   # free: the verdict

Data. Development videos only (pilot 40, validation 105). The three Shorts the prompts were tuned on (``TUNED``) are never scored. Every
video has 21 leaving times from prompt version p3; the prompts do not change during the test.

Three candidates, one rule each, no variants:
  A  curve shape   Two columns are added to the per-second ridge: the share of the viewers leaving within 1 s of the moment, and the same
                   as a share of the viewers still there. Score: rank correlation of predicted and real loss within a video, averaged
                   over videos. Out of fold.
  B  drop moment   Of Gemini's two moments and the moment most viewers leave, take the one with the most votes: viewers leaving within
                   1.5 s of it, plus 3 for Gemini's first and 2 for its second. Score: how steep the real loss is there compared with the
                   video's other moments (0.5 is chance), as for today's first moment.
  C  middle        Average of two ranks: today's middle signal (mean of the two Gemini readings), and the share of viewers there at 25 %
                   who are still there at 75 %. Score: rank correlation with the real middle hold, everything corrected for length and era.

Going on after the pilot videos needs a gain of at least 0.01 (A), 0.02 (B) or 0.03 (C) in one of them. Otherwise the test ends there.
Adopted is a candidate whose gain on all videos is above zero in all three repeats (A: three ways to cut the folds; B and C: three
random thirds of the videos) and whose p value is below 0.05 after Holm's correction for three tests. p values: A and B flip the sign of
each video's gain; C gives every video another video's viewers. One look, no second version.

Results (2026-12-24, 142 videos, $1.94)
---------------------------------------
                     today    with    gain   three repeats            p corrected
    A curve shape    0.428   0.456  +0.027   +0.025 +0.028 +0.029   0.0006   ADOPTED
    B drop moment    0.642   0.647  +0.005   +0.031 -0.016 +0.001   0.38     no
    C middle         0.409   0.458  +0.049   +0.110 -0.021 +0.056   0.0016   no (one repeat below zero)
A with another video's viewers: -0.003 on average, at most +0.004 in 300 shuffles; an independent script finds +0.030. After the 37 pilot
videos A (+0.022) and C (+0.061) had passed the bar for going on. These videos are used up for this question now.
What the server uses, and its gain over the curve it had before: ``src/tools/swarm/curve.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.models.judge import ledger
from src.tools.swarm.curve import NEAR_S, shape_columns

log = logging.getLogger(__name__)
OUT = Path("data/swarm/viewers_p3")
STAGE = "SWARM3"
TUNED = ("CA7cgSXKp-0", "GVf4MXcD8LQ", "HPBC2gkB3Hc")
MIN_GAIN = {"A": .01, "B": .02, "C": .03}
VOTES, VOTE_S = (3, 2, 0), 1.5
N_PERM, SEED, REPEATS = 10_000, 340, 3
MIN_GROUPS = 5


# ------------------------------------------------------------------ the paid part

def run(ids: list[str], cap: float) -> None:
    from dotenv import load_dotenv

    from src.evals.hook_test.gemini_client import new_genai_client
    from src.evals.swarm_run import case
    from src.tools.swarm import agents as A, engine as E, schema as S

    load_dotenv(".env")
    client = new_genai_client(os.environ["GEMINI_API_KEY_PAID"])
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [v for v in ids if not (OUT / f"{v}.json").exists()]
    cases = {v: case(v) for v in todo}                     # reads the library, no call
    meter = E.Meter(cap - ledger.total(stage=STAGE), lambda usd: ledger.record(usd, STAGE, "viewers_p3"))
    lock, done = threading.Lock(), [0]

    def one(v: str) -> None:
        result, art, similar = cases[v]
        dur, ref = float(art["duration_s"]), result["reference"]["viewers_per_100"]
        sw = E.Swarm(client, "gemini-3.8-flash", meter, dur, None, None, None, E.time.sleep)
        comments, usual, groups, sha = E.real_comments(similar), (round(ref[49]), round(ref[94])), {}, hashlib.sha256()
        for k in A.VIEWERS:
            prompt = A.viewer_prompt(k, dur, art["timeline"], comments, usual)
            sha.update(prompt.encode())
            got = sw.ask(f"viewer:{k}", prompt, S.ViewerGroup, lambda d: S.check_viewers(d, dur, comments))
            if got:
                groups[k] = got
        if sw.stop.is_set():
            raise E.Stopped("the limit is reached")
        (OUT / f"{v}.json").write_text(json.dumps({"video_id": v, "duration_s": dur, "viewers": groups, "agents": sw.log, "prompts_sha256": sha.hexdigest()}, ensure_ascii=False, indent=1))
        with lock:
            done[0] += 1
            if done[0] % 10 == 0 or done[0] == len(todo):
                print(f"{done[0]}/{len(todo)}  ${ledger.total(stage=STAGE):.3f}", flush=True)

    with ThreadPoolExecutor(E.WORKERS) as ex:              # one call per video at a time, eight videos at once
        list(ex.map(one, todo))


# ------------------------------------------------------------------ the scores (free)

def leaving_times(video_id: str) -> np.ndarray:
    """21 seconds, infinity for those who stayed."""
    d = json.loads((OUT / f"{video_id}.json").read_text())
    if len(d["viewers"]) < MIN_GROUPS:
        raise ValueError(f"{video_id}: too few viewer groups")
    return np.array([np.inf if x["left_s"] is None else x["left_s"] for g in d["viewers"].values() for x in g], dtype=float)


def voted_moment(left: np.ndarray, first: float, second: float, dur: float) -> float:
    grid = np.arange(1.5, dur, .5)
    peak = float(grid[np.argmax([(np.abs(left - g) <= NEAR_S).sum() for g in grid])])
    options = (first, second, peak)
    votes = [(np.abs(left - o) <= VOTE_S).sum() + bonus for o, bonus in zip(options, VOTES)]
    return float(options[int(np.argmax(votes))])           # a tie goes to Gemini


def middle_kept(left: np.ndarray, dur: float) -> float:
    return ((left > .75 * dur).sum() + .5) / ((left > .25 * dur).sum() + .5)


def flip_p(gain: np.ndarray, rng) -> float:
    flips = rng.choice([-1.0, 1.0], size=(N_PERM, len(gain)))
    return float((1 + ((flips * gain).mean(axis=1) >= gain.mean()).sum()) / (1 + N_PERM))


def holm(p: dict[str, float]) -> dict[str, float]:
    out, worst = {}, 0.0
    for k, (name, v) in enumerate(sorted(p.items(), key=lambda x: x[1])):
        worst = max(worst, min(1.0, v * (len(p) - k)))
        out[name] = worst
    return out


def rank(x) -> np.ndarray:
    from src.evals.hook_test.stats import rankdata

    return np.asarray(rankdata(np.asarray(x, dtype=float)), dtype=float)


def score(name: str) -> dict:
    import pandas as pd

    from src.evals.hook_test import config as C
    from src.evals.hook_test.data import load_export
    from src.evals.hook_test.ground_truth import rank_score
    from src.evals.hook_test.score import ground_truth_for, residualize
    from src.evals.hook_test.stats import spearman
    from src.models import cv, hazard as H
    from src.models.judge import score as S
    from src.models.judge.library import build

    lib = build()
    export = load_export(Path(json.loads(C.SELECTION_JSON_PATH.read_text())["export_dir"]))
    sets = ("pilot",) if name == "pilot" else ("pilot", "validation")
    ids = [v for s in sets for v in lib.split[s] if v not in TUNED and (OUT / f"{v}.json").exists()]
    want = sum(v not in TUNED for s in sets for v in lib.split[s])
    if len(ids) < want:
        raise SystemExit(f"viewers are missing for {want - len(ids)} of {want} videos")
    df = lib.df.set_index("video_id").loc[ids].reset_index()
    left, dur, n = [leaving_times(v) for v in ids], df["duration_s"].to_numpy(float), len(ids)
    rng = np.random.default_rng(SEED)
    out = {"set": name, "n": n}

    # A: the per-second ridge with and without the viewers
    seg = H.build(df, export.retention, {v: lib.payoffs[v] for v in ids})
    r = seg.r[: seg.per_video]
    swarm = np.vstack([shape_columns(x, r * d) for x, d in zip(left, dur)])
    today, new = np.column_stack([seg.base, seg.cov]), np.column_stack([seg.base, seg.cov, swarm])
    per = lambda pred: np.array([spearman(p, y) for p, y in zip(pred.reshape(n, -1), seg.y.reshape(n, -1))])
    a0, a1 = [], []
    for rep in range(REPEATS):
        folds = cv.kfold(n, cv.K, np.random.default_rng(cv.SEED + rep))
        a0.append(per(H.oof(seg, today, "ridge", folds)))
        a1.append(per(H.oof(seg, new, "ridge", folds)))
    g = np.nanmean(a1, axis=0) - np.nanmean(a0, axis=0)
    out["A"] = {"today": float(np.nanmean(a0)), "new": float(np.nanmean(a1)), "repeats": [float(np.nanmean(y - x)) for x, y in zip(a0, a1)], "p": flip_p(np.nan_to_num(g), rng)}

    thirds = np.array_split(np.random.default_rng(SEED).permutation(n), REPEATS)
    runs = {v: pd.concat([S.load_run(f"j1_{v}_3.8-flash_{s}") for s in ("pilot", "validation")]).set_index("video_id").loc[ids] for v in ("L0_E", "L2_T75")}

    # B: the first drop moment
    gts = ground_truth_for(df, export.retention)
    use, b0, b1, changed = [], [], [], 0
    for k in range(n):
        gt = gts[df.blind_id[k]]
        if gt["flat_curve"]:
            continue
        d1, d2 = float(runs["L0_E"]["drop1"].iloc[k]), float(runs["L0_E"]["drop2"].iloc[k])
        pick = voted_moment(left[k], d1, d2, dur[k])
        changed += pick != d1
        use.append(k)
        b0.append(rank_score(d1, gt["t"], gt["loss"]))
        b1.append(rank_score(pick, gt["t"], gt["loss"]))
    g, use = np.array(b1) - np.array(b0), np.array(use)
    out["B"] = {"today": float(np.mean(b0)), "new": float(np.mean(b1)), "repeats": [float(g[np.isin(use, t)].mean()) for t in thirds], "p": flip_p(g, rng), "changed": int(changed)}

    # C: the middle verdict
    points = lambda v: runs[v][["p10", "p25", "p50", "p75", "p95"]].to_numpy(float)
    mean_of_two = S.residual_holds((points("L0_E") + points("L2_T75")) / 2, df)[:, 1]
    crowd = residualize(pd.Series([middle_kept(x, d) for x, d in zip(left, dur)]), df["duration_seconds"], df["published_at"]).to_numpy()
    y = df["mid_hold"].to_numpy(float)
    ra, rb = rank(mean_of_two), rank(crowd)
    both = spearman(ra + rb, y)
    null = np.array([spearman(ra + rb[rng.permutation(n)], y) for _ in range(N_PERM)])
    out["C"] = {"today": spearman(mean_of_two, y), "new": both, "alone": spearman(crowd, y),
                "repeats": [spearman(ra[t] + rb[t], y[t]) - spearman(ra[t], y[t]) for t in thirds], "p": float((1 + (null >= both).sum()) / (1 + N_PERM))}

    adj = holm({k: out[k]["p"] for k in "ABC"})
    for k in "ABC":
        c = out[k]
        c["gain"], c["p_holm"] = c["new"] - c["today"], adj[k]
        c["go_on"], c["adopted"] = c["gain"] >= MIN_GAIN[k], c["gain"] > 0 and all(x > 0 for x in c["repeats"]) and adj[k] < .05
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--cap", type=float, required=True, help="most that may be spent under the stage SWARM3, all runs together")
    b = sub.add_parser("score")
    a.add_argument("--set", dest="name", choices=("pilot", "validation"), required=True)
    b.add_argument("--set", dest="name", choices=("pilot", "all"), required=True)
    n = p.parse_args(argv)
    if n.cmd == "run":
        run([v for v in json.loads(Path("data/models/judge/split.json").read_text())[n.name] if v not in TUNED], n.cap)
        return 0
    out = score(n.name)
    print(f"{out['n']} videos\n{'':18}{'today':>8}{'with':>8}{'gain':>8}   three repeats            p   corrected")
    for k, title in (("A", "A curve shape"), ("B", "B drop moment"), ("C", "C middle")):
        c = out[k]
        print(f"{title:18}{c['today']:8.3f}{c['new']:8.3f}{c['gain']:+8.3f}   {' '.join(f'{x:+.3f}' for x in c['repeats'])}   {c['p']:.4f}  {c['p_holm']:.4f}   "
              + (("go on" if c["go_on"] else "no") if n.name == "pilot" else ("ADOPTED" if c["adopted"] else "not adopted")))
    print({k: v for k, v in out["B"].items() if k == "changed"}, {"C, viewers alone": round(out["C"]["alone"], 3)})
    (OUT / f"score_{n.name}.txt").write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
