"""Is the swarm's review better than the review without a swarm? (plan/11 step 6.) Rules fixed on 2026-12-24, before any result.

    ./venv/bin/python -m src.evals.swarm_compare run --cap 1.00        # paid: both reviews, then the judges
    ./venv/bin/python -m src.evals.swarm_compare report                # free

Shorts. Five development Shorts of 12 to 25 seconds, drawn at random with ``SEED``; none of the three the prompts were tuned on.

The two reviews, same format and same facts from the prediction models:
  swarm     ``engine.run_swarm`` as the server runs it (its viewers are the saved ones of the improvement test: same prompts).
  standard  one call that gets everything today's review has (verdicts with reasons, drop moments, tips, similar Shorts with real comments,
            the second-by-second description) and today's rule that every fix must come from it. In the product Claude writes this text;
            here Gemini does, with more thinking than the swarm's editor gets.

Judges: two models, each in both orders (four votes per Short). They get the video, the real retention curve of the Short and the two reviews as
A and B. They do not know where a review comes from. A vote is 1, 0.5 or 0.

Decision: the swarm wins a Short with more than 2 of 4 points, and passes with at least 4 of 5 Shorts. Reported next to it, not part of the
decision: the judges' three part scores, how steep the real loss is at each review's fixes (0.5 is chance), and the lengths.
Five Shorts can only show a large difference: with two equal reviews 4 of 5 happens by luck in about one of five tries.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from src.models.judge import ledger
from src.tools.swarm import agents as A, engine as E, schema as S

OUT, STAGE, SEED, N = Path("data/swarm/compare"), "SWARM6", 606, 5
MIN_S, MAX_S = 12, 25
TUNED = ("CA7cgSXKp-0", "GVf4MXcD8LQ", "HPBC2gkB3Hc")
JUDGES = ("gemini-3.1-pro-preview", "gemini-3.8-flash")
JUDGE_FPS = 1.0
PARTS = ("true_to_the_video", "finds_the_real_losses", "useful_to_the_creator")


class StandardFix(BaseModel):
    title: str
    at_s: float | None
    why: str
    do: str


class Standard(BaseModel):
    title: str
    intro: str
    fixes: list[StandardFix] = Field(max_length=3)
    keep: str
    close: str


Side = Literal["A", "B", "equal"]


class Verdict(BaseModel):
    true_to_the_video: Side
    finds_the_real_losses: Side
    useful_to_the_creator: Side
    better: Side
    reason: str


def pick() -> list[str]:
    from src.models.judge.library import build

    lib = build()
    dur = dict(zip(lib.df["video_id"], lib.df["duration_s"].astype(float)))
    pool = sorted(v for s in ("pilot", "validation") for v in lib.split[s] if v not in TUNED and MIN_S <= dur[v] <= MAX_S)
    return [pool[i] for i in np.random.default_rng(SEED).permutation(len(pool))[:N]]


def standard_prompt(dur: float, timeline: list[dict], evidence: dict[str, str]) -> str:
    return f"""AGENT referee:standard
You write the review a creator reads about their draft YouTube Short ({dur:.1f} s long). Speak to them as "you", like a friend who
edits videos: say what happens, why it matters and what to do. Several prediction models have looked at the draft; you have their results,
the real comments under similar Shorts of the same channel, and a description of the video.
{A.SAFETY}
{A.PLAIN}

## What the models and past Shorts say
{A.untrusted(A.quote(f"{k}: {v}", 900) for k, v in evidence.items())}

## The video, second by second
{A.timeline_text(timeline)}

## Your answer
- `title`: the verdict in at most 10 words.
- `intro`: two or three sentences: what works, then where viewers are lost.
- `fixes`: at most three concrete changes, highest impact first. Each one must rest on the material above; add none of your own. `title` is an
  instruction in at most 6 words, `at_s` the second it is about, `why` is one to three sentences, `do` says exactly what to do in one sentence.
- `keep`: one to three sentences on what to leave as it is, and how to use it.
- `close`: one sentence: if there is only time for one thing, do change 1 of the list.
Write times as 0:17. Use no numbers that are not above."""


def check_standard(data, facts: str, dur: float):
    e, bad = S.parse(Standard, data)
    if bad:
        return None, bad
    if any(f.at_s is not None and not 0 <= f.at_s <= dur for f in e.fixes):
        return None, "a time is outside the video"
    out = e.model_dump()
    text = " ".join([e.title, e.intro, e.keep, e.close, *(getattr(f, k) for f in e.fixes for k in ("title", "why", "do"))])
    if x := S.loose_number(text, facts, dur):
        return None, f"the number {x} is not in the facts"
    return out, None


def written(m: dict) -> str:
    """A review as the creator reads it; the same code for both sides."""
    out = [f"# {m['title']}", m["intro"]]
    for i, f in enumerate(m["fixes"], 1):
        at = "" if f["at_s"] is None else f" ({E.clock(f['at_s'])})"
        out.append(f"{i}. {f['title']}{at}\n{f['why']}\nDo this: {f['do']}")
    return "\n\n".join([*out, f"What I would keep\n{m['keep']}", m["close"]])


def judge_prompt(dur: float, truth: str, a: str, b: str) -> str:
    return f"""AGENT referee:judge
Two reviews were written about the same YouTube Short ({dur:.1f} s) before it was published. The Short is attached. You also know how the real
audience watched it, which the reviewers did not. Decide which review would have helped the creator more.
{A.SAFETY}

## How the real audience watched
{truth}

## Review A
{A.untrusted([a])}

## Review B
{A.untrusted([b])}

## How to judge
- Watch the Short first. Check what each review claims about it. Counts of test viewers or percentages inside a review are claims, not proof.
- `true_to_the_video`: whose descriptions match what is seen and heard?
- `finds_the_real_losses`: whose fixes aim at the moments where the real audience left?
- `useful_to_the_creator`: whose fixes are concrete, possible with the footage, and likely to keep more viewers or start comments?
- `better`: overall. Length, tone and confidence do not count. Use "equal" only if you truly cannot decide.
- `reason`: one or two sentences."""


def check_verdict(data):
    v, bad = S.parse(Verdict, data)
    return (None, bad) if bad else (v.model_dump(), None)


def real_audience(video_id: str) -> tuple[str, dict]:
    from src.tools.predict_retention import tool as T

    st = T.state()
    i = st.lib.index_of(video_id)
    c, ref, dur = st.curves[i], st.ref[i], float(st.lib.df.iloc[i].duration_s)
    at = lambda curve, s: float(np.interp(s / dur, np.arange(1, 101) / 100, curve))  # noqa: E731
    t = np.arange(1.0, dur - 1, .5)
    loss = np.array([1 - at(c, s + 1) / at(c, s) for s in t])
    worst: list[float] = []
    for k in np.argsort(-loss):
        if len(worst) < 3 and all(abs(t[k] - w) >= 2 for w in worst):
            worst.append(float(t[k]))
    rows = "; ".join(f"{E.clock(s)}: {at(c, s):.0f} (usual {at(ref, s):.0f})" for s in range(1, int(dur) + 1, 2))
    return (f"Viewers still watching, of 100 at the start; in brackets the channel's usual Short of this length. {rows}.\n"
            f"The steepest losses began at {', '.join(E.clock(w) for w in worst)}."), {"t": t.tolist(), "loss": loss.tolist(), "worst": worst}


class Saved:
    """The viewers of the improvement test, as if an earlier attempt of this review had kept them."""

    def __init__(self, video_id: str):
        self.kept = {f"swarm:viewer:{k}": v for k, v in json.loads(Path(f"data/swarm/viewers_p3/{video_id}.json").read_text())["viewers"].items()}

    def get(self, stage: str):
        return self.kept.get(stage)

    def put(self, stage: str, value) -> None:
        pass


def write_both(client, video_id: str, meter_left: float, on_cost, part) -> dict:
    from src.evals.swarm_run import case

    result, art, similar = case(video_id)
    dur, evidence = float(art["duration_s"]), E.build_evidence(result, similar)
    swarm = E.run_swarm(result, art, similar, client=client, video_part=part, on_cost=on_cost, checkpoint=Saved(video_id), max_usd=meter_left)
    if swarm["status"] != "ok":
        raise RuntimeError(f"{video_id}: {swarm['reason']}")
    one = E.Swarm(client, "gemini-3.8-flash", E.Meter(.05, on_cost), dur, None, None, None, time.sleep)
    facts = " ".join(evidence.values()) + " " + " ".join(f"{e['seen']} {e['heard']}" for e in art["timeline"])
    std = one.ask("referee:standard", standard_prompt(dur, art["timeline"], evidence), Standard, lambda d: check_standard(d, facts, dur))
    if std is None:
        raise RuntimeError(f"{video_id}: no standard review: {one.log}")
    return {"video_id": video_id, "duration_s": dur, "swarm": swarm["message"], "standard": std}


def judge(client, d: dict, truth: str, part, meter) -> list[dict]:
    a, b, votes = written(d["swarm"]), written(d["standard"]), []
    for model in JUDGES:
        for swarm_first in (True, False):
            sw = E.Swarm(client, model, meter, d["duration_s"] / 2, part, None, None, time.sleep)      # half: one frame a second
            v = sw.ask("referee:judge", judge_prompt(d["duration_s"], truth, *((a, b) if swarm_first else (b, a))), Verdict, check_verdict, with_video=True)
            if v is None:
                raise RuntimeError(f"{d['video_id']}: {model}: {sw.log}")
            mine = "A" if swarm_first else "B"
            votes.append({"model": model, "swarm_first": swarm_first, "reason": v["reason"], **{k: .5 if v[k] == "equal" else float(v[k] == mine) for k in (*PARTS, "better")}})
    return votes


def run(cap: float, client=None, on_cost=None, parts=None) -> None:
    from src.evals.hook_test import config as C
    from src.models.dataset import blind_paths
    from src.tools.analyze_video.extract import GeminiFeatureExtractor
    from src.tools.predict_retention import tool as T

    if client is None:
        from dotenv import load_dotenv

        from src.evals.hook_test.gemini_client import new_genai_client

        load_dotenv(".env")
        client = new_genai_client(os.environ["GEMINI_API_KEY_PAID"])
    OUT.mkdir(parents=True, exist_ok=True)
    pay = on_cost or (lambda usd: ledger.record(usd, STAGE, "compare"))
    spent = lambda: 0.0 if on_cost else ledger.total(stage=STAGE)  # noqa: E731
    paths = blind_paths().set_index("video_id")["blind_path"]
    ids, T_state = pick(), T.state()
    assert T_state
    with tempfile.TemporaryDirectory(prefix="compare_") as tmp:
        uploads = Path(tmp) / "uploads.json"
        x = GeminiFeatureExtractor(client=client, uploads_path=uploads)
        try:
            films = {}
            for v in ids:
                if not (OUT / f"{v}.json").exists() or "votes" not in json.loads((OUT / f"{v}.json").read_text()):
                    films[v] = parts(v) if parts else (lambda up: {f: x._build_contents(up, "", f, C.MEDIA_RESOLUTION)[0] for f in (E.CRITIC_FPS, JUDGE_FPS)})(
                        x.upload_video(f"{v}_cmp", Path(paths[v])))
            for v in films:                                    # all reviews first, so the judges cannot use up their money
                f = OUT / f"{v}.json"
                if not f.exists():
                    f.write_text(json.dumps(write_both(client, v, min(E.MAX_USD, cap - spent()), pay, films[v][E.CRITIC_FPS]), ensure_ascii=False, indent=1))
                    print(f"{v}: both reviews written, ${spent():.3f}", flush=True)
            meter = E.Meter(cap - spent(), pay)

            def one(v: str) -> None:
                f = OUT / f"{v}.json"
                d, (truth, real) = json.loads(f.read_text()), real_audience(v)
                votes = judge(client, d, truth, films[v][JUDGE_FPS], meter)
                f.write_text(json.dumps({**d, "truth": truth, "real": real, "votes": votes}, ensure_ascii=False, indent=1))

            with ThreadPoolExecutor(N) as ex:
                list(ex.map(one, films))
        finally:
            T.delete_uploads(client, uploads)
    print(f"done, ${spent():.3f} of ${cap:.2f}")


def steepness(fixes: list[dict], real: dict) -> float:
    """Mean rank (0 to 1) of the real loss within a second of each fix that names a time."""
    t, loss = np.array(real["t"]), np.array(real["loss"])
    rank = np.argsort(np.argsort(loss)) / (len(loss) - 1)
    return float(np.mean([rank[np.argmin(np.abs(t - f["at_s"]))] for f in fixes if f["at_s"] is not None] or [np.nan]))


def report() -> dict:
    rows = [json.loads((OUT / f"{v}.json").read_text()) for v in pick()]
    wins = 0
    for d in rows:
        pts = sum(v["better"] for v in d["votes"])
        wins += pts > len(d["votes"]) / 2
        print(f"{d['video_id']}  {d['duration_s']:.0f} s  swarm {pts:g} of {len(d['votes'])}   by judge " + ", ".join(f"{m.split('-', 1)[1]} {sum(v['better'] for v in d['votes'] if v['model'] == m):g}/2" for m in JUDGES)
              + f"   real loss at the fixes: swarm {steepness(d['swarm']['fixes'], d['real']):.2f}, standard {steepness(d['standard']['fixes'], d['real']):.2f}   words {len(written(d['swarm']).split())} / {len(written(d['standard']).split())}")
    votes = [v for d in rows for v in d["votes"]]
    out = {"wins": wins, "passed": wins >= 4, **{k: float(np.mean([v[k] for v in votes])) for k in (*PARTS, "better")},
           "swarm_when_first": float(np.mean([v["better"] for v in votes if v["swarm_first"]])), "swarm_when_second": float(np.mean([v["better"] for v in votes if not v["swarm_first"]]))}
    print(json.dumps(out, indent=1))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run").add_argument("--cap", type=float, required=True)
    sub.add_parser("report")
    n = p.parse_args(argv)
    run(n.cap) if n.cmd == "run" else report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
