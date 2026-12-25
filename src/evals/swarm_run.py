"""Run the swarm on the channel's own past Shorts, where the real audience is known (plan/11 step 2b). Paid key.

    ./venv/bin/python -m src.evals.swarm_run run --tag p1 --cap 0.80 VIDEO_ID...
    ./venv/bin/python -m src.evals.swarm_run compare --tag p1        # free: agents next to the real audience
    ./venv/bin/python -m src.evals.swarm_run pages --tag p1          # free: the reviews in the final design

Only development videos (pilot and validation); GATE and HELDOUT are refused. The critics get the predictions made without the video's
own outcome (out of fold), as they would for a new draft. Every call goes into the judging ledger under the stage SWARM.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
from pathlib import Path

import numpy as np

from src.models.dataset import blind_paths
from src.models.judge import ledger, simulator as M
from src.tools.audience import brief
from src.tools.predict_retention import tool as T
from src.tools.swarm import engine

OUT = Path("data/swarm/runs")
STAGE = "SWARM"
RAW = Path("data/models/judge/raw")
K_SIMILAR = 5


class Recorder:
    """Passes calls through and keeps every prompt and raw answer, to read them afterwards."""

    def __init__(self, client):
        self.client, self.models, self.calls, self.lock = client, self, [], threading.Lock()

    def generate_content(self, model, contents, config):
        resp = self.client.models.generate_content(model=model, contents=contents, config=config)
        u = engine.extract_usage(resp)
        with self.lock:
            self.calls.append({"agent": contents[-1].split("\n", 1)[0][6:], "prompt": contents[-1], "answer": engine.extract_text(resp), "usage": u})
        return resp


def case(video_id: str) -> tuple[dict, dict, list[dict]]:
    """(result, artifacts, similar) of a development Short, shaped like ``analyze_draft``'s output."""
    split = json.loads(Path("data/models/judge/split.json").read_text())
    name = next((s for s in ("pilot", "validation") if video_id in split[s]), None)
    if name is None:
        raise SystemExit(f"{video_id} is not a development video")
    st = T.state()
    n, i = len(st.lib), st.lib.index_of(video_id)
    row, dur = st.lib.df.iloc[i], float(st.lib.df.iloc[i].duration_s)
    a, b = (json.loads((RAW / f"j1_{v}_3.8-flash_{name}" / f"{video_id}.json").read_text()) for v in ("L0_E", "L2_T75"))
    timeline, payoffs = st.lib.timelines[video_id], st.lib.payoffs[video_id]
    lib = T.with_draft(st, row, timeline, payoffs, st.emb[i:i + 1])
    pieces = M.Pieces(st.lib.df.video_id.tolist(), st.lib.df.duration_s.to_numpy(float), st.curves, st.ref, st.signal, st.ps_loss, st.lib.df)
    curve = M.oof_predict(pieces, tuple(M.SEGMENTS), True)[i]
    why = {"early": T.why_from_ridge(lib, "early_hold", n), "late": T.why_from_ridge(lib, "late_hold", n), "mid": [a["result"]["reasoning"]]}
    result = {"duration_s": round(dur, 1), "curve": {"viewers_per_100": curve.round(1).tolist()}, "reference": {"viewers_per_100": st.ref[i].round(1).tolist()},
              "segments": {s: {"percentile_among_channel": round(T.percentile(st.signal[s][i], st.signal[s])), "why": why[s]} for s in M.SEGMENTS},
              "drop_moments": [{"t_s": d["t_s"], "reason": d["reason"]} for d in a["result"]["drop_moments"]],
              "rewatch_level": b["result"]["rewatch_level"], "advice": a["result"]["advice"]}
    artifacts = {"duration_s": dur, "timeline": timeline, "embedding": st.emb[i].tolist()}
    me = brief.library_label(i)
    similar = [s for s in brief.similar_for_draft(artifacts, K_SIMILAR + 1) if s["label"] != me][:K_SIMILAR]
    return result, artifacts, similar


def run(tag: str, ids: list[str], cap: float) -> None:
    from dotenv import load_dotenv

    from src.evals.hook_test.gemini_client import new_genai_client

    load_dotenv(".env")
    real = new_genai_client(os.environ["GEMINI_API_KEY_PAID"])
    paths = blind_paths().set_index("video_id")["blind_path"]
    (OUT / tag).mkdir(parents=True, exist_ok=True)
    for v in ids:
        out = OUT / tag / f"{v}.json"
        if out.exists():
            print(v, "already done")
            continue
        left = cap - ledger.total(stage=STAGE)
        result, artifacts, similar = case(v)
        rec = Recorder(real)
        with tempfile.TemporaryDirectory(prefix="swarm_") as tmp:
            uploads = Path(tmp) / "uploads.json"
            try:
                part = engine.video_part(real, Path(paths[v]), uploads)
                done = engine.run_swarm(result, artifacts, similar, client=rec, video_part=part, max_usd=min(engine.MAX_USD, left),
                                        on_cost=lambda usd, v=v: ledger.record(usd, STAGE, f"{tag}/{v}"))
            finally:
                T.delete_uploads(real, uploads)
        out.write_text(json.dumps({"video_id": v, "tag": tag, "input": {"result": result, "similar": similar}, "raw": rec.calls, **done}, ensure_ascii=False, indent=1))
        print(f"{v}: {done['status']} {done['reason'] or ''} {done['calls']} calls ${done['cost_usd']:.3f}; stage total ${ledger.total(stage=STAGE):.3f} of ${cap:.2f}")


def share_watching(left: list[float | None], t: np.ndarray) -> np.ndarray:
    return np.array([np.mean([x is None or x > s for x in left]) for s in t])


def compare(tag: str) -> None:
    """The simulated viewers next to the real audience of the same Short."""
    st = T.state()
    for f in sorted((OUT / tag).glob("*.json")):
        d = json.loads(f.read_text())
        if d["status"] != "ok":
            print(f.stem, d["reason"])
            continue
        i, dur = st.lib.index_of(d["video_id"]), d["review"]["duration_s"]
        real = st.curves[i] / st.curves[i][0] if st.curves[i].max() <= 5 else st.curves[i] / 100
        t = np.array([.1, .25, .5, .75, .95]) * dur
        sim = share_watching([v["left_s"] for v in d["review"]["viewers"]], t)
        print(f"{d['video_id']} ({dur:.0f} s)  at 10/25/50/75/95 %   real {[round(float(real[round(p * 100) - 1]), 2) for p in (.1, .25, .5, .75, .95)]}   simulated {[round(float(x), 2) for x in sim]}")


def pages(tag: str, out: Path) -> None:
    """Every finished review as a page in the final design, with frames of its video."""
    import math
    import subprocess

    from src.server.swarm_demo import page_for

    for f in sorted((OUT / tag).glob("*.json")):
        d = json.loads(f.read_text())
        if d["status"] != "ok":
            continue
        rows = math.ceil(d["review"]["duration_s"] * 2 / 10)
        jpg = subprocess.run(["ffmpeg", "-v", "error", "-i", f"data/videos/{d['video_id']}.mp4", "-vf", f"fps=2,crop=iw:iw*268/300,scale=300:268,tile=10x{rows}", "-frames:v", "1",
                              "-q:v", "5", "-f", "image2", "-c:v", "mjpeg", "-"], capture_output=True, check=True).stdout
        page, _ = page_for({**d["review"], "film": {"cols": 10, "rows": rows, "per_second": 2}, "tag": "Real agents, step 2 test", "message": d["message"]}, jpg)
        path = out / f"11-swarm-real-{d['video_id']}.html"
        path.write_text(page, encoding="utf-8")
        print(path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("ids", nargs="+")
    a.add_argument("--cap", type=float, required=True, help="most that may be spent under the stage SWARM, all runs together")
    b = sub.add_parser("compare")
    c = sub.add_parser("pages")
    c.add_argument("--out", type=Path, default=Path("plan"))
    for x in (a, b, c):
        x.add_argument("--tag", required=True)
    n = p.parse_args(argv)
    if n.cmd == "run":
        run(n.tag, n.ids, n.cap)
    elif n.cmd == "compare":
        compare(n.tag)
    else:
        pages(n.tag, n.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
