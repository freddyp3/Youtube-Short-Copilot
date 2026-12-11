"""Wall-clock before/after for ``analyze_draft``'s parallel Gemini calls (sequential vs ``parallel=True``).

    ./venv/bin/python -m src.tools.predict_retention.bench_latency video.mp4 [more.mp4 ...]
    ./venv/bin/python -m src.tools.predict_retention.bench_latency --n 4 --reps 2

Each run makes the four paid Gemini calls of a real analysis (about $0.10-0.30 each run on
GEMINI_API_KEY_PAID), so keep ``--n`` x ``--reps`` x 2 modes small. Modes alternate per rep so a slow
patch of API latency hits both. Results go to ``data/bench/latency_<utc>.json`` and a table to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from src.tools.predict_retention import tool as P

OUT_DIR = Path("data/bench")
VIDEOS_DIR = Path("data/videos")


def sample_videos(n: int, seed: int = 7) -> list[Path]:
    """A fixed-seed random sample of channel Shorts from data/videos."""
    pool = sorted(VIDEOS_DIR.glob("*.mp4"))
    return random.Random(seed).sample(pool, min(n, len(pool)))


def run_one(video: Path, parallel: bool, api_key: str) -> dict:
    marks = {"start": time.perf_counter()}

    def on_step(name: str) -> None:
        marks[name] = time.perf_counter()

    out = P.analyze_draft(video, api_key=api_key, on_step=on_step, parallel=parallel)
    end = time.perf_counter()
    wall = end - marks["start"]
    ordered = [(s, marks[s]) for s in P.STEPS if s in marks]
    seg = {}
    if ordered:
        seg["overhead"] = round(ordered[0][1] - marks["start"], 2)
        for i, (s, start_t) in enumerate(ordered):
            next_t = ordered[i + 1][1] if i + 1 < len(ordered) else end
            seg[s] = round(next_t - start_t, 2)
    return {"wall_s": round(wall, 2), "cost_usd": round(out.cost_usd, 4),
            "step_s": seg, "mode": "parallel" if parallel else "sequential"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("videos", nargs="*", type=Path)
    p.add_argument("--n", type=int, default=0, help="sample this many videos from data/videos (ignored if paths given)")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--key-env", default="GEMINI_API_KEY_PAID",
                   help="env var holding the Gemini key (default: the paid key)")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    load_dotenv()
    api_key = os.environ.get(args.key_env)
    if not api_key:
        raise SystemExit(f"{args.key_env} not set")

    videos = args.videos or sample_videos(args.n or 4, args.seed)
    if not videos:
        raise SystemExit("no videos")

    P.state()          # build the library once, outside the timed runs
    P.encoder()
    print(f"{len(videos)} video(s) x {args.reps} rep(s) x 2 modes; warming done", flush=True)

    results = []
    for rep in range(args.reps):
        for video in videos:
            for parallel in ((False, True) if rep % 2 == 0 else (True, False)):
                tag = f"rep{rep} {'par' if parallel else 'seq'} {video.name}"
                try:
                    r = run_one(video, parallel, api_key)
                except Exception as e:
                    print(f"{tag}: FAILED {type(e).__name__}: {e}", flush=True)
                    results.append({"video": str(video), "mode": "parallel" if parallel else "sequential",
                                    "rep": rep, "error": f"{type(e).__name__}: {e}"})
                    continue
                r.update(video=str(video), rep=rep)
                results.append(r)
                print(f"{tag}: {r['wall_s']}s ${r['cost_usd']} steps={r['step_s']}", flush=True)

    ok = [r for r in results if "error" not in r]
    for mode in ("sequential", "parallel"):
        walls = [r["wall_s"] for r in ok if r["mode"] == mode]
        if walls:
            print(f"{mode}: n={len(walls)} mean={statistics.mean(walls):.1f}s median={statistics.median(walls):.1f}s "
                  f"min={min(walls)} max={max(walls)}")
    out = args.out or OUT_DIR / f"latency_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"videos": [str(v) for v in videos], "reps": args.reps, "results": results}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
