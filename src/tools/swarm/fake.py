"""A stand-in for Gemini that costs nothing, so the swarm can be run and broken on purpose.

    ./venv/bin/python -m src.tools.swarm.fake --result data/models/judge/demo/bD4awQT5RRw.json --out review.json

It answers every agent with made-up but well-formed text. ``script`` replaces the answers of single agents, one entry per call: a dict
(sent as JSON), a string (sent as it is), an exception (raised). After the script the normal answers follow.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
from pathlib import Path
from types import SimpleNamespace

from src.tools.swarm import agents as A

WHY = ("nothing new for two seconds", "same picture again", "do not know what this is", "seen this before", "the joke is over", "waiting for something")
SAID = ("wait what", "that was clean", "part 2??", "what brawler is this", "no way 😂", "the sound tho", "i do this every game", "bro is cooking")


class FakeGemini:
    def __init__(self, script: dict[str, list] | None = None, seed: int = 0, tokens: tuple[int, int] = (3000, 700)):
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.seed, self.tokens = seed, tokens
        self.calls: list[tuple[str, list, object]] = []
        self.lock = threading.Lock()
        self.models = self

    def generate_content(self, model, contents, config):
        prompt = contents[-1]
        agent = re.match(r"AGENT (\S+)", prompt).group(1)
        with self.lock:
            self.calls.append((agent, contents, config))
            planned = self.script.get(agent) or []
            answer = planned.pop(0) if planned else None
        if isinstance(answer, BaseException):
            raise answer
        if answer is None:
            answer = self.make(agent, prompt)
        return SimpleNamespace(text=answer if isinstance(answer, str) else json.dumps(answer), candidates=[], model_version=f"fake-{model}",
                               usage_metadata=SimpleNamespace(prompt_token_count=self.tokens[0], candidates_token_count=self.tokens[1],
                                                              thoughts_token_count=0, total_token_count=sum(self.tokens)))

    def make(self, agent: str, prompt: str) -> dict:
        rnd = random.Random(f"{self.seed}{agent}")
        role, _, who = agent.partition(":")
        dur = float(re.search(r"(?:Length: |\()(\d+\.\d) s", prompt).group(1))
        if role == "viewer":
            out = []
            for seat in range(1, A.SEATS + 1):
                left = None if rnd.random() < .3 else round(rnd.uniform(1, dur - 1), 1)
                says = rnd.random() < .45 and (left is None or left > 1.5)
                out.append({"seat": seat, "left_s": left, "sure": rnd.choice(["low", "medium", "high"]), "why": left and rnd.choice(WHY),
                            "comment": {"at_s": round(rnd.uniform(.5, (left or dur) - .5), 1), "text": rnd.choice(SAID)} if says else None})
            return {"viewers": out}
        if role == "critic":
            ids = [i.strip() for i in re.search(r"you may cite: (.*?); and t:", prompt).group(1).split(",") if i.strip() != "none"]
            at = {"hook": 1.0, "pacing": dur * .55, "ending": dur - 1, "sound": None, "community": dur * .4}[who]
            if who == "sound":
                return {"short": "Nothing to change", "sees": "The music and the voice are both easy to hear.", "says": "Nothing here costs you viewers.",
                        "at_s": None, "fix": None, "evidence": []}
            return {"short": f"Sample {who} opinion", "sees": f"A sample of what the {who} critic saw.", "says": "It matters for a sample reason.",
                    "at_s": round(at, 1), "fix": f"A sample fix from the {who} critic.", "evidence": ids[:1] or [f"t:{at:.0f}"]}
        order = re.findall(r"^(?:-|\d+\.) critic: (\w+)", prompt, re.M)
        if role == "referee":
            return {"decisions": [{"critic": c, "keep": True, "merge_into": None, "reason": "The evidence supports it."} for c in order], "ranking": order}
        return {"ready": not order, "title": "A sample verdict", "intro": "This text comes from the fake model.", "keep": "Keep the start.", "close": "Do the first one first.",
                "fixes": [{"critic": c, "title": f"Sample {c} title", "why": "A sample reason.", "do": "A sample instruction."} for c in order]}


def main(argv=None) -> int:
    from src.tools.swarm.engine import run_swarm

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--result", type=Path, required=True, help="a saved predict_retention result")
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    result = json.loads(a.result.read_text())
    dur = result["duration_s"]
    timeline = [{"start_s": float(s), "end_s": min(dur, s + 1.0), "seen": f"second {s} of the video", "heard": "music"} for s in range(int(dur + .999))]
    out = run_swarm(result, {"duration_s": dur, "timeline": timeline}, [], client=FakeGemini(seed=a.seed), video_part="the video",
                    on_event=lambda e: print("  ", e["type"], e.get("who", "")))
    print(f"{out['status']}: {out['calls']} calls, would have cost about ${out['cost_usd']:.3f} with these made-up token counts")
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
