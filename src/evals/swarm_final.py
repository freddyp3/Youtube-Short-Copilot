"""The one run whose result the demo shows: the raw clip of a real Short, the swarm on Google's most capable model (plan/11 step 7). Paid.

    ./venv/bin/python -m src.evals.swarm_final run VIDEO --cap 1.50
    ./venv/bin/python -m src.evals.swarm_final demo VIDEO    # free: the saved result becomes the content of /demo

The clip is not a new draft: it was published on 2024-04-19 (xlwjtSiVr5A, with "99% LOSE" on screen the whole time; found out on 2026-12-25) and is one of the
Shorts the models learned from. So the demo's percentiles for opening and ending are not a test. Its drop moments are: Gemini gets no real
outcome for them. Predicted 19.0 and 5.5 s; the real loss was steepest at 18.9 s (rank 1 of 95 moments) and steeper at 5.5 s than at 84 % of the moments. The
strict development run (reference curve without this Short) said 18.8 and 5.5 s. The clip's 2.7 million views came two years before this tool.

The analysis runs on ``gemini-3.8-flash`` as always: the predictions were tested with it and with nothing else. Only the swarm (viewers, critics,
referee, editor) uses ``MODEL``. Users get the swarm on ``gemini-3.8-flash``, so the demo says which model it shows. Every finished call is
kept in ``OUT``, so a run that breaks off goes on where it stopped and pays nothing twice.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import tempfile
import threading
from pathlib import Path

from src.models.judge import ledger
from src.tools.predict_retention import tool as T
from src.tools.swarm import engine as E, review as R

MODEL, STAGE, OUT = "gemini-4-carbon", "SWARM7", Path("data/swarm/final")
ASSETS = Path("src/server/assets")
TAG = "Demo, based on a real review"
# What the demo changes in the real review, after Fredrik watched it (2026-12-25): the first opponent is Buzz, the opening is strong because it starts in a
# fight, the third fix is a question that starts comments, and people comment from the first second. When each viewer leaves, why, and
# everything the prediction models say is untouched. Comments by (kind of viewer, second they leave, which of those).
COMMENTS = {("gamer", 9.2, 0): (.4, "buzz hook first second 😭"), ("doubter", 5.2, 0): (1.2, "piper up close is so cooked"),
            ("impatient", 5.8, 0): (2.0, "no intro just violence 😭"), ("fan", None, 0): (2.9, "piper W"),
            ("laugh", 9.2, 0): (4.5, "buzz thumbs down from the grave 💀"), ("newbie", None, 0): (5.4, "what are those green boxes"),
            ("casual", 9.5, 0): (7.4, "wait she hits from that far?"), ("doubter", 12.5, 0): (8.8, "why did griff just walk straight 💀"),
            ("gamer", None, 0): (11.5, "edgar didnt even use jump"), ("fan", None, 1): (14.3, "THE SUPER TIMING"),
            ("impatient", None, 0): (17.8, "1027 hp left omg"), ("doubter", None, 0): (18.9, "ok that was clean")}
CRITIC_EDITS = {
    "hook": {"short": "Starts right in a fight", "fix": None,
             "sees": "Buzz hooks Piper in the first second, so the video opens in the middle of a fight. No intro and no walking around first.",
             "says": "People have a question at once: does Piper get out of this? 60% of this channel's Shorts hold more viewers at the start, so the prediction "
                     "is only average here, but there is nothing slow to cut."},
    "pacing": {"sees": "After Piper beats Buzz at 4.6 seconds and Griff at 8.8 seconds, she spends a second and a half each time just walking across open "
                       "ground to pick up power cubes."},
    "community": {"at_s": None, "short": "Nothing to argue about yet",
                  "sees": "Piper wins four fights in a row and finishes with 1027 health, but nothing on screen invites a reply.",
                  "says": "“99% lose” is all over Brawl Stars Shorts right now, and everyone likes to think they are the 1%. This win is close enough to argue "
                          "about: skill, luck or 9 power cubes?",
                  "fix": "Put “99% lose this” on screen and leave it there for the whole video. Pin the question: would you have won this?"}}
MESSAGE = {
    "title": "Almost ready: two trims and one question",
    "intro": "Your opening works. Buzz hooks Piper in the first second and the fight is on. The middle and the ending beat 67% and 73% of your Shorts. A few "
             "simulated viewers swipe right away because Brawl Stars isn’t for them, and no edit changes that. The ones you can keep leave in the quiet moments "
             "between the fights.",
    "fixes": [
        {"critic": "pacing", "at_s": 5.5, "title": "Speed up the walks for cubes",
         "why": "After beating Buzz and Griff, Piper just walks across open ground to grab cubes. Nothing new happens, and 8 of 21 simulated viewers left around "
                "0:05 and 0:09.",
         "do": "Speed up the walks from 0:05 to 0:07 and from 0:09 to 0:11, so each fight leads straight into the next one."},
        {"critic": "ending", "at_s": 19.0, "title": "Trim the fading pin animation",
         "why": "The pin is a fun finish, but it stays until the music fades, and that tells people the video is over.",
         "do": "Cut right after the Piper pin pops up, so the video loops back into the first fight."},
        {"critic": "community", "at_s": None, "title": "Give people something to argue about",
         "why": "“99% lose” is all over Brawl Stars Shorts right now, and this win is close enough to fight about in the comments: skill, luck or 9 power cubes?",
         "do": "Put “99% lose this” on screen and leave it there for the whole video. Pin the question: would you have won this?"}],
    "keep": "The start and the four fights in a row. You are in a fight from the first second, and it gets closer every time until Piper wins with 1027 health "
            "left. Don’t put an intro in front of it.",
    "close": "If you only have time for one thing, speed up the walks."}


class Kept:
    """The finished calls on disk, one file each. ``already_spent`` is what the review jobs call it."""

    already_spent = 0.0

    def __init__(self, folder: Path):
        self.folder, self.lock = folder, threading.Lock()
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, stage: str) -> Path:
        return self.folder / (stage.replace(":", "_") + ".json")

    def get(self, stage: str):
        return json.loads(self.path(stage).read_text()) if self.path(stage).exists() else None

    def put(self, stage: str, value) -> None:
        with self.lock:
            self.path(stage).write_text(json.dumps(value, ensure_ascii=False))


def run(video: Path, cap: float, client=None, on_cost=None) -> dict:
    from src.tools.audience import brief

    if client is None:
        from dotenv import load_dotenv

        from src.evals.hook_test.gemini_client import new_genai_client

        load_dotenv(".env")
        client = new_genai_client(os.environ["GEMINI_API_KEY_PAID"])
    pay = on_cost or (lambda usd: ledger.record(usd, STAGE, "final"))
    kept = Kept(OUT / "stages")
    done = T.analyze_draft(video, client=client, on_cost=pay, on_step=print, checkpoint=kept)
    (OUT / "analysis.json").write_text(json.dumps({"result": done.result, "artifacts": done.artifacts}, ensure_ascii=False))
    similar = brief.similar_for_draft(done.artifacts, R.K_SIMILAR)
    with tempfile.TemporaryDirectory(prefix="final_") as tmp:
        uploads = Path(tmp) / "uploads.json"
        try:
            blind = T.blind_copy(video, Path(tmp))
            result = R.add_swarm(done.result, done.artifacts, similar, client=client, video_part=E.video_part(client, blind, uploads), state=T.state(), on_cost=pay,
                                 on_step=print, checkpoint=kept, max_usd=cap - (0 if on_cost else ledger.total(stage=STAGE)), model=MODEL)
            film = R.make_film(blind, float(done.artifacts["duration_s"]))
        finally:
            T.delete_uploads(client, uploads)
    out = {"result": result, "similar": similar, "film": film, "duration_s": done.artifacts["duration_s"]}
    (OUT / "final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(result["swarm"]["status"], result["swarm"].get("reason") or "", "" if on_cost else f"${ledger.total(stage=STAGE):.3f} of ${cap:.2f}")
    return out


def demo(video: Path) -> None:
    d = json.loads((OUT / "final.json").read_text())
    swarm, film = d["result"]["swarm"], R.make_film(video, float(d["duration_s"]), frames=170, per_s=8.0)
    review, seen = swarm["review"], {}
    for v in review["viewers"]:
        key = (v["who"], v["left_s"])
        n = seen[key] = seen.get(key, -1) + 1
        at, text = COMMENTS.get((*key, n), (None, None))
        v["comment"] = {"at_s": at, "text": text} if text else None
    if sum(v["comment"] is not None for v in review["viewers"]) != len(COMMENTS):
        raise SystemExit("a comment has no viewer")
    for c in review["critics"]:
        c.update(CRITIC_EDITS.get(c["who"], {}))
    page = {"note": f"Based on a real review of the raw clip of a Short published in 2024 (review of 2026-12-24). Predictions: the project's models. When and why viewers leave, and the critics on pacing, "
                    f"ending and sound: {swarm['model']}. Comments, hook and community critic and the message were edited by hand (src/evals/swarm_final.py).", "tag": TAG,
            **review, "film": {k: film[k] for k in ("cols", "rows", "per_second")}, "message": MESSAGE}
    (ASSETS / "swarm_demo.json").write_text(json.dumps(page, ensure_ascii=False, indent=1) + "\n")
    (ASSETS / "swarm_demo_film.jpg").write_bytes(base64.b64decode(film["jpg"]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("video", type=Path)
    a.add_argument("--cap", type=float, required=True)
    sub.add_parser("demo").add_argument("video", type=Path)
    n = p.parse_args(argv)
    run(n.video.expanduser(), n.cap) if n.cmd == "run" else demo(n.video.expanduser())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
