"""The shape of every agent's answer, and the checks a schema cannot express.

A check returns (value, problem). A problem means the answer is unusable and the agent is asked once more. Small faults
are repaired instead: a comment that breaks a rule is dropped, the viewer who wrote it stays.
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ValidationError

from src.tools.audience.brief import clean_text
from src.tools.swarm.agents import CRITICS, SEATS

CriticId = Literal["hook", "pacing", "ending", "sound", "community"]


class Comment(BaseModel):
    at_s: float
    text: str


class Viewer(BaseModel):
    seat: int
    left_s: Optional[float]
    sure: Literal["low", "medium", "high"]
    why: Optional[str]
    comment: Optional[Comment]


class ViewerGroup(BaseModel):
    viewers: list[Viewer]


class Critic(BaseModel):
    short: str
    sees: str
    says: str
    at_s: Optional[float]
    fix: Optional[str]
    evidence: list[str]


class Decision(BaseModel):
    critic: CriticId
    keep: bool
    merge_into: Optional[CriticId]
    reason: str


class Referee(BaseModel):
    decisions: list[Decision]
    ranking: list[CriticId]


class Fix(BaseModel):
    critic: CriticId
    title: str
    why: str
    do: str


class Editor(BaseModel):
    ready: bool
    title: str
    intro: str
    fixes: list[Fix]
    keep: str
    close: str


# nobody says in a comment that they are about to swipe away
EXPLAINS_LEAVING = re.compile(r"swip|scroll|skip|boring|bored|leaving|\bbye\b|too long|too slow|next video", re.I)
PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", re.I)
TIME = re.compile(r"\b(\d):([0-5]\d)\b")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
PLACEHOLDER = re.compile(r"\{[^}]*\}")
_UNITS = "one two three four five six seven eight nine".split()
_TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
SPELLED = re.compile(rf"\b(?:({'|'.join(_TENS)})(?:[- ]({'|'.join(_UNITS)}))?|({'|'.join(_TEENS)}))\b", re.I)
T_REF = re.compile(r"^t:(\d+(?:\.\d+)?)$")


def parse(model: type[BaseModel], data) -> tuple[BaseModel | None, str | None]:
    try:
        return model.model_validate(data), None
    except ValidationError as e:
        return None, f"schema: {e.error_count()} problem(s), first at {'.'.join(map(str, e.errors()[0]['loc']))}"


def same(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def words(text: str) -> int:
    return len(text.split())


def check_viewers(data, dur: float, real_comments: list[str]) -> tuple[list[dict] | None, str | None]:
    g, bad = parse(ViewerGroup, data)
    if bad:
        return None, bad
    if sorted(v.seat for v in g.viewers) != list(range(1, SEATS + 1)):
        return None, f"needs seats 1 to {SEATS}, once each"
    known, out = {same(c) for c in real_comments if words(c) > 3}, []
    for v in sorted(g.viewers, key=lambda v: v.seat):
        left = v.left_s
        if left is not None and left >= dur - .25:
            left = None                                  # leaving in the last instant is watching it
        if left is not None and left < .3:
            return None, "a viewer leaves before the video starts"
        why = clean_text(v.why or "", 80).rstrip(".") or None
        if left is not None and not why:
            return None, "a viewer leaves without a reason"
        out.append({"left_s": None if left is None else round(left, 1), "why": why if left is not None else None, "sure": v.sure,
                    "comment": good_comment(v.comment, left if left is not None else dur, known)})
    return out, None


def good_comment(c: Comment | None, until: float, known: set[str]) -> dict | None:
    if c is None:
        return None
    text = clean_text(c.text, 60)
    if not text or EXPLAINS_LEAVING.search(text) or same(text) in known or not 0 < c.at_s < until:
        return None
    return {"at_s": round(c.at_s, 1), "text": text}


def digits(text: str) -> str:
    """Spelled-out numbers from ten to ninety-nine as digits, so the checks below see them. Smaller ones are ordinary words."""
    return SPELLED.sub(lambda m: str(10 + _TEENS.index(m[3].lower()) if m[3] else 20 + 10 * _TENS.index(m[1].lower()) + (1 + _UNITS.index(m[2].lower()) if m[2] else 0)), text)


def loose_percent(text: str, allowed: str) -> str | None:
    """A percentage in ``text`` that is written nowhere in ``allowed``."""
    known = {float(x) for x in PERCENT.findall(digits(allowed))}
    return next((x for x in PERCENT.findall(digits(text)) if float(x) not in known), None)


def loose_number(text: str, allowed: str, dur: float) -> str | None:
    """A number in ``text`` that is not a time inside the video and is written nowhere in ``allowed``."""
    for m, s in TIME.findall(text):
        if int(m) * 60 + int(s) > dur:
            return f"{m}:{s}"
    known = {float(x) for x in NUMBER.findall(digits(allowed))}
    return next((x for x in NUMBER.findall(TIME.sub(" ", digits(text))) if float(x) not in known), None)


def check_critic(data, dur: float, evidence: dict[str, str]) -> tuple[dict | None, str | None]:
    c, bad = parse(Critic, data)
    if bad:
        return None, bad
    out = {"short": clean_text(c.short, 60).rstrip("."), "sees": clean_text(c.sees, 320), "says": clean_text(c.says, 320),
           "at_s": c.at_s, "fix": clean_text(c.fix or "", 260) or None, "evidence": list(dict.fromkeys(c.evidence))}
    if not out["short"] or words(out["short"]) > 6:
        return None, "`short` must have 1 to 6 words"
    if not out["sees"] or not out["says"]:
        return None, "`sees` and `says` must not be empty"
    if c.at_s is not None and not 0 <= c.at_s <= dur:
        return None, f"`at_s` must be between 0 and {dur:.1f}"
    text = " ".join(str(out[k]) for k in ("short", "sees", "says", "fix"))
    if PLACEHOLDER.search(text):
        return None, "no placeholders in curly brackets"
    if x := loose_percent(text, " ".join(evidence.values())):
        return None, f"{x}% is not in the evidence"
    return out, None


def evidence_problem(fix: dict, evidence: dict[str, str], dur: float) -> str | None:
    """Why code throws a fix out before the referee sees it, or None."""
    if not fix["evidence"]:
        return "It names no evidence."
    for e in fix["evidence"]:
        t = T_REF.match(e)
        if t and float(t.group(1)) > dur:
            return f"It points to {e}, after the end of the video."
        if not t and e not in evidence:
            return f"It points to evidence that does not exist ({clean_text(e, 30)})."
    return None


def check_referee(data, proposed: list[str]) -> tuple[dict | None, str | None]:
    r, bad = parse(Referee, data)
    if bad:
        return None, bad
    if sorted(d.critic for d in r.decisions) != sorted(proposed):
        return None, "needs exactly one decision per proposed change"
    kept = [d.critic for d in r.decisions if d.keep]
    if any(d.merge_into and (d.keep or d.merge_into not in kept) for d in r.decisions):
        return None, "a change can only be merged into one that is kept"
    if sorted(r.ranking) != sorted(kept):
        return None, "`ranking` must list every kept critic once"
    return {"ranking": list(r.ranking),
            "rejected": {d.critic: clean_text(d.reason, 200) for d in r.decisions if not d.keep}}, None


def check_editor(data, fixes: list[dict], facts: list[str], dur: float) -> tuple[dict | None, str | None]:
    e, bad = parse(Editor, data)
    if bad:
        return None, bad
    if [f.critic for f in e.fixes] != [f["who"] for f in fixes]:
        return None, "needs the same changes in the same order"
    if e.ready != (not fixes):
        return None, "`ready` does not match the list of changes"
    out = {"title": clean_text(e.title, 90), "intro": clean_text(e.intro, 500), "keep": clean_text(e.keep, 400), "close": clean_text(e.close, 250),
           "fixes": [{"critic": f.critic, "at_s": x["at_s"], "title": clean_text(f.title, 60), "why": clean_text(f.why, 420), "do": clean_text(f.do, 260)}
                     for f, x in zip(e.fixes, fixes)]}
    if not all([out["title"], out["intro"], out["keep"], out["close"], *(f[k] for f in out["fixes"] for k in ("title", "why", "do"))]):
        return None, "a text is empty"
    text = " ".join([out["title"], out["intro"], out["keep"], out["close"], *(f[k] for f in out["fixes"] for k in ("title", "why", "do"))])
    allowed = " ".join(facts + [str(f[k]) for f in fixes for k in ("sees", "says", "fix", "at_s")])
    if x := loose_number(text, allowed, dur):
        return None, f"the number {x} is not in the facts"
    return out, None


assert set(CriticId.__args__) == set(CRITICS)
