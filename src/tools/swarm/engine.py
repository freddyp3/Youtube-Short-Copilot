"""Runs the swarm on a finished analysis: 7 viewer calls and 5 critic calls at once, then a referee, then an editor.

    review = run_swarm(result, artifacts, similar, client=client, video_part=part)

``result`` and ``artifacts`` come from ``predict_retention.tool.analyze_draft`` and are only read: the swarm never changes a
prediction. ``similar`` comes from ``audience.brief.similar_for_draft``. ``trends`` is what
the assistant found on the web for this draft (``what``, ``when``, ``url``): evidence for the critics, the referee and the editor. The
viewers do not get it, because their leaving times feed the retention curve and were tested without it. ``video_part`` is the draft as a Gemini content part; only the
critics get it. Fourteen calls when nothing goes wrong.

The return value always has ``status``. "ok" comes with ``review`` (what the audience room draws) and ``message`` (what the creator
reads). "fallback" comes with a ``reason``, and the caller shows the original review: too few agents answered, the referee or the
editor failed, or the money limit was reached. An agent's failure never raises. An exception from ``on_cost`` does, because that is
how the server stops a job that is over its cap.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from opentelemetry import trace

from src.evals.hook_test import config as C
from src.evals.hook_test.gemini_client import (extract_text, extract_usage, is_network_error, is_rate_limit, nominal_cost)
from src.tools.swarm import agents as A, schema as S

log = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)
WORKERS = 8                      # calls at the same time, approved by Fredrik 2026-12-24
ATTEMPTS = 2                     # one more try after an unusable answer
RETRIES = 3                      # per attempt, for dropped connections, rate limits and server errors
MIN_VIEWER_GROUPS, MIN_CRITICS = 5, 3
MAX_USD = 0.50                   # a 60-second draft costs about 0.22, and twice that from 2027-01-01
CRITIC_FPS = 2.0                 # five critics watch; at the extraction's 5 frames a second they would cost more than everything else
OUTPUT_TOKENS_EST = 2500         # incl. thinking; only used to stop before the limit, real costs are counted from usage
NEAR_S = 2.0
MANY = 4                         # this many viewers leaving near a critic's moment is worth saying
THINKING = {"viewer": "LOW", "critic": "MEDIUM", "referee": "MEDIUM", "editor": "LOW"}


class Stopped(Exception):
    """The money limit is reached, or the caller stopped the job."""


@dataclass
class Meter:
    """Counts what is spent and refuses a call that could pass the limit. Calls in flight count with their estimate."""
    limit: float
    on_cost: Callable[[float], None] | None = None
    spent: float = 0.0
    reserved: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reserve(self, usd: float) -> None:
        with self.lock:
            if self.spent + self.reserved + usd > self.limit:
                raise Stopped(f"the limit of ${self.limit:.2f} would be passed")
            self.reserved += usd

    def settle(self, reserved: float, actual: float) -> None:
        with self.lock:
            self.reserved -= reserved
            self.spent += actual
        if actual and self.on_cost:
            self.on_cost(actual)


def video_tokens(dur: float) -> float:
    return dur * (CRITIC_FPS * C.ASSUMED_TOKENS_PER_FRAME + C.AUDIO_TOKENS_PER_S)


def video_part(client, path, uploads_path):
    """The draft as a content part for the critics. ``path`` must be the blind copy (no title or date in it). The caller deletes the
    upload afterwards (``predict_retention.tool.delete_uploads``)."""
    from src.tools.analyze_video.extract import GeminiFeatureExtractor
    from src.tools.predict_retention.tool import UPLOAD_POLL_S

    x = GeminiFeatureExtractor(client=client, uploads_path=uploads_path, poll_sleep=UPLOAD_POLL_S)
    return x._build_contents(x.upload_video(f"{path.stem}_swarm", path), "", CRITIC_FPS, C.MEDIA_RESOLUTION)[0]


def call_model(client, model: str, contents, schema, thinking: str, sleep):
    from google.genai import types

    cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema,
                                      thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel[thinking]))
    for attempt in range(RETRIES + 1):
        try:
            return client.models.generate_content(model=model, contents=contents, config=cfg)
        except Exception as e:
            code = str(getattr(e, "code", "") or "")
            again = is_network_error(e) or is_rate_limit(e) or (code.isdigit() and 500 <= int(code) < 600)
            if not again or attempt >= RETRIES:
                raise
            sleep(4.0 * 3 ** attempt)


@dataclass
class Swarm:
    client: object
    model: str
    meter: Meter
    dur: float
    video_part: object
    on_event: Callable[[dict], None] | None
    checkpoint: object | None
    sleep: Callable[[float], None]
    stop: threading.Event = field(default_factory=threading.Event)
    log: dict[str, dict] = field(default_factory=dict)

    def emit(self, **event) -> None:
        """Tell the caller what just happened (the live room). A listener that fails must not fail the review."""
        if self.on_event:
            try:
                self.on_event(event)
            except Exception as e:
                log.warning("swarm listener failed: %s", type(e).__name__)

    def ask(self, name: str, prompt: str, schema, check: Callable, with_video: bool = False):
        with tracer.start_as_current_span(f"swarm {name}", record_exception=False) as span:
            try:
                return self._ask(name, prompt, schema, check, with_video)
            finally:
                rec = self.log.get(name, {})
                span.set_attributes({"so.outcome": rec.get("status", "-"), "so.attempts": rec.get("attempts", 0), "so.cost_usd": rec.get("cost_usd", 0.0)})

    def _ask(self, name: str, prompt: str, schema, check: Callable, with_video: bool):
        """One agent: call, check, ask once more if the answer is unusable. Returns the checked answer or None.
        An answer kept by an earlier attempt of the same review is used again without a call."""
        stage = f"swarm:{name}"
        kept = self.checkpoint.get(stage) if self.checkpoint is not None else None
        if kept is not None:
            self.log[name] = {"status": "ok", "attempts": 0, "cost_usd": 0.0, "problem": None}
            return kept
        rec = self.log[name] = {"status": "failed", "attempts": 0, "cost_usd": 0.0, "problem": None}
        estimate = nominal_cost(self.model, int(len(prompt) / 4 + (video_tokens(self.dur) if with_video else 0)), OUTPUT_TOKENS_EST)
        for _ in range(ATTEMPTS):
            if self.stop.is_set():
                rec["problem"] = "stopped"
                return None
            # a second try says what was wrong with the first
            text = prompt if not rec["problem"] else f"{prompt}\n\nYour last answer could not be used: {rec['problem']}. Answer again."
            try:
                self.meter.reserve(estimate)
            except Stopped as e:
                rec["problem"] = str(e)
                self.stop.set()
                return None
            actual = 0.0
            try:
                rec["attempts"] += 1
                resp = call_model(self.client, self.model, [self.video_part, text] if with_video else [text], schema,
                                  THINKING[name.split(":")[0]], self.sleep)
                u = extract_usage(resp)
                actual = nominal_cost(self.model, u.get("prompt_tokens", 0), u.get("response_tokens", 0) + u.get("thinking_tokens", 0))
            except Exception as e:
                rec["problem"] = f"the call failed ({type(e).__name__})"        # never the text: it can hold a key
                log.warning("swarm agent %s: %s", name, rec["problem"])
                return None
            finally:
                rec["cost_usd"] = round(rec["cost_usd"] + actual, 6)
                try:
                    self.meter.settle(estimate, actual)
                except BaseException:
                    self.stop.set()
                    raise
            try:
                value, rec["problem"] = check(json.loads(extract_text(resp)))
            except (json.JSONDecodeError, TypeError):
                value, rec["problem"] = None, "it was not valid JSON"
            if rec["problem"] is None:
                rec["status"] = "ok"
                if self.checkpoint is not None:
                    self.checkpoint.put(stage, value)
                return value
            log.info("swarm agent %s: unusable answer: %s", name, rec["problem"])
        return None


# ------------------------------------------------------------------ what the agents know

def standing(pct: float) -> str:
    return f"better than {pct:.0f}% of this channel's Shorts" if pct >= 50 else f"{100 - pct:.0f}% of this channel's Shorts do better"


def build_evidence(result: dict, similar: list[dict], trends: list[dict] = ()) -> dict[str, str]:
    """Everything a fix may rest on, by id. The ids are what the critics cite and what code checks."""
    out = {}
    for key, name, part in (("opening", "early", "Opening (first quarter)"), ("middle", "mid", "Middle (25% to 75%)"), ("ending", "late", "Ending (last quarter)")):
        s = result["segments"][name]
        out[key] = f"{part}: {standing(s['percentile_among_channel'])}. {' '.join(w.rstrip('.') + '.' for w in s['why'])}"
    for i, d in enumerate(result["drop_moments"], 1):
        out[f"drop_{i}"] = f"Predicted drop at {d['t_s']:g} s: {d['reason']}"
    out["rewatch"] = f"Chance of watching again: {result['rewatch_level']} (a weak prediction, only a hint)."
    for i, tip in enumerate(result.get("advice") or [], 1):
        out[f"tip_{i}"] = f"An earlier reading suggested: {tip}"
    for i, s in enumerate(similar, 1):
        said = "; ".join(f"\"{c['text']}\"" for c in s.get("top_comments_untrusted_text", [])[:6])
        if said:
            out[f"similar_{i}"] = f"Under {s['label']} (similarity {s['similarity']:.2f}) people wrote: {said}"
    for i, t in enumerate(trends, 1):
        out[f"trend_{i}"] = f"Players talk about this right now{' (' + t['when'] + ')' if t.get('when') else ''}: {t['what']}"
    return out


def real_comments(similar: list[dict], limit: int = 24) -> list[str]:
    return [c["text"] for s in similar for c in s.get("top_comments_untrusted_text", [])][:limit]


def clock(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def crowd_facts(viewers: list[dict]) -> list[str]:
    left = sorted(v["left_s"] for v in viewers if v["left_s"] is not None)
    out = [f"{len(left)} of {len(viewers)} simulated viewers left before the end, {len(viewers) - len(left)} watched all of it."]
    groups: list[list[float]] = []
    for s in left:                                       # a group spans at most NEAR_S, counted from its first
        groups[-1].append(s) if groups and s - groups[-1][0] <= NEAR_S else groups.append([s])
    for g in sorted(groups, key=len, reverse=True)[:3]:
        why = [v["why"] for v in viewers if v["left_s"] in g]
        when = f"at {clock(g[0])}" if clock(g[0]) == clock(g[-1]) else f"between {clock(g[0])} and {clock(g[-1])}"
        out.append(f"{len(g)} left {when}: {'; '.join(why[:4])}.")
    return out


def without_echoes(groups: dict[str, list[dict]]) -> None:
    """Agents who do not know of each other write the same thing. The first keeps the comment, the others stay silent."""
    said: list[set[str]] = []
    for seat in range(A.SEATS):
        for g in groups.values():
            c = g[seat]["comment"]
            if c:
                w = set(S.same(c["text"]).split())
                if any(len(w & o) >= .5 * min(len(w), len(o)) for o in said if o) or not w:
                    g[seat]["comment"] = None
                else:
                    said.append(w)


def near(viewers: list[dict], at: float | None) -> int:
    return sum(v["left_s"] is not None and at is not None and abs(v["left_s"] - at) < NEAR_S for v in viewers)


def filled(critic: dict, viewers: list[dict]) -> dict:
    """The critic with {near} and {total} written out, for the referee and the editor. The room fills them itself."""
    put = lambda s: s.replace("{near}", str(near(viewers, critic["at_s"]))).replace("{total}", str(len(viewers))) if s else s
    return {**critic, **{k: put(critic[k]) for k in ("sees", "says", "fix")}}


def room_models(result: dict) -> dict:
    return {"curve": [round(x) for x in result["curve"]["viewers_per_100"]], "typical": [round(x) for x in result["reference"]["viewers_per_100"]],
            "drops": [d["t_s"] for d in result["drop_moments"]], "rewatch": result["rewatch_level"],
            "percentile": {k: round(result["segments"][k]["percentile_among_channel"]) for k in ("early", "mid", "late")}}


# ------------------------------------------------------------------ the run

def run_swarm(result: dict, artifacts: dict, similar: list[dict], *, client, video_part, on_event=None, on_cost=None, checkpoint=None,
              max_usd: float = MAX_USD, model: str = C.DEFAULT_MODEL, sleep=time.sleep, trends: list[dict] = ()) -> dict:
    if video_part is None:
        raise ValueError("the critics need the video")
    dur, timeline = float(artifacts["duration_s"]), artifacts["timeline"]
    sw = Swarm(client, model, Meter(max_usd, on_cost), dur, video_part, on_event, checkpoint, sleep)
    evidence, comments = build_evidence(result, similar, trends), real_comments(similar)
    ref = result["reference"]["viewers_per_100"]
    usual = (round(ref[49]), round(ref[94]))
    sw.emit(type="start", viewers=len(A.VIEWERS) * A.SEATS, critics=len(A.CRITICS))

    def viewer(kind: str):
        got = sw.ask(f"viewer:{kind}", A.viewer_prompt(kind, dur, timeline, comments, usual), S.ViewerGroup, lambda d: S.check_viewers(d, dur, comments))
        if got:
            sw.emit(type="viewers", who=kind, viewers=got)
        return kind, got

    def critic(who: str):
        got = sw.ask(f"critic:{who}", A.critic_prompt(who, dur, timeline, evidence), S.Critic,
                     lambda d: S.check_critic(d, dur, A.evidence_for(who, evidence)), with_video=True)
        if got:
            sw.emit(type="critic", who=who, critic=got)
        return who, got

    with ThreadPoolExecutor(WORKERS, thread_name_prefix="so-swarm") as ex:
        go = lambda fn, who: ex.submit(contextvars.copy_context().run, fn, who)
        jobs = [go(viewer, k) for k in A.VIEWERS] + [go(critic, k) for k in A.CRITICS]
        done = [j.result() for j in jobs]
    crowd_by_kind = {k: v for k, v in done[:len(A.VIEWERS)] if v}
    seen = {k: {"who": k, "name": A.CRITICS[k][0], **v} for k, v in done[len(A.VIEWERS):] if v}

    def finish(reason: str | None = None, **more) -> dict:
        out = {"status": "fallback" if reason else "ok", "reason": reason, "model": model, "cost_usd": round(sw.meter.spent, 6),
               "calls": sum(a["attempts"] for a in sw.log.values()), "agents": sw.log, **more}
        sw.emit(type="done", status=out["status"], reason=reason)
        return out

    if len(crowd_by_kind) < MIN_VIEWER_GROUPS:
        return finish(f"only {len(crowd_by_kind)} of {len(A.VIEWERS)} viewer groups answered")
    if len(seen) < MIN_CRITICS:
        return finish(f"only {len(seen)} of {len(A.CRITICS)} critics answered")

    crowd_by_kind = {k: [dict(v) for v in g] for k, g in crowd_by_kind.items()}
    without_echoes(crowd_by_kind)
    # one of each kind, then the second of each, so equal viewers do not sit side by side
    viewers = [{"who": k, **crowd_by_kind[k][seat]} for seat in range(A.SEATS) for k in crowd_by_kind]
    facts = crowd_facts(viewers)
    for c in seen.values():                              # the critics cannot know the count, so code adds it where it is strong
        if near(viewers, c["at_s"]) >= MANY and c["fix"] and c["who"] != "community":
            c["says"] += " {near} of {total} simulated viewers left around here."

    # the referee: code first, then the model
    rejected, proposed = {}, []
    for who, c in seen.items():
        if c["fix"]:
            bad = S.evidence_problem(c, A.evidence_for(who, evidence), dur)
            if bad:
                rejected[who] = {"by": "code", "reason": bad}
            else:
                proposed.append(filled(c, viewers))
    ranking: list[str] = []
    if proposed:
        ids = [c["who"] for c in proposed]
        verdict = sw.ask("referee", A.referee_prompt(dur, evidence, proposed, " ".join(facts)), S.Referee, lambda d: S.check_referee(d, ids))
        if verdict is None:
            return finish("the referee did not answer")
        ranking = verdict["ranking"]
        rejected.update({who: {"by": "referee", "reason": why} for who, why in verdict["rejected"].items()})
    sw.emit(type="referee", ranking=ranking, rejected=rejected)

    # the editor
    by_id = {c["who"]: c for c in proposed}
    fixes = [by_id[w] for w in ranking]                  # as many as the referee keeps, one per critic
    used = {e for f in fixes for e in f["evidence"]}
    facts = [f"The Short is {dur:.0f} seconds long."] + facts + [evidence[k] for k in ("opening", "middle", "ending")] + \
            [f"{v.split(':', 1)[0]} ({clock(d['t_s'])}): {d['reason']}" for d, v in ((d, evidence[f"drop_{i}"]) for i, d in enumerate(result["drop_moments"], 1))] + \
            [v for k, v in evidence.items() if k.startswith("trend_") and k in used] + \
            [f"{c['name']} critic: {filled(c, viewers)['says']}" for c in seen.values()]
    message = sw.ask("editor", A.editor_prompt(dur, facts, fixes), S.Editor, lambda d: S.check_editor(d, fixes, facts, dur))
    if message is None:
        return finish("the editor did not answer")
    review = {"duration_s": round(dur, 1), "models": room_models(result), "viewers": viewers,
              "critics": [{k: c[k] for k in ("who", "name", "at_s", "short", "sees", "says")} | {"fix": None if w in rejected else c["fix"]}
                          for w in A.CRITICS if (c := seen.get(w))]}
    counts = Counter("failed" if a["status"] != "ok" else "ok" for a in sw.log.values())
    hot = [{**t, "used": f"trend_{i}" in used} for i, t in enumerate(trends, 1)]
    return finish(review=review, message=message, rejected=rejected, trends=hot, answered=counts["ok"], failed=counts["failed"])
