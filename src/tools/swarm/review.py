"""The full review of an uploaded draft: today's analysis, then the swarm on top of it. The server's jobs call ``analyze_draft``.

It has the signature and the return value of ``predict_retention.tool.analyze_draft``. What is added is ``result["swarm"]``, and the curve
is redrawn with the simulated viewers (``curve.py``). ``artifacts["film"]`` holds small still frames for the room; they are deleted with
the draft's results. **Once the original analysis has succeeded, nothing that goes wrong here can
fail the review:** the user then gets the original result, with ``result["swarm"] = {"status": "fallback", "reason": ...}``.

Money: the swarm may spend what the draft's budget has left, at most ``engine.MAX_USD``. If the expected cost does not fit it is not started.
One swarm runs at a time in this process, so at most ``engine.WORKERS`` of its calls are in flight.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import json
import logging
import math
import os
import subprocess
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from opentelemetry import trace

from src.evals.hook_test import config as C
from src.evals.hook_test.gemini_client import new_genai_client, nominal_cost
from src.tools.analyze_video.measure import ff_env, ff_input
from src.tools.predict_retention import tool as T
from src.tools.swarm import agents as A, curve, engine as E

log = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)
K_SIMILAR = 5
STEP = "simulated audience"
JUDGING = T.STEPS[2]
SEARCH_STEP = "waiting for the web search"
FALLBACK_ERROR = "the simulated audience could not run"
FILM_FRAMES, FILM_COLS, FILM_PER_S = 120, 10, 6.0
_ONE = threading.Lock()


def make_film(video: Path, dur: float, frames: int = FILM_FRAMES, per_s: float = FILM_PER_S) -> dict | None:
    """At most ``frames`` small frames of the video on one sheet, the last one repeated to its end, or None: the room works without them. The cut is the demo's."""
    per_s = min(per_s, frames / dur)
    rows = max(1, math.ceil(round(dur * per_s, 3) / FILM_COLS))
    try:
        jpg = subprocess.run(["ffmpeg", "-v", "error", *ff_input(video), "-an", "-vf", f"fps={per_s:.6f},crop=iw:iw*268/300,scale=300:268,tpad=stop_mode=clone:stop={FILM_COLS},tile={FILM_COLS}x{rows}",
                              "-frames:v", "1", "-q:v", "8", "-map_metadata", "-1", "-f", "image2", "-c:v", "mjpeg", "-"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60, shell=False, check=True, env=ff_env()).stdout
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("no film for the room: %s", type(e).__name__)
        return None
    return {"cols": FILM_COLS, "rows": rows, "per_second": per_s, "jpg": base64.b64encode(jpg).decode()} if jpg else None


def expected_cost(dur: float, model: str = C.DEFAULT_MODEL, day: str | None = None) -> float:
    """What a swarm on a video this long costs, a little on the high side of the seven real reviews of 2026-12-24."""
    calls = len(A.VIEWERS) + len(A.CRITICS)
    return nominal_cost(model, int(len(A.CRITICS) * E.video_tokens(dur) + calls * (700 + 55 * dur)), 12_000, day)


def topics_of(timeline: list[dict]) -> list[str]:
    from src.tools.audience.brief import search_hints

    return search_hints(timeline)


@contextlib.contextmanager
def key_hidden(secret: str | None):
    """While this runs, the key is replaced in every log record (the same guard the analysis uses)."""
    if not secret:
        yield
        return
    T._install_redaction()
    with T._SECRETS_LOCK:
        T._SECRETS[secret] += 1
    try:
        yield
    finally:
        with T._SECRETS_LOCK:
            T._SECRETS[secret] -= 1
            if T._SECRETS[secret] <= 0:
                del T._SECRETS[secret]


class Tap:
    """Passes the analysis' checkpoint through and tells when the second-by-second description is there."""

    def __init__(self, inner, on_timeline):
        self.inner, self.on_timeline = inner, on_timeline

    def _seen(self, stage: str, rec) -> None:
        if stage == "extract_v3" and rec:
            try:
                self.on_timeline(rec["result"]["timeline"])
            except Exception as e:                       # the search is an extra, never a reason to fail
                log.warning("could not ask for a web search: %s", type(e).__name__)

    def get(self, stage: str):
        rec = self.inner.get(stage) if self.inner is not None else None
        self._seen(stage, rec)
        return rec

    def put(self, stage: str, value) -> None:
        if self.inner is not None:
            self.inner.put(stage, value)
        self._seen(stage, value)


class Material:
    """What the critics watch: a copy of the draft without its metadata, uploaded to Gemini. ``prepare`` starts the upload in the
    background, so it can run while the original analysis is still judging; ``part`` waits for it. Leaving the ``with`` block
    deletes the copy and the upload, whatever happened."""

    def __init__(self, video: Path, make_client):
        self.video, self.make_client, self.client = video, make_client, None
        self._pool, self._job = ThreadPoolExecutor(2, thread_name_prefix="so-material"), None

    def __enter__(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="swarm_")
        self.dir = Path(self._tmp.name)
        return self

    def __exit__(self, *exc) -> None:
        self._pool.shutdown(wait=True)
        try:
            if self.client is not None:
                T.delete_uploads(self.client, self.dir / "uploads.json")
        finally:
            self._tmp.cleanup()

    def background(self, fn, *args) -> Future:
        return self._pool.submit(contextvars.copy_context().run, fn, *args)

    def prepare(self) -> None:
        if self._job is None:
            self._job = self.background(self._upload)

    def _upload(self):
        with tracer.start_as_current_span("swarm upload", record_exception=False):
            self.client = self.make_client()
            self.blind = T.blind_copy(self.video, self.dir)
            return E.video_part(self.client, self.blind, self.dir / "uploads.json")

    def part(self):
        self.prepare()
        return self._job.result()


def add_swarm(result: dict, artifacts: dict, similar: list[dict], *, client, video_part, state=None, on_cost=None, on_step=None, checkpoint=None,
              max_usd: float = E.MAX_USD, **kw) -> dict:
    """Run the swarm and return a new result with ``swarm`` in it. ``state`` (the library) None leaves the curve as it is."""
    lock, answered, crowd = threading.Lock(), [0], {}

    def on_event(event: dict) -> None:
        if event["type"] not in ("viewers", "critic"):
            return
        with lock:
            answered[0] += 1
            n = answered[0]
            if event["type"] == "viewers":
                crowd[event["who"]] = event["viewers"]
        if on_step:
            on_step(f"{STEP}: {n} of {len(A.VIEWERS) + len(A.CRITICS)} answered")

    out = E.run_swarm(result, artifacts, similar, client=client, video_part=video_part, on_event=on_event, on_cost=on_cost, checkpoint=checkpoint,
                      max_usd=max_usd, **kw)
    if out["status"] != "ok":
        return {**result, "swarm": {"status": "fallback", "reason": out["reason"]}}
    result, moved = dict(result), False
    if state is not None:
        try:
            result["curve"] = curve.redraw(result, artifacts, [v["left_s"] for k in A.VIEWERS if k in crowd for v in crowd[k]], state)
            moved = True
        except Exception as e:
            log.warning("the curve stays as it was: %s", type(e).__name__)
    review = {**out["review"], "models": E.room_models(result)}
    swarm = {"status": "ok", "review": review, "trends": out["trends"], "message": out["message"], "rejected": out["rejected"], "model": out["model"],
             "answered": out["answered"], "failed": out["failed"], "curve_redrawn": moved}
    return {**result, "swarm": json.loads(json.dumps(swarm, allow_nan=False))}


def _swarm(material: Material, done: T.DraftAnalysis, on_cost, on_step, checkpoint, budget_usd: float, trends=None) -> tuple[dict, dict | None]:
    """(the result with the swarm in it, the film)"""
    from src.tools.audience import brief

    dur = float(done.artifacts["duration_s"])
    limit = min(E.MAX_USD, budget_usd)
    if expected_cost(dur) > limit:
        return {**done.result, "swarm": {"status": "fallback", "reason": "the limit per draft leaves no room for it"}}, None
    material.prepare()
    similar = brief.similar_for_draft(done.artifacts, K_SIMILAR)
    if trends is not None and on_step:
        on_step(SEARCH_STEP)
    with tracer.start_as_current_span("wait for the web search"):
        hot = trends.wait() if trends is not None else []
    with _ONE:
        if on_step:
            on_step(STEP)
        part = material.part()
        film = material.background(make_film, material.blind, dur)
        with tracer.start_as_current_span("swarm", record_exception=False):
            result = add_swarm(done.result, done.artifacts, similar, client=material.client, video_part=part, state=T.state(), on_cost=on_cost,
                               on_step=on_step, checkpoint=checkpoint, max_usd=limit, trends=hot)
        return result, film.result() if result["swarm"]["status"] == "ok" else None


def analyze_draft(video_path: str | Path, api_key: str | None = None, on_cost=None, on_step=None, *, client=None, checkpoint=None,
                  budget_usd: float = math.inf, trends=None) -> T.DraftAnalysis:
    """The original analysis plus the swarm. ``budget_usd`` is what the whole draft may cost, earlier attempts included.
    ``trends`` (``ask(topics)``, ``wait()``) is the web search the assistant does for this draft while the analysis runs."""
    lock, spent = threading.Lock(), [0.0]

    def paid(usd: float) -> None:
        with lock:
            spent[0] += float(usd)
        if on_cost:
            on_cost(usd)

    secret = None if client is not None else api_key if api_key is not None else os.environ.get("GEMINI_API_KEY_PAID")
    with key_hidden(secret if secret and secret.strip() else None), \
            Material(Path(video_path), lambda: client or new_genai_client(secret)) as material:

        def step(name: str) -> None:
            if name == JUDGING:                          # the analysis has its own uploads behind it, so the line is free
                material.prepare()
            if on_step:
                on_step(name)

        done = T.analyze_draft(video_path, api_key=api_key, on_cost=paid, on_step=step, client=client,
                               checkpoint=Tap(checkpoint, lambda timeline: trends.ask(topics_of(timeline))) if trends is not None else checkpoint)
        before = float(getattr(checkpoint, "already_spent", 0.0) or 0.0)
        film = None
        try:
            result, film = _swarm(material, done, paid, on_step, checkpoint, budget_usd - before - spent[0], trends)
        except Exception as e:                           # only the class: the text can hold a path or a key
            log.warning("swarm failed, the original review is kept: %s", type(e).__name__)
            result = {**done.result, "swarm": {"status": "fallback", "reason": FALLBACK_ERROR}}
    total = max(spent[0], float(done.cost_usd))
    return T.DraftAnalysis(result={**result, "cost_usd": round(total, 4)}, artifacts={**done.artifacts, **({"film": film} if film else {})}, cost_usd=total)
