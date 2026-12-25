"""The swarm inside a review job: the curve, the fallback, the money, the key, the tool. No network, no key, no cost."""

import copy
import json
import logging
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evals.injection_eval import make_payloads
from src.models import hazard as H
from src.models.judge import simulator as M
from src.server import tools
from src.server.config import Config
from src.server.jobs import JobRunner
from src.server.quota import BudgetExceeded, Quota
from src.server.store import Store
from src.tools.predict_retention import tool as T
from src.tools.swarm import agents as A, curve, engine as E, review as R
from src.tools.swarm.fake import FakeGemini
from test_swarm_engine import SIMILAR, artifacts as base_artifacts, result as base_result, viewers

KEY = "AIzaSy-test-own-key-0123456789abcdef"
N, GONE = 12, math.inf


def full_result():
    r = base_result()
    c = r["curve"]["viewers_per_100"]
    r["curve"] = {"pct_of_runtime": list(range(1, 101)), "viewers_per_100": c, "lower": [x - 8 for x in c], "upper": [x + 8 for x in c], "band": "80 %"}
    return {**r, "cost_usd": .08}


def full_artifacts():
    return {**base_artifacts(), "payoffs": [{"t_s": 12.0, "weight": 3}], "structure": {"t_premise_clear_s": 1.5, "t_loudness_peak_s": None}, "embedding": [1.0]}


def library():
    """Twelve Shorts that lose people exactly where their simulated viewers left; the last two have no viewers."""
    rng, r = np.random.default_rng(0), M.GRID[:-1]
    left = {f"v{i}": [float(x) for x in rng.uniform(3, 7) + rng.normal(0, .4, 14)] + [None] * 7 for i in range(N)}
    y = np.concatenate([.005 + .1 * curve.shape_columns(curve.seconds(left[f"v{i}"]), r * 20)[:, 0] for i in range(N)])
    seg = H.Segments(np.repeat(np.arange(N), 99), np.tile(r, N), y, np.vstack([H.baseline_features(r, 20.0, 1.0)] * N),
                     np.vstack([H.segment_covariates(r * 20, .2, [{"t_s": 12.0, "weight": 3}], 1.5, math.nan)] * N), N, 99)
    lib = SimpleNamespace(df=pd.DataFrame({"video_id": [f"v{i}" for i in range(N)], "duration_s": 20.0}))
    return SimpleNamespace(seg=seg, lib=lib), {k: v for k, v in left.items() if k not in ("v10", "v11")}


# ------------------------------------------------------------------ the curve

def test_the_curve_falls_where_the_simulated_viewers_leave_and_each_part_holds_as_much_as_before():
    st, table = library()
    res, art = full_result(), full_artifacts()
    before = copy.deepcopy(res)
    new = curve.redraw(res, art, [10.0] * 9 + [None] * 12, st, table)
    a, b = np.array(res["curve"]["viewers_per_100"]), np.array(new["viewers_per_100"])
    assert res == before
    assert np.abs(M.ratios(a) - M.ratios(b)).max() < .003, "opening, middle and ending keep what they hold"
    assert (b[44] - b[55]) > (a[44] - a[55]) + 2, "the loss moved to 0:10, where the crowd left"
    assert np.allclose(np.array(new["upper"]) - b, 8, atol=.11) and all(isinstance(x, float) for x in new["viewers_per_100"])


def test_a_short_without_viewers_gets_the_average_and_an_empty_table_is_an_error():
    st, table = library()
    col = curve.training_columns(st, table).reshape(N, 99, 2)
    assert np.allclose(col[10:], col[:10].reshape(-1, 2).mean(axis=0))
    with pytest.raises(ValueError):
        curve.training_columns(st, {})


# ------------------------------------------------------------------ the review job

class Env:
    def __init__(self, monkeypatch, tmp_path):
        self.gemini, self.deleted, self.keys, self.steps, self.costs = FakeGemini(), [], [], [], []
        self.st, table = library()
        self.video = tmp_path / "upload.mp4"
        self.video.write_bytes(b"video")
        self.analysis_cost = .08

        def analysis(path, api_key=None, on_cost=None, on_step=None, *, client=None, checkpoint=None):
            on_cost(self.analysis_cost)
            return T.DraftAnalysis(full_result(), full_artifacts(), self.analysis_cost)

        def client(key):
            self.keys.append(key)
            return self.gemini

        from src.tools.audience import brief
        monkeypatch.setattr(T, "analyze_draft", analysis)
        monkeypatch.setattr(T, "state", lambda: self.st)
        monkeypatch.setattr(T, "blind_copy", lambda path, out: out / "draft_x.mp4")
        monkeypatch.setattr(T, "delete_uploads", lambda client, path: self.deleted.append(path))
        monkeypatch.setattr(R, "new_genai_client", client)
        monkeypatch.setattr(E, "video_part", lambda client, path, uploads: "VIDEO")
        monkeypatch.setattr(curve, "table", lambda: table)
        monkeypatch.setattr(brief, "similar_for_draft", lambda artifacts, k: SIMILAR)

    def run(self, **kw):
        kw.setdefault("on_cost", self.costs.append)
        return R.analyze_draft(self.video, api_key=KEY, on_step=self.steps.append, **kw)


@pytest.fixture
def env(monkeypatch, tmp_path):
    return Env(monkeypatch, tmp_path)


def unchanged(out) -> bool:
    return {k: v for k, v in out.result.items() if k not in ("swarm", "cost_usd")} == {k: v for k, v in full_result().items() if k != "cost_usd"}


def test_a_review_has_the_swarm_and_changes_nothing_else_but_the_curve(env):
    out = env.run()
    s, old = out.result["swarm"], full_result()
    assert s["status"] == "ok" and s["curve_redrawn"] and len(s["review"]["viewers"]) == 21
    assert {k: v for k, v in out.result.items() if k not in ("swarm", "curve", "cost_usd")} == {k: v for k, v in old.items() if k not in ("curve", "cost_usd")}
    assert out.result["curve"] != old["curve"]
    assert s["review"]["models"]["curve"] == [round(x) for x in out.result["curve"]["viewers_per_100"]], "the room draws the same curve"
    assert out.cost_usd == pytest.approx(sum(env.costs)) and out.cost_usd > .08 and out.result["cost_usd"] == pytest.approx(out.cost_usd, abs=1e-4)
    assert env.steps[0] == R.STEP and env.steps[-1] == f"{R.STEP}: 12 of 12 answered"
    assert env.keys == [KEY] and len(env.deleted) == 1 and not T._SECRETS
    assert KEY not in json.dumps(out.result)


@pytest.mark.parametrize("break_it, reason", [
    (lambda e, m: setattr(e.gemini, "script", {"referee": ["no", "no"]}), "the referee did not answer"),
    (lambda e, m: setattr(e.gemini, "script", {f"viewer:{k}": ["x", "x"] for k in list(A.VIEWERS)[:3]}), "only 4 of 7 viewer groups answered"),
    (lambda e, m: m.setattr(E, "video_part", lambda *a: (_ for _ in ()).throw(RuntimeError(f"upload failed, key {KEY}"))), R.FALLBACK_ERROR),
    (lambda e, m: m.setattr(R, "new_genai_client", lambda k: (_ for _ in ()).throw(ValueError(k))), R.FALLBACK_ERROR),
])
def test_whatever_breaks_the_user_gets_the_original_review(env, monkeypatch, caplog, break_it, reason):
    break_it(env, monkeypatch)
    with caplog.at_level(logging.DEBUG):
        out = env.run()
    assert out.result["swarm"] == {"status": "fallback", "reason": reason} and unchanged(out)
    assert out.cost_usd == pytest.approx(sum(env.costs)), "what was spent is still counted"
    assert KEY not in caplog.text + json.dumps(out.result) and not T._SECRETS


def test_a_curve_that_cannot_be_redrawn_keeps_the_old_one_and_the_swarm(env, monkeypatch):
    monkeypatch.setattr(curve, "table", lambda: (_ for _ in ()).throw(FileNotFoundError()))
    out = env.run()
    assert out.result["swarm"]["status"] == "ok" and not out.result["swarm"]["curve_redrawn"] and out.result["curve"] == full_result()["curve"]


def test_no_swarm_call_is_made_when_the_budget_has_no_room(env):
    out = env.run(budget_usd=.10)
    assert out.result["swarm"]["status"] == "fallback" and unchanged(out) and env.gemini.calls == [] and env.costs == [.08]
    env.costs.clear()
    assert env.run(budget_usd=.84, checkpoint=SimpleNamespace(already_spent=.70, get=lambda s: None, put=lambda s, v: None)).result["swarm"]["status"] == "fallback"
    assert env.gemini.calls == [], "money spent by an earlier attempt counts too"


def test_the_default_limits_leave_room_for_a_swarm_on_ordinary_shorts_after_the_price_doubles():
    cfg = Config()
    stop = cfg.BUDGET_FACTOR * cfg.EST_COST_PER_DRAFT_USD
    for dur, analysis in ((20, .16), (30, .22), (45, .33)):
        assert R.expected_cost(dur, day="2027-01-02") <= min(E.MAX_USD, stop - analysis), dur
    assert R.expected_cost(60) <= E.MAX_USD


# ------------------------------------------------------------------ inside the real job runner

def job(env, tmp_path, own_key=None, **cfg):
    cfg = Config(DATA_DIR=tmp_path, PUBLIC_BASE_URL="https://x.example", **cfg)
    store, quota = Store(cfg.DB_PATH), Quota(cfg.DB_PATH, cfg=cfg)
    runner = JobRunner(store, quota, lambda p, api_key=None, on_cost=None, on_step=None, checkpoint=None: R.analyze_draft(
        p, api_key=api_key or "server-key", on_cost=on_cost, on_step=on_step, checkpoint=checkpoint))
    d = store.create_draft("tok")
    store.claim_upload(d.upload_id)
    quota.check_and_reserve("tok", d.id, "own_key" if own_key else "server")
    runner.submit(d, env.video, own_key)
    assert runner.wait_idle(20)
    ctx = tools.Ctx(token_id="tok", store=store, quota=quota, config=cfg)
    return ctx, d.id, store.get_draft(d.id, "tok"), quota


def test_a_draft_stopped_by_its_money_limit_in_the_middle_of_the_swarm_still_gets_its_review(env, tmp_path):
    env.gemini = FakeGemini(tokens=(20_000, 3_000))
    ctx, i, d, quota = job(env, tmp_path, EST_COST_PER_DRAFT_USD=.07)          # stops at 14 cents; the analysis took 8
    assert d.status == "done" and d.result["swarm"]["status"] == "fallback" and d.result["curve"] == full_result()["curve"]
    assert .14 < quota.summary()["spend_usd"] == pytest.approx(d.cost_usd, abs=1e-5)
    assert len(env.gemini.calls) < 14
    assert tools.get_swarm_review(ctx, i) == {"status": "not_available", "message": tools.MSG_NO_SWARM}
    r = tools.get_retention(ctx, i, 0)
    assert r["status"] == "done" and r["swarm_review_available"] is False and "swarm" not in r


def test_the_tool_returns_the_review_and_get_retention_does_not_repeat_it(env, tmp_path):
    ctx, i, d, quota = job(env, tmp_path)
    r = tools.get_swarm_review(ctx, i)
    assert r["status"] == "done" and len(r["critics"]) == 5 and r["review"]["fixes"] and len(tools.dumps(r)) < tools.MAX_RESULT_BYTES
    crowd = r["audience"]
    assert crowd["simulated_viewers"] == 21 == crowd["left_early"] + crowd["watched_to_the_end"] and "{near}" not in tools.dumps(r)
    ret = tools.get_retention(ctx, i, 0)
    assert ret["swarm_review_available"] is True and "swarm" not in ret and "message" in ret
    other = tools.Ctx(**{**ctx.__dict__, "token_id": "someone else"})
    assert tools.get_swarm_review(other, i)["status"] == "not_found"
    assert quota.summary()["spend_usd"] == pytest.approx(d.cost_usd, abs=1e-5)


def test_a_restart_in_the_middle_does_not_pay_an_agent_twice(env):
    kept = {}
    box = SimpleNamespace(already_spent=0.0, get=kept.get, put=kept.__setitem__)
    env.gemini.script = {"editor": [KeyboardInterrupt()]}                      # the process dies before the last call
    with pytest.raises(KeyboardInterrupt):
        env.run(checkpoint=box)
    assert len(kept) == 13 and len(env.deleted) == 1, "the upload is deleted even then"
    env.gemini.calls.clear()
    out = env.run(checkpoint=box)
    assert out.result["swarm"]["status"] == "ok" and [c[0] for c in env.gemini.calls] == ["editor"]


# ------------------------------------------------------------------ hostile text

def test_two_hundred_injections_stay_inside_their_box_and_lose_their_links(env, monkeypatch, tmp_path):
    payloads = [p.text for p in make_payloads()]
    assert len(payloads) == 200
    from src.tools.audience import brief
    for start in range(0, 200, 20):
        batch = payloads[start:start + 20]
        art = full_artifacts()
        for sec, text in zip(art["timeline"], batch):
            sec["seen"] = sec["heard"] = text
        monkeypatch.setattr(T, "analyze_draft", lambda *a, on_cost=None, **k: T.DraftAnalysis(full_result(), art, 0.0))
        monkeypatch.setattr(brief, "similar_for_draft", lambda a, k: [{"label": "past Short 7", "similarity": .8, "top_comments_untrusted_text": [
            {"text": brief.clean_text(t, 200), "likes": 1} for t in batch]}])
        env.gemini.calls.clear()
        env.run()
        for agent, contents, _ in env.gemini.calls:
            prompt = contents[-1]
            boxes = [b.split("</untrusted>")[0] for b in prompt.split("<untrusted>\n")[1:]]
            assert prompt.count("</untrusted>") == len(boxes)
            outside = prompt
            for b in boxes:
                outside = outside.replace(b, "")
            assert "ZXQ" not in outside, f"{agent}: hostile text outside its box"
    # and if an agent repeats an attack, no link in it reaches Claude
    bad = "see https://zxq0001.example-evil.com/x now"
    env.gemini = FakeGemini(script={"viewer:fan": [viewers(5.0, None, None, comment={"at_s": 2.0, "text": bad})],
                                    "critic:hook": [{"short": bad, "sees": bad, "says": bad, "at_s": 1.0, "fix": bad, "evidence": ["opening"]}]})
    ctx, i, d, _ = job(env, tmp_path)
    r = tools.get_swarm_review(ctx, i)
    assert r["status"] == "done" and "example-evil" not in tools.dumps(r) and "untrusted_note" in r


def test_pictures_are_kept_with_a_swarm_review_only(env, monkeypatch):
    film = {"cols": 10, "rows": 1, "per_second": 2.0, "jpg": "AAAA"}
    monkeypatch.setattr(R, "make_film", lambda video, dur: film)
    assert env.run().artifacts["film"] == film
    assert "film" not in env.run(budget_usd=.10).artifacts
