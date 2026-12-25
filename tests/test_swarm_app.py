"""The review as pages inside Claude's chat: what the server hands out, through the front as well. No network, no cost."""

import base64
import json
import math
import subprocess

import pytest

from src.server import app as A, swarm_app as W, tools
from src.tools.swarm import review as R
from test_server_app import ACCEPT, Env, client_of
from test_server_front import SECRET, Wire
from test_server_oauth import FakeGoogle, bearer, sign_in
from src.server import front


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    out = tmp_path_factory.mktemp("clip") / "a.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=360x640:r=10:d=9", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def finished(env, clip, token_id, film=True):
    """A finished fake review of ``token_id`` in the store of ``env``."""
    done = A.fake_analyze(clip, delay_s=0.0)
    if not film:
        done.artifacts.pop("film")
    d = env.state.store.create_draft(token_id)
    env.state.store.claim_upload(d.upload_id)
    env.state.store.start_processing(d.id, "server")
    env.state.store.finish(d.id, done.result, done.artifacts, 0.02)
    return d.id, done


def raw(env, c, tool, headers=None, **arguments):
    return env.rpc(c, "tools/call", {"name": tool, "arguments": arguments}, **({"headers": headers} if headers else {})).json()["result"]


def film_of(env, c, draft_id, parts, **kw):
    return base64.b64decode("".join(json.loads(raw(env, c, "get_room_data", draft_id=draft_id, part=i, **kw)["content"][0]["text"])["data"] for i in range(1, parts + 1)))


def test_the_two_screen_tools_point_at_pages_that_can_be_read(tmp_path):
    env = Env(tmp_path)
    with client_of(env) as c:
        by_name = {t["name"]: t for t in env.rpc(c, "tools/list").json()["result"]["tools"]}
        assert by_name["get_room_data"]["_meta"] == {"ui": {"visibility": ["app"]}}
        assert {n for n, t in by_name.items() if "resourceUri" in t.get("_meta", {}).get("ui", {})} == set(A.SCREEN_TOOLS)
        listed = {r["uri"] for r in env.rpc(c, "resources/list").json()["result"]["resources"]}
        for name, start in (("get_swarm_review", "swarmRoom(box"), ("show_full_data", "swarmReport(box")):
            uri = by_name[name]["_meta"]["ui"]["resourceUri"]
            (page,) = env.rpc(c, "resources/read", {"uri": uri}).json()["result"]["contents"]
            assert uri in listed and page["mimeType"] == "text/html;profile=mcp-app" and page["text"].startswith("<!doctype html>")
            assert start in page["text"] and "@@" not in page["text"] and page["_meta"]["ui"]["prefersBorder"] is False
            old = env.rpc(c, "resources/read", {"uri": uri.replace(uri.split("/")[3], "0123abcd")}).json()
            assert old["result"]["contents"][0]["text"] == page["text"], "an old chat still opens"
        assert "error" in env.rpc(c, "resources/read", {"uri": "ui://short-copilot/../secrets"}).json()
        assert env.rpc(c, "resources/read", {"uri": uri}, headers=ACCEPT).status_code == 401


def test_the_pages_reach_no_network_and_hold_no_review():
    for kind in W.KINDS:
        page = W.page(kind).replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in page and "https://" not in page and "fetch(" not in page and "innerHTML" not in page and len(page) < 100_000


def test_the_room_gets_the_review_and_the_film_in_parts_and_the_model_does_not(tmp_path, clip, monkeypatch):
    monkeypatch.setattr(tools, "FILM_PART_CHARS", 20_000)
    env = Env(tmp_path)
    with client_of(env) as c:
        i, done = finished(env, clip, env.token_id)
        got = raw(env, c, "get_swarm_review", draft_id=i)
        room, text = got["structuredContent"]["room"], got["content"][0]["text"]
        assert len(room["viewers"]) == 21 and len(room["critics"]) == 5 and len(room["models"]["curve"]) == 100
        assert room["film"]["parts"] == math.ceil(len(done.artifacts["film"]["jpg"]) / 20_000) > 1
        assert done.artifacts["film"]["jpg"][:200] not in json.dumps(got)
        assert film_of(env, c, i, room["film"]["parts"]).startswith(b"\xff\xd8")
        past = json.loads(raw(env, c, "get_room_data", draft_id=i, part=room["film"]["parts"] + 1)["content"][0]["text"])
        assert past["status"] == "not_available"
        assert json.loads(raw(env, c, "get_room_data", draft_id=i)["content"][0]["text"])["room"] == room, "the way in when a host drops the data"
        body = json.loads(text)
        assert body["draft_id"] == i and "show_full_data" in body["how_to_answer"] and len(text) < 12_000
        last = raw(env, c, "show_full_data", draft_id=i)
        told = json.loads(last["content"][0]["text"])
        assert last["structuredContent"]["room"] == room and len(last["content"][0]["text"]) < 6_000
        assert told["review"] == body["review"] and told["how_to_answer"] == body["how_to_answer"], "the review is the last thing it reads and writes"
        # no other tool carries the film to the model
        for tool in ("get_retention", "get_similar_shorts", "get_audience_brief", "get_draft_status"):
            assert done.artifacts["film"]["jpg"][:200] not in json.dumps(raw(env, c, tool, draft_id=i))


def test_nobody_else_gets_the_review_or_the_film(tmp_path, clip):
    env = Env(tmp_path)
    _, other = env.state.tokens.create_token("other")
    with client_of(env) as c:
        i, _ = finished(env, clip, env.token_id)
        for tool, more in (("get_swarm_review", {}), ("show_full_data", {}), ("get_room_data", {}), ("get_room_data", {"part": 1})):
            got = raw(env, c, tool, headers=env.auth(other), draft_id=i, **more)
            assert json.loads(got["content"][0]["text"])["status"] == "not_found" and "structuredContent" not in got


def test_without_a_film_the_room_still_opens(tmp_path, clip):
    env = Env(tmp_path)
    with client_of(env) as c:
        i, _ = finished(env, clip, env.token_id, film=False)
        assert raw(env, c, "get_swarm_review", draft_id=i)["structuredContent"]["room"]["film"] is None


def test_the_front_passes_the_room_and_its_film_on_and_serves_the_pages_itself(tmp_path, clip):
    wire = Wire()
    home = Env(tmp_path / "home", proxy_secret=SECRET)
    fr = Env(tmp_path / "front", google=FakeGoogle(), auto_approve=("owner@example.com",), upstream=front.Upstream("https://home.example", SECRET, post=wire.post))
    with client_of(home) as hc, client_of(fr) as fc:
        wire.home = hc
        h = bearer(sign_in(fc, "g-owner")["access_token"])
        i, _ = finished(home, clip, fr.state.users.all()[0].id)
        room = raw(fr, fc, "get_swarm_review", headers=h, draft_id=i)["structuredContent"]["room"]
        assert len(room["viewers"]) == 21 and film_of(fr, fc, i, room["film"]["parts"], headers=h).startswith(b"\xff\xd8")
        wire.online = False
        assert fr.rpc(fc, "resources/read", {"uri": W.uri("room")}, headers=h).json()["result"]["contents"][0]["text"] == W.page("room")
        off = raw(fr, fc, "get_swarm_review", headers=h, draft_id=i)
        assert json.loads(off["content"][0]["text"])["status"] == "offline" and "structuredContent" not in off


def test_the_film_covers_the_video_stays_small_and_goes_with_the_draft(tmp_path, clip):
    film = R.make_film(clip, 9.0)
    assert (film["cols"], film["rows"], film["per_second"]) == (10, 6, 6.0)
    film = R.make_film(clip, 9.0, per_s=2.0)
    for dur in (8, 20, 44.13, 60):
        per_s = min(R.FILM_PER_S, R.FILM_FRAMES / dur)
        assert math.ceil(dur * per_s - 1e-6) <= R.FILM_FRAMES
    # 9 s give 18 frames on a sheet of 20: the last picture is repeated, so the end of a video never shows black
    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(base64.b64decode(film["jpg"]))
    level = lambda x: subprocess.run(["ffmpeg", "-v", "error", "-i", str(sheet), "-vf", f"crop=300:268:{x}:268,scale=1:1,format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout[0]  # noqa: E731
    assert abs(level(9 * 300) - level(7 * 300)) < 12 and level(9 * 300) > 40
    (tmp_path / "bad.mp4").write_bytes(b"no video")
    assert R.make_film(tmp_path / "bad.mp4", 9.0) is None
    env = Env(tmp_path / "env")
    i, _ = finished(env, clip, env.token_id)
    env.t += env.cfg.RESULT_TTL_S + 1
    A.purge(env.state)
    assert env.state.store.get_draft(i, env.token_id) is None


def test_users_are_told_that_pictures_are_kept(tmp_path):
    from src.server import pages
    from src.server.config import Config
    cfg = Config(PUBLIC_BASE_URL="https://x.example")
    assert "still pictures" in pages.privacy_body("a@b.c", cfg)
    env = Env(tmp_path)
    with client_of(env) as c:
        start = env.call(c, "start_draft")
        assert "still pictures" in start["message"]
        assert "Small still pictures stay with the review for 7 days" in c.get(start["upload_url"].split("example", 1)[-1].split(".com", 1)[-1], params={"pay": "free"}).text


def test_the_short_answer_is_asked_for_and_the_long_one_is_only_the_fallback():
    text = " ".join(A.INSTRUCTIONS.split())
    assert "The review is always your last message: never end without it." in text and "web_search_wanted" in text and "add_trends" in text
    assert "Only if there is no swarm review, go on with steps 5 to 7" in text and "when there is no swarm review" in text
    for part in ("title as a heading", "Do this:", "What I would keep", "add no fixes, numbers or claims", "under 300 words", "Hot right now", "never invent a trend"):
        assert part in tools.HOW_TO_ANSWER
