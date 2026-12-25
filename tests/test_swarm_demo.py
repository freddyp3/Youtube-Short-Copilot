"""The hard-coded swarm demo: complete, consistent, and unable to call anything."""

import json
import re

from starlette.applications import Starlette
from starlette.testclient import TestClient

from src.server.app import SECURITY_HEADERS
from src.server.pages import demo_route
from src.server.swarm_demo import ASSETS, SCRIPT, demo_page

REVIEW = json.loads((ASSETS / "swarm_demo.json").read_text())
CAST = dict(re.findall(r"(\w+):\['([^']+)','\w+',[01],\d+\]", (ASSETS / "swarm_bots.js").read_text()))


def test_viewers_are_three_of_each_and_leave_inside_the_video():
    viewers, end = REVIEW["viewers"], REVIEW["duration_s"]
    who = [v["who"] for v in viewers]
    assert len(viewers) == 21 and {who.count(w) for w in who} == {3} and set(who) <= CAST.keys()
    for v in viewers:
        assert (v["left_s"] is None) == (v["why"] is None)
        assert v["left_s"] is None or 0 < v["left_s"] < end
        if v["comment"]:
            assert 0 < v["comment"]["at_s"] < (v["left_s"] or end), "nobody comments after swiping away"


def test_comments_never_explain_the_swipe():
    text = " ".join(v["comment"]["text"] for v in REVIEW["viewers"] if v["comment"]).lower()
    assert not re.search(r"swip|scroll|skip|boring|leaving|bye|too long|too slow", text)


def test_critics_carry_the_saved_predictions():
    critics = {c["who"]: c for c in REVIEW["critics"]}
    assert critics.keys() == {"hook", "pacing", "ending", "sound", "community"} and critics.keys() <= CAST.keys()
    assert all(c["sees"] and c["says"] for c in critics.values())
    assert all(len(c["short"].split()) <= 6 for c in critics.values()), "the preview is read at a glance"
    m = REVIEW["models"]
    assert f"{100 - m['percentile']['early']}%" in critics["hook"]["says"]
    assert f"{m['percentile']['late']}%" in critics["ending"]["says"]
    assert critics["pacing"]["at_s"] in m["drops"] and critics["ending"]["at_s"] in m["drops"]
    assert "{near}" in critics["pacing"]["says"], "the count is computed on the page"


def test_each_part_of_the_room_has_one_plain_title():
    room = (ASSETS / "swarm_room.html").read_text()
    assert re.findall(r"<h2>(.*?)</h2>", room) == ["Simulated Audience", "Specialized Critics"]


def test_the_numbers_in_claudes_review_match_the_data():
    left = [v["left_s"] for v in REVIEW["viewers"] if v["left_s"] is not None]
    text, p = json.dumps(REVIEW["message"], ensure_ascii=False), REVIEW["models"]["percentile"]
    assert f"{sum(5 <= s < 6 or 9 <= s < 10 for s in left)} of 21 simulated viewers left around 0:05 and 0:09" in text
    assert f"beat {p['mid']}% and {p['late']}% of your Shorts" in text


def test_the_demo_says_it_is_one_and_changes_no_leaving_time_or_prediction():
    page, _ = demo_page()
    assert REVIEW["tag"] == "Demo, based on a real review" and REVIEW["tag"] in page and "edited by hand" in REVIEW["note"]
    text = json.dumps(REVIEW, ensure_ascii=False)
    assert "Buzz" in text and not re.search(r"gene |Gene|Carl|Bull", text)
    left = sorted(v["left_s"] for v in REVIEW["viewers"] if v["left_s"] is not None)
    assert left == [1.2, 1.6, 2.0, 2.1, 2.5, 5.2, 5.4, 5.5, 5.8, 9.2, 9.2, 9.5, 9.8, 12.5, 19.2], "as the real run gave them"
    assert REVIEW["models"]["percentile"] == {"early": 40, "mid": 67, "late": 73} and REVIEW["models"]["drops"] == [19.0, 5.5]


def test_the_demo_starts_lively_and_its_opening_stays_untouched():
    said = sorted(v["comment"]["at_s"] for v in REVIEW["viewers"] if v["comment"])
    assert sum(s < 3 for s in said) >= 4 and said[0] < 1 and max(b - a for a, b in zip(said, said[1:])) < 4
    assert [f["critic"] for f in REVIEW["message"]["fixes"]] == ["pacing", "ending", "community"]
    assert next(c for c in REVIEW["critics"] if c["who"] == "hook")["fix"] is None
    assert REVIEW["film"]["per_second"] == 8


def test_the_data_page_shows_agents_and_predictions_on_one_time_line():
    report = (ASSETS / "swarm_report.html").read_text()
    assert "<h2>The Full Data</h2>" in report and "mascot(v.who)" in report and "No comment" not in report


def test_the_times_in_claudes_review_can_be_clicked():
    page, _ = demo_page()
    times = [float(t) for t in re.findall(r'<button type="button" data-at="([\d.]+)">', page)]
    assert len(times) >= 6 and all(0 <= t <= REVIEW["duration_s"] for t in times)


def test_words_of_a_review_cannot_become_code():
    from src.server.swarm_demo import page_for

    bad = "<script>alert(1)</script> @@film@@ </script> at 0:12"
    data = {**REVIEW, "message": {"title": bad, "intro": bad, "keep": bad, "close": bad, "fixes": [{"critic": "hook", "at_s": None, "title": bad, "why": bad, "do": bad}]},
            "critics": [{**REVIEW["critics"][0], "says": bad}]}
    page, _ = page_for(data)
    assert "<script>alert" not in page and len(SCRIPT.findall(page)) == 3 and page.count("@@film@@") == 8
    assert page.count('data-at="12"') == 5


def test_community_critic_starts_conversations():
    """People asking for the song are comments too, so answering them up front is not a fix."""
    c = next(c for c in REVIEW["critics"] if c["who"] == "community")
    assert "?" in c["fix"] and "song" not in (c["says"] + c["fix"]).lower()


def test_film_sheet_covers_the_whole_video():
    film = REVIEW["film"]
    assert film["cols"] * film["rows"] >= REVIEW["duration_s"] * film["per_second"]


def test_demo_page_runs_only_its_own_scripts_and_reaches_no_network():
    r = TestClient(Starlette(routes=[demo_route(SECURITY_HEADERS)])).get("/demo")
    csp = r.headers["content-security-policy"]
    assert r.status_code == 200 and "Demo, based on a real review" in r.text and "@@" not in r.text
    assert "default-src 'none'" in csp and "connect-src" not in csp and csp.count("'sha256-") == 3
    assert "img-src 'self' data:" in csp and "script-src 'unsafe-inline'" not in csp
    code = " ".join(SCRIPT.findall(demo_page()[0]))
    assert not re.search(r"fetch\(|XMLHttpRequest|WebSocket|EventSource|import\(", code)


def test_only_the_demo_page_may_show_inline_images():
    from src.server import config
    from src.server.pages import routes

    client = TestClient(Starlette(routes=routes("https://example.test", config, "", SECURITY_HEADERS, None)))
    assert "data:" not in client.get("/docs").headers["content-security-policy"]


def test_the_review_is_there_before_the_video_ends():
    page, _ = demo_page()
    assert '<div id="said">' in page and page.index("What I would keep") < page.index("The Full Data") and "onDone:" not in page


def test_the_room_waits_only_inside_the_landing_page():
    page, _ = demo_page()
    assert 'wait: location.search === "?embed"' in page and "run=!opt.wait" in page and "play(){" in page
