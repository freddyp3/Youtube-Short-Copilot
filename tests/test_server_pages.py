"""Public /docs and /privacy pages (pages.py)."""

import re
from test_server_app import BASE, Env, client_of


def test_pages_are_public_and_linked_from_home(tmp_path):
    with client_of(Env(tmp_path)) as c:
        home = c.get("/")
        copy_js = c.get("/copy.js")
        assert 'href="/docs"' in home.text and 'href="/privacy"' in home.text
        docs, privacy = c.get("/docs"), c.get("/privacy")
        for path, kind in (("/room.jpg", "image/jpeg"), ("/architecture.png", "image/png"), ("/clip.jpg", "image/jpeg")):
            assert c.get(path).status_code == 200 and c.get(path).headers["content-type"] == kind
    assert home.status_code == copy_js.status_code == docs.status_code == privacy.status_code == 200
    assert f"{BASE}/mcp" in home.text and "01 Connect" in home.text and "RESULTS.md" not in home.text
    assert "Check your Short before you post" in home.text and home.text.index('/mcp"') < home.text.index("Setup guide") < home.text.index("See what a review looks like") < home.text.index("Is my Short ready") < home.text.index("send in a swarm") < home.text.index('data-src="/demo?embed"')
    text = re.sub(r"<svg.*?</svg>", "", home.text.split("<main")[1])
    assert "swarm" in text and "tatistical models" in text and "21" not in text and " five " not in text.lower()
    assert "they are simulated" in docs.text.lower() and 'src="/architecture.png"' in docs.text
    assert f'data-copy="{BASE}/mcp"' in home.text and '<script src="/copy.js?v=' in home.text
    assert "script-src 'self'" in home.headers["content-security-policy"]
    assert home.headers["x-frame-options"] == "DENY"
    assert copy_js.headers["content-type"].startswith("text/javascript")
    assert copy_js.headers["x-content-type-options"] == "nosniff" and "navigator.clipboard" in copy_js.text
    assert f"{BASE}/mcp" in docs.text and "start_draft" in docs.text and "3 free drafts a day" in docs.text
    assert "RESULTS.md" not in docs.text
    assert "Upload the video there (mp4, mov or webm;" in docs.text
    assert "Privacy policy" in privacy.text and "7 days" in privacy.text and "github.com" in privacy.text
    for r in (docs, privacy):
        assert r.headers["x-frame-options"] == "DENY"
    assert f'data-copy="{BASE}/mcp"' in docs.text and docs.text.count("<script") == 1 and '<script src="/copy.js?v=' in docs.text
    assert "script-src 'self'" in docs.headers["content-security-policy"]
    assert "script" not in privacy.headers["content-security-policy"] and "<script" not in privacy.text


def test_docs_formats_allowed_containers(tmp_path):
    for containers, expected in [(("mp4",), "(mp4;"), (("mp4", "mov"), "(mp4 or mov;")]:
        with client_of(Env(tmp_path, cfg={"ALLOWED_CONTAINERS": containers})) as c:
            assert expected in c.get("/docs").text


def test_contact_email_is_shown_escaped(tmp_path):
    with client_of(Env(tmp_path, contact_email='me@example.org"><b>')) as c:
        text = c.get("/privacy").text
    assert "mailto:me@example.org&quot;&gt;&lt;b&gt;" in text and '"><b>' not in text


def test_only_this_site_may_frame_the_demo(tmp_path):
    with client_of(Env(tmp_path)) as c:
        home, alone, inside = c.get("/"), c.get("/demo"), c.get("/demo?embed")
        scene = c.get("/scene.js")
    assert scene.status_code == 200 and "drawImage" in scene.text and "fetch(" not in scene.text and 'id="world"' in home.text and "/scene.js" in home.text
    assert "frame-src 'self'" in home.headers["content-security-policy"]
    assert alone.headers["x-frame-options"] == "DENY" and "frame-ancestors 'none'" in alone.headers["content-security-policy"]
    assert inside.headers["x-frame-options"] == "SAMEORIGIN" and "frame-ancestors 'self'" in inside.headers["content-security-policy"]
    assert "script-src 'sha256-" in inside.headers["content-security-policy"]


def test_the_phone_plays_a_short_that_can_be_asked_for_in_parts(tmp_path):
    with client_of(Env(tmp_path)) as c:
        home, whole, part = c.get("/"), c.get("/short.mp4"), c.get("/short.mp4", headers={"Range": "bytes=0-99"})
    assert 'src="/short.mp4" poster="/short.jpg" muted autoplay loop playsinline' in home.text and "media-src 'self'" in home.headers["content-security-policy"]
    assert whole.headers["content-type"] == "video/mp4" and len(whole.content) > 100_000
    assert part.status_code == 206 and len(part.content) == 100


def test_the_review_on_the_landing_page_does_not_scroll_by_itself(tmp_path):
    with client_of(Env(tmp_path)) as c:
        inside, alone, script = c.get("/demo?embed").text, c.get("/demo").text, c.get("/copy.js").text
    assert "main{display:flow-root}html.fits,main .room .log{overflow:hidden}main .room .log{overscroll-behavior:auto}" in inside and "html.fits" not in alone
    assert "classList.add('fits')" in script


def test_the_bots_and_the_page_appear_together(tmp_path):
    with client_of(Env(tmp_path)) as c:
        home, script, poster = c.get("/").text, c.get("/scene.js").text, c.get("/short.jpg")
    head = home.split("</head>")[0]
    assert '<script src="/scene.js?v=' in head and 'rel="preload" as="image" href="/short.jpg"' in head and poster.headers["content-type"] == "image/jpeg"
    assert "classList.add('arriving')" in script and "setTimeout(show,1200)" in script and "'load',start" not in script
