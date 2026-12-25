"""Public /docs and /privacy pages (pages.py)."""

import re
from test_server_app import BASE, Env, client_of
from src.server import pages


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
    assert "Check your Short before you post" in home.text and home.text.index('/mcp"') < home.text.index("Setup guide") < home.text.index("See what a review looks like") < home.text.index("Is my Short ready") < home.text.index("send in a swarm") < home.text.index('data-src="/demo?embed"') < home.text.index("01 Connect") < home.text.index("Your Short is next")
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
    assert "if(u!==e.now){e.now=u;" in script, "the parts fade in and out with the scrolling, every time"


def test_the_bots_and_the_page_appear_together(tmp_path):
    with client_of(Env(tmp_path)) as c:
        home, script, poster = c.get("/").text, c.get("/scene.js").text, c.get("/short.jpg")
    head = home.split("</head>")[0]
    assert '<script src="/scene.js?v=' in head and 'rel="preload" as="image" href="/short.jpg"' in head and poster.headers["content-type"] == "image/jpeg"
    assert "classList.add('arriving')" in script and "setTimeout(show,1200)" in script and "'load',start" not in script


def test_the_demo_video_comes_right_after_the_phone_and_loads_only_when_played(tmp_path, monkeypatch):
    """The file is not in the repository: without it the page has no video and still works."""
    monkeypatch.setattr(pages, "DEMO_VERSION", "")
    with client_of(Env(tmp_path)) as c:
        home = c.get("/")
        assert home.status_code == 200 and 'id="watch"' not in home.text and c.get("/demo.mp4").status_code == 404
    monkeypatch.setattr(pages, "DEMO_VERSION", "abc12345")
    with client_of(Env(tmp_path)) as c:
        home, poster = c.get("/").text, c.get("/demo.jpg")
        if (pages._DEMO_FILE).exists():
            part = c.get("/demo.mp4", headers={"Range": "bytes=0-99"})
            assert part.status_code == 206 and len(part.content) == 100 and part.headers["content-type"] == "video/mp4"
    assert 'src="/demo.mp4?v=abc12345"' in home and 'preload="none" controls playsinline' in home
    assert "<h2>Demo</h2>" in home and "sped up" not in home
    assert ".watch-play{position:absolute;z-index:1;left:50%;top:50%" in home, "only the button starts the video, not the whole picture"
    assert home.index('class="phone"') < home.index('id="watch"') < home.index('id="story"')
    assert poster.status_code == 200 and poster.headers["content-type"] == "image/jpeg"


def test_the_font_comes_from_this_site(tmp_path):
    with client_of(Env(tmp_path)) as c:
        home, docs, inside, font = c.get("/"), c.get("/docs"), c.get("/demo?embed"), c.get("/fonts/plus-jakarta-sans.woff2")
    assert font.status_code == 200 and font.headers["content-type"] == "font/woff2" and font.content[:4] == b"wOF2"
    for page in (home, docs, inside):
        assert "url(/fonts/plus-jakarta-sans.woff2)" in page.text and "font-src 'self'" in page.headers["content-security-policy"]
    assert "fonts.googleapis" not in home.text


def test_the_director_lives_on_the_demo_video(tmp_path):
    with client_of(Env(tmp_path)) as c:
        home, script = c.get("/").text, c.get("/scene.js").text
    assert "DIRECTOR='ending'" in script and "$('.watch-frame')" in script
    assert "if(!film)bots.splice" in script, "without the video there is no ledge for him"
    assert "watch-head" not in home


def test_everybody_celebrates_a_copied_link(tmp_path):
    with client_of(Env(tmp_path)) as c:
        copy, scene, home = c.get("/copy.js").text, c.get("/scene.js").text, c.get("/").text
    assert "b.dispatchEvent(new Event('copied',{bubbles:true}))" in copy and "$('.home-split').addEventListener('copied',party)" in scene and "bye.addEventListener('copied'" in scene, "each button has its own bots"
    assert scene.count("addEventListener('copied'") == 2 and "function crew()" in scene and 'class="bye reveal"' in home, "also the row at the end of the page"
    assert "action!" not in scene and ".watch video" not in scene, "the director says nothing and leaves the video alone"
