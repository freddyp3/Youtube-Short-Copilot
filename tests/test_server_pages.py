"""Public /docs and /privacy pages (pages.py)."""

from src.server import pages
from test_server_app import BASE, Env, client_of


def test_pages_are_public_and_linked_from_home(tmp_path):
    with client_of(Env(tmp_path)) as c:
        home = c.get("/")
        assert 'href="/docs"' in home.text and 'href="/privacy"' in home.text
        docs, privacy = c.get("/docs"), c.get("/privacy")
    assert home.status_code == docs.status_code == privacy.status_code == 200
    assert f"{BASE}/mcp" in home.text and "01 Connect" in home.text and "RESULTS.md" not in home.text
    assert f"{BASE}/mcp" in docs.text and "start_draft" in docs.text and "3 free drafts a day" in docs.text
    assert f'{pages.SOURCE_URL}/blob/main/RESULTS.md' in docs.text
    assert "Upload the video there (mp4, mov or webm;" in docs.text
    assert "Privacy policy" in privacy.text and "7 days" in privacy.text and "github.com" in privacy.text
    for r in (home, docs, privacy):
        assert r.headers["x-frame-options"] == "DENY" and "script" not in r.headers["content-security-policy"]
        assert "<script" not in r.text


def test_docs_formats_allowed_containers(tmp_path):
    for containers, expected in [(("mp4",), "(mp4;"), (("mp4", "mov"), "(mp4 or mov;")]:
        with client_of(Env(tmp_path, cfg={"ALLOWED_CONTAINERS": containers})) as c:
            assert expected in c.get("/docs").text


def test_contact_email_is_shown_escaped(tmp_path):
    with client_of(Env(tmp_path, contact_email='me@example.org"><b>')) as c:
        text = c.get("/privacy").text
    assert "mailto:me@example.org&quot;&gt;&lt;b&gt;" in text and '"><b>' not in text
