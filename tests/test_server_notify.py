"""Signup emails to the owner and the approve link in them (notify.py, approve_routes in app.py)."""

import re
from urllib.parse import unquote

import pytest

from src.server import notify
from test_server_app import BASE, Env, client_of
from test_server_oauth import FakeGoogle, back_from_google, bearer, register, sign_in, to_google

SECRET = "s" * 40


@pytest.fixture
def env(tmp_path):
    sent = []
    clock = {"t": 0.0}
    e = Env(tmp_path, google=FakeGoogle(), auto_approve=("owner@example.com",),
            notifier=notify.Notifier(sent.append, notify.ApproveLinks(SECRET, lambda: clock["t"]), BASE,
                                     lambda: clock["t"], background=False))
    clock["t"] = e.t
    e.sent, e.clock = sent, clock
    return e


def link_token(msg) -> str:
    return unquote(re.search(r"/admin/approve\?t=(\S+)", msg.get_content()).group(1))


def form_token(page: str) -> str:
    return re.search(r'name="t" value="([^"]+)"', page).group(1)


def test_a_signup_emails_the_owner_once_and_the_link_approves(env):
    with client_of(env) as c:
        client_id = register(c)
        back_from_google(c, to_google(c, client_id), "g-ann")
        back_from_google(c, to_google(c, client_id), "g-ann")                # signing in again sends nothing
        assert len(env.sent) == 1
        msg = env.sent[0]
        assert msg["Subject"] == "New signup: ann@example.com" and "Ann <b>" in msg.get_content()
        token = link_token(msg)
        (ann,) = env.state.users.all()
        page = c.get("/admin/approve", params={"t": token})                  # opening the link approves nobody
        assert page.status_code == 200 and "Approve" in page.text and "Ann &lt;b&gt;" in page.text
        assert env.state.users.get(ann.id).status == "pending"
        done = c.post("/admin/approve", data={"t": form_token(page.text)})
        assert done.status_code == 200 and "Approved" in done.text
        assert env.state.users.get(ann.id).status == "approved"
        got = sign_in(c, "g-ann", client_id)
        assert env.call(c, "start_draft", headers=bearer(got["access_token"]))["status"] == "waiting_for_upload"


def test_auto_approved_and_known_users_send_no_email(env):
    with client_of(env) as c:
        sign_in(c, "g-owner")
    assert env.sent == []


def test_forged_expired_and_blocked_links_do_nothing(env):
    with client_of(env) as c:
        back_from_google(c, to_google(c, register(c)), "g-ann")
        token = link_token(env.sent[0])
        (ann,) = env.state.users.all()
        user_id, expires, mac = token.split(".")
        for bad in ("", "x", f"u_other.{expires}.{mac}", f"{user_id}.{int(expires) + 1}.{mac}", f"{user_id}.{expires}.{'0' * 64}"):
            assert c.get("/admin/approve", params={"t": bad}).status_code == 404
            assert c.post("/admin/approve", data={"t": bad}).status_code == 404
        assert notify.ApproveLinks("o" * 40).check(token) is None            # another secret
        env.state.users.block(ann.id)
        r = c.post("/admin/approve", data={"t": token})
        assert "Already blocked" in r.text and env.state.users.get(ann.id).status == "blocked"
        env.clock["t"] += notify.LINK_TTL_S + 1
        assert c.get("/admin/approve", params={"t": token}).status_code == 404
    assert env.state.users.get(ann.id).status == "blocked"


def test_a_failing_mail_server_does_not_break_the_sign_in(tmp_path):
    def broken(msg):
        raise OSError("smtp down")

    env = Env(tmp_path, google=FakeGoogle(),
              notifier=notify.Notifier(broken, notify.ApproveLinks(SECRET), BASE, background=False))
    with client_of(env) as c:
        page = back_from_google(c, to_google(c, register(c)), "g-bob")
    assert page.status_code == 200 and "Waiting for approval" in page.text


def test_emails_stop_after_the_daily_limit(tmp_path):
    sent = []
    n = notify.Notifier(sent.append, notify.ApproveLinks(SECRET), BASE, background=False)
    users = [type("U", (), {"id": f"u_{i}", "email": f"a{i}@x.org", "name": "", "created_at": 0.0}) for i in range(40)]
    for u in users:
        n.signup(u)
    assert len(sent) == notify.MAX_EMAILS_PER_DAY


def test_no_approve_page_without_a_notifier(tmp_path):
    with client_of(Env(tmp_path, google=FakeGoogle())) as c:
        assert c.get("/admin/approve", params={"t": "x"}).status_code == 404


def test_names_cannot_inject_headers():
    who = type("U", (), {"id": "u_1", "email": "a@x.org\r\nBcc: evil@x.org", "name": "N\nX", "created_at": 0.0})
    msg = notify.signup_email(who, "https://x/admin/approve?t=1")
    assert "\n" not in msg["Subject"] and msg["Bcc"] is None


def test_settings_from_env():
    assert notify.from_env({}, BASE) is None
    with pytest.raises(notify.NotifyError):
        notify.from_env({"SO_NOTIFY_SMTP_USER": "me@gmail.com"}, BASE)
    with pytest.raises(notify.NotifyError):
        notify.from_env({"SO_NOTIFY_SMTP_USER": "me@gmail.com", "SO_NOTIFY_SMTP_PASSWORD": "p",
                         "SO_APPROVE_LINK_SECRET": "short"}, BASE)
    n = notify.from_env({"SO_NOTIFY_SMTP_USER": "me@gmail.com", "SO_NOTIFY_SMTP_PASSWORD": "abcd efgh",
                         "SO_APPROVE_LINK_SECRET": SECRET}, BASE)
    assert n.approve_link("u_1").startswith(f"{BASE}/admin/approve?t=u_1.")


def test_approve_page_does_not_unblock_a_blocked_user_and_handles_chunked_post(env):
    from urllib.parse import urlencode

    with client_of(env) as c:
        cid = register(c)
        back_from_google(c, to_google(c, cid), "g-ann")
        token = link_token(env.sent[0])
        (ann,) = env.state.users.all()
        assert env.state.users.block(ann.id) is True
        assert env.state.users.approve_pending(ann.id) is False
        done = c.post("/admin/approve", data={"t": token})
        assert done.status_code == 200 and "Already blocked" in done.text
        assert env.state.users.get(ann.id).status == "blocked"

        back_from_google(c, to_google(c, cid), "g-bob")
        bob_token = link_token(env.sent[1])
        payload = urlencode({"t": bob_token}).encode()

        def chunks():
            yield payload[:8]
            yield payload[8:]

        ok = c.post("/admin/approve", content=chunks(),
                    headers={"Content-Type": "application/x-www-form-urlencoded"})
        assert ok.status_code == 200 and "Approved" in ok.text
