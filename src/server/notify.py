"""Tell the owner about signups: one email per new Google account, with a one-click approve link.

On only when ``SO_NOTIFY_SMTP_USER``, ``SO_NOTIFY_SMTP_PASSWORD`` and ``SO_APPROVE_LINK_SECRET`` are set (environment
or .env). With Gmail the password is an app password (Google account -> Security -> App passwords), not the account
password. Settings:
    SO_NOTIFY_SMTP_HOST      default smtp.gmail.com
    SO_NOTIFY_SMTP_PORT      default 587 (STARTTLS; port 25 is blocked on Google Cloud)
    SO_NOTIFY_SMTP_USER      the sending account
    SO_NOTIFY_SMTP_PASSWORD  its app password
    SO_NOTIFY_TO             who gets the emails; default the sending account
    SO_APPROVE_LINK_SECRET   at least 32 characters; signs the approve links (``secrets.token_urlsafe(32)``)

The approve link is ``<public address>/admin/approve?t=<user id>.<expiry>.<HMAC-SHA256>``: anyone holding it can
approve that one user until it expires, so it only goes to the owner's inbox. Opening it shows a page with an
Approve button (a POST), so a mail scanner that fetches the link approves nobody; a blocked user is never let back in
through a link. Sending runs in a background thread and never holds up or breaks a sign-in; a failure is logged.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import smtplib
import ssl
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.message import EmailMessage
from urllib.parse import quote

log = logging.getLogger("so.server")

APPROVE_PATH = "/admin/approve"
LINK_TTL_S = 7 * 86400
MAX_EMAILS_PER_DAY = 30             # a burst of signups cannot flood the inbox or the Gmail sending limit
SMTP_TIMEOUT_S = 20
MIN_SECRET_CHARS = 32


class NotifyError(ValueError):
    pass


class ApproveLinks:
    """Signed, expiring approve links for one user each."""

    def __init__(self, secret: str, clock: Callable[[], float] = time.time, ttl_s: int = LINK_TTL_S):
        if len(secret) < MIN_SECRET_CHARS:
            raise NotifyError(f"SO_APPROVE_LINK_SECRET must be at least {MIN_SECRET_CHARS} characters")
        self._key, self.clock, self.ttl_s = secret.encode(), clock, ttl_s

    def _mac(self, payload: str) -> str:
        return hmac.new(self._key, b"approve:" + payload.encode(), hashlib.sha256).hexdigest()

    def make(self, user_id: str) -> str:
        payload = f"{user_id}.{int(self.clock()) + self.ttl_s}"
        return f"{payload}.{self._mac(payload)}"

    def check(self, token: str) -> str | None:
        """The user id the token approves, or None if it is forged, malformed or expired."""
        parts = token.split(".")
        if len(parts) != 3 or not parts[1].isdigit():
            return None
        user_id, expires, mac = parts
        if not hmac.compare_digest(mac, self._mac(f"{user_id}.{expires}")) or int(expires) < self.clock():
            return None
        return user_id


@dataclass(frozen=True)
class Smtp:
    host: str
    port: int
    user: str
    password: str
    to: str

    def send(self, msg: EmailMessage) -> None:
        msg["From"], msg["To"] = self.user, self.to
        with smtplib.SMTP(self.host, self.port, timeout=SMTP_TIMEOUT_S) as s:
            s.starttls(context=ssl.create_default_context())
            s.login(self.user, self.password)
            s.send_message(msg)


def _clean(text: str, limit: int = 120) -> str:
    """One line of printable text: names come from Google accounts, so no line breaks reach a header."""
    return "".join(ch if ch.isprintable() else " " for ch in text).strip()[:limit]


def signup_email(user, link: str) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = f"New signup: {_clean(user.email)}"
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(user.created_at))
    msg.set_content(f"Someone signed up for YouTube Short Copilot and is waiting for approval.\n\n"
                    f"Name:   {_clean(user.name) or '(none)'}\nEmail:  {_clean(user.email)}\nUser:   {user.id}\n"
                    f"When:   {when}\n\nApprove (link works for 7 days, asks once more before approving):\n{link}\n\n"
                    f"Or on the command line: bin/front users approve {user.id}\n"
                    f"To keep them out: bin/front users block {user.id}\n")
    return msg


class Notifier:
    """Sends the signup emails. ``send`` is the transport (``Smtp.send`` in production, a list in tests);
    ``background=False`` sends in the calling thread."""

    def __init__(self, send: Callable[[EmailMessage], None], links: ApproveLinks, base_url: str,
                 clock: Callable[[], float] = time.time, background: bool = True):
        self._send, self.links, self.base_url, self.clock, self.background = send, links, base_url.rstrip("/"), clock, background
        self._day, self._count, self._lock = "", 0, threading.Lock()

    def approve_link(self, user_id: str) -> str:
        return f"{self.base_url}{APPROVE_PATH}?t={quote(self.links.make(user_id), safe='')}"

    def _allowed(self) -> bool:
        day = time.strftime("%Y-%m-%d", time.gmtime(self.clock()))
        with self._lock:
            if day != self._day:
                self._day, self._count = day, 0
            self._count += 1
            return self._count <= MAX_EMAILS_PER_DAY

    def _deliver(self, user) -> None:
        try:
            self._send(signup_email(user, self.approve_link(user.id)))
            log.info("signup email sent user=%s", user.id)
        except Exception as exc:
            log.error("signup email failed user=%s class=%s", user.id, type(exc).__name__)

    def signup(self, user) -> None:
        """Email the owner about this new user (at most ``MAX_EMAILS_PER_DAY`` a day; the rest are only logged)."""
        if not self._allowed():
            log.warning("signup email skipped (daily limit) user=%s", user.id)
            return
        if self.background:
            threading.Thread(target=self._deliver, args=(user,), name="so-notify", daemon=True).start()
        else:
            self._deliver(user)


def from_env(env: Mapping[str, str], base_url: str, clock: Callable[[], float] = time.time) -> Notifier | None:
    """The notifier the ``SO_NOTIFY_*`` settings describe, or None when they are not set."""
    get = lambda name, default="": env.get(name, "").strip() or default
    user, password, secret = get("SO_NOTIFY_SMTP_USER"), get("SO_NOTIFY_SMTP_PASSWORD"), get("SO_APPROVE_LINK_SECRET")
    if not (user or password or secret):
        return None
    if not (user and password and secret):
        raise NotifyError("signup emails need SO_NOTIFY_SMTP_USER, SO_NOTIFY_SMTP_PASSWORD and SO_APPROVE_LINK_SECRET")
    port = get("SO_NOTIFY_SMTP_PORT", "587")
    if not port.isdigit():
        raise NotifyError("SO_NOTIFY_SMTP_PORT is not a number")
    smtp = Smtp(get("SO_NOTIFY_SMTP_HOST", "smtp.gmail.com"), int(port), user, password.replace(" ", ""),
                get("SO_NOTIFY_TO", user))
    return Notifier(smtp.send, ApproveLinks(secret, clock), base_url, clock)
