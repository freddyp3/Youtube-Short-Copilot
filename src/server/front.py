"""The always-on front of the server, for when the tools run on another machine.

Two copies of the same server can be chained. The **front** (a small always-on machine) is the public address: it
does sign-in, keeps the users, and speaks MCP to Claude. It does not run the tools; it passes every tool call on
to the **home** server, which has the library, the uploads and the reviews, and may be switched off.

    Claude -> front (/mcp, sign-in, users)  --tools/call-->  home (/mcp)  [may be offline]

The front proves itself to the home server with a shared secret and names the signed-in user in ``X-SO-User``;
the home server then treats the call as that user's (``trusted_user``). When the home server does not answer,
the tool call gets a normal result saying the service is offline, so signing up and asking for access keep
working around the clock while the tools work whenever the home server is on.
"""

from __future__ import annotations

import hmac
import json
import logging
import re
from collections.abc import Callable
from urllib.parse import urlsplit

from opentelemetry import propagate

log = logging.getLogger("so.front")

USER_HEADER = "x-so-user"
USER_ID = re.compile(r"(u_)?[0-9a-f]{8}")
TIMEOUT_S = 150.0
MSG_OFFLINE = ("YouTube Short Copilot is offline at the moment, so a draft cannot be checked right now. Nothing is "
               "wrong with the user's access. Tell the user this plainly and suggest trying again later; do not retry "
               "in a loop.")
ACCEPT = "application/json, text/event-stream"
NOT_TWICE = frozenset({"start_draft", "add_trends"})          # these change something, so they are never sent again
MAX_CONNECTIONS = 24


def _connections():
    """A session whose connections stay open between calls, so a tool call does not wait for a new TLS handshake."""
    import requests
    from http.cookiejar import DefaultCookiePolicy

    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=MAX_CONNECTIONS))
    s.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))       # shared by all users: nothing may stick to it
    return s


def _was_dropped(exc: Exception) -> bool:
    """The kept connection was closed by the other side before it answered (not: nobody is there)."""
    from requests.exceptions import ConnectionError as Lost
    from urllib3.exceptions import ProtocolError

    return isinstance(exc, Lost) and bool(exc.args) and isinstance(exc.args[0], ProtocolError)


class Upstream:
    """The home server as seen from the front. ``post(url, json=, headers=, timeout=)`` replaces the kept connections."""

    def __init__(self, base_url: str, secret: str, post: Callable | None = None, timeout_s: float = TIMEOUT_S):
        parts = urlsplit(base_url)
        if parts.scheme == "https":
            if not parts.hostname:
                raise ValueError("upstream base_url must have a hostname")
        elif parts.scheme == "http":
            if parts.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError("http upstream base_url must use a loopback host")
        else:
            raise ValueError("upstream base_url must use https (or http on loopback)")
        if not secret or len(secret) < 32:
            raise ValueError("the proxy secret must have at least 32 characters")
        self.url, self._secret, self._post, self.timeout_s = base_url.rstrip("/") + "/mcp", secret, post, timeout_s
        self._session = _connections() if post is None else None

    def call_content(self, user_id: str, name: str, arguments: dict) -> tuple[list[dict], bool, dict | None] | None:
        """The home server's answer as ``(content_blocks, is_error, structured)``, preserving text and image blocks and the
        data for the page in the chat, or None when unreachable or malformed."""
        params = {"name": name, "arguments": arguments}
        propagate.inject(meta := {})                      # the home server's spans join the front's trace
        if meta:
            params["_meta"] = meta
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
        headers = {"Authorization": f"Bearer {self._secret}", USER_HEADER: user_id, "Accept": ACCEPT}
        try:
            if self._post is None:
                r = self._send(name, json=body, headers=headers, timeout=(min(10.0, self.timeout_s), self.timeout_s), allow_redirects=False)
            else:
                r = self._post(self.url, json=body, headers=headers, timeout=self.timeout_s)
            if r.status_code != 200:
                log.warning("upstream answered %d for %s", r.status_code, name)
                return None
            result = r.json()["result"]
            content = result["content"]
            if not isinstance(content, list) or not content or content[0].get("type") != "text":
                return None
            json.loads(content[0]["text"])
            clean = [content[0]]
            for block in content[1:]:
                if (isinstance(block, dict) and block.get("type") == "image"
                        and isinstance(block.get("data"), str) and isinstance(block.get("mimeType"), str)):
                    clean.append(block)
            structured = result.get("structuredContent")
            return clean, bool(result.get("isError")), structured if isinstance(structured, dict) else None
        except Exception as exc:
            log.warning("upstream call failed for %s class=%s", name, type(exc).__name__)
            return None

    def _send(self, name: str, **kw):
        try:
            return self._session.post(self.url, **kw)
        except Exception as exc:
            if name in NOT_TWICE or not _was_dropped(exc):
                raise
            return self._session.post(self.url, **kw)

    def call(self, user_id: str, name: str, arguments: dict) -> tuple[dict, bool] | None:
        """The home server's answer to one tool call as ``(result, is_error)``, or None when it cannot be reached
        or answers with anything but a tool result."""
        got = self.call_content(user_id, name, arguments)
        if got is None:
            return None
        blocks, is_error, _ = got
        return json.loads(blocks[0]["text"]), is_error


def trusted_user(secret: str | None, presented: str | None, user_header: str | None) -> str | None:
    """On the home server: the user a request from the front is made for, or None when the request does not
    carry the shared secret and a well-formed user id. The comparison takes the same time for any guess."""
    if not secret or not isinstance(presented, str) or not presented:
        return None
    if not hmac.compare_digest(presented.encode("utf-8", "surrogatepass"), secret.encode()):
        return None
    user = (user_header or "").strip()
    return user if USER_ID.fullmatch(user) else None
