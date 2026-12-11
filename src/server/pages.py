"""Public information pages: ``/docs`` (what the connector does and how to use it) and ``/privacy`` (privacy policy).

Every statement on these pages describes what the code does; change the page when the behaviour changes. The
contact address comes from ``SO_CONTACT_EMAIL`` (environment or .env) so it is never written into the repository;
without it the pages point at the GitHub issues of the project instead.
"""

from __future__ import annotations

import html
from collections.abc import Callable

from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

UPDATED = "2026-12-04"
SOURCE_URL = "https://github.com/freddyp3/Youtube-Short-Copilot"

EXTRA_STYLE = (".doc{max-width:42rem}.doc h2{font-size:1.05rem;margin:1.6rem 0 .4rem}.doc p,.doc li{line-height:1.55;"
               "color:var(--ink)}.doc ul{padding-left:1.2rem;margin:.3rem 0}.doc li{margin:.25rem 0}.doc code{background:"
               "var(--accent-bg);padding:.05rem .3rem;border-radius:4px}.doc a{color:var(--accent-text)}.doc .meta{color:"
               "var(--soft);font-size:.9rem}.links{margin-top:1rem;font-size:.95rem}.links a{color:var(--accent-text);"
               "margin-right:1rem}")


def _contact(email: str | None) -> str:
    if email:
        e = html.escape(email)
        return f'email <a href="mailto:{e}">{e}</a>'
    return f'open an issue at <a href="{SOURCE_URL}/issues">{SOURCE_URL}/issues</a>'


def _format_containers(containers: tuple[str, ...] | list[str]) -> str:
    items = [html.escape(str(c)) for c in containers]
    if len(items) <= 1:
        return items[0] if items else ""
    if len(items) == 2:
        return f"{items[0]} or {items[1]}"
    return f"{', '.join(items[:-1])} or {items[-1]}"


def docs_body(base_url: str, cfg) -> str:
    mcp = html.escape(base_url.rstrip("/") + "/mcp")
    containers = _format_containers(cfg.ALLOWED_CONTAINERS)
    return f"""
<h1>YouTube Short Copilot</h1>
<p class="meta">A connector for Claude that checks a draft Brawl Stars YouTube Short before you post it.</p>

<h2>What it does</h2>
<p>You upload a draft Short. The connector compares it with a library of past Brawl Stars Shorts whose real
retention is known, and Claude then writes a publish plan from the results:</p>
<ul>
<li>how well the opening, middle and ending are expected to hold viewers, compared with past Shorts of the same length;</li>
<li>the moments where viewers are most likely to drop off, with reasons;</li>
<li>the expected rewatch level;</li>
<li>similar past Shorts and what their viewers actually commented;</li>
<li>a short brief on the likely audience reaction (Claude's own reading, labelled as simulated).</li>
</ul>
<p>The predictions were checked on Shorts the models never saw during development. They are useful signals, not
guarantees: see the <a href="{SOURCE_URL}/blob/main/RESULTS.md">evaluation results</a> for the numbers.</p>

<h2>How to connect</h2>
<ul>
<li>In Claude, open Settings &rarr; Connectors &rarr; Add custom connector and enter <code>{mcp}</code>.</li>
<li>Sign in with your Google account. Your first sign-in is a request for access: the owner approves each person.</li>
<li>Once you are approved, connect again from Claude, allow access, and ask Claude to check a draft.</li>
</ul>

<h2>Using it</h2>
<ul>
<li>Claude gives you a one-time upload link. Upload the video there ({containers}; {cfg.MIN_DURATION_S:g} to
{cfg.MAX_DURATION_S:g} seconds; vertical or square; up to {cfg.MAX_UPLOAD_BYTES // (1024 * 1024)} MB). The link works
once and for {cfg.UPLOAD_TTL_S // 60} minutes.</li>
<li>Tell Claude when the upload is done. The analysis usually takes one to two minutes.</li>
<li>You get {cfg.DRAFTS_PER_DAY} free drafts a day. You can check more with your own Gemini API key, which is used
for that one video only and never stored.</li>
<li>Reviews run on the owner's machine. If it is off, Claude will say the service is offline; try again later.</li>
</ul>

<h2>Tools</h2>
<ul>
<li><code>start_draft</code>: starts a draft check and returns the upload link.</li>
<li><code>get_draft_status</code>: where a draft is (waiting for upload, processing, done or failed).</li>
<li><code>get_retention</code>: the retention prediction, drop moments and rewatch level.</li>
<li><code>get_similar_shorts</code>: similar past Shorts and their real viewer comments.</li>
<li><code>get_audience_brief</code>: the material Claude uses for the audience reaction.</li>
</ul>
<p>The tools only read your draft and return results. They do not post anything, change anything on YouTube or
access your YouTube account.</p>
"""


def privacy_body(contact: str | None, cfg) -> str:
    result_days = cfg.RESULT_TTL_S // 86400
    return f"""
<h1>Privacy policy</h1>
<p class="meta">YouTube Short Copilot &middot; last updated {UPDATED}</p>
<p>YouTube Short Copilot is a personal, non-commercial project. This page says what it collects, why, and for how long.</p>

<h2>Your account</h2>
<ul>
<li>When you sign in with Google, the service stores your Google account id, email address and name, when you signed
up, whether you are approved, and when you last used it. It uses them to let you in and to tell the owner who asked
for access. The owner gets an email with your name and email address when you sign up.</li>
<li>It asks Google only for your basic profile and email address. It gets no access to your YouTube channel, Gmail,
Drive or anything else.</li>
<li>The access tokens Claude uses are stored only as one-way hashes.</li>
</ul>

<h2>Your videos</h2>
<ul>
<li>A video you upload is used only to analyse it. It is sent to Google's Gemini API for that analysis and is deleted
from the service when the analysis ends, whether it succeeds or not. Files uploaded to Gemini are deleted as well.</li>
<li>The analysis results (the predictions and the written reasons) are kept for {result_days} days so Claude can read
them, then deleted.</li>
<li>The service does not use your videos or results to train any model, sell them or share them with anyone
else.</li>
<li>Free drafts use the service's paid Gemini API account, whose data Google does not use to improve its models.
If you use your own Gemini API key, it is used for that one video and never stored or logged, and Google's terms for
your key apply to that video (on Gemini's free tier Google may use the content to improve its products).</li>
</ul>

<h2>Usage records and logs</h2>
<ul>
<li>For each draft the service records your user id, the time and what the analysis cost, to enforce the daily
limits and the spending cap.</li>
<li>The server log has one line per request: time, user id, which tool or page, the outcome and the cost. It does
not record your video, your upload link, request contents or tokens. Your IP address is used briefly in memory to
slow down repeated failed sign-ins and is not stored.</li>
</ul>

<h2>Other services involved</h2>
<ul>
<li>Google: sign-in, and the Gemini API that analyses the video.</li>
<li>Cloudflare: carries the connection to the service.</li>
<li>Anthropic (Claude): you use the connector from Claude, so the results you ask about appear in your Claude
conversation under Anthropic's own privacy policy.</li>
</ul>

<h2>Your choices</h2>
<p>You can stop using the service at any time by removing the connector in Claude. To have your account and records
deleted, {_contact(contact)}.</p>

<h2>Changes</h2>
<p>If this policy changes, the date at the top changes with it.</p>
"""


def routes(base_url: str, cfg, style: str, security_headers: dict, contact: str | None,
           on_request: Callable[[Request, str], None] | None = None) -> list[Route]:
    """GET ``/docs`` and ``/privacy``. ``on_request(request, route)`` lets the app log them."""
    def render(title: str, inner: str) -> Response:
        links = '<p class="links"><a href="/">Home</a><a href="/docs">How it works</a><a href="/privacy">Privacy</a></p>'
        body = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
                '<link rel="icon" href="/favicon.ico" sizes="any">'
                f'<style>{style}{EXTRA_STYLE}</style></head><body><main class="card doc">{inner}{links}</main></body></html>')
        headers = {**security_headers, "Cache-Control": "public, max-age=3600"}
        headers["Content-Security-Policy"] = headers["Content-Security-Policy"].replace(
            "default-src 'none'", "default-src 'none'; img-src 'self'")
        return Response(body, media_type="text/html; charset=utf-8", headers=headers)

    docs_html, privacy_html = docs_body(base_url, cfg), privacy_body(contact, cfg)

    async def docs(request: Request) -> Response:
        if on_request:
            on_request(request, "/docs")
        return render("How YouTube Short Copilot works", docs_html)

    async def privacy(request: Request) -> Response:
        if on_request:
            on_request(request, "/privacy")
        return render("Privacy policy - YouTube Short Copilot", privacy_html)

    return [Route("/docs", docs, methods=["GET"]), Route("/privacy", privacy, methods=["GET"])]
