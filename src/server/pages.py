"""Public landing page (``/``) and information pages (``/docs``, ``/privacy``).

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

UPDATED = "2026-12-24"
SOURCE_URL = "https://github.com/freddyp3/Youtube-Short-Copilot"

BRAND_26 = (
    '<svg width="26" height="26" viewBox="0 0 100 100" aria-hidden="true">'
    '<rect width="100" height="100" rx="20" fill="#f97316"/>'
    '<path d="M39 30V70L74 50z" fill="#fff"/></svg>'
)

ICON_LINKS = (
    '<link rel="icon" href="/favicon.ico" sizes="any">'
    '<link rel="icon" href="/icon.svg" type="image/svg+xml">'
    '<link rel="apple-touch-icon" href="/apple-touch-icon.png">'
)

ICON_COPY = (
    '<svg class="ic-copy" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="9" y="9" width="11" height="11" rx="2"/>'
    '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>'
)

ICON_CHECK = (
    '<svg class="ic-done" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5 13l4 4L19 7"/></svg>'
)

COPY_JS = (
    b"document.addEventListener('click',function(e){"
    b"var b=e.target&&e.target.closest?e.target.closest('[data-copy]'):null;"
    b"if(!b)return;"
    b"var t=b.getAttribute('data-copy');if(!t)return;"
    b"function ok(){b.classList.add('copied');b.title='Copied';"
    b"clearTimeout(b._t);b._t=setTimeout(function(){b.classList.remove('copied');b.title='Copy';},1600);}"
    b"if(navigator.clipboard&&navigator.clipboard.writeText){"
    b"navigator.clipboard.writeText(t).then(ok,function(){fallback();});return;}"
    b"function fallback(){var a=document.createElement('textarea');a.value=t;"
    b"a.setAttribute('readonly','');a.style.position='fixed';a.style.opacity='0';"
    b"document.body.appendChild(a);a.select();try{if(document.execCommand('copy'))ok();}finally{a.remove();}}"
    b"fallback();});"
)

EXTRA_STYLE = ""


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


def editorial_page(title: str, active: str, main_html: str, style: str, *,
                   home_mode: bool = False, extra_body: str = "") -> str:
    """Shared light-only open-canvas wrapper for ``/``, ``/docs``, and ``/privacy``."""
    def nav_link(href: str, label: str, key: str) -> str:
        cls = ' class="active"' if active == key else ""
        return f'<a href="{href}"{cls}>{label}</a>'

    cls = "ed-main home-main" if home_mode else "ed-main"
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
        f'{ICON_LINKS}<style>{style}{EXTRA_STYLE}</style></head><body>'
        '<div class="ed-shell">'
        '<header class="ed-nav">'
        f'<a class="brand-link" href="/">{BRAND_26}<span>YouTube Short Copilot</span></a>'
        '<nav class="nav-links" aria-label="Primary">'
        f'{nav_link("/docs", "How it works", "docs")}'
        f'{nav_link("/privacy", "Privacy", "privacy")}'
        f'<a href="{SOURCE_URL}">GitHub</a>'
        '</nav></header>'
        f'<main class="{cls}">{main_html}</main>'
        f'</div>{extra_body}</body></html>'
    )


def home_body(base_url: str, cfg) -> str:
    """Minimal open-canvas landing page served at ``/`` (including on ``shortscopilot.me``)."""
    mcp = html.escape(base_url.rstrip("/") + "/mcp") if base_url else "/mcp"
    return (
        '<div class="home-split">'
        '<div>'
        '<h1 class="home-title">Check your Short before you post</h1>'
        '<p class="lede">Catch slow openings, dead endings, and likely viewer reactions in Claude.</p>'
        '<div class="mcp-strip">'
        f'<span class="mcp-url mono">{mcp}</span>'
        f'<button type="button" class="copy-btn" data-copy="{mcp}" aria-label="Copy connector URL" title="Copy">'
        f'{ICON_COPY}{ICON_CHECK}</button>'
        '</div>'
        '<p class="ed-note">Claude &rarr; Settings &rarr; Connectors &middot; <a href="/docs">Setup guide</a></p>'
        '</div>'
        '<section aria-label="Sample output">'
        '<svg viewBox="0 0 360 112" width="100%" height="112" role="img" aria-label="Predicted curve vs channel baseline">'
        '<line x1="26" y1="14" x2="352" y2="14" stroke="rgba(26,34,56,.08)" stroke-dasharray="3 4"/>'
        '<line x1="26" y1="48" x2="352" y2="48" stroke="rgba(26,34,56,.08)" stroke-dasharray="3 4"/>'
        '<line x1="26" y1="82" x2="352" y2="82" stroke="rgba(26,34,56,.08)" stroke-dasharray="3 4"/>'
        '<text x="0" y="17" fill="#677084" font-size="10" font-family="ui-monospace,Menlo,monospace">100</text>'
        '<text x="6" y="51" fill="#677084" font-size="10" font-family="ui-monospace,Menlo,monospace">50</text>'
        '<text x="12" y="85" fill="#677084" font-size="10" font-family="ui-monospace,Menlo,monospace">0</text>'
        '<path d="M30 14 C92 20, 162 36, 232 50 C282 58, 318 64, 348 68" fill="none" stroke="rgba(26,34,56,.26)" stroke-width="1.8" stroke-dasharray="5 5"/>'
        '<path d="M30 12 C92 15, 158 32, 212 56 C252 74, 298 81, 348 85" fill="none" stroke="#f97316" stroke-width="2.4" stroke-linecap="round"/>'
        '<circle cx="212" cy="56" r="4.5" fill="#f7f8fb" stroke="#f97316" stroke-width="2.4"/>'
        '<text x="30" y="102" fill="#677084" font-size="10" font-family="ui-monospace,Menlo,monospace">0:00</text>'
        '<text x="200" y="102" fill="#c2410c" font-size="10" font-weight="600" font-family="ui-monospace,Menlo,monospace">0:14</text>'
        '<text x="326" y="102" fill="#677084" font-size="10" font-family="ui-monospace,Menlo,monospace">0:24</text>'
        '</svg>'
        '<div class="rep-rows">'
        '<div class="rep-row"><span>Opening</span><b class="good">Above typical</b></div>'
        '<div class="rep-row"><span>Middle</span><b>Typical</b></div>'
        '<div class="rep-row"><span>Ending</span><b class="bad">Below typical</b></div>'
        '</div></section></div>'
        '<section class="steps-strip" aria-label="Workflow">'
        '<div class="step-item"><span class="step-k mono">01 Connect</span>'
        '<p>Add the connector URL in Claude and sign in with Google.</p></div>'
        '<div class="step-item"><span class="step-k mono">02 Upload</span>'
        f'<p>Send an {cfg.MIN_DURATION_S:g}&ndash;{cfg.MAX_DURATION_S:g}s draft through a one-time link. The video is deleted right after.</p></div>'
        '<div class="step-item"><span class="step-k mono">03 Publish plan</span>'
        '<p>Get a retention graph, drop-off timestamps, edits, and viewer themes.</p></div>'
        '</section>'
    )


def home_response(base_url: str, cfg, style: str, security_headers: dict) -> Response:
    """HTTP response for ``GET /`` with icon links, external ``/copy.js``, and hardened CSP."""
    body = editorial_page(
        "YouTube Short Copilot",
        "home",
        home_body(base_url, cfg),
        style,
        home_mode=True,
        extra_body='<script src="/copy.js" defer></script>',
    )
    return _html_response(body, security_headers, script_src="'self'")


def _html_response(body: str, security_headers: dict, *, script_src: str | None = None, img_src: str = "'self'") -> Response:
    headers = {**security_headers, "Cache-Control": "public, max-age=3600"}
    csp = f"default-src 'none'; img-src {img_src}" + (f"; script-src {script_src}" if script_src else "")
    headers["Content-Security-Policy"] = headers["Content-Security-Policy"].replace("default-src 'none'", csp)
    return Response(body, media_type="text/html; charset=utf-8", headers=headers)


def docs_body(base_url: str, cfg) -> str:
    mcp = html.escape(base_url.rstrip("/") + "/mcp")
    containers = _format_containers(cfg.ALLOWED_CONTAINERS)
    return (
        '<article class="ed-article">'
        '<h1>How YouTube Short Copilot works</h1>'
        '<p class="lede">Checks a draft Brawl Stars YouTube Short in Claude before you post.</p>'
        '<h2>What it returns</h2>'
        '<ul>'
        '<li>Retention graph and opening, middle, and ending verdicts vs. Shorts of the same length.</li>'
        '<li>Likely drop-off timestamps with reasons, plus expected rewatch level.</li>'
        '<li>Closest past Shorts, their real comments, and a simulated audience brief.</li>'
        '<li>A swarm of AI agents: 21 simulated viewers and five critics, boiled down to at most three fixes.</li>'
        '</ul>'
        '<h2>Connect</h2>'
        '<ul>'
        f'<li>In Claude, open Settings &rarr; Connectors &rarr; Add custom connector and enter <code>{mcp}</code>.</li>'
        '<li>Sign in with Google on first use (owner-approved), then ask Claude to check a draft.</li>'
        '</ul>'
        '<h2>Limits</h2>'
        '<ul>'
        f'<li>Upload the video there ({containers}; {cfg.MIN_DURATION_S:g} to {cfg.MAX_DURATION_S:g} seconds; vertical or square; '
        f'up to {cfg.MAX_UPLOAD_BYTES // (1024 * 1024)} MB). Links work once and expire in {cfg.UPLOAD_TTL_S // 60} minutes.</li>'
        f'<li>{cfg.DRAFTS_PER_DAY} free drafts a day, or unlimited with your own Gemini key (never stored).</li>'
        '<li>Runs on the owner&rsquo;s machine; shows offline when it is off.</li>'
        '</ul>'
        '<h2>Tools</h2>'
        '<table class="ed-table"><thead><tr><th>Tool</th><th>Returns</th></tr></thead><tbody>'
        '<tr><td><code>start_draft</code></td><td>Draft id and one-time upload link</td></tr>'
        '<tr><td><code>get_draft_status</code></td><td>Waiting, processing, done, or failed</td></tr>'
        '<tr><td><code>get_retention</code></td><td>Retention curve image, segment verdicts, drop moments, rewatch level</td></tr>'
        '<tr><td><code>get_similar_shorts</code></td><td>Closest past Shorts and top comments</td></tr>'
        '<tr><td><code>get_audience_brief</code></td><td>Draft summary and comment themes</td></tr>'
        '<tr><td><code>get_swarm_review</code></td><td>Ranked fixes, critics, and simulated viewers, shown as a room in the chat</td></tr>'
        '<tr><td><code>show_full_data</code></td><td>The page with all the data</td></tr>'
        '</tbody></table>'
        '</article>'
    )


def privacy_body(contact: str | None, cfg) -> str:
    result_days = cfg.RESULT_TTL_S // 86400
    return (
        '<article class="ed-article">'
        '<h1>Privacy policy</h1>'
        f'<p class="lede">YouTube Short Copilot &middot; Updated {UPDATED}</p>'
        '<h2>Account</h2>'
        '<ul>'
        '<li>Google sign-in stores your id, email, name, approval status, and timestamps; new signups email the owner.</li>'
        '<li>Requests basic profile and email only &mdash; no access to YouTube, Gmail, or Drive.</li>'
        '<li>Claude access tokens are stored as one-way hashes.</li>'
        '</ul>'
        '<h2>Videos</h2>'
        '<ul>'
        '<li>Uploaded videos are sent to the Gemini API, where several AI agents review them, and deleted from both the server and Gemini when done.</li>'
        f'<li>Results are kept for {result_days} days, then deleted. They include up to 120 small still pictures of the video, so the review can show it in Claude.</li>'
        '<li>Free drafts use the paid Gemini API (not used for training); own-key runs are never stored or logged.</li>'
        '</ul>'
        '<h2>Logs &amp; services</h2>'
        '<ul>'
        '<li>Logs keep time, user id, route/tool, outcome, and cost &mdash; never videos, links, or keys.</li>'
        '<li>Services involved: Google (sign-in, Gemini), Cloudflare (tunnel), Anthropic (Claude).</li>'
        '</ul>'
        '<h2>Delete your data</h2>'
        f'<p>Remove the connector in Claude anytime, or {_contact(contact)}.</p>'
        '</article>'
    )


def demo_route(security_headers: dict, on_request: Callable[[Request, str], None] | None = None) -> Route:
    """GET ``/demo``: the swarm review room with hard-coded data (``swarm_demo``). Nothing is called or stored."""
    async def demo(request: Request) -> Response:
        from src.server.swarm_demo import demo_page

        if on_request:
            on_request(request, "/demo")
        page, hashes = demo_page()
        response = _html_response(page, security_headers, script_src=hashes, img_src="'self' data:")
        response.headers["Cache-Control"] = "no-cache"  # a changed demo shows at once
        return response

    return Route("/demo", demo, methods=["GET"])


def routes(base_url: str, cfg, style: str, security_headers: dict, contact: str | None,
           on_request: Callable[[Request, str], None] | None = None) -> list[Route]:
    """GET ``/docs`` and ``/privacy``. ``on_request(request, route)`` lets the app log them."""
    docs_html = editorial_page("How YouTube Short Copilot works", "docs", docs_body(base_url, cfg), style)
    privacy_html = editorial_page("Privacy policy - YouTube Short Copilot", "privacy", privacy_body(contact, cfg), style)

    async def docs(request: Request) -> Response:
        if on_request:
            on_request(request, "/docs")
        return _html_response(docs_html, security_headers)

    async def privacy(request: Request) -> Response:
        if on_request:
            on_request(request, "/privacy")
        return _html_response(privacy_html, security_headers)

    return [Route("/docs", docs, methods=["GET"]), Route("/privacy", privacy, methods=["GET"]),
            demo_route(security_headers, on_request)]
