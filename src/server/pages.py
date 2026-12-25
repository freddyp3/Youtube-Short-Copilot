"""Public landing page (``/``) and information pages (``/docs``, ``/privacy``).

Every statement on these pages describes what the code does; change the page when the behaviour changes. The
contact address comes from ``SO_CONTACT_EMAIL`` (environment or .env) so it is never written into the repository;
without it the pages point at the GitHub issues of the project instead.
"""

from __future__ import annotations

import hashlib
import html
from collections.abc import Callable
from pathlib import Path

from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

UPDATED = "2026-12-24"
SOURCE_URL = "https://github.com/freddyp3/Youtube-Short-Copilot"

def brand(size: int) -> str:
    """The logo inside a page: one of the swarm's viewers, with a play button for an eye (``assets/icon.svg``)."""
    return (Path(__file__).parent / "assets" / "icon.svg").read_text(encoding="utf-8").strip().replace(
        '<svg xmlns="http://www.w3.org/2000/svg"', f'<svg width="{size}" height="{size}" aria-hidden="true"', 1)


BRAND_26 = brand(26)

# ?v= goes up when the logo changes: browsers keep an old tab icon for a very long time
ICON_LINKS = (
    '<link rel="icon" href="/favicon.ico?v=3" sizes="any">'
    '<link rel="icon" href="/icon.svg?v=3" type="image/svg+xml">'
    '<link rel="apple-touch-icon" href="/apple-touch-icon.png?v=3">'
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

ICON_HEART = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 21C5 15.5 2 12 2 8a5 5 0 0 1 10-1.5A5 5 0 0 1 22 8c0 4-3 7.5-10 13z"/></svg>'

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
    b"(function(){var f=document.getElementById('demo');if(!f)return;document.documentElement.classList.add('js');"
    b"function fit(){var d=f.contentDocument,m=d&&d.querySelector('main');if(!m)return;d.documentElement.classList.add('fits');"
    b"new ResizeObserver(function(){f.style.height=Math.ceil(m.getBoundingClientRect().height)+'px';}).observe(m);}"
    b"f.addEventListener('load',fit);"
    b"var parts=[].slice.call(document.querySelectorAll('.reveal')),busy=false,going=false;"
    b"function step(){busy=false;var h=innerHeight;parts.forEach(function(e){var top=e.offsetTop,p=e.offsetParent;while(p){top+=p.offsetTop;p=p.offsetParent;}"
    b"var u=(h*.96-(top-scrollY))/(h*.34);u=Math.max(0,Math.min(1,u));if(e.now!==1&&u!==e.now){e.now=Math.max(e.now||0,u);e.style.setProperty('--in',(e.now*e.now*(3-2*e.now)).toFixed(3));}"
    b"if(e===f){if(top-scrollY<h*2&&!f.src)f.src=f.getAttribute('data-src');var w=f.contentWindow;if(u>.75&&!going&&w&&w.room){going=true;w.room.play();}}});}"
    b"function ask(){if(!busy){busy=true;requestAnimationFrame(step);}}"
    b"addEventListener('scroll',ask,{passive:true});addEventListener('resize',ask);f.addEventListener('load',function(){setTimeout(ask,300);setTimeout(ask,1200);});ask();})();"
)

BOTS = ("impatient", "newbie", "gamer", "casual", "laugh", "doubter", "fan", "hook", "pacing", "ending", "sound", "community", "referee")
BOT_STYLE = (
    ".bots{display:flex;align-items:flex-end;justify-content:center;pointer-events:none}"
    ".bot{--w:88px;flex:none;width:var(--w);height:calc(var(--w)*.95);margin:0 -7px;background:0 0/calc(var(--w)*18) 100% no-repeat;animation:bot 1.72s steps(18) infinite}"
    "@keyframes bot{to{background-position-x:calc(var(--w)*-18)}}.bot.hop{animation:bot 1.72s steps(18) infinite,hop 1.1s ease-in-out infinite}"
    "@keyframes hop{0%,55%,100%{translate:0 0}28%{translate:0 -14px}}"
    + "".join(f".b-{b}{{background-image:url(/bots/{b}.webp)}}" for b in BOTS)
    + "@media (prefers-reduced-motion:reduce){.bot,.bot.hop{animation:none}}"
)


def bots(*who: str, size: int = 88, hop: bool = False, cls: str = "") -> str:
    """A row of the swarm's characters. Decoration only, so screen readers skip it. Everyone starts at a different moment."""
    return f'<div class="bots {cls}" aria-hidden="true">' + "".join(
        f'<i class="bot b-{w}{" hop" if hop else ""}" style="--w:{size}px;animation-delay:-{i * .37 % 1.7:.2f}s"></i>' for i, w in enumerate(who)) + "</div>"


# in the scripts' addresses, so a browser never runs yesterday's script with today's page
ASSET_VERSION = hashlib.sha256(COPY_JS + b"".join((Path(__file__).parent / "assets" / n).read_bytes() for n in ("swarm_bots.js", "swarm_living.js"))).hexdigest()[:8]
EXTRA_STYLE = (
    # the phone stands on the line above the steps; the bots (swarm_living.js) walk on that line, on the phone and on the address box
    ".ed-shell{transition:opacity .28s ease-out}.arriving .ed-shell{opacity:0}#world{position:absolute;left:0;top:0;pointer-events:none;z-index:5}body.over{cursor:grab}body.held{cursor:grabbing;user-select:none;-webkit-user-select:none}.home-split{grid-template-columns:minmax(0,1fr) 264px;gap:80px;align-items:end}.home-split>div:first-child{padding-bottom:142px}.home-title{text-wrap:balance}.home-main .lede{max-width:min(25rem,calc(100% - 76px))}.steps-strip{margin-top:0}.phone{position:relative;width:264px;height:552px;border-radius:45px;background:#0c0d10;padding:9px;box-shadow:0 0 0 2px #3b3f49,0 24px 50px -18px rgba(26,34,56,.45);transform-origin:50% 100%}.phone:before,.phone:after{content:\"\";position:absolute;width:3px;background:#3b3f49;border-radius:2px}.phone:before{left:-4px;top:120px;height:46px}.phone:after{right:-4px;top:140px;height:70px}.screen{position:relative;width:100%;height:100%;border-radius:37px;overflow:hidden;background:#000;user-select:none;-webkit-user-select:none;touch-action:manipulation}.screen video{width:100%;height:100%;object-fit:cover;display:block}.ph-island{position:absolute;top:10px;left:50%;width:78px;height:22px;margin-left:-39px;border-radius:12px;background:#000}.ph-bar{position:absolute;left:0;bottom:0;height:3px;background:#ff3d3d;width:0}.ph-fast{position:absolute;top:44px;left:50%;translate:-50% 0;background:rgba(0,0,0,.6);color:#fff;font-size:12px;font-weight:600;padding:4px 10px;border-radius:20px;opacity:0;transition:opacity .2s}.ph-fast.on{opacity:1}.ph-like{position:absolute;right:6px;bottom:80px;border:0;background:none;padding:6px;color:#fff;font:600 12px system-ui;text-align:center;cursor:pointer;transition:transform .15s}.ph-like:active{transform:scale(.82)}.ph-like:focus-visible{outline:2px solid #fff;border-radius:10px}.ph-like svg{display:block;width:30px;height:30px;margin:auto;fill:#fff;transition:fill .2s}.ph-like.on svg{fill:#ff3d5a}.ph-heart{position:absolute;width:84px;height:84px;fill:#ff3d5a;left:50%;top:44%;margin:-42px;pointer-events:none}.home-demo{display:block;width:100%;height:1500px;border:0}"
    ".story{margin-top:72px;padding-top:64px;border-top:1px solid var(--line)}.story-lead{margin:0 auto;font-size:30px;line-height:1.15;font-weight:600;letter-spacing:-.025em;text-align:center}"
    ".story-me{display:table;margin:56px 0 0 auto;max-width:260px;background:#e9ecf4;border-radius:20px;padding:8px}.story-me img{display:block;width:100%;height:auto;border-radius:14px}"
    ".story p{margin:0;font-size:17px;line-height:1.5;color:var(--ink)}.story-me p{padding:10px 8px 6px}.story-it{position:relative;margin:48px 0 40px;min-height:26px}"
    ".dots{position:absolute;left:0;top:9px;display:flex;gap:6px;opacity:0}.dots i{width:8px;height:8px;border-radius:50%;background:#8a93a8;animation:dot 1s infinite}.dots i:nth-child(2){animation-delay:.15s}.dots i:nth-child(3){animation-delay:.3s}"
    "@keyframes dot{0%,60%,100%{transform:none}30%{transform:translateY(-6px)}}"
    # how far each part has come in (0 to 1) follows the scrolling itself; the script sets --in
    ".js .reveal{--in:0;opacity:var(--in);transform:translateY(calc((1 - var(--in))*48px)) scale(calc(.96 + var(--in)*.04));transform-origin:50% 0;will-change:transform,opacity}"
    ".js .story-me{transform-origin:100% 100%}.js .story-it{opacity:1;transform:none}.js .story-it p{opacity:clamp(0,calc((var(--in) - .55)*4),1);transform:translateY(calc((1 - var(--in))*14px))}"
    ".js .story-it .dots{opacity:clamp(0,min(calc(var(--in)*8),calc((.6 - var(--in))*8)),1)}"
    "@media (prefers-reduced-motion:reduce){.js .reveal{--in:1!important}.dots i{animation:none}}"
    "@media (max-width:760px){.home-split{grid-template-columns:minmax(0,1fr);gap:96px;justify-items:center}.home-split>div:first-child{padding:0;width:100%}.home-main .lede{max-width:none}.story-lead{font-size:25px}}"
    ""
    ".bye{margin:96px 0 24px;text-align:center}.bye h2{margin:18px 0 0;font-size:30px;font-weight:600;letter-spacing:-.025em}.bye .mcp-strip{max-width:26rem;margin:20px auto 0}"
    ".ed-main.home-main{padding-top:64px}@media (max-width:720px){.ed-main.home-main{padding-top:36px}.bye .bot{--w:64px!important;margin:0 -8px}}"
    ".guide{list-style:none;margin:16px 0 0;padding:0!important;display:grid;grid-template-columns:minmax(0,1fr);gap:14px;max-width:none}.guide li{display:grid;grid-template-columns:84px minmax(0,1fr);gap:18px;align-items:center;margin:0;"
    "max-width:none;background:var(--surface);border:1px solid var(--line);border-radius:18px;padding:16px 22px 16px 16px}.guide b{display:block;font-size:16px;color:var(--ink);font-weight:600}"
    ".guide .mcp-strip{max-width:26rem;margin:10px 0 0}.title-row{display:flex;align-items:flex-end;justify-content:space-between;gap:16px}"
    "@media (max-width:520px){.guide li{grid-template-columns:60px minmax(0,1fr);gap:12px;padding:14px}.guide .bot,.title-row .bot{--w:60px!important}.guide .mcp-strip{font-size:11.5px;padding-left:10px}}"
    ".diagram{display:block;width:100%;height:auto;margin:10px 0 4px;border-radius:8px}"
    ".brand-link span{white-space:nowrap}@media (max-width:440px){.brand-link span{display:none}}.nav-links a{white-space:nowrap}@media (max-width:520px){.nav-links{gap:16px}}"
)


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
                   home_mode: bool = False, extra_body: str = "", extra_head: str = "") -> str:
    """Shared light-only open-canvas wrapper for ``/``, ``/docs``, and ``/privacy``."""
    def nav_link(href: str, label: str, key: str) -> str:
        cls = ' class="active"' if active == key else ""
        return f'<a href="{href}"{cls}>{label}</a>'

    cls = "ed-main home-main" if home_mode else "ed-main"
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
        f'{ICON_LINKS}<style>{style}{BOT_STYLE}{EXTRA_STYLE}</style>{extra_head}</head><body>'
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


def _mcp_strip(mcp: str) -> str:
    """The connector address (already escaped) with its copy button. The page needs ``/copy.js``."""
    return (f'<div class="mcp-strip"><span class="mcp-url mono">{mcp}</span>'
            f'<button type="button" class="copy-btn" data-copy="{mcp}" aria-label="Copy connector URL" title="Copy">{ICON_COPY}{ICON_CHECK}</button></div>')


def home_body(base_url: str, cfg) -> str:
    """Minimal open-canvas landing page served at ``/`` (including on ``shortscopilot.me``)."""
    mcp = html.escape(base_url.rstrip("/") + "/mcp") if base_url else "/mcp"
    return (
        '<div class="home-split">'
        '<div>'
        '<h1 class="home-title">Check your Short before you post</h1>'
        '<p class="lede">Statistical models trained on real retention curves predict where viewers leave. Then a swarm of AI agents plays your audience, reviews the video and tells you what to fix.</p>'
        f'{_mcp_strip(mcp)}'
        '<p class="ed-note">Claude &rarr; Settings &rarr; Connectors &middot; <a href="/docs">Setup guide</a></p>'
        '</div>'
        '<div class="phone"><div class="screen"><video src="/short.mp4" poster="/short.jpg" muted autoplay loop playsinline aria-label="A Brawl Stars Short"></video><div class="ph-island"></div><div class="ph-fast">2x</div>'
        f'<button type="button" class="ph-like" aria-label="Like">{ICON_HEART}<span>Like</span></button><div class="ph-bar"></div></div></div>'
        '</div>'
        '<canvas id="world" aria-hidden="true"></canvas>'
        '<section class="steps-strip" aria-label="Workflow">'
        f'<div class="step-item"><span class="step-k mono">01 Connect</span>'
        '<p>Add the connector URL in Claude and sign in with Google.</p></div>'
        f'<div class="step-item"><span class="step-k mono">02 Upload</span>'
        f'<p>Send an {cfg.MIN_DURATION_S:g}&ndash;{cfg.MAX_DURATION_S:g}s draft through a one-time link. The video is deleted right after.</p></div>'
        f'<div class="step-item"><span class="step-k mono">03 Fix</span>'
        '<p>See who swipes away and when, what the critics say, and what to change.</p></div>'
        '</section>'
        '<section class="story" id="story" aria-label="Demo">'
        '<h2 class="story-lead reveal">See what a review looks like</h2>'
        '<div class="story-me reveal"><img src="/clip.jpg" width="320" height="326" alt="A raw Brawl Stars clip"><p>Is my Short ready to post?</p></div>'
        '<div class="story-it reveal"><span class="dots" aria-hidden="true"><i></i><i></i><i></i></span><p>I\u2019ll send in a swarm of AI agents to watch it first.</p></div>'
        '<iframe class="home-demo reveal" id="demo" data-src="/demo?embed" title="Demo: a swarm reviews a Brawl Stars Short"></iframe>'
        '<noscript><p><a href="/demo">Watch the demo</a></p></noscript></section>'
        f'<section class="bye reveal">{bots("impatient", "newbie", "fan", "casual", "laugh", "gamer", "doubter", size=96, hop=True)}'
        '<h2>Your Short is next</h2>'
        f'{_mcp_strip(mcp)}'
        '<p class="ed-note"><a href="/docs">Setup guide</a></p></section>'
    )


def home_response(base_url: str, cfg, style: str, security_headers: dict) -> Response:
    """HTTP response for ``GET /`` with icon links, external ``/copy.js``, and hardened CSP."""
    body = editorial_page(
        "YouTube Short Copilot",
        "home",
        home_body(base_url, cfg),
        style,
        home_mode=True,
        # in the head on purpose: the page waits for the bots, so that everything appears together (swarm_living.js)
        extra_head=f'<link rel="preload" as="image" href="/short.jpg"><script src="/scene.js?v={ASSET_VERSION}"></script>',
        extra_body=f'<script src="/copy.js?v={ASSET_VERSION}" defer></script>',
    )
    return _html_response(body, security_headers, script_src="'self'")


def _html_response(body: str, security_headers: dict, *, script_src: str | None = None, img_src: str = "'self'") -> Response:
    headers = {**security_headers, "Cache-Control": "no-cache"}            # a changed page, or a new icon address in it, shows at once
    frame = "; frame-src 'self'" if script_src == "'self'" else ""          # the landing page shows the demo in a frame
    csp = f"default-src 'none'{frame}; img-src {img_src}" + (f"; media-src 'self'; script-src {script_src}" if script_src else "")
    headers["Content-Security-Policy"] = headers["Content-Security-Policy"].replace("default-src 'none'", csp)
    return Response(body, media_type="text/html; charset=utf-8", headers=headers)


def docs_body(base_url: str, cfg) -> str:
    mcp = html.escape(base_url.rstrip("/") + "/mcp")
    containers = _format_containers(cfg.ALLOWED_CONTAINERS)
    return (
        '<article class="ed-article">'
        f'<div class="title-row"><h1>How YouTube Short Copilot works</h1>{bots("pacing", "ending", size=80)}</div>'
        '<p class="lede">Checks a draft Brawl Stars YouTube Short in Claude before you post. <a href="/demo">Watch the demo</a>.</p>'
        '<h2 id="setup">Set it up in a minute</h2>'
        '<ol class="guide">'
        f'<li>{bots("newbie", size=84)}<div><b>1. Add the connector</b>In Claude, open Settings &rarr; Connectors &rarr; Add custom connector and paste{_mcp_strip(mcp)}</div></li>'
        f'<li>{bots("fan", size=84)}<div><b>2. Sign in with Google</b>Only your name and email, nothing from your YouTube channel. The owner lets new people in by hand, so the first time can take a little.</div></li>'
        f'<li>{bots("casual", size=84)}<div><b>3. Ask Claude</b>&ldquo;Is my Short ready to post?&rdquo; You get a link for the video, and the swarm starts watching.</div></li>'
        '</ol>'
        '<h2>What happens to a draft</h2>'
        '<img class="diagram" src="/architecture.png" width="1634" height="800" alt="A draft goes from Claude to the server. Gemini and FFmpeg describe it, trained models '
        'predict retention, a swarm of agents reviews it, and the review plays inside Claude.">'
        '<ul>'
        '<li><b>Describe.</b> Gemini writes down the video second by second; code measures cuts and length.</li>'
        '<li><b>Predict.</b> Models trained on 235 Shorts of one Brawl Stars channel predict how the opening, middle and ending hold viewers, and where they leave.</li>'
        '<li><b>Audience research.</b> Similar past Shorts, the real comments under them, and a web search by Claude for what the Brawl Stars community talks about right now.</li>'
        '<li><b>Simulate.</b> 21 AI viewers read the description and decide when to swipe. They are simulated, not real people.</li>'
        '<li><b>Review.</b> Five AI critics watch the video itself. A referee throws out fixes without evidence and ranks the rest.</li>'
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
        '<tr><td><code>add_trends</code></td><td>Takes what Claude found on the web, for the critics</td></tr>'
        '<tr><td><code>show_full_data</code></td><td>The page with all the data</td></tr>'
        '</tbody></table>'
        '</article>'
    )


def privacy_body(contact: str | None, cfg) -> str:
    result_days = cfg.RESULT_TTL_S // 86400
    return (
        '<article class="ed-article">'
        f'<div class="title-row"><h1>Privacy policy</h1>{bots("doubter", size=84)}</div>'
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
        embedded = "embed" in request.query_params
        # inside the landing page, which is always light. Only the landing page scrolls: the frame is as high as its content (flow-root counts the
        # last margin too), and neither the frame nor the chat in it catches the mouse wheel
        if embedded:
            page = page.replace("</head>", "<style>:root{color-scheme:light}body{background:transparent}main{max-width:none;padding:0}main>.me,main>.me+p{display:none}.card:first-of-type{margin-top:0}main{display:flow-root}html.fits,main .room .log{overflow:hidden}main .room .log{overscroll-behavior:auto}</style></head>", 1)
        response = _html_response(page, security_headers, script_src=hashes, img_src="'self' data:")
        if embedded:                                    # only this site itself may frame it
            response.headers["X-Frame-Options"] = "SAMEORIGIN"
            response.headers["Content-Security-Policy"] = response.headers["Content-Security-Policy"].replace("frame-ancestors 'none'", "frame-ancestors 'self'")
        response.headers["Cache-Control"] = "no-cache"  # a changed demo shows at once
        return response

    return Route("/demo", demo, methods=["GET"])


def routes(base_url: str, cfg, style: str, security_headers: dict, contact: str | None,
           on_request: Callable[[Request, str], None] | None = None) -> list[Route]:
    """GET ``/docs`` and ``/privacy``. ``on_request(request, route)`` lets the app log them."""
    docs_html = editorial_page("How YouTube Short Copilot works", "docs", docs_body(base_url, cfg), style, extra_body=f'<script src="/copy.js?v={ASSET_VERSION}" defer></script>')
    privacy_html = editorial_page("Privacy policy - YouTube Short Copilot", "privacy", privacy_body(contact, cfg), style)

    async def docs(request: Request) -> Response:
        if on_request:
            on_request(request, "/docs")
        return _html_response(docs_html, security_headers, script_src="'self'")

    async def privacy(request: Request) -> Response:
        if on_request:
            on_request(request, "/privacy")
        return _html_response(privacy_html, security_headers)

    return [Route("/docs", docs, methods=["GET"]), Route("/privacy", privacy, methods=["GET"]),
            demo_route(security_headers, on_request)]
