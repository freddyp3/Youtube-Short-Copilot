"""The swarm review room with hard-coded data: no Gemini call, no key, no upload, no database.

    ./venv/bin/python -m src.server.swarm_demo            # serves http://127.0.0.1:8770/demo
    ./venv/bin/python -m src.server.swarm_demo --out x.html

The same page is served at ``/demo`` by the server. ``assets/swarm_room.html`` is the playable room,
``assets/swarm_report.html`` the still page with all the data under Claude's message, ``assets/swarm_bots.js`` draws the
characters and ``assets/swarm_demo.json`` is the review it plays: a real one of the raw clip of a Short from 2024,
made once by ``src/evals/swarm_final.py``, which also lists the few details corrected by hand.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import re
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).parent / "assets"
SCRIPT = re.compile(r"<script>(.*?)</script>", re.S)
PLAYER = """
const film = document.getElementById("film"), said = document.getElementById("said");
const review = JSON.parse(document.getElementById("review").textContent);
const start = () => { window.room = swarmRoom(document.querySelector(".room"), review, film,
  { tag: review.tag, done: location.hash === "#done", onDone: () => { said.hidden = false; } });
  swarmReport(document.querySelector(".report"), review, film); };
said.onclick = e => { const at = e.target.dataset?.at; if (at) window.room.show(+at); };
if (film.complete) start(); else film.onload = start;  // not decode(): that can hang while the page is hidden
"""
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Swarm review demo - YouTube Short Copilot</title><link rel="icon" href="/icon.svg" type="image/svg+xml">
<style>:root{color-scheme:light dark}body{margin:0;background:light-dark(#faf9f5,#262624);color:light-dark(#191919,#efefec);font:400 16px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1060px;margin:0 auto;padding:24px 16px 64px}.me{display:table;max-width:85%;margin:0 0 20px auto;background:light-dark(#efeee8,#1b1b19);border-radius:12px;padding:10px 16px}
.card{margin:12px 0 24px}#said>:not(.card){max-width:70ch}#said>h2{font-size:22px;line-height:1.3;margin:28px 0 8px}#said>h3{font-size:17px;line-height:1.4;margin:22px 0 4px}#said>p{margin:0 0 10px}#said button{font:inherit;font-weight:inherit;color:inherit;background:none;border:0;padding:8px 4px;margin:-8px -4px;text-decoration:underline;text-decoration-thickness:2px;text-underline-offset:3px;cursor:pointer}</style></head>
<body><main><p class="me">I uploaded the draft. Is it ready to post?</p><p>I\u2019ll send in a swarm of AI agents to watch it first.</p>
<div class="card">@@room@@</div>
<div id="said" hidden>@@said@@<p>Here is all the data behind this:</p>
<div class="card">@@report@@</div></div></main>
<img id="film" alt="" hidden src="data:image/jpeg;base64,@@film@@">
<script id="review" type="application/json">@@review@@</script><script>@@player@@</script></body></html>
"""


TIME = re.compile(r"\b(\d):([0-5]\d)\b")


def link_times(text: str) -> str:
    """Escaped text in which every time like 0:17 is a button that shows that moment."""
    return TIME.sub(lambda m: f'<button type="button" data-at="{int(m[1]) * 60 + int(m[2])}">{m[0]}</button>', html.escape(text, quote=False))


def message_html(m: dict) -> str:
    """Claude's review: the verdict, the changes in order, what to keep. ``m`` is the ``message`` of ``swarm.engine.run_swarm``."""
    out = [f"<h2>{html.escape(m['title'], quote=False)}</h2>", f"<p>{link_times(m['intro'])}</p>"]
    for n, f in enumerate(m["fixes"], 1):
        at = "" if f["at_s"] is None else f' (<button type="button" data-at="{f["at_s"]:g}">{int(f["at_s"]) // 60}:{int(f["at_s"]) % 60:02d}</button>)'
        out += [f"<h3>{n}. {html.escape(f['title'], quote=False)}{at}</h3>", f"<p>{link_times(f['why'])}</p>"]
        out += [f"<p><strong>Do this:</strong> {link_times(f['do'])}</p>"] if f.get("do") else []
    return "\n".join([*out, "<h3>What I would keep</h3>", f"<p>{link_times(m['keep'])}</p>", f"<p>{link_times(m['close'])}</p>\n"])


@lru_cache(maxsize=1)
def demo_page() -> tuple[str, str]:
    """The page with the hard-coded review."""
    return page_for(json.loads((ASSETS / "swarm_demo.json").read_text(encoding="utf-8")))


def page_for(data: dict, film_jpg: bytes | None = None) -> tuple[str, str]:
    """(html, script-src value) for one review with its ``message``. The inline scripts are allowed by their hashes, nothing else
    may run. Every text is escaped here or set as plain text by the room. ``film_jpg`` is the sheet of frames ``data["film"]`` describes,
    default the demo's."""
    read = lambda name: (ASSETS / name).read_text(encoding="utf-8")  # noqa: E731
    review = json.dumps({k: v for k, v in data.items() if k != "message"}, ensure_ascii=False).replace("<", "\\u003c")
    film = base64.b64encode(film_jpg or (ASSETS / "swarm_demo_film.jpg").read_bytes()).decode()
    page = PAGE
    for key, value in {"room": read("swarm_room.html"), "report": read("swarm_report.html"), "bots": read("swarm_bots.js"),
                       "player": PLAYER, "film": film}.items():
        page = page.replace(f"@@{key}@@", value)
    # the review's own words go in last and in one pass, so nothing written in them is taken for a placeholder
    texts = {"said": message_html(data["message"]), "review": review}
    page = re.sub("@@(said|review)@@", lambda m: texts[m[1]], page)
    hashes = [base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() for s in SCRIPT.findall(page)]
    return page, " ".join(f"'sha256-{h}'" for h in hashes)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--out", type=Path, help="write the page to a file instead of serving it")
    a = p.parse_args(argv)
    if a.out:
        a.out.write_text(demo_page()[0], encoding="utf-8")
        return 0
    import uvicorn
    from starlette.applications import Starlette

    from src.server.app import SECURITY_HEADERS
    from src.server.pages import demo_route
    print(f"http://127.0.0.1:{a.port}/demo")
    uvicorn.run(Starlette(routes=[demo_route(SECURITY_HEADERS)]), host="127.0.0.1", port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
