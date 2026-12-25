"""The swarm review inside Claude's chat: two pages Claude shows in a sandboxed frame (MCP Apps extension).

    get_swarm_review   -> ``room``    the playable audience and the critics (``assets/swarm_room.html``)
    show_full_data     -> ``report``  all the data, under Claude's answer (``assets/swarm_report.html``)

Both are the same files as ``/demo``, with ``assets/swarm_app.js`` in place of the demo's hard-coded data. The page holds no review: Claude
hands it the tool's result, and it fetches the film through ``get_room_data``, a tool that only the page may call. A tool result may have
about 150,000 characters, so the film comes in parts. The pages have no network access and need none.

A page's address contains a hash of its content, so a changed page is never served from a cache. Any hash is answered with
the current page, so old chats keep working.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import mcp_types as types

ASSETS = Path(__file__).parent / "assets"
EXTENSION, MIME = "io.modelcontextprotocol/ui", "text/html;profile=mcp-app"
KINDS = {"room": ("swarm_room.html", "Simulated audience and critics"), "report": ("swarm_report.html", "The full data")}
URI = re.compile(r"ui://short-copilot/[0-9a-f]{8}/(room|report)\.html")
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>@@title@@</title>
<style>:root{color-scheme:light dark}body{margin:0;background:transparent;font:400 15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}#note{margin:0;padding:14px 2px;color:light-dark(#5b6478,#b3b6bd)}[hidden]{display:none!important}</style></head>
<body><p id="note" role="status">Bringing in the audience\u2026</p>@@page@@<script>@@app@@</script></body></html>"""


@lru_cache(maxsize=None)
def page(kind: str) -> str:
    read = lambda name: (ASSETS / name).read_text(encoding="utf-8")  # noqa: E731
    name, title = KINDS[kind]
    body = read(name).replace("@@bots@@", read("swarm_bots.js")).replace(f'<section class="{kind}"', f'<section hidden class="{kind}"', 1)
    return PAGE.replace("@@title@@", title).replace("@@page@@", body).replace("@@app@@", read("swarm_app.js").replace("@@kind@@", kind))


def uri(kind: str) -> str:
    return f"ui://short-copilot/{hashlib.sha256(page(kind).encode()).hexdigest()[:8]}/{kind}.html"


def tool_meta(kind: str) -> dict:
    return {"ui": {"resourceUri": uri(kind)}}


ONLY_THE_PAGE = {"ui": {"visibility": ["app"]}}
RESOURCE_META = {"ui": {"prefersBorder": False}}


def resources() -> list[types.Resource]:
    return [types.Resource(uri=uri(k), name=k, title=title, mime_type=MIME, _meta=RESOURCE_META) for k, (_, title) in KINDS.items()]


def read(wanted: str) -> types.ReadResourceResult | None:
    m = URI.fullmatch(wanted)
    if m is None:
        return None
    return types.ReadResourceResult(contents=[types.TextResourceContents(uri=wanted, mime_type=MIME, text=page(m[1]), _meta=RESOURCE_META)])
