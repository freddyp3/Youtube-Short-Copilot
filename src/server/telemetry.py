"""OpenTelemetry traces of the server: where the time of a tool call or a review goes.

    SO_TRACE_FILE=path                     write finished spans to this file, one JSON object per line (bin/serve sets it)
    OTEL_EXPORTER_OTLP_ENDPOINT=url        send them to an OpenTelemetry collector (OTLP over HTTP), e.g. a local Jaeger
    ./venv/bin/python -m src.server.telemetry data/server/run/traces.jsonl       the times per span, and the slowest trace

Without either variable tracing is off and every span is a no-op. The code that is traced uses only the OpenTelemetry API
(``trace.get_tracer(...)``); this module is the one place that knows where spans go.

The MCP SDK makes a span for each request by itself and puts names chosen by the caller and texts of errors into it. The server's
rule is that no log holds an id, a token, a path, a key or a user's text, so spans go through ``Clean`` first: only the attributes
in ``ALLOWED`` are kept, names are checked against the known ones, and events (exception texts, tracebacks) are dropped.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import statistics
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from opentelemetry import trace

log = logging.getLogger("so.telemetry")

SERVICE = "youtube-short-copilot"
MAX_FILE_BYTES = 10 * 1024 * 1024
MCP_SCOPE = "mcp-python-sdk"
METHODS = frozenset({"initialize", "ping", "tools/list", "tools/call", "resources/list", "resources/read", "notifications/initialized"})
ALLOWED = frozenset({"mcp.method.name", "gen_ai.tool.name", "gen_ai.request.model", "error.type", "http.request.method", "http.route",
                     "http.response.status_code", "so.outcome", "so.cost_usd", "so.kept", "so.paid_by", "so.attempts", "so.duration_s"})
WORD = re.compile(r"[\w.:/{} -]{1,60}")
QUIET_ROUTES = ("/health", "/ready")
_provider = None


def in_context(fn: Callable) -> Callable:
    """``fn`` bound to the caller's current span, for a worker thread (thread pools do not carry it over)."""
    ctx = contextvars.copy_context()
    return lambda *a, **kw: ctx.run(fn, *a, **kw)


def _clean(span, tools: frozenset[str]):
    """A copy of ``span`` that is safe to keep, or None for one nobody needs."""
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.trace import Status

    attrs = {k: v for k, v in (span.attributes or {}).items()
             if k in ALLOWED and (isinstance(v, (bool, int, float)) or isinstance(v, str) and WORD.fullmatch(v))}
    if attrs.get("http.route") in QUIET_ROUTES:
        return None
    name = span.name
    if span.instrumentation_scope is not None and span.instrumentation_scope.name == MCP_SCOPE:
        if attrs.get("mcp.method.name") not in METHODS:
            attrs["mcp.method.name"] = "other"
        if "gen_ai.tool.name" in attrs and attrs["gen_ai.tool.name"] not in tools:
            attrs["gen_ai.tool.name"] = "unknown"
        name = " ".join(filter(None, (attrs["mcp.method.name"], attrs.get("gen_ai.tool.name"))))
    return ReadableSpan(name=name, context=span.context, parent=span.parent, resource=span.resource, attributes=attrs, events=(), links=(),
                        kind=span.kind, instrumentation_scope=span.instrumentation_scope, status=Status(span.status.status_code),
                        start_time=span.start_time, end_time=span.end_time)


class Clean:
    """A span exporter in front of another one that lets only safe spans through."""

    def __init__(self, inner, tools: Iterable[str] = ()):
        self.inner, self.tools = inner, frozenset(tools)

    def export(self, spans: Sequence):
        return self.inner.export([s for s in (_clean(s, self.tools) for s in spans) if s is not None])

    def shutdown(self) -> None:
        self.inner.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self.inner.force_flush(timeout_millis)


class TraceFile:
    """Spans as JSON lines in a file only the server's user can read. One older file (``.1``) is kept."""

    def __init__(self, path: Path | str, max_bytes: int = MAX_FILE_BYTES):
        self.path, self.max_bytes, self.lock = Path(path), max_bytes, threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    def export(self, spans: Sequence):
        from opentelemetry.sdk.trace.export import SpanExportResult

        lines = "".join(json.dumps({
            "trace": f"{s.context.trace_id:032x}", "span": f"{s.context.span_id:016x}", "parent": f"{s.parent.span_id:016x}" if s.parent else None,
            "name": s.name, "start": s.start_time / 1e9, "ms": round((s.end_time - s.start_time) / 1e6, 2),
            "error": not s.status.is_ok, **({"attrs": dict(s.attributes)} if s.attributes else {})}) + "\n" for s in spans)
        try:
            with self.lock:
                if self.path.exists() and self.path.stat().st_size + len(lines) > self.max_bytes:
                    self.path.replace(self.path.with_name(self.path.name + ".1"))
                with os.fdopen(os.open(self.path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as fh:
                    fh.write(lines)
        except OSError as e:
            log.warning("could not write traces class=%s", type(e).__name__)
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


def setup(env: Mapping[str, str], tools: Iterable[str] = ()) -> list[str]:
    """Switch tracing on as ``env`` says; returns where the spans go ([]: tracing is off). Called once, at start-up."""
    global _provider
    file = env.get("SO_TRACE_FILE", "").strip()
    otlp = env.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip() or env.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip()
    if not file and not otlp:
        return []
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider, sampling
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    exporters: dict[str, object] = {}
    if file:
        exporters["file"] = TraceFile(file)
    if otlp:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError:
            raise ValueError("OTEL_EXPORTER_OTLP_ENDPOINT needs the package opentelemetry-exporter-otlp-proto-http") from None
        exporters["otlp"] = OTLPSpanExporter()
    # always on: a caller must not be able to switch our tracing off with the flag in its own trace header
    provider = TracerProvider(resource=Resource({"service.name": SERVICE}), sampler=sampling.ALWAYS_ON)
    for exporter in exporters.values():
        provider.add_span_processor(BatchSpanProcessor(Clean(exporter, tools), schedule_delay_millis=1000))
    trace.set_tracer_provider(provider)
    _provider = provider
    return list(exporters)


def flush() -> None:
    """Write out what is still waiting. The server calls it when it stops, because a signal skips Python's exit handlers."""
    if _provider is not None:
        _provider.force_flush(3000)


# ------------------------------------------------------------------------------------------------- reading the file

def summary(rows: list[dict]) -> str:
    """The times of each kind of span, slowest first, then the tree of the slowest trace."""
    if not rows:
        return "no spans"
    by_name: dict[str, list[float]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r["ms"])
    out = [f"{'span':<40} {'n':>5} {'median ms':>10} {'p95 ms':>10} {'max ms':>10}"]
    for name, ms in sorted(by_name.items(), key=lambda kv: -statistics.median(kv[1])):
        ms = sorted(ms)
        out.append(f"{name[:40]:<40} {len(ms):>5} {statistics.median(ms):>10.1f} {ms[max(0, -(-95 * len(ms) // 100) - 1)]:>10.1f} {ms[-1]:>10.1f}")
    ids = {r["span"] for r in rows}
    top = max((r for r in rows if r["parent"] not in ids), key=lambda r: r["ms"])
    children: dict[str, list[dict]] = {}
    for r in rows:
        if r["trace"] == top["trace"]:
            children.setdefault(r["parent"], []).append(r)
    out.append("\nslowest trace (start and length in ms):")

    def show(r: dict, depth: int) -> None:
        out.append(f"{(r['start'] - top['start']) * 1000:>9.0f} {r['ms']:>9.0f}  {'  ' * depth}{r['name']}{'  FAILED' if r['error'] else ''}")
        for c in sorted(children.get(r["span"], []), key=lambda c: c["start"]):
            show(c, depth + 1)

    show(top, 0)
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m src.server.telemetry TRACE_FILE", file=sys.stderr)
        return 2
    try:
        text = Path(args[0]).read_text(encoding="utf-8")
    except OSError as e:
        print(f"cannot read {args[0]}: {e.strerror}", file=sys.stderr)
        return 1
    print(summary([json.loads(line) for line in text.splitlines() if line.strip()]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
