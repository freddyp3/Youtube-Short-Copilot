"""Traces: what is kept, what never is, and that a review and a front-to-home call each form one trace."""

import json
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.server import app as A, front, telemetry
from test_server_app import Env, client_of

SECRET = "s" * 40


@pytest.fixture(scope="module")
def provider():
    p = TracerProvider()
    trace.set_tracer_provider(p)             # once per process; module tracers made earlier follow it
    return p


@pytest.fixture
def spans(provider):
    out = InMemorySpanExporter()
    processor = SimpleSpanProcessor(telemetry.Clean(out, A.TOOLS))
    provider.add_span_processor(processor)
    yield out
    processor.shutdown()


def test_spans_never_hold_ids_tokens_arguments_or_names_chosen_by_the_caller(tmp_path, spans):
    env = Env(tmp_path)
    with client_of(env) as c:
        start = env.call(c, "start_draft")
        env.call(c, "get_retention", {"draft_id": start["draft_id"], "wait_s": 0})
        env.rpc(c, "tools/call", {"name": "my secret tool", "arguments": {}})
        env.rpc(c, "tools/list", headers=env.auth("wrong-token-value"))
        c.get("/nothing/here?secret=1")
        c.get("/health")
    done = spans.get_finished_spans()
    text = "\n".join(s.to_json() for s in done)
    for bad in (env.token, env.token_id, start["draft_id"], start["upload_url"].rsplit("/", 1)[1], "my secret", "wrong-token", "nothing/here", "secret=1", "/health"):
        assert bad not in text, bad
    names = {s.name for s in done}
    assert {"POST /mcp", "tools/call start_draft", "tools/call get_retention", "tools/call unknown"} <= names
    tool = next(s for s in done if s.name == "tools/call get_retention")
    assert tool.attributes["so.outcome"] == "waiting_for_upload"


def test_texts_of_errors_are_dropped(provider, spans):
    with pytest.raises(RuntimeError):
        with trace.get_tracer("t").start_as_current_span("broken"):
            raise RuntimeError("key AIza-secret at /Users/x")
    (s,) = spans.get_finished_spans()
    assert not s.status.is_ok and s.events == () and "AIza" not in s.to_json() and "/Users" not in s.to_json()


def test_tracing_is_off_without_a_destination():
    assert telemetry.setup({}) == []


def test_the_trace_file_is_private_rotates_and_can_be_summarised(tmp_path, provider, capsys):
    path = tmp_path / "run" / "traces.jsonl"
    f = telemetry.TraceFile(path, max_bytes=600)
    p = TracerProvider()
    p.add_span_processor(SimpleSpanProcessor(telemetry.Clean(f)))
    t = p.get_tracer("t")
    for _ in range(4):
        with t.start_as_current_span("outer"):
            with t.start_as_current_span("inner"):
                pass
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and path.with_name("traces.jsonl.1").exists() and path.stat().st_size <= 600
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert telemetry.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "outer" in out and "slowest trace" in out and len(rows) >= 1
    assert telemetry.main([str(tmp_path / "none")]) == 1


class Home(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    peers, bodies, drop = [], [], 0

    def do_POST(self):
        cls = type(self)
        cls.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        cls.peers.append(self.client_address[1])
        if cls.drop:
            cls.drop -= 1
            self.close_connection = True
            return
        out = json.dumps({"result": {"content": [{"type": "text", "text": "{\"status\":\"done\"}"}]}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.send_header("Set-Cookie", "who=someone; Path=/")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def home():
    Home.peers, Home.bodies, Home.drop = [], [], 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Home)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield front.Upstream(f"http://127.0.0.1:{srv.server_port}", SECRET)
    srv.shutdown()
    srv.server_close()


def test_the_front_keeps_its_connection_and_passes_its_trace_on(home, provider):
    with trace.get_tracer("t").start_as_current_span("front") as span:
        for _ in range(3):
            assert home.call("u_00000000", "get_retention", {})[0] == {"status": "done"}
        trace_id = f"{span.get_span_context().trace_id:032x}"
    assert len(set(Home.peers)) == 1 and not home._session.cookies
    assert trace_id in Home.bodies[-1]["params"]["_meta"]["traceparent"]


@pytest.mark.parametrize("tool, sent, answered", [("get_retention", 2, True), ("start_draft", 1, False), ("add_trends", 1, False)])
def test_a_dropped_connection_is_tried_again_only_for_calls_that_change_nothing(home, tool, sent, answered):
    Home.drop = 1
    assert (home.call("u_00000000", tool, {}) is not None) is answered and len(Home.bodies) == sent
