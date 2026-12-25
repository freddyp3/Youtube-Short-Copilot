"""Tests for gemini_client.py with a fully mocked genai client (no network)."""

import json
from types import SimpleNamespace

import pytest

from src.evals.hook_test import config as C
from src.evals.hook_test.gemini_client import (
    DailyQuotaExceeded, GeminiHookTester, estimate_call_cost, is_daily_quota,
    is_network_error, is_rate_limit, nominal_cost, retry_delay_s, sha256_file)

GOOD_JSON = json.dumps({
    "video_description": "desc", "analysis": "scratch pad",
    "p_strong": 0.8, "group": "strong", "confidence": "medium",
    "dropoff_timestamp_s": 7.0, "hook_verdict": "strong",
    "video_length_s_estimate": 21.0,
    "moments": [{"t_seconds": 1.0, "kind": "hook", "note": "x"}],
    "reasoning": "ok",
})


def fake_resp(text=GOOD_JSON, prompt=34000, resp=600, think=3000):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt, response_token_count=resp,
            thoughts_token_count=think, total_token_count=prompt + resp + think,
            cached_content_token_count=0),
    )


class FakeFiles:
    def __init__(self):
        self.uploads = []
        self._files = {}

    def upload(self, file, config=None):
        f = SimpleNamespace(name=f"files/{len(self.uploads)}", state="ACTIVE",
                            uri=f"gs://fake/{len(self.uploads)}",
                            display_name=getattr(config, "display_name", None),
                            mime_type=getattr(config, "mime_type", None))
        self.uploads.append((file, config))
        self._files[f.name] = f
        return f

    def get(self, name):
        if name not in self._files:
            raise KeyError(name)
        return self._files[name]


class FakeModels:
    def __init__(self, script):
        self.script = list(script)  # each item: resp or exception
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.script.pop(0) if self.script else fake_resp()
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, script=()):
        self.files = FakeFiles()
        self.models = FakeModels(script)


class Err429(Exception):
    code = 429


@pytest.fixture
def blind_file(tmp_path):
    p = tmp_path / "vAAA111.mp4"
    p.write_bytes(b"fakevideo")
    return p


class TestAnalyze:
    def test_ok_call(self, tmp_path, blind_file):
        t = GeminiHookTester(client=FakeClient([fake_resp()]),
                             uploads_path=tmp_path / "u.json", sleep=lambda s: 0)
        rec = t.analyze("vAAA111", blind_file, "prompt", 21.0)
        assert rec["status"] == "ok"
        assert rec["result"]["p_strong"] == 0.8
        # free tier: actual 0, nominal > 0
        assert rec["cost_usd_actual"] == 0.0
        assert rec["cost_usd_paid_equiv"] > 0

    def test_paid_tier_cost(self, tmp_path, blind_file):
        t = GeminiHookTester(client=FakeClient([fake_resp()]), tier="paid",
                             uploads_path=tmp_path / "u.json", sleep=lambda s: 0)
        rec = t.analyze("vAAA111", blind_file, "prompt", 21.0)
        exp = 34000 * 0.75 / 1e6 + 3600 * 3.75 / 1e6
        assert rec["cost_usd_actual"] == pytest.approx(exp, abs=1e-6)
        assert rec["cost_usd_actual"] == rec["cost_usd_paid_equiv"]

    def test_blinding(self, tmp_path, blind_file):
        fake = FakeClient([fake_resp()])
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json",
                             sleep=lambda s: 0)
        t.analyze("vAAA111", blind_file, "the prompt text", 21.0)
        _up_file, up_cfg = fake.files.uploads[0]
        assert up_cfg.display_name == "vAAA111"  # upload name is the blind id
        contents = fake.models.calls[0]["contents"]
        blob = json.dumps(contents, default=str)
        assert "vAAA111" not in blob  # no blind id leaks into the request
        title = "MY SECRET VIDEO TITLE"
        assert title not in blob and len(contents) == 2
        video_part, text_part = contents
        assert text_part == "the prompt text"
        assert video_part.video_metadata.fps == C.FPS
        assert str(video_part.media_resolution.level).endswith("HIGH")

    def test_resume_upload_cache(self, tmp_path, blind_file):
        fake = FakeClient([fake_resp(), fake_resp()])
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json",
                             sleep=lambda s: 0)
        t.upload_video("vAAA111", blind_file)
        t.upload_video("vAAA111", blind_file)  # cached, no second upload
        assert len(fake.files.uploads) == 1

    def test_upload_fails_immediately_on_failed_state(self, tmp_path, blind_file):
        fake = FakeClient()
        sleeps = []
        get_calls = []

        def upload_failed(file, config=None):
            f = SimpleNamespace(name="files/0", state="PROCESSING", uri="gs://fake/0")
            fake.files.uploads.append((file, config))
            fake.files._files[f.name] = f
            return f

        def get_failed(name):
            get_calls.append(name)
            return SimpleNamespace(name=name, state="FileState.FAILED", uri="gs://fake/0")

        fake.files.upload = upload_failed
        fake.files.get = get_failed
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json",
                             sleep=sleeps.append, poll_sleep=5.0)
        with pytest.raises(RuntimeError, match="processing FAILED"):
            t.upload_video("vAAA111", blind_file)
        assert len(get_calls) == 1 and sleeps == [5.0]

    def test_upload_retries_transient_errors_and_not_4xx(self, tmp_path, blind_file):
        fake = FakeClient()
        attempts = [0]
        orig_upload = fake.files.upload

        def flaky_upload(file, config=None):
            attempts[0] += 1
            if attempts[0] < 3:
                raise ConnectionError("reset")
            return orig_upload(file, config=config)

        fake.files.upload = flaky_upload
        waits = []
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json", sleep=waits.append)
        f = t.upload_video("vAAA111", blind_file)
        assert f.state == "ACTIVE" and attempts[0] == 3 and len(waits) == 2

        class Err400(Exception):
            code = 400

        fake2 = FakeClient()
        fake2.files.upload = lambda file, config=None: (_ for _ in ()).throw(Err400("bad request"))
        waits2 = []
        t2 = GeminiHookTester(client=fake2, uploads_path=tmp_path / "u2.json", sleep=waits2.append)
        with pytest.raises(Err400):
            t2.upload_video("vAAA111", blind_file)
        assert waits2 == []

    def test_build_contents_preserves_webm_mime_type(self, tmp_path):
        webm = tmp_path / "clip.webm"
        webm.write_bytes(b"webmbytes")
        fake = FakeClient([fake_resp()])
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json", sleep=lambda s: 0)
        rec = t.analyze("vWEBM", webm, "prompt", 12.0)
        assert rec["status"] == "ok"
        _up_file, up_cfg = fake.files.uploads[0]
        assert up_cfg.mime_type == "video/webm"
        video_part = fake.models.calls[0]["contents"][0]
        assert video_part.file_data.mime_type == "video/webm"
        fallback_contents = t._build_contents(SimpleNamespace(uri="gs://fake/9", name="files/9"), "p", C.FPS, C.MEDIA_RESOLUTION)
        assert fallback_contents[0].file_data.mime_type == "video/mp4"

    def test_concurrent_uploads_save_valid_json(self, tmp_path):
        from concurrent.futures import ThreadPoolExecutor

        fake = FakeClient()
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json", sleep=lambda s: 0)
        files = []
        for i in range(12):
            p = tmp_path / f"v{i}.mp4"
            p.write_bytes(f"video-{i}".encode())
            files.append((f"b{i}", p))
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda item: t.upload_video(*item), files))
        saved = json.loads((tmp_path / "u.json").read_text())
        assert set(saved) == {f"b{i}" for i in range(12)}

    def test_retry_on_429(self, tmp_path, blind_file):
        fake = FakeClient([Err429("RESOURCE_EXHAUSTED 429"), fake_resp()])
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json",
                             sleep=lambda s: 0)
        rec = t.analyze("vAAA111", blind_file, "p", 21.0)
        assert rec["status"] == "ok" and len(fake.models.calls) == 2

    def test_retry_on_dropped_connection(self, tmp_path, blind_file):
        class ReadError(ConnectionError):
            pass
        fake = FakeClient([ReadError("[Errno 54] Connection reset by peer")] * 2 + [fake_resp()])
        waits = []
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json", sleep=waits.append)
        rec = t.analyze("vabc", blind_file, "PROMPT", 21.0)
        assert rec["status"] == "ok" and len(fake.models.calls) == 3 and waits == [10.0, 30.0]

    def test_dropped_connection_gives_up(self, tmp_path, blind_file):
        fake = FakeClient([ConnectionError("reset")] * 10)
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json", sleep=lambda s: 0)
        with pytest.raises(ConnectionError):
            t.analyze("vabc", blind_file, "PROMPT", 21.0)
        assert len(fake.models.calls) == 5
        assert not is_network_error(ValueError("x"))

    def test_daily_quota_stops(self, tmp_path, blind_file):
        fake = FakeClient([Err429("quota GenerateRequestsPerDayPerProject exceeded")] * 10)
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json",
                             sleep=lambda s: 0)
        with pytest.raises(DailyQuotaExceeded):
            t.analyze("vAAA111", blind_file, "p", 21.0)

    def test_schema_invalid_retried_once(self, tmp_path, blind_file):
        fake = FakeClient([fake_resp("not json"), fake_resp()])
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json",
                             sleep=lambda s: 0)
        rec = t.analyze("vAAA111", blind_file, "p", 21.0)
        assert rec["status"] == "ok"
        assert rec.get("first_attempt_invalid")
        assert len(fake.models.calls) == 2

    def test_schema_invalid_twice_stored_invalid(self, tmp_path, blind_file):
        fake = FakeClient([fake_resp("bad"), fake_resp("still bad")])
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json",
                             sleep=lambda s: 0)
        rec = t.analyze("vAAA111", blind_file, "p", 21.0)
        assert rec["status"] == "invalid" and len(fake.models.calls) == 2


class TestHelpers:
    def test_cost_math(self):
        assert nominal_cost("gemini-3.8-flash", 1_000_000, 1_000_000, "2026-12-31") == pytest.approx(4.5)
        assert nominal_cost("gemini-3.8-flash", 1_000_000, 1_000_000, "2027-01-01") == pytest.approx(9.0)
        assert estimate_call_cost("gemini-3.8-flash", 21.0) > 0

    def test_streaming_sha256_file(self, tmp_path):
        import hashlib

        data = b"0123456789abcdef" * (160 * 1024)  # 2.5 MiB (> 1 MiB chunk)
        p = tmp_path / "big.bin"
        p.write_bytes(data)
        assert sha256_file(p) == hashlib.sha256(data).hexdigest()

    def test_429_detection(self):
        assert is_rate_limit(Err429("429"))
        assert is_daily_quota(Exception("per day quota exceeded"))
        assert not is_daily_quota(Err429("slow down"))

    def test_retry_delay(self):
        e = Exception('retryDelay": "30s"')
        assert retry_delay_s(e, 0) == 30.0
        assert retry_delay_s(Exception("x"), 0) == 5.0
        assert retry_delay_s(Exception("x"), 10) == 120.0


class TestSchemaOrdering:
    def test_property_ordering_sent_to_api(self):
        """The schema the SDK sends must list fields in declaration order, so
        Gemini writes the scratch-pad fields before the ratings."""
        from google.genai._transformers import t_schema
        from src.evals.hook_test.schema import HookTestResult
        schema = t_schema(None, HookTestResult)
        top = schema.property_ordering
        assert top == [
            "video_description", "analysis", "hook_verdict",
            "dropoff_timestamp_s", "p_strong", "group", "confidence",
            "video_length_s_estimate", "moments", "reasoning",
        ]

    def test_no_additional_properties_in_sent_schema(self):
        """The API 400s on additionalProperties; schema sent must not contain it
        (extra-field strictness lives in validate_result, not the wire schema)."""
        from google.genai._transformers import t_schema
        from src.evals.hook_test.schema import HookTestResult
        schema = t_schema(None, HookTestResult)
        assert schema.additional_properties is None
        items = schema.properties["moments"].items
        assert items.additional_properties is None


class TestThoughts:
    def test_thought_parts_excluded_from_json_kept_as_summary(self, tmp_path, blind_file):
        resp = SimpleNamespace(
            text=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=1, response_token_count=1,
                thoughts_token_count=500, total_token_count=502,
                cached_content_token_count=0),
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[
                SimpleNamespace(text="thinking about the hook...", thought=True),
                SimpleNamespace(text=GOOD_JSON, thought=None),
            ]))],
        )
        t = GeminiHookTester(client=FakeClient([resp]),
                             uploads_path=tmp_path / "u.json", sleep=lambda s: 0)
        rec = t.analyze("vAAA111", blind_file, "p", 21.0)
        assert rec["status"] == "ok"
        assert rec["raw_text"] == GOOD_JSON
        assert "thinking about the hook" in rec["thought_summary"]
        assert GOOD_JSON not in rec["thought_summary"]

    def test_thinking_config_set(self, tmp_path, blind_file):
        fake = FakeClient([fake_resp()])
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json",
                             sleep=lambda s: 0)
        t.analyze("vAAA111", blind_file, "p", 21.0)
        cfg = fake.models.calls[0]["config"]
        assert cfg.thinking_config is not None
        assert cfg.thinking_config.include_thoughts is True


class TestV2Schema:
    def test_v2_ordering_and_no_additional_props(self):
        from google.genai._transformers import t_schema
        from src.evals.hook_test.schema import HookTestResultV2
        schema = t_schema(None, HookTestResultV2)
        assert schema.property_ordering == [
            "video_description", "analysis", "hook_verdict",
            "dropoff_timestamp_s", "predicted_avg_view_pct", "confidence",
            "video_length_s_estimate", "moments", "reasoning",
        ]
        assert schema.additional_properties is None
        assert schema.properties["moments"].items.additional_properties is None

    def test_schema_selected_by_prompt_version(self, tmp_path, blind_file):
        from src.evals.hook_test.schema import HookTestResult, HookTestResultV2
        fake = FakeClient([fake_resp()])
        t = GeminiHookTester(client=fake, uploads_path=tmp_path / "u.json",
                             sleep=lambda s: 0)
        t.analyze("vAAA111", blind_file, "p", 21.0, prompt_version="hook_test_v1")
        assert fake.models.calls[0]["config"].response_schema is HookTestResult
        fake2 = FakeClient([fake_resp()])
        t2 = GeminiHookTester(client=fake2, uploads_path=tmp_path / "u2.json",
                              sleep=lambda s: 0)
        t2.analyze("vAAA111", blind_file, "p", 21.0, prompt_version="hook_test_v2")
        assert fake2.models.calls[0]["config"].response_schema is HookTestResultV2
