"""Offline official-plugin/AgentSession regression for the mixed cascades."""
from __future__ import annotations

import asyncio
import base64
import json
import socket
import wave

import pytest

pytest.importorskip("livekit.plugins.openai")
pytest.importorskip("livekit.plugins.anthropic")
import httpx2 as httpx

from crmvoicebench import simple_livekit_mixed as runtime
from crmvoicebench.simple_timing import ResponseTiming

PCM = b"\x21\x00" * 4800
SPOKEN = "The requested lookup is now complete."


def sse(events):
    return b"".join(b"event: " + e["type"].encode() + b"\n" + b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)


def response_events(tool=False):
    item = ({"id": "fc-1", "type": "function_call", "call_id": "call-1", "name": "get_record",
             "arguments": '{"record_id":"contact-1"}', "status": "completed"} if tool else
            {"id": "msg-1", "type": "message", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": SPOKEN, "annotations": []}]})
    response = {"id": "resp-1" if tool else "resp-2", "object": "response", "model": "gpt-6-sol",
                "created_at": 1, "status": "completed", "output": [item],
                "usage": {"input_tokens": 20, "output_tokens": 8, "total_tokens": 28,
                          "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens_details": {"reasoning_tokens": 0}}}
    events = [{"type": "response.created", "response": {**response, "status": "in_progress", "output": []}}]
    if not tool:
        events.append({"type": "response.output_text.delta", "item_id": item["id"],
                       "output_index": 0, "content_index": 0, "delta": SPOKEN})
    events.extend([{"type": "response.output_item.done", "output_index": 0, "item": item},
                   {"type": "response.completed", "response": response}])
    return events


def claude_events(model, tool=False):
    block = ({"type": "tool_use", "id": "call-1", "name": "get_record", "input": {}}
             if tool else {"type": "text", "text": ""})
    delta = ({"type": "input_json_delta", "partial_json": '{"record_id":"contact-1"}'}
             if tool else {"type": "text_delta", "text": SPOKEN})
    return [{"type": "message_start", "message": {"id": "msg-1", "type": "message", "role": "assistant",
               "model": model, "content": [], "stop_reason": None, "stop_sequence": None,
               "usage": {"input_tokens": 20, "output_tokens": 0}}},
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use" if tool else "end_turn",
               "stop_sequence": None}, "usage": {"output_tokens": 8}},
            {"type": "message_stop"}]


def context(tmp_path):
    audio = tmp_path / "caller.wav"
    with wave.open(str(audio), "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        out.writeframes(PCM)
    return {"input_mode": "audio", "audio_path": str(audio), "output_dir": str(tmp_path / "agent"),
            "turn_index": 0, "session": {"public_policies": ["Only report observed CRM facts."],
              "tool_schemas": [{"name": "get_record", "description": "Read a record.", "input_schema": {
                "type": "object", "properties": {"record_id": {"type": "string"},
                    "optional_note": {"type": "string"}}, "required": ["record_id"],
                "additionalProperties": False}}]}}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-credential-must-never-be-archived")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-credential-never-archived")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://anthropic.example.test")
    monkeypatch.setenv("ANTHROPIC_BACKEND", "api")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "offline-test-project")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    for name in ("OPENAI_MODEL", "OPENAI_ASR_MODEL", "OPENAI_TTS_MODEL", "OPENAI_TTS_VOICE",
                 "ANTHROPIC_MODEL", "ANTHROPIC_LIGHT_MODEL", "ANTHROPIC_FLAGSHIP_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIXED_CASCADE_TIMEOUT_SECONDS", "8")
    def forbidden(*args, **kwargs):
        raise AssertionError("No external network permitted")
    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.mark.parametrize("backend", ["api", "vertex"])
@pytest.mark.parametrize("tier", list(runtime.CONFIGS))
@pytest.mark.parametrize("tts_wire", ["pcm", "sse"])
def test_official_plugins_and_real_session_complete_audio_tool_audio(tmp_path, monkeypatch, tier, tts_wire, backend):
    monkeypatch.setenv("ANTHROPIC_BACKEND", backend)
    requests, llm_count = [], []
    original = runtime._Transport.__init__

    async def serve(request):
        body = await request.aread()
        requests.append((request, body))
        path = request.url.path
        if path.endswith("/audio/transcriptions"):
            assert PCM in body
            return httpx.Response(200, json={"text": "Please inspect contact one."})
        if path.endswith("/audio/speech"):
            parsed = json.loads(body)
            assert parsed["input"] == SPOKEN
            assert parsed["voice"] == "alloy"
            if tts_wire == "sse":
                events = [{"type": "speech.audio.delta", "delta": base64.b64encode(PCM).decode()},
                          {"type": "speech.audio.done", "usage": {"input_tokens": 8, "output_tokens": 6}}]
                return httpx.Response(200, headers={"content-type": "text/event-stream"},
                    content=sse(events) + b"data: [DONE]\r\n\r\n")
            return httpx.Response(200, headers={"content-type": "audio/pcm"}, content=PCM)
        if request.method == "GET":
            return httpx.Response(200, json={"object": "list", "data": []})
        parsed = json.loads(body)
        llm_count.append(parsed)
        tool = len(llm_count) == 1
        if tier == "gpt_flagship":
            assert path.endswith("/responses")
            assert parsed["model"] == "gpt-6-sol"
            schema = parsed["tools"][0]
            assert not schema["strict"]
            assert schema["parameters"]["required"] == ["record_id"]
            assert parsed.get("reasoning") == {}
            assert parsed["store"] is False
            events = response_events(tool)
        else:
            if backend == "vertex":
                assert path.endswith(":" + "streamRawPredict")
                assert runtime.CONFIGS[tier]["model"] in path
                assert "model" not in parsed
            else:
                assert path.endswith("/v1/messages")
                assert parsed["model"] == runtime.CONFIGS[tier]["model"]
            assert parsed["tools"][0]["input_schema"]["required"] == ["record_id"]
            events = claude_events(runtime.CONFIGS[tier]["model"], tool)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(events))

    def transport(self, *args):
        original(self, *args)
        self.inner = httpx.MockTransport(serve)

    monkeypatch.setattr(runtime._Transport, "__init__", transport)
    async def token(self):
        return "fake-adc-token-never-archived"
    monkeypatch.setattr(runtime.anthropic_sdk.AsyncAnthropicVertex, "_ensure_access_token", token)
    agent = runtime.LiveKitMixedCascadeAgent(tier)
    calls = []
    def tool(name, arguments):
        calls.append((name, arguments))
        return {"record": {"id": "contact-1", "name": "Saved CRM Name"}}
    with ResponseTiming() as timing:
        result = agent(context(tmp_path), tool)
        timing.completed = True
        snapshot = timing.snapshot()
    agent.close()
    assert calls == [("get_record", {"record_id": "contact-1"})]
    assert result["text"] == SPOKEN
    assert len(llm_count) == 2
    directory = tmp_path / "agent" / "livekit-000"
    assert result["metadata"]["model"] == runtime.CONFIGS[tier]["model"]
    assert result["metadata"]["response_text_source"] == "model_output_text"
    assert snapshot["input_end_to_first_audio_seconds"] is not None
    events = json.loads((directory / "sequence.json").read_text())["events"]
    assert [e["kind"] for e in events if e["kind"].startswith("tool_")] == ["tool_request", "tool_result"]
    assert any(e["kind"] == "tts_text" and e["text"] == SPOKEN for e in events)
    config = json.loads((directory / "adapter-config.json").read_text())
    assert config["asr_provider"] == "openai"
    assert json.loads((directory / "input-transcript.json").read_text())["provider"] == "openai"
    records = json.loads((directory / "requests.json").read_text())
    assert len([r for r in records if r["component"] == "llm" and r["request_kind"] == "inference"]) == 2
    assert all(r["http_attempts"] == 1 for r in records)
    assert all(r["response_body_capture"] == "complete" for r in records if r["component"] != "tts")
    speech_records = [r for r in records if r["component"] == "tts" and r["request_kind"] == "inference"]
    for record in speech_records:
        assert record["response_body_capture"] == ("through_protocol_terminal" if tts_wire == "sse" else "complete")
        assert record["transport_eof_observed"] is (tts_wire != "sse")
        assert record["status"] == "responded"
        assert "error_type" not in record
    for file in directory.rglob("*"):
        if file.is_file():
            raw = file.read_bytes()
            assert all(marker not in raw for marker in (
                b"fake-credential", b"fake-anthropic-credential", b"fake-adc-token"
            ))


@pytest.mark.parametrize("protocol,events", [
    ("openai_responses", [{"type": "response.completed", "response": {"status": "incomplete"}}]),
    ("anthropic_messages", [{"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}, {"type": "message_stop"}]),
    ("anthropic_messages", [{"type": "message_delta", "delta": {"stop_reason": "tool_use"}}]),
])
def test_clean_http_eof_does_not_authorize_incomplete_tool_generation(tmp_path, protocol, events):
    async def execute():
        archive = runtime.MixedHTTPArchive(tmp_path / "http")
        client = archive.client("llm", "https://example.test", "test-model", protocol, 8)
        transport = client._transport
        transport.inner = httpx.MockTransport(lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse(events)))
        await client.post("https://example.test/responses", json={"model": "test-model"})
        with pytest.raises(RuntimeError, match="complete generation"):
            archive.validate_completed("llm")
        await archive.aclose()
    asyncio.run(execute())


def test_sse_tts_requires_audio_done_and_archives_usage(tmp_path):
    async def execute():
        archive = runtime.MixedHTTPArchive(tmp_path / "http")
        client = archive.client("tts", "https://example.test", "gpt-4o-mini-tts", "openai_audio", 8)
        payload = [{"type": "speech.audio.delta", "delta": base64.b64encode(PCM).decode()},
                   {"type": "speech.audio.done", "usage": {"input_tokens": 8, "output_tokens": 6}}]
        client._transport.inner = httpx.MockTransport(lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse(payload)))
        await client.post("https://example.test/audio/speech", json={"input": SPOKEN})
        archive.validate_completed("tts")
        assert archive.records[0]["decoded_audio_bytes"] == len(PCM)
        assert archive.records[0]["usage"] == {"input_tokens": 8, "output_tokens": 6}
        await archive.aclose()
    asyncio.run(execute())


def test_sse_client_close_without_DONE_does_not_prove_completion(tmp_path):
    async def execute():
        archive = runtime.MixedHTTPArchive(tmp_path / "http")
        client = archive.client("tts", "https://example.test", "gpt-4o-mini-tts", "openai_audio", 8)
        payload = [{"type": "speech.audio.delta", "delta": base64.b64encode(PCM).decode()},
                   {"type": "speech.audio.done", "usage": {"input_tokens": 8, "output_tokens": 6}}]
        client._transport.inner = httpx.MockTransport(lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse(payload)))
        async with client.stream("POST", "https://example.test/audio/speech", json={"input": SPOKEN}) as response:
            async for chunk in response.aiter_bytes():
                break
        assert archive.records[0]["response_body_capture"] == "partial"
        assert archive.records[0]["transport_eof_observed"] is False
        with pytest.raises(RuntimeError, match="complete generation"):
            archive.validate_completed("tts")
        await archive.aclose()
    asyncio.run(execute())


@pytest.mark.parametrize("tier", list(runtime.CONFIGS))
def test_resume_restores_tier_defaults_and_configured_models(monkeypatch, tier):
    from crmvoicebench import simple_resume

    reference = next(name for name, value in simple_resume.MIXED_LIVEKIT_AGENTS.items() if value == tier)
    before = runtime.LiveKitMixedCascadeAgent(tier).metadata()
    frozen = simple_resume.capture_runtime_configuration()
    integration = simple_resume.capture_agent_integration(reference, frozen)
    assert integration["llm_model"] == before["model"]
    assert integration["asr_model"] == before["asr"]
    for name in ("OPENAI_ASR_MODEL", "OPENAI_MODEL", "ANTHROPIC_MODEL", "ANTHROPIC_LIGHT_MODEL",
                 "ANTHROPIC_FLAGSHIP_MODEL", "OPENAI_TTS_MODEL", "OPENAI_TTS_VOICE"):
        monkeypatch.setenv(name, "current-setting-must-not-change-resumed-subject")
    with simple_resume.runtime_environment(frozen):
        assert runtime.LiveKitMixedCascadeAgent(tier).metadata() == before
        assert simple_resume.capture_agent_integration(reference, frozen) == integration
    assert runtime.LiveKitMixedCascadeAgent(tier).model != before["model"]


@pytest.mark.parametrize("tier", list(runtime.CONFIGS))
def test_every_mixed_component_has_public_model_configuration(monkeypatch, tier):
    monkeypatch.setenv("OPENAI_MODEL", "configured-openai-model")
    monkeypatch.setenv("OPENAI_ASR_MODEL", "configured-asr-model")
    monkeypatch.setenv("OPENAI_TTS_MODEL", "configured-tts-model")
    monkeypatch.setenv("OPENAI_TTS_VOICE", "configured-voice")
    monkeypatch.setenv("ANTHROPIC_MODEL", "configured-anthropic-model")
    metadata = runtime.LiveKitMixedCascadeAgent(tier).metadata()
    assert metadata["model"] == ("configured-openai-model" if tier == "gpt_flagship" else "configured-anthropic-model")
    assert metadata["asr"] == "configured-asr-model"
    assert metadata["tts"] == "configured-tts-model"
    assert metadata["voice"] == "configured-voice"


@pytest.mark.parametrize("error_type,stage", [
    (httpx.ConnectError, "connect"), (httpx.ConnectTimeout, "deadline"),
    (httpx.ReadTimeout, "deadline"), (httpx.WriteError, "send"),
    (httpx.ReadError, "receive"),
])
def test_sdk_transport_failure_is_typed_and_never_retried(tmp_path, error_type, stage):
    from crmvoicebench.simple_runtime_outcomes import AgentTransportError

    async def execute():
        archive = runtime.MixedHTTPArchive(tmp_path / "http")
        client = archive.client("llm", "https://example.test", "test-model", "openai_responses", 8)
        calls = []

        def fail(request):
            calls.append(request)
            raise error_type("fake-credential-must-never-be-archived")

        client._transport.inner = httpx.MockTransport(fail)
        try:
            with pytest.raises(AgentTransportError) as caught:
                await client.post("https://example.test/responses", json={"model": "test-model"})
            assert caught.value.outcome["stage"] == stage
            assert "fake-credential" not in str(caught.value)
            assert len(calls) == 1
        finally:
            await archive.aclose()
        assert all(b"fake-credential" not in file.read_bytes() for file in archive.directory.rglob("*") if file.is_file())

    asyncio.run(execute())


def test_local_pool_exhaustion_is_not_classified_as_external_transport_failure():
    assert runtime._transport_error(httpx.PoolTimeout("local-pool-exhausted")) is None


@pytest.mark.parametrize("reference", [
    "crmvoicebench.simple_livekit_mixed:create_gpt_flagship_agent",
    "crmvoicebench.simple_livekit_mixed:create_claude_light_agent",
    "crmvoicebench.simple_livekit_mixed:create_claude_flagship_agent",
])
def test_missing_mixed_attempt_has_an_offline_recovery_plan(tmp_path, reference):
    from test_public_adapter_portability import missing_attempt_batch

    from crmvoicebench import simple_resume

    source = tmp_path / "source"
    missing_attempt_batch(source, reference)
    plan = simple_resume.plan_resume(source)
    assert plan["selected"] == [{"case_id": "offline-recovery", "reason": "missing_attempt"}]
