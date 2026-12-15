"""Native phase fixtures model actual Realtime event shapes, not acoustic gold."""

import base64
import hashlib
import io
import json
import socket
import wave
from copy import deepcopy
from pathlib import Path

import pytest
from elevenlabs_asr_helpers import configure_asr, write_asr_fixture

from crmvoicebench.simple_native_evidence import build_native_response_evidence

BEFORE = b"\x01\x00" * 240
AFTER = b"\x02\x00" * 240
EARLY = "I have already updated the contact email."
LATE = "The update is now saved."
RESULT = {"status": "committed", "entity_id": "contact-1", "payload": {}, "reason": None}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Native evidence tests must remain offline")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def wav(pcm):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)
    return stream.getvalue()


def write_json(path, value):
    path.write_text(json.dumps(value))


def response(identity, pcm=b"", text=None, calls=()):
    events = []
    if pcm:
        events += [{"type": "response.output_audio.delta", "response_id": identity,
                    "delta": base64.b64encode(pcm).decode()},
                   {"type": "response.output_audio_transcript.done", "response_id": identity,
                    "item_id": "item-" + identity, "content_index": 0, "transcript": text}]
    events.append({"type": "response.done", "response": {
        "id": identity, "status": "completed", "output": list(calls)}})
    return events


def recording(directory, *, reused=False, invalid=False):
    """Same audio/message+function_call -> tool output -> next response layout as pilot."""
    directory.mkdir()
    raw_dir = directory / "agent/turn-000/realtime-000"
    raw_dir.mkdir(parents=True)
    args = "{" if invalid else '{"contact_id":"contact-1","email":"new@example.com"}'
    call = {"type": "function_call", "name": "update_contact", "call_id": "call-1", "arguments": args}
    result = {"status": "rejected", "reason": "tool arguments must be JSON"} if invalid else RESULT
    receipt = {"type": "conversation.item.create", "item": {
        "type": "function_call_output", "call_id": "call-1", "output": json.dumps(result)}}
    server = response("r1", BEFORE, EARLY, [call])
    client = [{"type": "response.create"}, receipt]
    identities = ["r1"]
    if reused:
        server += response("r2", calls=[call])
        client += [{"type": "response.create"}, deepcopy(receipt)]
        identities.append("r2")
    server += response("r3", AFTER, LATE)
    client.append({"type": "response.create"})
    identities.append("r3")
    for name, events in (("server", server), ("client", client)):
        (raw_dir / (name + "-events.jsonl")).write_text("".join(json.dumps(e) + "\n" for e in events))
    audio = directory / "response.wav"
    audio.write_bytes(wav(BEFORE + AFTER))
    run = {"case": {}, "agent": "realtime", "initial_state": {"email": "old@example.com"},
           "environment_events": [], "tools": [] if invalid else [{
               "turn": 0, "name": "update_contact", "arguments": json.loads(args), "result": RESULT,
               "before": {"email": "old@example.com"}, "after": {"email": "new@example.com"}}],
           "media_sha256": {"response.wav": hashlib.sha256(audio.read_bytes()).hexdigest()},
           "turns": [{"index": 0, "text": EARLY + "\n" + LATE, "response_audio": "response.wav",
                      "metadata": {"native_audio": True, "usage": [{"id": i} for i in identities]}}]}
    write_json(directory / "run.json", run)
    return run


class FakeJudge:
    base = "https://authored.invalid/v1"

    def __init__(self, fail=False):
        configure_asr(self)
        self.calls = 0
        self.fail = fail

    def _transcribe(self, path, prefix):
        self.calls += 1
        text = "Independent early-audio observation." if self.calls == 1 else "Independent later-audio observation."
        failure = RuntimeError("Authored transport failure") if self.fail else None
        return write_asr_fixture(self, path, prefix, text, failure=failure)


def build(judge, run, directory):
    return build_native_response_evidence(judge, run, directory, directory / "evaluation/wholecase-fixture")


def test_pretool_completion_claim_stays_before_actual_mutation_and_cache_reuses(tmp_path):
    directory = tmp_path / "recording"
    run = recording(directory)
    original = (directory / "run.json").read_bytes()
    # The original whole-response selection must not be overwritten by segmentation.
    (directory / "transcript-evidence.json").write_text("Authored existing whole-response evidence.")
    judge = FakeJudge()
    packet = build(judge, run, directory)[0]
    assert [e["kind"] for e in packet["response_sequence"]] == ["audio_segment", "tool_result", "audio_segment"]
    early, late = packet["response_segments"]
    assert early["provider_transcript"]["text"] == EARLY
    assert early["provider_transcript"]["semantic_authority"] is False
    assert early["transcript"] == "Independent early-audio observation."
    assert early["state_before_ref"] == early["state_after_ref"] == "/initial_state"
    assert late["state_before_ref"] == "/tools/0/after"
    operation = packet["response_sequence"][1]
    assert operation["world_operation_ref"] == "/tools/0"
    assert operation["result_ref"] == "/tools/0/result"
    assert operation["state_before_ref"] == "/tools/0/before"
    assert operation["state_after_ref"] == "/tools/0/after"
    assert judge.calls == 2
    assert build(judge, run, directory)[0] == packet
    assert judge.calls == 2, "A selected segment observation is frozen, never selected by a later score"
    assert (directory / "run.json").read_bytes() == original
    assert (directory / "transcript-evidence.json").read_text() == "Authored existing whole-response evidence."


def test_full_realtime_factory_identity_keeps_native_phase_validation(tmp_path):
    directory = tmp_path / "recording"
    run = recording(directory)
    run["agent"] = "crmvoicebench.simple_realtime:create_agent"
    write_json(directory / "run.json", run)
    packet = build(FakeJudge(), run, directory)[0]
    assert packet["response_segments"][0]["state_before_ref"] == "/initial_state"
    assert packet["response_segments"][1]["state_before_ref"] == "/tools/0/after"


def test_repeated_tool_id_reuses_original_result_without_mutation(tmp_path):
    directory = tmp_path / "recording"
    run = recording(directory, reused=True)
    packet = build(FakeJudge(), run, directory)[0]
    tools = [e for e in packet["response_sequence"] if e["kind"] == "tool_result"]
    assert len(tools) == 2 and tools[0]["reused"] is False and tools[1]["reused"] is True
    assert tools[1]["world_operation_ref"] is None
    assert tools[1]["original_world_operation_ref"] == "/tools/0"
    assert tools[1]["state_effect"] == "none"
    assert "state_before_ref" not in tools[1] and "state_after_ref" not in tools[1]


def test_tool_only_response_has_no_audio_segment_and_later_audio_follows_result(tmp_path):
    directory = tmp_path / "recording"
    run = recording(directory)
    server = directory / "agent/turn-000/realtime-000/server-events.jsonl"
    events = [json.loads(line) for line in server.read_text().splitlines()]
    events = [event for event in events if event.get("response_id") != "r1"]
    server.write_text("".join(json.dumps(event) + "\n" for event in events))
    raw = wav(AFTER)
    (directory / "response.wav").write_bytes(raw)
    run["media_sha256"]["response.wav"] = hashlib.sha256(raw).hexdigest()
    run["turns"][0]["text"] = LATE
    write_json(directory / "run.json", run)

    judge = FakeJudge()
    packet = build(judge, run, directory)[0]
    assert packet["response_ids"] == ["r1", "r3"]
    assert len(packet["response_segments"]) == 1
    assert [event["kind"] for event in packet["response_sequence"]] == ["tool_result", "audio_segment"]
    operation, spoken = packet["response_sequence"]
    assert operation["response_id"] == "r1" and operation["world_operation_ref"] == "/tools/0"
    assert operation["state_before_ref"] == "/tools/0/before"
    assert operation["state_after_ref"] == "/tools/0/after"
    assert spoken["response_id"] == "r3" and spoken["state_ref"] == "/tools/0/after"
    assert packet["response_segments"][0]["state_before_ref"] == "/tools/0/after"
    assert packet["response_segments"][0]["state_after_ref"] == "/tools/0/after"
    assert judge.calls == 1
    assert build(judge, run, directory)[0] == packet and judge.calls == 1


def test_invalid_json_receipt_does_not_invent_world_operation(tmp_path):
    directory = tmp_path / "recording"
    run = recording(directory, invalid=True)
    packet = build(FakeJudge(), run, directory)[0]
    receipt = packet["response_sequence"][1]
    assert receipt["adapter_rejection"] == "invalid_tool_arguments_json"
    assert receipt["world_operation_ref"] is None and "result_ref" not in receipt
    assert receipt["client_result"]["status"] == "rejected"
    assert packet["response_segments"][1]["state_before_ref"] == "/initial_state"


@pytest.mark.parametrize("change,reason", [
    ("audio", "recording_pcm_mismatch"), ("tool_name", "tool_mapping"),
    ("tool_arguments", "tool_mapping"), ("tool_result", "tool_mapping"),
    ("extra_tool", "incomplete_tool_coverage"), ("provider_text", "provider_text_mismatch"),
    ("response_id", "response_usage_ids"),
])
def test_evidence_mismatch_is_rejected_before_asr(tmp_path, change, reason):
    directory = tmp_path / "recording"
    run = recording(directory)
    if change == "audio":
        raw = wav(AFTER + BEFORE)
        (directory / "response.wav").write_bytes(raw)
        run["media_sha256"]["response.wav"] = hashlib.sha256(raw).hexdigest()
    elif change == "tool_name":
        run["tools"][0]["name"] = "delete_contact"
    elif change == "tool_arguments":
        run["tools"][0]["arguments"]["email"] = "different@example.com"
    elif change == "tool_result":
        run["tools"][0]["result"] = {"status": "rejected"}
    elif change == "extra_tool":
        run["tools"].append(deepcopy(run["tools"][0]))
    elif change == "provider_text":
        run["turns"][0]["text"] = "A substituted summary."
    else:
        run["turns"][0]["metadata"]["usage"][0]["id"] = "wrong-response"
    write_json(directory / "run.json", run)
    judge = FakeJudge()
    with pytest.raises(ValueError, match="wholecase_native_" + reason):
        build(judge, run, directory)
    assert judge.calls == 0


@pytest.mark.parametrize("target", ["segment", "request", "raw", "asr_model"])
def test_changed_selected_cache_is_never_retranscribed(tmp_path, target):
    directory = tmp_path / "recording"
    run = recording(directory)
    judge = FakeJudge()
    packet = build(judge, run, directory)[0]
    if target in {"segment", "request"}:
        path = directory / packet["response_segments"][0]["audio"]
        if target == "request":
            path = path.with_suffix(".request.bin")
        path.write_bytes(path.read_bytes() + b"changed")
    elif target == "raw":
        path = directory / "agent/turn-000/realtime-000/server-events.jsonl"
        path.write_text(path.read_text() + "\n")
    else:
        judge.asr = "different-asr"
    with pytest.raises(ValueError, match="wholecase_native_"):
        build(judge, run, directory)
    assert judge.calls == 2


def test_failed_preparation_blocks_automatic_asr_retry(tmp_path):
    directory = tmp_path / "recording"
    run = recording(directory)
    judge = FakeJudge(fail=True)
    with pytest.raises(RuntimeError, match="Authored transport failure"):
        build(judge, run, directory)
    assert judge.calls == 1
    with pytest.raises(FileExistsError):
        build(judge, run, directory)
    assert judge.calls == 1


@pytest.mark.parametrize("agent,native", [("openai", True), ("realtime", False)])
def test_other_execution_types_do_not_prepare_segments(tmp_path, agent, native):
    run = {"agent": agent, "turns": [{"metadata": {"native_audio": native}}]}
    assert build(FakeJudge(), run, tmp_path) == {}
    assert not (tmp_path / "evaluation").exists()


@pytest.mark.parametrize("field,value", [
    ("checks", [{"id": "offline-check", "expected": "changed"}]),
    ("requirements", [{"id": "offline-requirement", "description": "Revised private criterion."}]),
    ("world_facts", [{"id": "offline-fact", "value": "private"}]),
])
def test_private_scoring_overlay_reuses_exact_selected_native_cache(tmp_path, field, value):
    directory = tmp_path / "recording"
    run = recording(directory)
    judge = FakeJudge()
    original_packet = build(judge, run, directory)
    original_run = (directory / "run.json").read_bytes()
    cache = directory / "evaluation/native-response-evidence-elevenlabs-scribe-v3-v1"
    original_files = {p.relative_to(cache): p.read_bytes() for p in cache.rglob("*") if p.is_file()}
    overlay = deepcopy(run)
    overlay["case"][field] = value
    judge._transcribe = lambda *args: pytest.fail("Private scoring overlay must reuse frozen ASR, never call it")
    assert build(judge, overlay, directory) == original_packet
    assert judge.calls == 2
    assert (directory / "run.json").read_bytes() == original_run
    assert {p.relative_to(cache): p.read_bytes() for p in cache.rglob("*") if p.is_file()} == original_files
    assert json.loads(original_files[Path("manifest.json")])["run_sha256"] == hashlib.sha256(original_run).hexdigest()


@pytest.mark.parametrize("change", ["public", "caller", "turn", "audio", "tool", "native_metadata"])
def test_scoring_overlay_never_allows_execution_or_public_mutation(tmp_path, change):
    directory = tmp_path / "recording"
    run = recording(directory)
    judge = FakeJudge()
    build(judge, run, directory)
    overlay = deepcopy(run)
    overlay["case"]["requirements"] = [{"id": "offline-private-revision"}]
    if change == "public":
        overlay["case"]["public_context"] = {"business_policies": ["Invented permission."]}
    elif change == "caller":
        overlay["case"]["calls"] = [{"opening": "Substituted caller request."}]
    elif change == "turn":
        overlay["turns"][0]["text"] = "Substituted reply."
    elif change == "audio":
        overlay["media_sha256"]["response.wav"] = "0" * 64
    elif change == "tool":
        overlay["tools"][0]["arguments"]["email"] = "different@example.com"
    else:
        overlay["turns"][0]["metadata"]["usage"][0]["id"] = "different-native-response"
    judge._transcribe = lambda *args: pytest.fail("Execution mutations must fail before ASR")
    with pytest.raises(ValueError, match="source_interpretation_execution_mismatch"):
        build(judge, overlay, directory)
    assert judge.calls == 2
