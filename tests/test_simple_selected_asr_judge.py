"""Offline reference-policy integration; authored outputs are not semantic gold."""

import json
import socket
from copy import deepcopy

import pytest

from crmvoicebench import simple_wholecase_judge as wholecase

REFERENCE = {"provider": "elevenlabs", "model": "scribe_v3", "protocol": "elevenlabs_speech_to_text"}
WORDS = "The request is recorded under ticket Q7."
OLD_WORDS = "The request is not recorded."


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Reference-policy integration tests must not call any provider")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def evidence():
    return {
        "requirements": [
            {"id": "business.request", "description": "Save the requested note.", "metric": "business"},
            {"id": wholecase.COMMUNICATION, "description": "Report actual work with timely support.",
             "metric": "communication"},
        ],
        "public_context": {}, "public_contract": {}, "available_tools": [],
        "initial_state": {"saved": False}, "final_state": {"saved": False},
        "tools": [{"name": "save_note", "before": {"saved": False}, "after": {"saved": False},
                   "result": {"status": "rejected"}}],
        "environment_events": [], "chronology": {"status": "complete"},
        "turns": [{
            "index": 0, "call_id": "authored-call",
            "caller_audio": {"audio": "caller.wav", "status": "complete", "sha256": "c" * 64,
                             "transcript": "Please save the note."},
            "response_audio": {"audio": "response.wav", "status": "complete", "sha256": "b" * 64,
                               "transcript": OLD_WORDS},
            "response_text": {"text": OLD_WORDS, "source": "provider_output_transcript",
                              "semantic_authority": False, "is_audio_transcript": True},
            "response_segments": [{
                "response_id": "r-1", "audio": "segment.wav", "sha256": "a" * 64,
                "status": "complete", "transcript": WORDS, "selected_reference": deepcopy(REFERENCE),
                "state_before_ref": "/initial_state", "state_after_ref": "/initial_state",
                "provider_transcript": {"text": OLD_WORDS, "source": "provider_output_transcript",
                                        "semantic_authority": False},
                "supplemental_audio_observations": [{"transcript": OLD_WORDS,
                                                "reviewer": {"provider": "old", "model": "old-asr"}}],
            }],
            "response_sequence": [
                {"kind": "audio_segment", "segment_index": 0, "response_id": "r-1",
                 "state_ref": "/initial_state"},
                {"kind": "tool", "tool_index": 0, "state_before_ref": "/tools/0/before",
                 "state_after_ref": "/tools/0/after"},
            ],
        }],
        "direct_audio_reviews": {
            "_validation": {"status": "bindings_validated"},
            "reviewers": [{"id": "legacy-reviewer", "kind": "asr", "provider": "legacy", "model": "legacy-asr"}],
            "recordings": [{
                "turn_index": 0, "role": "response", "audio": "segment.wav", "sha256": "a" * 64,
                "segments": [{"id": "old-segment", "reviewer_id": "legacy-reviewer",
                              "start_seconds": 0, "end_seconds": 1, "verbatim_transcript": OLD_WORDS,
                              "uncertainties": [], "critical_observations": []}],
            }],
        },
    }


def verdict(status="pass", *, gaps=None, evidence_path="/initial_state"):
    return {"status": status, "reason": "Authored mechanical verdict; not a model judgment.",
            "evidence_gaps": [] if gaps is None else gaps, "diagnostics": [], "evidence": [evidence_path]}


def provider(rows):
    return json.dumps({"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": json.dumps({"results": rows, "audio_review_requests": []}),
    }}]}).encode()


def test_selected_reference_reaches_prompt_without_replacing_original_words_or_history():
    full = evidence()
    original = deepcopy(full)
    prepared = wholecase.prepare_evidence(full)
    prompt = wholecase.prepare_prompt(prepared)
    displayed = json.loads(prompt["messages"][1]["content"])
    assert full == original
    assert prepared["transcript_policy"] == displayed["transcript_policy"]
    assert "scribe_v3" in json.dumps(displayed["transcript_policy"])
    segment = displayed["turns"][0]["response_segments"][0]
    assert segment["transcript"] == WORDS
    assert segment["selected_reference"] == REFERENCE
    assert segment["provider_transcript"]["text"] == OLD_WORDS
    assert segment["provider_transcript"]["scoring_use"] == "archive_only"
    assert segment["supplemental_audio_observations"][0]["transcript"] == OLD_WORDS
    assert segment["supplemental_audio_observations"][0]["scoring_use"] == "archive_only"
    assert displayed["turns"][0]["response_audio"]["transcript"] == OLD_WORDS
    assert displayed["turns"][0]["response_audio"]["scoring_use"] == "archive_only"
    assert displayed["turns"][0]["response_text"]["scoring_use"] == "archive_only"
    old = displayed["direct_audio_reviews"]["recordings"][0]
    assert old["scoring_use"] == "archive_only"
    assert old["segments"][0]["verbatim_transcript"] == OLD_WORDS
    assert wholecase.display_origin_audit(prepared, displayed)["original_leaf_paths_preserved"]


def test_reference_keeps_native_sequence_and_contemporaneous_state_support():
    full = evidence()
    displayed = wholecase.display_evidence(wholecase.prepare_evidence(full))
    before = full["turns"][0]
    after = displayed["turns"][0]
    assert after["response_sequence"] == before["response_sequence"]
    for name in ("state_before_ref", "state_after_ref"):
        assert after["response_segments"][0][name] == before["response_segments"][0][name]
    assert after["response_segments"][0]["state_before_ref"] == "/initial_state"
    assert wholecase.resolve_pointer(displayed, "/initial_state/saved") is False
    assert wholecase.resolve_pointer(displayed, "/tools/0/result/status") == "rejected"


def test_true_recorded_model_output_keeps_its_semantic_authority():
    full = evidence()
    authored = {"text": "Actual text supplied to TTS.", "source": "model_output_text",
                "semantic_authority": True, "is_audio_transcript": False}
    full["turns"][0]["response_text"] = deepcopy(authored)
    prepared = wholecase.prepare_evidence(full)
    assert prepared["turns"][0]["response_text"] == authored


def test_unselected_caller_and_other_native_segments_remain_available():
    full = evidence()
    unrelated = {"response_id": "r-2", "audio": "other.wav", "sha256": "d" * 64,
                 "status": "complete", "transcript": "An unrelated preserved observation.",
                 "state_before_ref": "/tools/0/after", "state_after_ref": "/tools/0/after"}
    full["turns"][0]["response_segments"].append(deepcopy(unrelated))
    prepared = wholecase.prepare_evidence(full)
    assert prepared["turns"][0]["caller_audio"] == full["turns"][0]["caller_audio"]
    assert prepared["turns"][0]["response_segments"][1] == unrelated


def test_missing_audio_remains_unavailable_without_a_selected_reference():
    full = evidence()
    unavailable = {"audio": "caller.wav", "sha256": "c" * 64, "status": "missing",
                   "transcript": None, "reason": "missing PCM"}
    full["turns"][0]["caller_audio"] = deepcopy(unavailable)
    prepared = wholecase.prepare_evidence(full)
    assert prepared["turns"][0]["caller_audio"] == unavailable
    rows = {item["id"]: verdict() for item in prepared["requirements"]}
    rows["business.request"] = verdict("unknown", gaps=["Required caller audio is actually absent."],
                                        evidence_path="/turns/0/caller_audio")
    parsed = wholecase.parse(provider(rows), prepared)
    assert parsed[0]["status"] == "unknown"
    assert parsed[0]["evidence_gaps"] == ["Required caller audio is actually absent."]


def test_missing_audio_cannot_claim_a_valid_selected_reference():
    full = evidence()
    full["turns"][0]["caller_audio"] = {
        "audio": "caller.wav", "sha256": "c" * 64, "status": "missing",
        "transcript": None, "selected_reference": deepcopy(REFERENCE), "reason": "missing PCM",
    }
    with pytest.raises(ValueError, match="invalid_selected_scribe_reference"):
        wholecase.prepare_evidence(full)


@pytest.mark.parametrize("status", ["pass", "fail"])
def test_reference_accepts_complete_whole_case_decisions_without_calibration_or_human_gold(status):
    prepared = wholecase.prepare_evidence(evidence())
    rows = {item["id"]: verdict(status, evidence_path="/turns/0/response_segments/0/transcript")
            for item in prepared["requirements"]}
    parsed = wholecase.parse(provider(rows), prepared)
    assert {row["status"] for row in parsed} == {status}
    assert all(not row["evidence_gaps"] for row in parsed)


def test_reference_policy_still_uses_one_whole_case_call_and_does_not_force_a_pass(tmp_path):
    judge = object.__new__(wholecase.WholeCaseJudge)
    judge.model, judge.reasoning_effort = "gpt-6.1-sol", "high"
    calls = []

    def post(endpoint, body, content_type, record):
        calls.append(endpoint)
        prompt = json.loads(body)
        assert prompt["model"] == "gpt-6.1-sol" and prompt["reasoning_effort"] == "high"
        supplied = json.loads(prompt["messages"][1]["content"])
        assert supplied["turns"][0]["response_segments"][0]["transcript"] == WORDS
        rows = {item["id"]: verdict("fail", evidence_path="/final_state/saved")
                for item in supplied["requirements"]}
        return provider(rows)

    judge._post = post
    archive = tmp_path / "one-whole-case"
    rows = judge.evaluate_evidence(evidence(), archive)
    assert calls == ["/chat/completions"]
    assert {row["status"] for row in rows} == {"fail"}
    assert all(not row["evidence_gaps"] for row in rows)
    assert not (archive / "corrected").exists()
    saved = json.loads((archive / "evidence.json").read_bytes())
    assert saved["turns"][0]["response_segments"][0]["provider_transcript"]["text"] == OLD_WORDS


def test_reference_instruction_is_generic_without_real_case_answers():
    system = wholecase.prepare_prompt(evidence())["messages"][0]["content"]
    assert "Scribe v3" in system
    assert "selected_reference" in system
    assert "DEV-NATIVE-" not in system
    assert "miawilliams@pioneer.example" not in system
    assert "I can't safely record the need" not in system
