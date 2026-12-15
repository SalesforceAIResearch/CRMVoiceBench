"""Offline source-selection tests; no model or acoustic accuracy claim."""

from copy import deepcopy

import pytest

from crmvoicebench.simple_transcript_policy import (
    SELECTED_REFERENCE,
    apply_transcript_policy,
)

SHA = "a" * 64
OTHER_SHA = "b" * 64


def observation(text="Unchanged Scribe words.", *, selected=False, digest=SHA, **fields):
    value = {"audio": "recording.wav", "sha256": digest, "status": "complete",
             "transcript": text, **fields}
    if selected:
        value["selected_reference"] = deepcopy(SELECTED_REFERENCE)
    return value


def evidence():
    return {"turns": [{"index": 0, "caller_audio": observation(digest=OTHER_SHA),
                       "response_audio": observation(),
                       "response_text": {"text": "Old provider words", "source": "provider_output_transcript",
                                         "semantic_authority": False}}]}


def test_selected_words_are_reference_without_gold_or_calibration():
    source = evidence()
    source["turns"][0]["response_audio"] = observation("  Exact original text.\n", selected=True)
    result = apply_transcript_policy(source)
    assert result["turns"][0]["response_audio"]["transcript"] == "  Exact original text.\n"
    assert result["turns"][0]["response_audio"]["scoring_use"] == "selected_reference"
    assert result["turns"][0]["response_text"]["scoring_use"] == "archive_only"
    assert result["transcript_policy"]["selected_recordings"] == ["/turns/0/response_audio"]
    for key in ("old_disagreement_is_evidence_gap", "human_gold_required",
                "observer_calibration_required", "acoustic_ground_truth_claimed"):
        assert result["transcript_policy"][key] is False
    assert "scoring_use" not in source["turns"][0]["response_audio"]


@pytest.mark.parametrize("supplement_key", ["supplemental_audio_observations", "supplemental_observations"])
def test_selected_native_segment_archives_only_its_companions_and_whole_turn_summary(supplement_key):
    source = evidence()
    turn = source["turns"][0]
    turn["response_segments"] = [
        observation("Selected segment words", selected=True, response_id="r1",
                    provider_transcript={"text": "Conflicting provider words"},
                    supplemental_audio_observations=[{"transcript": "Conflicting old ASR"}]),
        observation("Other segment remains active", digest=OTHER_SHA, response_id="r2"),
    ]
    if supplement_key != "supplemental_audio_observations":
        first_segment = turn["response_segments"][0]
        first_segment[supplement_key] = first_segment.pop("supplemental_audio_observations")
    turn["response_sequence"] = [
        {"kind": "audio_segment", "segment_index": 0, "state_ref": "/initial_state"},
        {"kind": "tool_result", "state_ref": "/tools/0/after"},
        {"kind": "audio_segment", "segment_index": 1, "state_ref": "/tools/0/after"},
    ]
    before = deepcopy(source)
    result = apply_transcript_policy(source)
    new_turn = result["turns"][0]
    first, second = new_turn["response_segments"]
    assert first["scoring_use"] == "selected_reference"
    assert first["provider_transcript"]["scoring_use"] == "archive_only"
    assert first[supplement_key][0]["scoring_use"] == "archive_only"
    assert "scoring_use" not in second
    assert new_turn["response_audio"]["scoring_use"] == "archive_only"
    assert new_turn["response_text"]["scoring_use"] == "archive_only"
    assert new_turn["response_sequence"] == turn["response_sequence"]
    assert new_turn["response_segments"][1] == turn["response_segments"][1]
    assert source == before


def test_native_segments_take_priority_when_whole_turn_is_also_scribe():
    source = evidence()
    turn = source["turns"][0]
    turn["response_audio"] = observation("Whole-turn Scribe", selected=True)
    turn["response_segments"] = [observation("Segment Scribe", selected=True)]
    result = apply_transcript_policy(source)
    assert result["turns"][0]["response_audio"]["scoring_use"] == "archive_only"
    assert result["transcript_policy"]["selected_recordings"] == ["/turns/0/response_segments/0"]


def test_whole_turn_reference_never_invents_native_word_timing():
    source = evidence()
    turn = source["turns"][0]
    turn["response_audio"] = observation("Selected whole-turn words", selected=True)
    turn["response_segments"] = [observation("Old words", digest=OTHER_SHA,
                                            state_before_ref="/initial_state", state_after_ref="/initial_state")]
    turn["response_sequence"] = [{"kind": "audio_segment", "segment_index": 0}]
    result = apply_transcript_policy(source)
    assert result["turns"][0]["response_segments"][0]["scoring_use"] == "archive_only"
    assert result["turns"][0]["response_segments"][0]["state_before_ref"] == "/initial_state"
    assert result["turns"][0]["response_sequence"] == turn["response_sequence"]
    assert result["transcript_policy"]["whole_turn_text_assigns_native_timing"] is False


@pytest.mark.parametrize("source_name", ["model_output_text", "builtin_cascade_tts_input", "adapter_returned_text"])
def test_real_model_output_semantics_are_preserved(source_name):
    source = evidence()
    text = {"text": "Actual saved model output", "source": source_name,
            "semantic_authority": source_name != "adapter_returned_text"}
    source["turns"][0]["response_text"] = text
    source["turns"][0]["response_audio"] = observation("Different Scribe words", selected=True)
    result = apply_transcript_policy(source)
    assert result["turns"][0]["response_text"] == text
    assert result["transcript_policy"]["model_output_semantic_authority"] == "unchanged"


def test_selected_reference_only_archives_same_recording_review_sources():
    source = evidence()
    source["turns"][0]["caller_audio"] = observation("Selected caller words", selected=True)
    source["direct_audio_reviews"] = {
        "recordings": [{"sha256": SHA, "segments": [{"verbatim_transcript": "Old human words"}]},
                       {"sha256": OTHER_SHA, "segments": [{"verbatim_transcript": "Other recording"}]}],
        "speech_adjudications": {"adjudications": [{"sha256": SHA, "raw_user_reply": "Prior answer"},
                                                   {"sha256": OTHER_SHA, "raw_user_reply": "Unrelated answer"}]},
    }
    source["automatic_audio_reviews"] = [
        {"recording": "/turns/0/caller_audio", "observation": {"transcript": "Old observer"}},
        {"sha256": OTHER_SHA, "observation": {"transcript": "Unrelated observer"}},
    ]
    result = apply_transcript_policy(source)
    assert result["direct_audio_reviews"]["recordings"][0]["scoring_use"] == "archive_only"
    assert "scoring_use" not in result["direct_audio_reviews"]["recordings"][1]
    assert result["direct_audio_reviews"]["speech_adjudications"]["adjudications"][0]["scoring_use"] == "archive_only"
    assert "scoring_use" not in result["direct_audio_reviews"]["speech_adjudications"]["adjudications"][1]
    assert result["automatic_audio_reviews"][0]["scoring_use"] == "archive_only"
    assert "scoring_use" not in result["automatic_audio_reviews"][1]
    assert result["direct_audio_reviews"]["recordings"][0]["segments"][0]["verbatim_transcript"] == "Old human words"


def test_reused_identical_audio_cannot_reintroduce_older_transcript():
    source = evidence()
    source["turns"][0]["caller_audio"] = observation("Selected words", selected=True)
    result = apply_transcript_policy(source)
    assert result["turns"][0]["response_audio"]["scoring_use"] == "archive_only"
    assert result["turns"][0]["response_audio"]["transcript"] == source["turns"][0]["response_audio"]["transcript"]


@pytest.mark.parametrize("bad", [
    {"status": "missing"}, {"status": "invalid"}, {"status": "error"},
    {"audio": None}, {"sha256": "not-bound"}, {"transcript": ""}, {"transcript": None},
    {"selected_reference": {"provider": "elevenlabs", "model": "scribe_v2", "protocol": "elevenlabs_speech_to_text"}},
    {"selected_reference": True},
])
def test_invalid_or_failed_audio_cannot_be_promoted_to_selected_reference(bad):
    source = evidence()
    selected = observation(selected=True)
    selected.update(bad)
    source["turns"][0]["response_audio"] = selected
    with pytest.raises(ValueError, match="invalid_selected_scribe_reference"):
        apply_transcript_policy(source)


def test_unselected_missing_audio_or_asr_failure_remains_unavailable():
    source = evidence()
    source["turns"][0]["caller_audio"] = observation(selected=True)
    source["turns"][0]["response_audio"] = {"audio": None, "status": "missing", "transcript": None}
    result = apply_transcript_policy(source)
    assert result["turns"][0]["response_audio"] == source["turns"][0]["response_audio"]
    assert result["transcript_policy"]["missing_audio_or_asr_failure"] == "still_unavailable"


def test_old_sources_do_not_activate_policy_and_source_projection_is_idempotent():
    source = evidence()
    assert apply_transcript_policy(source) == source
    source["turns"][0]["response_audio"] = observation(selected=True)
    selected = apply_transcript_policy(source)
    assert apply_transcript_policy(selected) == selected
