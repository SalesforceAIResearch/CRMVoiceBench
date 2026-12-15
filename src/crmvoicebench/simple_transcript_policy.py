"""Select bound Scribe words for scoring while retaining every prior source.

This is a source-selection rule, not a transcription, calibration or score.
Callers must validate the original WAV and raw request/response before attaching
SELECTED_REFERENCE. This module does no IO and cannot authenticate that binding.
"""

from __future__ import annotations

import re
from copy import deepcopy

SELECTED_REFERENCE = {
    "provider": "elevenlabs",
    "model": "scribe_v3",
    "protocol": "elevenlabs_speech_to_text",
}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _nodes(evidence):
    for index, turn in enumerate(evidence.get("turns", [])):
        if not isinstance(turn, dict):
            continue
        for role in ("caller", "response"):
            node = turn.get(role + "_audio")
            if isinstance(node, dict):
                yield f"/turns/{index}/{role}_audio", node
        for segment_index, node in enumerate(turn.get("response_segments", [])):
            if isinstance(node, dict):
                yield f"/turns/{index}/response_segments/{segment_index}", node


def _archive(node):
    if isinstance(node, dict):
        node["scoring_use"] = "archive_only"


def _archive_companions(node):
    _archive(node.get("provider_transcript"))
    for key in ("supplemental_audio_observations", "supplemental_observations"):
        for item in node.get(key, []):
            _archive(item)


def _is_reference(node):
    marker = node.get("selected_reference")
    if marker is None:
        return False
    if (type(marker) is not dict
            or any(marker.get(key) != value for key, value in SELECTED_REFERENCE.items())
            or node.get("status") != "complete"
            or type(node.get("audio")) is not str or not node["audio"].strip()
            or type(node.get("sha256")) is not str or _SHA256.fullmatch(node["sha256"]) is None
            or type(node.get("transcript")) is not str or not node["transcript"].strip()):
        raise ValueError("invalid_selected_scribe_reference")
    return True


def apply_transcript_policy(evidence: dict) -> dict:
    """Copy and annotate scoring sources without changing words, lists or state.

    Native segment references take precedence over a whole-turn transcription
    of the same response. Unselected native segments remain available. A lone
    whole-turn reference supplies words, never a fabricated word/tool timeline.
    Actual model-output/TTS semantic text retains its separate authority.
    """
    if type(evidence) is not dict:
        raise ValueError("transcript_policy_evidence_must_be_object")
    result = deepcopy(evidence)
    result.pop("transcript_policy", None)
    nodes = list(_nodes(result))
    selected = [(pointer, node) for pointer, node in nodes if _is_reference(node)]
    if not selected:
        return result
    hashes = {node["sha256"] for _, node in selected}
    pointers = {pointer for pointer, _ in selected}
    for pointer, node in nodes:
        if pointer in pointers:
            node["scoring_use"] = "selected_reference"
            _archive_companions(node)
        elif node.get("sha256") in hashes:
            _archive(node)
            _archive_companions(node)
    for turn in result.get("turns", []):
        segments = turn.get("response_segments", [])
        selected_segments = [node for node in segments if _is_reference(node)]
        response = turn.get("response_audio")
        selected_response = isinstance(response, dict) and _is_reference(response)
        if selected_segments:
            _archive(response)
        elif selected_response:
            for node in segments:
                _archive(node)
                _archive_companions(node)
        if selected_segments or selected_response:
            text = turn.get("response_text")
            if isinstance(text, dict) and text.get("source") == "provider_output_transcript":
                _archive(text)
    speech = result.get("direct_audio_reviews")
    if isinstance(speech, dict):
        for recording in speech.get("recordings", []):
            if recording.get("sha256") in hashes:
                _archive(recording)
        adjudications = speech.get("speech_adjudications")
        if isinstance(adjudications, dict):
            for item in adjudications.get("adjudications", []):
                if item.get("sha256") in hashes:
                    _archive(item)
    for item in result.get("automatic_audio_reviews", []):
        if item.get("sha256") in hashes or item.get("recording") in pointers:
            _archive(item)
    result["transcript_policy"] = {
        "selected_reference": deepcopy(SELECTED_REFERENCE),
        "selected_recordings": [pointer for pointer, node in selected
                                if node.get("scoring_use") == "selected_reference"],
        "word_content": "selected_scribe_v3_transcript",
        "other_same_recording_sources": "archive_only",
        "old_disagreement_is_evidence_gap": False,
        "human_gold_required": False,
        "observer_calibration_required": False,
        "missing_audio_or_asr_failure": "still_unavailable",
        "model_output_semantic_authority": "unchanged",
        "whole_turn_text_assigns_native_timing": False,
        "acoustic_ground_truth_claimed": False,
    }
    return result
