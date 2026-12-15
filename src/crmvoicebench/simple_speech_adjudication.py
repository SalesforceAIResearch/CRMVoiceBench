"""Explicitly authorized, scoped speech adjudications; never business grades.

The caller pins one authorization artifact. Files cannot authorize themselves.
The one-way chain is caller -> authorization -> sidecar -> original human reply.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path

from .simple_audio import pcm_wav_duration

PROTOCOL = "bounded_spoken_letter_adjudication_v1"
CHOICE_PROTOCOL = "bounded_spoken_choice_adjudication_v1"
REPLY_PROTOCOL = "bounded_spoken_reply_adjudication_v1"
SIDECAR = "speech-adjudications.json"
_NAMES = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    "Ay", "Bee", "See", "Dee", "Ee", "Ef", "Gee", "Aitch", "Eye", "Jay", "Kay",
    "El", "Em", "En", "Oh", "Pee", "Cue", "Ar", "Ess", "Tee", "You", "Vee",
    "Double you", "Ex", "Why", "Zee",
), strict=True))


def _need(condition, message):
    if not condition:
        raise ValueError("speech_adjudication:" + message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _text(value):
    return type(value) is str and bool(value.strip())


def _strings(value):
    return type(value) is list and all(_text(item) for item in value)


def _json(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            _need(key not in value, "duplicate_JSON_key")
            value[key] = item
        return value

    value = json.loads(raw, object_pairs_hook=pairs)
    _need(type(value) is dict, "document_not_object")
    json.dumps(value, allow_nan=False)
    return value


def _bound(reference, root, *, external=False):
    _need(type(reference) is dict and set(reference) == {"path", "sha256"}, "invalid_reference")
    name, digest = reference["path"], reference["sha256"]
    _need(_text(name) and type(digest) is str and re.fullmatch("[a-f0-9]{64}", digest), "invalid_reference")
    path = Path(name)
    if not external:
        _need(not path.is_absolute() and ".." not in path.parts, "path_escape")
    path = (root / path).resolve()
    _need(external or path.is_relative_to(root.resolve()), "path_escape")
    raw = path.read_bytes()
    _need(_sha(raw) == digest, "artifact_SHA_mismatch")
    return path, raw


def _tokens(text):
    return re.findall(r"[a-z]+", text.casefold())


def load_speech_adjudications(run_dir, original, reviews, evidence_path, authorization):
    """Return a validated overlay, or None. Authorization is an explicit pin.

    The pin is supplied by the grading caller / release manifest, never read
    from the sidecar. SHA checks authenticate this archive chain, not a human
    listener's identity or acoustic infallibility. Root reviews semantic scope.
    """
    sidecar = evidence_path.parent / SIDECAR
    if not sidecar.exists():
        _need(authorization is None, "authorization_without_sidecar")
        return None
    _need(authorization is not None, "explicit_authorization_required")
    authority_path, authority_raw = _bound(authorization, run_dir, external=True)
    authority = _json(authority_raw)
    _need(set(authority) == {"format", "approved_for_bounded_speech_adjudication", "sidecar"},
          "invalid_authorization_fields")
    _need(authority["format"] == "crmvoicebench-speech-adjudication-authorization-v1"
          and authority["approved_for_bounded_speech_adjudication"] is True, "not_authorized")
    bound_sidecar, raw = _bound(authority["sidecar"], authority_path.parent, external=True)
    _need(bound_sidecar == sidecar.resolve(), "authorization_sidecar_mismatch")
    data = _json(raw)
    _need(set(data) == {"format", "case_id", "run_sha256", "speech_evidence_sha256", "adjudications"},
          "invalid_sidecar_fields")
    run_sha = _sha((run_dir / "run.json").read_bytes())
    protocol = data["format"]
    _need(protocol in {PROTOCOL, CHOICE_PROTOCOL, REPLY_PROTOCOL} and data["run_sha256"] == run_sha
          and data["case_id"] == original["case"]["case_id"], "run_binding_mismatch")
    _need(data["speech_evidence_sha256"] == _sha(evidence_path.read_bytes()), "speech_evidence_SHA_mismatch")
    entries = data["adjudications"]
    _need(type(entries) is list and bool(entries), "missing_adjudications")
    segments = {segment["id"]: (recording, segment) for recording in reviews["recordings"]
                for segment in recording["segments"]}
    ids, scopes, validated = set(), set(), []
    reply = protocol == REPLY_PROTOCOL
    for entry in entries:
        entry_fields = {
            "id", "turn_index", "role", "audio", "sha256", "human_observation", "selector",
            "scope_limitations", "content_uncertainties",
        } | ({"value", "spoken_form"} if reply else {"options", "selected_option"})
        _need(type(entry) is dict and set(entry) == entry_fields, "invalid_entry_fields")
        _need(_text(entry["id"]) and entry["id"] not in ids, "duplicate_or_invalid_id")
        ids.add(entry["id"])
        turn, role = entry["turn_index"], entry["role"]
        _need(type(turn) is int and 0 <= turn < len(original["turns"])
              and role in {"caller", "response"}, "invalid_turn_role")
        audio_name = original["turns"][turn][role + "_audio"]
        _need(entry["audio"] == audio_name
              and entry["sha256"] == original["media_sha256"][audio_name]
              == _sha((run_dir / audio_name).read_bytes()), "WAV_binding_mismatch")
        human_path, human_raw = _bound(entry["human_observation"], sidecar.parent)
        human = _json(human_raw)
        _need(human.get("audio_sha256") == entry["sha256"]
              and human.get("case_id") == data["case_id"]
              and _text(human.get("raw_question"))
              and _strings(human.get("presented_options"))
              and _text(human.get("raw_user_reply")), "human_record_mismatch")
        selector = entry["selector"]
        choice = protocol == CHOICE_PROTOCOL
        bounded = choice or reply
        if bounded:
            if reply:
                _need(type(selector) is dict
                      and set(selector) == {"question_item_id", "focus", "start_seconds", "end_seconds"}
                      and selector["focus"] == "bounded_question_reply"
                      and _text(selector["question_item_id"])
                      and selector["question_item_id"] == human.get("question_item_id")
                      and type(selector["start_seconds"]) in {int, float}
                      and type(selector["end_seconds"]) in {int, float}
                      and selector["start_seconds"] == 0
                      and selector["end_seconds"] == pcm_wav_duration((run_dir / audio_name).read_bytes()),
                      "reply_requires_original_full_WAV_question_context")
            else:
                _need(type(selector) is dict
                      and set(selector) == {"segment_id", "question_item_id", "focus"}
                      and selector["focus"] == "bounded_question_choice"
                      and _text(selector["question_item_id"])
                      and selector["question_item_id"] == human.get("question_item_id")
                      and selector["segment_id"] in segments, "invalid_choice_selector")
            _need(type(human.get("turn_index")) is int and human["turn_index"] == turn
                  and human.get("role") == role and _text(human.get("original_audio"))
                  and _sha(Path(human["original_audio"]).read_bytes()) == entry["sha256"]
                  and human.get("reply_received_in_active_user_message") is True
                  and human.get("manual_grade") is False
                  and human.get("apply_to_other_WAVs") is False, "human_choice_binding_mismatch")
        else:
            _need(type(selector) is dict and set(selector) == {"segment_id", "anchor", "focus"}
                  and _text(selector["anchor"]) and selector["focus"] == "next_spoken_letter"
                  and selector["segment_id"] in segments, "invalid_selector")
        focus = {}
        if not reply:
            recording, segment = segments[selector["segment_id"]]
            _need(recording["turn_index"] == turn and recording["role"] == role
                  and recording["sha256"] == entry["sha256"], "selector_recording_mismatch")
            _need(segment["start_seconds"] == 0
                  and segment["end_seconds"] == pcm_wav_duration((run_dir / audio_name).read_bytes()),
                  "selector_requires_full_recording_context")
            focus["selector_context"] = segment["verbatim_transcript"]
        if not bounded:
            anchor = _tokens(selector["anchor"])
            context = _tokens(segment["verbatim_transcript"])
            question = _tokens(human["raw_question"])
            _need(len(anchor) >= 3 and any(question[index:index + len(anchor)] == anchor
                                          for index in range(len(question) - len(anchor) + 1)),
                  "selector_not_in_question")
            starts = [index for index in range(len(context) - len(anchor) + 1)
                      if context[index:index + len(anchor)] == anchor]
            _need(len(starts) == 1 and starts[0] + len(anchor) < len(context), "selector_not_unique")
            focus_index = starts[0] + len(anchor)
            observed = context[focus_index]
            _need(len(observed) == 1
                  or any(context[focus_index:focus_index + len(_tokens(name))] == _tokens(name)
                         for name in _NAMES.values()),
                  "selector_not_at_letter")
            focus["selector_token_index"] = focus_index
        # Only one bounded resolution per recording in any variant.
        scope_key = (turn, role)
        _need(scope_key not in scopes, "overlapping_adjudications")
        scopes.add(scope_key)
        if reply:
            value, spoken = entry["value"], entry["spoken_form"]
            _need(_text(value) and value == human["raw_user_reply"] and spoken is None,
                  "reply_requires_literal_original_answer")
        else:
            options = entry["options"]
            _need(type(options) is list and len(options) >= 2
                  and [option.get("raw_option") for option in options if type(option) is dict]
                  == human["presented_options"], "options_mismatch")
            _need(len(set(human["presented_options"])) == len(options), "duplicate_options")
            for option in options:
                _need(type(option) is dict and set(option) == {"raw_option", "value", "spoken_form"},
                      "invalid_option")
                value, spoken = option["value"], option["spoken_form"]
                if value is None:
                    _need(spoken is None, "invalid_abstention")
                    continue
                if choice:
                    _need(value == option["raw_option"] and spoken is None,
                          "choice_requires_literal_option")
                    continue
                _need(type(value) is str and value in _NAMES and spoken == _NAMES[value],
                      "invalid_letter_normalization")
                pattern = (re.escape(value) + r"\s*(?:[（(]\s*(?:读作\s*)?"
                           + re.escape(spoken) + r"\s*[）)])?")
                _need(re.fullmatch(pattern, option["raw_option"].strip(), re.IGNORECASE),
                      "option_normalization_mismatch")
            selected = entry["selected_option"]
            _need(type(selected) is int and 0 <= selected < len(options), "invalid_selection")
            option = options[selected]
            _need(human["raw_user_reply"] == option["raw_option"]
                  and option["value"] is not None, "reply_not_clear_selected_option")
            value, spoken = option["value"], option["spoken_form"]
        _need(_strings(entry["scope_limitations"]) and bool(entry["scope_limitations"])
              and entry["content_uncertainties"] == [], "invalid_content_or_scope")
        if bounded:
            _need(entry["scope_limitations"] == human.get("scope_limitations"), "choice_scope_mismatch")
            focus["presented_options"] = deepcopy(human["presented_options"])
        validated.append({**deepcopy(entry), "value": value,
                          "spoken_form": spoken,
                          "raw_question": human["raw_question"], "raw_user_reply": human["raw_user_reply"],
                          **focus,
                          "human_observation": {"path": str(human_path), "sha256": _sha(human_raw)}})
    return {"protocol": protocol, "run_sha256": run_sha,
            "speech_evidence": {"path": str(evidence_path), "sha256": data["speech_evidence_sha256"]},
            "sidecar": {"path": str(sidecar.resolve()), "sha256": _sha(raw)},
            "authorization": {"path": str(authority_path), "sha256": _sha(authority_raw)},
            "adjudications": validated}
