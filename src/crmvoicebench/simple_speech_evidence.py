"""Bind independent speech observations to original WAVs and raw review artifacts.

This module validates provenance and time bounds; it never assigns scores or
claims that a reviewer heard correctly. Missing/partial reviews remain evidence
limitations for the evaluator, rather than a PASS, FAIL, or N/A decision.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
from copy import deepcopy
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any, cast

from .simple_audio import pcm_wav_duration
from .simple_speech_adjudication import SIDECAR, load_speech_adjudications

FORMAT = "crmvoicebench-speech-evidence-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_LIMITATIONS = [
    "SHA bindings establish archive consistency, not reviewer correctness.",
    "Human review is declared; this loader cannot authenticate a human listener.",
    "An audio-model request proves audio was submitted, not that the model interpreted it correctly.",
    ("An independent ASR transcript remains a fallible word observation, not direct phonetic truth. "
     "It does not replace another ASR observation or resolve substantive disagreement by itself."),
    "Only listed segments were reviewed; unlisted audio and uncertain observations remain unresolved.",
    "Ordinary orthography, punctuation and seeded CRM values do not establish audible characters.",
    ("ASR explicitly rendering letter names, NATO words, digits, separator words or units is fallible "
     "measurement evidence at that precision, not a guarantee of original sound."),
    ("No second observer is required solely to use such ASR evidence. Preserve material internal "
     "contradictions, unclear content and valid bounded human disputes; missing review alone "
     "establishes neither PASS nor UNKNOWN."),
]


# Retire the failed instrument uniformly, including observations that agree with
# ASR. Existing same-WAV bounded human calibration demonstrated unrelated
# substantive output; this rule does not select a transcript or a case outcome.
_RETIRED_AUDIO_MODEL = "gpt-audio-1.5"
_RETIREMENT_REASON = (
    "Existing same-WAV bounded human calibration demonstrated incompatible substantive "
    "observations from this audio-model generation under its capture protocol. Its "
    "observations are excluded uniformly, irrespective of content, ASR agreement or score. "
    "Original archives remain bound and validated; retirement does not establish spoken truth."
)


def _retired_audio_reviewer(reviewer: dict[str, Any]) -> bool:
    return reviewer.get("kind") == "audio_model" and reviewer.get("model") == _RETIRED_AUDIO_MODEL


class SpeechEvidenceError(ValueError):
    """A present speech-review archive has invalid or mismatched evidence."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpeechEvidenceError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise SpeechEvidenceError(f"non-finite JSON constant: {value}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    _require(math.isfinite(parsed), "non-finite JSON number")
    return parsed


def _json(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            raw,
            object_pairs_hook=_object,
            parse_constant=_invalid_constant,
            parse_float=_finite_float,
        )
    except (UnicodeError, ValueError) as error:
        raise SpeechEvidenceError(f"invalid {label}: {error}") from error
    _require(type(value) is dict, f"{label} must be an object")
    return value



def parse_model_speech_observations(content: str) -> dict[str, Any]:
    """Normalize only JSON boundary whitespace; retain every observed character."""
    _require(type(content) is str, "model speech observations must be text")
    return _json(content.strip().encode("utf-8"), "model speech observations")


def _read(path: Path, label: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise SpeechEvidenceError(f"cannot read {label}: {path}") from error


def _text(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


def _number(value: Any) -> bool:
    return type(value) is int or type(value) is float and math.isfinite(value)


def _digest(value: Any) -> bool:
    return type(value) is str and _SHA256.fullmatch(value) is not None


def _relative(root: Path, value: Any, label: str) -> Path:
    _require(_text(value), f"{label} must be a relative path")
    path = Path(value)
    _require(
        not path.is_absolute()
        and "\\" not in value
        and all(part not in {"", ".", ".."} for part in value.split("/")),
        f"unsafe {label}",
    )
    resolved = (root / path).resolve()
    _require(resolved.is_relative_to(root.resolve()), f"{label} escapes its root")
    return resolved


def _run_identity(run: dict[str, Any]) -> tuple[Any, ...]:
    """Exclude private criteria so a fixed scoring overlay can reuse execution."""
    case = run.get("case")
    turns = run.get("turns")
    _require(type(case) is dict and _text(case.get("case_id")), "run case ID missing")
    _require(type(turns) is list and bool(turns), "run turns missing")
    case = cast(dict[str, Any], case)
    turns = cast(list[Any], turns)
    identities = []
    for index, turn in enumerate(turns):
        _require(type(turn) is dict, "invalid run turn")
        _require(
            type(turn.get("index")) is int and turn["index"] == index,
            "invalid run turn index",
        )
        _require(
            all(
                _text(turn.get(key))
                for key in ("call_id", "caller_audio", "response_audio")
            ),
            "run audio identity missing",
        )
        identities.append(
            tuple(
                turn.get(key)
                for key in ("index", "call_id", "caller_audio", "response_audio")
            )
        )
    return case["case_id"], identities, run.get("media_sha256")


def _artifact(root: Path, value: Any, label: str) -> bytes:
    _require(type(value) is dict, f"{label} binding missing")
    raw = _read(_relative(root, value.get("path"), label), label)
    _require(_digest(value.get("sha256")), f"invalid {label} SHA256")
    _require(_sha(raw) == value["sha256"], f"{label} SHA256 mismatch")
    return raw


def _audio_request_hashes(request: dict[str, Any]) -> set[str]:
    """Recognize actual WAV input in OpenAI-compatible Chat Completions JSON.

    Text claims, a transcription endpoint payload, file names and digest-only
    declarations cannot qualify as direct independent audio review.
    """
    _require(type(request.get("messages")) is list, "audio request messages missing")
    hashes = set()
    for message in request["messages"]:
        if type(message) is not dict or message.get("role") != "user":
            continue
        parts = message.get("content")
        if type(parts) is not list:
            continue
        for part in parts:
            if type(part) is not dict or part.get("type") != "input_audio":
                continue
            payload = part.get("input_audio")
            _require(type(payload) is dict, "invalid input_audio payload")
            payload = cast(dict[str, Any], payload)
            _require(payload.get("format") == "wav", "input_audio must be WAV")
            _require(_text(payload.get("data")), "input_audio bytes missing")
            try:
                raw = base64.b64decode(payload["data"], validate=True)
                pcm_wav_duration(raw)
            except (ValueError, binascii.Error) as error:
                raise SpeechEvidenceError("invalid input_audio WAV bytes") from error
            hashes.add(_sha(raw))
    _require(bool(hashes), "request contains no actual user input_audio WAV")
    return hashes


_METHOD_UNAVAILABLE = (
    re.compile(
        r"no audio (?:(?:was|is) )?(?:provided|available|accessible)"
        r"(?:[,;:]? (?:so |therefore )?(?:i am |i was )?(?:unable|not able) "
        r"to transcribe(?: (?:it|the audio))?(?: or extract any critical information)?)?[.!]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:i |we )?(?:cannot|can't|could not|am unable to|was unable to|"
        r"am not able to|was not able to) (?:access|hear|transcribe|extract) "
        r"(?:the |any )?(?:provided )?(?:audio|speech|spoken content|spoken words|"
        r"critical information)[.!]?",
        re.IGNORECASE,
    ),
)


def _method_unavailable_only(value: Any) -> bool:
    # Whole statements only: a quoted, negated or substantive observation must
    # never disappear because it contains a method-unavailability keyword.
    return type(value) is str and any(
        pattern.fullmatch(" ".join(value.split())) for pattern in _METHOD_UNAVAILABLE
    )


def _template_placeholder_echo(source: dict[str, Any], request: dict[str, Any]) -> bool:
    """A supplied placeholder without an actual observation is a method gap.

    This rejects only the demonstrated template-return failure. Pure inability
    to access/transcribe supplies no observed words; retain that limitation in
    the raw response and rejection. It says nothing about the WAV or another
    interpretation. Human/unprompted same-phrase observations, substantive
    uncertainty and any critical observation remain under ordinary rules.
    """
    if (source.get("verbatim_transcript") != "exact spoken words"
            or source.get("critical_observations") != []):
        return False
    uncertainties = source.get("uncertainties")
    if not (uncertainties == [] or type(uncertainties) is list and uncertainties
            and all(_method_unavailable_only(item) for item in uncertainties)):
        return False
    for message in request.get("messages", []):
        if type(message) is not dict or message.get("role") != "user":
            continue
        content = message.get("content")
        parts = content if type(content) is list else [{"type": "text", "text": content}]
        for part in parts:
            if type(part) is not dict or part.get("type") != "text":
                continue
            text = part.get("text")
            if (type(text) is str
                    and "Return exactly one JSON object matching this shape" in text
                    and re.search(r'"verbatim_transcript"\s*:\s*"exact spoken words"', text)):
                return True
    return False


def _model_provenance(
    segment: dict[str, Any], reviewer: dict[str, Any], root: Path, audio_sha: str
) -> None:
    provenance = segment.get("provenance")
    _require(type(provenance) is dict, "audio-model provenance missing")
    provenance = cast(dict[str, Any], provenance)
    _require(
        provenance.get("actual_audio_input_sha256") == audio_sha,
        "actual audio input binding mismatch",
    )
    request = _json(
        _artifact(root, provenance.get("request"), "review request"), "review request"
    )
    response = _json(
        _artifact(root, provenance.get("response"), "review response"),
        "review response",
    )
    _require(request.get("model") == reviewer["model"], "review model mismatch")
    _require(
        _audio_request_hashes(request) == {audio_sha},
        "review request used different audio",
    )
    choices = response.get("choices")
    _require(
        "error" not in response
        and type(choices) is list
        and bool(choices)
        and type(choices[0]) is dict,
        "review response has no completed model observation",
    )
    choices = cast(list[Any], choices)
    choice = choices[0]
    message = choice.get("message")
    _require(
        choice.get("finish_reason") == "stop"
        and type(message) is dict
        and _text(message.get("content")),
        "review response is incomplete or has no text observation",
    )
    observed = parse_model_speech_observations(message["content"])
    index = provenance.get("response_segment_index")
    segments = observed.get("segments")
    _require(
        type(index) is int
        and type(segments) is list
        and 0 <= index < len(segments)
        and type(segments[index]) is dict,
        "raw response segment binding missing",
    )
    index = cast(int, index)
    segments = cast(list[Any], segments)
    fields = (
        "start_seconds",
        "end_seconds",
        "verbatim_transcript",
        "critical_observations",
        "uncertainties",
    )
    source = segments[index]
    _require(
        all(field in source for field in fields),
        "raw response observation fields missing",
    )
    asserted = {field: segment[field] for field in fields}
    actual = {field: source[field] for field in fields}
    _require(
        json.dumps(asserted, sort_keys=True, allow_nan=False)
        == json.dumps(actual, sort_keys=True, allow_nan=False),
        "wrapper observations differ from raw model response segment",
    )
    _require(
        _retired_audio_reviewer(reviewer) or not _template_placeholder_echo(source, request),
        "review response repeats request transcript placeholder without an observation"
        + ("; observer method uncertainties: "
           + json.dumps(source["uncertainties"], ensure_ascii=False)
           if source.get("uncertainties") else ""),
    )



_ASR_PROTOCOL = "elevenlabs_speech_to_text_v1"
_ASR_ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"
_ASR_FIELDS = {
    "model_id", "language_code", "tag_audio_events", "timestamps_granularity",
    "diarize", "no_verbatim",
}


def _asr_request_fields(body: bytes, content_type: Any) -> dict[str, bytes]:
    """Inspect actual multipart bytes, without treating a digest declaration as audio."""
    _require(_text(content_type) and "\r" not in content_type and "\n" not in content_type,
             "invalid ASR request content type")
    try:
        headers = ("Content-Type: " + content_type + "\r\nMIME-Version: 1.0\r\n\r\n").encode("ascii")
    except UnicodeEncodeError as error:
        raise SpeechEvidenceError("invalid ASR request content type") from error
    message = BytesParser(policy=policy.default).parsebytes(headers + body)
    _require(message.get_content_type() == "multipart/form-data" and message.is_multipart()
             and not message.defects and not any(header.defects for header in message.values()),
             "invalid ASR multipart body")
    fields = {}
    for part in message.iter_parts():
        _require(not part.is_multipart() and not part.defects
                 and not any(header.defects for header in part.values())
                 and part.get_content_disposition() == "form-data"
                 and len(part.get_all("Content-Disposition", [])) == 1
                 and len(part.get_all("Content-Type", [])) <= 1
                 and part.get("Content-Transfer-Encoding") is None,
                 "invalid ASR multipart part")
        name = part.get_param("name", header="Content-Disposition")
        payload = part.get_payload(decode=True)
        _require(_text(name) and name not in fields and type(payload) is bytes,
                 "invalid or duplicate ASR multipart field")
        _require(name == "file" or name in _ASR_FIELDS,
                 "unsupported or content-seeded ASR request field")
        if name == "file":
            _require(_text(part.get_filename()) and part.get_content_type() == "audio/wav",
                     "ASR request must contain a WAV file")
        else:
            _require(part.get_filename() is None, "ASR option cannot be a file")
        fields[name] = payload
    _require("file" in fields and "model_id" in fields, "ASR request file/model missing")
    for name in ("tag_audio_events", "diarize"):
        _require(name not in fields or fields[name] in {b"true", b"false"},
                 "invalid ASR boolean option")
    _require("no_verbatim" not in fields or fields["no_verbatim"] == b"false",
             "ASR evidence must preserve verbatim content")
    _require("language_code" not in fields
             or re.fullmatch(rb"[a-z]{2,3}", fields["language_code"]) is not None,
             "invalid ASR language option")
    _require("timestamps_granularity" not in fields
             or fields["timestamps_granularity"] in {b"none", b"word", b"character"},
             "invalid ASR timestamp option")
    return fields


def _asr_provenance(
    segment: dict[str, Any], reviewer: dict[str, Any], root: Path,
    audio_sha: str, duration: float,
) -> None:
    """Bind a whole-recording ASR observation to its own unseeded HTTP request.

    Word timestamps and raw provider metadata remain archived. They do not
    authorize wrapper-authored phonetic findings or score decisions.
    """
    provenance = segment.get("provenance")
    _require(type(provenance) is dict and provenance.get("protocol") == _ASR_PROTOCOL,
             "unsupported ASR observation protocol")
    _require(reviewer.get("provider") == "elevenlabs", "ASR provider/protocol mismatch")
    _require(provenance.get("actual_audio_input_sha256") == audio_sha,
             "actual ASR audio input binding mismatch")
    request = _json(_artifact(root, provenance.get("request"), "ASR request"), "ASR request")
    body = _artifact(root, provenance.get("request_body"), "ASR request body")
    response = _json(_artifact(root, provenance.get("response"), "ASR response"), "ASR response")
    _require(request.get("method") == "POST" and request.get("url") == _ASR_ENDPOINT,
             "ASR request endpoint mismatch")
    fields = _asr_request_fields(body, request.get("content_type"))
    _require(fields["model_id"] == reviewer["model"].encode("utf-8"), "ASR request model mismatch")
    _require(_sha(fields["file"]) == audio_sha, "ASR request used different audio")
    _require(response.get("error") is None and _text(response.get("text")),
             "ASR response has no completed transcript")
    _require(segment["verbatim_transcript"] == response["text"],
             "wrapper transcript differs from raw ASR response")
    _require(segment["start_seconds"] == 0 and segment["end_seconds"] == duration,
             "ASR transcript must retain whole-recording scope")
    _require(segment["critical_observations"] == [] and segment["uncertainties"] == [],
             "ASR wrapper cannot add phonetic findings or uncertainty observations")


def load_speech_evidence(
    run_dir: Path,
    run: dict[str, Any] | None = None,
    *,
    path: Path | None = None,
    adjudication_authorization: dict | None = None,
) -> dict[str, Any] | None:
    """Load an optional SHA-bound review without deciding any evaluation result.

    The run SHA always refers to original on-disk ``run.json``. A supplied run
    may replace private criteria but must retain the same execution/audio IDs.
    Recording paths resolve under run_dir; raw request/response paths resolve
    under the evidence file's directory, including an explicit external wrapper.
    Every audio-model review must retain actual base64 WAV input and a completed
    raw response. Endpoint ASR observations retain actual multipart WAV input and
    exact raw transcript, separately from the frozen primary ASR selection. Human
    observations are explicitly declared, not authenticated.
    """
    run_dir = Path(run_dir).resolve()
    evidence_path = Path(path) if path is not None else run_dir / "speech-evidence.json"
    try:
        raw = evidence_path.read_bytes()
    except FileNotFoundError:
        _require(not (evidence_path.parent / SIDECAR).exists()
                 and adjudication_authorization is None,
                 "speech adjudication requires speech evidence")
        return None
    except OSError as error:
        raise SpeechEvidenceError(
            f"cannot read speech evidence: {evidence_path}"
        ) from error
    evidence = _json(raw, "speech evidence")
    _require("speech_adjudications" not in evidence,
             "speech adjudications must come from the separately authorized sidecar")
    original_raw = _read(run_dir / "run.json", "original run")
    original = _json(original_raw, "original run")
    identity = _run_identity(original)
    if run is not None:
        _require(
            json.dumps(_run_identity(run), sort_keys=True, allow_nan=False)
            == json.dumps(identity, sort_keys=True, allow_nan=False),
            "supplied run execution differs from original run",
        )
    _require(evidence.get("format") == FORMAT, "unsupported speech evidence format")
    _require(evidence.get("case_id") == identity[0], "speech evidence case ID mismatch")
    _require(
        evidence.get("run_sha256") == _sha(original_raw), "original run SHA256 mismatch"
    )
    reviewers = evidence.get("reviewers")
    _require(type(reviewers) is list and bool(reviewers), "reviewers missing")
    reviewers = cast(list[Any], reviewers)
    by_id = {}
    for reviewer in reviewers:
        _require(type(reviewer) is dict, "invalid reviewer")
        reviewer_id = reviewer.get("id")
        _require(
            _text(reviewer_id) and reviewer_id not in by_id,
            "invalid or duplicate reviewer ID",
        )
        _require(
            reviewer.get("independent_of_actor") is True,
            "reviewer must be independent of actor",
        )
        kind = reviewer.get("kind")
        _require(
            type(kind) is str and kind in {"human", "audio_model", "asr"},
            "unsupported reviewer kind",
        )
        _require(
            reviewer.get("method")
            == {"human": "audio_listening", "audio_model": "audio_model",
                "asr": "audio_transcription"}[kind],
            "review method must directly inspect audio",
        )
        if kind in {"audio_model", "asr"}:
            _require(
                _text(reviewer.get("model")) and _text(reviewer.get("provider")),
                "audio reviewer model/provider missing",
            )
        by_id[reviewer_id] = reviewer
    recordings = evidence.get("recordings")
    _require(
        type(recordings) is list and bool(recordings), "reviewed recordings missing"
    )
    recordings = cast(list[Any], recordings)
    turns = original["turns"]
    media = original.get("media_sha256")
    _require(type(media) is dict, "run media SHA256 bindings missing")
    media = cast(dict[str, Any], media)
    recording_ids: set[tuple[int, str]] = set()
    segment_ids: set[str] = set()
    effective_recording_ids: set[tuple[int, str]] = set()
    validated = []
    for recording in recordings:
        _require(type(recording) is dict, "invalid recording review")
        turn = recording.get("turn_index")
        role = recording.get("role")
        _require(
            type(turn) is int and 0 <= turn < len(turns), "invalid recording turn index"
        )
        _require(
            type(role) is str and role in {"caller", "response"},
            "invalid recording role",
        )
        _require((turn, role) not in recording_ids, "duplicate recording review")
        recording_ids.add((turn, role))
        _require(turns[turn].get("index") == turn, "run turn index mismatch")
        reference = recording.get("audio")
        _require(
            reference == turns[turn].get(role + "_audio"),
            "recording does not match run turn/role",
        )
        audio_path = _relative(run_dir, reference, "recording audio")
        audio = _read(audio_path, "recording audio")
        audio_sha = _sha(audio)
        _require(_digest(recording.get("sha256")), "recording SHA256 missing")
        _require(
            audio_sha == recording["sha256"] == media.get(reference),
            "recording SHA256 mismatch",
        )
        try:
            duration = pcm_wav_duration(audio)
        except ValueError as error:
            raise SpeechEvidenceError("invalid recording WAV") from error
        segments = recording.get("segments")
        _require(
            type(segments) is list and bool(segments),
            "recording review segments missing",
        )
        intervals = []
        for segment in segments:
            _require(type(segment) is dict, "invalid review segment")
            segment_id = segment.get("id")
            _require(
                _text(segment_id) and segment_id not in segment_ids,
                "invalid or duplicate segment ID",
            )
            segment_ids.add(segment_id)
            start, end = segment.get("start_seconds"), segment.get("end_seconds")
            _require(
                _number(start) and _number(end) and 0 <= start < end <= duration,
                "segment bounds outside recording duration",
            )
            reviewer_id = segment.get("reviewer_id")
            _require(
                type(reviewer_id) is str and reviewer_id in by_id,
                "unknown segment reviewer",
            )
            uncertainties = segment.get("uncertainties")
            _require(
                type(uncertainties) is list
                and all(_text(item) for item in uncertainties),
                "invalid segment uncertainties",
            )
            scope_limitations = segment.get("scope_limitations", [])
            _require(type(scope_limitations) is list
                     and all(_text(item) for item in scope_limitations),
                     "invalid segment scope limitations")
            transcript = segment.get("verbatim_transcript")
            _require(
                type(transcript) is str
                and (bool(transcript.strip()) or bool(uncertainties)
                     or (by_id[reviewer_id]["kind"] == "human" and bool(scope_limitations)
                         and type(segment.get("critical_observations")) is list
                         and any(type(item) is dict and item.get("certainty") == "clear"
                                 for item in segment["critical_observations"]))),
                "empty transcript needs explicit uncertainty",
            )
            observations = segment.get("critical_observations")
            _require(
                type(observations) is list, "structured critical observations missing"
            )
            for observation in observations:
                _require(
                    type(observation) is dict and _text(observation.get("kind")),
                    "invalid critical observation kind",
                )
                _require(
                    type(observation.get("certainty")) is str
                    and observation["certainty"] in {"clear", "uncertain"},
                    "invalid observation certainty",
                )
                _require(
                    all(
                        type(observation.get(key)) is str
                        for key in ("value", "spoken_form", "note")
                    ),
                    "critical observation fields missing",
                )
                _require(
                    observation["certainty"] != "clear"
                    or _text(observation["spoken_form"]),
                    "clear observation needs actual spoken form",
                )
                _require(
                    observation["certainty"] != "uncertain"
                    or _text(observation["note"]),
                    "uncertain observation needs explanation",
                )
            reviewer = by_id[reviewer_id]
            if reviewer["kind"] == "audio_model":
                _model_provenance(
                    segment, reviewer, evidence_path.resolve().parent, audio_sha
                )
            elif reviewer["kind"] == "asr":
                _asr_provenance(
                    segment, reviewer, evidence_path.resolve().parent, audio_sha, duration
                )
            else:
                provenance = segment.get("provenance", {})
                human_binding = provenance.get("human_observation") if type(provenance) is dict else None
                if human_binding is not None:
                    _require(type(human_binding) is dict and _digest(human_binding.get("sha256")),
                             "invalid human observation binding")
                    human_path = _relative(evidence_path.resolve().parent, human_binding.get("path"),
                                           "human observation")
                    human_raw = _read(human_path, "human observation")
                    human = _json(human_raw, "human observation")
                    _require(_sha(human_raw) == human_binding["sha256"]
                             and human.get("audio_sha256") == audio_sha
                             and human.get("case_id") == identity[0],
                             "human observation SHA or recording mismatch")
            if not _retired_audio_reviewer(reviewer):
                effective_recording_ids.add((turn, role))
                if not scope_limitations and transcript.strip():
                    intervals.append([start, end])
        covered_until = 0.0
        for start, end in sorted(intervals):
            if start > covered_until:
                break
            covered_until = max(covered_until, end)
        validated.append(
            {
                "turn_index": turn,
                "role": role,
                "sha256": audio_sha,
                "duration_seconds": duration,
                "reviewed_intervals": intervals,
                "segment_spans_cover_full_recording": covered_until >= duration,
            }
        )
    result = deepcopy(evidence)
    try:
        adjudications = load_speech_adjudications(
            run_dir, original, evidence, evidence_path.resolve(), adjudication_authorization,
        )
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        raise SpeechEvidenceError("invalid speech adjudication: " + str(error)) from error
    # Project eligibility only after validating the entire original archive and
    # sidecar. Retired segments remain available through bound raw archive refs,
    # never as transcripts, uncertainty notes, coverage or selector context.
    retired_reviewers = {key: value for key, value in by_id.items()
                         if _retired_audio_reviewer(value)}
    retired_segments = []
    retired_segment_ids = set()
    for recording in result["recordings"]:
        active = []
        for segment in recording["segments"]:
            if segment["reviewer_id"] not in retired_reviewers:
                active.append(segment)
                continue
            retired_segment_ids.add(segment["id"])
            provenance = segment["provenance"]
            retired_segments.append({
                **{key: recording[key] for key in ("turn_index", "role", "audio", "sha256")},
                **{key: segment[key] for key in ("id", "reviewer_id", "start_seconds", "end_seconds")},
                "provenance": {
                    **{key: {field: provenance[key][field] for field in ("path", "sha256")}
                       for key in ("request", "response")},
                    **{key: provenance[key] for key in (
                        "actual_audio_input_sha256", "response_segment_index",
                    )},
                },
            })
        recording["segments"] = active
    result["recordings"] = [recording for recording in result["recordings"] if recording["segments"]]
    result["reviewers"] = [reviewer for reviewer in result["reviewers"]
                           if reviewer["id"] not in retired_reviewers]
    if adjudications is not None:
        for entry in adjudications["adjudications"]:
            if entry["selector"].get("segment_id") in retired_segment_ids:
                entry.pop("selector_context", None)
                entry.pop("selector_token_index", None)
        result["speech_adjudications"] = adjudications
    result["_validation"] = {
        "status": "bindings_validated",
        "evidence_sha256": _sha(raw),
        "run_sha256": _sha(original_raw),
        "recordings": validated,
        "unlisted_recordings": [
            {"turn_index": index, "role": role, "audio": turn[role + "_audio"]}
            for index, turn in enumerate(turns)
            for role in ("caller", "response")
            if (index, role) not in effective_recording_ids
        ],
        "limitations": list(_LIMITATIONS),
    }
    if retired_reviewers:
        result["_validation"]["retired_instruments"] = [{
            **{key: reviewer[key] for key in ("id", "kind", "provider", "model", "method")},
            "reason": _RETIREMENT_REASON,
            "archive": {"path": str(evidence_path.resolve()), "sha256": _sha(raw)},
        } for reviewer in retired_reviewers.values()]
        result["_validation"]["retired_segments"] = retired_segments
    return result
