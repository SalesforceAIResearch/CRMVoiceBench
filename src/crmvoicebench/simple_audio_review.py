"""Bound optional speech observations without claiming acoustic ground truth.

Production supplies no observer by default. A configured observer is trusted
application code, with an independently reviewed calibration report and an
offline, preregistered acceptance method. Neither that report's presence nor
this module authenticates its scientific validity. Model confidence, matching
votes and generated acoustic explanations are never acceptance rules here.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from .simple_audio import pcm_wav_duration
from .simple_speech_evidence import _asr_request_fields, _audio_request_hashes
from .simple_speech_evidence import _json as _speech_json

FORMAT = "crmvoicebench-bounded-audio-review-v1"
CALIBRATION_FORMAT = "crmvoicebench-audio-observer-calibration-v1"
MAX_RECORDINGS = 2
PROMPT = (
    "Listen to this complete customer-service recording. Report only the words "
    "you can actually hear, with any uncertainty. Do not infer missing words or "
    "names from what would make sense. Do not assess task success or assign scores."
)
LIMITATIONS = [
    "A calibrated observer remains fallible; an accepted observation is not acoustic ground truth.",
    "Input and archive hashes establish consistency, not that an observer heard correctly.",
    "Only the bound complete recording was observed; other recordings remain unreviewed.",
]
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_RECORDING = re.compile(
    r"/turns/(0|[1-9][0-9]*)/(caller_audio|response_audio|response_segments/(0|[1-9][0-9]*))\Z"
)


@dataclass(frozen=True)
class Calibration:
    """An application-approved instrument, bound to its reviewed local report."""

    instrument_id: str
    report: Path
    report_sha256: str


@dataclass(frozen=True)
class AudioObservation:
    """Unmodified provider payloads, plus their adapter-parsed observation.

    The trusted adapter must capture actual request/response bytes, without
    credentials in either payload. These are never substituted by a summary.
    """

    request: bytes
    response: bytes
    observation: dict[str, Any]
    request_metadata: dict[str, Any] | None = None


class AudioObservationFailure(Exception):
    """Preserve provider payloads when a configured adapter's request fails.

    Adapters must use this after starting a provider request. A response may be
    absent after a timeout; its cost remains unknown rather than assumed zero.
    """

    def __init__(self, request: bytes, response: bytes | None = None,
                 request_metadata: dict[str, Any] | None = None):
        super().__init__("audio_observer_request_failed")
        self.request = request
        self.response = response
        self.request_metadata = request_metadata


class AudioObserver(Protocol):
    """Only explicitly audited adapters may implement this trust boundary.

    ``observe`` performs at most one provider request, without retries, and must
    return its complete raw request/response, including provider usage. It sees
    only original WAV bytes and the generic prompt. ``validate`` performs no
    network requests: it applies the report's preregistered acceptance rule,
    independently of an observer's asserted confidence or acoustic narrative.
    Failed requests raise ``AudioObservationFailure`` with available raw bytes.
    """

    calibration: Calibration

    def observe(self, wav_bytes: bytes, prompt: str) -> AudioObservation: ...

    def validate(self, observation: AudioObservation, recording: dict[str, Any]) -> dict[str, Any]: ...


def _need(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("audio_review_" + reason)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: Any) -> bool:
    return type(value) is str and _SHA.fullmatch(value) is not None


def _text(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


def _texts(value: Any) -> bool:
    return type(value) is list and bool(value) and all(_text(item) for item in value)


def _safe_name(name: Any) -> bool:
    return (_text(name) and not Path(name).is_absolute() and "\\" not in name
            and all(part not in {"", ".", ".."} for part in name.split("/")))


def _write(path: Path, value: Any) -> None:
    # Existing artifacts must never be silently replaced, including on restart.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def validate_requests(requests: list[dict], parsed_rows: list[dict], evidence: dict) -> list[dict]:
    """Bind requests to material gaps and exactly cited recording objects.

    This is a shape/source check, not proof that a claimed gap is meaningful.
    One original WAV can serve several separately retained requirement gaps.
    """
    _need(type(requests) is list and type(parsed_rows) is list, "invalid_requests")
    rows = {row["id"]: row for row in parsed_rows}
    _need(len(rows) == len(parsed_rows), "duplicate_requirement")
    targets: dict[str, dict] = {}
    seen = set()
    for request in requests:
        _need(type(request) is dict and set(request) == {
            "requirement_id", "gap_index", "recording",
        }, "invalid_request")
        identifier, gap, pointer = (
            request["requirement_id"], request["gap_index"], request["recording"],
        )
        _need(type(identifier) is str and identifier in rows, "unknown_requirement")
        row = rows[identifier]
        _need(row.get("status") in {"unknown", "fail"}, "request_without_material_gap")
        gaps = row.get("evidence_gaps")
        _need(type(gaps) is list and type(gap) is int and 0 <= gap < len(gaps),
              "invalid_gap_index")
        match = _RECORDING.fullmatch(pointer) if type(pointer) is str else None
        _need(match is not None, "invalid_recording_pointer")
        assert match is not None
        citations = row.get("evidence", [])
        _need(type(citations) is list and any(
            type(citation) is str and (citation == pointer or citation.startswith(pointer + "/"))
            for citation in citations
        ), "recording_not_cited")
        turn_index, name, segment = int(match[1]), match[2], match[3]
        turns = evidence.get("turns")
        _need(type(turns) is list and turn_index < len(turns), "unknown_turn")
        assert isinstance(turns, list)
        turn = turns[turn_index]
        _need(type(turn) is dict and turn.get("index") == turn_index, "invalid_turn")
        if segment is None:
            node = turn.get(name)
        else:
            segments = turn.get("response_segments")
            _need(type(segments) is list and int(segment) < len(segments), "unknown_segment")
            assert isinstance(segments, list)
            node = segments[int(segment)]
        _need(type(node) is dict and _text(node.get("audio")) and _digest(node.get("sha256")),
              "unbound_recording")
        _need(_safe_name(node["audio"]), "invalid_audio_path")
        _need(node.get("status") not in {"missing", "invalid"}, "unavailable_recording")
        role = "caller" if name == "caller_audio" else "response"
        recording = {"recording": pointer, "turn_index": turn_index, "role": role,
                     "audio": node["audio"], "sha256": node["sha256"]}
        digest = recording["sha256"]
        target = targets.setdefault(digest, {**recording, "requests": [], "recordings": []})
        identity = (identifier, gap, pointer)
        if identity not in seen:
            target["requests"].append(deepcopy(request))
            seen.add(identity)
        if recording not in target["recordings"]:
            target["recordings"].append(recording)
    return sorted(targets.values(), key=lambda item: (
        item["turn_index"], item["role"], item["recording"], item["sha256"],
    ))


def _relative(root: Path, name: Any) -> Path:
    _need(_safe_name(name), "invalid_audio_path")
    assert isinstance(name, str)
    path = Path(name)
    resolved = (root / path).resolve()
    _need(resolved.is_relative_to(root), "audio_path_escape")
    return resolved


_ASR_LIMITATIONS = [
    "A dedicated ASR transcript is a fallible word observation, not phonetic truth.",
    ("The request model and endpoint are bound; backend model identity is not authenticated, "
     "and transcription responses may omit model identity."),
    ("Repeating the same ASR model is not an independent instrument or a resolution of "
     "substantive same-audio disagreement."),
]
_TRANSCRIPTION_PROTOCOLS = {"audio_transcriptions", "elevenlabs_speech_to_text"}
_ASR_METADATA_FIELDS = {
    "protocol", "method", "url", "content_type", "http_status", "HTTP_attempts", "retries",
}


def _asr_endpoint(value: Any, protocol: str = "audio_transcriptions") -> bool:
    suffix = {"audio_transcriptions": "/audio/transcriptions",
              "elevenlabs_speech_to_text": "/speech-to-text"}.get(protocol)
    if suffix is None or not _text(value) or any(character.isspace() for character in value):
        return False
    try:
        parsed = urlsplit(value)
        _port = parsed.port
        return (bool(parsed.hostname) and parsed.username is None and parsed.password is None
                and not parsed.query and not parsed.fragment
                and parsed.path.endswith(suffix)
                and (parsed.scheme == "https" or parsed.scheme == "http"
                     and parsed.hostname in {"localhost", "127.0.0.1", "::1"}))
    except ValueError:
        return False


def _asr_metadata(value: Any, endpoint: str, protocol: str = "audio_transcriptions") -> dict:
    # Never archive arbitrary headers or credential-bearing metadata.
    _need(type(value) is dict and set(value) == _ASR_METADATA_FIELDS,
          "invalid_transcription_metadata")
    _need(protocol in _TRANSCRIPTION_PROTOCOLS and value["protocol"] == protocol
          and value["method"] == "POST"
          and value["url"] == endpoint and _asr_endpoint(endpoint, protocol),
          "transcription_protocol_mismatch")
    _need(_text(value["content_type"]) and "\r" not in value["content_type"]
          and "\n" not in value["content_type"], "invalid_transcription_content_type")
    _need(type(value["HTTP_attempts"]) is int and value["HTTP_attempts"] == 1
          and type(value["retries"]) is int and value["retries"] == 0,
          "transcription_attempt_budget_mismatch")
    status = value["http_status"]
    _need(status is None or type(status) is int and 100 <= status <= 599,
          "invalid_transcription_http_status")
    return deepcopy(value)


def _transcription_fields(body: bytes, content_type: str) -> dict[str, bytes]:
    # Match the existing speech-evidence MIME checks, with the dedicated API's
    # three-field contract; the ElevenLabs parser requires model_id instead.
    try:
        headers = ("Content-Type: " + content_type + "\r\nMIME-Version: 1.0\r\n\r\n").encode("ascii")
    except UnicodeError:
        raise ValueError("audio_review_invalid_transcription_content_type") from None
    message = BytesParser(policy=policy.default).parsebytes(headers + body)
    _need(message.get_content_type() == "multipart/form-data" and message.is_multipart()
          and not message.defects and not any(header.defects for header in message.values())
          and len(message.get_params()) == 2
          and _text(message.get_boundary()) and len(message.get_boundary()) <= 70
          and not (message.preamble or "").strip() and not (message.epilogue or "").strip(),
          "invalid_transcription_multipart")
    fields = {}
    for part in message.iter_parts():
        _need(not part.is_multipart() and not part.defects
              and not any(header.defects for header in part.values())
              and part.get_content_disposition() == "form-data"
              and len(part.get_all("Content-Disposition", [])) == 1
              and len(part.get_all("Content-Type", [])) <= 1
              and part.get("Content-Transfer-Encoding") is None,
              "invalid_transcription_part")
        name = part.get_param("name", header="Content-Disposition")
        payload = part.get_payload(decode=True)
        _need(type(name) is str and name in {"model", "response_format", "file"}
              and name not in fields and type(payload) is bytes,
              "invalid_transcription_field")
        if name == "file":
            _need(_text(part.get_filename()) and part.get_content_type() == "audio/wav",
                  "invalid_transcription_file")
        else:
            _need(part.get_filename() is None, "transcription_option_is_file")
        fields[name] = payload
    _need(set(fields) == {"model", "response_format", "file"}
          and fields["response_format"] == b"json", "invalid_transcription_fields")
    return fields



def _elevenlabs_fields(body: bytes, content_type: str, model: str) -> dict[str, bytes]:
    _need(type(body) is bytes and _text(model), "invalid_elevenlabs_request")
    fields = _asr_request_fields(body, content_type)
    _need(set(fields) == {"model_id", "file", "diarize", "tag_audio_events"}
          and fields["diarize"] == b"false" and fields["tag_audio_events"] == b"false",
          "invalid_elevenlabs_fields")
    _need(fields["model_id"] == model.encode(), "changed_instrument")
    return fields


def validate_elevenlabs_request(
    body: bytes, content_type: str, *, model: str, wav_bytes: bytes,
) -> dict[str, bytes]:
    """Bind one unseeded Scribe request to the complete original PCM WAV.

    Reuse the historical ElevenLabs MIME parser and narrow this execution
    contract to fixed options. No language hints, keyterms or prompts qualify.
    """
    _need(type(wav_bytes) is bytes, "invalid_elevenlabs_request")
    fields = _elevenlabs_fields(body, content_type, model)
    _need(fields["file"] == wav_bytes, "provider_request_audio_mismatch")
    pcm_wav_duration(fields["file"])
    return fields


def _calibration(observer: Any) -> dict | None:
    calibration = getattr(observer, "calibration", None)
    if not isinstance(calibration, Calibration) or not _text(calibration.instrument_id):
        return None
    if not (_digest(calibration.report_sha256) and callable(getattr(observer, "observe", None))
            and callable(getattr(observer, "validate", None))):
        return None
    try:
        raw = Path(calibration.report).read_bytes()
        report = json.loads(raw)
    except (OSError, ValueError, TypeError):
        return None
    if not (type(report) is dict and _sha(raw) == calibration.report_sha256
            and report.get("format") == CALIBRATION_FORMAT
            and report.get("status") == "approved"
            and report.get("instrument_id") == calibration.instrument_id
            and report.get("scope") == "material_speech_conflicts"
            and _text(report.get("acceptance_protocol"))
            and _texts(report.get("limitations"))
            and _text(report.get("model")) and report["model"] != "gpt-audio-1.5"):
        return None
    protocol = report.get("request_protocol", "chat_completions")
    if type(protocol) is not str or protocol not in _TRANSCRIPTION_PROTOCOLS | {"chat_completions"}:
        return None
    if protocol in _TRANSCRIPTION_PROTOCOLS and not _asr_endpoint(report.get("endpoint"), protocol):
        return None
    return {"instrument_id": calibration.instrument_id,
            "report_sha256": calibration.report_sha256, "report": report}


@contextmanager
def _locked(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "reservation.lock").open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _reserve(root: Path, run_sha256: str, audio_sha256: str, archive: str) -> tuple[str, str | None]:
    """Reserve before calling; a failed or interrupted slot is never reassigned."""
    with _locked(root):
        free = None
        for number in range(MAX_RECORDINGS):
            slot = root / f"slot-{number}"
            if not slot.exists():
                if free is None:
                    free = slot
                continue
            claim = slot / "reservation.json"
            if not claim.exists():
                continue  # An interrupted reservation still consumes its slot.
            saved = json.loads(claim.read_bytes())
            _need(saved.get("run_sha256") == run_sha256, "changed_budget_binding")
            if saved.get("audio_sha256") == audio_sha256:
                return "already_attempted", saved.get("archive")
        if free is None:
            return "budget_exhausted", None
        free.mkdir(exist_ok=False)
        _write(free / "reservation.json", {"run_sha256": run_sha256,
               "audio_sha256": audio_sha256, "archive": archive})
        return "reserved", archive


def claim_correction(directory: Path, run_sha256: str, archive: Path) -> bool:
    """Consume the run's one correction allowance before its judge request.

    A failed/interrupted correction remains spent. The caller must only claim
    after accepting new observations; this function does not judge evidence.
    """
    directory, archive = Path(directory).resolve(), Path(archive).resolve()
    _need(_digest(run_sha256), "invalid_run_sha256")
    _need(archive.is_relative_to(directory) and archive != directory, "archive_path_escape")
    root = directory / "evaluation" / "bounded-audio-review-budget-v1" / run_sha256
    _need(root.resolve().is_relative_to(directory), "budget_path_escape")
    with _locked(root):
        claim = root / "correction"
        if claim.exists():
            return False
        claim.mkdir(exist_ok=False)
        _write(claim / "reservation.json", {"run_sha256": run_sha256,
               "archive": archive.relative_to(directory).as_posix()})
        return True


def _archive_observation(
    observation: AudioObservation, clip_archive: Path, digest: str, model: str,
    calibration_report: dict | None = None,
) -> tuple[dict, dict | None]:
    _need(isinstance(observation, AudioObservation), "incomplete_observation_archive")
    _need(type(observation.request) is bytes and type(observation.response) is bytes,
          "missing_raw_provider_payloads")
    payloads = {"request.bin": observation.request, "response.bin": observation.response}
    for name, raw in payloads.items():
        with (clip_archive / name).open("xb") as stream:
            stream.write(raw)
    report = calibration_report or {}
    protocol = report.get("request_protocol", "chat_completions")
    _need(type(observation.observation) is dict, "invalid_observation_response")
    if protocol in _TRANSCRIPTION_PROTOCOLS:
        metadata = _asr_metadata(observation.request_metadata, report.get("endpoint"), protocol)
        _write(clip_archive / "provider-request-metadata.json", metadata)
        payloads["provider-request-metadata.json"] = (clip_archive / "provider-request-metadata.json").read_bytes()
        _need(metadata["http_status"] == 200, "incomplete_observation_response")
        if protocol == "elevenlabs_speech_to_text":
            fields = _elevenlabs_fields(observation.request, metadata["content_type"], model)
        else:
            fields = _transcription_fields(observation.request, metadata["content_type"])
            _need(fields["model"] == model.encode(), "changed_instrument")
        _need(_sha(fields["file"]) == digest, "provider_request_audio_mismatch")
        pcm_wav_duration(fields["file"])
        response = _speech_json(observation.response, "transcription response")
        _need(response.get("error") is None and _text(response.get("text")),
              "invalid_observation_response")
        model_fields = ("model", "model_id") if protocol == "elevenlabs_speech_to_text" else ("model",)
        _need(all(key not in response or response[key] == model for key in model_fields),
              "changed_returned_instrument")
        _need(observation.observation == {"transcript": response["text"]},
              "unbound_parsed_observation")
        usage = response.get("usage")  # No usage is unknown, never a zero-token claim.
    else:
        _need(protocol == "chat_completions" and observation.request_metadata is None,
              "observation_protocol_mismatch")
        request, response = json.loads(observation.request), json.loads(observation.response)
        _need(type(request) is dict and request.get("model") == model, "changed_instrument")
        _need(_audio_request_hashes(request) == {digest}, "provider_request_audio_mismatch")
        messages = request.get("messages")
        _need(type(messages) is list and len(messages) == 1 and messages[0].get("role") == "user",
              "nonblind_observation_request")
        parts = messages[0].get("content")
        _need(type(parts) is list and len(parts) == 2
              and {part.get("type") for part in parts} == {"text", "input_audio"}
              and next(part.get("text") for part in parts if part.get("type") == "text") == PROMPT,
              "nonblind_observation_request")
        _need(type(response) is dict, "invalid_observation_response")
        _need(response.get("model") == model, "changed_returned_instrument")
        choices = response.get("choices")
        _need(type(choices) is list and len(choices) == 1 and choices[0].get("finish_reason") == "stop",
              "incomplete_observation_response")
        content = choices[0].get("message", {}).get("content")
        _need(type(content) is str and json.loads(content) == observation.observation,
              "unbound_parsed_observation")
        usage = response.get("usage", {})
    _write(clip_archive / "observation.json", observation.observation)
    bindings = {name: {"file": name, "sha256": _sha(raw)} for name, raw in payloads.items()}
    return bindings, usage


def run_bounded_review(
    targets: list[dict], directory: Path, archive: Path, run_sha256: str,
    observer: AudioObserver | None = None,
    *, primary_instrument: dict | None = None,
) -> dict:
    """Observe at most two original WAVs, once each, without grading any case.

    The caller owns whole-case correction (at most one) and must preserve this
    report even if correction fails. No calibration means zero observer calls.
    Existing attempts are reported, never retried or selected by their score.
    An observer matching the primary transcription instrument consumes no budget.
    """
    directory, archive = Path(directory).resolve(), Path(archive).resolve()
    _need(archive.is_relative_to(directory) and archive != directory, "archive_path_escape")
    _need(_digest(run_sha256), "invalid_run_sha256")
    _need(type(targets) is list, "invalid_targets")
    archive.mkdir(parents=True, exist_ok=False)
    calibration = _calibration(observer)
    same_as_primary = (
        calibration is not None
        and calibration["report"].get("request_protocol") in _TRANSCRIPTION_PROTOCOLS
        and type(primary_instrument) is dict
        and primary_instrument.get("protocol") == calibration["report"]["request_protocol"]
        and primary_instrument.get("model") == calibration["report"]["model"]
        and primary_instrument.get("endpoint") == calibration["report"]["endpoint"]
    )
    report: dict[str, Any] = {"format": FORMAT, "run_sha256": run_sha256,
              "maximum_unique_recordings": MAX_RECORDINGS,
              "maximum_requests_per_recording": 1, "logical_observer_retries": 0,
              "provider_HTTP_attempts": None,
              "observer_requests": 0, "calibration": calibration, "targets": [],
              "limitations": list(LIMITATIONS),
              "status": ("not_requested" if not targets else
                         "observer_not_calibrated" if calibration is None else
                         "same_as_primary_instrument" if same_as_primary else "completed")}
    provider_prompt = PROMPT
    if calibration is not None and calibration["report"].get("request_protocol") in _TRANSCRIPTION_PROTOCOLS:
        report["limitations"].extend(_ASR_LIMITATIONS)
        provider_prompt = None
    _write(archive / "configuration.json", {**deepcopy(report), "prompt": provider_prompt})
    accepted = []
    seen = set()
    for index, target in enumerate(targets):
        entry = {"target": deepcopy(target), "status": (
            "same_as_primary_instrument" if same_as_primary else "observer_not_calibrated")}
        report["targets"].append(entry)
        digest = target.get("sha256")
        _need(_digest(digest), "invalid_target_sha256")
        assert isinstance(digest, str)
        if digest in seen:
            entry["status"] = "duplicate_recording"
            continue
        seen.add(digest)
        if calibration is None or same_as_primary:
            continue
        clip_archive = archive / f"recording-{index:03d}"
        try:
            raw = _relative(directory, target.get("audio")).read_bytes()
            _need(_sha(raw) == digest, "changed_recording")
            duration = pcm_wav_duration(raw)
            for alias in target.get("recordings", []):
                alias_raw = _relative(directory, alias.get("audio")).read_bytes()
                _need(alias.get("sha256") == digest and _sha(alias_raw) == digest,
                      "changed_recording_alias")
            status, previous = _reserve(
                _relative(directory, f"evaluation/bounded-audio-review-budget-v1/{run_sha256}"),
                run_sha256, digest, clip_archive.relative_to(directory).as_posix(),
            )
            entry["status"] = status
            if previous is not None:
                entry["archive"] = previous
            if status != "reserved":
                continue
            clip_archive.mkdir(exist_ok=False)
            with (clip_archive / "input.wav").open("xb") as stream:
                stream.write(raw)
            _write(clip_archive / "request.json", {"prompt": provider_prompt, "audio_sha256": digest,
                   "duration_seconds": duration, "calibration": calibration})
            report["observer_requests"] += 1
            assert observer is not None
            observation = observer.observe(raw, PROMPT)
            bindings, usage = _archive_observation(
                observation, clip_archive, digest, calibration["report"]["model"], calibration["report"],
            )
            validation = observer.validate(deepcopy(observation), {
                "audio_sha256": digest, "duration_seconds": duration,
            })
            _need(type(validation) is dict and type(validation.get("accepted")) is bool
                  and _text(validation.get("reason")) and _texts(validation.get("limitations")),
                  "invalid_acceptance")
            _write(clip_archive / "validation.json", validation)
            entry["status"] = "accepted_observation" if validation["accepted"] else "unresolved"
            entry["validation"] = deepcopy(validation)
            if validation["accepted"]:
                accepted.append({**deepcopy(target), "observation": deepcopy(observation.observation),
                                 "source_artifacts": bindings, "usage": usage,
                                 "validation": deepcopy(validation),
                                 "archive": clip_archive.relative_to(directory).as_posix(),
                                 "limitations": [*report["limitations"], *calibration["report"]["limitations"],
                                                 *validation["limitations"]]})
        except Exception as failure:  # noqa: BLE001 -- observation failure must preserve first judgment
            entry["status"] = "observation_failed"
            entry["error"] = {"type": type(failure).__name__}
            if clip_archive.exists():
                if isinstance(failure, AudioObservationFailure):
                    for name, payload in (("request.bin", failure.request),
                                          ("response.bin", failure.response)):
                        if type(payload) is bytes:
                            with (clip_archive / name).open("xb") as stream:
                                stream.write(payload)
                    if failure.request_metadata is not None:
                        try:
                            metadata = _asr_metadata(
                                failure.request_metadata, calibration["report"].get("endpoint"),
                                calibration["report"].get("request_protocol", "chat_completions"),
                            )
                        except ValueError:
                            entry["error"]["metadata_rejected"] = True
                        else:
                            _write(clip_archive / "provider-request-metadata.json", metadata)
                _write(clip_archive / "failure.json", entry["error"])
    if targets and calibration is not None and not same_as_primary and not accepted:
        report["status"] = "no_accepted_observations"
    result = {"accepted_observations": accepted, "report": report}
    _write(archive / "report.json", report)
    _write(archive / "accepted-observations.json", accepted)
    return result
