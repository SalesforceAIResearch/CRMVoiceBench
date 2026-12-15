"""Unprompted Scribe v3 transcription for evaluation, with one HTTP attempt.

Official recorded-audio model and API references:
https://elevenlabs.io/docs/overview/capabilities/speech-to-text
https://elevenlabs.io/docs/api-reference/speech-to-text/convert

The adapter never loads a credentials file, approves calibration, supplies CRM
context or assigns a task score. The evaluator may select its text as the
spoken-word reference under the benchmark transcription policy. The service's original text,
word observations, duration and usage remain in the unmodified response bytes.
"""

from __future__ import annotations

import json
import math
import os
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from .simple_audio import pcm_wav_duration
from .simple_audio_review import AudioObservation, AudioObservationFailure, Calibration

MODEL = "scribe_v3"
BASE_URL = "https://api.elevenlabs.io/v1"
PROTOCOL = "elevenlabs_speech_to_text"
LIMITATIONS = [
    "ASR text is fallible measurement evidence, not acoustic ground truth or a task score.",
    "When selected by benchmark policy, Scribe v3 text supplies the spoken-word scoring reference; older ASR disagreement is archival.",
    "Repeated requests to the same model are not independent acoustic observers.",
    "Schema acceptance does not establish phonetic accuracy or approved calibration.",
    "Original response duration and usage are retained; missing usage or pricing means unknown cost.",
]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("elevenlabs_asr_invalid_response")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError("elevenlabs_asr_invalid_response")


def _parse_response(raw: bytes) -> dict[str, Any]:
    value = json.loads(raw, object_pairs_hook=_object, parse_constant=_invalid_constant)
    if (type(value) is not dict or value.get("error") is not None or value.get("detail") is not None
            or type(value.get("text")) is not str or not value["text"].strip()
            or any(name in value and value[name] != MODEL for name in ("model", "model_id"))):
        raise ValueError("elevenlabs_asr_invalid_response")
    return value


def _write_new(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def _replace_metadata(path: Path, metadata: dict[str, Any]) -> None:
    # Only the newly reserved call's metadata is updated; no shared hardlink is edited.
    pending = path.with_name(path.name + ".pending-" + uuid4().hex)
    _write_new(pending, _json_bytes(metadata))
    os.replace(pending, path)


class ElevenLabsASR:
    """Explicit credentials and optional, independently supplied calibration.

    ``transcribe`` persists its single-attempt reservation and exact request
    before HTTP. ``observe`` supplies the same protocol for bounded review,
    whose enclosing caller owns reservation and calibration checks.
    """

    model = MODEL
    protocol = PROTOCOL

    def __init__(
        self, *, api_key: str, timeout: float = 120, base_url: str = BASE_URL,
        calibration: Calibration | None = None,
    ) -> None:
        if (type(api_key) is not str or not api_key or not api_key.isascii()
                or any(character.isspace() or ord(character) < 33 or ord(character) == 127
                       for character in api_key)):
            raise ValueError("elevenlabs_asr_invalid_api_key")
        if (type(base_url) is not str or not base_url or not base_url.isascii()
                or any(character.isspace() or ord(character) < 33 or ord(character) == 127
                       for character in base_url)):
            raise ValueError("elevenlabs_asr_invalid_base_url")
        try:
            parts = urlsplit(base_url)
            valid = (bool(parts.hostname) and parts.username is None and parts.password is None
                     and not parts.query and not parts.fragment
                     and (parts.scheme == "https" or parts.scheme == "http"
                          and parts.hostname in {"localhost", "127.0.0.1", "::1"}))
            _port = parts.port
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("elevenlabs_asr_invalid_base_url")
        if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("elevenlabs_asr_invalid_timeout")
        if calibration is not None and not isinstance(calibration, Calibration):
            raise TypeError("elevenlabs_asr_invalid_calibration")
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url + "/speech-to-text"
        self.endpoint = self.url
        self.timeout = timeout
        self.calibration = calibration

    @classmethod
    def from_env(
        cls, *, timeout: float = 120, calibration: Calibration | None = None,
    ) -> ElevenLabsASR:
        selected = os.environ.get("ELEVENLABS_ASR_MODEL") or MODEL
        if selected != MODEL:
            raise ValueError("elevenlabs_asr_unsupported_model")
        return cls(api_key=os.environ.get("ELEVENLABS_API_KEY", ""), timeout=timeout,
                   base_url=os.environ.get("ELEVENLABS_ASR_BASE_URL") or BASE_URL,
                   calibration=calibration)

    def _prepare(self, wav_bytes: bytes) -> tuple[bytes, dict[str, Any]]:
        if type(wav_bytes) is not bytes:
            raise ValueError("elevenlabs_asr_requires_wav_bytes")
        pcm_wav_duration(wav_bytes)
        boundary = "cvb-elevenlabs-" + uuid4().hex
        body = (
            (f'--{boundary}\r\nContent-Disposition: form-data; name="model_id"\r\n\r\n{MODEL}\r\n'
             f'--{boundary}\r\nContent-Disposition: form-data; name="diarize"\r\n\r\nfalse\r\n'
             f'--{boundary}\r\nContent-Disposition: form-data; name="tag_audio_events"\r\n\r\nfalse\r\n'
             f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="recording.wav"\r\n'
             "Content-Type: audio/wav\r\n\r\n").encode("ascii")
            + wav_bytes + f"\r\n--{boundary}--\r\n".encode("ascii")
        )
        metadata = {"protocol": PROTOCOL, "method": "POST", "url": self.url,
                    "content_type": "multipart/form-data; boundary=" + boundary,
                    "http_status": None, "HTTP_attempts": 1, "retries": 0}
        return body, metadata

    def _exchange(self, body: bytes, metadata: dict[str, Any]) -> AudioObservation:
        request = Request(self.url, data=body, method="POST", headers={
            "xi-api-key": self._api_key, "Content-Type": metadata["content_type"],
        })
        raw = None
        try:
            with build_opener(_NoRedirect()).open(request, timeout=self.timeout) as response:
                metadata["http_status"] = response.status
                raw = response.read()
        except HTTPError as error:
            metadata["http_status"] = error.code
            try:
                raw = error.read()
            except IncompleteRead as partial:
                raw = partial.partial
            except (URLError, OSError, HTTPException):
                pass
            finally:
                error.close()
            raise AudioObservationFailure(body, raw, metadata) from None
        except IncompleteRead as error:
            raise AudioObservationFailure(body, error.partial, metadata) from None
        except (URLError, OSError, HTTPException):
            raise AudioObservationFailure(body, raw, metadata) from None
        try:
            if metadata["http_status"] != 200 or type(raw) is not bytes:
                raise ValueError("elevenlabs_asr_incomplete_response")
            value = _parse_response(raw)
        except (UnicodeError, ValueError, TypeError):
            raise AudioObservationFailure(body, raw, metadata) from None
        return AudioObservation(body, raw, {"transcript": value["text"]}, metadata)

    def observe(self, wav_bytes: bytes, prompt: str) -> AudioObservation:
        """Only the original WAV and fixed transport options reach the service."""
        del prompt
        return self._exchange(*self._prepare(wav_bytes))

    def transcribe(self, path: Path, record: Path) -> str:
        """Archive exactly one call, leaving transcript.json to the judge caller."""
        body, metadata = self._prepare(Path(path).read_bytes())
        record = Path(record)
        files = {suffix: record.with_suffix("." + suffix) for suffix in (
            "request.bin", "request.json", "response.bin", "error.json", "transcript.json",
        )}
        reservation = record.with_suffix(".transport")
        if any(item.exists() for item in files.values()) or reservation.exists():
            raise FileExistsError("elevenlabs_asr_record_already_exists")
        record.parent.mkdir(parents=True, exist_ok=True)
        reservation.mkdir(exist_ok=False)
        _write_new(files["request.bin"], body)
        _write_new(files["request.json"], _json_bytes(metadata))
        try:
            observed = self._exchange(body, metadata)
        except AudioObservationFailure as failure:
            if failure.response is not None:
                _write_new(files["response.bin"], failure.response)
            _replace_metadata(files["request.json"], metadata)
            _write_new(files["error.json"], _json_bytes({"error": "elevenlabs_asr_request_failed"}))
            raise
        _write_new(files["response.bin"], observed.response)
        _replace_metadata(files["request.json"], metadata)
        return observed.observation["transcript"]

    def validate(self, observation: AudioObservation, recording: dict[str, Any]) -> dict[str, Any]:
        """Apply schema checks offline; the enclosing gate checks calibration and WAV binding."""
        del recording
        limitations = list(LIMITATIONS)
        try:
            value = _parse_response(observation.response)
            if observation.observation != {"transcript": value["text"]}:
                raise ValueError("elevenlabs_asr_unbound_transcript")
        except (AttributeError, UnicodeError, ValueError, TypeError):
            return {"accepted": False, "reason": "Invalid or unbound transcription schema.",
                    "limitations": limitations}
        if not any(name in value for name in ("model", "model_id")):
            limitations.append(
                "The provider response omits model identity; the requested backend is not authenticated."
            )
        return {"accepted": True, "reason": "Provider text preserved verbatim; schema acceptance only.",
                "limitations": limitations}
