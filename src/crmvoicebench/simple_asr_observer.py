"""A single-attempt, unprompted transcription observer; never a speech oracle.

This adapter does not load credentials or approve its own calibration. The
bounded-review caller must independently accept the calibration before calling
it. Direct diagnostic use does not establish that acceptance. Only original WAV
bytes reach the service: no expected values, CRM context or competing transcripts.
"""

from __future__ import annotations

import json
import math
from http.client import HTTPException, IncompleteRead
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from .simple_audio import pcm_wav_duration
from .simple_audio_review import AudioObservation, AudioObservationFailure, Calibration

MODEL = "gpt-transcribe"
LIMITATIONS = [
    "ASR text is a fallible observation, not acoustic ground truth or a task score.",
    "A new transcript does not by itself resolve an existing substantive speech conflict.",
    "Repeated requests to the same model are not independent acoustic observers.",
    "Schema acceptance proves neither phonetic accuracy nor successful calibration.",
    "Provider usage is retained as returned; missing usage or pricing means unknown cost.",
]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate_transcription_response_key")
        value[key] = item
    return value


def _invalid_constant(value: str) -> None:
    raise ValueError("invalid_transcription_response_constant")


def _response(raw: bytes) -> dict[str, Any]:
    parsed = json.loads(raw, object_pairs_hook=_object, parse_constant=_invalid_constant)
    if (type(parsed) is not dict or parsed.get("error") is not None
            or type(parsed.get("text")) is not str or not parsed["text"].strip()
            or "model" in parsed and parsed["model"] != MODEL):
        raise ValueError("invalid_transcription_response")
    return parsed


class TranscriptionObserver:
    """Explicitly configured transport with no retries, redirects or approval.

    ``validate`` only applies an offline schema rule. The outer bounded-review
    gate owns independently approved calibration and original-WAV binding. A
    response without ``model`` cannot authenticate which backend served it.
    """

    def __init__(
        self, *, api_key: str, base_url: str, calibration: Calibration, timeout: float,
    ) -> None:
        if (type(api_key) is not str or not api_key or not api_key.isascii()
                or api_key != api_key.strip()
                or any(character.isspace() for character in api_key)):
            raise ValueError("invalid_transcription_api_key")
        if (type(base_url) is not str or not base_url or base_url != base_url.strip()
                or any(character.isspace() for character in base_url)):
            raise ValueError("invalid_transcription_base_url")
        try:
            parsed = urlsplit(base_url)
            valid = (bool(parsed.hostname) and parsed.username is None and parsed.password is None
                     and not parsed.query and not parsed.fragment
                     and (parsed.scheme == "https" or parsed.scheme == "http"
                          and parsed.hostname in {"localhost", "127.0.0.1", "::1"}))
            _port = parsed.port  # Reject an invalid or out-of-range port before any request.
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("invalid_transcription_base_url")
        if (type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("invalid_transcription_timeout")
        if not isinstance(calibration, Calibration):
            raise TypeError("invalid_transcription_calibration")
        self._key = api_key
        self.url = base_url.rstrip("/") + "/audio/transcriptions"
        self.calibration = calibration
        self.timeout = timeout

    def observe(self, wav_bytes: bytes, prompt: str) -> AudioObservation:
        """Submit exactly one original WAV, without forwarding even the generic prompt."""
        del prompt
        if type(wav_bytes) is not bytes:
            raise ValueError("transcription_requires_wav_bytes")
        pcm_wav_duration(wav_bytes)
        boundary = "cvb-observer-" + uuid4().hex
        body = (
            (f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{MODEL}\r\n'
             f'--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
             f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="recording.wav"\r\n'
             "Content-Type: audio/wav\r\n\r\n").encode("ascii")
            + wav_bytes + f"\r\n--{boundary}--\r\n".encode("ascii")
        )
        content_type = "multipart/form-data; boundary=" + boundary
        metadata = {"protocol": "audio_transcriptions", "method": "POST", "url": self.url,
                    "content_type": content_type, "http_status": None,
                    "HTTP_attempts": 1, "retries": 0}
        request = Request(self.url, data=body, method="POST", headers={
            "Authorization": "Bearer " + self._key, "Content-Type": content_type,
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
                raise ValueError("incomplete_transcription_response")
            parsed = _response(raw)
        except (UnicodeError, ValueError, TypeError):
            raise AudioObservationFailure(body, raw, metadata) from None
        return AudioObservation(body, raw, {"transcript": parsed["text"]}, metadata)

    def validate(self, observation: AudioObservation, recording: dict[str, Any]) -> dict[str, Any]:
        """Check fixed output bindings offline, without inventing acoustic explanations."""
        del recording  # Original-WAV identity is enforced by the enclosing archive validator.
        limitations = list(LIMITATIONS)
        try:
            parsed = _response(observation.response)
            if (type(observation.observation) is not dict
                    or observation.observation != {"transcript": parsed["text"]}):
                raise ValueError("unbound_transcription_observation")
        except (AttributeError, UnicodeError, ValueError, TypeError):
            return {"accepted": False, "reason": "Invalid or unbound transcription schema.",
                    "limitations": limitations}
        if "model" not in parsed:
            limitations.append(
                "The provider response omits model identity; the requested backend is not authenticated."
            )
        return {"accepted": True,
                "reason": "Nonempty provider text retained verbatim; schema acceptance only.",
                "limitations": limitations}
