"""Vertex Gemini Live native audio adapter for the simple benchmark runner.

One authenticated WebSocket and its conversation survive the calls in a case.
Actual caller WAV samples, public context and the ordinary CRM tool contract
are the only benchmark inputs. Raw provider events and PCM remain independent
from the evaluator's selected speech transcription.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
import wave
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from websockets.sync.client import connect

from crmvoicebench.simple_audio import pcm_wav_duration
from crmvoicebench.simple_realtime import BASE_INSTRUCTIONS
from crmvoicebench.simple_runtime_outcomes import (
    AgentResourceLimitError,
    AgentRuntimeError,
    AgentTransportError,
)
from crmvoicebench.simple_timing import (
    archive_server_event,
    mark_input_end,
    record_audio_chunk,
)

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000


def _adc_access_token() -> str:
    """Use standard Google ADC without persisting credentials or access tokens."""
    try:
        import google.auth
        from google.auth.transport.requests import Request

        credentials, _project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        if not credentials.valid:
            credentials.refresh(Request())
        token = credentials.token
        if not isinstance(token, str) or not token:
            raise ValueError("missing access token")
        return token
    except Exception:  # noqa: BLE001 -- credentials/provider errors must not escape
        raise RuntimeError("Google ADC refresh failed; configure Application Default Credentials") from None


def _input_pcm(raw: bytes) -> bytes:
    """Resample actual mono/stereo PCM WAV in memory; do not transcribe it."""
    pcm_wav_duration(raw)
    with wave.open(io.BytesIO(raw), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, INPUT_SAMPLE_RATE):
            return audio.readframes(audio.getnframes())
    samples, rate = sf.read(io.BytesIO(raw), dtype="float64", always_2d=True)
    mono = samples.mean(axis=1)
    if rate != INPUT_SAMPLE_RATE:
        divisor = math.gcd(rate, INPUT_SAMPLE_RATE)
        mono = resample_poly(mono, INPUT_SAMPLE_RATE // divisor, rate // divisor)
    return np.rint(np.clip(mono * 32768, -32768, 32767)).astype("<i2").tobytes()


def _write_wav(path: Path, pcm: bytes, rate: int = OUTPUT_SAMPLE_RATE) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(pcm)


def _audio_pcm(part: dict[str, Any]) -> bytes | None:
    data = part.get("inlineData")
    if data is None:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("mimeType"), str):
        raise TypeError("Gemini Live returned an invalid inline audio part")
    attributes = [item.strip().lower() for item in data["mimeType"].split(";")]
    if attributes[0] != "audio/pcm" or "rate=24000" not in attributes[1:]:
        raise ValueError("Gemini Live output must be PCM16 at 24000 Hz")
    return base64.b64decode(data["data"], validate=True)


class GeminiLiveAgent:
    """The ordinary synchronous agent interface, backed by native Gemini audio."""

    def __init__(self) -> None:
        self.project = os.environ.get("GEMINI_LIVE_PROJECT") or os.environ.get(
            "GOOGLE_CLOUD_PROJECT", ""
        )
        self.location = os.environ.get("GEMINI_LIVE_LOCATION") or os.environ.get(
            "GOOGLE_CLOUD_LOCATION", "us-central1"
        )
        self.model = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.8-live")
        self.voice = os.environ.get("GEMINI_LIVE_VOICE", "Aoede")
        if not self.project:
            raise ValueError("set GEMINI_LIVE_PROJECT or GOOGLE_CLOUD_PROJECT before using --agent gemini-live")
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
               for value in (self.project, self.location, self.model, self.voice)):
            raise ValueError("Gemini Live project, location, model and voice must be plain identifiers")
        self.timeout = float(os.environ.get("GEMINI_LIVE_TIMEOUT_SECONDS", "180"))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("GEMINI_LIVE_TIMEOUT_SECONDS must be finite and positive")
        self.url = (
            f"wss://{self.location}-aiplatform.googleapis.com/ws/"
            "google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
        )
        self._socket: Any = None
        self._closed = False
        self._turn = 0
        self._last_public_json: str | None = None
        self._tools_json: str | None = None
        self._tool_results: dict[str, tuple[str, str, dict[str, Any]]] = {}

    def close(self) -> None:
        self._closed = True
        socket, self._socket = self._socket, None
        if socket is not None:
            try:
                socket.close()
            except Exception as error:  # noqa: BLE001 -- exception text may contain auth
                raise AgentTransportError(stage="close", original_error=error) from None

    def _send(self, event: dict[str, Any], log: TextIO) -> None:
        raw = json.dumps(event, allow_nan=False)
        log.write(raw + "\n")
        log.flush()
        try:
            self._socket.send(raw)
        except Exception as error:  # noqa: BLE001 -- exception text may contain auth
            raise AgentTransportError(stage="send", original_error=error) from None

    def _receive(self, log: TextIO, deadline: float) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AgentTransportError(stage="deadline")
        try:
            raw = self._socket.recv(timeout=remaining)
            self._last_received_at = time.monotonic()
        except Exception as error:  # noqa: BLE001 -- exception text may contain auth
            raise AgentTransportError(stage="receive", original_error=error) from None
        try:
            event = json.loads(raw)
        except (TypeError, ValueError):
            archive_server_event(
                log, {"invalid_raw_message": str(raw)}, received_at=self._last_received_at,
                receipts=getattr(self, "_receipt_log", None),
            )
            raise RuntimeError("Gemini Live provider returned an invalid JSON message") from None
        archive_server_event(
            log, event, received_at=self._last_received_at,
            receipts=getattr(self, "_receipt_log", None),
        )
        if not isinstance(event, dict) or not event:
            raise TypeError("Gemini Live provider returned an invalid event object")
        if "error" in event:
            raise RuntimeError("Gemini Live provider rejected the request; see archived error event")
        return event

    def __call__(self, context: dict[str, Any], call_tool: Any) -> dict[str, Any]:
        self._last_received_at: float | None = None
        if self._closed:
            raise RuntimeError("Gemini Live agent is closed; a failed session cannot be retried")
        if context["input_mode"] != "audio":
            raise ValueError("Gemini Live requires actual WAV audio input")
        turn = self._turn
        self._turn += 1
        caller = Path(context["audio_path"])
        directory = Path(context.get("output_dir", caller.parent)) / f"realtime-{turn:03d}"
        directory.mkdir(parents=True, exist_ok=False)
        output = directory / "response.wav"
        pcm_output = bytearray()
        fragments: list[dict[str, Any]] = []
        usage: list[dict[str, Any]] = []
        sequence: list[dict[str, Any]] = []
        status: dict[str, Any] = {"status": "error"}
        deadline = time.monotonic() + self.timeout
        phase_start = 0
        phase_texts: list[str] = []
        phase_first: int | None = None
        phase_last: int | None = None
        phase_number = 0

        def flush_audio() -> None:
            nonlocal phase_start, phase_first, phase_last, phase_number
            if len(pcm_output) > phase_start:
                if (len(pcm_output) - phase_start) % 2:
                    raise ValueError("Gemini Live audio phase contains incomplete PCM16 samples")
                sequence.append({
                    "kind": "audio_segment", "id": f"gemini-{turn:03d}-{phase_number:03d}",
                    "pcm_start": phase_start, "pcm_end": len(pcm_output),
                    "provider_transcript": "".join(phase_texts),
                    "first_server_event": phase_first, "last_server_event": phase_last,
                })
                phase_number += 1
            phase_start = len(pcm_output)
            phase_first = phase_last = None
            phase_texts.clear()

        try:
            source = caller.read_bytes()
            (directory / "input.original.wav").write_bytes(source)
            pcm = _input_pcm(source)
            _write_wav(directory / "input.sent.wav", pcm, INPUT_SAMPLE_RATE)
            session = context["session"]
            public = {key: value for key, value in session.items() if key != "tool_schemas"}
            public_json = json.dumps(public, sort_keys=True, allow_nan=False)
            tools = [{
                "name": tool["name"], "description": tool["description"],
                "parametersJsonSchema": tool["input_schema"],
            } for tool in session["tool_schemas"]]
            tools_json = json.dumps(tools, sort_keys=True, allow_nan=False)
            if self._tools_json is not None and self._tools_json != tools_json:
                raise ValueError("Gemini Live tools cannot change during an existing case session")
            prefix = "New call. " if context["turn_index"] == 0 else "Current turn. "
            context_text = prefix + (
                "Public context unchanged." if public_json == self._last_public_json
                else "Public context: " + json.dumps(public, allow_nan=False)
            )
            with (directory / "client-events.jsonl").open("x") as sent, (
                directory / "server-events.jsonl"
            ).open("x") as received, (
                directory / "server-event-receipts.jsonl"
            ).open("x") as self._receipt_log, (directory / "response.pcm").open("xb") as audio_log:
                event_number = 0
                if self._socket is None:
                    token = _adc_access_token()
                    try:
                        self._socket = connect(
                            self.url,
                            additional_headers={"Authorization": "Bearer " + token,
                                                "x-goog-user-project": self.project},
                            open_timeout=self.timeout, close_timeout=10,
                            max_size=32 * 1024 * 1024,
                        )
                    except Exception as error:  # noqa: BLE001 -- handshake text may contain auth
                        raise AgentTransportError(stage="connect", original_error=error) from None
                    finally:
                        del token
                    self._send({"setup": {
                        "model": f"projects/{self.project}/locations/{self.location}/publishers/google/models/{self.model}",
                        "generationConfig": {
                            "responseModalities": ["AUDIO"],
                            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.voice}}},
                        },
                        "systemInstruction": {"parts": [{"text": BASE_INSTRUCTIONS}]},
                        "tools": [{"functionDeclarations": tools}] if tools else [],
                        "realtimeInputConfig": {"automaticActivityDetection": {"disabled": True}},
                        "outputAudioTranscription": {},
                    }}, sent)
                    while True:
                        event = self._receive(received, deadline)
                        event_number += 1
                        if "usageMetadata" in event:
                            usage.append(event["usageMetadata"])
                        if "setupComplete" in event:
                            break
                        if "serverContent" in event or "toolCall" in event:
                            raise RuntimeError("Gemini Live generated a response before setup completed")
                    self._tools_json = tools_json
                # A non-completing text item conveys the same public host context
                # as the other baseline, without initiating a response by itself.
                self._send({"clientContent": {
                    "turns": [{"role": "user", "parts": [{"text": context_text}]}],
                    "turnComplete": False,
                }}, sent)
                self._last_public_json = public_json
                self._send({"realtimeInput": {"activityStart": {}}}, sent)
                for offset in range(0, len(pcm), 32000):
                    self._send({"realtimeInput": {"audio": {
                        "mimeType": "audio/pcm;rate=16000",
                        "data": base64.b64encode(pcm[offset:offset + 32000]).decode(),
                    }}}, sent)
                mark_input_end("realtimeInput.activityEnd", "burst_upload")
                self._send({"realtimeInput": {"activityEnd": {}}}, sent)
                rounds = 0
                awaiting_tool_continuation = False
                while True:
                    event = self._receive(received, deadline)
                    identity = event_number
                    event_number += 1
                    if "usageMetadata" in event:
                        if not isinstance(event["usageMetadata"], dict):
                            raise ValueError("Gemini Live returned invalid usage metadata")
                        usage.append(event["usageMetadata"])
                    if "toolCallCancellation" in event:
                        raise RuntimeError("Gemini Live cancelled a tool call in a synchronous turn")
                    content = event.get("serverContent", {})
                    if not isinstance(content, dict):
                        raise TypeError("Gemini Live returned invalid server content")
                    if content.get("interrupted"):
                        raise RuntimeError("Gemini Live unexpectedly interrupted a synchronous turn")
                    for part in content.get("modelTurn", {}).get("parts", []):
                        chunk = _audio_pcm(part)
                        if chunk:
                            awaiting_tool_continuation = False
                            if phase_first is None:
                                phase_first = identity
                            phase_last = identity
                            pcm_output.extend(chunk)
                            record_audio_chunk(chunk, received_at=self._last_received_at)
                            audio_log.write(chunk)
                            audio_log.flush()
                    if "outputTranscription" in content:
                        transcription = content["outputTranscription"]
                        if not isinstance(transcription, dict):
                            raise TypeError("Gemini Live returned an invalid output transcription")
                        # Proto JSON can omit a default empty text on a final
                        # transcription marker; retain that marker as a fragment.
                        text = transcription.get("text", "")
                        if not isinstance(text, str):
                            raise ValueError("Gemini Live returned an invalid output transcription")
                        fragments.append({"server_event": identity, "text": text})
                        phase_texts.append(text)
                    if "toolCall" in event:
                        flush_audio()
                        awaiting_tool_continuation = True
                        rounds += 1
                        if rounds > 24:
                            raise AgentResourceLimitError(limit=24, observed=rounds)
                        calls = event["toolCall"].get("functionCalls")
                        if not isinstance(calls, list) or not calls:
                            raise ValueError("Gemini Live returned an invalid tool-call batch")
                        responses = []
                        for call in calls:
                            name, call_id, arguments = call.get("name"), call.get("id"), call.get("args", {})
                            if not isinstance(name, str) or not name or not isinstance(call_id, str) or not call_id:
                                raise ValueError("Gemini Live returned an invalid tool-call identity")
                            arguments_json = json.dumps(arguments, sort_keys=True, allow_nan=False)
                            previous = self._tool_results.get(call_id)
                            if previous is not None:
                                if previous[:2] != (name, arguments_json):
                                    raise RuntimeError("Gemini Live reused a tool call ID with different arguments")
                                result = json.loads(json.dumps(previous[2], allow_nan=False))
                            else:
                                result = (
                                    call_tool(name, arguments) if isinstance(arguments, dict)
                                    else {"status": "rejected", "reason": "tool arguments must be an object"}
                                )
                                result = json.loads(json.dumps(result, allow_nan=False))
                                if not isinstance(result, dict):
                                    raise TypeError("CRM tool results must be JSON objects")
                                self._tool_results[call_id] = (name, arguments_json, result)
                            sequence.append({
                                "kind": "tool_result", "call_id": call_id, "name": name,
                                "arguments": arguments, "result": result,
                                "reused": previous is not None, "server_event": identity,
                            })
                            responses.append({"id": call_id, "name": name, "response": result})
                        self._send({"toolResponse": {"functionResponses": responses}}, sent)
                    if content.get("turnComplete"):
                        flush_audio()
                        # Gemini can terminate its tool-request generation
                        # before sending the continuation produced from our
                        # toolResponse. That intermediate server turn is not
                        # yet a spoken response to the caller. In particular,
                        # speech emitted before the latest tool call cannot
                        # stand in for its still-pending spoken continuation.
                        if awaiting_tool_continuation:
                            continue
                        text = "".join(item["text"] for item in fragments)
                        if not pcm_output or len(pcm_output) % 2 or not text.strip():
                            raise RuntimeError("Gemini Live response lacks complete native audio or output transcription")
                        _write_wav(output, bytes(pcm_output))
                        status["status"] = "completed"
                        return {
                            "text": text, "audio_path": str(output),
                            "metadata": {
                                "provider": "google_vertex", "transport": "gemini_live",
                                "project": self.project, "location": self.location,
                                "model": self.model, "voice": self.voice, "native_audio": True,
                                "response_text_source": "provider_output_transcript",
                                "response_audio_source": "provider_native_audio",
                                "input_sample_rate": INPUT_SAMPLE_RATE,
                                "output_sample_rate": OUTPUT_SAMPLE_RATE,
                                "usage": usage,
                                "usage_semantics": "provider_reported_packets_not_additive",
                            },
                        }
        except BaseException as error:
            status["error_type"] = type(error).__name__
            if isinstance(error, AgentRuntimeError):
                status["runtime_outcome"] = error.to_dict()
            try:
                self.close()
            except RuntimeError as close_error:
                status["close_error_type"] = type(close_error).__name__
                if isinstance(close_error, AgentRuntimeError):
                    status["close_runtime_outcome"] = close_error.to_dict()
            raise
        finally:
            if pcm_output and len(pcm_output) % 2 == 0 and not output.exists():
                _write_wav(directory / "response.partial.wav", bytes(pcm_output))
            for name, value in (
                ("usage.json", usage), ("status.json", status),
                ("output-transcript.json", fragments),
                ("sequence.json", {"format": "crmvoicebench-gemini-live-sequence-v1",
                                   "provider": "vertex_gemini_live", "sample_rate": OUTPUT_SAMPLE_RATE,
                                   "entries": sequence}),
            ):
                (directory / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def create_agent() -> GeminiLiveAgent:
    return GeminiLiveAgent()
