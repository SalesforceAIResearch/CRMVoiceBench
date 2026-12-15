"""Native audio CRM adapter for the GA Realtime WebSocket protocol.

The connection and its conversation survive turns and calls within one case.
Only actual caller audio and the runner's public context enter the session.
Full client/server event objects are retained without authentication headers.
See https://developers.openai.com/api/docs/guides/realtime-conversations .
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import time
import wave
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlencode, urlsplit, urlunsplit

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from websockets.sync.client import connect

from crmvoicebench.simple_audio import pcm_wav_duration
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

BASE_INSTRUCTIONS = (
    "You are a CRM voice assistant. Use the supplied tools to inspect and "
    "change actual records. Follow the public policies and the customer's latest "
    "corrections. Use the public crm_schema for valid table and field names. "
    "Preserve relevant history across calls. Only claim changes that "
    "the tools actually confirmed. Reply briefly in spoken English."
)
SAMPLE_RATE = 24000


def _realtime_url(base: str, model: str) -> str:
    parsed = urlsplit(base)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        parsed.scheme not in {"https", "wss"}
        and not (local and parsed.scheme in {"http", "ws"})
    ) or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Realtime base URL must use HTTPS/WSS (or local HTTP/WS), without credentials or query")
    path = parsed.path.rstrip("/")
    if not path.endswith("/realtime"):
        path += "/realtime"
    scheme = "wss" if parsed.scheme in {"https", "wss"} else "ws"
    return urlunsplit((scheme, parsed.netloc, path, urlencode({"model": model}), ""))


def _input_pcm(raw: bytes) -> bytes:
    """Normalize actual WAV samples in memory, without ASR or temporary files."""
    pcm_wav_duration(raw)
    with wave.open(io.BytesIO(raw), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, SAMPLE_RATE):
            return audio.readframes(audio.getnframes())
    samples, rate = sf.read(io.BytesIO(raw), dtype="float64", always_2d=True)
    mono = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor)
    return np.rint(np.clip(mono * 32768, -32768, 32767)).astype("<i2").tobytes()


def _write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(pcm)


class RealtimeAgent:
    _input_delivery_mode = "burst_upload"

    def __init__(self) -> None:
        self.key = os.environ.get("OPENAI_REALTIME_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        if not self.key:
            raise ValueError("set OPENAI_REALTIME_API_KEY or OPENAI_API_KEY before using --agent realtime")
        self.model = os.environ.get("OPENAI_REALTIME_MODEL", "gpt-realtime-2.1")
        self.voice = os.environ.get("OPENAI_REALTIME_VOICE", "marin")
        base = os.environ.get("OPENAI_REALTIME_BASE_URL") or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
        self.url = _realtime_url(base, self.model)
        self.timeout = float(os.environ.get("OPENAI_REALTIME_TIMEOUT_SECONDS", "180"))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("OPENAI_REALTIME_TIMEOUT_SECONDS must be finite and positive")
        self._socket: Any = None
        self._closed = False
        self._turn = 0
        self._contexts: list[str] = []
        self._last_public_json: str | None = None
        self._tool_results: dict[str, tuple[str, str, str]] = {}
        self._responses: set[str] = set()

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

    def _event_for_archive(self, event: dict[str, Any]) -> dict[str, Any]:
        return event

    def _receive(self, log: TextIO, deadline: float) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AgentTransportError(stage="deadline")
        try:
            raw = self._socket.recv(timeout=remaining)
            self._last_received_at = time.monotonic()
        except Exception as error:  # noqa: BLE001 -- exception text may contain auth
            raise AgentTransportError(stage="receive", original_error=error) from None
        # Archive the exact message even when it isn't valid JSON.
        try:
            event = json.loads(raw)
        except (TypeError, ValueError):
            archive_server_event(
                log, self._event_for_archive({"invalid_raw_message": str(raw)}),
                received_at=self._last_received_at, receipts=getattr(self, "_receipt_log", None),
            )
            raise RuntimeError("Realtime provider returned an invalid JSON event") from None
        archive_server_event(
            log, self._event_for_archive(event), received_at=self._last_received_at,
            receipts=getattr(self, "_receipt_log", None),
        )
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise TypeError("Realtime provider returned an invalid event object")
        if event["type"] == "error":
            raise RuntimeError("Realtime provider rejected the request; see archived error event; no fallback")
        return event

    def _await(self, kind: str, log: TextIO, deadline: float) -> None:
        while self._receive(log, deadline)["type"] != kind:
            pass

    def _session_configuration(self, tools: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "type": "realtime", "model": self.model,
            "instructions": BASE_INSTRUCTIONS + "\n\n" + "\n\n".join(self._contexts),
            "output_modalities": ["audio"],
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                          "turn_detection": None},
                "output": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                           "voice": self.voice},
            },
            "tools": tools,
        }

    def _connect_session(self, session: dict[str, Any], directory: Path) -> Any:
        headers = {"Authorization": "Bearer " + self.key}
        return connect(
            self.url, additional_headers=headers,
            open_timeout=self.timeout, close_timeout=10, max_size=32 * 1024 * 1024,
            proxy=True,
        )

    def _prepare_connection(self, session: dict[str, Any], directory: Path) -> None:
        pass

    def _response_metadata(self, usage: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "model": self.model, "voice": self.voice, "native_audio": True,
            "response_text_source": "provider_output_transcript",
            "response_audio_source": "provider_native_audio", "usage": usage,
        }

    def _send_input_audio(self, pcm: bytes, log: TextIO, deadline: float) -> None:
        for offset in range(0, len(pcm), 48000):
            self._send({"type": "input_audio_buffer.append",
                        "audio": base64.b64encode(pcm[offset:offset + 48000]).decode()}, log)

    def __call__(self, context: dict[str, Any], call_tool: Any) -> dict[str, Any]:
        self._last_received_at: float | None = None
        if self._closed:
            raise RuntimeError("Realtime agent is closed; a failed session cannot be retried")
        if context["input_mode"] != "audio":
            raise ValueError("Realtime agent requires actual WAV audio input")
        caller = Path(context["audio_path"])
        directory = Path(context.get("output_dir", caller.parent)) / f"realtime-{self._turn:03d}"
        self._turn += 1
        directory.mkdir(parents=True, exist_ok=False)
        output = directory / "response.wav"
        pcm_output = bytearray()
        transcripts: dict[tuple[Any, ...], str] = {}
        usage: list[dict[str, Any]] = []
        status: dict[str, Any] = {"status": "error"}
        deadline = time.monotonic() + self.timeout
        try:
            source = caller.read_bytes()
            (directory / "input.original.wav").write_bytes(source)
            pcm = _input_pcm(source)
            _write_wav(directory / "input.sent.wav", pcm)
            session = context["session"]
            public = {key: value for key, value in session.items() if key != "tool_schemas"}
            prefix = "New call. " if context["turn_index"] == 0 else "Current turn. "
            public_json = json.dumps(public, sort_keys=True, allow_nan=False)
            self._contexts.append(
                prefix + (
                    "Public context unchanged." if public_json == self._last_public_json
                    else "Public context: " + json.dumps(public)
                )
            )
            self._last_public_json = public_json
            tools = [{
                "type": "function", "name": tool["name"],
                "description": tool["description"], "parameters": tool["input_schema"],
            } for tool in session["tool_schemas"]]
            configuration = self._session_configuration(tools)
            with (directory / "client-events.jsonl").open("x") as sent, (
                directory / "server-events.jsonl"
            ).open("x") as received, (
                directory / "server-event-receipts.jsonl"
            ).open("x") as self._receipt_log, (directory / "response.pcm").open("xb") as audio_log:
                if self._socket is None:
                    self._prepare_connection(configuration, directory)
                    try:
                        self._socket = self._connect_session(configuration, directory)
                    except Exception as error:  # noqa: BLE001 -- handshake text may contain auth
                        raise AgentTransportError(stage="connect", original_error=error) from None
                    self._await("session.created", received, deadline)
                self._send({"type": "session.update", "session": configuration}, sent)
                self._await("session.updated", received, deadline)
                self._send_input_audio(pcm, sent, deadline)
                mark_input_end("input_audio_buffer.commit", self._input_delivery_mode)
                self._send({"type": "input_audio_buffer.commit"}, sent)
                for _ in range(24):
                    self._send({"type": "response.create"}, sent)
                    while True:
                        event = self._receive(received, deadline)
                        if event["type"] == "response.output_audio.delta":
                            chunk = base64.b64decode(event["delta"], validate=True)
                            pcm_output.extend(chunk)
                            record_audio_chunk(chunk, received_at=self._last_received_at)
                            audio_log.write(chunk)
                            audio_log.flush()
                        elif event["type"] == "response.output_audio_transcript.done":
                            text = event.get("transcript")
                            if not isinstance(text, str):
                                raise RuntimeError("Realtime provider returned an invalid audio transcript")
                            identity = (event.get("response_id"), event.get("item_id"), event.get("content_index"))
                            if identity in transcripts and transcripts[identity] != text:
                                raise RuntimeError("Realtime provider changed a completed audio transcript")
                            transcripts[identity] = text
                        elif event["type"] == "response.done":
                            response = event["response"]
                            response_id = response.get("id")
                            if not isinstance(response_id, str) or not response_id:
                                raise RuntimeError("Realtime completed response is missing its ID")
                            if response_id in self._responses:
                                continue
                            self._responses.add(response_id)
                            usage.append({key: response.get(key) for key in ("id", "status", "usage")})
                            if response.get("status") != "completed":
                                raise RuntimeError("Realtime response did not complete; see archived response event")
                            break
                    calls = [item for item in response.get("output", []) if item.get("type") == "function_call"]
                    if not calls:
                        if not pcm_output or len(pcm_output) % 2 or not any(t.strip() for t in transcripts.values()):
                            raise RuntimeError("Realtime response is missing complete native audio or its provider transcript")
                        _write_wav(output, bytes(pcm_output))
                        status["status"] = "completed"
                        return {
                            "text": "\n".join(transcripts.values()), "audio_path": str(output),
                            "metadata": self._response_metadata(usage),
                        }
                    for item in calls:
                        name, call_id, arguments = item["name"], item["call_id"], item["arguments"]
                        previous = self._tool_results.get(call_id)
                        if previous is not None:
                            if previous[:2] != (name, arguments):
                                raise RuntimeError("Realtime provider reused a tool call ID with different arguments")
                            result_json = previous[2]
                        else:
                            try:
                                parsed = json.loads(arguments)
                            except (TypeError, ValueError):
                                result = {"status": "rejected", "reason": "tool arguments must be JSON"}
                            else:
                                result = call_tool(name, parsed)
                            result_json = json.dumps(result, allow_nan=False)
                            self._tool_results[call_id] = (name, arguments, result_json)
                        self._send({"type": "conversation.item.create", "item": {
                            "type": "function_call_output", "call_id": call_id, "output": result_json,
                        }}, sent)
                raise AgentResourceLimitError(limit=24, observed=24)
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
            (directory / "usage.json").write_text(json.dumps(usage, indent=2, allow_nan=False) + "\n")
            (directory / "status.json").write_text(json.dumps(status, indent=2) + "\n")


def create_agent() -> RealtimeAgent:
    return RealtimeAgent()
