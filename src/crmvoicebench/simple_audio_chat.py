"""Request-based native audio agent using Chat Completions.

Caller WAVs go directly to the model. Tool receipts and assistant audio IDs are
retained in the conversation across turns and calls; no ASR or TTS is inserted.
See https://developers.openai.com/api/docs/guides/audio-chat-completions and
https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create .
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from crmvoicebench.simple_audio import pcm_wav_duration
from crmvoicebench.simple_realtime import BASE_INSTRUCTIONS, _input_pcm, _write_wav
from crmvoicebench.simple_runtime_outcomes import (
    AgentResourceLimitError,
    AgentRuntimeError,
    AgentTransportError,
)
from crmvoicebench.simple_timing import mark_input_end, record_audio_chunk


def _save(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _finalize_provider_wav(raw: bytes) -> bytes:
    """Finalize only explicit RIFF streaming length placeholders.

    Audio Chat can return a complete base64 WAV whose RIFF/data lengths are
    0xffffffff. The surrounding HTTP JSON is complete before this is called.
    Retain samples byte-for-byte; ordinary incorrect/truncated lengths fail
    validation rather than being repaired.
    """
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE" or len(raw) < 12:
        pcm_wav_duration(raw)
    header_size = int.from_bytes(raw[4:8], "little")
    if header_size not in {len(raw) - 8, 0xFFFFFFFF}:
        pcm_wav_duration(raw)
    finalized = bytearray(raw)
    if header_size == 0xFFFFFFFF:
        finalized[4:8] = (len(raw) - 8).to_bytes(4, "little")
    offset = 12
    while offset < len(raw):
        if offset + 8 > len(raw):
            raise ValueError("truncated provider WAV chunk header")
        chunk_type = raw[offset:offset + 4]
        size = int.from_bytes(raw[offset + 4:offset + 8], "little")
        if size == 0xFFFFFFFF and chunk_type == b"data":
            finalized[offset + 4:offset + 8] = (len(raw) - offset - 8).to_bytes(4, "little")
            break
        if offset + 8 + size > len(raw):
            raise ValueError("truncated provider WAV chunk payload")
        offset += 8 + size + size % 2
    result = bytes(finalized)
    pcm_wav_duration(result)
    return result


class AudioChatAgent:
    """One native model for listening, tool decisions and spoken replies."""

    def __init__(self) -> None:
        self.key = os.environ.get("OPENAI_AUDIO_CHAT_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        if not self.key:
            raise ValueError("set OPENAI_AUDIO_CHAT_API_KEY or OPENAI_API_KEY")
        base = os.environ.get("OPENAI_AUDIO_CHAT_BASE_URL") or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
        parsed = urlsplit(base)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or (parsed.scheme != "https" and not (local and parsed.scheme == "http"))):
            raise ValueError("Audio Chat base URL must use HTTPS (or local HTTP), without credentials or query")
        self.url = base.rstrip("/") + "/chat/completions"
        self.model = os.environ.get("OPENAI_AUDIO_CHAT_MODEL", "gpt-audio-1.5")
        self.voice = os.environ.get("OPENAI_AUDIO_CHAT_VOICE", "alloy")
        budget = os.environ.get("OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS")
        try:
            self.max_completion_tokens = int(budget) if budget else None
        except ValueError:
            raise ValueError("OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS must be a positive integer") from None
        if self.max_completion_tokens is not None and self.max_completion_tokens <= 0:
            raise ValueError("OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS must be a positive integer")
        self.timeout = float(os.environ.get("OPENAI_AUDIO_CHAT_TIMEOUT_SECONDS", "180"))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("OPENAI_AUDIO_CHAT_TIMEOUT_SECONDS must be finite and positive")
        self._history: list[dict[str, Any]] = [{"role": "system", "content": BASE_INSTRUCTIONS}]
        self._tools_json: str | None = None
        self._last_public_json: str | None = None
        self._tool_results: dict[str, tuple[str, str, str]] = {}
        self._turn = 0
        self._closed = False

    def close(self) -> None:
        self._closed = True

    def _request(self, body: dict[str, Any], directory: Path, index: int, deadline: float) -> dict[str, Any]:
        raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        (directory / f"request-{index:03d}.json").write_bytes(raw)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AgentTransportError(stage="deadline")
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self.key}
        request = urllib.request.Request(self.url, data=raw, method="POST", headers=headers)
        metadata: dict[str, Any] = {
            "url": self.url, "method": "POST", "request_number": index,
            "body_sha256": _sha(raw), "timeout_seconds": remaining, "retries": 0,
            "http_status": None, "start_monotonic": time.monotonic(),
            "received_monotonic": None, "elapsed_seconds": None,
        }
        try:
            try:
                with urllib.request.urlopen(request, timeout=remaining) as response:
                    metadata["http_status"] = response.status
                    received = response.read()
            except urllib.error.HTTPError as error:
                metadata["http_status"] = error.code
                (directory / f"response-{index:03d}.body").write_bytes(error.read())
                if error.code == 429 or 500 <= error.code <= 599:
                    raise AgentTransportError(stage="receive") from None
                raise RuntimeError("Audio Chat provider rejected the request; see archived response; no fallback") from None
            except (OSError, urllib.error.URLError) as error:
                raise AgentTransportError(stage="receive", original_error=error) from None
            metadata["received_monotonic"] = time.monotonic()
            (directory / f"response-{index:03d}.body").write_bytes(received)
            try:
                parsed = json.loads(received)
            except (TypeError, ValueError):
                raise RuntimeError("Audio Chat provider returned invalid JSON; see archived response") from None
            if not isinstance(parsed, dict):
                raise TypeError("Audio Chat provider returned a non-object response")
            _save(directory / f"response-{index:03d}.json", parsed)
            return parsed
        finally:
            metadata["elapsed_seconds"] = time.monotonic() - metadata["start_monotonic"]
            _save(directory / f"request-{index:03d}.metadata.json", metadata)

    def __call__(self, context: dict[str, Any], call_tool: Any) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("Audio Chat agent is closed; a failed conversation cannot be retried")
        if context["input_mode"] != "audio":
            raise ValueError("Audio Chat requires actual caller WAV audio")
        mark_input_end("complete_wav_handoff", "complete_wav")
        directory = Path(context["output_dir"]) / f"audio-chat-{self._turn:03d}"
        self._turn += 1
        directory.mkdir(parents=True, exist_ok=False)
        deadline = time.monotonic() + self.timeout
        pcm_output = bytearray()
        usage: list[dict[str, Any]] = []
        transcripts: list[dict[str, Any]] = []
        segments: list[dict[str, Any]] = []
        status: dict[str, Any] = {"status": "error", "output_audio_segments": segments}
        try:
            original = Path(context["audio_path"]).read_bytes()
            (directory / "input.original.wav").write_bytes(original)
            pcm_wav_duration(original)
            public = {key: value for key, value in context["session"].items() if key != "tool_schemas"}
            schemas = context["session"]["tool_schemas"]
            schemas_json = json.dumps(schemas, sort_keys=True, allow_nan=False)
            if self._tools_json is not None and schemas_json != self._tools_json:
                raise ValueError("CRM tool schemas changed within a case")
            self._tools_json = schemas_json
            public_json = json.dumps(public, sort_keys=True, ensure_ascii=False, allow_nan=False)
            prefix = "New call. " if context["turn_index"] == 0 else "Current turn. "
            public_text = prefix + ("Public context unchanged." if public_json == self._last_public_json
                                    else "Public context: " + json.dumps(public, ensure_ascii=False, allow_nan=False))
            self._last_public_json = public_json
            self._history.append({"role": "user", "content": [
                {"type": "text", "text": public_text},
                {"type": "input_audio", "input_audio": {
                    "data": base64.b64encode(original).decode("ascii"), "format": "wav",
                }},
            ]})
            tools = [{"type": "function", "function": {
                "name": schema["name"], "description": schema["description"],
                "parameters": schema["input_schema"],
            }} for schema in schemas]
            calls_this_turn = 0
            with (directory / "tool-executions.jsonl").open("x") as tool_log:
                for index in range(25):
                    request: dict[str, Any] = {
                        "model": self.model, "modalities": ["text", "audio"],
                        "audio": {"voice": self.voice, "format": "wav"},
                        "messages": self._history, "store": False,
                    }
                    if tools:
                        request["tools"] = tools
                    if self.max_completion_tokens is not None:
                        request["max_completion_tokens"] = self.max_completion_tokens
                    response = self._request(request, directory, index, deadline)
                    choice = response["choices"][0]
                    message = choice["message"]
                    if not isinstance(message, dict) or message.get("role") != "assistant":
                        raise RuntimeError("Audio Chat provider returned an invalid assistant message")
                    usage.append({"request_index": index, "id": response.get("id"),
                                  "model": response.get("model"), "finish_reason": choice.get("finish_reason"),
                                  "usage": response.get("usage")})
                    history_message = {"role": "assistant", "content": message.get("content")}
                    audio = message.get("audio")
                    if audio is not None:
                        audio_id, transcript = audio.get("id"), audio.get("transcript")
                        if not isinstance(audio_id, str) or not audio_id or not isinstance(transcript, str):
                            raise RuntimeError("Audio Chat response has no valid audio ID/transcript")
                        provider_audio = base64.b64decode(audio["data"], validate=True)
                        provider_path = directory / f"response-{index:03d}.provider.wav"
                        provider_path.write_bytes(provider_audio)
                        raw_audio = _finalize_provider_wav(provider_audio)
                        audio_path = directory / f"response-{index:03d}.wav"
                        audio_path.write_bytes(raw_audio)
                        pcm = _input_pcm(raw_audio)
                        # Unary JSON exposes audio only after the full body arrives.
                        # Timestamp actual validated PCM availability, never pretend
                        # generated audio chunks were streamed by the provider.
                        available_at = time.monotonic()
                        record_audio_chunk(pcm, received_at=available_at)
                        segments.append({
                            "request_index": index, "audio_id": audio_id,
                            "expires_at": audio.get("expires_at"), "provider_transcript": transcript,
                            "audio_path": audio_path.name, "audio_sha256": _sha(raw_audio),
                            "provider_audio_path": provider_path.name,
                            "provider_audio_sha256": _sha(provider_audio),
                            "audio_container_finalized": raw_audio != provider_audio,
                            "pcm_sha256": _sha(pcm), "pcm_bytes": len(pcm),
                            "start_pcm_offset": len(pcm_output),
                            "audio_available_monotonic": available_at,
                        })
                        pcm_output.extend(pcm)
                        transcripts.append({"request_index": index, "audio_id": audio_id, "transcript": transcript})
                        # The API accepts the server audio reference in later
                        # assistant messages, not its output-only data/transcript.
                        history_message["audio"] = {"id": audio_id}
                    calls = message.get("tool_calls") or []
                    if calls:
                        history_message["tool_calls"] = calls
                    self._history.append(history_message)
                    if choice.get("finish_reason") not in {"stop", "tool_calls"}:
                        raise RuntimeError("Audio Chat response did not complete; see archived finish reason")
                    if not calls:
                        if not pcm_output or not any(row["transcript"].strip() for row in transcripts):
                            raise RuntimeError("Audio Chat response lacks valid native audio and its provider transcript")
                        _write_wav(directory / "response.wav", bytes(pcm_output))
                        status["status"] = "completed"
                        return {"text": "\n".join(row["transcript"] for row in transcripts),
                                "audio_path": str(directory / "response.wav"), "metadata": {
                                    "provider": "openai",
                                    "transport": "chat_completions_audio", "evidence_protocol": "audio_chat_native_v1",
                                    "native_audio": True, "streamed_audio": False,
                                    "model": self.model, "voice": self.voice,
                                    "response_text_source": "provider_output_transcript",
                                    "response_audio_source": "provider_native_audio", "usage": usage,
                                    "tool_batch_limit": 24, "tool_call_limit": 64,
                                    "audio_delivery": "complete_json_wav", "thinking_config": "provider_default",
                                }}
                    if index >= 24:
                        raise AgentResourceLimitError(limit=24, observed=25)
                    for tool_index, item in enumerate(calls):
                        if item.get("type") != "function":
                            raise RuntimeError("Audio Chat provider returned an unsupported tool call type")
                        call_id = item["id"]
                        name, arguments = item["function"]["name"], item["function"]["arguments"]
                        if not all(isinstance(value, str) and value for value in (call_id, name, arguments)):
                            raise RuntimeError("Audio Chat provider returned an invalid tool call")
                        previous = self._tool_results.get(call_id)
                        if previous is not None:
                            if previous[:2] != (name, arguments):
                                raise RuntimeError("Audio Chat reused a tool call ID with different arguments")
                            result_json = previous[2]
                        else:
                            calls_this_turn += 1
                            if calls_this_turn > 64:
                                raise AgentResourceLimitError(resource="tool_calls", limit=64, observed=calls_this_turn)
                            try:
                                parsed = json.loads(arguments)
                            except (TypeError, ValueError):
                                result = {"status": "rejected", "reason": "tool arguments must be JSON"}
                            else:
                                result = call_tool(name, parsed)
                            result_json = json.dumps(result, allow_nan=False)
                            self._tool_results[call_id] = (name, arguments, result_json)
                        receipt = {"request_index": index, "tool_index": tool_index, "call_id": call_id,
                                   "name": name, "arguments": arguments, "result": json.loads(result_json),
                                   "reused": previous is not None}
                        tool_log.write(json.dumps(receipt, allow_nan=False) + "\n")
                        tool_log.flush()
                        self._history.append({"role": "tool", "tool_call_id": call_id, "content": result_json})
        except BaseException as error:
            self._closed = True
            status["error_type"] = type(error).__name__
            if isinstance(error, AgentRuntimeError):
                status["runtime_outcome"] = error.to_dict()
            raise
        finally:
            if pcm_output and not (directory / "response.wav").exists():
                _write_wav(directory / "response.partial.wav", bytes(pcm_output))
            (directory / "response.pcm").write_bytes(pcm_output)
            _save(directory / "response-transcripts.json", transcripts)
            _save(directory / "usage.json", usage)
            _save(directory / "history.json", self._history)
            _save(directory / "status.json", status)


def create_agent() -> AudioChatAgent:
    return AudioChatAgent()
