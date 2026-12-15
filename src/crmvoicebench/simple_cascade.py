"""Optional ASR -> tool-using model -> TTS adapter using standard HTTP APIs.

No repository credentials are read. Model IDs and endpoint are environment
configuration, so a compatible service can be used without changing the runner.
API references: https://developers.openai.com/api/docs/guides/speech-to-text
and https://developers.openai.com/api/docs/guides/text-to-speech
"""

from __future__ import annotations

import json
import os
import struct
import uuid
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from crmvoicebench.simple_timing import mark_first_audio, mark_input_end


def _normalize_tts_wav(raw: bytes) -> bytes:
    """Fill explicit streaming length sentinels without changing PCM bytes."""
    invalid = "TTS returned an invalid or truncated PCM16 WAV"
    unknown = 0xFFFFFFFF
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(invalid)
    riff_size = struct.unpack_from("<I", raw, 4)[0]
    if riff_size != unknown and riff_size + 8 != len(raw):
        raise ValueError(invalid)
    if len(raw) - 8 >= unknown:
        raise ValueError(invalid)
    patches = [(4, len(raw) - 8)] if riff_size == unknown else []
    position, block_align, found_data = 12, None, False
    while position < len(raw):
        if position + 8 > len(raw):
            raise ValueError(invalid)
        name, size = struct.unpack_from("<4sI", raw, position)
        start = position + 8
        if size == unknown:
            if name != b"data":
                raise ValueError(invalid)
            # An unknown data chunk consumes the remaining complete HTTP body.
            size = len(raw) - start
            patches.append((position + 4, size))
        end = start + size
        if end + (size & 1) > len(raw):
            raise ValueError(invalid)
        if name == b"fmt ":
            if block_align is not None or found_data or size < 16:
                raise ValueError(invalid)
            encoding, channels, rate, byte_rate, alignment, bits = struct.unpack_from(
                "<HHIIHH", raw, start
            )
            if (
                encoding != 1
                or channels not in (1, 2)
                or bits != 16
                or not 8000 <= rate <= 96000
                or alignment != channels * 2
                or byte_rate != rate * alignment
            ):
                raise ValueError(invalid)
            block_align = alignment
        elif name == b"data":
            if block_align is None or found_data or not size or size % block_align:
                raise ValueError(invalid)
            found_data = True
        position = end + (size & 1)
    if not found_data:
        raise ValueError(invalid)
    if not patches:
        return raw
    normalized = bytearray(raw)
    for offset, size in patches:
        struct.pack_into("<I", normalized, offset, size)
    return bytes(normalized)


class CascadeAgent:
    def __init__(self) -> None:
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.model = os.environ.get("OPENAI_MODEL", "")
        if not self.key or not self.model:
            raise ValueError(
                "set OPENAI_API_KEY and OPENAI_MODEL before using --agent openai"
            )
        self.base = os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")
        if not self.base.startswith("https://") and not self.base.startswith(
            ("http://localhost:", "http://127.0.0.1:")
        ):
            raise ValueError("OPENAI_BASE_URL must use HTTPS (or local HTTP)")
        self.asr = os.environ.get("OPENAI_ASR_MODEL", "gpt-4o-transcribe")
        self.tts = os.environ.get("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
        self.voice = os.environ.get("OPENAI_TTS_VOICE", "alloy")
        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are a CRM voice assistant. Use the supplied tools to inspect and "
                "change actual records. Follow the public policies and the customer's latest "
                "corrections. Use the public crm_schema for valid table and field names. "
                "Preserve relevant history across calls. Only claim changes that "
                "the tools actually confirmed. Reply briefly in spoken English.",
            }
        ]

    def _request(self, endpoint: str, body: bytes, content_type: str) -> bytes:
        request = Request(
            self.base + endpoint,
            data=body,
            headers={
                "Authorization": "Bearer " + self.key,
                "Content-Type": content_type,
            },
        )
        try:
            with urlopen(request, timeout=120) as response:
                return response.read()
        except HTTPError as exc:
            # Never print request headers, provider bodies or credentials.
            raise RuntimeError(
                f"provider returned HTTP {exc.code} for {endpoint}"
            ) from None

    def _json(self, endpoint: str, body: dict[str, Any]) -> Any:
        return json.loads(
            self._request(endpoint, json.dumps(body).encode(), "application/json")
        )

    def _transcribe(self, audio: Path) -> str:
        boundary = "cvb-" + uuid.uuid4().hex
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{self.asr}\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="caller.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode()
            + audio.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        return str(
            json.loads(
                self._request(
                    "/audio/transcriptions",
                    body,
                    "multipart/form-data; boundary=" + boundary,
                )
            )["text"]
        )

    def __call__(self, context: dict[str, Any], call_tool: Any) -> dict[str, Any]:
        if context["input_mode"] == "audio":
            mark_input_end("complete_wav_handoff", "complete_wav")
        caller = Path(context["audio_path"])
        transcript = (
            context.get("transcript")
            if context["input_mode"] == "transcript"
            else self._transcribe(caller)
        )
        session = context["session"]
        self.messages.append(
            {
                "role": "system",
                "content": (
                    "New call. " if context["turn_index"] == 0 else "Current turn. "
                )
                + "Public context: "
                + json.dumps(
                    {
                        key: value
                        for key, value in session.items()
                        if key != "tool_schemas"
                    }
                ),
            }
        )
        self.messages.append({"role": "user", "content": transcript})
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
            for tool in session["tool_schemas"]
        ]
        for _ in range(24):
            response = self._json(
                "/chat/completions",
                {
                    "model": self.model,
                    "messages": self.messages,
                    "tools": tools,
                },
            )
            message = response["choices"][0]["message"]
            retained = {
                key: message[key]
                for key in ("role", "content", "tool_calls")
                if key in message
            }
            self.messages.append(retained)
            calls = message.get("tool_calls") or []
            if not calls:
                text = message.get("content") or ""
                output = Path(context.get("output_dir", caller.parent)) / (
                    caller.stem + "-agent.wav"
                )
                if text.strip():
                    provider_audio = self._request(
                        "/audio/speech",
                        json.dumps(
                            {
                                "model": self.tts,
                                "voice": self.voice,
                                "input": text,
                                "response_format": "wav",
                            }
                        ).encode(),
                        "application/json",
                    )
                    output.with_suffix(".provider.wav").write_bytes(provider_audio)
                    normalized_audio = _normalize_tts_wav(provider_audio)
                    mark_first_audio()
                    output.write_bytes(normalized_audio)
                return {
                    "text": text,
                    "audio_path": str(output) if output.exists() else None,
                    "metadata": {
                        "model": self.model,
                        "asr": self.asr,
                        "tts": self.tts,
                        "voice": self.voice,
                        "transcript": transcript,
                    },
                }
            for call in calls:
                function = call["function"]
                try:
                    arguments = json.loads(function["arguments"])
                except (TypeError, ValueError):
                    result = {
                        "status": "rejected",
                        "reason": "tool arguments must be JSON",
                    }
                else:
                    result = call_tool(function["name"], arguments)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(result),
                    }
                )
        raise RuntimeError("model exceeded 24 tool rounds in one turn")


def create_agent() -> CascadeAgent:
    return CascadeAgent()
