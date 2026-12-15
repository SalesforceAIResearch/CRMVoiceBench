"""ElevenLabs' direct OpenAI-compatible Realtime API, without ElevenAgents.

Mini is a provider-managed cascade, with undisclosed component models. Native
here describes its audio transport, not a claim about its model architecture.
Client credentials never enter the recorded session or event evidence.
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
from pathlib import Path
from typing import Any, TextIO
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from websockets.sync.client import connect

from .simple_realtime import AgentTransportError, RealtimeAgent

SECRET_ENDPOINT = "https://api.elevenlabs.io/v1/convai/realtime/client_secrets"
SOCKET_ENDPOINT = "wss://api.elevenlabs.io/v1/convai/realtime"
SESSION_SECONDS = 7200
_AUTH_FIELDS = frozenset({"client_secret", "authorization", "api_key", "xi-api-key"})


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ElevenRealtimeAgent(RealtimeAgent):
    _input_delivery_mode = "realtime_paced"

    def __init__(self) -> None:
        self.key = os.environ.get("ELEVENLABS_API_KEY", "")
        if not self.key:
            raise ValueError("set ELEVENLABS_API_KEY before using --agent eleven-realtime")
        self.model = os.environ.get("ELEVEN_REALTIME_MODEL", "eleven_realtime_v1_mini")
        if self.model not in {"eleven_realtime_v1_mini", "eleven_realtime_v1_max"}:
            raise ValueError("ELEVEN_REALTIME_MODEL must select a documented Eleven Realtime model")
        self.voice = os.environ.get("ELEVEN_REALTIME_VOICE", "brian")
        if not self.voice.strip():
            raise ValueError("ELEVEN_REALTIME_VOICE must be nonempty")
        self.url = SOCKET_ENDPOINT
        self.timeout = float(os.environ.get("ELEVEN_REALTIME_TIMEOUT_SECONDS", "180"))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("ELEVEN_REALTIME_TIMEOUT_SECONDS must be finite and positive")
        self._socket: Any = None
        self._closed = False
        self._turn = 0
        self._contexts: list[str] = []
        self._last_public_json: str | None = None
        self._tool_results: dict[str, tuple[str, str, str]] = {}
        self._responses: set[str] = set()
        self._client_secret: str | None = None
        self._expected_session: dict[str, Any] | None = None

    def _event_for_archive(self, event: dict[str, Any]) -> dict[str, Any]:
        def public(value):
            if isinstance(value, dict):
                return {key: "[authentication redacted]" if key.lower() in _AUTH_FIELDS else public(item)
                        for key, item in value.items()}
            if isinstance(value, list):
                return [public(item) for item in value]
            if isinstance(value, str):
                for secret in (self.key, self._client_secret):
                    if secret:
                        value = value.replace(secret, "[authentication redacted]")
            return value

        return public(event)

    def _session_configuration(self, tools: list[dict[str, Any]]) -> dict[str, Any]:
        session = super()._session_configuration(tools)
        # ElevenLabs' output-format schema has no rate member; PCM is 24kHz.
        session["audio"]["output"]["format"].pop("rate")
        # Match the actual streaming clock; bursty sessions stalled on audio EOT.
        session["audio"]["input"]["pacing"] = "realtime"
        session["turn_detection"] = None
        session["max_duration_seconds"] = SESSION_SECONDS
        self._expected_session = session
        return session

    def _validate_session(self, session: Any) -> None:
        if not isinstance(session, dict) or session.get("model") != self.model:
            raise RuntimeError("Eleven Realtime did not confirm the exact selected model; no fallback")
        audio = session.get("audio")
        if not isinstance(audio, dict):
            raise TypeError("Eleven Realtime did not confirm audio session configuration")
        incoming, outgoing = audio.get("input"), audio.get("output")
        if not isinstance(incoming, dict) or not isinstance(outgoing, dict):
            raise TypeError("Eleven Realtime did not confirm audio directions")
        input_format, output_format = incoming.get("format"), outgoing.get("format")
        if (
            not isinstance(input_format, dict) or input_format.get("type") != "audio/pcm"
            or input_format.get("rate", 24000) != 24000
            or not isinstance(output_format, dict) or output_format.get("type") != "audio/pcm"
            or output_format.get("rate", 24000) != 24000
            or outgoing.get("voice") != self.voice
            or incoming.get("turn_detection") is not None
            or session.get("turn_detection") is not None
            or incoming.get("pacing", "realtime") != "realtime"
        ):
            raise RuntimeError("Eleven Realtime negotiated an incompatible audio/voice/turn configuration")
        if "tools" in session and self._expected_session is not None:
            actual_tools, expected_tools = session["tools"], self._expected_session["tools"]
            if not isinstance(actual_tools, list) or len(actual_tools) != len(expected_tools):
                raise RuntimeError("Eleven Realtime negotiated different CRM tools")
            actual = {tool.get("name"): tool for tool in actual_tools if isinstance(tool, dict)}
            if len(actual) != len(expected_tools) or any(
                any(actual.get(tool["name"], {}).get(key) != value for key, value in tool.items())
                for tool in expected_tools
            ):
                raise RuntimeError("Eleven Realtime changed the public CRM tool contract")

    def _prepare_connection(self, session: dict[str, Any], directory: Path) -> None:
        request_body = {"session": session, "expires_after": {"anchor": "created_at", "seconds": 600}}
        (directory / "client-secret-request.json").write_text(
            json.dumps(request_body, indent=2, allow_nan=False) + "\n"
        )
        request = Request(
            SECRET_ENDPOINT, data=json.dumps(request_body, allow_nan=False).encode(), method="POST",
            headers={"xi-api-key": self.key, "Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with build_opener(_NoRedirect()).open(request, timeout=self.timeout) as response:
                parsed = json.loads(response.read())
        except HTTPError as error:
            # Provider error bodies can echo authorization. Retain only safe status.
            (directory / "client-secret-response.json").write_text(json.dumps({"http_status": error.code}) + "\n")
            raise RuntimeError("Eleven Realtime credential request failed; see archived HTTP status") from None
        except (OSError, URLError) as error:
            raise AgentTransportError(stage="connect", original_error=error) from None
        if not isinstance(parsed, dict):
            raise TypeError("Eleven Realtime credential response is not an object")
        secret, expiry = parsed.get("value"), parsed.get("expires_at")
        self._client_secret = secret if isinstance(secret, str) else None
        selected = {"expires_at": expiry, "session": parsed.get("session"), "credential_archived": False}
        (directory / "client-secret-response.json").write_text(
            json.dumps(self._event_for_archive(selected), indent=2, allow_nan=False) + "\n"
        )
        if not isinstance(secret, str) or not secret or type(expiry) is not int or expiry <= time.time():
            raise RuntimeError("Eleven Realtime did not return a valid unexpired credential")
        self._validate_session(parsed.get("session"))

    def _connect_session(self, session: dict[str, Any], directory: Path) -> Any:
        if not self._client_secret:
            raise RuntimeError("Eleven Realtime lacks its prepared connection credential")
        return connect(
            SOCKET_ENDPOINT, additional_headers={"Authorization": "Bearer " + self._client_secret},
            open_timeout=self.timeout, close_timeout=10, max_size=32 * 1024 * 1024, proxy=True,
        )

    def _receive(self, log: TextIO, deadline: float) -> dict[str, Any]:
        event = super()._receive(log, deadline)
        if event["type"] in {"session.created", "session.updated"}:
            self._validate_session(event.get("session"))
        return event

    def _response_metadata(self, usage: list[dict[str, Any]]) -> dict[str, Any]:
        return {**super()._response_metadata(usage), "transport": "elevenlabs_realtime",
                "architecture": "provider_managed_cascade", "component_models": "undisclosed"}

    def _send_input_audio(self, pcm: bytes, log: TextIO, deadline: float) -> None:
        started = time.monotonic()

        def wait_until(target: float) -> None:
            now = time.monotonic()
            wait = target - now
            if now >= deadline or target >= deadline:
                raise AgentTransportError(stage="deadline")
            if wait > 0:
                time.sleep(wait)

        for offset in range(0, len(pcm), 4800):
            wait_until(started + offset / 48000)
            self._send({"type": "input_audio_buffer.append",
                        "audio": base64.b64encode(pcm[offset:offset + 4800]).decode()}, log)
        wait_until(started + len(pcm) / 48000)


def create_agent() -> ElevenRealtimeAgent:
    return ElevenRealtimeAgent()
