"""Vertex audio transcription -> tool-using Gemini -> verbatim Gemini TTS.

This is a tested-system transport, separate from the evaluator's Scribe ASR.
Only caller WAV bytes, public context and ordinary CRM tools enter the model.
Each HTTP request has one attempt, archived without authentication material.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import socket
import sys
import time
import wave
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from http.client import HTTPSConnection, IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from crmvoicebench.simple_audio import pcm_wav_duration
from crmvoicebench.simple_gemini_live import _adc_access_token
from crmvoicebench.simple_realtime import BASE_INSTRUCTIONS
from crmvoicebench.simple_runtime_outcomes import (
    AgentResourceLimitError,
    AgentRuntimeError,
    AgentTransportError,
)
from crmvoicebench.simple_timing import mark_first_audio, mark_input_end

_CARBON_OUTPUT_LIMIT = 65536
_CARBON_SEGMENT_LIMIT = 32768
_CARBON_CONTINUATION_PROTOCOL = "carbon_rest_continuation_65536_v1"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _KeepAliveHTTPSConnection(HTTPSConnection):
    """Keep a silent generation's TCP flow alive across idle network gateways."""

    def __init__(self, *args: Any, diagnostics: dict[str, Any], **kwargs: Any) -> None:
        self._transport_diagnostics = diagnostics
        super().__init__(*args, **kwargs)

    def connect(self) -> None:
        # Preserve the standard library's CA and hostname verification, proxy
        # tunnel and TLS handshake. Configure the resulting socket before the
        # HTTP request is sent and before waiting for its response headers.
        super().connect()
        assert self.sock is not None
        observed: dict[str, Any] = {"applied_before_http_request": False}
        self._transport_diagnostics["tcp_keepalive"] = observed
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        observed["SO_KEEPALIVE"] = self.sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
        for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 30), ("TCP_KEEPCNT", 5)):
            option = getattr(socket, name, None)
            if option is None:
                # macOS exposes the idle timer under TCP_KEEPALIVE instead.
                option = getattr(socket, "TCP_KEEPALIVE", None) if name == "TCP_KEEPIDLE" else None
            if option is None:
                if sys.platform.startswith("linux"):
                    raise OSError(f"Required Linux socket option {name} is unavailable")
                observed[name] = "unsupported"
                continue
            self.sock.setsockopt(socket.IPPROTO_TCP, option, value)
            observed[name] = self.sock.getsockopt(socket.IPPROTO_TCP, option)
            if observed[name] != value:
                raise OSError(f"TCP keepalive option {name} did not take effect")
        if observed["SO_KEEPALIVE"] != 1:
            raise OSError("TCP keepalive did not take effect")
        observed["applied_before_http_request"] = True


class _KeepAliveHTTPSHandler(HTTPSHandler):
    def __init__(self, diagnostics: dict[str, Any]) -> None:
        super().__init__()
        self._transport_diagnostics = diagnostics

    def https_open(self, request: Request):
        connection = partial(_KeepAliveHTTPSConnection, diagnostics=self._transport_diagnostics)
        return self.do_open(connection, request, context=self._context)


def _save(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


@contextmanager
def _phase(diagnostics: dict[str, Any], name: str):
    diagnostics["phase"] = name
    started = time.monotonic()
    try:
        yield
    finally:
        diagnostics["phase_seconds"][name] = time.monotonic() - started


def _candidate(data: dict[str, Any]) -> dict[str, Any]:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 1:
        raise ValueError("Gemini must return exactly one candidate")
    candidate = candidates[0]
    if not isinstance(candidate, dict):
        raise TypeError("Gemini returned an invalid candidate")
    return candidate


def _text(parts: list[dict[str, Any]], *, transcription: bool = False) -> str:
    visible = [part for part in parts if not part.get("thought")]
    chunks = [part["text"] for part in visible if isinstance(part.get("text"), str)]
    if not chunks and transcription:
        chunks = [part["audioTranscription"]["text"] for part in visible
                  if isinstance(part.get("audioTranscription"), dict)
                  and isinstance(part["audioTranscription"].get("text"), str)]
    return "".join(chunks)


def _parts(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list) or not parts or not all(isinstance(p, dict) for p in parts):
        raise ValueError("Gemini candidate lacks valid content parts")
    return parts


class GeminiCascadeAgent:
    """Synchronous cascade with one conversation retained across calls in a case."""

    def __init__(self) -> None:
        self.project = os.environ.get("GEMINI_CASCADE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self.model = os.environ.get("GEMINI_CASCADE_MODEL", "gemini-3.8-flash")
        self._carbon_continuation = self.model == "gemini-4-carbon"
        self.asr = os.environ.get("GEMINI_CASCADE_ASR_MODEL", "gemini-transcribe-1")
        self.tts = os.environ.get("GEMINI_CASCADE_TTS_MODEL", "gemini-3.8-flash-lite-tts")
        self.voice = os.environ.get("GEMINI_CASCADE_VOICE", "Kore")
        if not self.project:
            raise ValueError("set GEMINI_CASCADE_PROJECT or GOOGLE_CLOUD_PROJECT before using --agent gemini-cascade")
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
               for value in (self.project, self.model, self.asr, self.tts, self.voice)):
            raise ValueError("Gemini cascade project, models and voice must be plain identifiers")
        self.timeout = float(os.environ.get("GEMINI_CASCADE_TIMEOUT_SECONDS", "1260"))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("GEMINI_CASCADE_TIMEOUT_SECONDS must be finite and positive")
        self.contents: list[dict[str, Any]] = []
        self._turn = 0
        self._closed = False
        self._token = ""
        self._token_started = 0.0
        self._tools_json: str | None = None
        self._last_public_json: str | None = None

    def close(self) -> None:
        self._closed = True
        self._token = ""

    def _request(self, component: str, model: str, body: dict[str, Any],
                 directory: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
        directory.mkdir(exist_ok=False)
        asr = component == "asr"
        host = "aiplatform.us.rep.googleapis.com" if asr else "aiplatform.googleapis.com"
        version, location = ("v1beta1", "us") if asr else ("v1", "global")
        if component == "llm" and self._carbon_continuation:
            # The model card and REST reference both support continuation here;
            # the guide's conflicting v1 claim is not needed by this adapter.
            version = "v1beta1"
        url = (f"https://{host}/{version}/projects/{self.project}/locations/{location}"
               f"/publishers/google/models/{model}:generateContent")
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        (directory / "request.json").write_bytes(encoded)
        diagnostics: dict[str, Any] = {
            "version": 1, "timeout_semantics": "socket_blocking_io",
            "request_body_bytes": len(encoded),
            "request_body_sha256": hashlib.sha256(encoded).hexdigest(),
            "phase": "authentication", "phase_seconds": {},
            "response_body_capture": "not_started", "response_body_bytes_preserved": 0,
        }
        record: dict[str, Any] = {
            "component": component, "requested_model": model, "endpoint": url,
            "location": location, "http_attempts": 0, "timeout_seconds": self.timeout,
            "status": "error", "artifacts": directory.name, "diagnostics": diagnostics,
        }
        records.append(record)
        started = time.monotonic()
        try:
            with _phase(diagnostics, "authentication"):
                if not self._token or started - self._token_started >= 2700:
                    self._token = _adc_access_token()
                    self._token_started = time.monotonic()
            request = Request(url, data=encoded, method="POST", headers={
                "Authorization": "Bearer " + self._token,
                "Content-Type": "application/json", "x-goog-user-project": self.project,
            })
            record["http_attempts"] = 1
            try:
                # urllib combines connecting, sending and waiting for headers.
                # This phase is not a measurement of server inference alone.
                with _phase(diagnostics, "open_until_headers"):
                    try:
                        response = build_opener(
                            _NoRedirect(), _KeepAliveHTTPSHandler(diagnostics),
                        ).open(request, timeout=self.timeout)
                    except HTTPError as error:
                        response = error
                with response:
                    code = response.status
                    record["http_status"] = code
                    with _phase(diagnostics, "read_body"):
                        # Keep read()'s Content-Length and chunk-framing checks.
                        raw = response.read()
                diagnostics.update(response_body_capture="complete",
                                   response_body_bytes_preserved=len(raw))
            except (URLError, OSError, EOFError, IncompleteRead) as error:
                if isinstance(error, IncompleteRead):
                    diagnostics["error_category"] = "incomplete_http_body"
                    if isinstance(error.partial, bytes):
                        (directory / "response.partial.body").write_bytes(error.partial)
                        diagnostics.update(
                            response_body_capture="incomplete_read_partial",
                            response_body_bytes_preserved=len(error.partial),
                            response_partial_sha256=hashlib.sha256(error.partial).hexdigest(),
                        )
                else:
                    timeout = isinstance(error, TimeoutError) or (
                        isinstance(error, URLError) and isinstance(error.reason, TimeoutError))
                    diagnostics["error_category"] = "socket_timeout" if timeout else "transport_io_error"
                if diagnostics["phase"] == "read_body" and diagnostics["response_body_capture"] == "not_started":
                    # read() does not expose any bytes consumed before a timeout.
                    diagnostics["response_body_capture"] = "unavailable_after_error"
                raise AgentTransportError(stage="receive", original_error=error) from None
            (directory / "response.body").write_bytes(raw)
            if code != 200:
                if code in {408, 429, 500, 502, 503, 504}:
                    raise AgentTransportError(stage="receive")
                raise RuntimeError(f"Vertex returned HTTP {code}; see archived response")
            with _phase(diagnostics, "decode_validate"):
                data = json.loads(raw)
                _save(directory / "response.json", data)
                if not isinstance(data, dict):
                    raise TypeError("Gemini response must be a JSON object")
                record.update(response_model=data.get("modelVersion"), response_id=data.get("responseId"),
                              usage=data.get("usageMetadata"))
                if data.get("modelVersion") != model:
                    raise ValueError("Gemini returned a different or unreported model version")
                if "error" in data:
                    raise RuntimeError("Vertex returned an error; see archived response")
            record["status"] = "responded"
            diagnostics["phase"] = "complete"
            return data
        except BaseException as error:
            record["error_type"] = type(error).__name__
            if isinstance(error, AgentRuntimeError):
                record["runtime_outcome"] = error.to_dict()
            raise
        finally:
            record["elapsed_seconds"] = time.monotonic() - started
            _save(directory / "metadata.json", record)

    def _generate_llm(self, body: dict[str, Any], directory: Path, generation: int,
                      records: list[dict[str, Any]]) -> tuple[dict[str, Any], int]:
        if not self._carbon_continuation:
            data = self._request("llm", self.model, body, directory / f"llm-{generation:03d}", records)
            return _candidate(data), generation + 1

        # Make the documented standard total budget explicit. This is a new
        # integration configuration, not identical to historical omitted-cap v1
        # requests. Never raise the cap or resume an old MAX_TOKENS response.
        original = deepcopy(body)
        config = original.setdefault("generationConfig", {})
        if not isinstance(config, dict) or ("maxOutputTokens" in config and (
            type(config["maxOutputTokens"]) is not int or config["maxOutputTokens"] != _CARBON_OUTPUT_LIMIT
        )):
            raise ValueError("Carbon continuation requires the fixed 65536-token total output budget")
        if "continuationToken" in original:
            raise ValueError("A new Carbon generation cannot inherit a continuation token")
        config["maxOutputTokens"] = _CARBON_OUTPUT_LIMIT
        first = generation
        audit: dict[str, Any] = {
            "format": "crmvoicebench-carbon-generation-v1",
            "protocol": _CARBON_CONTINUATION_PROTOCOL,
            "total_output_token_limit": _CARBON_OUTPUT_LIMIT,
            "segment_output_token_limit": _CARBON_SEGMENT_LIMIT,
            # Every continued segment must advance by at least one output
            # token, so the unchanged total budget gives a finite bound without
            # imposing an extra request-count budget or assuming full segments.
            "maximum_segments": _CARBON_OUTPUT_LIMIT, "status": "error", "segments": [],
            "output_tokens": 0, "usage_totals": {},
        }
        merged: dict[str, Any] | None = None
        accumulated: list[dict[str, Any]] = []
        token = None
        seen: set[str] = set()
        try:
            while True:
                request = deepcopy(original)
                if token is not None:
                    request["continuationToken"] = token
                row: dict[str, Any] = {"generation": generation, "artifacts": f"llm-{generation:03d}"}
                audit["segments"].append(row)
                data = self._request("llm", self.model, request, directory / row["artifacts"], records)
                generation += 1
                candidate = _candidate(data)
                finish = candidate.get("finishReason")
                row["finish_reason"] = finish
                returned = candidate.get("continuationToken")
                row["continuation_token_present"] = returned is not None
                if isinstance(returned, str):
                    row.update(continuation_token_length=len(returned),
                               continuation_token_sha256=hashlib.sha256(returned.encode()).hexdigest())
                usage = data.get("usageMetadata")
                row["usage"] = deepcopy(usage)
                if not isinstance(usage, dict) or not ({"candidatesTokenCount", "thoughtsTokenCount"} & usage.keys()):
                    raise ValueError("Carbon segment lacks output-token accounting")
                for key, value in usage.items():
                    if key.endswith("TokenCount"):
                        if type(value) is not int or value < 0:
                            raise ValueError("Carbon segment has invalid token accounting")
                        audit["usage_totals"][key] = audit["usage_totals"].get(key, 0) + value
                output = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
                row["output_tokens"] = output
                audit["output_tokens"] += output
                if output > _CARBON_SEGMENT_LIMIT or audit["output_tokens"] > _CARBON_OUTPUT_LIMIT:
                    raise ValueError("Carbon response exceeded the fixed output budget or REST segment limit")
                content = candidate.get("content")
                parts = _parts(candidate)
                if content.get("role") != "model":
                    raise ValueError("Carbon segment must contain model content")
                header = {key: deepcopy(value) for key, value in content.items() if key != "parts"}
                if merged is None:
                    merged = header
                elif header != merged:
                    raise ValueError("Carbon segment content metadata changed")
                accumulated.extend(deepcopy(parts))
                if finish == "STOP":
                    combined = deepcopy(candidate)
                    combined["content"] = {**merged, "parts": accumulated}
                    audit["status"] = "completed"
                    audit["merged_content_sha256"] = hashlib.sha256(json.dumps(
                        combined["content"], ensure_ascii=False, allow_nan=False,
                        sort_keys=True, separators=(",", ":"),
                    ).encode()).hexdigest()
                    return combined, generation
                if finish != "CONTINUATION":
                    # MAX_TOKENS is not CONTINUATION, even with a token. The
                    # documented remedy would increase the cap, which this
                    # benchmark integration explicitly forbids doing here.
                    if finish == "MAX_TOKENS" and audit["output_tokens"] == _CARBON_OUTPUT_LIMIT:
                        raise AgentResourceLimitError(resource="output_tokens", limit=_CARBON_OUTPUT_LIMIT,
                                                      observed=audit["output_tokens"])
                    raise RuntimeError("Carbon generation did not STOP or request fixed-budget CONTINUATION")
                if not isinstance(returned, str) or not returned.strip():
                    raise ValueError("Carbon CONTINUATION lacks a valid opaque token")
                digest = hashlib.sha256(returned.encode()).hexdigest()
                if digest in seen:
                    raise ValueError("Carbon continuation token did not advance")
                seen.add(digest)
                if output <= 0:
                    raise ValueError("Carbon CONTINUATION made no output-token progress")
                if audit["output_tokens"] >= _CARBON_OUTPUT_LIMIT:
                    raise RuntimeError("Carbon continuation cannot exceed its fixed total output budget")
                token = returned
        except BaseException as error:
            audit["error_type"] = type(error).__name__
            if isinstance(error, AgentRuntimeError):
                audit["runtime_outcome"] = error.to_dict()
            raise
        finally:
            _save(directory / f"generation-{first:03d}.json", audit)

    def __call__(self, context: dict[str, Any], call_tool: Any) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("Gemini cascade is closed; a failed case cannot be retried in place")
        if context["input_mode"] != "audio":
            raise ValueError("Gemini cascade requires actual WAV audio input")
        mark_input_end("complete_wav_handoff", "complete_wav")
        caller = Path(context["audio_path"])
        directory = Path(context.get("output_dir", caller.parent)) / f"cascade-{self._turn:03d}"
        self._turn += 1
        directory.mkdir(parents=True, exist_ok=False)
        records: list[dict[str, Any]] = []
        status: dict[str, Any] = {"status": "error"}
        sequence: list[dict[str, Any]] = []
        try:
            source = caller.read_bytes()
            (directory / "input.original.wav").write_bytes(source)
            pcm_wav_duration(source)
            transcription = self._request("asr", self.asr, {
                "contents": [{"role": "user", "parts": [{"inlineData": {
                    "mimeType": "audio/wav", "data": base64.b64encode(source).decode(),
                }}]}],
                "generationConfig": {"audioTranscriptionConfig": {
                    "mode": "VERBATIM", "languageCodes": ["en-US"],
                }},
            }, directory / "asr", records)
            candidate = _candidate(transcription)
            transcript = _text(_parts(candidate), transcription=True)
            if candidate.get("finishReason") != "STOP" or not transcript.strip():
                raise RuntimeError("Gemini transcription did not complete with nonempty text")
            _save(directory / "input-transcript.json", {"text": transcript, "model": self.asr})
            session = context["session"]
            public = {key: value for key, value in session.items() if key != "tool_schemas"}
            tools = [{"name": item["name"], "description": item["description"],
                      "parametersJsonSchema": item["input_schema"]} for item in session["tool_schemas"]]
            tools_json = json.dumps(tools, sort_keys=True, allow_nan=False)
            if self._tools_json is not None and self._tools_json != tools_json:
                raise ValueError("Gemini cascade tools cannot change within a case")
            self._tools_json = tools_json
            prefix = "New call. " if context["turn_index"] == 0 else "Current turn. "
            public_json = json.dumps(public, sort_keys=True, ensure_ascii=False, allow_nan=False)
            public_text = prefix.rstrip()
            if public_json != self._last_public_json:
                public_text = prefix + "Public context: " + json.dumps(public, ensure_ascii=False, allow_nan=False)
            self.contents.append({"role": "user", "parts": [
                {"text": public_text},
                {"text": transcript},
            ]})
            self._last_public_json = public_json
            batches = calls = generation = 0
            while True:
                body: dict[str, Any] = {
                    "systemInstruction": {"parts": [{"text": BASE_INSTRUCTIONS}]},
                    "contents": self.contents,
                }
                if tools:
                    body["tools"] = [{"functionDeclarations": tools}]
                candidate, generation = self._generate_llm(body, directory, generation, records)
                parts = _parts(candidate)
                # Signatures and function IDs are opaque provider state, retained
                # exactly alongside all intermediate model text and tool calls.
                requested = [part["functionCall"] for part in parts if "functionCall" in part]
                if candidate.get("finishReason") != "STOP":
                    raise RuntimeError("Gemini model generation did not complete; see archived candidate")
                self.contents.append(deepcopy(candidate["content"]))
                if requested:
                    batches += 1
                    if batches > 24:
                        raise AgentResourceLimitError(limit=24, observed=batches)
                    responses = []
                    for function in requested:
                        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
                            raise ValueError("Gemini returned an invalid function call")
                        calls += 1
                        if calls > 64:
                            raise AgentResourceLimitError(resource="tool_calls", limit=64, observed=calls)
                        name, arguments = function["name"], function.get("args", {})
                        result = call_tool(name, arguments)
                        result = json.loads(json.dumps(result, allow_nan=False))
                        if not isinstance(result, dict):
                            raise TypeError("CRM tool results must be JSON objects")
                        response = {"name": name, "response": result}
                        if "id" in function:
                            response["id"] = function["id"]
                        responses.append({"functionResponse": response})
                        entry = {"kind": "tool_result", "generation": generation - 1,
                                 "function_call": deepcopy(function), "result": result}
                        sequence.append(entry)
                        with (directory / "tool-events.jsonl").open("a") as stream:
                            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
                    self.contents.append({"role": "user", "parts": responses})
                    continue
                text = _text(parts)
                if not text.strip():
                    raise RuntimeError("Gemini returned no final spoken response text")
                # The exact saved final model text is the TTS input and the
                # returned semantic evidence, never an inferred ASR transcript.
                _save(directory / "tts-input.json", {"text": text, "model": self.tts, "voice": self.voice})
                speech = self._request("tts", self.tts, {
                    "contents": [{"role": "user", "parts": [{"text": text}]}],
                    "generationConfig": {"responseModalities": ["AUDIO"],
                                         "speechConfig": {"voiceConfig": {"voice": self.voice}}},
                }, directory / "tts", records)
                speech_candidate = _candidate(speech)
                inline = [part["inlineData"] for part in _parts(speech_candidate) if "inlineData" in part]
                if speech_candidate.get("finishReason") != "STOP" or len(inline) != 1 or not isinstance(inline[0], dict):
                    raise ValueError("Gemini TTS must return one complete audio part")
                if str(inline[0].get("mimeType", "")).split(";")[0] not in {"audio/wav", "audio/x-wav"}:
                    raise ValueError("Gemini TTS must return a complete WAV")
                raw = base64.b64decode(inline[0]["data"], validate=True)
                output = directory / "response.wav"
                (directory / "response.provider.wav").write_bytes(raw)
                pcm_wav_duration(raw)
                with wave.open(io.BytesIO(raw), "rb") as audio:
                    if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, 24000, "NONE"):
                        raise ValueError("Gemini TTS must return mono PCM16 WAV at 24000 Hz")
                mark_first_audio()
                output.write_bytes(raw)
                status["status"] = "completed"
                return {"text": text, "audio_path": str(output), "metadata": {
                    "provider": "google_vertex", "transport": "gemini_cascade",
                    "project": self.project, "model": self.model, "asr": self.asr,
                    "tts": self.tts, "voice": self.voice, "transcript": transcript,
                    "response_text_source": "model_output_text",
                    "response_audio_source": "tts_from_model_output_text",
                    "usage": deepcopy(records), "usage_semantics": "one_record_per_http_request",
                    "context_protocol": "public_context_changes_v1",
                    **({"llm_protocol": _CARBON_CONTINUATION_PROTOCOL,
                        "llm_api_version": "v1beta1", "llm_total_output_token_limit": _CARBON_OUTPUT_LIMIT}
                       if self._carbon_continuation else {}),
                }}
        except BaseException as error:
            status["error_type"] = type(error).__name__
            if isinstance(error, AgentRuntimeError):
                status["runtime_outcome"] = error.to_dict()
            self.close()
            raise
        finally:
            _save(directory / "usage.json", records)
            _save(directory / "status.json", status)
            _save(directory / "sequence.json", {"format": "crmvoicebench-gemini-cascade-sequence-v1", "entries": sequence})


def create_agent() -> GeminiCascadeAgent:
    return GeminiCascadeAgent()
