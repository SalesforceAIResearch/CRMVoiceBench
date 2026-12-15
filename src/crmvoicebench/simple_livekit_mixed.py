"""LiveKit AgentSession cascades with configurable OpenAI and Anthropic APIs.

The official plugins own model serialization, sentence streaming, and tool loops.
Only HTTP evidence capture and preservation of the public CRM schema are added.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import io as byte_io
import json
import math
import os
import re
import time
import wave
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit

import anthropic as anthropic_sdk
import httpx2 as httpx
import openai as openai_sdk
from livekit import rtc
from livekit.agents import AgentSession, APIConnectOptions, llm
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.plugins import anthropic, openai
from openai.types import Reasoning

from .simple_audio import pcm_wav_duration
from .simple_livekit_cascade import (
    ArchiveAudioOutput,
    LiveKitCascadeAgent,
    ObservedAgent,
    TurnArchive,
    _save,
    _tool,
)
from .simple_livekit_http import _parsed_response, _safe_endpoint, _socket_options
from .simple_livekit_http import _save as _update
from .simple_realtime import BASE_INSTRUCTIONS
from .simple_runtime_outcomes import AgentTransportError

CONFIGS = {
    "gpt_flagship": {"model": "gpt-6-sol", "asr": "gpt-transcribe",
                     "provider": "openai", "llm_provider": "openai"},
    "claude_light": {"model": "claude-haiku-4-5@20251001", "asr": "gpt-4o-mini-transcribe",
                     "provider": "anthropic_openai_speech",
                     "llm_provider": "anthropic", "location": "us-east5"},
    "claude_flagship": {"model": "claude-opus-5-5", "asr": "gpt-transcribe",
                        "provider": "anthropic_openai_speech",
                        "llm_provider": "anthropic", "location": "us"},
}


def _transport_error(error):
    """Keep SDK transport failures recoverable without exposing their messages."""
    if isinstance(error, (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout)):
        stage = "deadline"
    elif isinstance(error, (httpx.ConnectError, httpx.ProxyError)):
        stage = "connect"
    elif isinstance(error, httpx.WriteError):
        stage = "send"
    elif isinstance(error, (httpx.ReadError, httpx.CloseError, httpx.RemoteProtocolError)):
        stage = "receive"
    else:
        return None
    return AgentTransportError(stage=stage, original_error=error)


class _BodyStream(httpx.AsyncByteStream):
    def __init__(self, response, directory, record, started):
        self.stream, self.directory, self.record, self.started = response.stream, directory, record, started
        self.file = (directory / "response.body").open("xb")
        self.ledger = (directory / "response-chunks.jsonl").open("x")
        self.finished = self.closed = False
        self.sha = hashlib.sha256()
        self.encoding = response.headers.get("content-encoding", "")
        self.content_type = response.headers.get("content-type", "").split(";")[0].lower()

    def finish(self, complete, error=None):
        if self.finished:
            return
        self.finished = True
        self.file.close()
        self.ledger.close()
        r = self.record
        r.update(elapsed_seconds=time.monotonic() - self.started,
                 response_body_capture="complete" if complete else "partial",
                 transport_eof_observed=complete,
                 response_body_sha256=self.sha.hexdigest(),
                 status="responded" if complete and 200 <= r["http_status"] < 300 else "error")
        if error is not None or not complete:
            r["error_type"] = type(error).__name__ if error is not None else "ResponseClosedBeforeEOF"
        raw = (self.directory / "response.body").read_bytes()
        # SDK transports yield encoded bytes; evidence keeps those exact bytes.
        try:
            decoded = httpx.Response(200, headers={"content-encoding": self.encoding}, content=raw).content
        except (httpx.DecodingError, ValueError) as e:
            decoded = b""
            r["response_parse_error_type"] = type(e).__name__
        binary = r["component"] == "tts" and self.content_type in {"audio/pcm", "application/octet-stream", "audio/wav", "audio/x-wav"}
        sse = self.content_type == "text/event-stream"
        r.update(response_format="binary" if binary else "sse" if sse else "json",
                 response_content_encoding=self.encoding, response_content_type=self.content_type)
        if not binary:
            parsed, objects, tail, invalid = _parsed_response(decoded, sse)
            r.update(unparsed_tail_bytes=tail, invalid_response_frames=invalid)
            if parsed is not None:
                _save(self.directory / ("response.events.json" if sse else "response.json"), parsed)
            models, kinds, reasons, usage = [], [], [], {}
            for obj in objects:
                kind = obj.get("type")
                if isinstance(kind, str):
                    kinds.append(kind)
                nested = obj.get("response", obj.get("message", obj))
                if not isinstance(nested, dict):
                    nested = obj
                model = nested.get("model")
                if isinstance(model, str) and model not in models:
                    models.append(model)
                if isinstance(nested.get("id"), str):
                    r["response_id"] = nested["id"]
                if isinstance(nested.get("usage"), dict):
                    usage.update(nested["usage"])
                if isinstance(obj.get("usage"), dict):
                    usage.update(obj["usage"])
                delta = obj.get("delta", {})
                reason = delta.get("stop_reason") if isinstance(delta, dict) else None
                if isinstance(reason, str):
                    reasons.append(reason)
                if kind == "speech.audio.delta":
                    try:
                        audio = base64.b64decode(obj.get("delta", "") or obj.get("audio", ""), validate=True)
                    except (ValueError, TypeError):
                        r["invalid_response_frames"] += 1
                    else:
                        r["decoded_audio_bytes"] = r.get("decoded_audio_bytes", 0) + len(audio)
                if kind in {"response.completed", "response.failed", "response.incomplete"}:
                    r["completion_status"] = nested.get("status")
            r.update(response_models=models, event_types=list(dict.fromkeys(kinds)), finish_reasons=reasons)
            if models:
                r["response_model"] = models[-1]
            if usage:
                r.update(usage=usage, usage_semantics="merged_provider_usage_fields_in_this_response")
            # The official OpenAI TTS plugin stops on SSE [DONE] and closes its
            # response without asking the transport for a subsequent EOF. That
            # is complete model output, but does not establish HTTP body EOF.
            frames = [part.strip() for part in re.split(rb"\r?\n\r?\n", decoded) if part.strip()] if sse else []
            terminal = bool(frames and re.fullmatch(rb"data:[ \t]*\[DONE\]", frames[-1]))
            logical_tts_done = (r["component"] == "tts" and sse and terminal
                and bool(kinds) and kinds[-1] == "speech.audio.done"
                and r.get("decoded_audio_bytes", 0) > 0 and r["decoded_audio_bytes"] % 2 == 0
                and not tail and not r.get("invalid_response_frames")
                and not r.get("response_parse_error_type"))
            r["protocol_terminal_observed"] = bool(logical_tts_done)
            if not complete and error is None and logical_tts_done and 200 <= r["http_status"] < 300:
                r.update(status="responded", response_body_capture="through_protocol_terminal",
                    completion_semantics="speech.audio.done_and_SSE_DONE;_HTTP_EOF_unobserved")
                r.pop("error_type", None)
        _update(self.directory / "metadata.json", r)

    async def __aiter__(self):
        try:
            async for chunk in self.stream:
                if not chunk:
                    continue
                offset = time.monotonic() - self.started
                self.record.setdefault("first_response_chunk_seconds", offset)
                self.file.write(chunk)
                self.file.flush()
                self.sha.update(chunk)
                self.ledger.write(json.dumps({"index": self.record["response_chunks"],
                    "offset_seconds": offset, "bytes": len(chunk),
                    "sha256": hashlib.sha256(chunk).hexdigest()}, allow_nan=False) + "\n")
                self.ledger.flush()
                self.record["response_chunks"] += 1
                self.record["response_body_bytes"] += len(chunk)
                yield chunk
        except BaseException as error:
            self.finish(False, error)
            transport = _transport_error(error)
            if transport is not None:
                raise transport from None
            raise
        else:
            self.finish(True)

    async def aclose(self):
        if self.closed:
            return
        self.closed = True
        try:
            await self.stream.aclose()
        except BaseException as error:
            self.finish(False, error)
            transport = _transport_error(error)
            if transport is not None:
                raise transport from None
            raise
        finally:
            self.finish(False)


class _Transport(httpx.AsyncBaseTransport):
    def __init__(self, archive, component, endpoint, model, protocol):
        self.archive, self.component, self.endpoint = archive, component, urlsplit(endpoint).hostname
        self.model, self.protocol = model, protocol
        self.inner = httpx.AsyncHTTPTransport(retries=0, socket_options=_socket_options())

    async def handle_async_request(self, request):
        if request.url.host != self.endpoint:
            raise ValueError("Unexpected provider evidence endpoint")
        started = time.monotonic()
        directory = self.archive.directory / f"{len(self.archive.records):03d}-{self.component}"
        directory.mkdir(exist_ok=False)
        record = {"component": self.component, "method": request.method,
                  "request_kind": "inference" if request.method == "POST" else "metadata",
                  "endpoint": _safe_endpoint(request.url), "query_parameters_omitted": bool(request.url.query),
                  "http_attempts": 1, "artifacts": directory.name, "status": "pending",
                  "timing_semantics": "transport_entry_to_body_eof; chunk_times_are_client_receipt",
                  "response_body_capture": "not_started", "response_body_bytes": 0, "response_chunks": 0,
                  "requested_model": self.model, "provider_protocol": self.protocol}
        self.archive.records.append(record)
        _update(directory / "metadata.json", record)
        try:
            body = await request.aread()
            (directory / "request.body").write_bytes(body)
            record.update(request_body_bytes=len(body), request_body_sha256=hashlib.sha256(body).hexdigest())
            # Content-Type alone is safe; never persist authentication headers.
            record["request_content_type"] = request.headers.get("content-type", "")
            try:
                parsed = json.loads(body)
            except (ValueError, UnicodeError):
                parsed = None
            if parsed is not None:
                _save(directory / "request.json", parsed)
            opening = time.monotonic()
            response = await self.inner.handle_async_request(request)
            record.update(open_until_headers_seconds=time.monotonic() - opening,
                          headers_seconds=time.monotonic() - started,
                          http_status=response.status_code, status="streaming")
            _update(directory / "metadata.json", record)
            return httpx.Response(response.status_code, headers=response.headers,
                stream=_BodyStream(response, directory, record, started),
                extensions=response.extensions, request=request)
        except BaseException as error:
            record.update(status="error", error_type=type(error).__name__,
                          elapsed_seconds=time.monotonic() - started)
            _update(directory / "metadata.json", record)
            transport = _transport_error(error)
            if transport is not None:
                raise transport from None
            raise

    async def aclose(self):
        await self.inner.aclose()


class MixedHTTPArchive:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records, self.clients = [], []

    def client(self, component, endpoint, model, protocol, timeout):
        client = httpx.AsyncClient(transport=_Transport(self, component, endpoint, model, protocol),
                                    timeout=timeout, follow_redirects=False, trust_env=False)
        self.clients.append(client)
        return client

    def validate_completed(self, component, since_index=0):
        records = [r for r in self.records[since_index:]
                   if r["component"] == component and r["request_kind"] == "inference"]
        if not records:
            raise RuntimeError(f"Provider {component} has no completed inference requests")
        for r in records:
            captured = (r.get("response_body_capture") == "complete" or component == "tts"
                and r.get("response_body_capture") == "through_protocol_terminal"
                and r.get("protocol_terminal_observed") is True)
            valid = (r.get("status") == "responded" and captured
                     and r.get("response_body_bytes", 0) > 0 and not r.get("response_parse_error_type")
                     and not r.get("invalid_response_frames") and not r.get("unparsed_tail_bytes"))
            if component == "llm":
                if r["provider_protocol"] == "openai_responses":
                    valid = valid and r.get("completion_status") == "completed" and "response.completed" in r.get("event_types", [])
                else:
                    reasons = r.get("finish_reasons", [])
                    valid = valid and "message_stop" in r.get("event_types", []) and bool(reasons) and reasons[-1] in {"end_turn", "tool_use"}
            elif component == "tts":
                if r.get("response_format") == "binary":
                    valid = valid and r["response_body_bytes"] % 2 == 0
                else:
                    size = r.get("decoded_audio_bytes", 0)
                    valid = valid and "speech.audio.done" in r.get("event_types", []) and size > 0 and size % 2 == 0
            if not valid:
                raise RuntimeError(f"Provider {component} response lacks complete generation evidence")

    async def aclose(self):
        try:
            for client in self.clients:
                await client.aclose()
        finally:
            _save(self.directory / "requests.json", self.records)


class ObservedOpenAITTS(openai.TTS):
    def __init__(self, *, archive, **kwargs):
        self.archive = archive
        super().__init__(**kwargs)

    def synthesize(self, text, *, conn_options):
        self.archive.event("tts_text", text=text)
        return super().synthesize(text, conn_options=conn_options)


class LiveKitMixedCascadeAgent(LiveKitCascadeAgent):
    def __init__(self, tier):
        self.config = deepcopy(CONFIGS[tier])
        self.tier = tier
        self.model, self.asr = self.config["model"], self.config["asr"]
        self.asr = os.environ.get("OPENAI_ASR_MODEL") or self.asr
        self.tts = os.environ.get("OPENAI_TTS_MODEL") or "gpt-4o-mini-tts"
        self.voice = os.environ.get("OPENAI_TTS_VOICE") or "alloy"
        self.project = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self.timeout = float(os.environ.get("MIXED_CASCADE_TIMEOUT_SECONDS", "1260"))
        self.base = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.anthropic_backend = os.environ.get("ANTHROPIC_BACKEND", "api")
        self.anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
        self.anthropic_base = (os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        parsed = urlsplit(self.base)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (parsed.scheme != "https" and not (local and parsed.scheme == "http")) or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("OPENAI_BASE_URL requires HTTPS (or local HTTP), without credentials or query")
        if not self.key or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("OPENAI_API_KEY and finite positive timeout required")
        if tier == "gpt_flagship":
            self.model = os.environ.get("OPENAI_MODEL") or self.model
        else:
            model_setting = "ANTHROPIC_LIGHT_MODEL" if tier == "claude_light" else "ANTHROPIC_FLAGSHIP_MODEL"
            self.model = os.environ.get(model_setting) or os.environ.get("ANTHROPIC_MODEL") or self.model
            if self.anthropic_backend not in {"api", "vertex"}:
                raise ValueError("ANTHROPIC_BACKEND must be api or vertex")
            if self.anthropic_backend == "vertex":
                if not self.project:
                    raise ValueError("set GOOGLE_CLOUD_PROJECT for ANTHROPIC_BACKEND=vertex")
                location = os.environ.get("GOOGLE_CLOUD_LOCATION") or self.config["location"]
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", location):
                    raise ValueError("GOOGLE_CLOUD_LOCATION must be a plain identifier")
                self.config.update(llm_provider="google_vertex_anthropic", location=location)
            else:
                parsed = urlsplit(self.anthropic_base)
                local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
                if (parsed.scheme != "https" and not (local and parsed.scheme == "http")) or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
                    raise ValueError("ANTHROPIC_BASE_URL requires HTTPS (or local HTTP), without credentials or query")
                if not self.anthropic_key:
                    raise ValueError("set ANTHROPIC_API_KEY for Claude API cascades")
                self.config["location"] = None
        self._history = llm.ChatContext.empty()
        self._tools_json = self._last_public_json = None
        self._turn, self._closed = 0, False

    def metadata(self):
        return {"provider": self.config["provider"], "llm_provider": self.config["llm_provider"],
                "asr_provider": "openai", "tts_provider": "openai",
                "transport": "livekit_cascade", "evidence_protocol": "livekit_cascade_stream_v1",
                "model": self.model, "asr": self.asr, "tts": self.tts, "voice": self.voice,
                "baseline_tier": self.tier, "thinking_config": "provider_default",
                "project": self.project if self.tier.startswith("claude") and self.anthropic_backend == "vertex" else None,
                "location": self.config.get("location"),
                "tool_batch_limit": 24, "tool_call_limit": 64,
                "livekit_version": importlib.metadata.version("livekit-agents"),
                "plugin_versions": {x: importlib.metadata.version(x) for x in (
                    "livekit-plugins-openai", "livekit-plugins-anthropic", "openai", "anthropic")}}

    def _openai_client(self, http, component):
        model = {"asr": self.asr, "llm": self.model, "tts": self.tts}[component]
        protocol = "openai_responses" if component == "llm" else "openai_audio"
        return openai_sdk.AsyncOpenAI(api_key=self.key, base_url=self.base,
            max_retries=0,
            http_client=http.client(component, self.base, model, protocol, self.timeout))

    def _model(self, http):
        if self.tier == "gpt_flagship":
            sdk = self._openai_client(http, "llm")
            model = openai.responses.LLM(model=self.model, client=sdk, use_websocket=False,
                store=False, reasoning=Reasoning(), prompt_cache_breakpoints=False)
        elif self.anthropic_backend == "vertex":
            location = self.config["location"]
            endpoint = ("https://aiplatform.us.rep.googleapis.com/v1" if location == "us" else
                        f"https://{location}-aiplatform.googleapis.com/v1")
            sdk = anthropic_sdk.AsyncAnthropicVertex(project_id=self.project, region=location,
                base_url=endpoint, max_retries=0,
                http_client=http.client("llm", endpoint, self.model, "anthropic_messages", self.timeout))
            model = anthropic.LLM(model=self.model, client=sdk, api_key="vertex-adc",
                                  _strict_tool_schema=False)
        else:
            sdk = anthropic_sdk.AsyncAnthropic(api_key=self.anthropic_key,
                base_url=self.anthropic_base, max_retries=0,
                http_client=http.client("llm", self.anthropic_base, self.model,
                    "anthropic_messages", self.timeout))
            model = anthropic.LLM(model=self.model, client=sdk, api_key=self.anthropic_key,
                                  _strict_tool_schema=False)
        return model, sdk

    def _public_tools(self, schemas, archive, call_tool):
        tools = [_tool(schema, archive, call_tool) for schema in schemas]
        if self.tier == "gpt_flagship":
            for tool in tools:
                # Responses otherwise normalizes omitted strict to true. Keep
                # optional CRM properties optional without changing raw schema.
                tool.info.raw_schema["strict"] = False
        return tools

    async def _respond(self, context, call_tool, archive: TurnArchive):
        directory = archive.directory
        _save(directory / "adapter-config.json", self.metadata())
        original = Path(context["audio_path"]).read_bytes()
        (directory / "input.original.wav").write_bytes(original)
        pcm_wav_duration(original)
        caller_sha = hashlib.sha256(original).hexdigest()
        with wave.open(byte_io.BytesIO(original), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getcomptype()) != (1, 2, "NONE"):
                raise ValueError("OpenAI STT requires mono uncompressed PCM16")
            frame = rtc.AudioFrame(stream.readframes(stream.getnframes()), stream.getframerate(), 1, stream.getnframes())
        http = MixedHTTPArchive(directory / "http")
        archive.provider_records = http.records
        providers, clients, session = [], [], None
        conn = APIConnectOptions(max_retry=0, timeout=self.timeout)
        try:
            sdk = self._openai_client(http, "asr")
            clients.append(sdk)
            recognizer = openai.STT(model=self.asr, client=sdk, language="en", use_realtime=False)
            providers.append(recognizer)
            event = await recognizer.recognize(frame, conn_options=conn)
            http.validate_completed("asr")
            transcript = event.alternatives[0].text if event.alternatives else ""
            if not transcript.strip():
                raise RuntimeError("LiveKit OpenAI STT returned no transcript")
            _save(directory / "input-transcript.json", {"text": transcript, "model": self.asr,
                "provider": "openai", "caller_audio_sha256": caller_sha,
                "source": "livekit_stt_final", "speech_event": repr(event)})
            public = {k: v for k, v in context["session"].items() if k != "tool_schemas"}
            schemas = context["session"]["tool_schemas"]
            tools_json = json.dumps(schemas, sort_keys=True, allow_nan=False)
            if self._tools_json is not None and tools_json != self._tools_json:
                raise ValueError("CRM tool schemas changed within a case")
            self._tools_json = tools_json
            public_json = json.dumps(public, sort_keys=True, ensure_ascii=False, allow_nan=False)
            prefix = "New call. " if context["turn_index"] == 0 else "Current turn. "
            public_text = prefix.rstrip()
            if public_json != self._last_public_json:
                public_text = prefix + "Public context: " + json.dumps(public, ensure_ascii=False, allow_nan=False)
            self._last_public_json = public_json
            model, sdk = self._model(http)
            providers.append(model)
            clients.append(sdk)
            sdk = self._openai_client(http, "tts")
            clients.append(sdk)
            speech = ObservedOpenAITTS(archive=archive, model=self.tts, voice=self.voice,
                sample_rate=24000, response_format="pcm", client=sdk, instructions=None)
            providers.append(speech)
            agent = ObservedAgent(archive=archive, http=http, transcript=transcript,
                caller_sha=caller_sha, instructions=BASE_INSTRUCTIONS, chat_ctx=self._history,
                tools=self._public_tools(schemas, archive, call_tool))
            session = AgentSession(llm=model, tts=speech, vad=None, max_tool_steps=25,
                tts_text_transforms=None, expressive=False, user_away_timeout=None,
                conn_options=SessionConnectOptions(stt_conn_options=conn, llm_conn_options=conn,
                    tts_conn_options=conn, max_unrecoverable_errors=1))

            @session.on("error")
            def preserve_provider_error(event):
                error = getattr(getattr(event, "error", None), "error", None)
                if archive.fatal is None and isinstance(error, Exception):
                    archive.fatal = error

            session.output.audio = ArchiveAudioOutput(archive)
            await session.start(agent=agent, record=False)
            handle = session.generate_reply(user_input=llm.ChatMessage(role="user", content=[public_text, transcript]),
                input_modality="audio", allow_interruptions=False)
            await handle
            if archive.fatal:
                raise archive.fatal
            if handle.exception():
                raise handle.exception()
            http.validate_completed("tts")
            text = "".join(archive.text)
            if not text.strip() or not archive.pcm:
                raise RuntimeError("LiveKit completed without spoken model text and PCM")
            self._history = agent.chat_ctx.copy()
            _save(directory / "history.json", self._history.to_dict())
            _save(directory / "requests.json", http.records)
            return {"text": text, "audio_path": str(directory / "response.wav"), "metadata": {
                **self.metadata(), "streamed_audio": True, "transcript": transcript,
                "response_text_source": "model_output_text",
                "audio_delivery": "livekit_sentence_and_pcm_stream",
                "asr_transport": "official_livekit_openai_audio_transcriptions_api"}}
        finally:
            if session is not None:
                await session.aclose()
            for provider in reversed(providers):
                await provider.aclose()
            for client in clients:
                await client.close()
            await http.aclose()
            if not (directory / "requests.json").exists():
                _save(directory / "requests.json", http.records)


def create_gpt_flagship_agent():
    return LiveKitMixedCascadeAgent("gpt_flagship")


def create_claude_light_agent():
    return LiveKitMixedCascadeAgent("claude_light")


def create_claude_flagship_agent():
    return LiveKitMixedCascadeAgent("claude_flagship")
