"""LiveKit AgentSession with official Vertex Gemini STT, LLM and streaming TTS.

The benchmark hands over complete caller WAVs. LiveKit owns sentence streaming
and tool orchestration; this bridge supplies public CRM tools and records I/O.
No LiveKit room, inference service, VAD, prompt tuning or retry is required.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import io as byte_io
import json
import math
import os
import re
import socket
import time
import wave
from copy import deepcopy
from pathlib import Path
from typing import Any

import httpx
from google import genai
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    APIConnectOptions,
    APITimeoutError,
    RunContext,
    function_tool,
    llm,
)
from livekit.agents.voice import io
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.plugins import google
from livekit.plugins.google.beta import GeminiSTT, GeminiTTS

from .simple_audio import pcm_wav_duration
from .simple_livekit_http import ProviderHTTPArchive
from .simple_realtime import BASE_INSTRUCTIONS
from .simple_runtime_outcomes import (
    AgentResourceLimitError,
    AgentRuntimeError,
    AgentTransportError,
)
from .simple_timing import mark_input_end, record_audio_chunk


def _save(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def _wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)


def _error_chain(error: BaseException) -> list[BaseException]:
    """Inspect types only, including SDK wrappers that suppress their context."""
    chain, seen = [], set()
    while error is not None and id(error) not in seen and len(chain) < 12:
        chain.append(error)
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return chain


def _network_stage(error: BaseException) -> str | None:
    # Pool exhaustion, local HTTP protocol misuse and arbitrary OSError (for
    # example ENOSPC while archiving) are not external network failures.
    if isinstance(error, (TimeoutError, APITimeoutError, httpx.ConnectTimeout,
                          httpx.ReadTimeout, httpx.WriteTimeout)):
        return "deadline"
    if isinstance(error, (httpx.ConnectError, httpx.ProxyError, socket.gaierror,
                          ConnectionRefusedError)):
        return "connect"
    if isinstance(error, (httpx.WriteError, BrokenPipeError)):
        return "send"
    if isinstance(error, (httpx.ReadError, httpx.CloseError, httpx.RemoteProtocolError,
                          ConnectionError)):
        return "receive"
    return None


def _provider_failures(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Safe numeric upstream failures and paths; no response/message/URL text."""
    failures = []
    for record in records:
        code, component, artifact = (record.get(k) for k in ("http_status", "component", "artifacts"))
        if (record.get("request_kind") == "inference" and type(code) is int
                and 400 <= code <= 599 and component in {"asr", "llm", "tts"}
                and isinstance(artifact, str) and re.fullmatch(r"\d{3,}-(?:asr|llm|tts)", artifact)):
            failures.append({"component": component, "http_status": code,
                             "metadata": "http/" + artifact + "/metadata.json"})
    return failures


def _transport_failure(error: BaseException, records: list[dict[str, Any]]) -> AgentTransportError | None:
    """Recover only proved transport faults, never plugin message heuristics.

    Google plugins wrap arbitrary local errors in APIConnectionError, so that
    wrapper alone is insufficient. Exact failed inference HTTP status or a true
    typed network cause establishes recoverability; metadata GET 404 does not.
    """
    chain = _error_chain(error)
    if any(isinstance(item, AgentRuntimeError) for item in chain):
        return None
    # A local defect must not become recoverable just because an earlier
    # request failed, or because an SDK catch-all wrapped it as a connection.
    if any(isinstance(item, (AssertionError, ValueError, TypeError, httpx.PoolTimeout,
                             httpx.LocalProtocolError))
           or isinstance(item, OSError) and _network_stage(item) is None for item in chain):
        return None
    for item in reversed(chain):
        stage = _network_stage(item)
        if stage is not None:
            return AgentTransportError(stage=stage, original_error=item)
    if any(item["http_status"] == 429 or 500 <= item["http_status"] <= 599
           for item in _provider_failures(records)):
        return AgentTransportError(stage="receive")
    # Gemini STT suppresses the original transport exception with `from None`.
    # The archive preserves the exact HTTPX type even if the SDK discarded it.
    stages = {kind.__name__: stage for kind, stage in (
        (httpx.ConnectTimeout, "deadline"), (httpx.ReadTimeout, "deadline"),
        (httpx.WriteTimeout, "deadline"), (httpx.ConnectError, "connect"),
        (httpx.ProxyError, "connect"), (httpx.WriteError, "send"),
        (httpx.ReadError, "receive"), (httpx.CloseError, "receive"),
        (httpx.RemoteProtocolError, "receive"),
    )}
    for record in reversed(records):
        if (record.get("request_kind") == "inference" and record.get("status") == "error"
                and record.get("error_type") in stages):
            return AgentTransportError(stage=stages[record["error_type"]])
    return None


class TurnArchive:
    def __init__(self, directory: Path):
        self.directory = directory
        self.origin = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self.pcm = bytearray()
        self.text: list[str] = []
        self.fatal: BaseException | None = None
        self.batches = 0
        self.calls = 0
        self.model_input_saved = False
        self.provider_records: list[dict[str, Any]] = []

    def event(self, kind: str, **values: Any) -> None:
        self.events.append({"event_index": len(self.events),
                            "offset_seconds": time.monotonic() - self.origin,
                            "kind": kind, **values})

    def finish(self, status: dict[str, Any]) -> None:
        (self.directory / "response.pcm").write_bytes(self.pcm)
        if self.pcm:
            _wav(self.directory / ("response.wav" if status["status"] == "completed"
                                   else "response.partial.wav"), bytes(self.pcm))
        _save(self.directory / "sequence.json", {
            "format": "crmvoicebench-livekit-sequence-v1", "sample_rate": 24000,
            "channels": 1, "sample_width": 2, "events": self.events,
        })
        _save(self.directory / "status.json", status)


class ArchiveAudioOutput(io.AudioOutput):
    """Observe PCM availability immediately; acknowledge completion without sleep."""
    def __init__(self, archive: TurnArchive):
        super().__init__(label="benchmark-pcm-availability", sample_rate=24000,
                         capabilities=io.AudioOutputCapabilities(pause=False))
        self.archive = archive
        self.segment_bytes = 0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        stamp = time.monotonic()
        if (frame.sample_rate, frame.num_channels) != (24000, 1):
            raise ValueError("LiveKit output must be mono PCM16 24000 Hz")
        await super().capture_frame(frame)
        pcm = bytes(frame.data)
        if len(pcm) % 2:
            raise ValueError("LiveKit emitted incomplete PCM16 samples")
        record_audio_chunk(pcm, received_at=stamp)
        start = len(self.archive.pcm)
        self.archive.pcm.extend(pcm)
        self.segment_bytes += len(pcm)
        self.archive.event("audio_chunk", pcm_start=start, pcm_end=len(self.archive.pcm),
                           sha256=hashlib.sha256(pcm).hexdigest())

    def flush(self) -> None:
        super().flush()
        if self._pending_playback_count:
            self.on_playback_finished(playback_position=self.segment_bytes / 48000,
                                      interrupted=False)
        self.segment_bytes = 0

    def clear_buffer(self) -> None:
        super().flush()
        if self._pending_playback_count:
            self.on_playback_finished(playback_position=self.segment_bytes / 48000,
                                      interrupted=True)
        self.segment_bytes = 0


class ObservedGeminiTTS(GeminiTTS):
    def __init__(self, *, archive: TurnArchive, **kwargs: Any):
        self.archive = archive
        super().__init__(**kwargs)

    def synthesize(self, text: str, *, conn_options: APIConnectOptions):
        self.archive.event("tts_text", text=text)
        return super().synthesize(text, conn_options=conn_options)


class ObservedAgent(Agent):
    def __init__(self, *, archive: TurnArchive, http: ProviderHTTPArchive,
                 transcript: str, caller_sha: str, **kwargs: Any):
        self.archive, self.http = archive, http
        self.transcript, self.caller_sha = transcript, caller_sha
        super().__init__(**kwargs)

    async def _observe_errors(self, source):
        try:
            async for item in source:
                yield item
        except Exception as error:  # noqa: BLE001 -- retain the exact typed provider/local failure
            # Some framework generation tasks log and consume an exception
            # rather than exposing it through SpeechHandle.exception().
            failure = self.archive.fatal or error
            self.archive.fatal = _transport_failure(failure, self.http.records) or failure
            raise self.archive.fatal from None

    async def tts_node(self, text, model_settings):
        async for frame in self._observe_errors(Agent.default.tts_node(self, text, model_settings)):
            yield frame

    async def llm_node(self, chat_ctx, tools, model_settings):
        archive = self.archive
        if archive.fatal:
            raise archive.fatal
        if not archive.model_input_saved:
            _save(archive.directory / "model-input.json", {
                "transcript": self.transcript, "caller_audio_sha256": self.caller_sha,
                "messages": chat_ctx.to_dict(),
            })
            archive.model_input_saved = True
        before = len(self.http.records)
        has_tools = False
        async for chunk in self._observe_errors(Agent.default.llm_node(self, chat_ctx, tools, model_settings)):
            delta = getattr(chunk, "delta", None)
            if isinstance(chunk, str):
                text = chunk
            else:
                text = getattr(delta, "content", None)
            if text:
                archive.text.append(text)
                archive.event("model_text", text=text)
            requested = getattr(delta, "tool_calls", None) or []
            if requested and not has_tools:
                has_tools = True
                archive.batches += 1
                if archive.batches > 24:
                    archive.fatal = AgentResourceLimitError(limit=24, observed=archive.batches)
                    raise archive.fatal
            yield chunk
        self.http.validate_completed("llm", before)


def _tool(schema: dict[str, Any], archive: TurnArchive, call_tool: Any):
    name = schema["name"]

    async def execute(raw_arguments: dict[str, Any], context: RunContext) -> dict[str, Any]:
        if archive.fatal:
            raise archive.fatal
        archive.calls += 1
        try:
            if archive.calls > 64:
                raise AgentResourceLimitError(resource="tool_calls", limit=64, observed=archive.calls)
            # Async function deliberately contains no await: CRM and runner stay
            # on the initiating turn thread, in the observed actual call order.
            archive.event("tool_request", tool_call_id=context.function_call.call_id,
                          name=name, arguments=deepcopy(raw_arguments))
            result = json.loads(json.dumps(call_tool(name, raw_arguments), allow_nan=False))
            if not isinstance(result, dict):
                raise TypeError("CRM tool results must be JSON objects")
            archive.event("tool_result", tool_call_id=context.function_call.call_id,
                          name=name, arguments=deepcopy(raw_arguments), result=result)
            return result
        except BaseException as error:
            archive.fatal = error
            raise

    return function_tool(raw_schema={"name": name, "description": schema["description"],
                                    "parameters": deepcopy(schema["input_schema"])})(execute)


class LiveKitCascadeAgent:
    def __init__(self):
        self.project = os.environ.get("GEMINI_CASCADE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self.model = os.environ.get("GEMINI_CASCADE_MODEL", "gemini-3.8-flash")
        self.asr = os.environ.get("GEMINI_CASCADE_ASR_MODEL", "gemini-transcribe-1")
        self.tts = os.environ.get("GEMINI_CASCADE_TTS_MODEL", "gemini-3.8-flash-lite-tts")
        self.voice = os.environ.get("GEMINI_CASCADE_VOICE", "Kore")
        self.timeout = float(os.environ.get("GEMINI_CASCADE_TIMEOUT_SECONDS", "1260"))
        if not self.project or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
                                   for value in (self.project, self.model, self.asr, self.tts, self.voice)):
            raise ValueError("LiveKit Gemini requires plain project/model/voice identifiers")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Gemini timeout must be positive and finite")
        self._history = llm.ChatContext.empty()
        self._thought_signatures: dict[str, bytes] = {}
        self._tools_json: str | None = None
        self._last_public_json: str | None = None
        self._turn = 0
        self._closed = False

    def close(self):
        self._closed = True

    def __call__(self, context, call_tool):
        if self._closed:
            raise RuntimeError("LiveKit case is closed; cannot retry a failed turn in place")
        if context["input_mode"] != "audio":
            raise ValueError("LiveKit cascade requires actual caller WAV")
        mark_input_end("complete_wav_handoff", "complete_wav")
        directory = Path(context["output_dir"]) / f"livekit-{self._turn:03d}"
        self._turn += 1
        directory.mkdir(parents=True, exist_ok=False)
        archive = TurnArchive(directory)
        status = {"status": "error"}
        try:
            result = asyncio.run(self._respond(context, call_tool, archive))
            status["status"] = "completed"
            return result
        except BaseException as error:
            self._closed = True
            # Classify after _respond's finally has closed and finalized every
            # raw HTTP archive. No second provider request is made here.
            original_runtime = next((item for item in _error_chain(error)
                                     if isinstance(item, AgentRuntimeError)), None)
            transport = None if original_runtime is not None else _transport_failure(error, archive.provider_records)
            failure = original_runtime or transport or error
            status["error_type"] = type(failure).__name__
            failed_http = _provider_failures(archive.provider_records)
            if failed_http:
                status["provider_failures"] = failed_http
            if isinstance(failure, AgentRuntimeError):
                status["runtime_outcome"] = failure.to_dict()
            if failure is not error:
                raise failure from None
            raise
        finally:
            archive.finish(status)

    async def _respond(self, context, call_tool, archive):
        directory = archive.directory
        original = Path(context["audio_path"]).read_bytes()
        (directory / "input.original.wav").write_bytes(original)
        pcm_wav_duration(original)
        caller_sha = hashlib.sha256(original).hexdigest()
        with wave.open(byte_io.BytesIO(original), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getcomptype()) != (1, 2, "NONE"):
                raise ValueError("Gemini STT requires mono uncompressed PCM16")
            frame = rtc.AudioFrame(stream.readframes(stream.getnframes()), stream.getframerate(),
                                   1, stream.getnframes())
        http = ProviderHTTPArchive(directory / "http")
        archive.provider_records = http.records
        providers = []
        session = None
        conn = APIConnectOptions(max_retry=0, timeout=self.timeout)
        try:
            stt = GeminiSTT(model=self.asr, vertexai=True, project=self.project, location="us",
                            language="en-US", mode="verbatim", sample_rate=frame.sample_rate,
                            http_options=http.options("asr", self.timeout, api_version="v1beta1"))
            providers.append(stt)
            event = await stt.recognize(frame, conn_options=conn)
            transcript = event.alternatives[0].text if event.alternatives else ""
            if not transcript.strip():
                raise RuntimeError("LiveKit Gemini STT returned no transcript")
            _save(directory / "input-transcript.json", {
                "text": transcript, "model": self.asr, "caller_audio_sha256": caller_sha,
                "source": "livekit_stt_final", "speech_event": repr(event),
            })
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
            model_kwargs = {"max_output_tokens": 65536} if self.model == "gemini-4-carbon" else {}
            model = google.LLM(model=self.model, vertexai=True, project=self.project, location="global",
                               http_options=http.options("llm", self.timeout,
                                                        api_version="v1beta1" if model_kwargs else "v1"),
                               **model_kwargs)
            model._thought_signatures.update(self._thought_signatures)
            providers.append(model)
            speech = ObservedGeminiTTS(archive=archive, model=self.tts, voice_name=self.voice,
                                      vertexai=True, project=self.project, location="global", instructions=None)
            # Official TTS lacks HttpOptions injection. Replace only its SDK
            # client to archive the unchanged requests and disable SDK retries.
            original_client = speech._client
            speech._client = genai.Client(vertexai=True, project=self.project, location="global",
                                          http_options=http.options("tts", self.timeout))
            await original_client.aio.aclose()
            original_client.close()
            providers.append(speech)
            agent = ObservedAgent(archive=archive, http=http, transcript=transcript, caller_sha=caller_sha,
                                  instructions=BASE_INSTRUCTIONS, chat_ctx=self._history,
                                  tools=[_tool(schema, archive, call_tool) for schema in schemas])
            session = AgentSession(llm=model, tts=speech, vad=None,
                                   max_tool_steps=25,  # Guard rejects batch 25 before dispatch.
                                   tts_text_transforms=None, expressive=False, user_away_timeout=None,
                                   conn_options=SessionConnectOptions(stt_conn_options=conn,
                                       llm_conn_options=conn, tts_conn_options=conn,
                                       max_unrecoverable_errors=1))
            # AgentSession can report a provider failure through an event while
            # finishing the speech handle. Keep its typed cause instead of
            # subsequently replacing it with an empty-output integration error.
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
            http.validate_completed("tts", 0)
            text = "".join(archive.text)
            if not text.strip() or not archive.pcm:
                raise RuntimeError("LiveKit completed without spoken model text and PCM")
            self._history = agent.chat_ctx.copy()
            self._thought_signatures = deepcopy(model._thought_signatures)
            _save(directory / "history.json", self._history.to_dict())
            _save(directory / "requests.json", http.records)
            return {"text": text, "audio_path": str(directory / "response.wav"), "metadata": {
                "provider": "google_vertex", "transport": "livekit_cascade",
                "evidence_protocol": "livekit_cascade_stream_v1", "streamed_audio": True,
                "model": self.model, "asr": self.asr, "tts": self.tts, "voice": self.voice,
                "transcript": transcript, "response_text_source": "model_output_text",
                "thinking_config": "provider_default", "tool_batch_limit": 24, "tool_call_limit": 64,
                "audio_delivery": "livekit_sentence_and_pcm_stream",
                "asr_transport": "official_livekit_gemini_interactions_api",
                "livekit_version": importlib.metadata.version("livekit-agents"),
            }}
        finally:
            if session is not None:
                await session.aclose()
            for provider in reversed(providers):
                await provider.aclose()
            await http.aclose()
            if not (directory / "requests.json").exists():
                _save(directory / "requests.json", http.records)


def create_agent():
    return LiveKitCascadeAgent()
