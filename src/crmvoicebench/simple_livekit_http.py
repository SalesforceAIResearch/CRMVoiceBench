"""Archive Google SDK HTTP traffic without implementing model orchestration.

Only provider request bodies and response bytes are persisted. HTTP headers and
URL query strings are deliberately excluded because they can contain credentials.
Response timings describe bytes observed by this client, not server inference.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit, urlunsplit

import httpx
from google.genai import types


def _save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _safe_endpoint(url: httpx.URL) -> str:
    parsed = urlsplit(str(url))
    host = parsed.hostname or ""
    if parsed.port is not None:
        host += ":" + str(parsed.port)
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))


def _socket_options() -> list[tuple[int, int, int]]:
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 30), ("TCP_KEEPCNT", 5)):
        if hasattr(socket, name):
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))
    return options


def _parsed_response(raw: bytes, sse: bool) -> tuple[Any, list[dict[str, Any]], int, int]:
    if not sse:
        try:
            parsed = json.loads(raw)
        except (ValueError, UnicodeError):
            return None, [], len(raw), 1
        return parsed, [parsed] if isinstance(parsed, dict) else [], 0, 0
    # Keep the original bytes separately. Only complete SSE frames are parsed.
    frames = re.split(rb"\r?\n\r?\n", raw)
    tail = frames.pop()
    events = []
    invalid_frames = 0
    for frame in frames:
        data = b"\n".join(line[5:].lstrip(b" ") for line in frame.splitlines() if line.startswith(b"data:"))
        if not data or data == b"[DONE]":
            continue
        try:
            event = json.loads(data)
        except (ValueError, UnicodeError):
            invalid_frames += 1
            continue
        if isinstance(event, dict):
            events.append(event)
        else:
            invalid_frames += 1
    return events, events, len(tail.strip()), invalid_frames


class _ResponseStream(httpx.AsyncByteStream):
    def __init__(self, response: httpx.Response, directory: Path,
                 record: dict[str, Any], started: float) -> None:
        self._stream = response.stream
        self._directory = directory
        self._record = record
        self._started = started
        self._file = (directory / "response.body").open("xb")
        self._ledger = (directory / "response-chunks.jsonl").open("x")
        self._hash = hashlib.sha256()
        self._finished = False
        self._closed = False
        self._sse = "text/event-stream" in response.headers.get("content-type", "").lower()
        self._encoding = response.headers.get("content-encoding", "")

    def _finish(self, complete: bool, error: BaseException | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        self._file.close()
        self._ledger.close()
        record = self._record
        record["elapsed_seconds"] = time.monotonic() - self._started
        record["response_body_capture"] = "complete" if complete else "partial"
        record["response_body_sha256"] = self._hash.hexdigest()
        record["status"] = "responded" if complete and 200 <= record["http_status"] < 300 else "error"
        if error is not None:
            # Provider exception messages can quote headers, URLs or request bodies.
            record["error_type"] = type(error).__name__
        elif not complete:
            record["error_type"] = "ResponseClosedBeforeEOF"
        raw = (self._directory / "response.body").read_bytes()
        # The transport sees encoded bytes; HTTPX decodes them for the SDK after
        # this wrapper. Decode a separate copy for metadata, preserving raw bytes.
        record["response_format"] = "sse" if self._sse else "json"
        record["response_content_encoding"] = self._encoding
        try:
            decoded = httpx.Response(200, headers={"content-encoding": self._encoding}, content=raw).content
        except (httpx.DecodingError, ValueError) as parse_error:
            decoded = b""
            record["response_parse_error_type"] = type(parse_error).__name__
        parsed, objects, tail, invalid_frames = _parsed_response(decoded, self._sse)
        record["unparsed_tail_bytes"] = tail
        record["invalid_response_frames"] = invalid_frames
        if parsed is not None:
            _save(self._directory / ("response.events.json" if self._sse else "response.json"), parsed)
        models: list[str] = []
        reasons: list[str] = []
        for obj in objects:
            model = obj.get("modelVersion", obj.get("model"))
            if isinstance(model, str) and model not in models:
                models.append(model)
            if isinstance(obj.get("usageMetadata", obj.get("usage")), dict):
                record["usage"] = obj.get("usageMetadata", obj.get("usage"))
                record["usage_semantics"] = "last_usage_object_in_this_http_response"
            response_id = obj.get("responseId", obj.get("id"))
            if isinstance(response_id, str):
                record["response_id"] = response_id
            if isinstance(obj.get("status"), str):
                record["interaction_status"] = obj["status"]
            candidates = obj.get("candidates")
            for candidate in candidates if isinstance(candidates, list) else []:
                if not isinstance(candidate, dict):
                    continue
                reason = candidate.get("finishReason", candidate.get("finish_reason"))
                if isinstance(reason, str):
                    reasons.append(reason)
                if candidate.get("continuationToken", candidate.get("continuation_token")):
                    record["continuation_checkpoint_present"] = True
        record["response_models"] = models
        if models:
            record["response_model"] = models[-1]
        record["finish_reasons"] = reasons
        _save(self._directory / "metadata.json", record)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._stream:
                received = time.monotonic() - self._started
                if not chunk:
                    continue
                self._record.setdefault("first_response_chunk_seconds", received)
                self._file.write(chunk)
                self._file.flush()
                self._hash.update(chunk)
                row = {"index": self._record["response_chunks"], "offset_seconds": received,
                       "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()}
                self._ledger.write(json.dumps(row, allow_nan=False) + "\n")
                self._ledger.flush()
                self._record["response_chunks"] += 1
                self._record["response_body_bytes"] += len(chunk)
                yield chunk
        except BaseException as error:
            self._finish(False, error)
            raise
        else:
            self._finish(True)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._stream.aclose()
        except BaseException as error:
            self._finish(False, error)
            raise
        finally:
            self._finish(False)


class _ArchiveTransport(httpx.AsyncBaseTransport):
    def __init__(self, archive: ProviderHTTPArchive, component: str) -> None:
        self._archive = archive
        self._component = component
        self._inner = httpx.AsyncHTTPTransport(retries=0, socket_options=_socket_options())

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        # Authentication is not inference evidence, and its body can hold secrets.
        if request.url.host in {"oauth2.googleapis.com", "accounts.google.com", "sts.googleapis.com",
                                "iamcredentials.googleapis.com"}:
            return await self._inner.handle_async_request(request)
        if not request.url.host.endswith(".googleapis.com"):
            raise ValueError("Provider archive accepts only Google API endpoints")
        started = time.monotonic()
        index = len(self._archive.records)
        directory = self._archive.directory / f"{index:03d}-{self._component}"
        directory.mkdir(exist_ok=False)
        record: dict[str, Any] = {
            "component": self._component, "method": request.method,
            "request_kind": "inference" if request.method == "POST" else "metadata",
            "endpoint": _safe_endpoint(request.url), "query_parameters_omitted": bool(request.url.query),
            "http_attempts": 1, "artifacts": directory.name, "status": "pending",
            "timing_semantics": "transport_entry_to_body_eof; chunk_times_are_client_receipt",
            "response_body_capture": "not_started", "response_body_bytes": 0, "response_chunks": 0,
        }
        self._archive.records.append(record)
        _save(directory / "metadata.json", record)
        try:
            body = await request.aread()
            (directory / "request.body").write_bytes(body)
            record.update(request_body_bytes=len(body), request_body_sha256=hashlib.sha256(body).hexdigest())
            try:
                data = json.loads(body)
            except (ValueError, UnicodeError):
                data = None
            if data is not None:
                (directory / "request.json").write_bytes(body)
            if isinstance(data, dict) and isinstance(data.get("model"), str):
                record["requested_model"] = data["model"]
            elif "/models/" in request.url.path:
                record["requested_model"] = request.url.path.rsplit("/models/", 1)[1].split(":", 1)[0]
            opening = time.monotonic()
            response = await self._inner.handle_async_request(request)
            record["open_until_headers_seconds"] = time.monotonic() - opening
            record["headers_seconds"] = time.monotonic() - started
            record["http_status"] = response.status_code
            record["status"] = "streaming"
            _save(directory / "metadata.json", record)
            return httpx.Response(response.status_code, headers=response.headers,
                                  stream=_ResponseStream(response, directory, record, started),
                                  extensions=response.extensions, request=request)
        except BaseException as error:
            record.update(status="error", error_type=type(error).__name__,
                          elapsed_seconds=time.monotonic() - started)
            _save(directory / "metadata.json", record)
            raise

    async def aclose(self) -> None:
        await self._inner.aclose()


class ProviderHTTPArchive:
    """Per-turn archive with one dedicated non-retrying HTTP client per component."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self._clients: list[httpx.AsyncClient] = []
        self._closed = False

    def options(self, component: str, timeout: float, api_version: str = "v1") -> types.HttpOptions:
        """Return Google SDK options; timeout is seconds, SDK conversion is milliseconds."""
        if self._closed:
            raise RuntimeError("Provider archive is closed")
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", component):
            raise ValueError("Invalid provider component name")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Provider timeout must be finite and positive")
        transport = _ArchiveTransport(self, component)
        client = httpx.AsyncClient(transport=transport, timeout=timeout,
                                   follow_redirects=False, trust_env=False)
        self._clients.append(client)
        # Passing this actual client also disables the SDK's optional aiohttp path.
        return types.HttpOptions(timeout=int(timeout * 1000), api_version=api_version,
                                 retry_options=types.HttpRetryOptions(attempts=1),
                                 httpx_async_client=client)

    async def __aenter__(self) -> Self:
        return self

    def validate_completed(self, component: str, since_index: int = 0) -> None:
        """Reject incomplete inference before the framework dispatches tools.

        A provider can close an HTTP/SSE stream cleanly without completing a
        generation. Continuation hops require a checkpoint and a later STOP;
        transport EOF or partial tool arguments alone are not completion.
        Metadata/prewarm GET requests are excluded from this inference check.
        """
        if not isinstance(since_index, int) or not 0 <= since_index <= len(self.records):
            raise ValueError("Invalid provider archive starting index")
        records = [(index, record) for index, record in enumerate(self.records)
                   if index >= since_index and record["component"] == component
                   and record["request_kind"] == "inference"]
        if not records:
            raise RuntimeError(f"Provider {component} has no completed inference requests")
        for position, (index, record) in enumerate(records):
            problem = None
            if record.get("status") != "responded" or record.get("response_body_capture") != "complete":
                problem = "incomplete response capture"
            elif record.get("response_parse_error_type") or record.get("invalid_response_frames"):
                problem = "invalid provider response encoding"
            elif record.get("unparsed_tail_bytes"):
                problem = "incomplete provider response frame"
            elif component in {"llm", "tts"}:
                reasons = record.get("finish_reasons", [])
                reason = reasons[-1] if reasons else None
                continuing = (component == "llm" and reason in {"CONTINUATION", "MAX_TOKENS"}
                              and record.get("continuation_checkpoint_present")
                              and position + 1 < len(records))
                if reason != "STOP" and not continuing:
                    problem = "generation has no complete STOP finish"
            elif record.get("interaction_status") not in {None, "completed"}:
                problem = "interaction did not complete"
            if problem is not None:
                raise RuntimeError(f"Provider {component} request {index}: {problem}")

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            for client in self._clients:
                await client.aclose()
        finally:
            _save(self.directory / "requests.json", self.records)
