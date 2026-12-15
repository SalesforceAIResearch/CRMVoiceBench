"""Observe input-end to first audio without changing an agent's inputs.

This records client availability, not acoustic speech onset or speaker playback.
Complete-WAV adapters and paced/burst WebSocket inputs retain distinct modes.
"""

from __future__ import annotations

import hashlib
import json
import time
from contextvars import ContextVar, Token
from typing import Any, Self, TextIO

_ACTIVE: ContextVar[ResponseTiming | None] = ContextVar("response_timing", default=None)


class ResponseTiming:
    def __init__(self) -> None:
        self.origin = time.monotonic()
        self.input_end: float | None = None
        self.first_audio: float | None = None
        self.first_pcm: float | None = None
        self.first_audio_definition: str | None = None
        self._pcm_tail = b""
        self._server_event_count = 0
        self.input_end_event: str | None = None
        self.delivery_mode: str | None = None
        self.completed = False
        self._token: Token | None = None

    def __enter__(self) -> Self:
        self._token = _ACTIVE.set(self)
        return self

    def __exit__(self, *_args: object) -> None:
        assert self._token is not None
        _ACTIVE.reset(self._token)

    def snapshot(self) -> dict[str, Any]:
        observed = self.input_end is not None and self.first_audio is not None
        return {
            "protocol": "input_end_to_first_nonzero_audio_v2",
            "clock": "monotonic",
            "first_audio_definition": self.first_audio_definition,
            "server_event_receipt_count": self._server_event_count,
            "input_end_event": self.input_end_event,
            "input_delivery_mode": self.delivery_mode,
            "input_end_offset_seconds": (
                self.input_end - self.origin if self.input_end is not None else None
            ),
            "first_audio_offset_seconds": (
                self.first_audio - self.origin if self.first_audio is not None else None
            ),
            "first_pcm_offset_seconds": (
                self.first_pcm - self.origin if self.first_pcm is not None else None
            ),
            "input_end_to_first_audio_seconds": (
                self.first_audio - self.input_end
                if self.first_audio is not None and self.input_end is not None else None
            ),
            "status": "observed" if observed else (
                "no_audio_observed" if self.input_end is not None else "not_recorded"
            ),
            "turn_completed": self.completed,
        }


def mark_input_end(event: str, delivery_mode: str) -> None:
    timing = _ACTIVE.get()
    if timing is not None and timing.input_end is None:
        timing.input_end = time.monotonic()
        timing.input_end_event = event
        timing.delivery_mode = delivery_mode


def mark_first_audio(*, received_at: float | None = None) -> None:
    timing = _ACTIVE.get()
    if timing is not None and timing.input_end is not None and timing.first_audio is None:
        timing.first_audio = time.monotonic() if received_at is None else received_at
        timing.first_audio_definition = "complete_validated_tts_wav"


def record_audio_chunk(chunk: bytes, *, received_at: float | None = None) -> None:
    """Ignore digital-silence placeholders, preserving aligned PCM16 samples.

    The boundary is receipt of a chunk completing a nonzero sample. This is
    deliberately not speech detection, an audibility threshold, or playback.
    """
    timing = _ACTIVE.get()
    if timing is None or timing.input_end is None:
        return
    stamp = time.monotonic() if received_at is None else received_at
    data = timing._pcm_tail + chunk
    complete = len(data) - len(data) % 2
    timing._pcm_tail = data[complete:]
    if complete and timing.first_pcm is None:
        timing.first_pcm = stamp
    if timing.first_audio is None and any(data[:complete]):
        timing.first_audio = stamp
        timing.first_audio_definition = "first_received_chunk_with_complete_nonzero_pcm16_sample"


def archive_server_event(
    log: TextIO, event: Any, *, received_at: float,
    receipts: TextIO | None = None,
) -> None:
    """Bind each unchanged archived event to its socket receive time.

    Providers may redact credentials before calling this function. Hash the
    archived line, not secret-bearing input, and keep receipt metadata separate.
    """
    line = json.dumps(event, allow_nan=False)
    log.write(line + "\n")
    log.flush()
    timing = _ACTIVE.get()
    if timing is not None and receipts is not None:
        receipt = {
            "server_event_index": timing._server_event_count,
            "receive_offset_seconds": received_at - timing.origin,
            "archived_event_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest(),
        }
        receipts.write(json.dumps(receipt, allow_nan=False) + "\n")
        receipts.flush()
        timing._server_event_count += 1
