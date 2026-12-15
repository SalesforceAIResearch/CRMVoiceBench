"""The shared caller/response WAV contract for execution and evaluation."""

from __future__ import annotations

import io
import wave


def pcm_wav_duration(raw: bytes) -> float:
    """Validate complete, nonempty integer PCM WAV and return its duration.

    Support 8/16/24/32-bit mono or stereo PCM at 8–96 kHz. Provider-specific
    ASR failures remain evaluation evidence failures, not format validation.
    Streaming WAV size placeholders must be finalized by the producer.
    """
    try:
        if (
            raw[:4] != b"RIFF"
            or raw[8:12] != b"WAVE"
            or int.from_bytes(raw[4:8], "little") != len(raw) - 8
        ):
            raise ValueError("invalid WAV container size")
        with wave.open(io.BytesIO(raw), "rb") as audio:
            frames = audio.getnframes()
            frame_size = audio.getnchannels() * audio.getsampwidth()
            if (
                audio.getcomptype() != "NONE"
                or audio.getsampwidth() not in {1, 2, 3, 4}
                or audio.getnchannels() not in {1, 2}
                or not 8000 <= audio.getframerate() <= 96000
                or not frames
                or len(audio.readframes(frames + 1)) != frames * frame_size
            ):
                raise ValueError("invalid PCM WAV frames or format")
            return frames / audio.getframerate()
    except (EOFError, OSError, ValueError, wave.Error) as error:
        raise ValueError(
            "expected a complete nonempty 8/16/24/32-bit PCM WAV"
        ) from error
