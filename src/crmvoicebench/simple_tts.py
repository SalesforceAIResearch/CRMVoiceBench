"""ElevenLabs speech for the benchmark's simulated caller.

This adapter does not configure the agent under test. It uses the REST API so
the core benchmark needs no provider SDK. Credentials are supplied by the
process, never loaded from a repository file or included in saved evidence.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import uuid
import wave
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from crmvoicebench.simple_audio import pcm_wav_duration


def _write(path: Path, raw: bytes) -> None:
    """Replace with a fresh inode; temporary data stays beside its destination."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(raw)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ElevenLabsTTS:
    """Generate one caller utterance and retain its audio and request evidence."""

    def __init__(
        self,
        api_key: str,
        *,
        voice_id: str = "JBFqnCBsd6RMkjVDRZzb",
        model: str = "eleven_flash_v2_5",
        base_url: str = "https://api.elevenlabs.io/v1",
        language: str = "en",
        seed: int = 0,
        timeout: float = 120,
    ) -> None:
        if not api_key or not voice_id or not model:
            raise ValueError("ElevenLabs API key, voice ID and model are required")
        parsed = urlsplit(base_url)
        if (
            parsed.scheme != "https"
            and not (
                parsed.scheme == "http"
                and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
            )
        ) or (
            not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("ElevenLabs base URL must use HTTPS (or local HTTP)")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("ElevenLabs seed must be an integer from 0 to 4294967295")
        if timeout <= 0:
            raise ValueError("ElevenLabs timeout must be positive")
        self._key = api_key
        self.voice_id = voice_id
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.language = language
        self.seed = seed
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> ElevenLabsTTS:
        """Use caller-only settings; never borrow the tested agent's settings."""
        return cls(
            os.environ.get("ELEVENLABS_API_KEY", ""),
            voice_id=os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb"),
            model=os.environ.get("ELEVENLABS_MODEL", "eleven_flash_v2_5"),
            base_url=os.environ.get("ELEVENLABS_BASE_URL", "https://api.elevenlabs.io/v1"),
            language=os.environ.get("ELEVENLABS_LANGUAGE", "en"),
            seed=int(os.environ.get("ELEVENLABS_SEED", "0")),
        )

    def synthesize(self, text: str, output: Path) -> dict[str, Any]:
        """Return ``audio_path`` and metadata after saving a mono PCM16 WAV.

        Raw 24 kHz PCM is retained beside the WAV. The JSON sidecar contains the
        exact request body and selected accounting headers, with no credentials.
        Existing artifacts are refused before making a potentially paid request.
        There are no automatic retries or substitutions of model/voice.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("caller speech text must be nonempty")
        output = Path(output).resolve()
        if output.suffix.lower() != ".wav":
            raise ValueError("caller speech output must have a .wav suffix")
        provider = output.with_suffix(".provider.pcm")
        sidecar = output.with_suffix(".tts.json")
        if any(path.exists() for path in (output, provider, sidecar)):
            raise FileExistsError("caller speech artifacts already exist")
        output.parent.mkdir(parents=True, exist_ok=True)
        body: dict[str, Any] = {
            "text": text,
            "model_id": self.model,
            "seed": self.seed,
            # Flash otherwise disables normalization, risking unclear CRM dates,
            # phone numbers and amounts. Record this choice with every request.
            "apply_text_normalization": "on",
        }
        if self.language:
            body["language_code"] = self.language
        endpoint = (
            self.base_url
            + "/text-to-speech/"
            + quote(self.voice_id, safe="")
            + "?output_format=pcm_24000"
        )
        metadata: dict[str, Any] = {
            "provider": "elevenlabs",
            "model": self.model,
            "voice_id": self.voice_id,
            "output_format": "pcm_24000",
            "endpoint": endpoint,
            "request": body,
            "text_characters": len(text),
            "status": "requested",
        }

        def save() -> None:
            _write(sidecar, (json.dumps(metadata, indent=2, ensure_ascii=False) + "\n").encode())

        save()
        started = time.monotonic()
        request = Request(
            endpoint,
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers={
                "xi-api-key": self._key,
                "Content-Type": "application/json",
                "Accept": "audio/pcm",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                metadata["http_status"] = response.status
                for name in ("request-id", "character-cost"):
                    if response.headers.get(name) is not None:
                        metadata[name.replace("-", "_")] = response.headers[name]
                content_type = response.headers.get("Content-Type", "")
            _write(provider, raw)
            if (
                not raw
                or len(raw) % 2
                or raw.startswith((b"RIFF", b"ID3"))
                or content_type.lower().startswith(("application/json", "text/"))
            ):
                raise ValueError("ElevenLabs returned invalid PCM16 audio")
            stream = io.BytesIO()
            with wave.open(stream, "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(24000)
                audio.writeframes(raw)
            wav = stream.getvalue()
            metadata.update(
                status="completed",
                duration_seconds=pcm_wav_duration(wav),
                audio_sha256=hashlib.sha256(wav).hexdigest(),
                provider_audio_sha256=hashlib.sha256(raw).hexdigest(),
            )
            _write(output, wav)
        except HTTPError as error:
            metadata.update(status="error", error="http_error", http_status=error.code)
            raise RuntimeError(f"ElevenLabs TTS returned HTTP {error.code}") from None
        except (URLError, OSError, TimeoutError):
            metadata.update(status="error", error="transport_error")
            raise RuntimeError("ElevenLabs TTS transport failed") from None
        except ValueError:
            metadata.update(status="error", error="invalid_audio")
            raise
        finally:
            metadata["elapsed_seconds"] = time.monotonic() - started
            save()
        return {"audio_path": str(output), "metadata": metadata}


def create_tts() -> ElevenLabsTTS:
    """Factory for the caller TTS plugin entry point."""
    return ElevenLabsTTS.from_env()
