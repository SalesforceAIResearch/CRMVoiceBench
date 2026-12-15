"""Authored Scribe transport fixtures for offline semantics tests, never audio gold."""

import json

PROTOCOL = "elevenlabs_speech_to_text"
MODEL = "scribe_v3"
BASE = "https://authored-asr.invalid/v1"


def configure_asr(judge):
    judge.asr_protocol = PROTOCOL
    judge.asr = MODEL
    judge.asr_base = BASE
    judge.asr_endpoint = BASE + "/speech-to-text"


def write_asr_fixture(judge, path, record, text, *, failure=None):
    """Save an authored four-part request and text response without any network."""
    boundary = "authored-elevenlabs-fixture"
    body = b""
    for name, value in (("model_id", judge.asr), ("diarize", "false"),
                        ("tag_audio_events", "false")):
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
                 f'\r\n\r\n{value}\r\n').encode()
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
             'filename="recording.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body += path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    metadata = {"protocol": PROTOCOL, "method": "POST", "url": judge.asr_endpoint,
                "content_type": "multipart/form-data; boundary=" + boundary,
                "http_status": None if failure else 200, "HTTP_attempts": 1, "retries": 0}
    record.parent.mkdir(parents=True, exist_ok=True)
    record.with_suffix(".request.bin").write_bytes(body)
    record.with_suffix(".request.json").write_text(json.dumps(metadata))
    if failure is not None:
        raise failure
    record.with_suffix(".response.bin").write_bytes(json.dumps({"text": text}).encode())
    if not text.strip():
        raise ValueError("Authored empty transcription failure")
    return text
