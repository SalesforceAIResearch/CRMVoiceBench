"""Offline ASR transport/archive checks, with no claim about real speech accuracy."""

import io
import json
import socket
import wave
from email import policy
from email.parser import BytesParser
from http.client import IncompleteRead
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest

from crmvoicebench import simple_elevenlabs_asr as eleven
from crmvoicebench.simple_audio_review import AudioObservation, AudioObservationFailure


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Live networking is forbidden in these mechanical tests")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def observer():
    return eleven.ElevenLabsASR(api_key="synthetic-secret", timeout=19.5)


def wav():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x01\x00" * 2400)
    return stream.getvalue()


class Response:
    def __init__(self, raw, status=200, read_failure=None):
        self.raw, self.status, self.read_failure = raw, status, read_failure

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        if self.read_failure is not None:
            raise self.read_failure
        return self.raw


def transport(monkeypatch, *, raw=b'{"text":"Original words"}', status=200,
              failure=None, read_failure=None, before_call=None):
    calls, handlers = [], []

    def opened(request, *, timeout):
        calls.append((request, timeout))
        if before_call is not None:
            before_call(request)
        if failure is not None:
            raise failure
        return Response(raw, status, read_failure)

    def opener(*items):
        handlers.extend(items)
        return SimpleNamespace(open=opened)

    monkeypatch.setattr(eleven, "build_opener", opener)
    return calls, handlers


def fields(raw, content_type):
    header = ("Content-Type: " + content_type + "\r\nMIME-Version: 1.0\r\n\r\n").encode()
    parsed = BytesParser(policy=policy.default).parsebytes(header + raw)
    assert not parsed.defects
    return {part.get_param("name", header="Content-Disposition"): part.get_payload(decode=True)
            for part in parsed.iter_parts()}


def test_best_recorded_model_and_only_unseeded_wav_fields(monkeypatch, observer):
    text = "  F C, one zero four.\n"
    raw = json.dumps({"text": text, "audio_duration_secs": 12.3,
                      "words": [{"text": "F", "start": 0.2, "end": 0.4}],
                      "usage": {"type": "duration", "seconds": 12.3}}).encode()
    calls, handlers = transport(monkeypatch, raw=raw)
    result = observer.observe(wav(), "PRIVATE CANDIDATE AND CRM CONTEXT")
    assert len(calls) == 1
    request, timeout = calls[0]
    assert timeout == 19.5
    assert observer.model == eleven.MODEL == "scribe_v3"
    assert observer.base_url == "https://api.elevenlabs.io/v1"
    assert observer.url == observer.endpoint == "https://api.elevenlabs.io/v1/speech-to-text"
    assert observer.protocol == "elevenlabs_speech_to_text"
    assert request.get_header("Xi-api-key") == "synthetic-secret"
    assert request.get_header("Authorization") is None
    assert result.request == request.data
    assert fields(result.request, result.request_metadata["content_type"]) == {
        "model_id": b"scribe_v3", "diarize": b"false", "tag_audio_events": b"false", "file": wav(),
    }
    assert result.response == raw
    assert result.observation == {"transcript": text}
    assert b"PRIVATE CANDIDATE" not in result.request
    assert result.request_metadata == {
        "protocol": "elevenlabs_speech_to_text", "method": "POST", "url": observer.url,
        "content_type": request.get_header("Content-type"), "http_status": 200,
        "HTTP_attempts": 1, "retries": 0,
    }
    assert "synthetic-secret" not in json.dumps(result.request_metadata)
    assert "synthetic-secret" not in repr(observer)
    assert isinstance(handlers[0], eleven._NoRedirect)
    assert handlers[0].redirect_request(None, None, 302, "redirect", {}, "https://elsewhere.test") is None


@pytest.mark.parametrize("failure,status,raw", [
    (URLError(TimeoutError("provider secret must not appear")), None, None),
    (TimeoutError("provider secret must not appear"), None, None),
    (ConnectionResetError("provider secret must not appear"), None, None),
    (HTTPError("https://example.test", 429, "provider secret must not appear", {},
               io.BytesIO(b'{"detail":"rate limited"}')), 429, b'{"detail":"rate limited"}'),
    (HTTPError("https://example.test", 307, "provider secret must not appear",
               {"Location": "https://other.test"}, io.BytesIO(b"redirect")), 307, b"redirect"),
])
def test_one_attempt_errors_keep_raw_without_credentials(monkeypatch, observer, failure, status, raw):
    calls, _ = transport(monkeypatch, failure=failure)
    with pytest.raises(AudioObservationFailure) as captured:
        observer.observe(wav(), "ignored")
    saved = captured.value
    assert len(calls) == 1
    assert saved.request == calls[0][0].data
    assert saved.response == raw
    assert saved.request_metadata["http_status"] == status
    assert saved.request_metadata["HTTP_attempts"] == 1
    assert saved.request_metadata["retries"] == 0
    assert str(saved) == "audio_observer_request_failed"


@pytest.mark.parametrize("raw,status", [
    (b"not JSON", 200), (b"[]", 200), (b"{}", 200), (b'{"text":""}', 200),
    (b'{"text":"  "}', 200), (b'{"text":1}', 200), (b'{"text":"x","error":"bad"}', 200),
    (b'{"text":"x","detail":"bad"}', 200), (b'{"text":"x","model_id":"scribe_v2"}', 200),
    (b'{"text":"x","model":"other"}', 200), (b'{"text":"a","text":"b"}', 200),
    (b'{"text":"x","usage":NaN}', 200), (b'\xff', 200), (b'{"text":"x"}', 202),
])
def test_invalid_response_never_retries(monkeypatch, observer, raw, status):
    calls, _ = transport(monkeypatch, raw=raw, status=status)
    with pytest.raises(AudioObservationFailure) as captured:
        observer.observe(wav(), "ignored")
    assert len(calls) == 1
    assert captured.value.response == raw
    assert captured.value.request_metadata["http_status"] == status


def test_truncated_response_keeps_partial_bytes(monkeypatch, observer):
    calls, _ = transport(monkeypatch, read_failure=IncompleteRead(b'{"text":', 123))
    with pytest.raises(AudioObservationFailure) as captured:
        observer.observe(wav(), "ignored")
    assert len(calls) == 1
    assert captured.value.response == b'{"text":'
    assert captured.value.request_metadata["http_status"] == 200


def test_transcribe_records_request_before_http_and_keeps_duration_and_usage(monkeypatch, observer, tmp_path):
    audio, record = tmp_path / "original.wav", tmp_path / "evaluation" / "asr-0000"
    audio.write_bytes(wav())
    raw = b'{"text":" Exact text. ","audio_duration_secs":0.1,"usage":{"seconds":0.1}}'

    def before(request):
        assert record.with_suffix(".transport").is_dir()
        assert record.with_suffix(".request.bin").read_bytes() == request.data
        metadata = json.loads(record.with_suffix(".request.json").read_bytes())
        assert metadata["http_status"] is None
        assert metadata["HTTP_attempts"] == 1
        assert not record.with_suffix(".response.bin").exists()

    calls, _ = transport(monkeypatch, raw=raw, before_call=before)
    assert observer.transcribe(audio, record) == " Exact text. "
    assert len(calls) == 1
    assert record.with_suffix(".response.bin").read_bytes() == raw
    metadata = json.loads(record.with_suffix(".request.json").read_bytes())
    assert metadata["http_status"] == 200
    assert set(metadata) == {"protocol", "method", "url", "content_type", "http_status", "HTTP_attempts", "retries"}
    assert "synthetic-secret" not in json.dumps(metadata)
    assert not record.with_suffix(".transcript.json").exists()
    with pytest.raises(FileExistsError):
        observer.transcribe(audio, record)
    assert len(calls) == 1


@pytest.mark.parametrize("has_body", [False, True])
def test_transcribe_failed_record_is_not_reused(monkeypatch, observer, tmp_path, has_body):
    audio, record = tmp_path / "original.wav", tmp_path / "asr-0000"
    audio.write_bytes(wav())
    kwargs = ({"raw": b'{"detail":"rejected"}', "status": 400} if has_body else
              {"failure": TimeoutError("private provider message")})
    calls, _ = transport(monkeypatch, **kwargs)
    with pytest.raises(AudioObservationFailure):
        observer.transcribe(audio, record)
    assert len(calls) == 1
    assert record.with_suffix(".response.bin").exists() == has_body
    error = json.loads(record.with_suffix(".error.json").read_bytes())
    assert error == {"error": "elevenlabs_asr_request_failed"}
    with pytest.raises(FileExistsError):
        observer.transcribe(audio, record)
    assert len(calls) == 1


def test_configuration_reads_asr_environment_only(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "synthetic-secret")
    monkeypatch.setenv("ELEVENLABS_MODEL", "eleven_flash_v2_5")
    monkeypatch.setenv("OPENAI_JUDGE_ASR_MODEL", "must-not-be-used")
    monkeypatch.setenv("ELEVENLABS_ASR_MODEL", "scribe_v3")
    monkeypatch.setenv("ELEVENLABS_ASR_BASE_URL", "http://127.0.0.1:1234/v1/")
    observer = eleven.ElevenLabsASR.from_env(timeout=23)
    assert observer.model == "scribe_v3"
    assert observer.url == "http://127.0.0.1:1234/v1/speech-to-text"
    assert observer.timeout == 23
    assert observer.calibration is None
    monkeypatch.setenv("ELEVENLABS_ASR_MODEL", "scribe_v2")
    with pytest.raises(ValueError, match="elevenlabs_asr_unsupported_model"):
        eleven.ElevenLabsASR.from_env()


@pytest.mark.parametrize("empty", [False, True])
def test_absent_or_empty_asr_environment_uses_fixed_defaults(monkeypatch, empty):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "synthetic-secret")
    for name in ("ELEVENLABS_ASR_MODEL", "ELEVENLABS_ASR_BASE_URL"):
        if empty:
            monkeypatch.setenv(name, "")
        else:
            monkeypatch.delenv(name, raising=False)
    selected = eleven.ElevenLabsASR.from_env()
    assert selected.model == "scribe_v3"
    assert selected.url == "https://api.elevenlabs.io/v1/speech-to-text"


@pytest.mark.parametrize("field,value", [
    ("api_key", ""), ("api_key", "secret中文"), ("api_key", "secret\nvalue"),
    ("api_key", "secret\x00value"), ("api_key", "secret\x7fvalue"), ("api_key", None),
    ("base_url", "http://example.test"), ("base_url", "https://user:secret@example.test"),
    ("base_url", "https://example.test/v1?key=secret"), ("base_url", "https://example.test/#secret"),
    ("base_url", "https://example.test:bad"), ("base_url", "https://example.test/\r\n"),
    ("base_url", "https://中文.example"), ("base_url", None),
    ("timeout", 0), ("timeout", -1), ("timeout", float("inf")), ("timeout", float("nan")),
    ("timeout", True), ("timeout", "120"), ("calibration", "bad"),
])
def test_invalid_configuration_is_safe_and_offline(field, value):
    options = {"api_key": "synthetic-secret", "base_url": eleven.BASE_URL, "timeout": 120}
    options[field] = value
    with pytest.raises((TypeError, ValueError), match="elevenlabs_asr_invalid_") as captured:
        eleven.ElevenLabsASR(**options)
    assert "secret" not in str(captured.value)


def test_validate_has_no_network_or_acoustic_claim(monkeypatch, observer):
    calls, _ = transport(monkeypatch, raw=b'{"text":" Original. ","audio_duration_secs":0.1}')
    observation = observer.observe(wav(), "ignored")
    before = len(calls)
    validation = observer.validate(observation, {})
    assert len(calls) == before
    assert validation["accepted"]
    assert any("not authenticated" in item for item in validation["limitations"])
    assert any("fallible" in item for item in validation["limitations"])
    assert any("scoring reference" in item for item in validation["limitations"])
    edited = AudioObservation(observation.request, observation.response, {"transcript": "Altered"},
                              observation.request_metadata)
    assert not observer.validate(edited, {})["accepted"]


def test_invalid_wav_does_not_call_provider_or_reserve(monkeypatch, observer, tmp_path):
    calls, _ = transport(monkeypatch)
    source, record = tmp_path / "bad.wav", tmp_path / "asr-0000"
    source.write_bytes(b"invalid WAV")
    with pytest.raises(ValueError):
        observer.transcribe(source, record)
    assert calls == []
    assert not record.with_suffix(".transport").exists()
