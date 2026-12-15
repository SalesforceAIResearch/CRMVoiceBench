"""Public API configuration, secret-free recovery and standard Google identity."""

import json
from types import SimpleNamespace

import pytest

from crmvoicebench import simple_gemini_live, simple_realtime, simple_resume
from crmvoicebench.simple_audio_chat import AudioChatAgent


def test_realtime_uses_standard_authorization_for_configurable_endpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_REALTIME_API_KEY", "offline-private-key")
    monkeypatch.setenv("OPENAI_REALTIME_BASE_URL", "https://api.example.test/v1")
    recorded = []
    sentinel = object()

    def connect(*args, **kwargs):
        recorded.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(simple_realtime, "connect", connect)
    agent = simple_realtime.RealtimeAgent()
    assert agent._connect_session({}, tmp_path) is sentinel
    assert recorded[0][1]["additional_headers"] == {"Authorization": "Bearer offline-private-key"}
    assert not list(tmp_path.iterdir())


def test_audio_completion_budget_is_optional_and_explicit(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-private-key")
    monkeypatch.delenv("OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS", raising=False)
    assert AudioChatAgent().max_completion_tokens is None
    monkeypatch.setenv("OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS", "16000")
    assert AudioChatAgent().max_completion_tokens == 16000
    monkeypatch.setenv("OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS", "0")
    with pytest.raises(ValueError, match="positive integer"):
        AudioChatAgent()


@pytest.mark.parametrize("valid", [False, True])
def test_google_adc_accepts_standard_credentials_without_reading_auth_files(monkeypatch, valid):
    google_auth = pytest.importorskip("google.auth")
    pytest.importorskip("google.auth.transport.requests")
    calls = []

    class Credentials:
        def __init__(self):
            self.valid = valid
            self.token = "offline-access-token" if valid else None

        def refresh(self, request):
            calls.append(request)
            self.token = "offline-access-token"

    credentials = Credentials()

    def default(*, scopes):
        assert scopes == ["https://www.googleapis.com/auth/cloud-platform"]
        return credentials, "offline-project"

    monkeypatch.setattr(google_auth, "default", default)
    assert simple_gemini_live._adc_access_token() == "offline-access-token"
    assert len(calls) == (0 if valid else 1)


def test_adc_failure_does_not_expose_credentials(monkeypatch):
    google_auth = pytest.importorskip("google.auth")
    pytest.importorskip("google.auth.transport.requests")

    def fail(**kwargs):
        raise ValueError("offline-secret-in-provider-error")

    monkeypatch.setattr(google_auth, "default", fail)
    with pytest.raises(RuntimeError, match="Application Default Credentials") as caught:
        simple_gemini_live._adc_access_token()
    assert "offline-secret" not in str(caught.value)


def test_public_provider_configuration_restores_exact_settings_without_keys(monkeypatch):
    settings = {
        "ANTHROPIC_BACKEND": "vertex", "ANTHROPIC_LIGHT_MODEL": "configured-light-model",
        "ANTHROPIC_FLAGSHIP_MODEL": "configured-large-model",
        "ANTHROPIC_BASE_URL": "https://anthropic.example.test",
        "GOOGLE_CLOUD_PROJECT": "configured-project", "GOOGLE_CLOUD_LOCATION": "us-east5",
        "MIXED_CASCADE_TIMEOUT_SECONDS": "91",
        "OPENAI_AUDIO_CHAT_MODEL": "configured-audio-model",
        "OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS": "16000",
        "OPENAI_AUDIO_CHAT_BASE_URL": "https://audio.example.test/v1",
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-anthropic-secret")
    monkeypatch.delenv("OPENAI_ASR_MODEL", raising=False)
    frozen = simple_resume.capture_runtime_configuration()
    assert not any(word in json.dumps(frozen) for word in ("offline-openai-secret", "offline-anthropic-secret"))
    assert frozen["environment"]["OPENAI_ASR_MODEL"] is None
    for name in settings:
        monkeypatch.setenv(name, "different-current-setting")
    with simple_resume.runtime_environment(frozen):
        assert all(simple_resume.os.environ[name] == value for name, value in settings.items())
        assert "OPENAI_ASR_MODEL" not in simple_resume.os.environ
        assert simple_resume.os.environ["ANTHROPIC_API_KEY"] == "offline-anthropic-secret"
    assert all(simple_resume.os.environ[name] == "different-current-setting" for name in settings)


def test_recovery_rejects_embedded_endpoint_credentials():
    frozen = simple_resume.capture_runtime_configuration()
    frozen["environment"]["ANTHROPIC_BASE_URL"] = "https://user:private@api.example.test"
    with pytest.raises(simple_resume.ResumeValidationError, match="must not contain credentials"):
        simple_resume.validate_runtime_configuration(frozen)


def test_native_archive_remains_inside_its_bound_execution(tmp_path):
    from crmvoicebench.simple_native_evidence import build_native_response_evidence

    directory = tmp_path / "execution"
    directory.mkdir()
    run = {"agent": "realtime", "status": "completed", "turns": [
        {"metadata": {"native_audio": True}}
    ]}
    with pytest.raises(ValueError, match="archive_directory"):
        build_native_response_evidence(SimpleNamespace(), run, directory, tmp_path / "outside")


def missing_attempt_batch(directory, agent):
    """A synthetic initial case, with no recorded attempt or experimental results."""
    from crmvoicebench.simple_models import Case
    from crmvoicebench.simple_run import write_json

    case = Case.model_validate({
        "case_id": "offline-recovery", "tools": ["get_record"],
        "records": [{"table": "contacts", "id": "contact-1", "fields": {"first_name": "Morgan"}}],
        "calls": [{"call_id": "first", "objective": "Read the contact", "opening": "Read the contact."}],
        "checks": [{"id": "preserve-contact", "table": "contacts", "where": {"id": "contact-1"}, "count": 1}],
    })
    directory.mkdir()
    configuration = simple_resume.capture_runtime_configuration()
    manifest = {
        "format": "crmvoicebench-simple-v1", "agent": agent, "judge": "none",
        "caller": simple_resume.DEFAULT_CALLER, "caller_tts": simple_resume.DEFAULT_TTS,
        "max_turns_per_call": 12, "dialogue_protocol": "dynamic-user-v1",
        "cases": [case.case_id], "execution_root": ".", "run_state": "finished",
        "runtime_configuration": configuration,
        "agent_integration": simple_resume.capture_agent_integration(agent, configuration),
        "case_sources": simple_resume.freeze_cases(directory, [(case, directory)]),
    }
    write_json(directory / "manifest.json", manifest)
    return manifest


def test_audio_chat_missing_attempt_has_an_offline_recovery_plan(tmp_path):
    source = tmp_path / "source"
    missing_attempt_batch(source, simple_resume.AUDIO_CHAT_AGENT)
    plan = simple_resume.plan_resume(source)
    assert plan["selected"] == [{"case_id": "offline-recovery", "reason": "missing_attempt"}]


def test_audio_chat_resume_rejects_changed_generation_contract(tmp_path):
    from crmvoicebench.simple_run import write_json

    source = tmp_path / "source"
    manifest = missing_attempt_batch(source, simple_resume.AUDIO_CHAT_AGENT)
    manifest["agent_integration"]["max_completion_tokens"] = "16000"
    write_json(source / "manifest.json", manifest)
    with pytest.raises(simple_resume.ResumeValidationError, match="matching frozen"):
        simple_resume.plan_resume(source)
