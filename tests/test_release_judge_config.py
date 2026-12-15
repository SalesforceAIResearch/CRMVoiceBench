"""Public endpoints can configure the recorded whole-case judge explicitly."""
import json

from test_simple_wholecase_judge import evidence, provider, verdict

from crmvoicebench.simple_wholecase_judge import (
    COMMUNICATION,
    WholeCaseJudge,
    prepare_prompt,
)


def test_public_judge_override_uses_one_request_and_records_selected_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_JUDGE_API_KEY", "offline-fixture-key")
    monkeypatch.setenv("OPENAI_JUDGE_MODEL", "user-selected-judge")
    monkeypatch.setenv("OPENAI_JUDGE_REASONING_EFFORT", "medium")
    monkeypatch.setenv("OPENAI_JUDGE_BASE_URL", "https://judge.example.test/v1")
    judge = WholeCaseJudge()
    requests = []

    def post(endpoint, raw, content_type, archive):
        requests.append((endpoint, json.loads(raw)))
        return provider({COMMUNICATION: verdict()})

    monkeypatch.setattr(judge, "_post", post)
    archive = tmp_path / "judgment"
    result = judge.evaluate_evidence(evidence(), archive)
    assert len(requests) == 1
    assert requests[0][0] == "/chat/completions"
    assert requests[0][1]["model"] == "user-selected-judge"
    assert requests[0][1]["reasoning_effort"] == "medium"
    assert result[0]["status"] == "pass"
    protocol = json.loads((archive / "protocol.json").read_text())
    assert protocol["model"] == "user-selected-judge"
    assert protocol["reasoning_effort"] == "medium"


def test_original_judge_defaults_remain_explicit():
    prompt = prepare_prompt(evidence())
    assert prompt["model"] == "gpt-6.1-sol"
    assert prompt["reasoning_effort"] == "high"
