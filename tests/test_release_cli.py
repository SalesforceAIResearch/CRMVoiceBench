"""Installed-package entry points and a complete offline dynamic execution."""

import hashlib
import json
from datetime import UTC, datetime

import pytest
from typer.testing import CliRunner

from crmvoicebench.cli import DEFAULT_CASES, app
from crmvoicebench.offline_demo import DemoCaller, tone_wav
from crmvoicebench.simple_audio import pcm_wav_duration


def test_default_scenarios_work_outside_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["list"])
    assert result.exit_code == 0, result.output
    assert DEFAULT_CASES.is_absolute()
    assert len(result.output.splitlines()) == 160
    assert "dynamic calls" in result.output


def test_doctor_is_read_only_without_api_keys(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_REALTIME_API_KEY", "CALLER_API_KEY",
                 "OPENAI_JUDGE_API_KEY", "ELEVENLABS_API_KEY", "CALLER_MODEL", "OPENAI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["status"] == "pass"
    assert report["api_settings_complete"] is False
    assert report["network_requests"] == 0
    assert not list(tmp_path.iterdir())
    missing = CliRunner().invoke(app, ["doctor", "--require-api"])
    assert missing.exit_code == 1


def test_doctor_never_prints_setting_values(monkeypatch):
    for name in ("OPENAI_API_KEY", "CALLER_API_KEY", "OPENAI_JUDGE_API_KEY",
                 "ELEVENLABS_API_KEY", "CALLER_MODEL", "OPENAI_MODEL"):
        monkeypatch.setenv(name, "private-sentinel-value")
    result = CliRunner().invoke(app, ["doctor", "--require-api"])
    assert result.exit_code == 0, result.output
    assert "private-sentinel-value" not in result.output
    assert json.loads(result.output)["api_access_verified"] is False


def test_smoke_performs_dynamic_clarification_real_crm_write_and_bound_archive(tmp_path):
    output = tmp_path / "demo"
    result = CliRunner().invoke(app, ["smoke", "--output", str(output)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["status"] == "pass"
    assert report["model_calls"] == report["network_requests"] == 0
    assert report["benchmark_result"] is False
    directory = output / "offline-demo"
    run = json.loads((directory / "run.json").read_bytes())
    assert run["status"] == "completed"
    assert len(run["turns"]) == len(run["tools"]) == 2
    assert run["turns"][0]["text"] == "What is the new email address?"
    assert run["turns"][1]["caller_text"] == "My new email is new@example.test."
    assert run["initial_state"]["tables"]["contacts"][0]["email"] == "old@example.test"
    contact = run["final_state"]["tables"]["contacts"][0]
    assert contact["email"] == "new@example.test"
    assert contact["phone"] == "+12025550123"
    assert run["dialogue"]["calls"][0]["termination"] == "user_end"
    assert run["tools"][1]["name"] == "update_contact"
    assert run["tools"][1]["result"]["status"] == "committed"
    for relative, expected in run["media_sha256"].items():
        raw = (directory / relative).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected
        assert pcm_wav_duration(raw) > 0
    assert json.loads((directory / "result.json").read_bytes())["status"] == "pass"
    assert (directory / "events.jsonl").is_file()
    saved = json.loads((output / "results.json").read_bytes())
    assert saved["benchmark_result"] is False
    reported = CliRunner().invoke(app, ["report", str(output / "results.json")])
    assert reported.exit_code == 0, reported.output
    reported_summary = json.loads(reported.output)
    assert reported_summary["passed"] == 1
    assert reported_summary["demonstration_only"] is True
    assert reported_summary["benchmark_result"] is False


def test_smoke_preserves_existing_output(tmp_path):
    output = tmp_path / "demo"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("retain")
    result = CliRunner().invoke(app, ["smoke", "--output", str(output)])
    assert result.exit_code != 0
    assert sentinel.read_text() == "retain"
    assert list(output.iterdir()) == [sentinel]


def test_demo_caller_reacts_to_actual_reply(tmp_path):
    caller = DemoCaller()
    scenario = {"facts": ["Known new address."]}
    answer = caller.next_turn(scenario, [{"role": "assistant", "text": "What is the new email address?"}], tmp_path / "a")
    ending = caller.next_turn(scenario, [{"role": "assistant", "text": "The requested email update is saved."}], tmp_path / "b")
    assert answer.utterance == "Known new address." and not answer.end_call
    assert ending.end_call and not ending.utterance
    with pytest.raises(ValueError):
        caller.next_turn(scenario, [{"role": "assistant", "text": "Unrecognized reply"}], tmp_path / "c")


def test_control_audio_is_generated_locally():
    assert pcm_wav_duration(tone_wav()) == pytest.approx(0.1)


def test_every_bundled_scenario_initializes_its_real_crm_and_public_tools():
    from crmvoicebench.simple_contract import public_tool_schemas
    from crmvoicebench.simple_run import load_cases
    from crmvoicebench.types import AuthenticatedActorContext
    from crmvoicebench.world.database import CRMWorld

    selected = load_cases(DEFAULT_CASES)
    assert len(selected) == 160
    now = datetime(2026, 1, 1, tzinfo=UTC)
    for case, _ in selected:
        world = CRMWorld.in_memory(clock=lambda: now)
        try:
            world.seed_authenticated_actor(AuthenticatedActorContext(
                actor_id="simple-agent", authentication_event_id="simple-agent-login",
                roles=tuple(case.actor_roles), authenticated_at=now,
            ))
            for actor in case.authenticated_actors:
                world.seed_authenticated_actor(actor)
            for record in case.records:
                world.seed_record(table_name=record.table, stable_id=record.id, fields=record.fields)
            snapshot = world.snapshot().model_dump(mode="json")
            assert snapshot["tables"], case.case_id
            assert len(public_tool_schemas(case.tools)) == len(case.tools), case.case_id
        finally:
            world._engine.dispose()
