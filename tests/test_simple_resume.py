"""Offline recovery controls: immutable sources, exact scope and fresh CRM state."""

from __future__ import annotations

import json
import os
import socket
from copy import deepcopy

import pytest
from typer.testing import CliRunner

from crmvoicebench import simple_resume as recovery
from crmvoicebench.cli import app
from crmvoicebench.offline_demo import tone_wav
from crmvoicebench.simple_caller import CallerDecision
from crmvoicebench.simple_models import Case
from crmvoicebench.simple_run import file_sha256, write_json

TRANSPORT = {"kind": "transport_error", "recoverable": True, "stage": "receive"}
RESOURCE = {
    "kind": "agent_resource_limit", "recoverable": False, "stage": "tool_rounds",
    "resource": "tool_rounds", "limit": 24, "observed": 25,
}


def dynamic_case(identity="resume-case"):
    return Case.model_validate({
        "case_id": identity,
        "public_context": {"current_time": "2026-06-01T10:00:00Z"},
        "records": [{"table": "contacts", "id": "contact-1",
                     "fields": {"first_name": "Morgan", "email": "initial@example.test"}}],
        "tools": ["get_record", "update_contact"],
        "calls": [{"call_id": "first", "objective": "Keep original contact",
                   "facts": [], "opening": "Read the contact."}],
        "checks": [{"id": "email", "table": "contacts", "where": {"id": "contact-1"},
                    "equals": {"email": "initial@example.test"}}],
    })


def source_batch(tmp_path, *, count=1, outcome=TRANSPORT, result_status="error", run_status="error"):
    source = tmp_path / "source"
    source.mkdir()
    cases = [dynamic_case(f"resume-{index}") for index in range(count)]
    configuration = recovery.capture_runtime_configuration()
    configuration["environment"].update({
        "GEMINI_LIVE_MODEL": "gemini-frozen-control", "GEMINI_LIVE_TIMEOUT_SECONDS": "91",
        "CALLER_MAX_COMPLETION_TOKENS": "12345",
    })
    manifest = {
        "format": "crmvoicebench-simple-v1", "agent": "gemini-live", "judge": "none",
        "caller": recovery.DEFAULT_CALLER, "caller_tts": recovery.DEFAULT_TTS,
        "max_turns_per_call": 7, "dialogue_protocol": "dynamic-user-v1",
        "cases": [case.case_id for case in cases], "execution_root": ".",
        "case_sources": recovery.freeze_cases(source, [(case, source) for case in cases]),
        "runtime_configuration": configuration, "run_state": "finished",
    }
    write_json(source / "manifest.json", manifest)
    for case in cases:
        run = {
            "case": case.model_dump(mode="json"), "status": run_status,
            "agent": "gemini-live", "error": {"type": "RuntimeError", "stage": "agent"},
            "final_state": {"tables": {"contacts": [{"id": "contact-1", "email": "PARTIAL-OLD-STATE"}]}},
            "tools": [{"name": "update_contact", "arguments": {"email": "PARTIAL-OLD-STATE"}}],
        }
        if outcome is not None:
            run["runtime_outcome"] = deepcopy(outcome)
        directory = source / case.case_id
        write_json(directory / "run.json", run)
        if result_status is not None:
            write_json(directory / "result.json", {
                "case_id": case.case_id, "status": result_status,
                "run_sha256": file_sha256(directory / "run.json"),
            })
    return source, cases, manifest


def install_offline_factories(monkeypatch):
    observed = {"factories": [], "contacts": []}

    class Caller:
        def next_turn(self, scenario, history, archive):
            archive.mkdir(parents=True, exist_ok=True)
            return CallerDecision("", True)

    class TTS:
        def synthesize(self, text, output):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(tone_wav())
            return {"audio_path": str(output), "metadata": {"offline_test_control": True}}

    def agent(context, tool):
        contact = tool("get_record", {"table": "contacts", "record_id": "contact-1", "fields": ["email"]})
        observed["contacts"].append(contact)
        return {"text": "Kept the contact.", "audio_path": context["audio_path"], "metadata": {}}

    def load(reference):
        observed["factories"].append((reference, {
            key: os.environ.get(key) for key in (
                "GEMINI_LIVE_MODEL", "GEMINI_LIVE_TIMEOUT_SECONDS", "CALLER_MAX_COMPLETION_TOKENS",
            )
        }))
        return {"gemini-live": lambda: agent,
                recovery.DEFAULT_CALLER: Caller, recovery.DEFAULT_TTS: TTS}[reference]

    monkeypatch.setattr(recovery, "load_factory", load)
    return observed


def bytes_inventory(source):
    return {path.relative_to(source).as_posix(): path.read_bytes()
            for path in source.rglob("*") if path.is_file()}


def test_three_transport_restarts_use_frozen_configuration_and_fresh_crm(tmp_path, monkeypatch):
    source, cases, _ = source_batch(tmp_path, count=3)
    before = bytes_inventory(source)
    observed = install_offline_factories(monkeypatch)
    monkeypatch.setenv("GEMINI_LIVE_MODEL", "CURRENT-MODEL-MUST-NOT-LEAK")
    monkeypatch.setenv("GEMINI_LIVE_TIMEOUT_SECONDS", "999")
    monkeypatch.setenv("CALLER_MAX_COMPLETION_TOKENS", "777")
    output = tmp_path / "recovered"
    result = recovery.resume_batch(source, output, jobs=3)
    assert result["cases_total"] == result["passed"] == 3
    assert result["errors"] == 0
    assert len(observed["contacts"]) == 3
    assert all("initial@example.test" in json.dumps(contact) for contact in observed["contacts"])
    assert all(settings == {
        "GEMINI_LIVE_MODEL": "gemini-frozen-control", "GEMINI_LIVE_TIMEOUT_SECONDS": "91",
        "CALLER_MAX_COMPLETION_TOKENS": "12345",
    } for _, settings in observed["factories"])
    assert os.environ["GEMINI_LIVE_MODEL"] == "CURRENT-MODEL-MUST-NOT-LEAK"
    assert os.environ["GEMINI_LIVE_TIMEOUT_SECONDS"] == "999"
    assert os.environ["CALLER_MAX_COMPLETION_TOKENS"] == "777"
    assert before == bytes_inventory(source)
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["cases"] == [case.case_id for case in cases]
    assert manifest["max_turns_per_call"] == 7
    assert manifest["run_state"] == "finished"
    assert manifest["resume"]["mode"] == "restart_whole_case_from_frozen_initial_crm"
    for case in cases:
        run = json.loads((output / case.case_id / "run.json").read_bytes())
        assert run["status"] == "completed"
        assert len(run["tools"]) == 1  # no replay of the old partial update
        assert "PARTIAL-OLD-STATE" not in json.dumps(run)


@pytest.mark.parametrize("status", ["pass", "fail", "unknown"])
def test_terminal_business_judgments_never_restart(tmp_path, monkeypatch, status):
    source, cases, _ = source_batch(tmp_path, result_status=status)
    observed = install_offline_factories(monkeypatch)
    output = tmp_path / "recovered"
    with pytest.raises(ValueError, match="not eligible"):
        recovery.resume_batch(source, output, case_ids=[cases[0].case_id])
    assert not output.exists() and observed["factories"] == []


@pytest.mark.parametrize("outcome", [RESOURCE, None])
def test_resource_or_unclassified_error_never_restarts(tmp_path, monkeypatch, outcome):
    source, cases, _ = source_batch(tmp_path, outcome=outcome)
    observed = install_offline_factories(monkeypatch)
    with pytest.raises(ValueError, match="not eligible"):
        recovery.resume_batch(source, tmp_path / "output", case_ids=[cases[0].case_id])
    assert observed["factories"] == [] and not (tmp_path / "output").exists()


def test_completed_execution_with_failed_judge_uses_eval_not_agent_restart(tmp_path):
    source, cases, _ = source_batch(tmp_path, run_status="completed", outcome=None)
    with pytest.raises(ValueError, match="use_eval"):
        recovery.plan_resume(source, case_ids=[cases[0].case_id])


@pytest.mark.parametrize("scope", [["resume-0", "resume-0"], ["unknown-case"]])
def test_invalid_scope_has_no_providers_or_output(tmp_path, monkeypatch, scope):
    source, _, _ = source_batch(tmp_path)
    observed = install_offline_factories(monkeypatch)
    with pytest.raises(ValueError, match="scope"):
        recovery.resume_batch(source, tmp_path / "output", case_ids=scope)
    assert not (tmp_path / "output").exists() and not observed["factories"]


@pytest.mark.parametrize("host,pid", [("another-host", 123), (None, 123), (socket.gethostname(), os.getpid())])
def test_live_or_unverifiable_source_process_cannot_resume(tmp_path, host, pid):
    source, _, manifest = source_batch(tmp_path)
    manifest.update({"run_state": "running", "process": {"host": host, "pid": pid}})
    write_json(source / "manifest.json", manifest)
    with pytest.raises(ValueError, match="host|alive"):
        recovery.plan_resume(source)


def test_missing_attempt_and_new_evidence_guard(tmp_path):
    source, cases, _ = source_batch(tmp_path)
    directory = source / cases[0].case_id
    (directory / "run.json").unlink()
    (directory / "result.json").unlink()
    plan = recovery.plan_resume(source)
    assert plan["selected"] == [{"case_id": cases[0].case_id, "reason": "missing_attempt"}]
    (directory / "events.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="gained"):
        recovery._guard(plan)
    with pytest.raises(ValueError, match="partial attempt"):
        recovery.plan_resume(source)


def test_resume_plan_cli_is_offline_and_sanitizes_untrusted_error(tmp_path, monkeypatch):
    source, _, _ = source_batch(tmp_path)
    observed = install_offline_factories(monkeypatch)
    output = tmp_path / "output"
    args = ["resume", "--from", str(source), "--output", str(output), "--plan-only"]
    response = CliRunner().invoke(app, args)
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["selected"][0]["reason"] == "transport_error"
    assert not output.exists() and not observed["factories"]
    def broken(*args, **kwargs):
        raise ValueError("SECRET_PROVIDER_VALUE")
    monkeypatch.setattr(recovery, "plan_resume", broken)
    response = CliRunner().invoke(app, args)
    assert response.exit_code == 2
    assert "SECRET_PROVIDER_VALUE" not in response.output
    assert "ValueError" in response.output


def test_initial_source_file_modification_does_not_change_frozen_case(tmp_path):
    source, cases, _ = source_batch(tmp_path)
    mutable_source = tmp_path / "original.json"
    write_json(mutable_source, cases[0].model_dump(mode="json"))
    mutable_source.write_text("{}")
    assert recovery.plan_resume(source)["definitions"][cases[0].case_id] == cases[0]


@pytest.mark.parametrize("mutate", ["case", "model_inventory", "secret_key", "endpoint_secret"])
def test_tampered_case_or_runtime_inventory_is_rejected(tmp_path, mutate):
    source, cases, manifest = source_batch(tmp_path)
    if mutate == "case":
        path = source / manifest["case_sources"][cases[0].case_id]["path"]
        document = json.loads(path.read_bytes())
        document["calls"][0]["opening"] = "Changed opening"
        write_json(path, document)
    else:
        configuration = manifest["runtime_configuration"]["environment"]
        if mutate == "model_inventory":
            configuration.pop("GEMINI_LIVE_MODEL")
        elif mutate == "secret_key":
            configuration["GEMINI_LIVE_API_KEY"] = "SECRET"
        else:
            configuration["CALLER_BASE_URL"] = "https://user:secret@provider.test/v1"
        write_json(source / "manifest.json", manifest)
    with pytest.raises(ValueError):
        recovery.plan_resume(source)


def test_historical_sidecar_requires_unchanged_evidence(tmp_path):
    source, cases, _ = source_batch(tmp_path, outcome=None)
    directory = source / cases[0].case_id
    evidence = directory / "interruption.txt"
    evidence.write_text("Verified original interruption record")
    write_json(directory / "runtime-outcome.json", {
        "format": "crmvoicebench-runtime-outcome-v1", "run_sha256": file_sha256(directory / "run.json"),
        "outcome": {**TRANSPORT, "stage": "unknown"},
        "evidence": [{"path": evidence.name, "sha256": file_sha256(evidence)}],
    })
    assert recovery.plan_resume(source)["selected"][0]["reason"] == "transport_error"
    evidence.write_text("Tampered evidence")
    with pytest.raises(ValueError, match="sidecar"):
        recovery.plan_resume(source)


@pytest.mark.parametrize("destination", ["existing", "inside-source"])
def test_output_never_overwrites_source_or_existing_directory(tmp_path, monkeypatch, destination):
    source, _, _ = source_batch(tmp_path)
    output = tmp_path if destination == "existing" else source / "nested-output"
    observed = install_offline_factories(monkeypatch)
    with pytest.raises(ValueError, match="new directory outside"):
        recovery.resume_batch(source, output)
    assert not observed["factories"]
