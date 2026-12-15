"""Offline reporting never replays an agent or spends a judge request."""

import json
import socket

import pytest
from typer.testing import CliRunner

from crmvoicebench.cli import app
from crmvoicebench.simple_eval import evaluate_run
from crmvoicebench.simple_judge import SemanticJudge


def saved_case(status="unknown"):
    return {
        "format": "crmvoicebench-simple-result-v1", "case_id": "authored-case",
        "status": status, "execution_status": "completed", "evidence_valid": True,
        "checks": [
            {"id": "goal", "kind": "requirement", "metric": "business",
             "task_required": True, "status": "pass"},
            {"id": "spoken.email", "kind": "requirement", "metric": "speech",
             "speech_type": "email", "task_required": True, "status": status,
             "evidence_gaps": ["Authored acoustic uncertainty."] if status == "unknown" else []},
            {"id": "__response_audio_0", "kind": "audio_presence", "metric": None,
             "task_required": True, "status": "pass"},
        ],
    }


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Reporting must not evaluate or make a network call")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(SemanticJudge, "_post", forbidden)
    monkeypatch.setattr("crmvoicebench.simple_eval.evaluate_run", forbidden)
    assert evaluate_run is not None


def test_report_produces_ranges_without_changing_saved_scores(tmp_path):
    source, target = tmp_path / "result.json", tmp_path / "report.json"
    raw = json.dumps(saved_case()).encode()
    source.write_bytes(raw)
    result = CliRunner().invoke(app, ["report", str(source), "--output", str(target)])
    assert result.exit_code == 1, result.output
    report = json.loads(target.read_bytes())
    assert report["cases"] == [saved_case()]
    assert report["metrics"]["business_subgoals"]["rate"] == 1
    task = report["metrics"]["task_success"]
    assert task["rate"] is None
    assert task["logical_bounds"]["lower_rate"] == 0
    assert task["logical_bounds"]["upper_rate"] == 1
    assert source.read_bytes() == raw
    assert json.loads(result.output) == report


def test_report_complete_business_failure_is_a_valid_result(tmp_path):
    source = tmp_path / "result.json"
    source.write_text(json.dumps(saved_case("fail")))
    result = CliRunner().invoke(app, ["report", str(source)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["failed"] == 1
    assert report["metrics"]["task_success"]["rate"] == 0


@pytest.mark.parametrize("mode", ["same", "existing", "duplicate", "wrong_format"])
def test_report_preserves_sources_and_rejects_invalid_inventory(tmp_path, mode):
    source, target = tmp_path / "input.json", tmp_path / "output.json"
    saved = saved_case()
    if mode == "duplicate":
        saved = {"format": "crmvoicebench-simple-summary-v1", "cases": [saved, saved]}
    elif mode == "wrong_format":
        saved["format"] = "not-a-result"
    raw = json.dumps(saved).encode()
    source.write_bytes(raw)
    if mode == "same":
        target = source
    elif mode == "existing":
        target.write_bytes(b"PRESERVE THIS EVIDENCE")
    result = CliRunner().invoke(app, ["report", str(source), "--output", str(target)])
    assert result.exit_code == 1
    assert "Report error" in result.output
    assert source.read_bytes() == raw
    if mode == "existing":
        assert target.read_bytes() == b"PRESERVE THIS EVIDENCE"
    elif mode not in {"same", "existing"}:
        assert not target.exists()
