"""Offline stopping classifications; no exception text establishes recoverability."""

import hashlib
import json

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close, CloseCode

from crmvoicebench.simple_runtime_outcomes import (
    AgentResourceLimitError,
    AgentRuntimeError,
    AgentTransportError,
    load_runtime_outcome,
    validate_runtime_outcome,
)

SECRET = "Bearer credential-that-must-never-escape"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sidecar(tmp_path, *, outcome=None):
    run = {"status": "error", "error": "Historical RuntimeError"}
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "original-status.json").write_text('{"error_type":"RuntimeError"}')
    value = {
        "format": "crmvoicebench-runtime-outcome-v1", "run_sha256": digest(tmp_path / "run.json"),
        "outcome": outcome or {"kind": "transport_error", "recoverable": True, "stage": "unknown"},
        "evidence": [{"path": "original-status.json", "sha256": digest(tmp_path / "original-status.json")}],
    }
    (tmp_path / "runtime-outcome.json").write_text(json.dumps(value))
    return run, value


def test_resource_limit_is_explicit_terminal_agent_outcome():
    error = AgentResourceLimitError(limit=24, observed=25)
    assert isinstance(error, AgentRuntimeError) and isinstance(error, RuntimeError)
    assert error.kind == "agent_resource_limit" and error.recoverable is False
    assert error.to_dict() == {
        "kind": "agent_resource_limit", "recoverable": False, "stage": "tool_rounds",
        "resource": "tool_rounds", "limit": 24, "observed": 25,
    }
    copy = error.outcome
    copy["recoverable"] = True
    assert error.recoverable is False


@pytest.mark.parametrize("code", [1011, CloseCode.INTERNAL_ERROR])
def test_transport_preserves_safe_original_subclass_and_numeric_close_code(code):
    original = ConnectionClosedError(Close(code, SECRET), None)
    error = AgentTransportError(stage="receive", original_error=original)
    assert error.to_dict() == {
        "kind": "transport_error", "recoverable": True, "stage": "receive",
        "original_error_type": "ConnectionClosedError", "close_code": 1011,
    }
    assert SECRET not in str(error) + json.dumps(error.to_dict())


def test_original_exception_arguments_custom_class_names_and_attributes_are_not_serialized():
    dangerous = type("credential_that_must_never_escape", (OSError,), {})
    original = dangerous(SECRET)
    original.code = 1011
    error = AgentTransportError(stage="connect", original_error=original)
    assert error.to_dict()["original_error_type"] == "UnclassifiedTransportError"
    assert "close_code" not in error.to_dict()
    assert "credential" not in str(error) + json.dumps(error.to_dict())
    assert AgentTransportError(stage="send", original_error=TimeoutError(SECRET)).to_dict()[
        "original_error_type"
    ] == "TimeoutError"


@pytest.mark.parametrize("value", [
    None, {}, {"kind": "RuntimeError"},
    {"kind": "transport_error", "recoverable": True},
    {"kind": "transport_error", "recoverable": False, "stage": "receive"},
    {"kind": "transport_error", "recoverable": True, "stage": ["receive"]},
    {"kind": "transport_error", "recoverable": True, "stage": "receive", "message": SECRET},
    {"kind": "transport_error", "recoverable": True, "stage": "receive", "original_error_type": SECRET},
    {"kind": "transport_error", "recoverable": True, "stage": "receive", "close_code": True},
    {"kind": "transport_error", "recoverable": True, "stage": "receive", "close_code": "1011"},
    {"kind": "transport_error", "recoverable": True, "stage": "receive", "close_code": 10000},
    {"kind": "process_interrupted", "recoverable": True, "stage": "receive"},
    {"kind": "process_interrupted", "recoverable": True, "stage": "process", "message": SECRET},
    {"kind": "agent_resource_limit", "recoverable": True, "stage": "tool_rounds",
     "resource": "tool_rounds", "limit": 24, "observed": 25},
    {"kind": "agent_resource_limit", "recoverable": False, "stage": "tool_rounds",
     "resource": "tool_rounds", "limit": 24, "observed": 23},
    {"kind": "agent_resource_limit", "recoverable": False, "stage": "tool_rounds",
     "resource": "tool_rounds", "limit": True, "observed": 25},
])
def test_rejects_unsafe_or_inconsistent_outcomes(value):
    with pytest.raises(ValueError) as raised:
        validate_runtime_outcome(value)
    assert SECRET not in str(raised.value)


def test_unknown_historical_stage_is_supported_but_new_errors_require_exact_stage():
    value = {"kind": "transport_error", "recoverable": True, "stage": "unknown"}
    assert validate_runtime_outcome(value) == value
    with pytest.raises(ValueError):
        AgentTransportError(stage="unknown")


def test_missing_classification_never_guesses_from_old_error_text(tmp_path):
    assert load_runtime_outcome(tmp_path, {"status": "error", "error": "WebSocket receive failed"}) is None
    assert load_runtime_outcome(tmp_path, {"status": "completed"}) is None


def test_inline_outcome_is_copied_and_completed_runs_reject_interruption(tmp_path):
    outcome = AgentResourceLimitError(limit=24, observed=24).to_dict()
    run = {"status": "error", "runtime_outcome": outcome}
    assert load_runtime_outcome(tmp_path, run) == outcome
    assert load_runtime_outcome(tmp_path, run) is not outcome
    with pytest.raises(ValueError):
        load_runtime_outcome(tmp_path, {**run, "status": "completed"})


def test_bound_historical_classification_is_read_only(tmp_path):
    run, value = sidecar(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert load_runtime_outcome(tmp_path, run) == value["outcome"]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("defect", [
    "run_hash", "run_content", "evidence_hash", "evidence_missing", "empty_evidence",
    "path_escape", "absolute_path", "evidence_symlink", "sidecar_symlink", "run_symlink",
    "bad_format", "unknown_key", "unknown_kind", "inline_disagrees", "completed_run",
])
def test_rejects_unbound_missing_changed_or_escaping_sidecars(tmp_path, defect):
    case = tmp_path / "case"
    case.mkdir()
    run, value = sidecar(case)
    outside = tmp_path / "outside.json"
    outside.write_text((case / "original-status.json").read_text())
    if defect == "run_hash":
        value["run_sha256"] = "0" * 64
    elif defect == "run_content":
        run = {**run, "error": "Changed memory object"}
    elif defect == "evidence_hash":
        (case / "original-status.json").write_text("changed")
    elif defect == "evidence_missing":
        (case / "original-status.json").unlink()
    elif defect == "empty_evidence":
        value["evidence"] = []
    elif defect == "path_escape":
        value["evidence"][0]["path"] = "../outside.json"
    elif defect == "absolute_path":
        value["evidence"][0]["path"] = str(outside)
    elif defect == "evidence_symlink":
        (case / "original-status.json").unlink()
        (case / "original-status.json").symlink_to(outside)
    elif defect == "run_symlink":
        outside.write_bytes((case / "run.json").read_bytes())
        (case / "run.json").unlink()
        (case / "run.json").symlink_to(outside)
    elif defect == "bad_format":
        value["format"] = "unverified"
    elif defect == "unknown_key":
        value["free_text"] = SECRET
    elif defect == "unknown_kind":
        value["outcome"]["kind"] = "RuntimeError"
    elif defect == "inline_disagrees":
        run["runtime_outcome"] = AgentResourceLimitError(limit=24, observed=25).to_dict()
        (case / "run.json").write_text(json.dumps(run))
        value["run_sha256"] = digest(case / "run.json")
    elif defect == "completed_run":
        run["status"] = "completed"
        (case / "run.json").write_text(json.dumps(run))
        value["run_sha256"] = digest(case / "run.json")
    (case / "runtime-outcome.json").write_text(json.dumps(value))
    if defect == "sidecar_symlink":
        outside.write_bytes((case / "runtime-outcome.json").read_bytes())
        (case / "runtime-outcome.json").unlink()
        (case / "runtime-outcome.json").symlink_to(outside)
    with pytest.raises(ValueError) as raised:
        load_runtime_outcome(case, run)
    assert SECRET not in str(raised.value)


def test_existing_tool_call_limit_uses_the_same_terminal_classification():
    error = AgentResourceLimitError(resource="tool_calls", limit=64, observed=65)
    assert error.to_dict() == {
        "kind": "agent_resource_limit", "recoverable": False, "stage": "tool_calls",
        "resource": "tool_calls", "limit": 64, "observed": 65,
    }
