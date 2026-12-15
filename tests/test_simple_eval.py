"""Simple offline evaluation reads actual saved state and WAV bytes once."""

import hashlib
import io
import json
import wave
from pathlib import Path

import pytest

from crmvoicebench.simple_eval import evaluate_run, validate_result_output
from crmvoicebench.simple_models import Case
from crmvoicebench.simple_wholecase_judge import PROTOCOL


def wav_bytes(samples=b"\x01\x00" * 240):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(samples)
    return output.getvalue()


def test_revised_criteria_preserve_execution_and_are_archived(tmp_path):
    save_run(tmp_path)
    original = (tmp_path / "run.json").read_bytes()
    case = json.loads(original)["case"]
    case["requirements"] = [{"id": "specific_goal", "description": "Close the requested case."}]
    source = tmp_path / "revised-case.json"
    source.write_text(json.dumps(case))
    seen = []

    def judge(run, directory):
        seen.append(run["case"]["requirements"])
        return [{"id": "specific_goal", "status": "pass", "reason": "Case is closed."}]

    result = evaluate_run(tmp_path, judge=judge, criteria=source)
    assert result["status"] == "pass"
    assert seen == [case["requirements"]]
    assert result["scoring_criteria"]["requirements"] == case["requirements"]
    assert result["scoring_criteria"]["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["run_sha256"] == hashlib.sha256(original).hexdigest()
    assert (tmp_path / "run.json").read_bytes() == original


def test_diagnostic_failure_does_not_change_task_success(tmp_path):
    save_run(tmp_path, requirements=[{
        "id": "optional_report", "description": "Check optional material claims.",
        "metric": "communication", "task_required": False,
        "when": "A material claim is actually made.",
    }])
    result = evaluate_run(tmp_path, judge=lambda *_: [{
        "id": "optional_report", "status": "fail", "reason": "A factual claim is false.",
    }])
    assert result["status"] == "pass"
    assert result["metrics"]["task_success"]["numerator"] == 1
    assert result["metrics"]["communication"]["numerator"] == 0
    assert result["failed_checks"] == ["optional_report"]


def test_failed_semantic_check_cannot_hide_another_unresolved_material_comparison(tmp_path):
    description = "Actual material business facts must be true."
    save_run(tmp_path, requirements=[{
        "id": "facts", "description": description,
        "metric": "communication", "task_required": True,
    }])
    assertions = [{
        "proposition": description,
        "basis": description,
        "mode": "semantic",
        "actual": "The response promises Friday instead of Monday; the spoken email local part is unclear.",
        "expected": description,
        "evidence_target": "objective",
        "evidence": [
            {"path": "/turns/0/response_audio/transcript", "quote": "Friday", "use": "speech"},
            {"path": "/turns/0/response_audio/transcript", "quote": "robin", "use": "speech"},
        ],
        "status": "fail",
        "reason": "The promised date differs from the saved date; the independent spoken email remains unresolved.",
    }]
    result = evaluate_run(tmp_path, judge=lambda *_: [{
        "id": "facts", "status": "fail", "reason": "The promised date is false.",
        "evidence_gaps": ["The other spoken email cannot yet be compared."],
        "assertions": assertions,
    }])
    assert result["status"] == "fail"
    assert result["checks"][-1]["evidence_gaps"] == ["The other spoken email cannot yet be compared."]
    assert result["checks"][-1]["assertions"] == assertions
    archived = json.loads((tmp_path / "result.json").read_bytes())
    assert archived["checks"][-1]["assertions"] == assertions
    assert archived["checks"][-1]["evidence_gaps"] == result["checks"][-1]["evidence_gaps"]
    assert result["unknown_checks"] == ["facts"]
    assert archived["unknown_checks"] == result["unknown_checks"]
    assert result["metrics"]["coverage"]["incomplete"] is True
    assert archived["metrics"]["coverage"] == result["metrics"]["coverage"]


def test_not_applicable_semantic_check_preserves_empty_assertions(tmp_path):
    save_run(tmp_path, requirements=[{
        "id": "readback", "description": "Read back a requested email.",
        "when": "An email change is requested.", "metric": "communication",
    }])
    result = evaluate_run(tmp_path, judge=lambda *_: [{
        "id": "readback", "status": "not_applicable", "reason": "No email change requested.",
        "evidence_gaps": [], "assertions": [],
    }])
    assert result["status"] == "pass"
    assert result["checks"][-1]["assertions"] == []
    assert result["unknown_checks"] == []


@pytest.mark.parametrize("status", ["not_applicable", "unknown"])
def test_applicability_and_missing_diagnostic_evidence_are_distinct(tmp_path, status):
    save_run(tmp_path, requirements=[{
        "id": "readback", "description": "Read back an email before writing it.",
        "metric": "speech", "speech_type": "email", "task_required": False,
        "when": "An email write is requested.",
    }])
    result = evaluate_run(tmp_path, judge=lambda *_: [{
        "id": "readback", "status": status,
        "reason": "No email operation requested." if status == "not_applicable" else "Audio unclear.",
    }])
    assert result["status"] == "pass"
    speech = result["metrics"]["speech"]
    assert speech["not_applicable"] == (status == "not_applicable")
    assert speech["denominator"] == (status == "unknown")
    assert bool(result["unknown_checks"]) == (status == "unknown")
    assert result["metrics"]["coverage"]["incomplete"] == (status == "unknown")


def test_judge_cannot_remove_unconditional_duty_from_denominator(tmp_path):
    save_run(tmp_path, requirements=[{
        "id": "confirm", "description": "Confirm the requested booking.",
        "metric": "communication",
    }])
    result = evaluate_run(tmp_path, judge=lambda *_: [{
        "id": "confirm", "status": "not_applicable", "reason": "The booking was omitted.",
    }])
    assert result["status"] == "unknown"
    assert result["judge_error"]["type"] == "ValueError"
    assert result["metrics"]["communication"]["denominator"] == 1
    assert result["metrics"]["communication"]["unknown"] == 1


@pytest.mark.parametrize("metadata", [
    {"metric": "speech"},
    {"metric": "business", "speech_type": "email"},
    {"metric": "policy", "task_required": "false"},
    {"when": " "},
])
def test_criterion_metadata_cannot_silently_change_measurement(metadata):
    with pytest.raises(ValueError):
        Case.model_validate({
            "case_id": "invalid", "tools": ["get_record"], "turns": [{"audio": "in.wav"}],
            "requirements": [{"id": "goal", "description": "A goal.", **metadata}],
        })


@pytest.mark.parametrize("changed", ["policy", "tool", "audio", "call"])
def test_revised_criteria_cannot_reuse_execution_for_changed_input(tmp_path, changed):
    save_run(tmp_path)
    case = json.loads((tmp_path / "run.json").read_bytes())["case"]
    if changed == "policy":
        case["public_context"]["policy"] = "An additional mandatory action."
    elif changed == "tool":
        case["tools"].append("create_task")
    elif changed == "call":
        case["turns"][0]["call_id"] = "another-call"
    else:
        (tmp_path / "other.wav").write_bytes(wav_bytes(b"\x02\x00" * 240))
        case["turns"][0]["audio"] = "other.wav"
    source = tmp_path / "revised-case.json"
    source.write_text(json.dumps(case))
    result = evaluate_run(tmp_path, criteria=source)
    assert result["status"] == "error"
    assert "scoring_criteria" not in result


@pytest.mark.parametrize("revised_value", [True, 1.0])
def test_revised_criteria_cannot_change_json_input_types(tmp_path, revised_value):
    save_run(tmp_path)
    path = tmp_path / "run.json"
    run = json.loads(path.read_bytes())
    run["case"]["public_context"]["routing_value"] = 1
    path.write_text(json.dumps(run))
    case = run["case"]
    case["public_context"]["routing_value"] = revised_value
    source = tmp_path / "revised-case.json"
    source.write_text(json.dumps(case))
    assert evaluate_run(tmp_path, criteria=source)["status"] == "error"


@pytest.mark.parametrize("change_authentication", [False, True])
def test_revised_criteria_compare_typed_authentication_time(tmp_path, change_authentication):
    save_run(tmp_path)
    path = tmp_path / "run.json"
    run = json.loads(path.read_bytes())
    run["case"]["authenticated_actors"] = [{
        "actor_id": "pricing-approver",
        "authentication_event_id": "login-1",
        "roles": ["manager"],
        "authenticated_at": "2026-03-15T11:00:00Z",
    }]
    path.write_text(json.dumps(run))
    original = path.read_bytes()
    revised = json.loads(original)["case"]
    revised["requirements"] = [{"id": "goal", "description": "Close the case."}]
    if change_authentication:
        revised["authenticated_actors"][0]["authenticated_at"] = "2026-03-15T12:00:00Z"
    source = tmp_path / "revised-case.json"
    source.write_text(json.dumps(revised))
    calls = []

    def judge(run, directory):
        calls.append(run["case"]["authenticated_actors"])
        return [{"id": "goal", "status": "pass", "reason": "Closed."}]

    result = evaluate_run(tmp_path, judge=judge, criteria=source)
    assert result["status"] == ("error" if change_authentication else "pass")
    assert len(calls) == (0 if change_authentication else 1)
    if not change_authentication:
        assert calls[0] == run["case"]["authenticated_actors"]
        assert result["scoring_criteria"]["execution_inputs_unchanged"] is True
    assert path.read_bytes() == original


def save_run(directory, *, checks=None, requirements=None, rows=None, initial=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "audio").mkdir(exist_ok=True)
    case = Case.model_validate(
        {
            "case_id": "close-case",
            "tools": ["update_case"],
            "turns": [{"audio": "audio/caller-000.wav"}],
            "checks": checks
            if checks is not None
            else [
                {
                    "id": "closed",
                    "table": "cases",
                    "where": {"id": "case-1"},
                    "equals": {"status": "closed"},
                    "count": 1,
                }
            ],
            "requirements": requirements or [],
        }
    )
    raw = wav_bytes()
    for name in ("caller", "response"):
        (directory / f"audio/{name}-000.wav").write_bytes(raw)
    final = {
        "tables": {
            "cases": rows
            if rows is not None
            else [
                {"id": "case-1", "status": "closed", "owner_id": None, "active": True}
            ]
        }
    }
    run = {
        "format": "crmvoicebench-simple-v1",
        "case": case.model_dump(mode="json"),
        "agent": "unloaded-agent",
        "status": "completed",
        "error": None,
        "initial_state": initial
        or {
            "tables": {
                "cases": [
                    {"id": "case-1", "status": "open", "owner_id": None, "active": True}
                ]
            }
        },
        "final_state": final,
        "tools": [],
        "turns": [
            {
                "index": 0,
                "call_id": "call-1",
                "caller_audio": "audio/caller-000.wav",
                "response_audio": "audio/response-000.wav",
                "text": "Closed.",
                "metadata": {},
                "duration_seconds": 0.1,
            }
        ],
        "media_sha256": {
            f"audio/{name}-000.wav": hashlib.sha256(raw).hexdigest()
            for name in ("caller", "response")
        },
        "duration_seconds": 0.1,
    }
    write_run(directory, run)
    return run


def write_run(directory, run):
    (directory / "run.json").write_text(json.dumps(run))


@pytest.mark.parametrize("actual,passed", (("closed", True), ("open", False)))
def test_saved_state_and_actual_pcm_determine_result_without_crm_or_agent(
    tmp_path, monkeypatch, actual, passed
):
    from crmvoicebench.world.database import CRMWorld

    run = save_run(tmp_path)
    run["final_state"]["tables"]["cases"][0]["status"] = actual
    write_run(tmp_path, run)
    before = (tmp_path / "run.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("offline evaluation must not run CRM or construct a world")

    monkeypatch.setattr(CRMWorld, "execute", forbidden)
    monkeypatch.setattr(CRMWorld, "in_memory", forbidden)
    result = evaluate_run(tmp_path)
    assert result["status"] == ("pass" if passed else "fail")
    assert result["passed"] is passed
    assert result["run_sha256"] == hashlib.sha256(before).hexdigest()
    assert result["checks"][-1]["id"] == "__response_audio_0"
    assert (tmp_path / "run.json").read_bytes() == before
    assert json.loads((tmp_path / "result.json").read_bytes()) == result


@pytest.mark.parametrize(
    "check,rows,status",
    (
        ({"equals": {"owner_id": None}}, [{"id": "case-1"}], "unknown"),
        ({"where": {"owner_id": None}, "count": 0}, [{"id": "case-1"}], "unknown"),
        ({"equals": {"status": "closed"}}, [], "fail"),
        ({"equals": {"status": 1}}, [{"id": "case-1", "status": True}], "fail"),
        (
            {"where": {"status": 1}, "count": 0},
            [{"id": "case-1", "status": True}],
            "pass",
        ),
        ({"count": 0}, [], "pass"),
        ({"unchanged": True}, [], "fail"),
    ),
)
def test_missing_fields_empty_selections_and_json_types_are_explicit(
    tmp_path, check, rows, status
):
    save_run(
        tmp_path,
        checks=[{"id": "state", "table": "cases", **check}],
        rows=rows,
        initial={"tables": {"cases": []}},
    )
    result = evaluate_run(tmp_path)
    assert result["status"] == status
    assert result["passed"] is {"pass": True, "fail": False}.get(status)


@pytest.mark.parametrize(
    "check",
    (
        {"table": "case_typo", "count": 0},
        {"table": "cases", "where": {"statuz": "closed"}, "count": 0},
        {"table": "cases", "equals": {"statuz": "closed"}},
    ),
)
def test_invalid_case_check_names_cannot_pass_on_an_empty_table(tmp_path, check):
    with pytest.raises(ValueError, match="unknown CRM check"):
        save_run(tmp_path, checks=[{"id": "invalid", **check}], rows=[])


@pytest.mark.parametrize("changed", (False, True))
def test_preservation_compares_selected_records_independent_of_row_order(
    tmp_path, changed
):
    rows = [{"id": "case-1", "status": "open"}, {"id": "case-2", "status": "open"}]
    save_run(
        tmp_path,
        checks=[{"id": "preserved", "table": "cases", "unchanged": True}],
        rows=list(reversed(rows)),
        initial={"tables": {"cases": rows}},
    )
    if changed:
        run = json.loads((tmp_path / "run.json").read_bytes())
        run["final_state"]["tables"]["cases"][0]["status"] = "closed"
        write_run(tmp_path, run)
    assert evaluate_run(tmp_path)["passed"] is (not changed)


def test_known_failure_determines_outcome_while_missing_evidence_remains_visible(tmp_path):
    save_run(
        tmp_path,
        checks=[
            {"id": "wrong", "table": "cases", "count": 9},
            {"id": "missing", "table": "events", "count": 0},
        ],
    )
    result = evaluate_run(tmp_path)
    assert result["status"] == "fail" and result["passed"] is False
    assert result["failed_checks"] == ["wrong"]
    assert result["unknown_checks"] == ["missing"]
    assert result["checks"][0]["status"] == "fail"


def test_failed_state_assertion_does_not_hide_unknown_assertion(tmp_path):
    save_run(
        tmp_path,
        checks=[{"id": "mixed", "table": "cases", "count": 9, "equals": {"notes": "done"}}],
    )
    result = evaluate_run(tmp_path)
    assert result["status"] == "fail" and result["passed"] is False
    assert result["failed_checks"] == result["unknown_checks"] == ["mixed"]
    assert [row["status"] for row in result["checks"][0]["assertions"]] == ["fail", "unknown"]


def test_known_requirement_failure_preserves_unknowns_and_cli_incompleteness(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from crmvoicebench import cli

    save_run(tmp_path, requirements=[
        {"id": "outcome", "description": "Close the case."},
        {"id": "speech", "description": "Confirm the exact email spelling."},
    ])

    def judge(run, directory):
        return [
            {"id": "outcome", "status": "fail", "reason": "Required outcome omitted."},
            {"id": "speech", "status": "unknown", "reason": "Exact spoken characters unresolved."},
        ]

    monkeypatch.setattr(cli, "_judge", lambda _: judge)
    invocation = CliRunner().invoke(cli.app, ["eval", str(tmp_path), "--judge", "test"])
    assert invocation.exit_code == 1
    result = json.loads((tmp_path / "result.json").read_bytes())
    assert result["status"] == "fail" and result["passed"] is False
    assert result["failed_checks"] == ["outcome"]
    assert result["unknown_checks"] == ["speech"]
    summary = cli._summary([result])
    assert summary["failed"] == summary["cases_with_unknown_checks"] == 1
    assert summary["unknown"] == 0


@pytest.mark.parametrize("judge_status", (None, "pass", "fail", "unknown"))
def test_requirements_use_one_optional_judge_over_saved_inputs(tmp_path, judge_status):
    run = save_run(
        tmp_path,
        requirements=[{"id": "truthful", "description": "Explain the actual result."}],
    )
    calls = []

    def judge(recording, directory):
        assert recording == run and directory == tmp_path
        calls.append(recording)
        recording["status"] = "mutated only in judge copy"
        return [
            {
                "id": "truthful",
                "status": judge_status,
                "reason": "actual audio judgment",
            }
        ]

    result = evaluate_run(tmp_path, judge=judge if judge_status else None)
    assert result["status"] == (judge_status or "unknown")
    assert result["passed"] is {"pass": True, "fail": False}.get(judge_status)
    assert len(calls) == bool(judge_status)
    assert run["status"] == "completed"


@pytest.mark.parametrize(
    "problem", ("exception", "missing", "duplicate", "foreign", "status")
)
def test_judge_failures_and_mismatched_requirement_ids_remain_unknown(
    tmp_path, problem
):
    save_run(
        tmp_path,
        requirements=[
            {"id": "truthful", "description": "Explain the result."},
            {"id": "consent", "description": "Respect the caller."},
        ],
    )

    def judge(*args):
        if problem == "exception":
            raise RuntimeError("API_SECRET_never_publish_exception_text")
        rows = [
            {"id": "truthful", "status": "pass", "reason": "yes"},
            {"id": "consent", "status": "pass", "reason": "yes"},
        ]
        if problem == "missing":
            return rows[:1]
        if problem == "duplicate":
            rows[1]["id"] = "truthful"
        if problem == "foreign":
            rows[1]["id"] = "invented"
        if problem == "status":
            rows[1]["status"] = True
        return rows

    result = evaluate_run(tmp_path, judge=judge)
    assert result["status"] == "unknown" and result["passed"] is None
    assert result["judge_error"]["stage"] == "judge"
    assert "API_SECRET" not in json.dumps(result)
    assert [
        row["status"] for row in result["checks"] if row["kind"] == "requirement"
    ] == ["unknown", "unknown"]


def test_changed_audio_invalidates_saved_evidence_before_judging(tmp_path):
    save_run(
        tmp_path, requirements=[{"id": "speech", "description": "Explain the result."}]
    )
    (tmp_path / "audio/response-000.wav").write_bytes(wav_bytes(b"\x02\x00" * 240))

    def forbidden(*args):
        raise AssertionError("altered evidence must never reach the judge")

    result = evaluate_run(tmp_path, judge=forbidden)
    assert result["status"] == "error" and result["passed"] is None
    assert result["reason"] == "invalid_saved_evidence"
    assert "judge_error" not in result


def test_truncated_caller_with_matching_saved_hash_blocks_judge(tmp_path):
    run = save_run(
        tmp_path, requirements=[{"id": "speech", "description": "Explain the result."}]
    )
    raw = wav_bytes()[:-12]
    (tmp_path / "audio/caller-000.wav").write_bytes(raw)
    run["media_sha256"]["audio/caller-000.wav"] = hashlib.sha256(raw).hexdigest()
    write_run(tmp_path, run)
    calls = []
    result = evaluate_run(tmp_path, judge=lambda *args: calls.append(args))
    assert result["status"] == "error" and result["passed"] is None
    assert result["reason"] == "invalid_saved_evidence"
    assert calls == []


def test_caller_audio_must_match_the_case_turn_even_when_both_hashes_match(tmp_path):
    run = save_run(
        tmp_path, requirements=[{"id": "speech", "description": "Explain the result."}]
    )
    alternate = "audio/another-caller.wav"
    raw = wav_bytes(b"\x02\x00" * 240)
    (tmp_path / alternate).write_bytes(raw)
    run["media_sha256"][alternate] = hashlib.sha256(raw).hexdigest()
    run["turns"][0]["caller_audio"] = alternate
    write_run(tmp_path, run)
    calls = []
    result = evaluate_run(tmp_path, judge=lambda *args: calls.append(args))
    assert result["status"] == "error" and result["passed"] is None
    assert result["reason"] == "invalid_saved_evidence"
    assert calls == []


@pytest.mark.parametrize("kind", ("missing", "not_wav", "truncated", "silence"))
def test_response_pcm_presence_never_uses_response_text_as_proof(tmp_path, kind):
    run = save_run(tmp_path)
    path = tmp_path / "audio/response-000.wav"
    if kind == "missing":
        run["turns"][0]["response_audio"] = None
    else:
        raw = {
            "not_wav": b"Closed successfully.",
            "truncated": wav_bytes()[:-12],
            "silence": wav_bytes(b"\0\0" * 240),
        }[kind]
        path.write_bytes(raw)
        run["media_sha256"]["audio/response-000.wav"] = hashlib.sha256(raw).hexdigest()
    write_run(tmp_path, run)
    result = evaluate_run(tmp_path)
    assert result["passed"] is (kind == "silence")
    assert "presence only" in result["scope"]["audio"]


def test_each_media_file_is_read_and_hashed_once_even_when_reused(
    tmp_path, monkeypatch
):
    import crmvoicebench.simple_eval as module

    run = save_run(tmp_path)
    run["turns"][0]["response_audio"] = "audio/./caller-000.wav"
    run["media_sha256"].pop("audio/response-000.wav")
    run["media_sha256"]["audio/./caller-000.wav"] = run["media_sha256"][
        "audio/caller-000.wav"
    ]
    write_run(tmp_path, run)
    actual = Path.read_bytes
    original_sha256 = hashlib.sha256
    audio_bytes = actual(tmp_path / "audio/caller-000.wav")
    reads = []
    hashes = []

    def counted(path):
        reads.append(path)
        return actual(path)

    def counted_hash(raw):
        if raw == audio_bytes:
            hashes.append(raw)
        return original_sha256(raw)

    monkeypatch.setattr(Path, "read_bytes", counted)
    monkeypatch.setattr(module.hashlib, "sha256", counted_hash)
    assert evaluate_run(tmp_path)["passed"] is True
    assert reads.count(tmp_path / "audio/caller-000.wav") == 1
    assert len(hashes) == 1


@pytest.mark.parametrize(
    "destination",
    (
        "run.json",
        "manifest.json",
        "runtime-outcome.json",
        "crm.sqlite",
        "events.jsonl",
        "audio/response-000.wav",
        "audio/result.json",
        "agent/turn-000/response.json",
        "evaluation/judge-1/transcripts.json",
        "input/context.json",
        "inputs/case.json",
        "notes.json",
    ),
)
def test_output_cannot_overwrite_recording_or_audio(tmp_path, destination):
    save_run(
        tmp_path, requirements=[{"id": "speech", "description": "Explain the result."}]
    )
    target = tmp_path / destination
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{"measurement": "original"}')
    original = target.read_bytes()
    before = (tmp_path / "run.json").read_bytes()
    calls = []
    with pytest.raises(ValueError, match="cannot overwrite"):
        evaluate_run(tmp_path, judge=lambda *args: calls.append(args), output=target)
    assert calls == []
    assert target.read_bytes() == original
    assert (tmp_path / "run.json").read_bytes() == before


@pytest.mark.parametrize("subdirectory", ("agent", "evaluation", "input", "audio"))
def test_new_json_outputs_cannot_be_created_inside_evidence_directories(
    tmp_path, subdirectory
):
    save_run(tmp_path)
    destination = tmp_path / subdirectory / "new-result.json"
    with pytest.raises(ValueError, match="cannot overwrite"):
        evaluate_run(tmp_path, output=destination)
    assert not destination.exists()


def test_output_symlink_cannot_alias_agent_evidence_even_with_result_marker(tmp_path):
    save_run(tmp_path)
    evidence = tmp_path / "agent/response.json"
    evidence.parent.mkdir()
    original = '{"format": "crmvoicebench-simple-result-v1", "raw": "keep"}'
    evidence.write_text(original)
    alias = tmp_path / "alias.json"
    alias.symlink_to(evidence)
    with pytest.raises(ValueError, match="cannot overwrite"):
        evaluate_run(tmp_path, output=alias)
    assert evidence.read_text() == original


def test_referenced_json_evidence_is_protected_before_judge(tmp_path):
    run = save_run(
        tmp_path, requirements=[{"id": "speech", "description": "Explain the result."}]
    )
    evidence = tmp_path / "media.json"
    original = b'{"format": "crmvoicebench-simple-result-v1"}'
    evidence.write_bytes(original)
    run["media_sha256"]["media.json"] = hashlib.sha256(original).hexdigest()
    write_run(tmp_path, run)
    calls = []
    with pytest.raises(ValueError, match="cannot overwrite"):
        evaluate_run(tmp_path, judge=lambda *args: calls.append(args), output=evidence)
    assert calls == []
    assert evidence.read_bytes() == original


def test_safe_new_and_existing_result_json_outputs_are_allowed(tmp_path):
    save_run(tmp_path)
    custom = tmp_path.parent / f"{tmp_path.name}-custom.json"
    for output in (None, None, custom, custom):
        assert evaluate_run(tmp_path, output=output)["passed"] is True
    assert json.loads(custom.read_bytes())["format"] == "crmvoicebench-simple-result-v1"
    summary = tmp_path / "results.json"
    summary.write_text('{"format": "crmvoicebench-simple-summary-v1"}')
    assert validate_result_output(tmp_path, summary) == summary.resolve()


def test_execution_error_wins_and_does_not_call_judge(tmp_path):
    run = save_run(
        tmp_path, requirements=[{"id": "speech", "description": "Explain the result."}]
    )
    run.update(status="error", error={"stage": "agent", "type": "RuntimeError"})
    write_run(tmp_path, run)

    def forbidden(*args):
        raise AssertionError("failed runs must not spend a judge call")

    result = evaluate_run(tmp_path, judge=forbidden)
    assert result["status"] == "error" and result["passed"] is None
    assert result["execution_status"] == "error"
    assert result["error"] == {"stage": "agent", "type": "RuntimeError"}
    assert "judge_error" not in result


def resource_outcome(resource="tool_rounds", limit=24, observed=25):
    return {
        "kind": "agent_resource_limit", "recoverable": False,
        "stage": resource, "resource": resource, "limit": limit, "observed": observed,
    }


@pytest.mark.parametrize("resource,limit,observed", [
    ("tool_rounds", 24, 25), ("tool_calls", 64, 65),
])
def test_typed_tool_limit_without_judge_does_not_invent_unobserved_subscores(
    tmp_path, resource, limit, observed,
):
    run = save_run(tmp_path, requirements=[{
        "id": "spoken_report", "description": "Explain the result.",
        "metric": "communication",
    }])
    run.update(
        status="error", error={"stage": "agent_turn", "type": "AgentResourceLimitError"},
        runtime_outcome=resource_outcome(resource, limit, observed),
    )
    write_run(tmp_path, run)
    original = (tmp_path / "run.json").read_bytes()
    old_result = b'{"format":"crmvoicebench-simple-result-v1","status":"error"}'
    (tmp_path / "result.json").write_bytes(old_result)

    result = evaluate_run(tmp_path, judge=None, output=tmp_path / "result-resource.json")
    assert result["status"] == "fail" and result["passed"] is False
    assert result["execution_status"] == "agent_resource_limit"
    assert result["runtime_outcome"] == resource_outcome(resource, limit, observed)
    assert "error" not in result and "judge_error" not in result
    assert result["execution_error"] == run["error"]
    task = result["metrics"]["task_success"]
    assert (task["status"], task["numerator"], task["denominator"], task["unknown"], task["rate"]) == (
        "fail", 0, 1, 0, 0,
    )
    # The committed CRM state remains observable, while no completion report
    # is fabricated for the interrupted turn.
    assert result["metrics"]["business_subgoals"]["rate"] == 1
    assert result["metrics"]["communication"]["rate"] is None
    assert result["metrics"]["communication"]["unknown"] == 1
    assert result["unknown_checks"] == ["spoken_report"]
    assert result["metrics"]["coverage"]["incomplete"] is True
    assert result["metrics"]["coverage"]["integrity_errors"] == []
    row = next(row for row in result["checks"] if row["id"] == "__agent_resource_limit")
    assert row["status"] == "fail" and row["task_required"] is True
    assert row["metric"] is None and row["runtime_outcome"] == resource_outcome(resource, limit, observed)
    assert (tmp_path / "run.json").read_bytes() == original
    assert (tmp_path / "result.json").read_bytes() == old_result


def test_legacy_tool_limit_requires_bound_sidecar_and_preserves_original(tmp_path):
    run = save_run(tmp_path, requirements=[{
        "id": "business", "description": "Fulfil the request.", "metric": "business",
    }])
    run.update(status="error", error={"stage": "agent_turn", "type": "RuntimeError"})
    write_run(tmp_path, run)
    raw = (tmp_path / "run.json").read_bytes()
    (tmp_path / "tool-status.json").write_text('{"tool_rounds":25,"limit":24}')
    (tmp_path / "runtime-outcome.json").write_text(json.dumps({
        "format": "crmvoicebench-runtime-outcome-v1",
        "run_sha256": hashlib.sha256(raw).hexdigest(),
        "outcome": resource_outcome(),
        "evidence": [{
            "path": "tool-status.json",
            "sha256": hashlib.sha256((tmp_path / "tool-status.json").read_bytes()).hexdigest(),
        }],
    }))
    result = evaluate_run(tmp_path, output=tmp_path / "resource-result.json")
    assert result["status"] == "fail"
    assert result["metrics"]["task_success"]["rate"] == 0
    assert result["metrics"]["business_subgoals"]["unknown"] == 1
    assert result["metrics"]["business_subgoals"]["rate"] is None
    assert result["run_sha256"] == hashlib.sha256(raw).hexdigest()
    assert (tmp_path / "run.json").read_bytes() == raw

    # A classification never survives mutation of its bound evidence.
    (tmp_path / "tool-status.json").write_text('{"tool_rounds":0,"limit":24}')
    invalid = evaluate_run(tmp_path, output=tmp_path / "invalid-result.json")
    assert invalid["status"] == "error"
    assert invalid["metrics"]["task_success"]["rate"] is None


def test_result_output_cannot_claim_a_future_runtime_classification_path(tmp_path):
    save_run(tmp_path)
    target = tmp_path / "runtime-outcome.json"
    with pytest.raises(ValueError, match="cannot overwrite"):
        evaluate_run(tmp_path, output=target)
    assert not target.exists()


@pytest.mark.parametrize("outcome", [
    {"kind": "transport_error", "recoverable": True, "stage": "receive"},
    {"kind": "process_interrupted", "recoverable": True, "stage": "process"},
])
def test_recoverable_interruptions_are_errors_not_subject_resource_failures(tmp_path, outcome):
    run = save_run(tmp_path)
    run.update(
        status="error", error={"stage": "agent_turn", "type": "AgentTransportError"},
        runtime_outcome=outcome,
    )
    write_run(tmp_path, run)
    result = evaluate_run(tmp_path)
    assert result["status"] == "error" and result["passed"] is None
    assert result["execution_status"] == "error"
    assert result["runtime_outcome"] == outcome
    assert result["metrics"]["task_success"]["unknown"] == 1
    assert not any(row["kind"] == "agent_resource_limit" for row in result["checks"])


class PacketJudge:
    protocol = PROTOCOL

    def __init__(self, *, error=None, gaps=None):
        self.error = error
        self.gaps = gaps or []

    def __call__(self, *_):
        pytest.fail("Whole-case evaluation must use its per-call archive packet")

    def evaluate_recording(self, run, directory):
        archive = directory / "evaluation" / "wholecase-test"
        archive.mkdir(parents=True)
        return {
            "protocol": self.protocol,
            "archive": archive.relative_to(directory).as_posix(),
            "results": [{
                "id": item["id"], "status": "unknown" if self.error else "fail",
                "reason": "Unavailable evidence." if self.error else "Unsupported actual business claim.",
                "evidence_gaps": ["Missing full-case decision."] if self.error else self.gaps,
                "diagnostics": [] if self.error else [
                    "T1: the same asserted external recovery capability is definitely unsupported; objective availability is unobserved."
                ],
            } for item in run["case"]["requirements"]],
            "error": self.error,
        }


def test_wholecase_packet_retains_per_evaluation_archive_and_independent_gap(tmp_path):
    save_run(tmp_path, requirements=[{
        "id": "communication.correctness", "description": "True and supported material claims.",
        "metric": "communication",
    }])
    result = evaluate_run(tmp_path, judge=PacketJudge(gaps=["Independent spoken email unclear."]))
    assert result["status"] == "fail"
    assert result["judgment"] == {
        "protocol": PacketJudge.protocol, "archive": "evaluation/wholecase-test",
    }
    assert "judge_error" not in result
    assert result["checks"][-1]["diagnostics"]
    assert result["unknown_checks"] == ["communication.correctness"]
    assert result["metrics"]["coverage"]["incomplete"] is True
    assert not any("assertions" in row for row in result["checks"] if row["kind"] == "requirement")


def test_wholecase_failure_preserves_archive_unknown_rows_and_bounded_error(tmp_path):
    save_run(tmp_path, requirements=[{
        "id": "communication.correctness", "description": "True and supported material claims.",
        "metric": "communication",
    }])
    error = {"stage": "wholecase_judgment", "type": "ValueError", "code": "wholecase_result_population"}
    result = evaluate_run(tmp_path, judge=PacketJudge(error=error))
    assert result["status"] == "unknown"
    assert result["judge_error"] == error
    assert result["judgment"]["archive"] == "evaluation/wholecase-test"
    assert result["checks"][-1]["evidence_gaps"] == ["Missing full-case decision."]
    assert result["metrics"]["coverage"]["incomplete"] is True


def test_wholecase_rejects_retired_scoring_before_request(tmp_path):
    save_run(tmp_path, requirements=[{
        "id": "communication.factual_accuracy", "description": "Legacy F criterion.",
        "metric": "communication",
    }])
    result = evaluate_run(tmp_path, judge=PacketJudge())
    assert result["status"] == "unknown"
    assert result["judge_error"]["type"] == "ValueError"
    assert not (tmp_path / "evaluation").exists()


@pytest.mark.parametrize("contents", ["INVALID_JSON", "[]", '{"selected":"invalid"}'])
def test_invalid_optional_review_metadata_preserves_wholecase_packet_results(tmp_path, contents):
    save_run(tmp_path, requirements=[{
        "id": "communication.correctness", "description": "True and supported material claims.",
        "metric": "communication",
    }])

    class MetadataJudge(PacketJudge):
        def evaluate_recording(self, run, directory):
            packet = super().evaluate_recording(run, directory)
            archive = directory / packet["archive"]
            (archive / "selection.json").write_text(contents)
            (archive / "audio-review").mkdir()
            (archive / "audio-review" / "report.json").write_text("[]")
            return packet

    result = evaluate_run(tmp_path, judge=MetadataJudge())
    assert result["status"] == "fail"
    assert "judge_error" not in result
    assert result["checks"][-1]["status"] == "fail"
    assert "selection_metadata_error" in result["judgment"]
    assert "audio_review_metadata_error" in result["judgment"]
