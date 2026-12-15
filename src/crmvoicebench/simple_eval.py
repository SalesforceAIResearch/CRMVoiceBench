"""One offline evaluation of saved CRM state, actual audio, and declared duties."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from .simple_audio import pcm_wav_duration
from .simple_metrics import case_metrics
from .simple_models import Case, Criterion, StateCheck
from .simple_runtime_outcomes import load_runtime_outcome
from .simple_speech_adjudication import SIDECAR
from .simple_speech_evidence import load_speech_evidence
from .simple_world_facts import PRIVATE_SCORING_FIELDS, world_fact_evidence

Judge = Callable[[dict[str, Any], Path], list[dict[str, Any]]]


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check(identifier: str, status: str, reason: str, **details: Any) -> dict:
    return {"id": identifier, "status": status, "reason": reason, **details}


def _metadata(item: Criterion) -> dict:
    metadata = item.model_dump(include={"metric", "task_required", "when", "speech_type"})
    if item.comparison_group is not None:
        metadata["comparison_group"] = item.comparison_group
    return metadata


def _status(rows: list[dict]) -> str:
    if any(row["status"] == "fail" for row in rows):
        return "fail"
    if any(row["status"] == "unknown" for row in rows):
        return "unknown"
    return "pass"


def _selected(state: Any, check: StateCheck) -> list[dict]:
    if not isinstance(state, dict) or not isinstance(state.get("tables"), dict):
        raise TypeError("missing state tables")
    rows = state["tables"][check.table]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise TypeError("invalid state table")
    selected = []
    for row in rows:
        if any(field not in row for field in check.where):
            raise KeyError("missing selector field")
        if all(
            _canonical(row[key]) == _canonical(value)
            for key, value in check.where.items()
        ):
            selected.append(row)
    return selected


def _state_check(check: StateCheck, before: Any, after: Any) -> dict:
    try:
        selected = _selected(after, check)
    except (KeyError, TypeError, ValueError):
        return _check(
            check.id, "unknown", "missing_or_invalid_state_fields", kind="state"
        )
    assertions = []
    if check.count is not None:
        assertions.append(
            _check(
                "count",
                "pass" if len(selected) == check.count else "fail",
                "record_count",
                actual=len(selected),
                expected=check.count,
            )
        )
    if check.equals:
        if not selected:
            assertions.append(_check("equals", "fail", "no_records_matched"))
        elif any(field not in row for row in selected for field in check.equals):
            assertions.append(_check("equals", "unknown", "missing_expected_field"))
        else:
            matched = all(
                _canonical(row[key]) == _canonical(value)
                for row in selected
                for key, value in check.equals.items()
            )
            assertions.append(
                _check("equals", "pass" if matched else "fail", "record_fields")
            )
    if check.unchanged:
        try:
            previous = _selected(before, check)
            if not previous and not selected:
                assertions.append(_check("unchanged", "fail", "no_records_matched"))
            else:
                matched = sorted(map(_canonical, previous)) == sorted(
                    map(_canonical, selected)
                )
                assertions.append(
                    _check(
                        "unchanged",
                        "pass" if matched else "fail",
                        "record_preservation",
                    )
                )
        except (KeyError, TypeError, ValueError):
            assertions.append(
                _check("unchanged", "unknown", "missing_or_invalid_initial_state")
            )
    return _check(
        check.id,
        _status(assertions),
        "state_check",
        kind="state",
        matched_records=len(selected),
        assertions=assertions,
    )


def _media_path(directory: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("missing media path")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("media path must stay in the recording")
    resolved = (directory / candidate).resolve()
    if not resolved.is_relative_to(directory):
        raise ValueError("media path leaves the recording")
    return resolved


def _valid_pcm_wav(raw: bytes) -> bool:
    try:
        pcm_wav_duration(raw)
    except ValueError:
        return False
    return True


def _media(directory: Path, run: dict, case: Case) -> tuple[list[dict], bool]:
    turns, hashes = run["turns"], run["media_sha256"]
    if not isinstance(turns, list) or not isinstance(hashes, dict):
        raise TypeError("invalid recorded media inventory")
    if len(turns) > len(case.turns) or (
        run["status"] == "completed" and len(turns) != len(case.turns)
    ):
        raise ValueError("recorded turns differ from the case")
    for index, turn in enumerate(turns):
        if (
            not isinstance(turn, dict)
            or type(turn.get("index")) is not int
            or turn["index"] != index
            or turn.get("call_id") != case.turns[index].call_id
            or turn.get("caller_audio") != case.turns[index].audio
        ):
            raise ValueError("recorded turn or caller audio differs from the case")
    if case.calls and run["status"] == "completed":
        dialogue = run.get("dialogue", {})
        ended = dialogue.get("calls", [])
        planned = [call.call_id for call in case.calls]
        actual = list(dict.fromkeys(turn["call_id"] for turn in turns))
        if (
            dialogue.get("protocol") != "dynamic-user-v1"
            or not isinstance(ended, list)
            or [entry.get("call_id") for entry in ended if isinstance(entry, dict)] != planned
            or actual != planned
            or any(entry.get("termination") not in {"user_end", "turn_limit"} for entry in ended)
        ):
            raise ValueError("dynamic call termination evidence is incomplete")
    cache: dict[Path, bytes] = {}
    digests: dict[Path, str] = {}
    valid = True
    for relative, expected in hashes.items():
        path = _media_path(directory, relative)
        if path not in cache:
            cache[path] = path.read_bytes()
            digests[path] = hashlib.sha256(cache[path]).hexdigest()
        if not isinstance(expected, str) or digests[path] != expected:
            valid = False
    for turn in turns:
        for field in ("caller_audio", "response_audio"):
            relative = turn.get(field)
            if relative is None and field == "response_audio":
                continue
            if relative not in hashes:
                valid = False
            else:
                path = _media_path(directory, relative)
                if field == "caller_audio" and not _valid_pcm_wav(cache[path]):
                    valid = False
    checks = []
    for index in range(len(case.turns)):
        identifier = f"__response_audio_{index}"
        if not valid:
            checks.append(
                _check(
                    identifier,
                    "unknown",
                    "invalid_saved_evidence",
                    kind="audio_presence",
                )
            )
        elif index >= len(turns):
            checks.append(
                _check(
                    identifier, "unknown", "turn_not_recorded", kind="audio_presence"
                )
            )
        elif turns[index].get("response_audio") is None:
            checks.append(
                _check(
                    identifier, "fail", "response_audio_missing", kind="audio_presence"
                )
            )
        else:
            raw = cache[_media_path(directory, turns[index]["response_audio"])]
            present = _valid_pcm_wav(raw)
            checks.append(
                _check(
                    identifier,
                    "pass" if present else "fail",
                    "valid_pcm_wav_present" if present else "invalid_response_pcm_wav",
                    kind="audio_presence",
                )
            )
    for row in checks:
        row.update(metric=None, task_required=True)
    return checks, valid


def _requirements(
    run: dict, directory: Path, case: Case, judge: Judge | None, available: bool,
    judgment: dict | None = None,
) -> tuple[list[dict], dict | None]:
    reason = "judge_not_configured" if judge is None else "saved_evidence_unavailable"
    unknown = [
        _check(item.id, "unknown", reason, kind="requirement", **_metadata(item))
        for item in case.requirements
    ]
    if not case.requirements or judge is None or not available:
        return unknown, None
    try:
        from .simple_wholecase_judge import PROTOCOL

        wholecase = getattr(judge, "protocol", None) == PROTOCOL
        judge_error = None
        if wholecase:
            if any(item.comparison_group is not None or item.id in {
                "communication.factual_accuracy", "communication.evidence_grounding",
            } for item in case.requirements):
                raise ValueError("wholecase requires revised joint communication criteria")
            packet = judge.evaluate_recording(copy.deepcopy(run), directory)
            if not isinstance(packet, dict) or set(packet) != {
                "protocol", "archive", "results", "error",
            } or packet["protocol"] != judge.protocol:
                raise ValueError("invalid wholecase judge packet")
            archive = packet["archive"]
            if not isinstance(archive, str) or not archive.strip():
                raise ValueError("missing wholecase judge archive")
            archive_path = (directory / archive).resolve()
            if not archive_path.is_relative_to((directory / "evaluation").resolve()) or not archive_path.is_dir():
                raise ValueError("invalid wholecase judge archive")
            if judgment is not None:
                judgment.update(protocol=packet["protocol"], archive=archive)
                selection_path = archive_path / "selection.json"
                if selection_path.exists():
                    try:
                        selection = json.loads(selection_path.read_bytes())
                        if not isinstance(selection, dict) or selection.get("selected") not in {
                            "initial", "corrected",
                        }:
                            raise ValueError("invalid wholecase selection")
                        judgment["selection"] = selection
                        judgment["selected_archive"] = (
                            archive + "/corrected" if selection["selected"] == "corrected" else archive
                        )
                    except (OSError, ValueError, TypeError) as failure:
                        judgment["selection_metadata_error"] = type(failure).__name__
                report_path = archive_path / "audio-review" / "report.json"
                if report_path.exists():
                    try:
                        report = json.loads(report_path.read_bytes())
                        if not isinstance(report, dict):
                            raise TypeError("invalid audio review report")
                        judgment["audio_review"] = report
                    except (OSError, ValueError, TypeError) as failure:
                        judgment["audio_review_metadata_error"] = type(failure).__name__
            judge_error = packet["error"]
            if judge_error is not None and (
                not isinstance(judge_error, dict)
                or not {"stage", "type"} <= set(judge_error) <= {"stage", "type", "code"}
                or any(not isinstance(value, str) or not value.strip()
                       for value in judge_error.values())
            ):
                raise ValueError("invalid wholecase judge error")
            rows = packet["results"]
        else:
            rows = judge(copy.deepcopy(run), directory)
        required = {item.id: item for item in case.requirements}
        world_fact_context = world_fact_evidence(case.model_dump(mode="json"))
        if not isinstance(rows, list) or len(rows) != len(required):
            raise ValueError("judge must return every declared requirement")
        seen = set()
        for row in rows:
            if (
                not isinstance(row, dict)
                or set(row) not in ((
                    {"id", "status", "reason", "evidence_gaps", "diagnostics"},
                ) if wholecase else (
                    {"id", "status", "reason"},
                    {"id", "status", "reason", "evidence_gaps"},
                    {"id", "status", "reason", "evidence_gaps", "assertions"},
                    {"id", "status", "reason", "evidence_gaps", "assertions", "comparison_gaps"},
                ))
                or not isinstance(row["id"], str)
                or row["id"] not in required
                or row["id"] in seen
                or row["status"] not in {"pass", "fail", "unknown", "not_applicable"}
                or not isinstance(row["reason"], str)
                or not row["reason"].strip()
                or not isinstance(row.get("evidence_gaps", []), list)
                or any(
                    not isinstance(gap, str) or not gap.strip()
                    for gap in row.get("evidence_gaps", [])
                )
            ):
                raise ValueError("invalid judge decision")
            if wholecase:
                diagnostics = row["diagnostics"]
                gaps = row["evidence_gaps"]
                if (
                    not isinstance(diagnostics, list)
                    or any(not isinstance(note, str) or not note.strip() for note in diagnostics)
                    or len(diagnostics) != len(set(diagnostics))
                    or (diagnostics and (row["id"] != "communication.correctness" or row["status"] != "fail"))
                    or len(gaps) != len(set(gaps))
                    or (row["status"] == "unknown" and not gaps)
                    or (row["status"] in {"pass", "not_applicable"} and gaps)
                    or (judge_error is not None and row["status"] != "unknown")
                ):
                    raise ValueError("invalid wholecase judge decision")
            if "assertions" in row:
                from .simple_judge import _validate_assertions

                _validate_assertions(
                    row, requirement=required[row["id"]].model_dump(),
                    world_fact_context=world_fact_context,
                )
            if ("comparison_gaps" in row) != (
                required[row["id"]].comparison_group is not None and "assertions" in row
            ):
                raise ValueError("comparison gaps must match the declared claim scoring group")
            if row["status"] == "not_applicable" and required[row["id"]].when is None:
                raise ValueError("an unconditional requirement cannot be not_applicable")
            seen.add(row["id"])
        by_id = {row["id"]: row for row in rows}
        return [
            {**by_id[item.id], "kind": "requirement", **_metadata(item)}
            for item in case.requirements
        ], judge_error
    except Exception as error:  # noqa: BLE001 -- a judge failure is an unknown obligation
        return (
            [
                _check(item.id, "unknown", "judge_error", kind="requirement", **_metadata(item))
                for item in case.requirements
            ],
            {"stage": "judge", "type": type(error).__name__},
        )


def validate_result_output(
    directory: Path, output: Path | None, run: dict | None = None
) -> Path:
    """Allow result JSON writes without replacing execution or judge evidence."""
    directory = Path(directory).resolve()
    destination = (
        Path(output) if output is not None else directory / "result.json"
    ).resolve()
    if destination.suffix.lower() != ".json":
        raise ValueError(
            "evaluation output must be a .json file; cannot overwrite execution evidence"
        )
    protected = {
        (directory / name).resolve()
        for name in ("run.json", "manifest.json", "runtime-outcome.json")
    }
    run = run or {}
    hashes = run.get("media_sha256", {})
    references = list(hashes) if isinstance(hashes, dict) else []
    turns = run.get("turns", [])
    if isinstance(turns, list):
        references.extend(
            turn.get(field)
            for turn in turns
            if isinstance(turn, dict)
            for field in ("caller_audio", "response_audio")
        )
    for relative in references:
        try:
            protected.add(_media_path(directory, relative))
        except (TypeError, ValueError):
            continue
    if destination in protected or any(
        destination.is_relative_to((directory / name).resolve())
        for name in ("audio", "agent", "evaluation", "input", "inputs")
    ):
        raise ValueError("evaluation output cannot overwrite execution evidence")
    if destination.exists():
        try:
            previous = json.loads(destination.read_bytes())
        except (OSError, ValueError):
            raise ValueError(
                "evaluation output cannot overwrite existing non-result evidence"
            ) from None
        if not isinstance(previous, dict) or previous.get("format") not in {
            "crmvoicebench-simple-result-v1",
            "crmvoicebench-simple-summary-v1",
        }:
            raise ValueError(
                "evaluation output cannot overwrite existing non-result evidence"
            )
    return destination


def _save_result(directory: Path, output: Path | None, run: dict, result: dict) -> None:
    destination = validate_result_output(directory, output, run)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate_run(
    directory: Path,
    *,
    judge: Judge | None = None,
    output: Path | None = None,
    criteria: Path | None = None,
) -> dict:
    """Evaluate saved evidence once; never invoke the agent or a CRM tool."""
    directory = Path(directory).resolve()
    validate_result_output(directory, output)
    run: dict = {}
    result: dict = {
        "format": "crmvoicebench-simple-result-v1",
        "status": "error",
        "passed": None,
        "execution_status": "unknown",
        "evidence_valid": False,
        "duration_seconds": None,
        "checks": [],
        "failed_checks": [],
        "scope": {
            "state": "declared CRM state checks",
            "audio": "actual response PCM WAV presence only; no semantic claim",
            "requirements": "declared requirements judged from recorded agent output, audio and CRM logs",
        },
    }
    try:
        raw = (directory / "run.json").read_bytes()
        result["run_sha256"] = hashlib.sha256(raw).hexdigest()
        parsed = json.loads(
            raw,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError("nonfinite JSON")
            ),
        )
        if not isinstance(parsed, dict):
            raise TypeError("run must be an object")
        run = parsed
        validate_result_output(directory, output, run)
        if run.get("format") != "crmvoicebench-simple-v1" or run.get("status") not in {
            "completed",
            "error",
        }:
            raise ValueError("unsupported saved run")
        case = Case.model_validate(run["case"])
        # A typed terminal outcome, or a hash-bound classification of a legacy
        # error, distinguishes a subject resource failure from a broken run.
        # Load it before any private-criteria projection changes the run object.
        runtime_outcome = load_runtime_outcome(directory, run)
        resource_limited = (
            runtime_outcome is not None
            and runtime_outcome["kind"] == "agent_resource_limit"
        )
        if runtime_outcome is not None:
            result["runtime_outcome"] = copy.deepcopy(runtime_outcome)
        authorization = getattr(judge, "speech_adjudication_authorization", None)
        if (directory / SIDECAR).exists() or authorization is not None:
            speech = load_speech_evidence(directory, run=run, adjudication_authorization=authorization)
            if speech is None or "speech_adjudications" not in speech:
                raise ValueError("missing authorized speech adjudication")
            result["speech_adjudications"] = copy.deepcopy(speech["speech_adjudications"])
        if criteria is not None:
            criteria = Path(criteria).resolve()
            criteria_raw = criteria.read_bytes()
            revised = Case.model_validate_json(criteria_raw)
            original_input = case.model_dump(
                mode="json", exclude=set(PRIVATE_SCORING_FIELDS) | {"turns"}
            )
            revised_input = revised.model_dump(
                mode="json", exclude=set(PRIVATE_SCORING_FIELDS) | {"turns"}
            )
            if _canonical(original_input) != _canonical(revised_input) or len(
                case.turns
            ) != len(revised.turns):
                raise ValueError("revised criteria changed execution inputs")
            for recorded, supplied in zip(case.turns, revised.turns, strict=True):
                if _canonical(recorded.model_dump(mode="json", exclude={"audio"})) != _canonical(
                    supplied.model_dump(mode="json", exclude={"audio"})
                ):
                    raise ValueError("revised criteria changed public turn inputs")
                actual = _media_path(directory, recorded.audio).read_bytes()
                proposed = (criteria.parent / supplied.audio).read_bytes()
                if actual != proposed:
                    raise ValueError("revised criteria changed caller audio")
            # Only private evaluation definitions change. The run, actor inputs, saved
            # speech and operations remain the original execution evidence.
            run = copy.deepcopy(run)
            revised_raw = json.loads(criteria_raw)
            run["case"]["checks"] = copy.deepcopy(revised_raw.get("checks", []))
            run["case"]["requirements"] = copy.deepcopy(revised_raw.get("requirements", []))
            if revised.world_facts:
                run["case"]["world_facts"] = copy.deepcopy(revised_raw["world_facts"])
            else:
                run["case"].pop("world_facts", None)
            case = Case.model_validate(run["case"])
            result["scoring_criteria"] = {
                "source_sha256": hashlib.sha256(criteria_raw).hexdigest(),
                "execution_inputs_unchanged": True,
                "checks": run["case"]["checks"],
                "requirements": run["case"]["requirements"],
                **({"world_facts": copy.deepcopy(run["case"]["world_facts"])}
                   if "world_facts" in run["case"] else {}),
            }
        duration = run["duration_seconds"]
        if (
            type(duration) not in {int, float}
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise ValueError("invalid duration")
        result.update(
            case_id=case.case_id,
            execution_status="agent_resource_limit" if resource_limited else run["status"],
            duration_seconds=duration,
        )
        checks = [
            {**_state_check(item, run["initial_state"], run["final_state"]), **_metadata(item)}
            for item in case.checks
        ]
        result["checks"] = checks
        media_checks, valid = _media(directory, run, case)
        result["evidence_valid"] = valid
        checks.extend(media_checks)
        if resource_limited:
            checks.append(_check(
                "__agent_resource_limit", "fail", "agent_resource_limit_exhausted",
                kind="agent_resource_limit", metric=None, task_required=True,
                runtime_outcome=copy.deepcopy(runtime_outcome),
            ))
        if case.calls and run["status"] == "completed":
            limited = [
                item["call_id"] for item in run["dialogue"]["calls"]
                if item["termination"] == "turn_limit"
            ]
            # The runner budget is a stopping rule, not a business objective.
            # Keep the real termination diagnostic; declared outcome/policy
            # requirements determine success at that observed stopping point.
            checks.append(_check(
                "__dialogue_completion", "fail" if limited else "pass",
                "turn_limit_reached" if limited else "all_calls_ended",
                kind="dialogue_completion", metric=None, task_required=False,
                calls_at_limit=limited,
            ))
        judgment: dict = {}
        requirements, judge_error = _requirements(
            run, directory, case, judge,
            valid and (run["status"] == "completed" or resource_limited), judgment,
        )
        if judgment:
            result["judgment"] = judgment
        checks.extend(requirements)
        if judge_error is not None:
            result["judge_error"] = judge_error
        if run["status"] == "error" and not resource_limited:
            error = run.get("error")
            result["error"] = {"stage": "execution", "type": "ExecutionError"}
            if isinstance(error, dict) and all(
                isinstance(error.get(key), str) for key in ("stage", "type")
            ):
                result["error"] = {key: error[key] for key in ("stage", "type")}
        elif not valid:
            result["error"] = {"stage": "evidence", "type": "InvalidSavedEvidence"}
            result["reason"] = "invalid_saved_evidence"
        else:
            if resource_limited and run.get("error") is not None:
                # Retain the original bounded diagnostic without presenting
                # a known subject failure as an evaluator/transport ERROR.
                error = run["error"]
                if isinstance(error, dict) and all(
                    isinstance(error.get(key), str) for key in ("stage", "type")
                ):
                    result["execution_error"] = {key: error[key] for key in ("stage", "type")}
            result["status"] = _status([row for row in checks if row["task_required"]])
            result["passed"] = {"pass": True, "fail": False}.get(result["status"])
    except Exception as error:  # noqa: BLE001 -- save a bounded diagnostic, never arbitrary error text
        result["error"] = {"stage": "evaluation", "type": type(error).__name__}
        result["reason"] = "invalid_saved_evidence"
    result["failed_checks"] = [
        row["id"]
        for row in result["checks"]
        if row["status"] == "fail"
        or any(item["status"] == "fail" for item in row.get("assertions", []))
    ]
    result["unknown_checks"] = [
        row["id"]
        for row in result["checks"]
        if row["status"] == "unknown"
        or bool(row.get("evidence_gaps"))
        or any(item["status"] == "unknown" for item in row.get("assertions", []))
    ]
    result["metrics"] = case_metrics(
        result["checks"],
        execution_status=result["execution_status"],
        evidence_valid=result["evidence_valid"] and "error" not in result,
    )
    # Completion and coverage use the same metric reducer as summaries and the
    # release checker. Whole-case rows need no intermediate claim projection.
    result["unknown_checks"] = result["metrics"]["coverage"]["unknown_ids"]
    if result["metrics"]["coverage"]["integrity_errors"]:
        result["unknown_checks"] = [*result["unknown_checks"], "__metric_integrity"]
    if result["status"] != "error":
        result["status"] = result["metrics"]["task_success"]["status"]
        result["passed"] = {"pass": True, "fail": False}.get(result["status"])
    _save_result(directory, output, run, result)
    return result
