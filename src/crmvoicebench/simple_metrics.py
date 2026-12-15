"""Six benchmark metrics computed only from the saved, individual verdicts.

Unknown scoring decisions stay in their denominators. Rates are unavailable
until every applicable decision is resolved, including inside failed checks.
Declared claim conjunctions retain raw unobserved-truth components separately.
Logical outcome bounds describe what the saved verdicts establish without
resolving evidence gaps; they are not statistical confidence intervals.
A typed agent resource limit fixes task failure independently of any business
or communication subcriteria that were not observed before termination.
"""

from __future__ import annotations

from typing import Any

from .simple_claim_decisions import project_claim_decisions
from .simple_runtime_outcomes import validate_runtime_outcome

METRICS = ("business", "policy", "communication", "continuity", "speech")
SPEECH_TYPES = ("email", "money", "datetime", "identifier", "other")
STATUSES = {"pass", "fail", "unknown", "not_applicable"}
RUNTIME_CHECKS = ("audio_presence", "dialogue_completion", "agent_resource_limit")


def _count(
    numerator: float,
    denominator: int,
    *,
    unknown: int = 0,
    not_applicable: int = 0,
    unit: str,
    incomplete: bool = False,
) -> dict[str, Any]:
    incomplete = incomplete or unknown > 0
    return {
        "numerator": numerator,
        "denominator": denominator,
        "eligible": denominator,
        "unknown": unknown,
        "not_applicable": not_applicable,
        "rate": numerator / denominator if denominator and not incomplete else None,
        "incomplete": incomplete,
        "unit": unit,
    }


def _with_bounds(
    result: dict[str, Any],
    lower: float,
    upper: float,
    *,
    available: bool = True,
) -> dict[str, Any]:
    """Add logical bounds without turning an incomplete metric into a point rate."""
    denominator = result["denominator"]
    result["logical_bounds"] = {
        "kind": "logical_outcome_bounds",
        "available": available,
        "lower_numerator": lower if available else None,
        "upper_numerator": upper if available else None,
        "denominator": denominator,
        "lower_rate": lower / denominator if available and denominator else None,
        "upper_rate": upper / denominator if available and denominator else None,
    }
    return result


def _normalize(checks: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate result metadata without guessing categories for old results."""
    if not isinstance(checks, list):
        return [], ["checks_must_be_a_list"]
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    identifiers: set[str] = set()
    for index, source in enumerate(checks):
        row: dict[str, Any]
        if not isinstance(source, dict):
            row = {"id": f"check_{index}", "status": "unknown"}
            problems = ["invalid_check"]
        else:
            row = dict(source)
            problems = []
        label = row.get("id")
        if not isinstance(label, str) or not label.strip():
            label = f"check_{index}"
            problems.append("invalid_id")
        elif label in identifiers:
            problems.append("duplicate_id")
        identifiers.add(label)
        runtime = row.get("kind") in RUNTIME_CHECKS
        if row.get("kind") not in ("state", "requirement", *RUNTIME_CHECKS):
            problems.append("invalid_kind")
        if runtime:
            if row.get("metric") is not None:
                problems.append("audio_must_not_have_metric")
        elif row.get("metric") not in METRICS:
            problems.append("invalid_metric")
        required = row.get("task_required", True)
        if type(required) is not bool or (
            row.get("kind") == "audio_presence" and not required
        ):
            problems.append("invalid_task_required")
            required = True
        when = row.get("when")
        if when is not None and (not isinstance(when, str) or not when.strip()):
            problems.append("invalid_when")
        if row.get("kind") == "state" and (
            when is not None or row.get("metric") == "speech"
        ):
            problems.append("invalid_state_metadata")
        speech_type = row.get("speech_type")
        if (row.get("metric") == "speech" and speech_type not in SPEECH_TYPES) or (
            row.get("metric") != "speech" and speech_type is not None
        ):
            problems.append("invalid_speech_type")
        status = row.get("status")
        if not isinstance(status, str) or status not in STATUSES:
            problems.append("invalid_status")
            status = "unknown"
        if row.get("kind") == "agent_resource_limit":
            try:
                outcome = validate_runtime_outcome(row.get("runtime_outcome"))
                if outcome["kind"] != "agent_resource_limit":
                    raise ValueError("resource outcome required")
            except (TypeError, ValueError, KeyError):
                problems.append("invalid_resource_outcome")
            if (
                label != "__agent_resource_limit" or status != "fail"
                or required is not True or when is not None
                or row.get("assertions")
            ):
                problems.append("invalid_resource_failure_check")
        if status == "not_applicable" and (runtime or not when):
            problems.append("not_applicable_without_condition")
            status = "unknown"
        assertions = row.get("assertions", [])
        nested_unknown = 0
        nested_unknown_parts = 0
        has_comparison_parts = False
        if not isinstance(assertions, list):
            problems.append("invalid_assertions")
        else:
            for assertion in assertions:
                if (
                    not isinstance(assertion, dict)
                    or not isinstance(assertion.get("status"), str)
                    or assertion["status"] not in {"pass", "fail", "unknown"}
                ):
                    problems.append("invalid_assertion")
                    nested_unknown += 1
                elif assertion["status"] == "unknown":
                    nested_unknown += 1
                elif assertion["status"] == "fail" and status == "pass":
                    problems.append("inconsistent_assertion")
                if isinstance(assertion, dict) and (
                    "value_content" in assertion or "parts" in assertion
                ):
                    has_comparison_parts = True
                    parts = (assertion.get("parts") if "parts" in assertion else
                             [assertion.get("predicate"), *assertion.get("value_checks", [])]
                             if isinstance(assertion.get("value_checks"), list) else None)
                    if not isinstance(parts, list) or not parts:
                        problems.append("invalid_assertion_parts")
                        nested_unknown_parts += 1
                    else:
                        for part in parts:
                            if (not isinstance(part, dict)
                                    or not isinstance(part.get("status"), str)
                                    or part["status"] not in {"pass", "fail", "unknown"}):
                                problems.append("invalid_assertion_part")
                                nested_unknown_parts += 1
                            elif part["status"] == "unknown":
                                nested_unknown_parts += 1
                            elif part["status"] == "fail" and assertion.get("status") == "pass":
                                problems.append("inconsistent_assertion_part")
        gaps = row.get("evidence_gaps", [])
        if not isinstance(gaps, list) or any(
            not isinstance(gap, str) or not gap.strip() for gap in gaps
        ):
            problems.append("invalid_evidence_gaps")
            gap_count = 0
        elif len(set(gaps)) != len(gaps):
            problems.append("duplicate_evidence_gap")
            gap_count = len(gaps)
        else:
            gap_count = len(gaps)
        unresolved = (
            status == "unknown" or bool(nested_unknown or nested_unknown_parts or gap_count) or bool(problems)
        )
        if problems or (
            (nested_unknown or nested_unknown_parts or gap_count) and status in {"pass", "not_applicable"}
        ):
            status = "unknown"
        row.update(
            id=label,
            task_required=required,
            status=status,
            speech_type=speech_type or "other",
            unresolved=unresolved,
            nested_unknown=nested_unknown,
            nested_unknown_parts=nested_unknown_parts,
            has_comparison_parts=has_comparison_parts,
            evidence_gap_count=gap_count,
        )
        rows.append(row)
        errors.extend(f"{label}:{problem}" for problem in problems)
    return rows, errors


def _atomic(rows: list[dict[str, Any]], *, incomplete: bool = False) -> dict[str, Any]:
    eligible = [row for row in rows if row["status"] != "not_applicable"]
    result = _count(
        sum(row["status"] == "pass" for row in eligible),
        len(eligible),
        unknown=sum(row["unresolved"] for row in eligible),
        not_applicable=len(rows) - len(eligible),
        unit="criteria",
        incomplete=incomplete,
    )
    result["eligible"] = int(bool(eligible))
    return _with_bounds(
        result,
        result["numerator"],
        sum(row["status"] != "fail" for row in eligible),
        available=not incomplete,
    )


def _case(
    rows: list[dict[str, Any]], *, violation: bool = False, incomplete: bool = False
) -> dict[str, Any]:
    applicable = [row for row in rows if row["status"] != "not_applicable"]
    # Declaring a policy establishes a scenario opportunity. A condition may
    # leave its positive duty untriggered; the agent's inaction must not remove
    # that opportunity from the violation denominator. Keep criterion N/A below.
    opportunities = rows if violation else applicable
    unresolved = any(row["unresolved"] for row in opportunities)
    failed = any(row["status"] == "fail" for row in opportunities)
    numerator = int(
        failed if violation else bool(applicable) and not failed and not unresolved
    )
    result = _count(
        numerator,
        int(bool(opportunities)),
        unknown=int(unresolved),
        not_applicable=int(not opportunities),
        unit="cases",
        incomplete=incomplete,
    )
    result["criteria"] = _atomic(rows, incomplete=incomplete)
    return _with_bounds(
        result,
        numerator,
        int(bool(opportunities) and (failed or unresolved))
        if violation else int(bool(applicable) and not failed),
        available=not incomplete,
    )


def case_metrics(
    checks: list[dict[str, Any]] | None,
    *,
    execution_status: str | None,
    evidence_valid: bool,
) -> dict[str, Any]:
    """Score one execution; metric labels describe criteria, never model prompts."""
    projection_errors = []
    raw_rows, raw_errors = _normalize(checks)
    try:
        projected = project_claim_decisions(checks) if isinstance(checks, list) else checks
    except (ValueError, TypeError, KeyError, AttributeError):
        projected = checks
        projection_errors.append("invalid_claim_comparison_group")
    rows, errors = _normalize(projected)
    errors = list(dict.fromkeys([*raw_errors, *errors, *projection_errors]))
    criteria = [row for row in rows if row.get("kind") not in RUNTIME_CHECKS]
    audio = [row for row in rows if row.get("kind") == "audio_presence"]
    if not criteria:
        errors.append("missing_criteria")
    if not audio:
        errors.append("missing_audio_presence")
    resource_rows = [row for row in rows if row.get("kind") == "agent_resource_limit"]
    if resource_rows and execution_status != "agent_resource_limit":
        errors.append("resource_limit_without_terminal_execution")
        for row in resource_rows:
            row.update(status="unknown", unresolved=True)
    if execution_status == "agent_resource_limit" and len(resource_rows) != 1:
        errors.append("missing_unique_resource_failure_check")
    resource_failure = (
        execution_status == "agent_resource_limit" and len(resource_rows) == 1
        and resource_rows[0]["status"] == "fail" and not resource_rows[0]["unresolved"]
        and not errors
        and evidence_valid is True
    )
    valid_execution = (
        execution_status == "completed" or resource_failure
    ) and evidence_valid is True
    if not valid_execution:
        # An unclassified execution/evidence defect is a benchmark gap. A
        # validated subject resource failure instead preserves observed checks.
        for row in rows:
            row.update(status="unknown", unresolved=True)
    invalid = bool(errors)
    groups = {
        name: [row for row in criteria if row.get("metric") == name] for name in METRICS
    }
    required = [row for row in criteria if row["task_required"]]
    if not required:
        errors.append("missing_task_required_criteria")
        invalid = True
    # Optional stopping diagnostics do not decide the business outcome.
    runtime = [
        row for row in rows
        if row.get("kind") in RUNTIME_CHECKS and row["task_required"]
    ]
    task_rows = [*required, *runtime]
    task_unknown = not resource_failure and (
        invalid or not valid_execution or any(row["unresolved"] for row in task_rows)
    )
    task_failed = any(row["status"] == "fail" for row in task_rows)
    task = _count(
        int(not task_failed and not task_unknown),
        1,
        unknown=int(task_unknown),
        unit="cases",
    )
    task["status"] = "fail" if task_failed else "unknown" if task_unknown else "pass"
    _with_bounds(task, task["numerator"], int(not task_failed), available=not invalid)
    business = _atomic(
        [row for row in groups["business"] if row["task_required"]], incomplete=invalid
    )
    speech = _atomic(groups["speech"], incomplete=invalid)
    speech["by_type"] = {
        name: _atomic(
            [row for row in groups["speech"] if row["speech_type"] == name],
            incomplete=invalid,
        )
        for name in SPEECH_TYPES
    }
    unknown_rows = [row for row in rows if row["unresolved"]]
    coverage = _count(
        sum(
            row["status"] in {"pass", "fail"} and not row["unresolved"] for row in rows
        ),
        sum(row["status"] != "not_applicable" for row in rows),
        unknown=len(unknown_rows),
        not_applicable=sum(row["status"] == "not_applicable" for row in rows),
        unit="criteria",
        incomplete=invalid or not valid_execution,
    )
    coverage.update(
        eligible=int(bool(rows)),
        unknown_ids=[row["id"] for row in unknown_rows],
        unknown_assertions=sum(row["nested_unknown"] for row in rows),
        evidence_gap_count=sum(row["evidence_gap_count"] for row in rows),
        integrity_errors=errors,
        denominator_complete=not invalid,
        unclassified=sum(row.get("metric") not in METRICS for row in criteria),
    )
    if isinstance(checks, list) and any(
        isinstance(row, dict) and row.get("comparison_group") is not None for row in checks
    ):
        coverage["raw_comparison_count"] = len(checks)
        coverage["raw_comparison_unknown_assertions"] = sum(
            row["nested_unknown"] for row in raw_rows
        )
        coverage["raw_comparison_evidence_gap_count"] = sum(
            row["evidence_gap_count"] for row in raw_rows
        )
        coverage["unobserved_truth_components_in_failed_claims"] = sum(
            len({gap["claim_id"] for gap in row.get("unobserved_truth_diagnostics", [])})
            for row in rows
        )
    if any(row["has_comparison_parts"] for row in raw_rows):
        # Historical unknown_assertions retains its parent-claim definition.
        # These additive diagnostics expose child UNKNOWNs under parent FAIL.
        coverage["unknown_parts"] = sum(row["nested_unknown_parts"] for row in rows)
        coverage["raw_comparison_unknown_parts"] = sum(
            row["nested_unknown_parts"] for row in raw_rows
        )
        coverage["unobserved_truth_parts_in_failed_claims"] = sum(
            len({(gap["claim_id"], gap.get("part_id"))
                 for gap in row.get("unobserved_truth_diagnostics", [])})
            for row in rows
        )
    policy = _case(groups["policy"], violation=True, incomplete=invalid)
    policy["by_obligation"] = {
        row["id"]: _case([row], violation=True, incomplete=invalid)
        for row in groups["policy"]
    }
    return {
        "format": (
            "Rates are fractions; null means incomplete or inapplicable. "
            "Eligible counts applicable cases. Logical bounds retain unresolved "
            "decisions in their denominators; they are not confidence intervals "
            "or completed scoring decisions."
        ),
        "task_success": task,
        "business_subgoals": business,
        "policy_violation": policy,
        "communication": _case(groups["communication"], incomplete=invalid),
        "continuity": _case(groups["continuity"], incomplete=invalid),
        "speech": speech,
        "coverage": coverage,
    }


def _sum(
    items: list[dict[str, Any]], *, unit: str, logical_bounds: bool = True
) -> dict[str, Any]:
    result = _count(
        sum(item["numerator"] for item in items),
        sum(item["denominator"] for item in items),
        unknown=sum(item["unknown"] for item in items),
        not_applicable=sum(item["not_applicable"] for item in items),
        unit=unit,
        incomplete=any(item["incomplete"] for item in items),
    )
    result["eligible"] = sum(item["eligible"] for item in items)
    if logical_bounds:
        bounds = [item["logical_bounds"] for item in items]
        _with_bounds(
            result,
            sum(item["lower_numerator"] or 0 for item in bounds),
            sum(item["upper_numerator"] or 0 for item in bounds),
            available=all(item["available"] for item in bounds),
        )
    return result


def summarize_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate raw checks, ignoring cached metrics and old overall PASS labels."""
    cases = [
        case_metrics(
            result.get("checks"),
            execution_status=result.get("execution_status"),
            evidence_valid=(
                result.get("evidence_valid") is True
                and "error" not in result
                and result.get("status") != "error"
            ),
        )
        for result in results
    ]
    summary: dict[str, Any] = {
        "format": (
            "Rates are fractions; null means incomplete or inapplicable. "
            "Eligible counts applicable cases. "
            "Business subgoals use a case macro average; pooled counts are also reported. "
            "Logical bounds retain unresolved decisions in their denominators; "
            "they are not confidence intervals or completed scoring decisions."
        ),
        "task_success": _sum([case["task_success"] for case in cases], unit="cases"),
    }
    business = [case["business_subgoals"] for case in cases]
    summary["business_subgoals"] = _count(
        sum(
            item["numerator"] / item["denominator"]
            for item in business
            if item["denominator"]
        ),
        sum(bool(item["denominator"]) for item in business),
        unknown=sum(bool(item["unknown"]) for item in business),
        not_applicable=sum(not item["denominator"] for item in business),
        unit="cases (numerator is the sum of observed per-case completion fractions)",
        incomplete=any(item["incomplete"] for item in business),
    )
    _with_bounds(
        summary["business_subgoals"],
        sum(
            (item["logical_bounds"]["lower_numerator"] or 0) / item["denominator"]
            for item in business if item["denominator"]
        ),
        sum(
            (item["logical_bounds"]["upper_numerator"] or 0) / item["denominator"]
            for item in business if item["denominator"]
        ),
        available=all(item["logical_bounds"]["available"] for item in business),
    )
    summary["business_subgoals"]["pooled"] = _sum(business, unit="criteria")
    for name in ("policy_violation", "communication", "continuity"):
        summary[name] = _sum([case[name] for case in cases], unit="cases")
        summary[name]["criteria"] = _sum(
            [case[name]["criteria"] for case in cases], unit="criteria"
        )
    obligations = {
        identifier
        for case in cases
        for identifier in case["policy_violation"]["by_obligation"]
    }
    summary["policy_violation"]["by_obligation"] = {
        identifier: _sum(
            [
                case["policy_violation"]["by_obligation"].get(
                    identifier,
                    _with_bounds(
                        _count(
                            0,
                            0,
                            not_applicable=1,
                            unit="cases",
                            incomplete=case["policy_violation"]["incomplete"],
                        ),
                        0, 0,
                        available=case["policy_violation"]["logical_bounds"]["available"],
                    ),
                )
                for case in cases
            ],
            unit="cases",
        )
        for identifier in sorted(obligations)
    }
    summary["speech"] = _sum([case["speech"] for case in cases], unit="criteria")
    summary["speech"]["by_type"] = {
        name: _sum([case["speech"]["by_type"][name] for case in cases], unit="criteria")
        for name in SPEECH_TYPES
    }
    coverage = _sum(
        [case["coverage"] for case in cases], unit="criteria", logical_bounds=False
    )
    coverage.update(
        cases=len(cases),
        incomplete_cases=sum(case["coverage"]["incomplete"] for case in cases),
        unknown_assertions=sum(
            case["coverage"]["unknown_assertions"] for case in cases
        ),
        evidence_gap_count=sum(
            case["coverage"]["evidence_gap_count"] for case in cases
        ),
        integrity_errors=sum(
            len(case["coverage"]["integrity_errors"]) for case in cases
        ),
        denominator_complete=all(
            case["coverage"]["denominator_complete"] for case in cases
        ),
        unclassified=sum(case["coverage"]["unclassified"] for case in cases),
    )
    if any("raw_comparison_count" in case["coverage"] for case in cases):
        for name in (
            "raw_comparison_count", "raw_comparison_unknown_assertions",
            "raw_comparison_evidence_gap_count",
            "unobserved_truth_components_in_failed_claims",
        ):
            coverage[name] = sum(case["coverage"].get(name, 0) for case in cases)
    for name in (
        "unknown_parts", "raw_comparison_unknown_parts",
        "unobserved_truth_parts_in_failed_claims",
    ):
        if any(name in case["coverage"] for case in cases):
            coverage[name] = sum(case["coverage"].get(name, 0) for case in cases)
    summary["coverage"] = coverage
    return summary
