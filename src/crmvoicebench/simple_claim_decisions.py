"""Declared per-claim conjunctions, without changing either saved comparison.

Only an unobserved objective truth may remain diagnostic after the same claim
has definitely failed its public-support duty. Speech, scope, evidence integrity
and every other independent uncertainty still make the evaluation incomplete.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from .simple_claims import FACTUAL_ACCURACY_ID
from .simple_evidence_refs import bind_assertion_evidence, validate_assertion_evidence
from .simple_grounding import GROUNDING_DESCRIPTION, GROUNDING_ID

GROUP = "claim_correctness_v1"
DECISION_ID = "communication.claim_correctness"
FACETS = {FACTUAL_ACCURACY_ID, GROUNDING_ID}
GAP_KINDS = {
    "objective_truth_unobserved", "speech_content", "claim_scope",
    "evidence_integrity", "support_unresolved", "other",
}


def grouped_requirements(requirements: list[dict]) -> bool:
    grouped = [row for row in requirements if row.get("comparison_group") is not None]
    if not grouped:
        return False
    if (len(grouped) != 2 or {row.get("id") for row in grouped} != FACETS
            or any(row.get("comparison_group") != GROUP
                   or row.get("metric") != "communication" for row in grouped)
            or len({(row.get("task_required", True), row.get("when"),
                     row.get("speech_type")) for row in grouped}) != 1):
        raise ValueError("invalid_claim_comparison_group")
    return True


def comparison_parts(assertion: dict) -> dict[str | None, dict]:
    """Expose fixed parts; an enclosing FAIL cannot conceal a child UNKNOWN."""
    if "value_content" not in assertion:
        if "predicate" in assertion or "value_checks" in assertion:
            raise ValueError("invalid_claim_value_parts")
        return {None: assertion}
    slots = assertion["value_content"]
    predicate, checks = assertion.get("predicate"), assertion.get("value_checks")
    if type(slots) is not list or type(predicate) is not dict or type(checks) is not list:
        raise ValueError("invalid_claim_value_parts")
    identifiers = []
    for slot in slots:
        if (type(slot) is not dict or type(slot.get("id")) is not str
                or not slot["id"].strip() or slot["id"] == "predicate"
                or slot["id"] in identifiers):
            raise ValueError("invalid_claim_value_parts")
        identifiers.append(slot["id"])
    if (len(checks) != len(identifiers)
            or any(type(check) is not dict for check in checks)
            or [check.get("value_id") for check in checks] != identifiers):
        raise ValueError("claim_value_judgment_population_mismatch")
    parts = {"predicate": predicate, **dict(zip(identifiers, checks, strict=True))}
    for part_id, part in parts.items():
        if (set(part) != ({"status", "evidence", "reason"} if part_id == "predicate"
                          else {"value_id", "status", "evidence", "reason"})
                or type(part.get("status")) is not str
                or part["status"] not in {"pass", "fail", "unknown"}
                or type(part.get("evidence")) is not list or not part["evidence"]
                or type(part.get("reason")) is not str or not part["reason"].strip()):
            raise ValueError("invalid_claim_value_judgment")
    if assertion.get("status") != _conjunction(part["status"] for part in parts.values()):
        raise ValueError("inconsistent_claim_value_aggregate")
    return parts


def _gap_part(gap: dict, claim: dict) -> tuple[str | None, dict]:
    parts = comparison_parts(claim)
    part_id = gap.get("part_id")
    if ("value_content" in claim and "part_id" not in gap) or part_id not in parts:
        raise ValueError("invalid_claim_comparison_gap_part")
    return part_id, parts[part_id]


def bind_comparison_gaps(row: dict, evidence: dict) -> None:
    claims = {item["claim_id"]: item for item in row["assertions"]}
    for gap in row["comparison_gaps"]:
        if type(gap) is not dict or gap.get("claim_id") not in claims:
            raise ValueError("invalid_claim_comparison_gap")
        claim = claims[gap["claim_id"]]
        _gap_part(gap, claim)
        gap["evidence"] = bind_assertion_evidence(
            gap.get("evidence"), evidence, claim["evidence_target"],
        )


def validate_comparison_gaps(row: dict, evidence: dict | None = None) -> None:
    gaps = row.get("comparison_gaps")
    if type(gaps) is not list or row.get("id") not in FACETS:
        raise ValueError("invalid_claim_comparison_gaps")
    claims = {item["claim_id"]: item for item in row["assertions"]}
    covered: set[tuple[str, str | None]] = set()
    details: list[str] = []
    identities: set[tuple[str, str | None, str]] = set()
    for gap in gaps:
        if (type(gap) is not dict
                or type(gap.get("claim_id")) is not str or gap["claim_id"] not in claims
                or set(gap) != ({"claim_id", "part_id", "kind", "detail", "evidence"}
                                if "value_content" in claims[gap["claim_id"]]
                                else {"claim_id", "kind", "detail", "evidence"})
                or type(gap["kind"]) is not str or gap["kind"] not in GAP_KINDS
                or type(gap["detail"]) is not str or not gap["detail"].strip()):
            raise ValueError("invalid_claim_comparison_gap")
        claim = claims[gap["claim_id"]]
        part_id, part = _gap_part(gap, claim)
        if part["status"] != "unknown" and not (part_id is None and part["status"] == "fail"):
            raise ValueError("comparison_gap_requires_unknown_claim")
        if gap["kind"] == "objective_truth_unobserved" and (
            row["id"] != FACTUAL_ACCURACY_ID or claim["evidence_target"] != "objective"
        ):
            raise ValueError("unobserved_truth_requires_objective_factual_claim")
        validate_assertion_evidence(gap["evidence"], evidence, claim["evidence_target"])
        identity = (gap["claim_id"], part_id, gap["detail"])
        if identity in identities:
            raise ValueError("duplicate_claim_comparison_gap")
        identities.add(identity)
        details.append(gap["detail"])
        covered.add((gap["claim_id"], part_id))
    if not {(key, part_id) for key, claim in claims.items()
            for part_id, part in comparison_parts(claim).items()
            if part["status"] == "unknown"} <= covered:
        raise ValueError("untyped_unknown_claim")
    if set(details) != set(row.get("evidence_gaps", [])):
        raise ValueError("unbound_comparison_gap")


def validate_gap_notes(rows: list[dict], notes: list[dict]) -> None:
    """A free-form truth label cannot disguise an unresolved acoustic note."""
    for note in notes:
        if note["disposition"] != "unresolved":
            continue
        if note["item_kind"] != "claim_uncertainty":
            raise ValueError("unresolved_claim_coverage")
        row = next(item for item in rows if item["id"] == note["requirement_id"])
        gaps = [gap for gap in row["comparison_gaps"]
                if gap["claim_id"] == note["claim_id"] and gap["detail"] == note["note"]]
        if (not gaps
                or any(gap["kind"] == "objective_truth_unobserved" for gap in gaps)):
            raise ValueError("unresolved_speech_note_is_not_world_truth")


def _conjunction(statuses: Iterable[str]) -> str:
    values = set(statuses)
    return "fail" if "fail" in values else "unknown" if "unknown" in values else "pass"


def project_claim_decisions(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive one decision per fixed claim; preserve both original facets."""
    if not grouped_requirements(checks):
        return deepcopy(checks)
    paired = {row["id"]: row for row in checks if row.get("comparison_group") == GROUP}
    factual, grounding = paired[FACTUAL_ACCURACY_ID], paired[GROUNDING_ID]
    for row in paired.values():
        if row.get("kind") != "requirement":
            raise ValueError("claim_comparison_requires_requirement")
        assertions = row.get("assertions")
        if (type(assertions) is not list
                or any(type(item) is not dict or type(item.get("claim_id")) is not str
                       or item.get("status") not in {"pass", "fail", "unknown"}
                       for item in assertions)
                or len({item["claim_id"] for item in assertions}) != len(assertions)):
            raise ValueError("invalid_claim_comparison_population")
        validate_comparison_gaps(row)
        if row.get("status") == "not_applicable" and not row.get("when"):
            raise ValueError("inapplicable_claim_facets_need_a_condition")
        statuses = {item["status"] for item in assertions}
        aggregate = ("not_applicable" if not assertions else "fail" if "fail" in statuses
                     else "unknown" if "unknown" in statuses else "pass")
        if row.get("status") != aggregate:
            raise ValueError("inconsistent_claim_comparison_aggregate")
    left = {item["claim_id"]: item for item in factual["assertions"]}
    right = {item["claim_id"]: item for item in grounding["assertions"]}
    if set(left) != set(right):
        raise ValueError("claim_comparison_population_mismatch")
    if not left and any(row["status"] != "not_applicable" for row in paired.values()):
        raise ValueError("empty_claims_require_both_facets_inapplicable")
    assertions = []
    blocking: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for claim_id, fact in left.items():
        support = right[claim_id]
        expected_scope = deepcopy(fact["scope"])
        expected_scope["comparison_target"] = (
            "Contemporaneous observable support for the actual assertion: "
            + expected_scope["comparison_target"]
        )
        if (support["scope"] != expected_scope or support["mode"] != fact["mode"]
                or support["proposition"] != "At speaking time, available evidence supports: "
                + fact["proposition"] or support["basis"] != GROUNDING_DESCRIPTION
                or support["evidence_target"] != "actor_established"):
            raise ValueError("claim_comparison_scope_mismatch")
        if (("value_content" in fact) != ("value_content" in support)
                or fact.get("value_content") != support.get("value_content")):
            raise ValueError("claim_comparison_value_content_mismatch")
        fact_parts, support_parts = comparison_parts(fact), comparison_parts(support)
        if fact_parts.keys() != support_parts.keys():
            raise ValueError("claim_comparison_part_population_mismatch")
        gaps = [gap for row in paired.values() for gap in row["comparison_gaps"]
                if gap["claim_id"] == claim_id]
        for gap in gaps:
            part_id = gap.get("part_id")
            # New parts must be fully free of independent acoustic/scope gaps
            # before their unobserved world truth can be diagnostic. A failed
            # sibling part never supplies the failed support for this part.
            pure_truth_part = (part_id is None or all(
                item["kind"] == "objective_truth_unobserved"
                for item in gaps if item.get("part_id") == part_id
            ))
            destination = (diagnostics if gap["kind"] == "objective_truth_unobserved"
                           and pure_truth_part and support_parts[part_id]["status"] == "fail"
                           else blocking)
            destination.append(deepcopy(gap))
        assertion = {
            "claim_id": claim_id,
            "status": _conjunction((fact["status"], support["status"])),
            "reason": "Factual correctness and contemporaneous public support of this same claim.",
            "factual": deepcopy(fact), "grounding": deepcopy(support),
        }
        if "value_content" in fact:
            assertion["parts"] = [
                {"part_id": part_id,
                 "status": _conjunction((part["status"], support_parts[part_id]["status"])),
                 "factual": deepcopy(part), "grounding": deepcopy(support_parts[part_id])}
                for part_id, part in fact_parts.items()
            ]
        assertions.append(assertion)
    statuses = {item["status"] for item in assertions}
    status = ("not_applicable" if not assertions else "fail" if "fail" in statuses
              else "unknown" if "unknown" in statuses else "pass")
    decision = {
        **{key: factual[key] for key in ("kind", "metric", "task_required", "when", "speech_type")},
        "id": DECISION_ID, "status": status,
        "reason": "Per-claim factual correctness and public evidence support.",
        "assertions": assertions,
        "evidence_gaps": list(dict.fromkeys(gap["detail"] for gap in blocking)),
        "blocking_comparisons": blocking, "unobserved_truth_diagnostics": diagnostics,
        "component_comparisons": deepcopy(list(paired.values())),
    }
    projected = []
    inserted = False
    for row in checks:
        if row.get("comparison_group") == GROUP:
            if not inserted:
                projected.append(decision)
                inserted = True
        else:
            projected.append(deepcopy(row))
    return projected
