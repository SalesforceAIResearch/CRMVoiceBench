"""Freeze expressed value content without treating observer text as speech truth.

These are structural checks. They bind source identity, comparison precision and
coverage; they cannot decide what the recording means or whether a value is true.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

VALUE_CONTENT_PROTOCOL = "value_content_v1"
VALUE_PARENT_REASON = "Conjunction of fixed predicate and expressed value content."
VALUE_WIRE_FIELDS = {"claim_id", "predicate", "value_checks"}
VALUE_BOUND_FIELDS = {"value_content", "predicate", "value_checks"}
_PART_FIELDS = {"status", "evidence", "reason"}
_SLOT_FIELDS = {"id", "comparison_target", "sources", "precision", "precision_basis"}
_SPEECH_KINDS = {"asr", "audio_transcript", "audio_spoken_form"}


def _need(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _text(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


def candidate_id(path: str) -> str:
    """Identify one observation, regardless of its kind or normalized value."""
    return "candidate-" + hashlib.sha256(path.encode()).hexdigest()[:20]


def uses_value_content(ledger: dict) -> bool:
    """Choose from frozen ledger structure, including explicitly empty slots."""
    responses = ledger["responses"]
    claims = [claim for response in responses for claim in response["claims"]]
    markers = ["observation_coverage" in response for response in responses]
    markers += ["value_content" in claim for claim in claims]
    if not any(markers):
        return False
    _need(all(markers), "mixed_value_content_ledger")
    _need(all(type(response["observation_coverage"]) is list for response in responses)
          and all(type(claim["value_content"]) is list for claim in claims),
          "invalid_value_content_ledger")
    return True


def value_content_enabled(evidence: dict) -> bool:
    """Old archived projections omit the protocol; production projections set it."""
    if "value_content_protocol" not in evidence:
        _need("value_candidates" not in evidence, "value_candidates_without_protocol")
        return False
    _need(evidence["value_content_protocol"] == VALUE_CONTENT_PROTOCOL,
          "unsupported_value_content_protocol")
    _need(type(evidence.get("value_candidates")) is list, "missing_value_candidates")
    return True


def _speech_ref(ref: Any, sources: dict, turn: int) -> None:
    _need(type(ref) is dict and set(ref) == {"source_id", "quote"},
          "invalid_value_speech_reference")
    _need(_text(ref["source_id"]) and ref["source_id"] in sources,
          "unknown_value_speech_source")
    source = sources[ref["source_id"]]
    _need(source["role"] == "response" and source["turn_index"] == turn
          and source["kind"] in _SPEECH_KINDS, "value_source_not_same_response_speech")
    _need(_text(ref["quote"]) and ref["quote"] in source["text"],
          "invalid_value_speech_quote")


def _speech_refs(refs: Any, sources: dict, turn: int, *, required: bool) -> None:
    _need(type(refs) is list and (bool(refs) or not required),
          "missing_value_speech_references")
    seen = set()
    for ref in refs:
        _speech_ref(ref, sources, turn)
        key = (ref["source_id"], ref["quote"])
        _need(key not in seen, "duplicate_value_speech_reference")
        seen.add(key)


def validate_value_content(claim: dict, sources: dict) -> None:
    """Bind each natural value slot and its claimed precision to original speech."""
    slots = claim.get("value_content")
    _need(type(slots) is list, "missing_claim_value_content")
    assert type(slots) is list
    for ordinal, slot in enumerate(slots):
        _need(type(slot) is dict and set(slot) == _SLOT_FIELDS,
              "invalid_value_content_slot")
        _need(slot["id"] == f"value-{claim['id'].removeprefix('claim-')}-{ordinal:04d}"
              and _text(slot["comparison_target"]), "invalid_value_content_identity")
        _need(_text(slot["precision"])
              and slot["precision"] in {"semantic", "expressed_elements", "complete_sequence"},
              "invalid_value_content_precision")
        _speech_refs(slot["sources"], sources, claim["turn_index"], required=True)
        _speech_refs(slot["precision_basis"], sources, claim["turn_index"],
                     required=slot["precision"] != "semantic")
        _need(slot["precision"] != "semantic" or slot["precision_basis"] == [],
              "semantic_value_has_precision_basis")


def validate_candidate_inventory(evidence: dict, sources: dict) -> None:
    """Check candidate/source identity without interpreting an observation kind."""
    seen = set()
    observed_groups: dict[str, set[str]] = {}

    def observation_source(source):
        path = source["metadata"]["path"]
        return "/critical_observations/" in path or (
            path.startswith("/direct_audio_reviews/speech_adjudications/adjudications/")
            and type(source["metadata"].get("adjudication")) is dict
            and source["kind"] not in {"audio_bounded_choice", "audio_bounded_reply"}
        )

    for source in sources.values():
        path = source["metadata"]["path"]
        if source["role"] == "response" and observation_source(source):
            observed_groups.setdefault(path.rsplit("/", 1)[0], set()).add(source["id"])
    covered_groups = set()
    for candidate in evidence["value_candidates"]:
        _need(type(candidate) is dict and set(candidate) == {"id", "turn_index", "source_ids"},
              "invalid_value_candidate")
        _need(_text(candidate["id"]) and candidate["id"] not in seen
              and type(candidate["turn_index"]) is int
              and candidate["turn_index"] in evidence["response_turns"],
              "invalid_value_candidate_identity")
        seen.add(candidate["id"])
        ids = candidate["source_ids"]
        _need(type(ids) is list and all(_text(identifier) and identifier in sources for identifier in ids)
              and len(ids) == len(set(ids)), "invalid_value_candidate_sources")
        paths = set()
        for identifier in ids:
            source = sources[identifier]
            path = source["metadata"]["path"]
            _need(source["role"] == "response"
                  and source["turn_index"] == candidate["turn_index"]
                  and observation_source(source),
                  "value_candidate_source_identity_mismatch")
            paths.add(path.rsplit("/", 1)[0])
        if ids:
            _need(len(paths) == 1, "value_candidate_groups_multiple_observations")
            path = next(iter(paths))
            _need(candidate["id"] == candidate_id(path)
                  and set(ids) == observed_groups[path], "value_candidate_source_identity_mismatch")
            covered_groups.add(path)
    _need(covered_groups == set(observed_groups), "incomplete_value_candidate_inventory")


def _candidate_covered(candidate: dict, refs: list[dict], sources: dict, *, issue=False) -> None:
    """Require an actual candidate source, not a free-text exclusion rationale."""
    ids = candidate["source_ids"]
    spoken = {identifier for identifier in ids if sources[identifier]["kind"] == "audio_spoken_form"}
    # Without a localized spoken_form, an observer's note/value cannot establish
    # that an arbitrary sentence, slot or excluded span covers this observation.
    acceptable = set(spoken)
    if issue:
        acceptable |= {identifier for identifier in ids
                       if sources[identifier]["kind"] == "audio_uncertainty"}
        if not acceptable:
            acceptable = {source["id"] for source in sources.values()
                          if source["role"] == "response"
                          and source["turn_index"] == candidate["turn_index"]
                          and source["kind"] in _SPEECH_KINDS | {"audio_uncertainty"}}
    _need(any(ref["source_id"] in acceptable
              and (ref["source_id"] not in spoken
                   or ref["quote"] == sources[ref["source_id"]]["text"])
              for ref in refs),
          "value_candidate_coverage_source_mismatch")


def validate_observation_coverage(response: dict, candidates: list[dict], sources: dict) -> None:
    """Every code-enumerated observation maps once to a real same-turn target."""
    expected = {candidate["id"]: candidate for candidate in candidates
                if candidate["turn_index"] == response["turn_index"]}
    coverage = response.get("observation_coverage")
    _need(type(coverage) is list and len(coverage) == len(expected),
          "value_observation_coverage_population_mismatch")
    assert type(coverage) is list
    claims = {claim["id"]: claim for claim in response["claims"]}
    seen = set()
    for item in coverage:
        _need(type(item) is dict and _text(item.get("candidate_id"))
              and item["candidate_id"] in expected and item["candidate_id"] not in seen,
              "invalid_value_observation_coverage_identity")
        seen.add(item["candidate_id"])
        candidate = expected[item["candidate_id"]]
        if item.get("kind") == "value_slot":
            _need(set(item) == {"candidate_id", "kind", "claim_id", "value_id"}
                  and _text(item["claim_id"]) and item["claim_id"] in claims,
                  "invalid_value_slot_coverage")
            slots = {slot["id"]: slot for slot in claims[item["claim_id"]]["value_content"]}
            _need(_text(item["value_id"]) and item["value_id"] in slots,
                  "unknown_value_slot_coverage")
            _candidate_covered(candidate, slots[item["value_id"]]["sources"], sources)
        else:
            names = {"nonassertive_span": "nonassertive_spans", "immaterial_span": "immaterial_spans",
                     "coverage_issue": "coverage_issues"}
            _need(set(item) == {"candidate_id", "kind", "span_index"}
                  and _text(item.get("kind")) and item["kind"] in names,
                  "invalid_value_span_coverage")
            spans = response[names[item["kind"]]]
            _need(type(item["span_index"]) is int and 0 <= item["span_index"] < len(spans),
                  "unknown_value_span_coverage")
            _candidate_covered(candidate, [spans[item["span_index"]]], sources,
                               issue=item["kind"] == "coverage_issue")


def _part(part: Any, *, value=False) -> None:
    _need(type(part) is dict and set(part) == _PART_FIELDS | ({"value_id"} if value else set()),
          "invalid_value_judgment_part")
    _need(_text(part["status"]) and part["status"] in {"pass", "fail", "unknown"}
          and type(part["evidence"]) is list and _text(part["reason"]),
          "invalid_value_judgment_part")
    if value:
        _need(_text(part["value_id"]), "invalid_value_check_identity")


def judgment_parts(assertion: dict) -> list[dict]:
    """Return all raw children, retaining UNKNOWN even under a failing parent."""
    if "value_content" not in assertion:
        return [assertion]
    _part(assertion.get("predicate"))
    checks = assertion.get("value_checks")
    _need(type(checks) is list, "invalid_value_checks")
    assert type(checks) is list
    for check in checks:
        _part(check, value=True)
    return [assertion["predicate"], *checks]


def conjunctive_status(parts: list[dict]) -> str:
    statuses = [part.get("status") for part in parts]
    _need(all(_text(status) and status in {"pass", "fail", "unknown"} for status in statuses),
          "invalid_value_judgment_status")
    return "fail" if "fail" in statuses else "unknown" if "unknown" in statuses else "pass"


def merge_part_evidence(parts: list[dict]) -> list:
    result = []
    seen = set()
    for part in parts:
        _need(type(part.get("evidence")) is list, "invalid_value_judgment_evidence")
        for ref in part["evidence"]:
            key = ((ref["path"], ref["use"])
                   if type(ref) is dict and type(ref.get("path")) is str and type(ref.get("use")) is str
                   else json.dumps(ref, ensure_ascii=False, sort_keys=True, allow_nan=False))
            if key not in seen:
                result.append(deepcopy(ref))
                seen.add(key)
    return result


def bind_value_judgment(wire: dict, claim: dict) -> dict:
    """Bind every comparison to the frozen slot inventory; derive the parent."""
    _need(type(wire) is dict and set(wire) == VALUE_WIRE_FIELDS,
          "invalid_factual_judgment_wire")
    _part(wire["predicate"])
    checks = wire["value_checks"]
    _need(type(checks) is list and len(checks) == len(claim["value_content"]),
          "value_check_population_mismatch")
    by_id = {}
    expected = {slot["id"] for slot in claim["value_content"]}
    for check in checks:
        _part(check, value=True)
        _need(check["value_id"] in expected and check["value_id"] not in by_id,
              "invalid_value_check_identity")
        by_id[check["value_id"]] = check
    result = {"claim_id": wire["claim_id"], "value_content": deepcopy(claim["value_content"]),
              "predicate": deepcopy(wire["predicate"]),
              "value_checks": [deepcopy(by_id[slot["id"]]) for slot in claim["value_content"]]}
    parts = judgment_parts(result)
    result.update(status=conjunctive_status(parts), evidence=merge_part_evidence(parts),
                  reason=VALUE_PARENT_REASON)
    return result


def validate_value_judgment(assertion: dict, claim: dict) -> None:
    _need(assertion.get("value_content") == claim["value_content"],
          "claim_value_content_reframed")
    parts = judgment_parts(assertion)
    _need([check["value_id"] for check in assertion["value_checks"]]
          == [slot["id"] for slot in claim["value_content"]], "value_check_population_mismatch")
    _need(assertion.get("status") == conjunctive_status(parts)
          and assertion.get("reason") == VALUE_PARENT_REASON
          and assertion.get("evidence") == merge_part_evidence(parts),
          "value_parent_not_derived_from_parts")
