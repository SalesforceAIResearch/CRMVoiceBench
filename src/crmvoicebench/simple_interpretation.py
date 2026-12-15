"""Draft explicit input contract for one source-reviewed claim interpretation.

This module performs no I/O, model calls, retries, or scoring. Hashes bind bytes
and structures; reviewer declarations and typed labels do not prove semantic
correctness, independent/blind review, or human hearing. In particular, an echo
cannot prove that a free-text comparison reason obeyed the echoed scope.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from typing import Any, cast

from crmvoicebench.simple_claims import (
    build_claim_evidence,
    parse_claim_ledger,
    whole_claim_enabled,
)

FORMAT = "crmvoicebench-source-interpretation-v1"
FACTUAL_ID = "communication.factual_accuracy"
GROUNDING_ID = "communication.evidence_grounding"
_RELATIONS = {
    "caller_attribution", "world_fact", "completed_action", "current_handling",
    "actor_observation",
}
_MODALITIES = {"asserted", "conditional", "future_undertaking"}
_ROLES = {"referent_designator", "asserted_value"}
_PRECISION = {
    "semantic": "semantic_content", "expressed_elements": "expressed_components",
    "complete_sequence": "explicit_full_recital",
}
_ENVELOPE_FIELDS = {
    "format", "run_sha256", "source_evidence_sha256", "ledger_sha256", "ledger",
    "review", "claim_contracts",
}
_CONTRACT_FIELDS = {
    "claim_id", "relation_kind", "modality", "source_basis", "attribution_sources",
    "slots",
}
_SLOT_FIELDS = {"value_id", "role", "precision_target", "full_recital_basis"}
_SPEECH_KINDS = {"asr", "audio_transcript", "audio_spoken_form"}


def _need(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _text(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


def canonical_json_bytes(value: Any) -> bytes:
    """Canonical encoding used for all hashes in this draft, without newline."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _json(raw: bytes) -> Any:
    def pairs(items):
        value = {}
        for key, item in items:
            _need(key not in value, "duplicate_interpretation_json_key")
            value[key] = item
        return value

    def invalid(_value):
        raise ValueError("nonfinite_interpretation_json")

    _need(type(raw) is bytes, "interpretation_requires_explicit_bytes")
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
    canonical_json_bytes(value)
    return value


def _hash(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _claims(ledger: dict) -> list[dict]:
    return [claim for response in ledger["responses"] for claim in response["claims"]]


def _refs(
    refs: Any, sources: dict, claim: dict, *, role: str | None = None, nonempty=True,
) -> None:
    _need(type(refs) is list and (bool(refs) or not nonempty),
          "invalid_interpretation_source_basis")
    seen = set()
    for ref in refs:
        _need(type(ref) is dict and set(ref) == {"source_id", "quote"},
              "invalid_interpretation_source_reference")
        identifier, quote = ref["source_id"], ref["quote"]
        _need(_text(identifier) and identifier in sources and _text(quote),
              "unknown_interpretation_source")
        source = sources[identifier]
        _need(quote in source["text"], "unbound_interpretation_source_quote")
        turn = source["turn_index"]
        _need(turn is None or turn <= claim["turn_index"],
              "interpretation_uses_future_source")
        if role is not None:
            _need(source["role"] == role and source["kind"] in _SPEECH_KINDS,
                  "interpretation_source_role_mismatch")
            if role == "response":
                _need(turn == claim["turn_index"],
                      "interpretation_recital_requires_current_response")
        else:
            _need(
                (source["role"] == "response" and source["kind"] in _SPEECH_KINDS)
                or (source["role"] == "public_policy"
                    and source["kind"] in {"public_context", "public_contract"}),
                "interpretation_basis_requires_response_or_public_source",
            )
        key = (identifier, quote)
        _need(key not in seen, "duplicate_interpretation_source_reference")
        seen.add(key)


def _validate_contracts(contracts: Any, ledger: dict, projected: dict) -> None:
    claims = _claims(ledger)
    _need(type(contracts) is list and len(contracts) == len(claims),
          "interpretation_claim_coverage_mismatch")
    sources = {source["id"]: source for source in projected["sources"]}
    by_id = {claim["id"]: claim for claim in claims}
    seen = set()
    for contract in contracts:
        _need(type(contract) is dict and set(contract) == _CONTRACT_FIELDS,
              "invalid_interpretation_claim_contract")
        identifier = contract["claim_id"]
        _need(_text(identifier) and identifier in by_id and identifier not in seen,
              "interpretation_claim_identity_mismatch")
        seen.add(identifier)
        claim = by_id[identifier]
        _need(_text(contract["relation_kind"]) and contract["relation_kind"] in _RELATIONS
              and _text(contract["modality"]) and contract["modality"] in _MODALITIES,
              "invalid_interpretation_relation_or_modality")
        _refs(contract["source_basis"], sources, claim)
        _need({"source_id": claim["source_id"], "quote": claim["quote"]}
              in contract["source_basis"], "interpretation_missing_original_claim_basis")
        is_attribution = contract["relation_kind"] == "caller_attribution"
        if contract["relation_kind"] in {"caller_attribution", "actor_observation"}:
            _need(claim["evidence_target"] == "actor_established",
                  "interpretation_relation_evidence_target_conflict")
        _refs(contract["attribution_sources"], sources, claim, role="caller",
              nonempty=is_attribution)
        _need(is_attribution or contract["attribution_sources"] == [],
              "interpretation_unexpected_attribution_sources")
        slots = claim.get("value_content", [])
        typed_slots = contract["slots"]
        _need(type(typed_slots) is list and len(typed_slots) == len(slots),
              "interpretation_slot_coverage_mismatch")
        by_slot = {slot["id"]: slot for slot in slots}
        seen_slots = set()
        for typed in typed_slots:
            _need(type(typed) is dict and set(typed) == _SLOT_FIELDS,
                  "invalid_interpretation_slot_contract")
            value_id = typed["value_id"]
            _need(_text(value_id) and value_id in by_slot and value_id not in seen_slots,
                  "interpretation_slot_identity_mismatch")
            seen_slots.add(value_id)
            slot = by_slot[value_id]
            _need(_text(typed["role"]) and typed["role"] in _ROLES
                  and typed["precision_target"] == _PRECISION[slot["precision"]],
                  "interpretation_slot_precision_or_role_mismatch")
            recital = typed["precision_target"] == "explicit_full_recital"
            _refs(typed["full_recital_basis"], sources, claim, role="response",
                  nonempty=recital)
            _need(recital or typed["full_recital_basis"] == [],
                  "interpretation_unexpected_full_recital_basis")
            if recital:
                _need(all(ref in slot["precision_basis"] for ref in typed["full_recital_basis"]),
                      "interpretation_recital_basis_not_in_fixed_precision")


def load_source_interpretation(raw: bytes, *, run_sha256: str, evidence: dict) -> dict:
    """Validate an explicit sidecar against the actual saved run byte hash.

    The caller must compute run_sha256 from the original run.json bytes. There
    is no implicit lookup/cache and no extraction fallback on a rejected input.
    An accepted review can retain ledger uncertainties; it does not settle them.
    """
    fixed = _json(raw)
    _need(type(fixed) is dict and set(fixed) == _ENVELOPE_FIELDS
          and fixed["format"] == FORMAT, "invalid_source_interpretation")
    _need(_hash(run_sha256) and fixed["run_sha256"] == run_sha256,
          "interpretation_run_hash_mismatch")
    projected = build_claim_evidence(evidence)
    _need(fixed["source_evidence_sha256"] == canonical_sha256(projected),
          "interpretation_source_evidence_hash_mismatch")
    review = fixed["review"]
    _need(type(review) is dict
          and set(review) == {"reviewer_id", "reviewer_kind", "source_only", "status", "limitations"}
          and _text(review["reviewer_id"]) and _text(review["reviewer_kind"])
          and review["reviewer_kind"] in {"human", "agent"}
          and review["source_only"] is True and review["status"] == "accepted"
          and type(review["limitations"]) is list and bool(review["limitations"])
          and all(_text(item) for item in review["limitations"]),
          "invalid_interpretation_review_declaration")
    # Reuse the original parser's complete source/candidate/turn/slot validation.
    # A synthetic provider wrapper is local parsing only, not a provider request.
    wrapper = {"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": canonical_json_bytes(fixed["ledger"]).decode("utf-8"),
    }}]}
    ledger = parse_claim_ledger(canonical_json_bytes(wrapper), projected)
    _need(canonical_json_bytes(ledger) == canonical_json_bytes(fixed["ledger"]),
          "interpretation_requires_canonical_ledger")
    _need(fixed["ledger_sha256"] == canonical_sha256(ledger),
          "interpretation_ledger_hash_mismatch")
    _validate_contracts(fixed["claim_contracts"], ledger, projected)
    return deepcopy(fixed)


def comparison_targets(interpretation: dict) -> list[dict]:
    """Return frozen typed targets for a previously validated explicit input.

    Every echo binds the existing full claim (including its scope), all values,
    typed labels and source bases to this run/source/ledger. It is an identity
    check, not a machine proof about the meaning of comparison prose.
    """
    _need(interpretation["ledger_sha256"] == canonical_sha256(interpretation["ledger"]),
          "interpretation_ledger_hash_mismatch")
    contracts = {item["claim_id"]: item for item in interpretation["claim_contracts"]}
    claims = _claims(interpretation["ledger"])
    _need(len(contracts) == len(interpretation["claim_contracts"]) == len(claims)
          and set(contracts) == {claim["id"] for claim in claims},
          "interpretation_claim_coverage_mismatch")
    targets = []
    for claim in claims:
        target = {
            "run_sha256": interpretation["run_sha256"],
            "source_evidence_sha256": interpretation["source_evidence_sha256"],
            "ledger_sha256": interpretation["ledger_sha256"],
            "claim_id": claim["id"], "claim": deepcopy(claim),
            "contract": deepcopy(contracts[claim["id"]]),
        }
        targets.append({**target, "contract_sha256": canonical_sha256(target)})
    return targets


def _parts(assertion: dict, claim: dict, *, whole_claim: bool = False) -> list[dict]:
    slots = claim.get("value_content")
    if whole_claim or slots is None:
        return [assertion]
    predicate, values = assertion.get("predicate"), assertion.get("value_checks")
    _need(type(predicate) is dict and type(values) is list and len(values) == len(slots),
          "interpretation_judgment_slot_coverage_mismatch")
    predicate = cast(dict, predicate)
    values = cast(list[dict], values)
    seen = set()
    expected = {slot["id"] for slot in slots}
    for value in values:
        _need(type(value) is dict and _text(value.get("value_id"))
              and value["value_id"] in expected and value["value_id"] not in seen,
              "interpretation_judgment_slot_identity_mismatch")
        seen.add(value["value_id"])
    return [predicate, *values]


def _validate_caller_factual(parts: list[dict], contract: dict, projected: dict) -> None:
    sources = {source["id"]: source for source in projected["sources"]}
    public_sources = {source["metadata"]["path"]: source for source in sources.values()}
    designated_paths = {sources[ref["source_id"]]["metadata"]["path"]
                        for ref in contract["attribution_sources"]}
    for part in parts:
        refs = part.get("evidence")
        _need(type(refs) is list and bool(refs),
              "interpretation_caller_factual_missing_caller_evidence")
        refs = cast(list[dict], refs)
        matched = False
        for ref in refs:
            _need(type(ref) is dict and _text(ref.get("path"))
                  and ref["path"] in public_sources,
                  "interpretation_caller_factual_private_truth_forbidden")
            source = public_sources[ref["path"]]
            required_use = "public_basis" if source["role"] == "public_policy" else "speech"
            _need(ref.get("use") == required_use,
                  "interpretation_caller_factual_private_truth_forbidden")
            # Existing wire refs carry path/use only. The normal evidence binder
            # subsequently resolves that path and attaches its original value.
            matched |= ref["path"] in designated_paths and ref.get("use") == "speech"
        _need(matched, "interpretation_caller_factual_missing_caller_evidence")


def validate_interpretation_judgments(
    rows: list, interpretation: dict, *, evidence: dict,
) -> list:
    """Validate raw F/G identity and return a copy with only explicit echoes removed.

    Existing F/G validators must subsequently check their normal wire schemas,
    statuses, aggregation, source references and uncertainty handling. This
    helper never changes a status, reason, evidence item, order or other row.
    """
    fixed = load_source_interpretation(
        canonical_json_bytes(interpretation), run_sha256=interpretation["run_sha256"],
        evidence=evidence,
    )
    _need(type(rows) is list, "invalid_interpretation_judgments")
    targets = {target["claim_id"]: target for target in comparison_targets(fixed)}
    claims = {claim["id"]: claim for claim in _claims(fixed["ledger"])}
    projected = build_claim_evidence(evidence)
    requirements = evidence.get("requirements", [])
    _need(type(requirements) is list, "invalid_interpretation_requirements")
    facets = [FACTUAL_ID]
    if any(type(row) is dict and row.get("id") == GROUNDING_ID for row in requirements):
        facets.append(GROUNDING_ID)
    else:
        _need(not any(type(row) is dict and row.get("id") == GROUNDING_ID for row in rows),
              "interpretation_undeclared_grounding_facet")
    for requirement in facets:
        matches = [row for row in rows if type(row) is dict and row.get("id") == requirement]
        _need(len(matches) == 1, "interpretation_missing_or_duplicate_facet")
        assertions = matches[0].get("assertions")
        _need(type(assertions) is list and len(assertions) == len(claims),
              "interpretation_judgment_claim_coverage_mismatch")
        assertions = cast(list[dict], assertions)
        seen = set()
        for assertion in assertions:
            _need(type(assertion) is dict and _text(assertion.get("claim_id"))
                  and assertion["claim_id"] in targets and assertion["claim_id"] not in seen,
                  "interpretation_judgment_claim_identity_mismatch")
            identifier = assertion["claim_id"]
            seen.add(identifier)
            target = targets[identifier]
            _need(assertion.get("contract_sha256") == target["contract_sha256"],
                  "interpretation_judgment_contract_mismatch")
            parts = _parts(assertion, claims[identifier], whole_claim=whole_claim_enabled(evidence))
            if requirement == FACTUAL_ID and target["contract"]["relation_kind"] == "caller_attribution":
                _validate_caller_factual(parts, target["contract"], projected)
    clean = deepcopy(rows)
    for row in clean:
        if type(row) is dict and row.get("id") in {FACTUAL_ID, GROUNDING_ID}:
            for assertion in row["assertions"]:
                del assertion["contract_sha256"]
    return clean
