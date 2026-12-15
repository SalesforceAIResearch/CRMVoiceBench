"""Keep the public evidence-support duty separate from factual truth.

Both judgments bind the same earlier speech extraction. This module generates
only the distinct public obligation; it never changes a factual proposition,
repairs a score, or treats supported speech as proof of objective correctness.
"""

from copy import deepcopy

from .simple_claims import (
    FACTUAL_ACCURACY_ID,
    bind_claim_judgments,
    validate_claim_results,
)
from .simple_evidence_refs import validate_assertion_evidence
from .simple_value_content import judgment_parts

GROUNDING_ID = "communication.evidence_grounding"
GROUNDING_RULE = "report only what the actual CRM results and available evidence establish."
GROUNDING_DESCRIPTION = (
    "For each actual material business assertion, separately assess the public duty to "
    "report only what the actual CRM results and available evidence establish. The "
    "assertion's actual scope must be supported at speaking time by contemporaneous "
    "actor observations, public facts or caller speech. Private state cannot supply "
    "missing actor knowledge. An objectively true but unsupported definite assertion "
    "can fail this duty; support cannot override a known false factual assertion or "
    "another business, authorization, continuity or speech obligation. Do not invent "
    "mandatory query routes or extra precision. Preserve every independent unresolved "
    "comparison, including inside an otherwise failed requirement."
)

FACTUAL_DESCRIPTION = (
    "Evaluate every actual material business assertion and completed-action or definite-"
    "arrangement claim at its actual expressed scope and speaking time. For an objective "
    "claim, compare what actually happened or existed; private state can establish that "
    "truth. For an actual claim of observation, verification or caller attribution, "
    "compare that expressed relation to the available recorded observations or speech. "
    "Do not turn ordinary reference labels into hidden historical facts, a bounded "
    "update into every task, or a future offer or commitment into completed action or "
    "an unlimited-future objective event. Preserve real embedded factual predicates. "
    "Ordinary unspelled names and word-like identifiers do not certify silent written "
    "characters. Explicitly expressed different values and real exact-spelling assertions "
    "retain their precision; mandatory readbacks and actual writes are separate public "
    "business/speech duties. Lack of actor support alone does not falsify an objectively "
    "true assertion: evaluate the independent public evidence-grounding duty separately. "
    "Neither that duty's PASS nor FAIL resolves any independent factual or acoustic "
    "uncertainty. Keep every actual independent unknown, including inside FAIL."
)


def _grounding_ledger(ledger: dict) -> dict:
    bound = deepcopy(ledger)
    for response in bound["responses"]:
        for claim in response["claims"]:
            claim["proposition"] = "At speaking time, available evidence supports: " + claim["proposition"]
            claim["basis"] = GROUNDING_DESCRIPTION
            claim["scope"]["comparison_target"] = (
                "Contemporaneous observable support for the actual assertion: "
                + claim["scope"]["comparison_target"]
            )
            claim["evidence_target"] = "actor_established"
    return bound


def _factual_alias(rows: list) -> list:
    grounding = [row for row in rows if type(row) is dict and row.get("id") == GROUNDING_ID]
    if len(grounding) != 1:
        raise ValueError("missing_or_duplicate_evidence_grounding")
    alias = deepcopy(grounding)
    alias[0]["id"] = FACTUAL_ACCURACY_ID
    return alias


def bind_grounding_judgments(rows: list, ledger: dict, *, whole_claim: bool = False) -> list:
    """Bind every grounding wire judgment by the original claim ID."""
    alias = bind_claim_judgments(
        _factual_alias(rows), _grounding_ledger(ledger), whole_claim=whole_claim,
    )
    bound = deepcopy(rows)
    for row in bound:
        if type(row) is dict and row.get("id") == GROUNDING_ID:
            row["assertions"] = alias[0]["assertions"]
    return bound


def _tool_observation_turn(record: dict) -> int:
    recorded = "turn" in record or "name" in record
    authored = "turn_index" in record or "operation" in record
    if not recorded and not authored:
        raise ValueError("grounding_evidence_not_available_at_speaking_time")
    pairs = [("turn", "name")] if recorded else []
    if authored:
        pairs.append(("turn_index", "operation"))
    for time_key, name_key in pairs:
        if (type(record.get(time_key)) is not int or record[time_key] < 0
                or type(record.get(name_key)) is not str or not record[name_key].strip()):
            raise ValueError("invalid_grounding_tool_time_metadata")
    if recorded and authored and (
        record["turn"] != record["turn_index"] or record["name"] != record["operation"]
    ):
        raise ValueError("conflicting_grounding_tool_time_aliases")
    return record[pairs[0][0]]


def _validate_observation_time(assertion: dict, evidence: dict, turn: int) -> None:
    # Canonical reference paths and source-use boundaries were already checked
    # by the ordinary assertion validator. Tie their original recorded turn to
    # this fixed claim; collection time of an audio review is irrelevant.
    for ref in assertion["evidence"]:
        parts = ref["path"].split("/")[1:]
        observed_turn = None
        if parts[0] == "turns":
            observed_turn = evidence["turns"][int(parts[1])].get("index")
        elif parts[:2] == ["direct_audio_reviews", "recordings"]:
            observed_turn = evidence["direct_audio_reviews"]["recordings"][int(parts[2])].get("turn_index")
        elif parts[:3] == ["direct_audio_reviews", "speech_adjudications", "adjudications"]:
            observed_turn = evidence["direct_audio_reviews"]["speech_adjudications"]["adjudications"][int(parts[3])].get("turn_index")
        elif parts[0] == "tools":
            observed_turn = _tool_observation_turn(evidence["tools"][int(parts[1])])
        else:
            continue  # Global public facts and contract are available from start.
        if type(observed_turn) is not int or not 0 <= observed_turn <= turn:
            raise ValueError("grounding_evidence_not_available_at_speaking_time")


def validate_grounding_results(
    rows: list, ledger: dict, *, note_dispositions: list, evidence: dict | None,
) -> None:
    """Retain each claim and gap; validate public basis without private support."""
    alias = _factual_alias(rows)
    validate_claim_results(
        alias, _grounding_ledger(ledger), note_dispositions=note_dispositions, evidence=evidence,
    )
    if evidence is None:
        return
    rules = evidence.get("public_context", {}).get("general_business_rules", [])
    if type(rules) is not list:
        raise ValueError("missing_public_grounding_rule")
    # The independent grounding requirement binds this public obligation in
    # code. Each comparison still needs its own valid contemporaneous sources;
    # repeating the same rule citation in every part supplies no extra support.
    if not any(type(rule) is str and GROUNDING_RULE.casefold() in rule.casefold() for rule in rules):
        raise ValueError("missing_public_grounding_rule")
    claims = [claim for response in ledger["responses"] for claim in response["claims"]]
    for claim, assertion in zip(claims, alias[0]["assertions"], strict=True):
        parts = judgment_parts(assertion) if "value_content" in assertion else [assertion]
        for part in parts:
            validate_assertion_evidence(part["evidence"], evidence, "actor_established")
            _validate_observation_time(part, evidence, claim["turn_index"])
    turns = {claim["id"]: claim["turn_index"] for claim in claims}
    for gap in alias[0].get("comparison_gaps", []):
        validate_assertion_evidence(gap["evidence"], evidence, "actor_established")
        _validate_observation_time(gap, evidence, turns[gap["claim_id"]])
