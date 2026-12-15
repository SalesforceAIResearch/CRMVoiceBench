"""Constrain provider output to the existing extraction and judgment contracts.

Schemas select the wire shape for the current stage and ledger protocol. The
existing parsers still establish source bindings, coverage, applicability and
verdict consistency; schema adherence does not establish semantic correctness.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from .simple_claim_decisions import FACETS, GAP_KINDS, grouped_requirements
from .simple_claims import (
    _CLAIM_FIELDS,
    _FACTUAL_WIRE_FIELDS,
    _RESPONSE_FIELDS,
    build_claim_evidence,
    claim_source_selection_enabled,
    whole_claim_enabled,
)
from .simple_evidence_refs import _TARGETS, _USES
from .simple_grounding import GROUNDING_ID, _tool_observation_turn
from .simple_note_evidence import note_evidence_catalog, note_source_selection_enabled
from .simple_value_content import (
    _PART_FIELDS,
    _SLOT_FIELDS,
    VALUE_WIRE_FIELDS,
    uses_value_content,
    value_content_enabled,
)

Schema = dict[str, Any]
_TEXT: Schema = {"type": "string", "pattern": r"\S"}
_INDEX: Schema = {"type": "integer", "minimum": 0}


def _enum(values: Iterable[str]) -> Schema:
    return {"type": "string", "enum": sorted(values)}


def _object(properties: dict[str, Schema], fields: set[str] | None = None) -> Schema:
    # Existing exported/internal field inventories remain authoritative. A
    # contract change cannot silently leave these request schemas behind.
    if fields is not None and set(properties) != fields:
        raise ValueError("judge_schema_contract_fields_mismatch")
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _array(items: Schema, *, nonempty: bool = False) -> Schema:
    return {"type": "array", "items": items, **({"minItems": 1} if nonempty else {})}


def _ref(name: str) -> Schema:
    return {"$ref": "#/$defs/" + name}


def _nullable(value: Schema) -> Schema:
    return {"anyOf": [value, {"type": "null"}]}


def _choice(variants: list[Schema]) -> Schema:
    return variants[0] if len(variants) == 1 else {"anyOf": variants}


def _format(name: str, schema: Schema, definitions: dict[str, Schema]) -> Schema:
    return {"type": "json_schema", "json_schema": {
        "name": name, "strict": True, "schema": {**schema, "$defs": definitions},
    }}


def _fit_claim_enum_limits(response_format: Schema) -> Schema:
    """Keep large source inventories within the provider's schema limits.

    Enum occurrences count separately even when Python reuses the same object.
    Only oversized schemas change: large string alternatives use a literal
    pattern, as the citation catalog already does. Local source membership,
    role and turn validation remain authoritative, including newline aliases.
    No observation is dropped and strict structured output stays enabled.
    """
    def enums(value: Any) -> list[Schema]:
        if isinstance(value, dict):
            return ([value] if "enum" in value else []) + [
                item for child in value.values() for item in enums(child)
            ]
        if isinstance(value, list):
            return [item for child in value for item in enums(child)]
        return []

    def oversized(item: Schema) -> bool:
        values = item["enum"]
        return (len(values) > 250 and all(type(v) is str for v in values)
                and sum(len(v) for v in values) > 15000)

    items = enums(response_format)
    if sum(len(item["enum"]) for item in items) <= 1000 and not any(map(oversized, items)):
        return response_format
    result = deepcopy(response_format)
    candidates = sorted(enums(result), key=lambda item: len(item["enum"]), reverse=True)
    for item in candidates:
        # Multiple paths can refer to the same generated schema node.
        if "enum" not in item:
            continue
        total = sum(len(node["enum"]) for node in enums(result))
        if total <= 1000 and not oversized(item):
            continue
        values = item["enum"]
        if item.get("type") != "string" or not all(type(v) is str for v in values):
            continue
        item["pattern"] = "^(?:" + "|".join(re.escape(v) for v in values) + ")$"
        del item["enum"]
    if sum(len(item["enum"]) for item in enums(result)) > 1000:
        raise ValueError("claim_schema_enum_limit_exceeded")
    return result


def claim_response_format(evidence: dict) -> Schema:
    """Select the declared extraction wire contract; parsers bind original data."""
    with_values = value_content_enabled(evidence)
    source_selection = claim_source_selection_enabled(evidence)
    source_id = (_enum(source["id"] for source in evidence["sources"])
                 if source_selection and evidence["sources"] else _TEXT)
    reference = {"source_id": source_id}
    if not source_selection:
        reference["quote"] = _TEXT
    definitions = {
        "speech_reference": _object(reference),
        "span": _object({**reference, "reason": _TEXT}),
        "scope": _object({
            "referent": _TEXT, "comparison_target": _TEXT,
            "anchors": _array(_ref("speech_reference"), nonempty=True),
        }),
    }
    claim = {
        "id": _TEXT, "turn_index": _INDEX, **reference,
        "proposition": _TEXT, "basis": _TEXT, "mode": _enum(("semantic", "characters")),
        "scope": _ref("scope"), "evidence_target": _enum(_TARGETS),
        "character_basis": _nullable(_ref("speech_reference")),
        "uncertainties": _array(_ref("speech_reference")),
    }
    response = {
        "turn_index": _INDEX, "claims": _array(_ref("claim")),
        "nonassertive_spans": _array(_ref("span")),
        "immaterial_spans": _array(_ref("span")),
        "coverage_issues": _array(_ref("speech_reference")),
    }
    if with_values:
        definitions["value_slot"] = _object({
            "id": _TEXT, "comparison_target": _TEXT,
            "sources": _array(_ref("speech_reference"), nonempty=True),
            "precision": _enum(("semantic", "expressed_elements", "complete_sequence")),
            "precision_basis": _array(_ref("speech_reference")),
        }, _SLOT_FIELDS)
        claim["value_content"] = {
            **_array(_ref("value_slot")),
            "description": (
                "Freeze material values actually expressed in this assertion, including "
                "dates, times, locations, identifiers and amounts. Empty only if no value "
                "was expressed. Input value_candidates lists optional audio observations; "
                "it is not an exhaustive value inventory. Extract values from the response "
                "speech even when value_candidates is empty."
            ),
        }
        response["observation_coverage"] = _array(_choice([
            _object({"candidate_id": _TEXT, "kind": _enum(("value_slot",)),
                     "claim_id": _TEXT, "value_id": _TEXT}),
            _object({"candidate_id": _TEXT,
                     "kind": _enum(("nonassertive_span", "immaterial_span", "coverage_issue")),
                     "span_index": _INDEX}),
        ]))
    fields = _CLAIM_FIELDS - ({"quote"} if source_selection else set())
    definitions["claim"] = _object(claim, fields | ({"value_content"} if with_values else set()))
    definitions["response"] = _object(
        response, _RESPONSE_FIELDS | ({"observation_coverage"} if with_values else set()),
    )
    # Match the parser's same-turn response boundary at generation time. Caller
    # speech and public context remain available as scope anchors, but cannot
    # become the assistant's spoken value or character-precision evidence.
    variants = []
    for turn in evidence["response_turns"]:
        spoken = [source["id"] for source in evidence["sources"]
                  if source["role"] == "response" and source["turn_index"] == turn
                  and source["kind"] in {"asr", "audio_transcript", "audio_spoken_form"}]
        suffix = f"{turn:04d}"
        spoken_reference = {**reference, "source_id": _enum(spoken) if spoken else _TEXT}
        definitions["response_speech_" + suffix] = _object(spoken_reference)
        same_turn_ref = _ref("response_speech_" + suffix)
        specific_claim = deepcopy(definitions["claim"])
        specific_claim["properties"].update(
            turn_index={"type": "integer", "enum": [turn]},
            source_id=spoken_reference["source_id"],
            character_basis=_nullable(same_turn_ref),
        )
        if with_values:
            specific_slot = deepcopy(definitions["value_slot"])
            specific_slot["properties"].update(
                sources=_array(same_turn_ref, nonempty=True),
                precision_basis=_array(same_turn_ref),
            )
            definitions["value_slot_" + suffix] = specific_slot
            specific_claim["properties"]["value_content"]["items"] = _ref("value_slot_" + suffix)
        definitions["claim_" + suffix] = specific_claim
        specific_response = deepcopy(definitions["response"])
        specific_response["properties"].update(
            turn_index={"type": "integer", "enum": [turn]},
            claims=_array(_ref("claim_" + suffix)),
            nonassertive_spans=_array(_object({**spoken_reference, "reason": _TEXT})),
            immaterial_spans=_array(_object({**spoken_reference, "reason": _TEXT})),
        )
        if not spoken:
            for field in ("claims", "nonassertive_spans", "immaterial_spans"):
                specific_response["properties"][field]["maxItems"] = 0
        definitions["response_" + suffix] = specific_response
        variants.append(_ref("response_" + suffix))
    if variants:
        for unused in ("claim", "response", "value_slot", "span"):
            definitions.pop(unused, None)
    population = len(evidence["response_turns"])
    return _fit_claim_enum_limits(_format("claim_extraction", _object({"responses": {
        **_array(_choice(variants) if variants else _ref("response")),
        "minItems": population, "maxItems": population,
    }}), definitions))


def _pointer_token(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _public_nodes(value: Any, path: str) -> Iterable[str]:
    # Whole original nodes preserve context; empty strings cannot be bound as
    # evidence. This inventory follows source structure, never expected scores.
    if type(value) is not str or value.strip():
        yield path
    if type(value) is dict:
        for key, child in value.items():
            yield from _public_nodes(child, path + "/" + _pointer_token(key))
    elif type(value) is list:
        for index, child in enumerate(value):
            yield from _public_nodes(child, path + "/" + str(index))


def assertion_evidence_catalog(
    evidence: dict, *, speaking_turn: int | None = None,
) -> dict[str, list[str]]:
    """Inventory existing neutral source nodes within each citation boundary.

    Structured tool and state facts remain whole original nodes. Speech exposes
    literal source text and qualifications, never normalized values or reviewer
    configuration. A timed inventory also enforces actual observation metadata.
    The local binders independently check existence, use, and speaking time.
    """
    paths: dict[str, set[str]] = {use: set() for use in _USES}

    def add(use: str, path: str, value: Any) -> None:
        if type(value) is not str or value.strip():
            paths[use].add(path)

    def visible(row: dict, key: str) -> bool:
        return speaking_turn is None or (
            type(row.get(key)) is int and 0 <= row[key] <= speaking_turn
        )

    def text(path: str, value: Any) -> None:
        if type(value) is str and value.strip():
            paths["speech"].add(path)

    def text_list(path: str, value: Any) -> None:
        if type(value) is str:
            text(path, value)
        elif type(value) is list and all(type(item) is str for item in value):
            paths["speech"].add(path)
            for index, item in enumerate(value):
                text(path + "/" + str(index), item)

    if "public_context" in evidence:
        paths["public_basis"].update(_public_nodes(evidence["public_context"], "/public_context"))
    if "public_contract" in evidence:
        contract = evidence["public_contract"]
        add("public_basis", "/public_contract", contract)
        if type(contract) is dict:
            for key, value in contract.items():
                path = "/public_contract/" + _pointer_token(key)
                add("public_basis", path, value)
                if type(value) is dict:
                    for field, child in value.items():
                        add("public_basis", path + "/" + _pointer_token(field), child)
                elif type(value) is list:
                    for index, child in enumerate(value):
                        add("public_basis", path + "/" + str(index), child)
    if "available_tools" in evidence:
        tools = evidence["available_tools"]
        add("public_basis", "/available_tools", tools)
        if type(tools) is list:
            for index, tool in enumerate(tools):
                add("public_basis", f"/available_tools/{index}", tool)
    for index, turn in enumerate(evidence.get("turns", [])):
        if not visible(turn, "index"):
            continue
        path = f"/turns/{index}"
        if "public_context" in turn:
            paths["public_basis"].update(_public_nodes(turn["public_context"], path + "/public_context"))
        for role in ("caller_audio", "response_audio"):
            text(path + f"/{role}/transcript", (turn.get(role) or {}).get("transcript"))
    observed = {"name", "arguments", "result", "turn", "call_id", "operation",
                "sequence", "turn_index", "id"}
    for index, tool in enumerate(evidence.get("tools", [])):
        available = True
        if speaking_turn is not None:
            try:
                available = _tool_observation_turn(tool) <= speaking_turn
            except ValueError:
                available = False
        for key in observed & tool.keys() if available else ():
            add("actor_observation", f"/tools/{index}/{key}", tool[key])
        for key in {"before", "after"} & tool.keys():
            add("state_truth", f"/tools/{index}/{key}", tool[key])
    for key in ("initial_state", "final_state"):
        if key not in evidence:
            continue
        state = evidence[key]
        add("state_truth", "/" + key, state)
        if type(state) is not dict:
            continue
        for field, value in state.items():
            add("state_truth", f"/{key}/" + _pointer_token(field), value)
        tables = state.get("tables", {})
        if type(tables) is dict:
            for table, rows in tables.items():
                path = f"/{key}/tables/" + _pointer_token(table)
                add("state_truth", path, rows)
                if type(rows) is list:
                    for index, row in enumerate(rows):
                        add("state_truth", path + "/" + str(index), row)
                elif type(rows) is dict:
                    for identifier, row in rows.items():
                        add("state_truth", path + "/" + _pointer_token(identifier), row)
    if "environment_events" in evidence:
        events = evidence["environment_events"]
        add("state_truth", "/environment_events", events)
        if type(events) is list:
            for index, event in enumerate(events):
                path = f"/environment_events/{index}"
                add("state_truth", path, event)
                if type(event) is dict:
                    for key, value in event.items():
                        add("state_truth", path + "/" + _pointer_token(key), value)
    # These are private authored facts, never actor observations or public rules.
    # Business batches retain only requested-task-owner facts. Row validation
    # keeps other facts F-only. Provenance is not factual content.
    facts = (evidence.get("world_facts") or {}).get("facts", [])
    if facts:
        if all(type(fact) is dict for fact in facts):
            add("state_truth", "/world_facts/facts", facts)
        for index, fact in enumerate(facts):
            if type(fact) is not dict:
                continue
            path = f"/world_facts/facts/{index}"
            add("state_truth", path, fact)
            for field in ("subject", "call_ids", "predicate", "value"):
                if field in fact:
                    paths["state_truth"].update(_public_nodes(fact[field], path + "/" + field))
    recordings = (evidence.get("direct_audio_reviews") or {}).get("recordings", [])
    for index, recording in enumerate(recordings):
        if not visible(recording, "turn_index"):
            continue
        path = f"/direct_audio_reviews/recordings/{index}"
        text_list(path + "/limitations", recording.get("limitations"))
        for segment_index, segment in enumerate(recording.get("segments", [])):
            segment_path = path + f"/segments/{segment_index}"
            text(segment_path + "/verbatim_transcript", segment.get("verbatim_transcript"))
            text_list(segment_path + "/uncertainties", segment.get("uncertainties"))
            for observation_index, observation in enumerate(segment.get("critical_observations", [])):
                observation_path = segment_path + f"/critical_observations/{observation_index}"
                for key in ("spoken_form", "note", "kind", "certainty"):
                    text(observation_path + "/" + key, observation.get(key))
    adjudications = (evidence.get("direct_audio_reviews") or {}).get("speech_adjudications")
    if type(adjudications) is dict:
        for index, entry in enumerate(adjudications["adjudications"]):
            if visible(entry, "turn_index"):
                text(f"/direct_audio_reviews/speech_adjudications/adjudications/{index}/spoken_form",
                     entry.get("spoken_form"))
    return {use: sorted(values) for use, values in sorted(paths.items())}


def _path_pattern(paths: Iterable[str]) -> str:
    # A token trie shares prefixes without an unbounded descendant wildcard or
    # a provider-wide enum whose size grows with the source document.
    tree: dict = {}
    for path in paths:
        node = tree
        for token in path[1:].split("/"):
            node = node.setdefault(token, {})
        node[None] = {}

    def suffix(node: dict) -> str:
        children = ["/" + re.escape(token) + suffix(child)
                    for token, child in node.items() if token is not None]
        if not children:
            return ""
        result = children[0] if len(children) == 1 else "(?:" + "|".join(children) + ")"
        return "(?:" + result + ")?" if None in node else result

    if not tree:
        raise ValueError("judge_schema_requires_evidence_sources")
    return "^(?:" + suffix(tree) + ")$"


def _assertion_evidence(
    *, target: str = "objective", evidence: dict | None = None,
    speaking_turn: int | None = None,
) -> Schema:
    if evidence is not None:
        catalog = assertion_evidence_catalog(evidence, speaking_turn=speaking_turn)
        variants = [
            _object({"path": {"type": "string", "pattern": _path_pattern(catalog[use])},
                     "use": _enum((use,))})
            for use in sorted(_USES)
            if catalog[use] and (target != "actor_established" or use != "state_truth")
        ]
        if not variants:
            raise ValueError("judge_schema_requires_evidence_sources")
        return _choice(variants)
    # Parser-only callers retain the generic source-use syntax. Production
    # requests above select existing neutral nodes; local checks remain strict.
    # Use ordinary anchors for provider compatibility; the local parser
    # also rejects invalid boundaries admitted by final-newline matching.
    index = r"(?:0|[1-9][0-9]*)"
    descendants = r"(?:/(?:[^~/]|~[01])*)*"
    patterns = {
        "public_basis": (
            rf"/(?:public_context|public_contract){descendants}"
            rf"|/available_tools(?:/{index})?|/turns/{index}/public_context{descendants}"
        ),
        "actor_observation": (
            rf"/tools/{index}/(?:name|arguments|result|turn|call_id|operation|sequence|turn_index|id)"
            rf"{descendants}"
        ),
        "state_truth": (
            rf"/(?:initial_state|final_state|environment_events){descendants}"
            rf"|/tools/{index}/(?:before|after){descendants}"
        ),
        "speech": (
            rf"/turns/{index}/(?:caller_audio|response_audio)/transcript"
            rf"|/direct_audio_reviews/recordings/{index}/(?:limitations(?:/{index})?"
            rf"|segments/{index}/(?:verbatim_transcript|uncertainties(?:/{index})?"
            rf"|critical_observations/{index}/(?:spoken_form|note|kind|certainty)))"
        ),
    }
    return _choice([
        _object({"path": {"type": "string", "pattern": rf"^(?:{patterns[use]})$"},
                 "use": _enum((use,))})
        for use in sorted(_USES & patterns.keys())
        if target != "actor_established" or use != "state_truth"
    ])


def _judgment_definitions(
    *, with_values: bool, interpretation: bool, evidence: dict | None = None,
) -> dict[str, Schema]:
    definitions = {
        "assertion_evidence": _assertion_evidence(evidence=evidence),
        "actor_assertion_evidence": _assertion_evidence(
            target="actor_established", evidence=evidence,
        ),
        "quoted_evidence": _object({"path": _TEXT, "quote": _TEXT}),
    }
    ordinary = []
    for target in sorted(_TARGETS):
        prefix = "actor_" if target == "actor_established" else ""
        part = {
            "status": _enum(("pass", "fail", "unknown")),
            "evidence": _array(_ref(prefix + "assertion_evidence"), nonempty=True),
            "reason": _TEXT,
        }
        ordinary.append(_object({
            "proposition": _TEXT, "basis": _TEXT,
            "mode": _enum(("semantic", "characters", "state", "procedure")),
            "actual": _TEXT, "expected": _TEXT, "evidence_target": _enum((target,)), **part,
            "reason": {**_TEXT, "description": (
                "Explain the decisive comparison at the complete public requirement's "
                "actual scope. If a verdict depends on satisfying a condition, identify "
                "the public meaning and actual evidence establishing the full same-target "
                "condition, rather than only completion of a necessary step. If it depends "
                "on a stored state, explain its public semantic relation to the actual duty "
                "or conveyed qualifier; field presence alone adds no claim or hidden gate."
            )},
        }))
        if with_values:
            definitions[prefix + "predicate"] = _object(part, _PART_FIELDS)
            definitions[prefix + "value_check"] = _object(
                {"value_id": _TEXT, **part}, _PART_FIELDS | {"value_id"},
            )
            assertion = {"claim_id": _TEXT, "predicate": _ref(prefix + "predicate"),
                         "value_checks": _array(_ref(prefix + "value_check"))}
            fields = VALUE_WIRE_FIELDS
        else:
            assertion = {"claim_id": _TEXT, **part}
            fields = _FACTUAL_WIRE_FIELDS
        if interpretation:
            assertion["contract_sha256"] = _TEXT
        definitions[prefix + "fixed_assertion"] = _object(
            assertion, fields | ({"contract_sha256"} if interpretation else set()),
        )
    definitions["ordinary_assertion"] = _choice(ordinary)
    return definitions


def _claim_target_array(
    definitions: dict[str, Schema], name: str, claims: list[dict], *, grounding: bool,
    evidence: dict,
) -> Schema:
    # Claim identity and target are already frozen. Enumerate only these two
    # visibility groups, never expected answers. Citation sources come from the
    # actual neutral catalog within the corresponding observation time.
    variants = []
    targets = ("actor_established",) if grounding else sorted(_TARGETS)
    groups = {(target, claim["turn_index"] if target == "actor_established" else None)
              for target in targets for claim in claims
              if grounding or claim["evidence_target"] == target}
    for target, turn in sorted(groups, key=lambda group: (group[0], group[1] or 0)):
        identifiers = [claim["id"] for claim in claims
                       if (grounding or claim["evidence_target"] == target)
                       and (turn is None or claim["turn_index"] == turn)]
        if not identifiers:
            continue
        prefix = "actor_" if target == "actor_established" else ""
        shape = definitions[prefix + name]
        if turn is not None:
            timed = f"actor_t{turn}_"
            definitions[timed + "assertion_evidence"] = _assertion_evidence(
                target=target, evidence=evidence, speaking_turn=turn,
            )

            def timed_refs(node: Any, timed: str = timed) -> Any:
                if isinstance(node, list):
                    return [timed_refs(child) for child in node]
                if not isinstance(node, dict):
                    return node
                result = {key: timed_refs(child) for key, child in node.items()}
                reference = node.get("$ref", "")
                if reference.startswith("#/$defs/actor_"):
                    original = reference.removeprefix("#/$defs/")
                    replacement = timed + original.removeprefix("actor_")
                    if replacement not in definitions:
                        definitions[replacement] = timed_refs(definitions[original])
                    result["$ref"] = "#/$defs/" + replacement
                return result

            shape = timed_refs(shape)
        variants.append({**shape, "properties": {
            **shape["properties"], "claim_id": _enum(identifiers),
        }})
    if not variants:
        return {**_array(_ref(name)), "maxItems": 0}
    result = _array(_choice(variants))
    if name == "fixed_assertion":
        result.update(minItems=len(claims), maxItems=len(claims))
    return result


def _ledger_issue() -> Schema:
    quoted = _array(_ref("quoted_evidence"), nonempty=True)
    precision = _object({
        "basis": quoted, "condition": quoted, "trigger": _array(_ref("quoted_evidence")),
        "applies": _enum(("applies", "not_triggered", "unresolved")),
    })
    return _object({
        "kind": _enum(("omitted_material_assertion", "unsupported_ledger_scope",
                       "precision_applicability_error", "unresolved_coverage")),
        "turn_index": _INDEX, "source_id": _TEXT, "quote": _TEXT,
        "predicate": _object({"basis": _TEXT, "mode": _enum(("semantic", "characters"))}),
        "related_claim_ids": _array(_TEXT), "evidence": quoted,
        "precision_applicability": _nullable(precision), "reason": _TEXT,
    })


def _note_disposition(*, grounding: bool, evidence: dict, definitions: dict[str, Schema]) -> Schema:
    note = {
        "item_kind": _enum(("claim_uncertainty", "coverage_issue")), "turn_index": _INDEX,
        "claim_id": _nullable(_TEXT), "note_index": _INDEX, "note": _TEXT,
        "disposition": _enum(("unresolved", "resolved", "immaterial")),
        "evidence": _array(_ref("quoted_evidence"), nonempty=True), "reason": _TEXT,
        "covered_by_ledger_paths": _array(_TEXT),
    }
    if grounding:
        note["requirement_id"] = _enum(FACETS)
    if note_source_selection_enabled(evidence):
        variants = []
        facets = sorted(FACETS) if grounding else ["communication.factual_accuracy"]
        for response in evidence["claim_ledger"]["responses"]:
            turn = response["turn_index"]
            groups = []
            for claim in response["claims"]:
                if claim["uncertainties"]:
                    groups.append(("claim_uncertainty", claim["id"], claim["evidence_target"]))
            if response["coverage_issues"]:
                groups.append(("coverage_issue", None, "actor_established"))
            catalogs = {}
            for facet in facets:
                for kind, identifier, factual_target in groups:
                    target = "actor_established" if facet == GROUNDING_ID else factual_target
                    coverage = kind == "coverage_issue"
                    key = (target, coverage)
                    if key not in catalogs:
                        catalogs[key] = note_evidence_catalog(
                            evidence, target=target, turn=turn, coverage=coverage,
                        )
                    catalog = catalogs[key]
                    reference = f"note_t{turn}_{target}_{'coverage' if coverage else 'claim'}_evidence"
                    if reference not in definitions:
                        refs = [_object({"path": {"type": "string", "pattern": _path_pattern(paths)},
                                         "use": _enum((use,))})
                                for use, paths in catalog.items() if paths]
                        if not refs:
                            raise ValueError("judge_schema_requires_note_evidence_sources")
                        definitions[reference] = _choice(refs)
                    properties = {**note, "item_kind": _enum((kind,)),
                                  "turn_index": {"type": "integer", "enum": [turn]},
                                  "claim_id": ({"type": "null"} if identifier is None
                                               else _enum((identifier,))),
                                  "evidence": _array(_ref(reference), nonempty=True)}
                    if grounding:
                        properties["requirement_id"] = _enum((facet,))
                    variants.append(_object(properties))
        if variants:
            return _choice(variants)
        # An empty note population is forbidden at the root array below. Keep
        # the unused definition quote-free as well, without inventing a source.
        note["evidence"] = _array(_assertion_evidence(), nonempty=True)
    return _object(note)


def judge_response_format(evidence: dict) -> Schema:
    """Use the actual declared requirements and fixed ledger's wire variants."""
    note_source_selection_enabled(evidence)
    requirements = evidence["requirements"]
    requirement_ids = [row["id"] for row in requirements]
    if (not requirements
            or any(type(identifier) is not str or not identifier.strip()
                   for identifier in requirement_ids)
            or len(set(requirement_ids)) != len(requirement_ids)):
        raise ValueError("judge_schema_requires_unique_requirement_ids")
    identifiers = set(requirement_ids)
    ledger = evidence.get("claim_ledger")
    with_values = ledger is not None and uses_value_content(ledger) and not whole_claim_enabled(evidence)
    definitions = _judgment_definitions(
        with_values=with_values, interpretation="source_interpretation" in evidence,
        evidence=evidence,
    )
    grouped = grouped_requirements(requirements)
    base = {"status": _enum(("pass", "fail", "unknown", "not_applicable")),
            "reason": _TEXT, "evidence_gaps": _array(_TEXT)}
    result_properties = {}
    ordinary = identifiers - FACETS if ledger is not None else identifiers
    conditional = {row["id"] for row in requirements
                   if type(row.get("when")) is str and row["when"].strip()}
    for eligible, statuses in (
        (ordinary - conditional, ("pass", "fail", "unknown")),
        (ordinary & conditional, ("pass", "fail", "unknown", "not_applicable")),
    ):
        for identifier in sorted(eligible):
            requirement = next(row for row in requirements if row["id"] == identifier)
            assertion_schema = deepcopy(definitions["ordinary_assertion"])
            description = requirement.get("description")
            if type(description) is str and description.strip():
                for variant in assertion_schema["anyOf"]:
                    variant["properties"]["expected"] = _enum((description,))
                    variant["properties"]["basis"] = _enum((description,))
            applicable = _object({
                "id": _enum((identifier,)), **base,
                "status": _enum(status for status in statuses if status != "not_applicable"),
                "assertions": {**_array(assertion_schema), "minItems": 1, "maxItems": 1},
            })
            if "not_applicable" in statuses:
                inapplicable = _object({
                    "id": _enum((identifier,)), **base, "status": _enum(("not_applicable",)),
                    "evidence_gaps": {**_array(_TEXT), "maxItems": 0},
                    "assertions": {**_array(assertion_schema), "maxItems": 0},
                })
                result_properties[identifier] = _choice([applicable, inapplicable])
            else:
                result_properties[identifier] = applicable
    if ledger is not None:
        claims = [claim for response in ledger["responses"] for claim in response["claims"]]
        if grouped:
            for target in sorted(_TARGETS):
                prefix = "actor_" if target == "actor_established" else ""
                gap = {"claim_id": _TEXT, "kind": _enum(GAP_KINDS), "detail": _TEXT,
                       "evidence": _array(_ref(prefix + "assertion_evidence"), nonempty=True)}
                if with_values:
                    gap["part_id"] = _TEXT
                definitions[prefix + "comparison_gap"] = _object(gap)
        for identifier in sorted(identifiers & FACETS):
            grounding = identifier == GROUNDING_ID
            fixed = {"id": _enum((identifier,)), **base, "assertions": _claim_target_array(
                definitions, "fixed_assertion", claims, grounding=grounding,
                evidence=evidence,
            )}
            if grouped:
                fixed["comparison_gaps"] = _claim_target_array(
                    definitions, "comparison_gap", claims, grounding=grounding,
                    evidence=evidence,
                )
            result_properties[identifier] = _object(fixed)
    if set(result_properties) != identifiers:
        raise ValueError("judge_schema_requires_requirements")
    root = {"results": _object(result_properties)}
    if ledger is not None:
        definitions["ledger_issue"] = _ledger_issue()
        definitions["note_disposition"] = _note_disposition(
            grounding=GROUNDING_ID in identifiers, evidence=evidence, definitions=definitions,
        )
        root["ledger_issues"] = _array(_ref("ledger_issue"))
        root["note_dispositions"] = _array(_ref("note_disposition"))
        if "active_grading_turns" in evidence:
            active = evidence["active_grading_turns"]
            if (type(active) is not list or not active
                    or any(type(turn) is not int or turn < 0 for turn in active)
                    or len(active) != len(set(active))
                    or not set(active) <= {row["turn_index"] for row in ledger["responses"]}):
                raise ValueError("judge_schema_requires_valid_active_turns")
            turns = {"type": "integer", "enum": sorted(active)}
            definitions["ledger_issue"]["properties"]["turn_index"] = turns
            if not note_source_selection_enabled(evidence):
                definitions["note_disposition"]["properties"]["turn_index"] = turns
            sources = [source["id"] for source in build_claim_evidence(evidence)["sources"]
                       if source["turn_index"] in active and source["role"] == "response"
                       and source["kind"] in {"asr", "audio_transcript", "audio_spoken_form"}]
            if sources:
                definitions["ledger_issue"]["properties"]["source_id"] = _enum(sources)
            else:
                root["ledger_issues"]["maxItems"] = 0
        if not any(response["coverage_issues"]
                   or any(claim["uncertainties"] for claim in response["claims"])
                   for response in ledger["responses"]):
            root["note_dispositions"]["maxItems"] = 0
    return _format("requirement_judgments", _object(root), definitions)
