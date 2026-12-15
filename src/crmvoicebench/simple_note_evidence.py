"""Select original note evidence without asking a judge to copy its text.

Binding establishes identity, source use and visibility, never relevance or a
note's disposition. Old quote-bearing packets are not inputs to this binder.
"""

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from .simple_evidence_refs import (
    _allowed,
    _resolve,
    _tokens,
    _validate_speech_value,
    bind_assertion_evidence,
    validate_assertion_evidence,
)

NOTE_REFERENCE_PROTOCOL = "source_selection_v1"
_USES = {"public_basis", "speech", "actor_observation", "state_truth"}


def _need(condition: bool, error: str) -> None:
    if not condition:
        raise ValueError(error)


def note_source_selection_enabled(evidence: dict | None) -> bool:
    if evidence is None or "note_evidence_protocol" not in evidence:
        return False
    _need(evidence["note_evidence_protocol"] == NOTE_REFERENCE_PROTOCOL,
          "unsupported_note_evidence_protocol")
    return True


def _domain(parts: list[str], use: str) -> bool:
    if not _allowed(parts, use):
        return False
    if use == "public_basis":
        return (parts[0] in {"public_context", "public_contract"}
                or (parts[0] == "turns" and len(parts) >= 3 and parts[2] == "public_context"))
    if use == "state_truth":
        return parts[0] != "world_facts"  # This protocol does not widen note truth sources.
    if use == "speech" and parts[:2] == ["direct_audio_reviews", "recordings"]:
        # Original speech and source qualifications, not normalized values or
        # observation kind/certainty metadata, can bear a note comparison.
        return not (len(parts) == 8 and parts[5] == "critical_observations"
                    and parts[7] not in {"spoken_form", "note"})
    return True


def _primary(parts: list[str], use: str) -> bool:
    return use == "public_basis" or (use == "speech" and not (
        parts[:2] == ["direct_audio_reviews", "recordings"] and parts[3] == "limitations"
    ))


def _visibility(ref: dict, evidence: dict, target: str, turn: int) -> None:
    if target == "actor_established":
        # Imported at use time: grounding also validates the fixed claim ledger.
        from .simple_grounding import _validate_observation_time

        _validate_observation_time({"evidence": [ref]}, evidence, turn)


def validate_note_evidence(
    refs: Any, evidence: dict, target: str, turn: int, *, coverage: bool = False,
) -> None:
    """Validate canonical, full-string bindings under the explicit new protocol."""
    _need(note_source_selection_enabled(evidence), "note_source_selection_protocol_required")
    _need(type(turn) is int and turn >= 0, "invalid_note_evidence_turn")
    validate_assertion_evidence(refs, evidence, target)
    primary = False
    seen = set()
    for ref in refs:
        path, use = ref["path"], ref["use"]
        parts = _tokens(path)
        _need(_domain(parts, use), "invalid_note_evidence_source_use")
        _need(not coverage or use in {"public_basis", "speech"},
              "note_coverage_requires_original_source")
        leaf = _resolve(evidence, parts)
        _need(type(leaf) is str and bool(leaf.strip()) and ref["quote"] == leaf,
              "invalid_note_evidence_quote")
        _need((path, use) not in seen, "duplicate_note_evidence")
        seen.add((path, use))
        _visibility(ref, evidence, "actor_established" if coverage else target, turn)
        primary |= _primary(parts, use)
    _need(primary, "note_requires_original_speech_or_public_evidence")


def bind_note_evidence(
    refs: Any, evidence: dict, target: str, turn: int, *, coverage: bool = False,
) -> list[dict[str, str]]:
    """Bind quote-free selections, collapsing only identical wire references."""
    _need(note_source_selection_enabled(evidence), "note_source_selection_protocol_required")
    _need(type(refs) is list and bool(refs), "missing_note_disposition_evidence")
    seen = set()
    unique = []
    for ref in refs:
        _need(type(ref) is dict and set(ref) == {"path", "use"}
              and all(type(ref[key]) is str and bool(ref[key].strip()) for key in ("path", "use")),
              "invalid_note_evidence")
        identity = (ref["path"], ref["use"])
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(ref)
    bound = bind_assertion_evidence(unique, evidence, target)
    validate_note_evidence(bound, evidence, target, turn, coverage=coverage)
    return bound


def bind_note_dispositions(
    dispositions: Any, ledger: dict, evidence: dict, *, grounding: bool = False,
) -> list[dict]:
    """Bind a facet's notes; complete population/identity checks remain mandatory."""
    _need(type(dispositions) is list, "invalid_note_dispositions")
    claims = {claim["id"]: claim for response in ledger["responses"] for claim in response["claims"]}
    bound = deepcopy(dispositions)
    for note in bound:
        _need(type(note) is dict and note.get("item_kind") in {"claim_uncertainty", "coverage_issue"}
              and type(note.get("turn_index")) is int, "invalid_note_disposition")
        coverage = note["item_kind"] == "coverage_issue"
        if coverage:
            target = "actor_established"
        else:
            identifier = note.get("claim_id")
            _need(type(identifier) is str and identifier in claims
                  and claims[identifier]["turn_index"] == note["turn_index"],
                  "note_disposition_binding_mismatch")
            target = "actor_established" if grounding else claims[identifier]["evidence_target"]
        note["evidence"] = bind_note_evidence(
            note.get("evidence"), evidence, target, note["turn_index"], coverage=coverage,
        )
    return bound


def _leaves(value: Any, path: str) -> Iterable[tuple[str, str]]:
    if type(value) is str and value.strip():
        yield path, value
    elif type(value) is dict:
        for key, child in value.items():
            token = key.replace("~", "~0").replace("/", "~1")
            yield from _leaves(child, path + "/" + token)
    elif type(value) is list:
        for index, child in enumerate(value):
            yield from _leaves(child, path + "/" + str(index))


def note_evidence_catalog(
    evidence: dict, *, target: str, turn: int, coverage: bool = False,
) -> dict[str, list[str]]:
    """Inventory neutral existing string leaves inside each note-use boundary."""
    _need(note_source_selection_enabled(evidence), "note_source_selection_protocol_required")
    catalog: dict[str, list[str]] = {use: [] for use in sorted(_USES)}
    roots = {"public_context", "public_contract", "turns", "direct_audio_reviews", "tools",
             "initial_state", "final_state", "environment_events"}
    for root in sorted(roots & evidence.keys()):
        for path, _ in _leaves(evidence[root], "/" + root):
            parts = _tokens(path)
            for use, paths in catalog.items():
                if (not _domain(parts, use) or (coverage and use not in {"public_basis", "speech"})
                        or (target == "actor_established" and use == "state_truth")):
                    continue
                ref = {"path": path, "use": use}
                try:
                    if use == "speech":
                        _validate_speech_value(parts, evidence)
                    _visibility(ref, evidence, "actor_established" if coverage else target, turn)
                except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                    continue  # Invalid/missing time metadata never enters a timed catalog.
                paths.append(path)
    return catalog
