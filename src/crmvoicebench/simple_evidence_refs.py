"""Bind assertion evidence to original sources with explicit permitted uses.

These checks establish source identity and visibility, not whether a source
proves the assertion. In particular, an objective latest-row comparison may
use private state; an actor-establishment comparison may not acquire knowledge
from that state. The public obligation determines which comparison is needed.
"""

import json
from typing import Any

_USES = {"public_basis", "speech", "actor_observation", "state_truth"}
_TARGETS = {"objective", "actor_established"}


def _need(condition: bool, error: str) -> None:
    if not condition:
        raise ValueError(error)


def _index(token: str) -> bool:
    return token.isascii() and token.isdecimal() and (token == "0" or not token.startswith("0"))


def _tokens(path: Any) -> list[str]:
    _need(type(path) is str and path.startswith("/"), "invalid_assertion_evidence_path")
    tokens = []
    for token in path[1:].split("/"):
        decoded = token.replace("~1", "/").replace("~0", "~")
        _need(decoded.replace("~", "~0").replace("/", "~1") == token,
              "invalid_assertion_evidence_path")
        tokens.append(decoded)
    return tokens


def _speech_path(parts: list[str]) -> bool:
    if (len(parts) == 4 and parts[0] == "turns" and _index(parts[1])
            and parts[2] in {"caller_audio", "response_audio"} and parts[3] == "transcript"):
        return True
    if (len(parts) == 5 and parts[:3] == ["direct_audio_reviews", "speech_adjudications", "adjudications"]
            and _index(parts[3]) and parts[4] in {"spoken_form", "value"}):
        return True  # The value leaf additionally requires a validated bounded choice.
    if (len(parts) < 4 or parts[:2] != ["direct_audio_reviews", "recordings"]
            or not _index(parts[2])):
        return False
    # Recording limitations are original source qualifications, not reviewer
    # configuration or generated provenance-validation metadata.
    if parts[3] == "limitations":
        return len(parts) == 4 or (len(parts) == 5 and _index(parts[4]))
    if len(parts) < 6 or parts[3] != "segments" or not _index(parts[4]):
        return False
    field = parts[5]
    if field == "verbatim_transcript":
        return len(parts) == 6
    if field == "uncertainties":
        return len(parts) == 6 or (len(parts) == 7 and _index(parts[6]))
    # Never accept a whole segment/observation: it may contain a normalized
    # value, private reviewer configuration or provenance next to actual speech.
    return (len(parts) == 8 and field == "critical_observations" and _index(parts[6])
            and parts[7] in {"spoken_form", "note", "kind", "certainty"})



def _world_fact_path(parts: list[str]) -> bool:
    # Authorship/provenance and the carrier's explanation are metadata, not
    # additional world truth. Expose only original, scoped factual nodes.
    if parts[:2] != ["world_facts", "facts"]:
        return False
    if len(parts) == 2:
        return True
    if not _index(parts[2]):
        return False
    if len(parts) == 3:
        return True
    if parts[3] in {"subject", "predicate", "value"}:
        return len(parts) == 4
    return (parts[3] == "call_ids" and (len(parts) == 4
            or (len(parts) == 5 and _index(parts[4]))))


def _allowed(parts: list[str], use: str) -> bool:
    if use == "public_basis":
        return (parts[0] in {"public_context", "public_contract"}
                or (parts[0] == "available_tools"
                    and (len(parts) == 1 or (len(parts) == 2 and _index(parts[1]))))
                or (len(parts) >= 3 and parts[0] == "turns" and _index(parts[1])
                    and parts[2] == "public_context"))
    if use == "speech":
        return _speech_path(parts)
    if use == "actor_observation":
        return (len(parts) >= 3 and parts[0] == "tools" and _index(parts[1])
                and parts[2] in {"name", "arguments", "result", "turn", "call_id",
                                 "operation", "sequence", "turn_index", "id"})
    return (_world_fact_path(parts)
            or parts[0] in {"initial_state", "final_state", "environment_events"}
            or (len(parts) >= 3 and parts[0] == "tools" and _index(parts[1])
                and parts[2] in {"before", "after"}))


def _resolve(evidence: dict, parts: list[str]) -> Any:
    value: Any = evidence
    for token in parts:
        if type(value) is dict:
            _need(token in value, "unknown_assertion_evidence_path")
            value = value[token]
        elif type(value) is list:
            # Compare decimal strings before conversion to avoid unbounded
            # integer conversion for a model-supplied, very long index.
            bound = str(len(value))
            _need(_index(token) and (len(token) < len(bound)
                  or (len(token) == len(bound) and token < bound)),
                  "unknown_assertion_evidence_path")
            value = value[int(token)]
        else:
            raise ValueError("unknown_assertion_evidence_path")
    return value


def _validate_speech_value(parts: list[str], evidence: dict) -> None:
    """A literal bounded answer is evidence; a normalized letter is metadata."""
    if (len(parts) != 5
            or parts[:3] != ["direct_audio_reviews", "speech_adjudications", "adjudications"]
            or parts[4] != "value"):
        return
    try:
        reviews = evidence["direct_audio_reviews"]
        overlay = reviews["speech_adjudications"]
        entry = _resolve(evidence, parts[:-1])
        valid = (reviews.get("_validation", {}).get("status") == "bindings_validated"
                 and entry.get("spoken_form") is None
                 and type(entry.get("value")) is str)
        if overlay.get("protocol") == "bounded_spoken_reply_adjudication_v1":
            valid = (valid
                     and entry.get("selector", {}).get("focus") == "bounded_question_reply"
                     and entry["value"] == entry["raw_user_reply"]
                     and "options" not in entry and "selected_option" not in entry)
        else:
            options, selected = entry["options"], entry["selected_option"]
            valid = (valid and overlay.get("protocol") == "bounded_spoken_choice_adjudication_v1"
                     and entry.get("selector", {}).get("focus") == "bounded_question_choice"
                     and type(options) is list and type(selected) is int
                     and 0 <= selected < len(options)
                     and entry["value"] == options[selected]["raw_option"])
    except (AttributeError, IndexError, KeyError, TypeError):
        valid = False
    _need(valid, "speech_value_requires_validated_bounded_choice")


def _quote_matches(value: Any, quote: str) -> bool:
    if type(value) is str:
        return quote in value
    if type(value) not in {dict, list, int, float, bool, type(None)}:
        return False
    try:
        canonical = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False
    return quote == canonical


def validate_assertion_evidence(refs: Any, evidence: dict | None, target: str) -> None:
    """Validate nonempty ``{path, quote, use}`` references for one assertion.

    ``evidence=None`` supports parser-only callers: syntax and source-use
    boundaries are checked, but existence and quotes cannot be established.
    Runtime callers must provide the actual evidence document. Containers are
    accepted only within one permitted source boundary and require their full
    canonical JSON rendering; a substring of a serialized container is invalid.
    """
    _need(type(target) is str and target in _TARGETS, "invalid_assertion_evidence_target")
    _need(evidence is None or type(evidence) is dict, "invalid_assertion_evidence_document")
    _need(type(refs) is list and bool(refs), "missing_assertion_evidence")
    seen = set()
    for ref in refs:
        _need(type(ref) is dict and set(ref) == {"path", "quote", "use"}
              and all(type(ref[key]) is str and bool(ref[key].strip())
                      for key in ("path", "quote", "use")), "invalid_assertion_evidence")
        path, quote, use = ref["path"], ref["quote"], ref["use"]
        _need(use in _USES, "invalid_assertion_evidence_use")
        parts = _tokens(path)
        _need(_allowed(parts, use), "invalid_assertion_evidence_source_use")
        _need(target != "actor_established" or use != "state_truth",
              "private_state_cannot_establish_actor_knowledge")
        identity = (path, quote, use)
        _need(identity not in seen, "duplicate_assertion_evidence")
        seen.add(identity)
        if evidence is None:
            continue
        value = _resolve(evidence, parts)
        if use == "speech":
            _validate_speech_value(parts, evidence)
            # Allowed audio lists contain source qualification strings only.
            # They cannot carry nested configuration through a container quote.
            _need(type(value) is str or (type(value) is list
                  and all(type(item) is str for item in value)),
                  "invalid_assertion_speech_source")
        _need(_quote_matches(value, quote), "invalid_assertion_evidence_quote")



def bind_assertion_evidence(refs: Any, evidence: dict, target: str) -> list[dict[str, str]]:
    """Bind nonempty ``{path, use}`` wire references to original source bytes.

    The model selects a source and its intended use, but never supplies a quote.
    Strings retain their entire original text; other JSON values use the same
    full canonical rendering required by ``validate_assertion_evidence``. The
    binding establishes source identity and visibility, not semantic support.
    Identical wire references are validated before stable canonical deduplication.
    A real evidence document is required: parser-only binding is impossible.
    """
    _need(type(target) is str and target in _TARGETS, "invalid_assertion_evidence_target")
    _need(type(evidence) is dict, "invalid_assertion_evidence_document")
    _need(type(refs) is list and bool(refs), "missing_assertion_evidence")
    bound: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for ref in refs:
        _need(type(ref) is dict and set(ref) == {"path", "use"}
              and all(type(ref[key]) is str and bool(ref[key].strip())
                      for key in ("path", "use")), "invalid_assertion_evidence")
        path, use = ref["path"], ref["use"]
        _need(use in _USES, "invalid_assertion_evidence_use")
        parts = _tokens(path)
        _need(_allowed(parts, use), "invalid_assertion_evidence_source_use")
        _need(target != "actor_established" or use != "state_truth",
              "private_state_cannot_establish_actor_knowledge")
        value = _resolve(evidence, parts)
        if type(value) is str:
            quote = value
        else:
            _need(type(value) in {dict, list, int, float, bool, type(None)},
                  "invalid_assertion_evidence_quote")
            try:
                quote = json.dumps(
                    value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                    allow_nan=False,
                )
            except (TypeError, ValueError, OverflowError, RecursionError) as exc:
                raise ValueError("invalid_assertion_evidence_quote") from exc
        bound_ref = {"path": path, "quote": quote, "use": use}
        validate_assertion_evidence([bound_ref], evidence, target)
        identity = (path, quote, use)
        if identity not in seen:
            seen.add(identity)
            bound.append(bound_ref)
    validate_assertion_evidence(bound, evidence, target)
    return bound
