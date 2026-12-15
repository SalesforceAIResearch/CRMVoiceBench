"""Reversible display of unchanged private operation receipts.

Only snapshot receipt rows are projected. Tool arguments/results and the initial
and final states remain untouched, and array positions continue to be original
evidence positions. A key-only row inherits its complete value from the preceding
validated state; it is neither a new observation nor actor-visible evidence.
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from crmvoicebench.simple_evidence import build_chronology

TABLE = "idempotency_keys"


def _bytes(value: Any) -> bytes:
    # Keep number types, ordering, and all string values, including hostile text.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode()


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("wholecase_receipt_projection_" + message)


def _rows_by_key(rows: Any) -> dict[str, dict]:
    _need(type(rows) is list, "invalid_table")
    indexed = {}
    for row in rows:
        _need(type(row) is dict and type(row.get("key")) is str and bool(row["key"]),
              "invalid_key")
        _need(row["key"] not in indexed, "duplicate_key")
        indexed[row["key"]] = row
    return indexed


def _operations(document: dict) -> list[tuple[str, dict]]:
    """Read the exact indexed order, with no missing or repeated operation."""
    chronology = document.get("chronology")
    _need(type(chronology) is dict and chronology.get("status") == "complete"
          and type(chronology.get("turns")) is list, "incomplete_chronology")
    turns = document.get("turns")
    _need(type(turns) is list and len(turns) == len(chronology["turns"]),
          "incomplete_turn_population")
    expected = []
    for index, turn in enumerate(turns):
        _need(type(turn) is dict and turn.get("index") == index, "turn_order")
        timeline = chronology["turns"][index]
        _need(type(timeline) is dict and timeline.get("index") == index
              and timeline.get("call_id") == turn.get("call_id")
              and type(timeline.get("operations")) is list, "turn_index")
        local = []
        for source in ("environment_events", "tools"):
            entries = document.get(source)
            _need(type(entries) is list, "missing_operations")
            for number, operation in enumerate(entries):
                _need(type(operation) is dict, "invalid_operation")
                if operation.get("turn") == index:
                    local.append((f"/{source}/{number}", operation))
        _need([entry.get("evidence_ref") for entry in timeline["operations"]]
              == [ref for ref, _ in local], "operation_population_or_order")
        expected.extend(local)
    _need(len(expected) == len(document["tools"]) + len(document["environment_events"]),
          "unindexed_operation")
    return expected


def _validated_operations(document: dict) -> list[tuple[str, dict]]:
    """Recheck full archived snapshots, rather than trusting a status label."""
    operations = _operations(document)
    synthetic_run = {
        "format": "crmvoicebench-simple-v1", "status": "completed", "error": None,
        "case": {
            "turns": [{"call_id": turn.get("call_id")} for turn in document["turns"]],
            "environment_events": [entry.get("event") for entry in document["environment_events"]],
        },
        **{key: document[key] for key in (
            "turns", "tools", "environment_events", "initial_state", "final_state", "public_contract",
        )},
    }
    checked = build_chronology(synthetic_run)
    _need(checked.get("status") == "complete"
          and _bytes(checked["turns"]) == _bytes(document["chronology"]["turns"]),
          "unvalidated_snapshot_chain")
    snapshots = [document["initial_state"], document["final_state"]]
    snapshots.extend(operation[side] for _, operation in operations for side in ("before", "after"))
    for snapshot in snapshots:
        _rows_by_key(snapshot["tables"][TABLE])
    return operations


def _at(document: dict, reference: str) -> dict:
    source, index = reference[1:].split("/")
    return document[source][int(index)]


def _expanded_snapshot(snapshot: dict, inherited: dict) -> dict:
    _need(type(snapshot) is dict and set(snapshot) == set(inherited)
          and type(snapshot.get("tables")) is dict
          and set(snapshot["tables"]) <= set(inherited["tables"]), "invalid_snapshot")
    result = deepcopy(inherited)
    for key, value in snapshot.items():
        if key != "tables":
            result[key] = deepcopy(value)
    for table, rows in snapshot["tables"].items():
        if table == TABLE:
            previous = _rows_by_key(inherited["tables"][TABLE])
            _rows_by_key(rows)
            restored = []
            for row in rows:
                if set(row) == {"key"}:
                    _need(row["key"] in previous, "unbound_inheritance")
                    restored.append(deepcopy(previous[row["key"]]))
                else:
                    restored.append(deepcopy(row))
            result["tables"][table] = restored
        else:
            result["tables"][table] = deepcopy(rows)
    return result


def expand_receipt_projection(displayed: dict) -> dict:
    """Restore projected receipt fields using only the displayed state chain.

    Ordinary unchanged-table omissions stay omitted in the returned display.
    A separate complete-state reconstruction is checked against chronology and
    final_state, so references cannot silently borrow a future receipt value.
    """
    restored = deepcopy(displayed)
    complete = deepcopy(displayed)
    current = deepcopy(displayed["initial_state"])
    for reference, operation in _operations(displayed):
        for side in ("before", "after"):
            snapshot = operation[side]
            expanded = _expanded_snapshot(snapshot, current)
            if TABLE in snapshot["tables"]:
                _at(restored, reference)[side]["tables"][TABLE] = deepcopy(expanded["tables"][TABLE])
            _at(complete, reference)[side] = expanded
            current = expanded
    _validated_operations(complete)
    return restored


def project_unchanged_receipts(evidence: dict, displayed: dict) -> dict:
    """Fail open to the original display unless exact reconstruction is proven."""
    result = deepcopy(displayed)
    try:
        for reference, operation in _validated_operations(evidence):
            before = _rows_by_key(operation["before"]["tables"][TABLE])
            after = _rows_by_key(operation["after"]["tables"][TABLE])
            unchanged = {key for key in before.keys() & after.keys()
                         if _bytes(before[key]) == _bytes(after[key])}
            target = _at(result, reference)
            for side in ("before", "after"):
                rows = target[side]["tables"].get(TABLE)
                if rows is None:
                    continue
                for index, row in enumerate(rows):
                    if row["key"] in unchanged:
                        rows[index] = {"key": row["key"]}
        _need(_bytes(expand_receipt_projection(result)) == _bytes(displayed),
              "roundtrip_mismatch")
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return deepcopy(displayed)
    return result


def receipt_projection_audit(evidence: dict, displayed: dict) -> dict:
    """Check the inverse independently against original receipt tables/positions."""
    projected = sum(
        set(row) == {"key"}
        for source in ("tools", "environment_events")
        for operation in displayed[source]
        for side in ("before", "after")
        for row in operation.get(side, {}).get("tables", {}).get(TABLE, [])
    )
    audit = {"format": "wholecase-receipt-projection-v1", "projected_row_instances": projected,
             "initial_final_unchanged": True, "exact_receipt_roundtrip": True,
             "scope": "Private receipt payload inheritance only; no actor knowledge or semantic claim."}
    if not projected:
        return audit
    original_operations = _validated_operations(evidence)
    restored = expand_receipt_projection(displayed)
    _need(_bytes(evidence["initial_state"]) == _bytes(displayed["initial_state"])
          and _bytes(evidence["final_state"]) == _bytes(displayed["final_state"]),
          "changed_boundary_state")
    for reference, original in original_operations:
        changed = (_bytes(original["before"]["tables"][TABLE])
                   != _bytes(original["after"]["tables"][TABLE]))
        operation = _at(restored, reference)
        for side in ("before", "after"):
            rows = operation[side]["tables"].get(TABLE)
            _need(not changed or rows is not None, "omitted_changed_table")
            if rows is not None:
                _need(_bytes(rows) == _bytes(original[side]["tables"][TABLE]),
                      "restored_original_mismatch")
    return audit
