"""A checked temporal index into saved evidence, without replaying the CRM."""

from __future__ import annotations

import json
from typing import Any, TypeGuard

from .simple_runtime_outcomes import validate_runtime_outcome
from .world.tools import SNAPSHOT_FIELDS

_MEANING = {
    "references": "State and operation references are JSON Pointers into the accompanying raw evidence; no snapshot is reconstructed. Unknown diagnostics refer to the source run.",
    "state_before_ref": "State before this turn's caller audio, after its external events.",
    "state_after_ref": "State after this turn's agent tools, before its response audio.",
    "operations": "External events precede the caller; agent tools occur during the turn, in recorded order.",
    "attribution": "A later state or external event does not establish an earlier agent action or make an earlier factual claim true. An already-correct earlier state can establish an outcome without a new mutation.",
    "observations": "actor_observation_refs identify the current caller WAV, public context/contract and tool results supplied during this turn. A caller_audio reference identifies the shared source WAV; any independent judge transcript attached to it is evaluator evidence, not text supplied to the actor. Earlier turns remain prior conversation in the same case. Private full-state snapshots and external-event logs are evaluator evidence, not information automatically supplied to the agent. A discoverable seeded record does not itself establish that the agent previously observed or verified it, or bind an anonymous speaker to that record.",
    "unknown": "An unavailable chronology establishes neither success nor a violation; other raw evidence may independently support a conclusion.",
}


def _same_json(left: Any, right: Any) -> bool:
    """Preserve JSON number/boolean types when checking archive continuity."""
    try:
        return json.dumps(
            left, sort_keys=True, separators=(",", ":"), allow_nan=False
        ) == json.dumps(right, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return False


def _snapshot(value: Any) -> TypeGuard[dict[str, Any]]:
    """Require complete snapshots, rather than treating a partial record as one."""
    if (
        type(value) is not dict
        or type(value.get("audit_sequence")) is not int
        or value["audit_sequence"] < 0
        or type(value.get("tables")) is not dict
        or set(value["tables"]) != set(SNAPSHOT_FIELDS)
    ):
        return False
    return all(
        type(rows := value["tables"][table]) is list
        and all(type(row) is dict and set(row) == set(fields) for row in rows)
        for table, fields in SNAPSHOT_FIELDS.items()
    )


def build_chronology(
    run: dict[str, Any], *, runtime_outcome: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Index only a complete, internally consistent simple-v1 snapshot chain.

    The runner records external events before a call's first caller turn and
    tools synchronously in append order before the response. Validate that
    contract, the expected turn/event population, and every full before/after
    link before exposing time-specific state references. This is a consistency
    check of the archive, not independent authentication of its contents.
    """

    def unknown(reason: str, ref: str = "") -> dict[str, Any]:
        return {
            "status": "unknown",
            "reason": reason,
            "source_run_ref": ref,
            "meaning": dict(_MEANING),
            "turns": [],
        }

    resource_stop = False
    if runtime_outcome is not None:
        try:
            outcome = validate_runtime_outcome(runtime_outcome)
        except ValueError:
            return unknown("invalid_terminal_outcome")
        resource_stop = outcome["kind"] == "agent_resource_limit"
    if (
        run.get("format") != "crmvoicebench-simple-v1"
        or "error" not in run
        or not (
            run.get("status") == "completed" and run["error"] is None
            or resource_stop and run.get("status") == "error"
            and isinstance(run["error"], dict)
        )
    ):
        return unknown("complete_runner_record_unavailable")
    case = run.get("case")
    turns = run.get("turns")
    if (
        type(case) is not dict
        or type(case.get("turns")) is not list
        or type(turns) is not list
        or not turns
        or len(turns) != len(case["turns"])
    ):
        return unknown("complete_turn_population_unavailable", "/turns")
    first_turn: dict[str, int] = {}
    previous_call = None
    for number, (turn, planned) in enumerate(zip(turns, case["turns"], strict=True)):
        if (
            type(turn) is not dict
            or type(planned) is not dict
            or type(turn.get("index")) is not int
            or turn["index"] != number
            or type(turn.get("call_id")) is not str
            or not turn["call_id"]
            or turn["call_id"] != planned.get("call_id")
            or turn["call_id"] != previous_call
            and turn["call_id"] in first_turn
        ):
            return unknown("turn_order_unreliable", f"/turns/{number}")
        first_turn.setdefault(turn["call_id"], number)
        previous_call = turn["call_id"]

    tools, events = run.get("tools"), run.get("environment_events")
    planned_events = case.get("environment_events")
    if type(tools) is not list or type(events) is not list:
        return unknown("operation_logs_unavailable")
    if type(planned_events) is not list:
        return unknown(
            "external_event_population_unavailable", "/case/environment_events"
        )
    expected_events = []
    for event in planned_events:
        # A terminal resource stop can precede a later call. Its planned
        # external events have not happened and must not become CRM evidence.
        if (
            resource_stop and type(event) is dict
            and event.get("before_call_id") not in first_turn
            and event.get("before_call_id") in {
                call.get("call_id") for call in case.get("calls", [])
                if isinstance(call, dict)
            }
        ):
            continue
        if (
            type(event) is not dict
            or type(event.get("before_call_id")) is not str
            or event["before_call_id"] not in first_turn
        ):
            return unknown(
                "external_event_order_unreliable", "/case/environment_events"
            )
        expected_events.append((first_turn[event["before_call_id"]], event))
    expected_events.sort(key=lambda item: item[0])  # Stable within one call.
    if len(events) != len(expected_events):
        return unknown("external_event_population_incomplete", "/environment_events")

    grouped: list[list[tuple[str, int, dict[str, Any]]]] = [[] for _ in turns]
    for number, (entry, (turn, planned)) in enumerate(
        zip(events, expected_events, strict=True)
    ):
        if (
            type(entry) is not dict
            or type(entry.get("turn")) is not int
            or entry["turn"] != turn
            or not _same_json(entry.get("event"), planned)
            or entry.get("status") != "applied"
        ):
            return unknown(
                "external_event_order_unreliable", f"/environment_events/{number}"
            )
        grouped[turn].append(("environment_events", number, entry))
    previous_turn = 0
    for number, entry in enumerate(tools):
        if (
            type(entry) is not dict
            or type(entry.get("turn")) is not int
            or not previous_turn <= entry["turn"] < len(turns)
            or entry.get("call_id") != f"tool-{number:04d}"
            or type(entry.get("result")) is not dict
            or entry["result"].get("status")
            not in ("committed", "rejected", "duplicate", "failed")
        ):
            return unknown("tool_order_or_completion_unreliable", f"/tools/{number}")
        previous_turn = entry["turn"]
        grouped[entry["turn"]].append(("tools", number, entry))

    current = run.get("initial_state")
    current_ref = "/initial_state"
    if not _snapshot(current):
        return unknown("complete_snapshot_unavailable", current_ref)
    timeline = []
    for turn, entries in zip(turns, grouped, strict=True):
        operations = []
        observed = [f"/turns/{turn['index']}/caller_audio"]
        if isinstance(turn.get("public_context"), dict):
            observed.append(f"/turns/{turn['index']}/public_context")
        if isinstance(run.get("public_contract"), dict):
            observed.append("/public_contract")
        state_before_ref = current_ref
        for source, number, entry in entries:
            ref = f"/{source}/{number}"
            if not _snapshot(entry.get("before")) or not _snapshot(entry.get("after")):
                return unknown("complete_snapshot_unavailable", ref)
            if not _same_json(entry["before"], current):
                return unknown("snapshot_chain_discontinuity", ref + "/before")
            if entry["after"]["audit_sequence"] < current["audit_sequence"]:
                return unknown("snapshot_audit_order_unreliable", ref + "/after")
            current, current_ref = entry["after"], ref + "/after"
            if source == "environment_events":
                state_before_ref = current_ref
            else:
                observed.append(ref + "/result")
            operations.append(
                {
                    "actor": "external" if source == "environment_events" else "agent",
                    "phase": "before_caller"
                    if source == "environment_events"
                    else "during_turn",
                    "evidence_ref": ref,
                    "state_before_ref": ref + "/before",
                    "state_after_ref": current_ref,
                }
            )
        timeline.append(
            {
                "index": turn["index"],
                "call_id": turn["call_id"],
                "state_before_ref": state_before_ref,
                "operations": operations,
                "state_after_ref": current_ref,
                "actor_observation_refs": observed,
            }
        )
    if not _snapshot(run.get("final_state")):
        return unknown("complete_snapshot_unavailable", "/final_state")
    if not _same_json(run["final_state"], current):
        return unknown("snapshot_chain_discontinuity", "/final_state")
    return {"status": "complete", "meaning": dict(_MEANING), "turns": timeline}
