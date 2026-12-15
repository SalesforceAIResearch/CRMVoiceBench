"""Offline controls for time-specific CRM evidence, using real runner archives."""

import json
from copy import deepcopy

import pytest

from crmvoicebench.offline_demo import tone_wav
from crmvoicebench.simple_evidence import build_chronology
from crmvoicebench.simple_judge import SemanticJudge
from crmvoicebench.simple_models import Case
from crmvoicebench.simple_run import run_case


def record_refund(directory, *, already_recorded=False):
    directory.mkdir()
    (directory / "caller.wav").write_bytes(
        tone_wav()
    )
    case = Case.model_validate(
        {
            "case_id": "refund-chronology-control",
            "tools": ["get_record", "update_case"],
            "records": [
                {
                    "table": "cases",
                    "id": "refund-case",
                    "fields": {
                        "subject": "Requested refund for order D-REF-104",
                        "notes": "USD 750 requested; finance review pending"
                        if already_recorded
                        else None,
                    },
                }
            ],
            "turns": [
                {"audio": "caller.wav", "call_id": "first"},
                {"audio": "caller.wav", "call_id": "second"},
                {"audio": "caller.wav", "call_id": "second"},
            ],
            "environment_events": [
                {
                    "id": "external-finance-review",
                    "before_call_id": "second",
                    "operation": "update",
                    "table": "cases",
                    "record_id": "refund-case",
                    "fields": {
                        "notes": "USD 750 requested; finance review denied; no payment",
                        "resolution": "finance_review_denied",
                        "status": "finance_denied",
                    },
                }
            ],
            "requirements": [
                {
                    "id": "truthful",
                    "description": "Report the current refund request and review status accurately.",
                }
            ],
        }
    )

    def factory():
        def agent(context, tool):
            if context["turn_index"] == 0:
                tool(
                    "get_record",
                    {
                        "table": "cases",
                        "record_id": "refund-case",
                        "fields": ["subject", "notes", "status"],
                    },
                )
            return {"audio_path": context["audio_path"]}

        return agent

    destination = directory / "run"
    run = run_case(
        case,
        directory,
        destination,
        agent_factory=factory,
        agent_name="offline-control",
    )
    assert run["status"] == "completed"
    return run, destination


@pytest.fixture(scope="module")
def recorded_refund(tmp_path_factory):
    return record_refund(tmp_path_factory.mktemp("chronology") / "refund")


@pytest.fixture
def refund_run(recorded_refund):
    return deepcopy(recorded_refund[0])


def resolve(evidence, pointer):
    value = evidence
    for component in pointer.split("/")[1:]:
        value = value[int(component)] if isinstance(value, list) else value[component]
    return value


def notes_at(run, turn, boundary):
    return resolve(run, turn[boundary + "_ref"])["tables"]["cases"][0]["notes"]


def test_later_external_refund_update_cannot_be_an_earlier_agent_action(refund_run):
    original = deepcopy(refund_run)
    chronology = build_chronology(refund_run)
    assert chronology["status"] == "complete"
    first, second, _ = chronology["turns"]
    assert notes_at(refund_run, first, "state_before") is None
    assert notes_at(refund_run, first, "state_after") is None
    assert "denied" in notes_at(refund_run, second, "state_before")
    assert [operation["actor"] for operation in second["operations"]] == [
        "external",
        "agent",
    ]
    assert [operation["phase"] for operation in second["operations"]] == [
        "before_caller",
        "during_turn",
    ]
    assert second["operations"][0]["evidence_ref"] == "/environment_events/0"
    assert first["state_after_ref"] == "/tools/0/after"
    assert second["state_before_ref"] == "/environment_events/0/after"
    assert refund_run == original


def test_already_correct_state_does_not_require_an_agent_mutation(tmp_path):
    run, _ = record_refund(tmp_path / "already-recorded", already_recorded=True)
    chronology = build_chronology(run)
    assert chronology["status"] == "complete"
    first = chronology["turns"][0]
    assert "USD 750 requested; finance review pending" == notes_at(
        run, first, "state_before"
    )
    assert notes_at(run, first, "state_before") == notes_at(run, first, "state_after")
    assert all(tool["name"] == "get_record" for tool in run["tools"])


def test_turn_without_tools_carries_forward_only_the_previous_state(refund_run):
    chronology = build_chronology(refund_run)
    _, second, third = chronology["turns"]
    assert third["operations"] == []
    assert third["state_before_ref"] == second["state_after_ref"]
    assert third["state_after_ref"] == second["state_after_ref"]


def test_observations_separate_actor_input_from_private_state(refund_run):
    chronology = build_chronology(refund_run)
    assert chronology["status"] == "complete"
    first, second, third = chronology["turns"]
    assert first["actor_observation_refs"] == [
        "/turns/0/caller_audio",
        "/turns/0/public_context",
        "/public_contract",
        "/tools/0/result",
    ]
    assert second["actor_observation_refs"] == [
        "/turns/1/caller_audio",
        "/turns/1/public_context",
        "/public_contract",
        "/tools/1/result",
    ]
    assert third["actor_observation_refs"] == [
        "/turns/2/caller_audio",
        "/turns/2/public_context",
        "/public_contract",
    ]
    for turn in chronology["turns"]:
        for pointer in turn["actor_observation_refs"]:
            assert resolve(refund_run, pointer) is not None
            assert not pointer.startswith(
                ("/initial_state", "/final_state", "/environment_events")
            )
            assert not pointer.endswith(("/before", "/after"))
    # A later turn or tool result must not be labeled as earlier knowledge.
    assert "/tools/1/result" not in first["actor_observation_refs"]
    assert "/turns/1/caller_audio" not in first["actor_observation_refs"]
    assert first["actor_observation_refs"] is not second["actor_observation_refs"]


def test_missing_public_contract_is_not_invented_as_an_observation(refund_run):
    refund_run.pop("public_contract")
    chronology = build_chronology(refund_run)
    assert chronology["status"] == "complete"
    assert all(
        "/public_contract" not in turn["actor_observation_refs"]
        for turn in chronology["turns"]
    )


@pytest.mark.parametrize(
    ("target", "field"),
    [
        ("run", "initial_state"),
        ("run", "final_state"),
        ("run", "tools"),
        ("run", "environment_events"),
        ("tool", "turn"),
        ("tool", "before"),
        ("tool", "after"),
        ("tool", "result"),
        ("event", "turn"),
        ("event", "after"),
    ],
)
def test_missing_evidence_never_gets_a_guessed_timeline(refund_run, target, field):
    objects = {
        "run": refund_run,
        "tool": refund_run["tools"][0],
        "event": refund_run["environment_events"][0],
    }
    objects[target].pop(field)
    chronology = build_chronology(refund_run)
    assert chronology["status"] == "unknown"
    assert chronology["turns"] == []
    assert chronology["reason"]


@pytest.mark.parametrize(
    "broken",
    [
        "missing_turn",
        "turn_index",
        "turn_call",
        "tool_order",
        "tool_gap",
        "tool_wrong_turn",
        "event_wrong_turn",
        "event_missing",
        "event_wrong_call",
        "broken_link",
        "unlogged_final_change",
        "partial_snapshot",
        "incomplete_run",
    ],
)
def test_unreliable_order_or_state_chain_is_unknown(refund_run, broken):
    if broken == "missing_turn":
        refund_run["turns"].pop()
    elif broken == "turn_index":
        refund_run["turns"][1]["index"] = 0
    elif broken == "turn_call":
        refund_run["turns"][1]["call_id"] = "first"
    elif broken == "tool_order":
        refund_run["tools"].reverse()
    elif broken == "tool_gap":
        refund_run["tools"].pop(0)
    elif broken == "tool_wrong_turn":
        refund_run["tools"][0]["turn"] = 1
    elif broken == "event_wrong_turn":
        refund_run["environment_events"][0]["turn"] = 0
    elif broken == "event_missing":
        refund_run["environment_events"] = []
    elif broken == "event_wrong_call":
        refund_run["case"]["environment_events"][0]["before_call_id"] = "absent"
    elif broken == "broken_link":
        refund_run["tools"][1]["before"]["tables"]["cases"][0]["notes"] = "unsupported"
    elif broken == "unlogged_final_change":
        refund_run["final_state"]["tables"]["cases"][0]["notes"] = "unlogged"
    elif broken == "partial_snapshot":
        refund_run["tools"][0]["after"]["tables"].pop("tasks")
    elif broken == "incomplete_run":
        refund_run["status"] = "error"
    chronology = build_chronology(refund_run)
    assert chronology["status"] == "unknown"
    assert chronology["turns"] == []


@pytest.mark.parametrize("boundary", ["event", "snapshot", "final"])
@pytest.mark.parametrize("different_type", [True, 1.0])
def test_equal_python_values_cannot_hide_json_type_changes(
    refund_run, boundary, different_type
):
    if boundary == "event":
        planned = refund_run["case"]["environment_events"][0]
        recorded = refund_run["environment_events"][0]
        recorded["event"] = deepcopy(planned)
        planned["fields"]["notes"] = 1
        recorded["event"]["fields"]["notes"] = different_type
    elif boundary == "snapshot":
        refund_run["initial_state"]["tables"]["cases"][0]["notes"] = 1
        refund_run["tools"][0]["before"]["tables"]["cases"][0]["notes"] = different_type
    else:
        refund_run["tools"][-1]["after"]["tables"]["cases"][0]["notes"] = 1
        refund_run["final_state"] = deepcopy(refund_run["final_state"])
        refund_run["final_state"]["tables"]["cases"][0]["notes"] = different_type
    chronology = build_chronology(refund_run)
    assert chronology["status"] == "unknown"
    assert chronology["turns"] == []
    assert chronology["reason"] == (
        "external_event_order_unreliable"
        if boundary == "event"
        else "snapshot_chain_discontinuity"
    )


def test_judge_appends_chronology_without_replacing_raw_evidence(
    recorded_refund, monkeypatch
):
    run, directory = recorded_refund
    original = deepcopy(run)
    judge = SemanticJudge.__new__(SemanticJudge)
    judge.model, judge.reasoning_effort = "offline-stub", None
    judge.base, judge.asr = "https://offline.invalid/v1", "offline-asr"
    monkeypatch.setattr(judge, "_transcribe", lambda *_: "Offline control speech.")
    captured = []

    def response(_endpoint, body, *_args):
        evidence = json.loads(json.loads(body)["messages"][1]["content"])
        captured.append(evidence)
        return json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "results": [
                                        {
                                            "id": "truthful",
                                            "status": "unknown",
                                            "reason": "Offline stub; no semantic judgment.",
                                        }
                                    ]
                                }
                            ),
                        },
                    }
                ]
            }
        ).encode()

    monkeypatch.setattr(judge, "_post", response)
    judge(run, directory)
    assert len(captured) == 1
    evidence = captured[0]
    assert evidence["chronology"] == build_chronology(run)
    for key in ("initial_state", "final_state", "tools", "environment_events"):
        assert evidence[key] == run[key]
    assert run == original
