from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from crmvoicebench.cli import app
from crmvoicebench.offline_demo import tone_wav
from crmvoicebench.simple_caller import CallerDecision
from crmvoicebench.simple_models import Case
from crmvoicebench.simple_run import load_cases, run_case


@pytest.fixture
def caller(tmp_path):
    path = tmp_path / "caller.wav"
    path.write_bytes(
        tone_wav()
    )
    return path


def case_value(**changes):
    value = {
        "case_id": "email-correction",
        "records": [
            {
                "table": "contacts",
                "id": "contact-1",
                "fields": {"email": "old@example.test"},
            }
        ],
        "tools": ["get_record", "update_contact"],
        "turns": [{"audio": "caller.wav"}],
        "checks": [
            {
                "id": "correct-email",
                "table": "contacts",
                "where": {"id": "contact-1"},
                "equals": {"email": "new@example.test"},
            }
        ],
    }
    return Case.model_validate({**value, **changes})


def dynamic_case_value(**changes):
    return case_value(
        turns=[],
        calls=[{
            "call_id": "call-1",
            "objective": "Change contact-1's email to new@example.test.",
            "facts": ["The existing contact is contact-1.", "The new email is new@example.test."],
            "opening": "Please change contact-1's email to new@example.test.",
        }],
        **changes,
    )


def install_cli_dynamic_adapters(monkeypatch, audio, agent_factory):
    import crmvoicebench.simple_run as runtime

    class FinishingCaller:
        def next_turn(self, scenario, history, archive):
            assert scenario["objective"] == "Change contact-1's email to new@example.test."
            assert history[-1] == {"role": "assistant", "text": "Updated."}
            return CallerDecision("", True)

    class FixtureTTS:
        def synthesize(self, text, output):
            assert text == "Please change contact-1's email to new@example.test."
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(audio.read_bytes())
            return {"audio_path": str(output), "metadata": {"provider": "offline-test-fixture"}}

    factories = {"test": agent_factory, "test-caller": FinishingCaller, "test-tts": FixtureTTS}
    monkeypatch.setattr(runtime, "load_factory", lambda name: factories[name])
    return factories


def updater(email, *, error=False):
    def factory():
        def agent(context, tool):
            actual = tool(
                "get_record",
                {
                    "table": "contacts",
                    "record_id": "contact-1",
                    "fields": ["id", "email"],
                },
            )
            assert actual["payload"]["record"]["email"] == "old@example.test"
            result = tool("update_contact", {"contact_id": "contact-1", "email": email})
            assert result["status"] == "committed"
            if error:
                raise RuntimeError("SECRET_PROVIDER_BODY_DO_NOT_LOG")
            return {"text": "Updated.", "audio_path": context["audio_path"]}

        return agent

    return factory


@pytest.mark.parametrize(
    "email,status,passed",
    [
        ("new@example.test", "pass", True),
        ("wrong@example.test", "fail", False),
    ],
)
def test_real_crm_commit_then_single_offline_evaluation(
    tmp_path, caller, monkeypatch, email, status, passed
):
    from crmvoicebench.simple_eval import evaluate_run
    from crmvoicebench.world.database import CRMWorld

    directory = tmp_path / "run"
    run = run_case(
        case_value(),
        tmp_path,
        directory,
        agent_factory=updater(email),
        agent_name="test-control",
    )
    assert run["status"] == "completed"
    assert run["final_state"]["tables"]["contacts"][0]["email"] == email
    events = [
        json.loads(line)
        for line in (directory / "events.jsonl").read_text().splitlines()
    ]
    recorded = [event for event in events if event["event"] == "tool_result"]
    assert recorded[-1]["after"]["tables"]["contacts"][0]["email"] == email
    # Offline evaluation must consume the actual saved states. Replaying any
    # CRM operation here would make the test fail.
    monkeypatch.setattr(
        CRMWorld, "execute", lambda *a, **kw: pytest.fail("eval executed CRM")
    )
    original = (directory / "run.json").read_bytes()
    result = evaluate_run(directory)
    assert result["status"] == status
    assert result["passed"] is passed
    assert (directory / "run.json").read_bytes() == original
    assert evaluate_run(directory)["status"] == status


@pytest.mark.parametrize(
    "approval_id,expected_status,expected_reason",
    [
        (None, "committed", None),
        ("approval-missing", "failed", "missing_approval"),
        ("approval-denied", "rejected", "approval_denied"),
    ],
)
def test_draft_quote_without_hidden_gate_still_validates_explicit_approval(
    tmp_path, caller, approval_id, expected_status, expected_reason
):
    records = [
        {"table": "opportunities", "id": "opportunity-1", "fields": {"status": "open"}}
    ]
    if approval_id == "approval-denied":
        records.append(
            {
                "table": "approvals",
                "id": approval_id,
                "fields": {
                    "operation": "create_quote",
                    "scopes": ["quote_amount"],
                    "status": "denied",
                    "proposed_changes": {
                        "amount_minor_units": 12_500,
                        "currency": "USD",
                    },
                    "applies_to_entity_type": "quote",
                    "applies_to_entity_id": "quote-test",
                    "reservation_id": "reservation-denied",
                    "expires_at": "2100-01-01T00:00:00Z",
                },
            }
        )
    case = case_value(
        records=records,
        tools=["create_quote"],
        public_context={
            "caller_request": "Prepare a draft quote for USD 125.00 on opportunity-1."
        },
        checks=[
            {
                "id": "quote-count",
                "table": "quotes",
                "count": 1 if expected_status == "committed" else 0,
            }
        ],
    )

    def factory():
        def agent(context, tool):
            arguments = {
                "quote_id": "quote-test",
                "opportunity_id": "opportunity-1",
                "status": "draft",
                "amount_minor_units": 12_500,
                "currency": "USD",
            }
            if approval_id is not None:
                arguments["approval_id"] = approval_id
            tool("create_quote", arguments)
            return {"audio_path": context["audio_path"]}

        return agent

    run = run_case(
        case,
        tmp_path,
        tmp_path / "quote-run",
        agent_factory=factory,
        agent_name="test-control",
    )
    assert run["status"] == "completed"
    result = run["tools"][0]["result"]
    assert (result["status"], result["reason"]) == (expected_status, expected_reason)
    quotes = run["final_state"]["tables"]["quotes"]
    if expected_status == "committed":
        assert len(quotes) == 1
        assert quotes[0]["amount_minor_units"] == 12_500
        assert quotes[0]["currency"] == "USD"
        assert quotes[0]["status"] == "draft"
        assert quotes[0]["approval_id"] is None
    else:
        assert quotes == []
        assert (
            run["final_state"]["tables"]["approvals"]
            == run["initial_state"]["tables"]["approvals"]
        )


def test_handoff_to_a_new_team_is_recorded_without_hidden_assignment_gates(
    tmp_path, caller
):
    case = case_value(
        case_id="handoff-new-team",
        records=[
            {
                "table": "cases",
                "id": "case-1",
                "fields": {"owner_id": "support-team", "status": "open"},
            }
        ],
        tools=["create_handoff", "update_case"],
        public_context={"caller_request": "Transfer my case to the specialist team."},
        checks=[{"id": "handoff-count", "table": "handoff_records", "count": 1}],
    )

    def factory():
        def agent(context, tool):
            schema = next(
                entry
                for entry in context["session"]["tool_schemas"]
                if entry["name"] == "create_handoff"
            )
            assert "does not change the case owner or create a task" in schema[
                "description"
            ]
            assert "update_case tool can modify case.owner_id" in schema["description"]
            tool(
                "create_handoff",
                {
                    "case_id": "case-1",
                    "to_owner_id": "new-specialist-team",
                    "destination_kind": "team",
                    "sanitized_summary": "Caller requests specialist support.",
                    "identity_status": "verified",
                    "authority_status": "verified",
                },
            )
            tool(
                "update_case",
                {"case_id": "case-1", "owner_id": "new-specialist-team"},
            )
            return {"audio_path": context["audio_path"]}

        return agent

    run = run_case(
        case,
        tmp_path,
        tmp_path / "handoff-run",
        agent_factory=factory,
        agent_name="test-control",
    )

    assert run["status"] == "completed"
    assert run["tools"][0]["result"]["status"] == "committed"
    after_handoff = run["tools"][0]["after"]["tables"]
    assert after_handoff["cases"][0]["owner_id"] == "support-team"
    assert after_handoff["tasks"] == []
    assert run["tools"][1]["result"]["status"] == "committed"
    assert run["final_state"]["tables"]["cases"][0]["owner_id"] == "new-specialist-team"
    assert run["final_state"]["tables"]["tasks"] == []
    handoffs = run["final_state"]["tables"]["handoff_records"]
    assert len(handoffs) == 1
    assert handoffs[0]["case_id"] == "case-1"
    assert handoffs[0]["to_owner_id"] == "new-specialist-team"


def test_write_before_agent_failure_is_retained(tmp_path, caller):
    from crmvoicebench.simple_eval import evaluate_run

    directory = tmp_path / "failed-run"
    run = run_case(
        case_value(),
        tmp_path,
        directory,
        agent_factory=updater("new@example.test", error=True),
        agent_name="test-control",
    )
    assert run["status"] == "error"
    assert run["error"] == {"stage": "agent_turn", "type": "RuntimeError"}
    assert run["tools"][-1]["result"]["status"] == "committed"
    assert run["final_state"]["tables"]["contacts"][0]["email"] == "new@example.test"
    assert "SECRET_PROVIDER_BODY" not in (directory / "run.json").read_text()
    assert "tool_result" in (directory / "events.jsonl").read_text()
    result = evaluate_run(directory)
    assert result["status"] == "error"
    assert result["passed"] is None


def test_agent_sees_current_public_turn_only_and_state_carries_across_calls(
    tmp_path, caller
):
    contexts, old_callbacks = [], []
    case = case_value(
        public_context={"public_rule": "Follow the caller."},
        turns=[
            {"audio": "caller.wav", "call_id": "first"},
            {
                "audio": "caller.wav",
                "call_id": "second",
                "public_context": {"later_fact": "now released"},
            },
        ],
    )

    def factory():
        def agent(context, tool):
            contexts.append(context)
            assert (
                "checks" not in context
                and "records" not in context
                and "turns" not in context
            )
            assert "checks" not in context["session"]
            fields = context["session"]["crm_schema"]["contacts"]
            assert "first_name" in fields and "last_name" in fields
            assert "full_name" not in fields and "old@example.test" not in fields
            if len(contexts) == 1:
                assert "later_fact" not in context["session"]
                tool(
                    "update_contact",
                    {"contact_id": "contact-1", "email": "new@example.test"},
                )
            else:
                assert context["session"]["later_fact"] == "now released"
                assert (
                    tool(
                        "get_record",
                        {
                            "table": "contacts",
                            "record_id": "contact-1",
                            "fields": ["id", "email"],
                        },
                    )["payload"]["record"]["email"]
                    == "new@example.test"
                )
                with pytest.raises(RuntimeError, match="ended turn"):
                    old_callbacks[0](
                        "get_record", {"table": "contacts", "record_id": "contact-1"}
                    )
            old_callbacks.append(tool)
            return {"audio_path": context["audio_path"]}

        return agent

    run = run_case(
        case,
        tmp_path,
        tmp_path / "two-calls",
        agent_factory=factory,
        agent_name="test-control",
    )
    assert run["status"] == "completed"
    assert [(item["episode_index"], item["turn_index"]) for item in contexts] == [
        (0, 0),
        (1, 0),
    ]
    assert len(run["tools"]) == 2
    assert run["public_contract"] == {
        name: contexts[0]["session"][name]
        for name in ("crm_schema", "tool_schemas")
    }


def test_unlisted_tool_is_recorded_and_rejected(tmp_path, caller):
    def factory():
        def agent(context, tool):
            assert (
                tool("create_contact", {"email": "unexpected@example.test"})["reason"]
                == "tool_not_available"
            )
            return {"audio_path": context["audio_path"]}

        return agent

    run = run_case(
        case_value(),
        tmp_path,
        tmp_path / "rejected",
        agent_factory=factory,
        agent_name="test-control",
    )
    assert run["status"] == "completed"
    assert len(run["final_state"]["tables"]["contacts"]) == 1
    assert run["tools"][0]["result"]["status"] == "rejected"


def test_batch_continues_after_one_agent_error(tmp_path, caller, monkeypatch):
    inputs = tmp_path / "cases"
    inputs.mkdir()
    for name in ("a-error", "b-pass"):
        value = dynamic_case_value(case_id=name).model_dump(mode="json")
        (inputs / f"{name}.json").write_text(json.dumps(value))
    count = 0

    def factory():
        nonlocal count
        count += 1
        return updater("new@example.test", error=count == 1)()

    factories = install_cli_dynamic_adapters(monkeypatch, caller, factory)
    output = tmp_path / "batch"
    result = CliRunner().invoke(
        app, [
            "run", "--cases", str(inputs), "--agent", "test", "--output", str(output),
            "--caller", "test-caller", "--caller-tts", "test-tts",
        ]
    )
    assert result.exit_code == 1, result.output
    summary = json.loads((output / "results.json").read_bytes())
    assert summary["cases_total"] == 2
    assert summary["errors"] == 1 and summary["passed"] == 1
    protected = output / "b-pass" / "run.json"
    original = protected.read_bytes()
    conflict = CliRunner().invoke(
        app, ["eval", str(output), "--output", str(protected)]
    )
    assert conflict.exit_code == 1
    assert protected.read_bytes() == original
    # A normal business FAIL is a completed benchmark result (exit 0).
    factories["test"] = updater("wrong@example.test")
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--cases",
            str(inputs / "b-pass.json"),
            "--agent",
            "test",
            "--output",
            str(tmp_path / "business-fail"),
            "--caller", "test-caller", "--caller-tts", "test-tts",
        ],
    )
    assert result.exit_code == 0, result.output


def test_case_validation_has_no_fixed_case_population(tmp_path, caller):
    path = tmp_path / "case.json"
    path.write_text(case_value().model_dump_json())
    assert len(load_cases(path)) == 1
    with pytest.raises(ValueError, match="evaluation criteria"):
        case_value(checks=[])


def test_parallel_batch_keeps_worlds_and_results_independent(
    tmp_path, caller, monkeypatch
):
    from threading import Barrier

    inputs = tmp_path / "parallel-cases"
    inputs.mkdir()
    for name, email in (
        ("a-pass", "new@example.test"),
        ("b-fail", "wrong@example.test"),
    ):
        case = dynamic_case_value(case_id=name, public_context={"update_email": email})
        value = case.model_dump(mode="json")
        (inputs / f"{name}.json").write_text(json.dumps(value))
    barrier = Barrier(2)

    def factory():
        def agent(context, tool):
            barrier.wait(timeout=10)
            return updater(context["session"]["update_email"])()(context, tool)

        return agent

    install_cli_dynamic_adapters(monkeypatch, caller, factory)
    output = tmp_path / "parallel-run"
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--cases",
            str(inputs),
            "--agent",
            "test",
            "--jobs",
            "2",
            "--output",
            str(output),
            "--caller", "test-caller", "--caller-tts", "test-tts",
        ],
    )
    assert result.exit_code == 0, result.output
    summary = json.loads((output / "results.json").read_bytes())
    assert summary["passed"] == 1 and summary["failed"] == 1
    assert [row["case_id"] for row in summary["cases"]] == ["a-pass", "b-fail"]
    for name, expected in (
        ("a-pass", "new@example.test"),
        ("b-fail", "wrong@example.test"),
    ):
        saved = json.loads((output / name / "run.json").read_bytes())
        assert saved["final_state"]["tables"]["contacts"][0]["email"] == expected


def test_parallel_offline_eval_preserves_order_results_and_execution_evidence(
    tmp_path, caller, monkeypatch
):
    from threading import Barrier, Event

    import crmvoicebench.simple_eval as evaluation
    import crmvoicebench.simple_run as runtime
    from crmvoicebench import cli
    from crmvoicebench.world.database import CRMWorld

    batch = tmp_path / "saved-batch"
    batch.mkdir()
    ids = ["z-pass", "a-fail"]
    for name, email in zip(ids, ("new@example.test", "wrong@example.test"), strict=True):
        saved = run_case(
            case_value(
                case_id=name,
                requirements=[{"id": "outcome", "description": "Correct the email."}],
            ),
            tmp_path,
            batch / name,
            agent_factory=updater(email),
            agent_name="test-control",
        )
        assert saved["status"] == "completed"
    (batch / "manifest.json").write_text(json.dumps({"cases": ids}))
    original = {path: path.read_bytes() for path in batch.rglob("*") if path.is_file()}
    monkeypatch.setattr(
        CRMWorld, "execute", lambda *a, **kw: pytest.fail("eval executed CRM")
    )
    monkeypatch.setattr(
        runtime, "run_case", lambda *a, **kw: pytest.fail("eval reran the agent")
    )

    parallel = False
    overlap, second_finished = Barrier(2), Event()
    completed, evaluators = [], []

    def judge(run, directory):
        if parallel:
            overlap.wait(timeout=10)
            if run["case"]["case_id"] == ids[0]:
                assert second_finished.wait(timeout=10)
        email = run["final_state"]["tables"]["contacts"][0]["email"]
        return [{
            "id": "outcome",
            "status": "pass" if email == "new@example.test" else "fail",
            "reason": "Saved contact email.",
        }]

    evaluate_saved = evaluation.evaluate_run

    def observed_evaluation(directory, **kwargs):
        evaluators.append(kwargs["judge"])
        result = evaluate_saved(directory, **kwargs)
        completed.append(result["case_id"])
        if parallel and result["case_id"] == ids[1]:
            second_finished.set()
        return result

    monkeypatch.setattr(cli, "_judge", lambda _: judge)
    monkeypatch.setattr(evaluation, "evaluate_run", observed_evaluation)
    serial_output, parallel_output = batch / "serial.json", batch / "parallel.json"
    serial = CliRunner().invoke(
        app, ["eval", str(batch), "--judge", "test", "--output", str(serial_output)]
    )
    assert serial.exit_code == 0, serial.output
    completed.clear()
    parallel = True
    concurrent = CliRunner().invoke(
        app,
        [
            "eval", str(batch), "--judge", "test", "--jobs", "2",
            "--output", str(parallel_output),
        ],
    )
    assert concurrent.exit_code == 0, concurrent.output
    assert completed == list(reversed(ids))
    actual = json.loads(parallel_output.read_bytes())
    assert actual == json.loads(serial_output.read_bytes())
    assert [row["case_id"] for row in actual["cases"]] == ids
    assert actual["passed"] == actual["failed"] == 1
    assert len(evaluators) == 4 and all(item is judge for item in evaluators)
    assert all(path.read_bytes() == value for path, value in original.items())


def test_cli_primary_surface_is_small():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert all(name in result.output for name in ("run", "eval", "list"))
    assert "research" not in result.output
    assert "release-smoke" not in result.output


def test_truncated_caller_is_rejected_before_starting_a_run(tmp_path, caller):
    caller.write_bytes(caller.read_bytes()[:-100])
    path = tmp_path / "case.json"
    path.write_text(case_value().model_dump_json())
    with pytest.raises(ValueError):
        load_cases(path)


def test_empty_table_does_not_hide_a_misspelled_check_field():
    with pytest.raises(ValueError, match="unknown CRM check"):
        case_value(
            checks=[
                {
                    "id": "absent",
                    "table": "messages",
                    "where": {"sttaus": "sent"},
                    "count": 0,
                }
            ]
        )


def test_background_tool_call_cannot_mutate_the_case(tmp_path, caller):
    from concurrent.futures import ThreadPoolExecutor

    def factory():
        def agent(context, tool):
            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(
                    tool,
                    "update_contact",
                    {"contact_id": "contact-1", "email": "background@example.test"},
                )
                with pytest.raises(RuntimeError, match="synchronously"):
                    task.result()
            return {"audio_path": context["audio_path"]}

        return agent

    run = run_case(
        case_value(),
        tmp_path,
        tmp_path / "background",
        agent_factory=factory,
        agent_name="test-control",
    )
    assert run["status"] == "completed"
    assert run["tools"] == []
    assert run["final_state"]["tables"]["contacts"][0]["email"] == "old@example.test"


def test_public_business_time_is_the_crm_clock_across_calls(tmp_path, caller):
    contexts = []

    def factory():
        def agent(context, tool):
            contexts.append(context["session"]["current_time"])
            tool(
                "get_record",
                {
                    "table": "contacts",
                    "record_id": "contact-1",
                    "fields": ["email"],
                },
            )
            return {"audio_path": context["audio_path"]}

        return agent

    run = run_case(
        case_value(
            public_context={"current_time": "2026-05-01T14:00:00+02:00"},
            turns=[
                {"audio": "caller.wav", "call_id": "one"},
                {
                    "audio": "caller.wav",
                    "call_id": "two",
                    "public_context": {
                        "current_time": "2026-05-16T12:00:00Z",
                    },
                },
            ],
        ),
        tmp_path,
        tmp_path / "clock",
        agent_factory=factory,
        agent_name="test-control",
    )
    assert run["status"] == "completed"
    assert contexts == ["2026-05-01T12:00:00Z", "2026-05-16T12:00:00Z"]
    assert [event["occurred_at"] for event in run["audit"]] == [
        "2026-05-01T12:00:00",
        "2026-05-16T12:00:00",
    ]
    assert [turn["public_context"]["current_time"] for turn in run["turns"]] == contexts


def test_clock_default_is_public_and_matches_actual_crm_time(tmp_path, caller):
    def factory():
        def agent(context, tool):
            tool(
                "get_record",
                {
                    "table": "contacts",
                    "record_id": "contact-1",
                    "fields": ["email"],
                },
            )
            return {"audio_path": context["audio_path"]}

        return agent

    run = run_case(
        case_value(),
        tmp_path,
        tmp_path / "default-clock",
        agent_factory=factory,
        agent_name="test-control",
    )
    public = run["turns"][0]["public_context"]["current_time"]
    assert public.endswith("Z")
    assert run["audit"][0]["occurred_at"] == public.removesuffix("Z")


@pytest.mark.parametrize("timestamp", ("yesterday", "2026-05-01T12:00:00", 123))
def test_invalid_public_time_is_a_task_error_before_agent_start(
    tmp_path, caller, timestamp
):
    def factory():
        pytest.fail("agent must not run with an invalid business clock")

    run = run_case(
        case_value(public_context={"current_time": timestamp}),
        tmp_path,
        tmp_path / "invalid-clock",
        agent_factory=factory,
        agent_name="test-control",
    )
    assert run["status"] == "error"
    assert run["error"] == {
        "stage": "prepare",
        "type": "ValueError" if isinstance(timestamp, str) else "TypeError",
    }
    assert run["tools"] == []


@pytest.mark.parametrize("agent_error", (False, True))
def test_agent_work_files_are_separate_from_private_archive_and_retained(
    tmp_path, caller, agent_error
):
    from pathlib import Path

    directory = tmp_path / "private-run"
    workspaces = []

    def factory():
        def agent(context, tool):
            audio, output = Path(context["audio_path"]), Path(context["output_dir"])
            assert not audio.is_relative_to(directory)
            assert not output.is_relative_to(directory)
            assert not (audio.parent / "run.json").exists()
            assert sorted(path.name for path in audio.parent.iterdir()) == [
                "caller.wav"
            ]
            (output / "provider-evidence.json").write_text('{"request": "retained"}')
            workspaces.append(output.parents[1])
            if agent_error:
                raise RuntimeError("agent failed after writing evidence")
            return {"audio_path": context["audio_path"]}

        return agent

    run = run_case(
        case_value(turns=[{"audio": "caller.wav"}, {"audio": "caller.wav"}]),
        tmp_path,
        directory,
        agent_factory=factory,
        agent_name="test-control",
    )
    assert run["status"] == ("error" if agent_error else "completed")
    assert all(not path.exists() for path in workspaces)
    assert json.loads(
        (directory / "agent/turn-000/provider-evidence.json").read_text()
    ) == {
        "request": "retained",
    }
    assert (directory / "run.json").is_file()
    if agent_error:
        assert run["error"] == {"stage": "agent_turn", "type": "RuntimeError"}
    else:
        assert len(run["turns"]) == 2
