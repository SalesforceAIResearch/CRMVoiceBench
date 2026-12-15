"""Offline dialogue controls with injected callers/TTS and the actual CRM.

The fake WAVs establish transport only; these tests make no speech-quality claim.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crmvoicebench.cli import app
from crmvoicebench.offline_demo import tone_wav
from crmvoicebench.simple_caller import CallerDecision, CallerError
from crmvoicebench.simple_eval import evaluate_run
from crmvoicebench.simple_models import Case, Turn
from crmvoicebench.simple_run import run_case


def interactive_case(**changes):
    value = {
        "case_id": "interactive-email",
        "public_context": {
            "public_policy": "PUBLIC_POLICY: Preserve the caller's other contact fields.",
            "current_time": "2026-06-01T10:00:00Z",
        },
        "records": [{
            "table": "contacts", "id": "contact-1",
            "fields": {"first_name": "Morgan", "email": "old@example.test", "phone": "PRIVATE_CRM_PHONE"},
        }],
        "tools": ["get_record", "update_contact"],
        "calls": [{
            "call_id": "first", "objective": "Change Morgan's email to new@example.test.",
            "facts": ["I mean contact-1, Morgan.", "My new email is new@example.test."],
            "opening": "Please change Morgan's email.",
        }],
        "checks": [{
            "id": "PRIVATE_CHECK_SENTINEL", "table": "contacts",
            "where": {"id": "contact-1"}, "equals": {"email": "new@example.test"},
        }],
    }
    return Case.model_validate({**value, **changes})


class StubTTS:
    def __init__(self, fail_at=None):
        self.utterances = []
        self.fail_at = fail_at

    def synthesize(self, text, output):
        self.utterances.append(text)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_suffix(".tts.json").write_text(json.dumps({"text": text}))
        if len(self.utterances) == self.fail_at:
            raise RuntimeError("PRIVATE_PROVIDER_SECRET")
        output.write_bytes(tone_wav())
        return {"audio_path": str(output), "metadata": {"offline_test_control": True}}


class StubCaller:
    def __init__(self, respond):
        self.respond = respond
        self.inputs = []

    def next_turn(self, scenario, history, archive):
        self.inputs.append((deepcopy(scenario), deepcopy(history)))
        archive.mkdir(parents=True)
        (archive / "request.json").write_text(json.dumps({"scenario": scenario, "history": history}))
        return self.respond(scenario, history)


def reply(context, text, **metadata):
    return {"text": text, "audio_path": context["audio_path"], "metadata": metadata}


@pytest.mark.parametrize("question,answer", [
    ("What is the new email?", "The new email is new@example.test."),
    ("Which Morgan do you mean?", "Morgan, contact-1."),
])
def test_actual_clarification_selects_different_user_reply_and_keeps_private_data_out(
    tmp_path, question, answer,
):
    speech = StubTTS()
    observed_contexts = []
    observed_input_hashes = []

    def respond(scenario, history):
        assert set(scenario) == {"objective", "facts", "opening"}
        serialized = json.dumps({"scenario": scenario, "history": history})
        assert not any(value in serialized for value in (
            "PRIVATE_CHECK_SENTINEL", "PRIVATE_CRM_PHONE", "PRIVATE_AGENT_METADATA",
            "initial_state", "final_state", "tool_schemas", "environment_events",
        ))
        if history[-1]["text"] == question:
            return CallerDecision(answer, False)
        assert history[-1]["text"] == "I updated the email."
        return CallerDecision("", True)

    caller = StubCaller(respond)

    def agent(context, tool):
        observed_contexts.append(deepcopy(context))
        observed_input_hashes.append(hashlib.sha256(Path(context["audio_path"]).read_bytes()).hexdigest())
        assert "PUBLIC_POLICY" in context["session"]["public_policy"]
        assert context["input_mode"] == "audio" and "transcript" not in context
        assert "calls" not in context and "facts" not in context["session"]
        if context["turn_index"] == 0:
            tool("get_record", {"table": "contacts", "record_id": "contact-1", "fields": ["phone"]})
            return reply(context, question, internal="PRIVATE_AGENT_METADATA")
        assert speech.utterances[-1] == answer
        result = tool("update_contact", {"contact_id": "contact-1", "email": "new@example.test"})
        assert result["status"] == "committed"
        return reply(context, "I updated the email.")

    directory = tmp_path / "run"
    run = run_case(interactive_case(), tmp_path, directory, agent_factory=lambda: agent,
                   agent_name="offline-control", caller_factory=lambda: caller,
                   tts_factory=lambda: speech)
    assert run["status"] == "completed"
    assert speech.utterances == ["Please change Morgan's email.", answer]
    assert [item["turn_index"] for item in observed_contexts] == [0, 1]
    assert [turn["agent_input_sha256"] for turn in run["turns"]] == observed_input_hashes
    assert all(turn["agent_input_sha256"] == run["media_sha256"][turn["caller_audio"]]
               for turn in run["turns"])
    assert len(caller.inputs) == 2
    assert run["dialogue"]["calls"][0]["termination"] == "user_end"
    assert run["final_state"]["tables"]["contacts"][0]["phone"] == "PRIVATE_CRM_PHONE"
    assert evaluate_run(directory)["status"] == "pass"


def test_wrong_readback_is_corrected_before_the_next_agent_action(tmp_path):
    speech = StubTTS()

    def respond(scenario, history):
        if history[-1]["text"] == "The new email is wrong@example.test, correct?":
            return CallerDecision("No. Use new@example.test, not wrong@example.test.", False)
        return CallerDecision("", True)

    caller = StubCaller(respond)

    def agent(context, tool):
        if context["turn_index"] == 0:
            return reply(context, "The new email is wrong@example.test, correct?")
        assert speech.utterances[-1] == "No. Use new@example.test, not wrong@example.test."
        tool("update_contact", {"contact_id": "contact-1", "email": "new@example.test"})
        return reply(context, "Updated to new@example.test.")

    directory = tmp_path / "run"
    run = run_case(interactive_case(), tmp_path, directory, agent_factory=lambda: agent,
                   agent_name="offline-control", caller_factory=lambda: caller,
                   tts_factory=lambda: speech)
    assert run["status"] == "completed"
    assert len(run["tools"]) == 1 and run["tools"][0]["turn"] == 1
    assert run["turns"][1]["caller_text"].startswith("No.")
    assert evaluate_run(directory)["status"] == "pass"


def test_user_hangup_does_not_grade_the_task_successful(tmp_path):
    speech = StubTTS()
    caller = StubCaller(lambda *_: CallerDecision("", True))
    directory = tmp_path / "run"
    run = run_case(interactive_case(), tmp_path, directory,
                   agent_factory=lambda: lambda context, tool: reply(context, "I cannot make this change."),
                   agent_name="offline-control", caller_factory=lambda: caller,
                   tts_factory=lambda: speech)
    assert run["status"] == "completed"
    assert run["dialogue"]["calls"][0]["termination"] == "user_end"
    assert evaluate_run(directory)["status"] == "fail"


def test_cross_call_environment_changes_and_public_clock_apply_once(tmp_path):
    base = interactive_case()
    calls = [base.calls[0].model_dump(), {
        "call_id": "second", "objective": "Read my current phone number.",
        "facts": ["I mean contact-1."], "opening": "Read my current phone number.",
        "public_context": {"current_time": "2026-06-02T15:00:00+02:00"},
    }]
    case = interactive_case(calls=calls, environment_events=[{
        "id": "EXTERNAL_EVENT_PRIVATE", "before_call_id": "second", "operation": "update",
        "table": "contacts", "record_id": "contact-1", "fields": {"phone": "externally-corrected"},
    }])
    speech = StubTTS()
    caller = StubCaller(lambda *_: CallerDecision("", True))
    contexts, phones, instances = [], [], []

    def factory():
        instances.append(True)

        def agent(context, tool):
            contexts.append(deepcopy(context))
            result = tool("get_record", {"table": "contacts", "record_id": "contact-1", "fields": ["phone", "email"]})
            phones.append(result["payload"]["record"]["phone"])
            if context["episode_index"] == 0:
                tool("update_contact", {"contact_id": "contact-1", "email": "new@example.test"})
            else:
                assert result["payload"]["record"]["email"] == "new@example.test"
            return reply(context, "The requested information is available.")

        return agent

    directory = tmp_path / "run"
    run = run_case(case, tmp_path, directory, agent_factory=factory, agent_name="offline-control",
                   caller_factory=lambda: caller, tts_factory=lambda: speech)
    assert run["status"] == "completed" and len(instances) == 1
    assert phones == ["PRIVATE_CRM_PHONE", "externally-corrected"]
    assert [row["turn_index"] for row in contexts] == [0, 0]
    assert [row["session"]["current_time"] for row in contexts] == ["2026-06-01T10:00:00Z", "2026-06-02T13:00:00Z"]
    assert len(run["environment_events"]) == 1 and run["environment_events"][0]["turn"] == 1
    assert all("EXTERNAL_EVENT_PRIVATE" not in json.dumps(row) for row in contexts)
    assert all(len(history) == 2 for _, history in caller.inputs)
    assert caller.inputs[1][1][0]["text"] == "Read my current phone number."
    assert evaluate_run(directory)["status"] == "pass"


def test_turn_budget_retains_actual_unfinished_outcome_failure(tmp_path):
    # The check must measure the requested new email, not the untouched old value.
    case = interactive_case()
    speech = StubTTS()
    caller = StubCaller(lambda *_: CallerDecision("I already told you the new email.", False))
    budgets = []

    def agent(context, tool):
        budgets.append(context["session"]["interaction_limits"]["max_agent_turns_per_call"])
        return reply(context, "What is the email again?")

    directory = tmp_path / "run"
    run = run_case(case, tmp_path, directory, agent_factory=lambda: agent,
                   agent_name="offline-control", caller_factory=lambda: caller,
                   tts_factory=lambda: speech, max_turns=2)
    assert run["dialogue"]["calls"][0]["termination"] == "turn_limit"
    assert len(run["turns"]) == len(speech.utterances) == 2
    assert budgets == [2, 2]
    result = evaluate_run(directory)
    assert result["status"] == "fail"
    assert next(row for row in result["checks"] if row["id"] == "PRIVATE_CHECK_SENTINEL")["status"] == "fail"
    diagnostic = next(row for row in result["checks"] if row["kind"] == "dialogue_completion")
    assert diagnostic["status"] == "fail" and diagnostic["task_required"] is False


def test_caller_provider_failure_preserves_last_turn_and_is_execution_error(tmp_path):
    speech = StubTTS()

    def failure(*_):
        raise CallerError("PRIVATE_PROVIDER_SECRET")

    caller = StubCaller(failure)
    directory = tmp_path / "run"
    run = run_case(interactive_case(), tmp_path, directory,
                   agent_factory=lambda: lambda context, tool: reply(context, "What is the new email?"),
                   agent_name="offline-control", caller_factory=lambda: caller, tts_factory=lambda: speech)
    assert run["status"] == "error" and run["error"]["stage"] == "caller_generation"
    assert len(run["turns"]) == 1 and run["turns"][0]["text"] == "What is the new email?"
    assert run["initial_state"] is not None and run["final_state"] is not None
    assert (directory / "caller/decision-000/request.json").exists()
    assert "PRIVATE_PROVIDER_SECRET" not in (directory / "run.json").read_text()
    assert "PRIVATE_PROVIDER_SECRET" not in (directory / "events.jsonl").read_text()
    assert evaluate_run(directory)["status"] == "error"


@pytest.mark.parametrize("fail_at", [1, 2])
def test_tts_failure_keeps_prior_evidence_without_a_phantom_turn(tmp_path, fail_at):
    speech = StubTTS(fail_at=fail_at)
    caller = StubCaller(lambda *_: CallerDecision("The new email is new@example.test.", False))
    directory = tmp_path / "run"
    run = run_case(interactive_case(), tmp_path, directory,
                   agent_factory=lambda: lambda context, tool: reply(context, "What is the new email?"),
                   agent_name="offline-control", caller_factory=lambda: caller, tts_factory=lambda: speech)
    assert run["status"] == "error" and run["error"]["stage"] == "caller_synthesis"
    assert len(run["turns"]) == len(run["case"]["turns"]) == fail_at - 1
    assert (directory / f"audio/caller-{fail_at - 1:03d}.tts.json").exists()
    assert "PRIVATE_PROVIDER_SECRET" not in (directory / "run.json").read_text()
    assert evaluate_run(directory)["status"] == "error"


@pytest.mark.parametrize("mixed", [False, True])
def test_cli_rejects_fixed_dialogue_before_constructing_any_provider(tmp_path, monkeypatch, mixed):
    case = interactive_case().model_dump(mode="json")
    if not mixed:
        case.pop("calls")
    case["turns"] = [{"audio": "caller.wav", "call_id": "first"}]
    (tmp_path / "caller.wav").write_bytes(tone_wav())
    source = tmp_path / "case.json"
    source.write_text(json.dumps(case))
    monkeypatch.setattr("crmvoicebench.simple_run.load_factory", lambda *_: pytest.fail("provider factory loaded"))
    output = tmp_path / "run"
    result = CliRunner().invoke(app, ["run", "--cases", str(source), "--output", str(output)])
    assert result.exit_code == 2
    assert not output.exists()


def test_completed_dynamic_run_without_hangup_evidence_cannot_pass(tmp_path):
    speech = StubTTS()
    caller = StubCaller(lambda *_: CallerDecision("", True))
    directory = tmp_path / "run"
    case = interactive_case(checks=[{
        "id": "same", "table": "contacts", "where": {"id": "contact-1"}, "unchanged": True,
    }])
    run = run_case(case, tmp_path, directory,
                   agent_factory=lambda: lambda context, tool: reply(context, "I cannot proceed."),
                   agent_name="offline-control", caller_factory=lambda: caller, tts_factory=lambda: speech)
    assert evaluate_run(directory)["status"] == "pass"
    run["dialogue"]["calls"][0]["termination"] = None
    (directory / "run.json").write_text(json.dumps(run))
    assert evaluate_run(directory)["status"] == "error"


def test_direct_runner_rejects_mixed_protocol_before_provider_or_output_creation(tmp_path):
    case = interactive_case()
    case.turns = [Turn(audio="historical.wav", call_id="first")]
    directory = tmp_path / "run"
    with pytest.raises(ValueError, match="prerecorded"):
        run_case(case, tmp_path, directory,
                 agent_factory=lambda: pytest.fail("provider constructed"), agent_name="control")
    assert not directory.exists()


@pytest.mark.parametrize("order", [["second"], ["second", "first"]])
def test_archived_generated_turns_must_follow_scenario_call_order(order):
    source = interactive_case().model_dump(mode="json")
    source["calls"].append({
        "call_id": "second", "objective": "Ask for a current update.",
        "opening": "What is the current update?", "facts": [],
    })
    source["turns"] = [{"audio": f"caller-{index}.wav", "call_id": call_id}
                       for index, call_id in enumerate(order)]
    with pytest.raises(ValueError, match="order"):
        Case.model_validate(source)


@pytest.mark.parametrize("audio_kind", ["missing", "invalid", "truncated"])
def test_dynamic_caller_cannot_respond_to_text_without_valid_response_audio(tmp_path, audio_kind):
    speech = StubTTS()
    caller = StubCaller(lambda *_: pytest.fail("caller received hidden response text"))
    agent_calls = []
    bad_audio = b"not a PCM WAV"
    if audio_kind == "truncated":
        bad_audio = tone_wav()[:-2]

    def agent(context, tool):
        agent_calls.append(True)
        result = tool("update_contact", {"contact_id": "contact-1", "email": "new@example.test"})
        assert result["status"] == "committed"
        response = {"text": "What is the new email?"}
        if audio_kind != "missing":
            output = Path(context["output_dir"]) / "response.wav"
            output.write_bytes(bad_audio)
            response["audio_path"] = str(output)
        return response

    directory = tmp_path / "run"
    run = run_case(interactive_case(), tmp_path, directory, agent_factory=lambda: agent,
                   agent_name="offline-control", caller_factory=lambda: caller,
                   tts_factory=lambda: speech)
    assert run["status"] == "error"
    assert run["error"] == {"stage": "validate_response_audio", "type": "ValueError"}
    assert len(agent_calls) == len(run["turns"]) == 1
    assert len(speech.utterances) == 1 and caller.inputs == []
    assert not (directory / "caller").exists()
    assert run["turns"][0]["text"] == "What is the new email?"
    assert run["final_state"]["tables"]["contacts"][0]["email"] == "new@example.test"
    assert run["tools"][0]["result"]["status"] == "committed"
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "agent_response"
    assert all(row["event"] != "caller_decision" for row in events)
    if audio_kind == "missing":
        assert run["turns"][0]["response_audio"] is None
    else:
        assert (directory / run["turns"][0]["response_audio"]).read_bytes() == bad_audio
        assert (directory / "agent/turn-000/response.wav").read_bytes() == bad_audio
    assert evaluate_run(directory)["status"] == "error"



def test_corrupted_agent_input_copy_stops_before_adapter_invocation(tmp_path, monkeypatch):
    import shutil

    real_copyfile = shutil.copyfile
    corrupted = b"deliberately corrupted copy"

    def corrupt_copy(source, destination, *args, **kwargs):
        result = real_copyfile(source, destination, *args, **kwargs)
        destination = Path(destination)
        if destination.name == "caller.wav" and destination.parent.name == "input":
            destination.write_bytes(corrupted)
        return result

    monkeypatch.setattr("crmvoicebench.simple_run.shutil.copyfile", corrupt_copy)
    speech = StubTTS()
    caller = StubCaller(lambda *_: pytest.fail("caller invoked after corrupt input"))
    directory = tmp_path / "run"
    run = run_case(interactive_case(), tmp_path, directory,
                   agent_factory=lambda: lambda *_: pytest.fail("agent received corrupt audio"),
                   agent_name="offline-control", caller_factory=lambda: caller,
                   tts_factory=lambda: speech)
    assert run["status"] == "error"
    assert run["error"] == {"stage": "prepare_agent_input", "type": "ValueError"}
    assert len(run["turns"]) == 1 and caller.inputs == [] and run["tools"] == []
    turn = run["turns"][0]
    archived = (directory / turn["caller_audio"]).read_bytes()
    assert archived != corrupted
    assert turn["agent_input_sha256"] == hashlib.sha256(corrupted).hexdigest()
    assert run["media_sha256"][turn["caller_audio"]] == hashlib.sha256(archived).hexdigest()
    assert turn["agent_input_sha256"] != run["media_sha256"][turn["caller_audio"]]
    assert run["initial_state"] == run["final_state"]
    assert evaluate_run(directory)["status"] == "error"
