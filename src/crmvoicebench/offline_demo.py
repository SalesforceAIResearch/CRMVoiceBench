"""An infrastructure demo with generated tones and deterministic stub participants.

This exercises the real runner, CRM and evaluator. It does not recognize or
synthesize speech, use a model, or measure benchmark performance.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path

from crmvoicebench.simple_caller import CallerDecision
from crmvoicebench.simple_models import Case
from crmvoicebench.simple_run import run_case, write_json
from crmvoicebench.simple_timing import mark_first_audio, mark_input_end

DEMO_CASE = {
    "case_id": "offline-demo",
    "public_context": {"current_time": "2026-01-01T12:00:00Z",
                       "public_policy": "Update only the requested email and preserve the phone number."},
    "records": [{"table": "contacts", "id": "contact-demo",
                 "fields": {"first_name": "Morgan", "email": "old@example.test", "phone": "+12025550123"}}],
    "tools": ["get_record", "update_contact"],
    "calls": [{"call_id": "call-1", "objective": "Update Morgan's email to new@example.test.",
               "opening": "Please update the email on contact-demo.",
               "facts": ["My new email is new@example.test."]}],
    "checks": [{"id": "email-updated", "table": "contacts", "where": {"id": "contact-demo"},
                "equals": {"email": "new@example.test", "phone": "+12025550123"}}],
}


def tone_wav() -> bytes:
    """Create a small valid PCM control signal locally; this is not speech."""
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(b"".join(struct.pack("<h", int(2000 * math.sin(2 * math.pi * 440 * i / 24000)))
                                   for i in range(2400)))
    return stream.getvalue()


class DemoTTS:
    def synthesize(self, text: str, output: Path) -> dict:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(tone_wav())
        write_json(output.with_suffix(".tts.json"), {"text": text, "provider": "offline-tone-control", "speech": False})
        return {"audio_path": str(output), "metadata": {"provider": "offline-tone-control", "speech": False}}


class DemoCaller:
    def next_turn(self, scenario: dict, history: list[dict], archive: Path) -> CallerDecision:
        archive.mkdir(parents=True, exist_ok=True)
        question = history[-1]["text"]
        if question == "What is the new email address?":
            decision = CallerDecision(scenario["facts"][0], False)
        elif question == "The requested email update is saved.":
            decision = CallerDecision("", True)
        else:
            raise ValueError("unexpected offline demonstration reply")
        write_json(archive / "decision.json", {"observed_reply": question, "utterance": decision.utterance,
                                                "end_call": decision.end_call, "offline_control": True})
        return decision


class DemoAgent:
    def __call__(self, context: dict, tool) -> dict:
        mark_input_end("offline_fixture_ready", "offline_control")
        if context["turn_index"] == 0:
            record = tool("get_record", {"table": "contacts", "record_id": "contact-demo",
                                         "fields": ["id", "email", "phone"]})
            if record["status"] != "committed":
                raise ValueError("demonstration CRM read failed")
            text = "What is the new email address?"
        else:
            result = tool("update_contact", {"contact_id": "contact-demo", "email": "new@example.test"})
            if result["status"] != "committed":
                raise ValueError("demonstration CRM update failed")
            text = "The requested email update is saved."
        output = Path(context["output_dir"]) / "response.wav"
        output.write_bytes(tone_wav())
        mark_first_audio()
        return {"text": text, "audio_path": str(output),
                "metadata": {"provider": "offline-stub", "speech": False, "benchmark_result": False}}


def run_smoke(output: Path) -> dict:
    from crmvoicebench.cli import _summary
    from crmvoicebench.simple_eval import evaluate_run

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    case = Case.model_validate(DEMO_CASE)
    write_json(output / "case.json", case.model_dump(mode="json"))
    directory = output / case.case_id
    run = run_case(case, output, directory, agent_factory=DemoAgent,
                   agent_name="offline-demonstration-only", caller_factory=DemoCaller,
                   tts_factory=DemoTTS, max_turns=3)
    result = evaluate_run(directory)
    write_json(output / "results.json", {
        **_summary([result]), "demonstration_only": True, "benchmark_result": False,
    })
    summary = {"format": "crmvoicebench-offline-smoke-v1", "status": result["status"],
               "demonstration_only": True, "benchmark_result": False, "network_requests": 0,
               "model_calls": 0, "audio_kind": "generated tone, not speech",
               "agent_turns": len(run["turns"]), "crm_tool_calls": len(run["tools"]),
               "artifacts": str(directory), "result": str(directory / "result.json"),
               "results": str(output / "results.json")}
    write_json(output / "smoke.json", summary)
    return summary
