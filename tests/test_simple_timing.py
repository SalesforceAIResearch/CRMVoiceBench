"""Offline client timing checks; fixture WAVs make no speech-onset claim."""

from __future__ import annotations

import json

import pytest

from crmvoicebench import simple_timing
from crmvoicebench.offline_demo import tone_wav
from crmvoicebench.simple_models import Case
from crmvoicebench.simple_run import run_case
from crmvoicebench.simple_timing import (
    ResponseTiming,
    mark_first_audio,
    mark_input_end,
)


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        now = 100.0

        def __call__(self):
            return self.now

    value = Clock()
    monkeypatch.setattr(simple_timing.time, "monotonic", value)
    return value


def test_uninstrumented_response_has_no_invented_zero_latency(clock):
    timing = ResponseTiming()
    with timing:
        clock.now += 50
    timing.completed = True
    record = timing.snapshot()
    assert record["status"] == "not_recorded"
    assert record["turn_completed"] is True
    assert record["input_end_to_first_audio_seconds"] is None
    assert record["input_end_offset_seconds"] is None
    assert record["first_audio_offset_seconds"] is None


def test_first_audio_before_input_end_cannot_be_a_response_measurement(clock):
    with ResponseTiming() as timing:
        clock.now = 101
        mark_first_audio()
        clock.now = 105
        mark_input_end("turn_end_marker", "paced_pcm")
    record = timing.snapshot()
    assert record["status"] == "no_audio_observed"
    assert record["input_end_to_first_audio_seconds"] is None
    assert record["first_audio_offset_seconds"] is None


def test_timing_excludes_caller_duration_and_later_audio_or_tool_continuations(clock):
    with ResponseTiming() as timing:
        # Input is paced for ten seconds. Waiting begins at its end.
        clock.now = 110
        mark_input_end("before_input_commit", "paced_pcm")
        clock.now = 112.5
        mark_first_audio()
        # Further tool work and audio belong to the same first response.
        clock.now = 120
        mark_input_end("later_marker", "other_mode")
        mark_first_audio()
        clock.now = 140
    record = timing.snapshot()
    assert record["input_end_to_first_audio_seconds"] == 2.5
    assert record["input_end_offset_seconds"] == 10
    assert record["first_audio_offset_seconds"] == 12.5
    assert record["input_end_event"] == "before_input_commit"
    assert record["input_delivery_mode"] == "paced_pcm"


def test_receive_timestamp_excludes_subsequent_archive_and_decode_work(clock):
    with ResponseTiming() as timing:
        clock.now = 101
        mark_input_end("before_input_commit", "burst_pcm")
        received_at = 102.25
        clock.now = 109
        mark_first_audio(received_at=received_at)
    assert timing.snapshot()["input_end_to_first_audio_seconds"] == 1.25


def test_nested_timing_restores_outer_recorder_after_an_exception(clock):
    with ResponseTiming() as outer:
        mark_input_end("outer", "complete_wav")
        clock.now = 101
        with pytest.raises(RuntimeError, match="interrupted"), ResponseTiming() as inner:
            mark_input_end("inner", "burst_pcm")
            clock.now = 103
            mark_first_audio()
            raise RuntimeError("interrupted")
        clock.now = 106
        mark_first_audio()
    # Calls after the context exits must not leak into the preceding turn.
    clock.now = 200
    mark_input_end("leaked", "other_mode")
    mark_first_audio()
    assert inner.snapshot()["input_end_to_first_audio_seconds"] == 2
    assert outer.snapshot()["input_end_to_first_audio_seconds"] == 6
    assert outer.snapshot()["input_end_event"] == "outer"


def _case(tmp_path, *, turns=1):
    audio = tmp_path / "caller.wav"
    audio.write_bytes(tone_wav())
    return Case.model_validate({
        "case_id": "response-timing", "tools": ["get_record"],
        "turns": [{"audio": audio.name} for _ in range(turns)],
        "checks": [{"id": "empty", "table": "accounts", "count": 0}],
    })


@pytest.mark.parametrize("has_audio", [False, True])
def test_runner_preserves_observations_on_interrupted_turn(tmp_path, clock, has_audio):
    def agent(context, _call_tool):
        # Instrumentation must never become a prompt or adapter input field.
        assert set(context) == {
            "audio_path", "output_dir", "input_mode", "episode_index", "turn_index", "session",
        }
        clock.now = 105
        mark_input_end("before_input_commit", "burst_pcm")
        if has_audio:
            clock.now = 107.5
            mark_first_audio()
        clock.now = 125
        raise ConnectionError("private provider message")

    directory = tmp_path / "run"
    run = run_case(_case(tmp_path), tmp_path, directory,
                   agent_factory=lambda: agent, agent_name="offline-timing")
    assert run["status"] == "error"
    saved = json.loads((directory / "run.json").read_bytes())
    record = saved["turns"][0]["response_timing"]
    assert record == run["turns"][0]["response_timing"]
    assert record["turn_completed"] is False
    assert record["status"] == ("observed" if has_audio else "no_audio_observed")
    assert record["input_end_to_first_audio_seconds"] == (2.5 if has_audio else None)
    assert "private provider message" not in json.dumps(saved)


def test_runner_does_not_reuse_previous_turn_timing_for_custom_agent(tmp_path, clock):
    def agent(context, _call_tool):
        assert set(context) == {
            "audio_path", "output_dir", "input_mode", "episode_index", "turn_index", "session",
        }
        if context["turn_index"] == 0:
            clock.now = 105
            mark_input_end("complete_wav_handoff", "complete_wav")
            clock.now = 107.5
            mark_first_audio()
        clock.now += 20
        return {"text": "Hello", "audio_path": context["audio_path"]}

    directory = tmp_path / "run"
    run = run_case(_case(tmp_path, turns=2), tmp_path, directory,
                   agent_factory=lambda: agent, agent_name="offline-custom")
    assert run["status"] == "completed"
    assert len(run["turns"]) == 2
    first, second = [turn["response_timing"] for turn in run["turns"]]
    assert first["turn_completed"] is True
    assert first["input_end_to_first_audio_seconds"] == 2.5
    assert second["turn_completed"] is True
    assert second["status"] == "not_recorded"
    assert second["input_end_to_first_audio_seconds"] is None
    assert second["input_end_event"] is None
    assert run == json.loads((directory / "run.json").read_bytes())
