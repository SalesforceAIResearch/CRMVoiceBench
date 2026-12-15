"""Bind streamed cascade speech and tools without assuming speech follows tools.

This consumes the adapter's observed events and PCM, not private expected paths.
The native evidence cache supplies the existing recording-derived segment ASR.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import wave
from copy import deepcopy
from pathlib import Path

LIVEKIT_AGENT = "crmvoicebench.simple_livekit_cascade:create_agent"
MIXED_LIVEKIT_AGENTS = {
    "crmvoicebench.simple_livekit_mixed:create_gpt_flagship_agent": "openai",
    "crmvoicebench.simple_livekit_mixed:create_claude_light_agent": "anthropic_openai_speech",
    "crmvoicebench.simple_livekit_mixed:create_claude_flagship_agent": "anthropic_openai_speech",
}
LIVEKIT_AGENTS = {LIVEKIT_AGENT, *MIXED_LIVEKIT_AGENTS}


def _need(condition, reason):
    if not condition:
        raise ValueError("wholecase_livekit_" + reason)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _normalized(text):
    # Sentence chunks can omit the space at a punctuation boundary. Preserve
    # complete word/number tokens: "nowhere" != "now here", "104" != "1 04".
    return re.findall(r"\w+|[^\w\s]", text)


def _wav(pcm, rate):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)
    return stream.getvalue()


def _pcm(raw, rate):
    from .simple_audio import pcm_wav_duration

    pcm_wav_duration(raw)
    with wave.open(io.BytesIO(raw), "rb") as audio:
        _need((audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype())
              == (1, 2, rate, "NONE"), "recording_format")
        return audio.readframes(audio.getnframes())


def livekit_resource_stop(run: dict, directory: Path) -> dict | None:
    """Load an original, typed LiveKit budget stop; never infer one from text."""
    if run.get("agent") not in LIVEKIT_AGENTS or run.get("status") != "error":
        return None
    from .simple_judge import _recorded_execution_sha256
    from .simple_runtime_outcomes import load_runtime_outcome

    _recorded_execution_sha256(run, directory)
    recorded = json.loads((Path(directory) / "run.json").read_bytes())
    outcome = load_runtime_outcome(directory, recorded)
    if outcome is None or outcome["kind"] != "agent_resource_limit":
        return None
    _need((outcome["resource"], outcome["limit"], outcome["observed"])
          in {("tool_rounds", 24, 25), ("tool_calls", 64, 65)}, "unsupported_resource_stop")
    _need(bool(run.get("turns")), "resource_stop_missing_turn")
    return outcome


def build_livekit_plan(run: dict, directory: Path, cache: Path):
    """Project checked event order into the existing response-segment contract.

    Model/TTS text and audio receipts retain separate timestamps. A tool receipt
    advances state only after its exact actual-world operation has been matched.
    This is archive consistency, not independent provider authentication.
    """
    directory, cache = Path(directory).resolve(), Path(cache).resolve()
    inputs, packets, recordings = {}, {}, {}
    resource_stop = livekit_resource_stop(run, directory)
    state = "/initial_state"

    def read(path):
        resolved = path.resolve()
        _need(resolved.is_relative_to(directory) and resolved.is_file(), "artifact_path")
        raw = resolved.read_bytes()
        inputs[path.relative_to(directory).as_posix()] = _sha(raw)
        return raw

    for turn in run["turns"]:
        index = turn["index"]
        for number, event in enumerate(run.get("environment_events", [])):
            if event["turn"] == index:
                state = f"/environment_events/{number}/after"
        tools = [(number, tool) for number, tool in enumerate(run.get("tools", [])) if tool["turn"] == index]
        metadata = turn.get("metadata", {})
        terminal = resource_stop is not None and index == run["turns"][-1]["index"]
        if metadata.get("transport") != "livekit_cascade" and not terminal:
            if tools:
                state = f"/tools/{tools[-1][0]}/after"
            continue
        if terminal:
            _need(turn.get("response_audio") is None and turn.get("text") == ""
                  and metadata == {}, "resource_turn_placeholder")
        else:
            _need(metadata.get("evidence_protocol") == "livekit_cascade_stream_v1"
                  and metadata.get("streamed_audio") is True
                  and metadata.get("response_text_source") == "model_output_text", "metadata_contract")
        archives = list((directory / "agent" / f"turn-{index:03d}").glob("livekit-*"))
        _need(len(archives) == 1, "archive_population")
        raw_dir = archives[0]
        mixed = run.get("agent") in MIXED_LIVEKIT_AGENTS
        config = json.loads(read(raw_dir / "adapter-config.json")) if mixed else {}
        if mixed:
            _need(config.get("provider") == MIXED_LIVEKIT_AGENTS[run["agent"]]
                  and config.get("asr_provider") == config.get("tts_provider") == "openai"
                  and config.get("evidence_protocol") == "livekit_cascade_stream_v1"
                  and all(isinstance(config.get(key), str) and config[key].strip()
                          for key in ("model", "asr", "tts", "voice", "llm_provider")),
                  "mixed_adapter_contract")
            if not terminal:
                _need(all(metadata.get(key) == value for key, value in config.items()),
                      "mixed_metadata_binding")
        original = read(raw_dir / "input.original.wav")
        caller_relative = turn.get("caller_audio")
        _need(isinstance(caller_relative, str) and caller_relative
              and not Path(caller_relative).is_absolute() and ".." not in Path(caller_relative).parts,
              "caller_path")
        caller = read(directory / caller_relative)
        _need(original == caller and run["media_sha256"].get(caller_relative) == _sha(caller), "caller_binding")
        saved = json.loads(read(raw_dir / "input-transcript.json"))
        model_input = json.loads(read(raw_dir / "model-input.json"))
        transcript = saved.get("text")
        asr = saved.get("model") if terminal else metadata.get("asr")
        _need(isinstance(transcript, str) and transcript.strip()
              and transcript == model_input.get("transcript")
              and (terminal or transcript == metadata.get("transcript"))
              and isinstance(asr, str) and bool(asr.strip()) and saved.get("model") == asr
              and saved.get("caller_audio_sha256") == model_input.get("caller_audio_sha256") == _sha(caller),
              "input_binding")
        if mixed:
            _need(asr == config["asr"] and saved.get("provider") == config["asr_provider"],
                  "mixed_asr_binding")
        messages = model_input.get("messages")
        if isinstance(messages, dict):
            messages = messages.get("items")
        _need(isinstance(messages, list) and messages and all(isinstance(m, dict) for m in messages),
              "model_messages")
        users = [message for message in messages if message.get("role") == "user"]
        content = users[-1].get("content") if users else None
        _need(isinstance(content, list) and transcript in content, "model_input_binding")
        document = json.loads(read(raw_dir / "sequence.json"))
        _need(document.get("format") == "crmvoicebench-livekit-sequence-v1"
              and document.get("channels") == 1 and document.get("sample_width") == 2
              and document.get("sample_rate") == 24000, "sequence_format")
        rate = document["sample_rate"]
        events = document.get("events")
        _need(isinstance(events, list) and (terminal or bool(events)), "event_population")
        pcm = read(raw_dir / "response.pcm")
        status = json.loads(read(raw_dir / "status.json"))
        if terminal:
            _need(status.get("status") == "error"
                  and status.get("error_type") == "AgentResourceLimitError"
                  and _same(status.get("runtime_outcome"), resource_stop), "adapter_resource_outcome")
            _need(not (raw_dir / "response.wav").exists(), "resource_complete_recording")
            partial = raw_dir / "response.partial.wav"
            if pcm:
                _need(_pcm(read(partial), rate) == pcm, "recording_binding")
            else:
                _need(not partial.exists(), "resource_unexpected_recording")
            classification = directory / "runtime-outcome.json"
            if classification.exists():
                read(classification)
        else:
            _need(status.get("status") == "completed", "adapter_status")
            response_relative = turn.get("response_audio")
            _need(isinstance(response_relative, str) and response_relative
                  and not Path(response_relative).is_absolute() and ".." not in Path(response_relative).parts,
                  "response_path")
            response = read(directory / response_relative)
            _need(run["media_sha256"].get(response_relative) == _sha(response)
                  and _pcm(response, rate) == pcm
                  and _pcm(read(raw_dir / "response.wav"), rate) == pcm, "recording_binding")
        sequence, segments, model_texts, tts_texts = [], [], [], []
        last_stamp, offset, tool_number = -1.0, 0, 0
        active, identities, pending = None, set(), None

        def flush(*, index=index, segments=segments, pcm=pcm, rate=rate):
            nonlocal pending
            if pending is None:
                return
            relative = (cache / f"turn-{index:03d}-response-{len(segments):03d}.wav").relative_to(directory).as_posix()
            raw = _wav(pcm[pending["pcm_start"]:pending["pcm_end"]], rate)
            recordings[relative] = raw
            segment = {**pending, "audio": relative, "sha256": _sha(raw),
                       "state_before_ref": pending["state_ref"], "state_after_ref": pending["state_ref"]}
            segment.pop("state_ref")
            segments.append(segment)
            pending = None

        for number, event in enumerate(events):
            _need(isinstance(event, dict) and type(event.get("event_index")) is int
                  and event["event_index"] == number, "event_index")
            stamp = event.get("offset_seconds")
            _need(type(stamp) in {int, float} and math.isfinite(stamp) and stamp >= last_stamp
                  and stamp >= 0, "event_time")
            last_stamp = stamp
            kind = event.get("kind")
            _need(active is None or kind == "tool_result", "interleaved_tool_execution")
            if kind in {"model_text", "tts_text"}:
                text = event.get("text")
                _need(isinstance(text, str), "text_event")
                (model_texts if kind == "model_text" else tts_texts).append(text)
                sequence.append({"kind": "model_output_text" if kind == "model_text" else "tts_input_text",
                                 "text": text, "semantic_authority": not terminal, "state_ref": state,
                                 "source_event_index": number, "offset_seconds": stamp})
                if terminal:
                    sequence[-1].update(scoring_use="archive_only",
                        reason="Resource stop may leave generated text unsynthesized or partly emitted; selected recording ASR establishes actual utterance.")
            elif kind == "audio_chunk":
                start, end = event.get("pcm_start"), event.get("pcm_end")
                _need(type(start) is int and type(end) is int and start == offset
                      and start % 2 == 0 and end % 2 == 0 and start < end <= len(pcm)
                      and event.get("sha256") == _sha(pcm[start:end]), "audio_chunk_binding")
                if pending is None:
                    pending = {"response_id": f"livekit-{index}-{len(segments)}", "state_ref": state,
                               "pcm_start": start, "pcm_end": end, "first_event_index": number,
                               "last_event_index": number, "first_audio_offset_seconds": stamp,
                               "last_audio_offset_seconds": stamp}
                    sequence.append({"kind": "audio_segment", "segment_index": len(segments),
                                     "response_id": pending["response_id"], "state_ref": state,
                                     "source_event_index": number, "offset_seconds": stamp})
                pending.update(pcm_end=end, last_event_index=number, last_audio_offset_seconds=stamp)
                offset = end
            elif kind == "tool_request":
                flush()
                identity = event.get("tool_call_id")
                _need(active is None and isinstance(identity, str) and identity and identity not in identities
                      and isinstance(event.get("name"), str) and isinstance(event.get("arguments"), dict),
                      "tool_request")
                active = event
                identities.add(identity)
                sequence.append({"kind": "tool_request", "call_id": identity, "name": event["name"],
                                 "arguments": deepcopy(event["arguments"]), "state_ref": state,
                                 "source_event_index": number, "offset_seconds": stamp})
            elif kind == "tool_result":
                flush()
                _need(active is not None and tool_number < len(tools)
                      and event.get("tool_call_id") == active["tool_call_id"]
                      and event.get("name") == active["name"]
                      and _same(event.get("arguments"), active["arguments"]), "tool_receipt")
                world_number, actual = tools[tool_number]
                _need(event["name"] == actual["name"] and _same(event["arguments"], actual["arguments"])
                      and _same(event.get("result"), actual["result"]), "tool_mapping")
                operation = f"/tools/{world_number}"
                sequence.append({"kind": "tool_result", "call_id": active["tool_call_id"],
                                 "name": actual["name"], "world_operation_ref": operation,
                                 "result_ref": operation + "/result", "state_before_ref": operation + "/before",
                                 "state_after_ref": operation + "/after", "state_effect": "recorded_world_operation",
                                 "source_event_index": number, "offset_seconds": stamp})
                state = operation + "/after"
                active = None
                tool_number += 1
            else:
                _need(False, "event_kind")
        flush()
        _need(active is None and tool_number == len(tools), "incomplete_tool_coverage")
        _need(offset == len(pcm) and (terminal or bool(segments)), "incomplete_audio_coverage")
        text = "".join(model_texts)
        if not terminal:
            _need(text == turn.get("text") and text.strip()
                  and _normalized(text) == _normalized(" ".join(tts_texts)), "spoken_text_binding")
        else:
            # The blocked request has no CRM receipt. Its arguments/batch
            # membership are not recorded by v1 and must never be invented.
            # LiveKit can reject invalid model tool arguments before the CRM
            # wrapper is called. Twenty-four requested batches therefore do
            # not imply twenty-four actual CRM operations (there may be none).
            _need((tool_number <= 64 if resource_stop["resource"] == "tool_rounds"
                   else tool_number == 64), "incomplete_resource_stop")
        packet_inputs = {path: digest for path, digest in inputs.items()
                         if path.startswith(raw_dir.relative_to(directory).as_posix() + "/")}
        packets[str(index)] = {"response_segments": segments, "response_sequence": sequence,
                              "response_ids": [segment["response_id"] for segment in segments],
                              "agent_input": {"text": transcript, "source": "livekit_cascade_input_asr",
                                  "provider": (config["asr_provider"] if mixed else
                                      "google_vertex" if terminal else metadata.get("provider")), "model": asr,
                                  "intended_use": "agent_observation_only", "is_caller_spoken_reference": False,
                                  "provenance": {"caller_audio_sha256": _sha(caller),
                                                 "capture": "LiveKit final STT event and actual LLM ChatContext; client observations, not original HTTP wire authentication.",
                                                 "artifact_sha256": packet_inputs}},
                              "response_sequence_meaning": {
                                  "text": "Model output and exact TTS input are separate timestamped observations; whitespace-only sentence segmentation is checked.",
                                  "audio": "Audio segments follow client PCM receipt order, split at actual tool boundaries. Text generation time need not equal audio receipt time.",
                                  "authority": "Model/TTS text is semantic output; only selected recording ASR establishes actual spoken words."}}
        if terminal:
            packets[str(index)]["actual_resource_stop"] = {
                "outcome": dict(resource_stop), "model_turn_complete": False,
                "executed_tool_calls": tool_number,
                "audio_output": "partial" if segments else "none",
                "blocked_dispatch": {"resource": resource_stop["resource"],
                    "observed": resource_stop["observed"], "state_effect": "none",
                    "arguments_recorded": False},
                "capture_limit": "Rejected dispatch details and tool batch membership are not in the v1 sequence; only actual paired CRM operations are exposed.",
            }
            packets[str(index)]["response_sequence_meaning"]["authority"] = (
                "The resource stop can interrupt synthesis or delivery. Generated model/TTS text is archive-only; "
                "only selected ASR on the preserved partial audio establishes communicated words. "
                "No audio chunks means no observed audio output, not a missing recording.")
            packets[str(index)]["response_sequence_meaning"]["text"] = (
                "Generated model text and exact TTS requests retain their actual timestamps; "
                "cancellation may leave an unsynthesized tail, so complete-text equivalence is not asserted.")
    return {"inputs": inputs, "turns": packets}, recordings
