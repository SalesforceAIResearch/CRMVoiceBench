"""Freeze native audio phases without moving speech across actual tool results."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import wave
from copy import deepcopy
from pathlib import Path

from .simple_audio import pcm_wav_duration
from .simple_judge import (
    _recorded_execution_sha256,
    asr_instrument,
    validate_asr_archive,
)
from .simple_livekit_evidence import LIVEKIT_AGENTS

AUDIO_CHAT_AGENT = "crmvoicebench.simple_audio_chat:create_agent"
REALTIME_AGENTS = {"realtime", "crmvoicebench.simple_realtime:create_agent"}


def _need(condition, reason):
    if not condition:
        raise ValueError("wholecase_native_" + reason)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _wav(pcm):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)
    return stream.getvalue()


def _pcm(raw):
    pcm_wav_duration(raw)
    with wave.open(io.BytesIO(raw), "rb") as audio:
        _need((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 24000),
              "recording_format")
        return audio.readframes(audio.getnframes())


def _events(path):
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    _need(all(isinstance(e, dict) and isinstance(e.get("type"), str) for e in events), "event_shape")
    return events


def _phases(events, completed):
    pending, transcripts, phases = {}, {}, []
    for event in events:
        kind = event["type"]
        if kind in {"response.output_audio.delta", "response.output_audio_transcript.done"}:
            identity = event.get("response_id")
            _need(isinstance(identity, str) and identity and identity not in completed, "audio_response_id")
            if kind.endswith("audio.delta"):
                pending.setdefault(identity, bytearray()).extend(base64.b64decode(event["delta"], validate=True))
            else:
                text = event.get("transcript")
                _need(isinstance(text, str), "provider_transcript_shape")
                key = (event.get("item_id"), event.get("content_index"))
                selected = transcripts.setdefault(identity, {})
                _need(key not in selected or selected[key] == text, "changed_provider_transcript")
                selected[key] = text
        elif kind == "response.done":
            response = event["response"]
            identity = response.get("id")
            _need(isinstance(identity, str) and identity and response.get("status") == "completed", "response_status")
            if identity in completed:
                _need(_same(completed[identity], response), "changed_completed_response")
                continue
            _need(set(pending) <= {identity} and set(transcripts) <= {identity}, "interleaved_responses")
            pcm = bytes(pending.pop(identity, b""))
            texts = list(transcripts.pop(identity, {}).values())
            _need(not pcm or len(pcm) % 2 == 0, "odd_pcm")
            _need(bool(pcm) == bool(texts), "audio_transcript_population")
            _need(isinstance(response.get("output"), list), "response_output_shape")
            phases.append({"id": identity, "pcm": pcm, "texts": texts,
                           "calls": [i for i in response["output"] if i.get("type") == "function_call"]})
            completed[identity] = response
    _need(not pending and not transcripts and phases, "incomplete_responses")
    return phases


def _realtime_resource_stop(run, directory):
    """Load only a recorded GA-protocol agent's typed terminal resource stop."""
    if run.get("agent") not in {*REALTIME_AGENTS, "eleven-realtime"} or run.get("status") != "error":
        return None
    from .simple_runtime_outcomes import load_runtime_outcome

    _recorded_execution_sha256(run, directory)
    recorded = json.loads((directory / "run.json").read_bytes())
    outcome = load_runtime_outcome(directory, recorded)
    if outcome is None or outcome["kind"] != "agent_resource_limit":
        return None
    _need((outcome["resource"], outcome["limit"], outcome["observed"])
          in {("tool_rounds", 24, 24), ("tool_calls", 64, 65)}, "unsupported_realtime_resource_stop")
    _need(bool(run.get("turns")), "resource_stop_missing_turn")
    return outcome


def _bind_realtime_input(run, turn, directory, server, commands, inputs):
    """Bind the exact caller recording, resampled WAV, and transmitted PCM."""
    from .simple_realtime import _input_pcm

    original, sent = server.with_name("input.original.wav"), server.with_name("input.sent.wav")
    caller = directory / turn["caller_audio"]
    for path in (original, sent, caller):
        _need(path.resolve().is_relative_to(directory), "raw_path")
        inputs[path.relative_to(directory).as_posix()] = _sha(path.read_bytes())
    _need(original.read_bytes() == caller.read_bytes(), "original_input_mismatch")
    _need(inputs[turn["caller_audio"]] == run["media_sha256"][turn["caller_audio"]], "caller_recording_hash")
    expected = _input_pcm(original.read_bytes())
    _need(_pcm(sent.read_bytes()) == expected, "sent_input_mismatch")
    audio = [event for event in commands if event["type"] in {
        "input_audio_buffer.append", "input_audio_buffer.commit",
    }]
    _need(len(audio) >= 2 and audio[-1] == {"type": "input_audio_buffer.commit"}
          and all(event["type"] == "input_audio_buffer.append" for event in audio[:-1]), "input_audio_envelope")
    _need(b"".join(base64.b64decode(event["audio"], validate=True) for event in audio[:-1]) == expected,
          "wire_input_mismatch")


def _plan(run, directory, cache):
    if run.get("agent") in LIVEKIT_AGENTS or any(
        t.get("metadata", {}).get("transport") == "livekit_cascade" for t in run["turns"]
    ):
        from .simple_livekit_evidence import build_livekit_plan

        return build_livekit_plan(run, directory, cache)
    if run.get("agent") == AUDIO_CHAT_AGENT or any(
        t.get("metadata", {}).get("transport") == "chat_completions_audio" for t in run["turns"]
    ):
        from .simple_audio_chat_evidence import build_audio_chat_plan

        return build_audio_chat_plan(run, directory, cache)
    if run.get("agent") == "gemini-live" or any(
        t.get("metadata", {}).get("transport") == "gemini_live" for t in run["turns"]
    ):
        from .simple_gemini_evidence import build_gemini_plan

        return build_gemini_plan(run, directory, cache)
    inputs, packets, recordings, seen, completed = {}, {}, {}, {}, {}
    resource_stop = _realtime_resource_stop(run, directory)
    eleven = run.get("agent") == "eleven-realtime" or any(
        t.get("metadata", {}).get("transport") == "elevenlabs_realtime" for t in run["turns"]
    )
    state = "/initial_state"
    for turn in run["turns"]:
        index = turn["index"]
        tools = [(n, t) for n, t in enumerate(run["tools"]) if t["turn"] == index]
        for n, event in enumerate(run.get("environment_events", [])):
            if event["turn"] == index:
                state = f"/environment_events/{n}/after"
        terminal = resource_stop is not None and index == run["turns"][-1]["index"]
        if turn.get("metadata", {}).get("native_audio") is not True and not terminal:
            if tools:
                state = f"/tools/{tools[-1][0]}/after"
            continue
        if terminal:
            _need(turn.get("response_audio") is None and turn.get("text") == ""
                  and turn.get("metadata") == {}, "resource_turn_placeholder")
        elif eleven:
            _need(turn["metadata"].get("transport") == "elevenlabs_realtime", "elevenlabs_transport")
        sources = list((directory / "agent" / f"turn-{index:03d}").glob("realtime-*/server-events.jsonl"))
        _need(len(sources) == 1, "raw_event_population")
        server, client = sources[0], sources[0].with_name("client-events.jsonl")
        for path in (server, client):
            _need(path.resolve().is_relative_to(directory), "raw_path")
            inputs[path.relative_to(directory).as_posix()] = _sha(path.read_bytes())
        events, all_commands = _events(server), _events(client)
        if eleven or terminal:
            _need(all(event["type"] != "error" for event in events), "provider_error")
            _bind_realtime_input(run, turn, directory, server, all_commands, inputs)
        phases = _phases(events, completed)
        commands = [e for e in all_commands if e["type"] == "response.create" or
                    (e["type"] == "conversation.item.create" and e.get("item", {}).get("type") == "function_call_output")]
        sequence, segments, emitted, command, tool = [], [], [], 0, 0
        unexecuted, dispatched_batches = [], []
        for phase_number, phase in enumerate(phases):
            dispatched = 0
            _need(command < len(commands) and commands[command]["type"] == "response.create", "client_response_order")
            command += 1
            emitted.extend(phase["texts"])
            if phase["pcm"]:
                relative = (cache / f"turn-{index:03d}-response-{len(segments):03d}.wav").relative_to(directory).as_posix()
                raw = _wav(phase["pcm"])
                recordings[relative] = raw
                segments.append({"response_id": phase["id"], "audio": relative, "sha256": _sha(raw),
                                 "state_before_ref": state, "state_after_ref": state,
                                 "provider_transcript": {"text": "\n".join(phase["texts"]),
                                                         "source": "provider_output_transcript", "semantic_authority": False}})
                sequence.append({"kind": "audio_segment", "segment_index": len(segments) - 1,
                                 "response_id": phase["id"], "state_ref": state})
            for call in phase["calls"]:
                name, identity, arguments = call["name"], call["call_id"], call["arguments"]
                _need(isinstance(name, str) and isinstance(identity, str) and identity and isinstance(arguments, str), "tool_call_shape")
                if terminal and resource_stop["resource"] == "tool_calls" and command == len(commands):
                    _need(phase_number == len(phases) - 1 and tool == resource_stop["limit"]
                          and (bool(unexecuted) or identity not in seen), "unexecuted_tool_budget")
                    # Invalid JSON is rejected by the adapter without invoking
                    # the runner and cannot be the first over-budget request.
                    # Later requests in the same batch were never processed.
                    try:
                        parsed = json.loads(arguments)
                    except (TypeError, ValueError):
                        _need(bool(unexecuted), "unexecuted_tool_budget")
                        parsed = arguments
                    pending = {"kind": "tool_request_unexecuted", "response_id": phase["id"],
                               "call_id": identity, "name": name, "arguments": parsed,
                               "state_ref": state, "state_effect": "none", "reason": "agent_resource_limit"}
                    sequence.append(pending)
                    unexecuted.append(pending)
                    continue
                _need(command < len(commands) and commands[command]["type"] == "conversation.item.create", "client_tool_order")
                receipt = commands[command]["item"]
                command += 1
                dispatched += 1
                _need(receipt["call_id"] == identity, "client_tool_id")
                result = json.loads(receipt["output"])
                previous = seen.get(identity)
                entry = {"kind": "tool_result", "response_id": phase["id"], "call_id": identity,
                         "name": name, "reused": previous is not None, "client_result": result,
                         "world_operation_ref": None, "state_effect": "none"}
                if previous is not None:
                    _need(previous[:2] == (name, arguments) and _same(previous[2], result), "reused_tool_mismatch")
                    entry["original_world_operation_ref"] = previous[3]
                else:
                    try:
                        parsed = json.loads(arguments)
                    except (TypeError, ValueError):
                        _need(_same(result, {"status": "rejected", "reason": "tool arguments must be JSON"}), "invalid_json_receipt")
                        entry["adapter_rejection"] = "invalid_tool_arguments_json"
                    else:
                        _need(tool < len(tools), "unmapped_tool")
                        number, actual = tools[tool]
                        _need(actual["name"] == name and _same(actual["arguments"], parsed)
                              and _same(actual["result"], result), "tool_mapping")
                        tool += 1
                        operation = f"/tools/{number}"
                        entry.update(world_operation_ref=operation, result_ref=operation + "/result",
                                     state_before_ref=operation + "/before", state_after_ref=operation + "/after",
                                     state_effect="recorded_world_operation")
                        state = operation + "/after"
                    seen[identity] = (name, arguments, result, entry["world_operation_ref"])
                sequence.append(entry)
            dispatched_batches.append(dispatched)
        _need(command == len(commands) and tool == len(tools), "incomplete_tool_coverage")
        full_pcm = b"".join(p["pcm"] for p in phases)
        if eleven or terminal:
            for path in (server.with_name("usage.json"), server.with_name("response.pcm"), server.with_name("status.json")):
                _need(path.resolve().is_relative_to(directory), "raw_path")
                inputs[path.relative_to(directory).as_posix()] = _sha(path.read_bytes())
            usage = [{key: completed[p["id"]].get(key) for key in ("id", "status", "usage")} for p in phases]
            _need(_same(json.loads(server.with_name("usage.json").read_bytes()), usage), "usage_sidecar")
            _need(server.with_name("response.pcm").read_bytes() == full_pcm, "pcm_sidecar")
            status = json.loads(server.with_name("status.json").read_bytes())
            _need(status.get("status") == ("error" if terminal else "completed"), "adapter_status")
            if terminal:
                _need(_same(status.get("runtime_outcome"), resource_stop), "adapter_resource_outcome")
                if resource_stop["resource"] == "tool_rounds":
                    _need(len(phases) == resource_stop["limit"] and all(p["calls"] for p in phases)
                          and not unexecuted, "incomplete_resource_stop")
                else:
                    _need(tool == resource_stop["limit"] and bool(unexecuted), "incomplete_resource_stop")
                _need(not server.with_name("response.wav").exists(), "resource_complete_recording")
                partial = server.with_name("response.partial.wav")
                if full_pcm:
                    inputs[partial.relative_to(directory).as_posix()] = _sha(partial.read_bytes())
                    _need(_pcm(partial.read_bytes()) == full_pcm, "recording_pcm_mismatch")
                else:
                    _need(not partial.exists(), "resource_unexpected_recording")
            else:
                _need(_same(turn["metadata"].get("usage"), usage), "usage_metadata")
                _need(not phases[-1]["calls"] and all(p["calls"] for p in phases[:-1]), "incomplete_turn")
        if not terminal:
            _need(turn["text"] == "\n".join(emitted), "provider_text_mismatch")
            _need([r["id"] for r in turn["metadata"]["usage"]] == [p["id"] for p in phases], "response_usage_ids")
            audio = directory / turn["response_audio"]
            _need(audio.resolve().is_relative_to(directory), "recording_path")
            raw = audio.read_bytes()
            _need(_sha(raw) == run["media_sha256"][turn["response_audio"]], "recording_hash")
            _need(_pcm(raw) == full_pcm, "recording_pcm_mismatch")
            inputs[turn["response_audio"]] = _sha(raw)
        packets[str(index)] = {"response_segments": segments, "response_sequence": sequence,
                               "response_ids": [p["id"] for p in phases]}
        if terminal:
            packets[str(index)]["actual_resource_stop"] = {
                "outcome": dict(resource_stop), "executed_tool_batches": sum(bool(n) for n in dispatched_batches),
                "completed_tool_batches": sum(n == len(p["calls"]) for n, p in zip(dispatched_batches, phases, strict=True)),
                "requested_tool_batches": len(phases), "model_turn_complete": False,
                "executed_tool_calls": tool, "requested_tool_calls": sum(len(p["calls"]) for p in phases),
                "audio_output": "partial" if segments else "none",
                "provider_transcript": {"text": "\n".join(emitted), "source": "provider_output_transcript",
                                        "semantic_authority": False},
            }
    return {"inputs": inputs, "turns": packets}, recordings


def _asr(judge, directory, segment, prefix, files):
    raw_files = {}
    for suffix, digest in files.items():
        raw = prefix.with_suffix("." + suffix).read_bytes()
        _need(_sha(raw) == digest, "cached_asr_changed")
        raw_files[suffix] = raw
    _need(set(raw_files) == {"request.bin", "request.json", "response.bin", "transcript.json"}, "asr_inventory")
    request, response, observation = [json.loads(raw_files[k]) for k in ("request.json", "response.bin", "transcript.json")]
    body = raw_files["request.bin"]
    audio = (directory / segment["audio"]).read_bytes()
    _need(_sha(audio) == segment["sha256"], "cached_segment_changed")
    try:
        validate_asr_archive(judge, request, body, audio, response=raw_files["response.bin"])
    except (ValueError, TypeError, KeyError, IndexError, UnicodeError):
        _need(False, "asr_binding")
    _need(observation["audio"] == segment["audio"] and observation["sha256"] == segment["sha256"]
          and observation["status"] == "complete" and isinstance(observation["transcript"], str)
          and observation["transcript"].strip() and response.get("error") is None
          and response["text"] == observation["transcript"], "asr_binding")
    return observation


def build_native_response_evidence(judge, run, directory, archive) -> dict:
    """Return native-only turn additions; a partial/changed cache is never retried.

    ``response_sequence`` supplies audio/tool ordering in place of an assumption
    that the complete turn audio follows every tool. Provider text remains a
    non-authoritative observation; every segment has its own frozen ASR.
    """
    supported = run.get("agent") in {
        *REALTIME_AGENTS, "gemini-live", "eleven-realtime",
        AUDIO_CHAT_AGENT, *LIVEKIT_AGENTS,
    } or any(
        t.get("metadata", {}).get("transport") in {
            "gemini_live", "elevenlabs_realtime", "livekit_cascade", "chat_completions_audio"}
        for t in run["turns"]
    )
    has_native = any(t.get("metadata", {}).get("native_audio") is True
                     or t.get("metadata", {}).get("streamed_audio") is True for t in run["turns"])
    resource_candidate = run.get("agent") in {
        *REALTIME_AGENTS, "gemini-live", "eleven-realtime",
        AUDIO_CHAT_AGENT, *LIVEKIT_AGENTS,
    } and run.get("status") == "error"
    if not supported or not (has_native or resource_candidate):
        return {}
    directory, archive = Path(directory).resolve(), Path(archive).resolve()
    _need(archive.is_relative_to(directory), "archive_directory")
    run_sha256 = _recorded_execution_sha256(run, directory)
    if resource_candidate and not has_native:
        if run.get("agent") in LIVEKIT_AGENTS:
            from .simple_livekit_evidence import livekit_resource_stop

            resource_stop = livekit_resource_stop(run, directory)
        elif run.get("agent") == AUDIO_CHAT_AGENT:
            from .simple_audio_chat_evidence import audio_chat_resource_stop

            resource_stop = audio_chat_resource_stop(run, directory)
        elif run.get("agent") == "gemini-live":
            from .simple_gemini_evidence import gemini_resource_stop

            resource_stop = gemini_resource_stop(run, directory)
        else:
            resource_stop = _realtime_resource_stop(run, directory)
        if resource_stop is None:
            return {}
    instrument = asr_instrument(judge)
    namespace = ("native-response-evidence-elevenlabs-scribe-v3-v1"
                 if instrument["protocol"] == "elevenlabs_speech_to_text"
                 else "native-response-evidence-v1")
    cache = directory / "evaluation" / namespace
    manifest_path = cache / "manifest.json"
    plan, recordings = _plan(run, directory, cache)
    binding = {"format": "crmvoicebench-native-response-evidence-v1", "run_sha256": run_sha256,
               "asr_model": judge.asr,
               "asr_base_url": getattr(judge, "asr_base", judge.base), "plan": plan}
    if instrument["protocol"] == "elevenlabs_speech_to_text":
        binding["asr_instrument"] = instrument
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_bytes())
        _need(all(_same(manifest[k], v) for k, v in binding.items()), "changed_cache_binding")
    else:
        cache.mkdir(parents=True, exist_ok=False)
        manifest = {**binding, "observations": {}}
        for packet in plan["turns"].values():
            for segment in packet["response_segments"]:
                path = directory / segment["audio"]
                with path.open("xb") as stream:
                    stream.write(recordings[segment["audio"]])
                prefix = path.with_suffix("")
                text = judge._transcribe(path, prefix)
                observation = {"audio": segment["audio"], "sha256": segment["sha256"],
                               "status": "complete", "transcript": text}
                with prefix.with_suffix(".transcript.json").open("x") as stream:
                    json.dump(observation, stream, allow_nan=False)
                manifest["observations"][segment["audio"]] = {
                    suffix: _sha(prefix.with_suffix("." + suffix).read_bytes())
                    for suffix in ("request.bin", "request.json", "response.bin", "transcript.json")}
        # Validate every generated observation before selecting the manifest.
        for packet in plan["turns"].values():
            for segment in packet["response_segments"]:
                _asr(judge, directory, segment, (directory / segment["audio"]).with_suffix(""),
                     manifest["observations"][segment["audio"]])
        with manifest_path.open("x") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
    expected = {s["audio"] for p in plan["turns"].values() for s in p["response_segments"]}
    _need(set(manifest["observations"]) == expected, "cached_observation_population")
    packets = deepcopy(plan["turns"])
    for packet in packets.values():
        packet["provenance_manifest"] = {"path": manifest_path.relative_to(directory).as_posix(),
                                         "sha256": _sha(manifest_path.read_bytes())}
        for segment in packet["response_segments"]:
            segment.update(_asr(judge, directory, segment, (directory / segment["audio"]).with_suffix(""),
                                manifest["observations"][segment["audio"]]))
            if instrument["protocol"] == "elevenlabs_speech_to_text" and instrument["model"] == "scribe_v3":
                segment["selected_reference"] = {
                    "provider": "elevenlabs", "model": "scribe_v3",
                    "protocol": "elevenlabs_speech_to_text",
                }
    return {int(k): v for k, v in packets.items()}
