"""Check native Chat Completions audio, exact requests and actual CRM receipts.

Provider transcripts remain observations. Recording-derived selected ASR is
attached by simple_native_evidence, using the same cache as other voice agents.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import wave
from pathlib import Path

from .simple_audio_chat import _finalize_provider_wav
from .simple_judge import _recorded_execution_sha256
from .simple_realtime import _input_pcm
from .simple_runtime_outcomes import load_runtime_outcome

AUDIO_CHAT_AGENT = "crmvoicebench.simple_audio_chat:create_agent"


def _need(condition, reason):
    if not condition:
        raise ValueError("wholecase_audio_chat_" + reason)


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


def audio_chat_resource_stop(run, directory):
    """Accept only a bound, explicitly typed resource stop from this adapter."""
    if run.get("agent") != AUDIO_CHAT_AGENT or run.get("status") != "error":
        return None
    _recorded_execution_sha256(run, directory)
    outcome = load_runtime_outcome(directory, json.loads((Path(directory) / "run.json").read_bytes()))
    if outcome is None or outcome["kind"] != "agent_resource_limit":
        return None
    _need((outcome["resource"], outcome["limit"], outcome["observed"])
          in {("tool_rounds", 24, 25), ("tool_calls", 64, 65)}, "unsupported_resource_stop")
    _need(bool(run.get("turns")), "resource_stop_missing_turn")
    return outcome


def build_audio_chat_plan(run, directory, cache):
    """Bind caller WAV -> wire JSON -> audio phases and ordered CRM operations."""
    directory, cache = Path(directory).resolve(), Path(cache).resolve()
    inputs, packets, recordings, seen = {}, {}, {}, {}
    state, previous_history = "/initial_state", None
    resource_stop = audio_chat_resource_stop(run, directory)
    configured_model = configured_voice = None

    def read(path):
        resolved = path.resolve()
        _need(resolved.is_relative_to(directory) and resolved.is_file(), "artifact_path")
        raw = resolved.read_bytes()
        inputs[path.relative_to(directory).as_posix()] = _sha(raw)
        return raw

    for turn in run["turns"]:
        index = turn["index"]
        terminal = resource_stop is not None and index == run["turns"][-1]["index"]
        metadata = turn.get("metadata", {})
        if terminal:
            _need(turn.get("response_audio") is None and turn.get("text") == ""
                  and metadata == {}, "resource_turn_placeholder")
        else:
            _need(metadata.get("transport") == "chat_completions_audio"
                  and metadata.get("evidence_protocol") == "audio_chat_native_v1"
                  and metadata.get("native_audio") is True
                  and metadata.get("response_text_source") == "provider_output_transcript",
                  "metadata_contract")
        for number, event in enumerate(run.get("environment_events", [])):
            if event["turn"] == index:
                state = f"/environment_events/{number}/after"
        tools = [(n, tool) for n, tool in enumerate(run.get("tools", [])) if tool["turn"] == index]
        archives = list((directory / "agent" / f"turn-{index:03d}").glob("audio-chat-*"))
        _need(len(archives) == 1, "archive_population")
        raw_dir = archives[0]
        caller_relative = turn.get("caller_audio")
        _need(isinstance(caller_relative, str) and caller_relative
              and not Path(caller_relative).is_absolute() and ".." not in Path(caller_relative).parts,
              "caller_path")
        caller = read(directory / caller_relative)
        _need(read(raw_dir / "input.original.wav") == caller
              and run.get("media_sha256", {}).get(caller_relative) == _sha(caller), "caller_binding")
        request_paths = sorted(raw_dir.glob("request-[0-9][0-9][0-9].json"))
        _need(1 <= len(request_paths) <= 25, "request_population")
        receipts = [json.loads(line) for line in read(raw_dir / "tool-executions.jsonl").splitlines() if line.strip()]
        status = json.loads(read(raw_dir / "status.json"))
        _need(status.get("status") == ("error" if terminal else "completed"), "adapter_status")
        if terminal:
            _need(status.get("error_type") == "AgentResourceLimitError"
                  and _same(status.get("runtime_outcome"), resource_stop), "adapter_resource_outcome")
        sequence, segments, usage, transcripts, audio_sidecars = [], [], [], [], []
        pcm, receipt_index, tool_index, unique_dispatches = bytearray(), 0, 0, 0
        expected_messages, unexecuted, final_calls = None, [], []
        for request_index, path in enumerate(request_paths):
            _need(path.name == f"request-{request_index:03d}.json", "request_order")
            raw_request = read(path)
            request = json.loads(raw_request)
            request_meta = json.loads(read(raw_dir / f"request-{request_index:03d}.metadata.json"))
            started, received = request_meta.get("start_monotonic"), request_meta.get("received_monotonic")
            _need(request_meta.get("body_sha256") == _sha(raw_request)
                  and request_meta.get("request_number") == request_index
                  and request_meta.get("method") == "POST" and request_meta.get("retries") == 0
                  and request_meta.get("http_status") == 200
                  and all(type(value) in {int, float} and math.isfinite(value) for value in (started, received))
                  and received >= started, "request_metadata_binding")
            model, audio_config = request.get("model"), request.get("audio")
            _need(isinstance(model, str) and model and isinstance(audio_config, dict)
                  and audio_config.get("format") == "wav" and isinstance(audio_config.get("voice"), str)
                  and request.get("modalities") == ["text", "audio"], "request_config")
            if configured_model is None:
                configured_model, configured_voice = model, audio_config["voice"]
            _need(model == configured_model and audio_config["voice"] == configured_voice,
                  "changed_model_config")
            if not terminal:
                _need(metadata.get("model") == model and metadata.get("voice") == configured_voice,
                      "model_metadata_binding")
            messages = request.get("messages")
            _need(isinstance(messages, list) and messages and all(isinstance(m, dict) for m in messages),
                  "model_messages")
            if request_index == 0:
                _need(messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), list),
                      "caller_input_envelope")
                audio_inputs = [part.get("input_audio") for part in messages[-1]["content"]
                                if isinstance(part, dict) and part.get("type") == "input_audio"]
                _need(len(audio_inputs) == 1 and isinstance(audio_inputs[0], dict)
                      and audio_inputs[0].get("format") == "wav"
                      and base64.b64decode(audio_inputs[0].get("data", ""), validate=True) == caller,
                      "caller_wire_binding")
                if previous_history is not None:
                    _need(_same(messages[:-1], previous_history), "conversation_history_binding")
                else:
                    _need(len(messages) == 2 and messages[0].get("role") == "system", "initial_history")
            else:
                _need(_same(messages, expected_messages), "tool_history_binding")
            raw_response = read(raw_dir / f"response-{request_index:03d}.body")
            response = json.loads(raw_response)
            _need(_same(response, json.loads(read(raw_dir / f"response-{request_index:03d}.json")))
                  and response.get("model") == model and isinstance(response.get("id"), str),
                  "provider_response_binding")
            choices = response.get("choices")
            _need(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict), "response_choices")
            choice, message = choices[0], choices[0].get("message")
            _need(isinstance(message, dict) and message.get("role") == "assistant"
                  and choice.get("finish_reason") in {"stop", "tool_calls"}, "response_completion")
            usage.append({"request_index": request_index, "id": response["id"], "model": model,
                          "finish_reason": choice["finish_reason"], "usage": response.get("usage")})
            history_message = {"role": "assistant", "content": message.get("content")}
            audio = message.get("audio")
            if audio is not None:
                _need(isinstance(audio, dict) and isinstance(audio.get("id"), str) and bool(audio["id"])
                      and isinstance(audio.get("transcript"), str), "provider_audio_shape")
                provider_audio = base64.b64decode(audio["data"], validate=True)
                provider_path = raw_dir / f"response-{request_index:03d}.provider.wav"
                _need(read(provider_path) == provider_audio, "provider_audio_binding")
                raw_audio = _finalize_provider_wav(provider_audio)
                audio_path = raw_dir / f"response-{request_index:03d}.wav"
                _need(read(audio_path) == raw_audio, "provider_audio_binding")
                phase_pcm = _input_pcm(raw_audio)
                captured = status.get("output_audio_segments", [])
                _need(isinstance(captured, list) and len(captured) > len(audio_sidecars)
                      and isinstance(captured[len(audio_sidecars)], dict), "audio_availability_capture")
                available = captured[len(audio_sidecars)].get("audio_available_monotonic")
                _need(type(available) in {int, float} and math.isfinite(available) and available >= received,
                      "audio_availability_time")
                relative = (cache / f"turn-{index:03d}-response-{len(segments):03d}.wav").relative_to(directory).as_posix()
                segment_wav = _wav(phase_pcm)
                recordings[relative] = segment_wav
                segments.append({"response_id": response["id"], "audio": relative, "sha256": _sha(segment_wav),
                                 "state_before_ref": state, "state_after_ref": state,
                                 "provider_transcript": {"text": audio["transcript"],
                                     "source": "provider_output_transcript", "semantic_authority": False}})
                sequence.append({"kind": "audio_segment", "segment_index": len(segments) - 1,
                                 "response_id": response["id"], "state_ref": state,
                                 "source_request_index": request_index})
                audio_sidecars.append({"request_index": request_index, "audio_id": audio["id"],
                    "expires_at": audio.get("expires_at"), "provider_transcript": audio["transcript"],
                    "audio_path": audio_path.name, "audio_sha256": _sha(raw_audio),
                    "provider_audio_path": provider_path.name, "provider_audio_sha256": _sha(provider_audio),
                    "audio_container_finalized": raw_audio != provider_audio,
                    "pcm_sha256": _sha(phase_pcm), "pcm_bytes": len(phase_pcm), "start_pcm_offset": len(pcm)})
                audio_sidecars[-1]["audio_available_monotonic"] = available
                pcm.extend(phase_pcm)
                transcripts.append({"request_index": request_index, "audio_id": audio["id"],
                                    "transcript": audio["transcript"]})
                history_message["audio"] = {"id": audio["id"]}
            calls = message.get("tool_calls") or []
            _need(isinstance(calls, list) and all(isinstance(call, dict) for call in calls), "tool_calls_shape")
            if calls:
                history_message["tool_calls"] = calls
            expected_messages = [*messages, history_message]
            final_calls = calls
            for call_number, call in enumerate(calls):
                function = call.get("function", {})
                identity, name, arguments = call.get("id"), function.get("name"), function.get("arguments")
                _need(call.get("type") == "function" and all(isinstance(v, str) and v for v in (identity, name, arguments)),
                      "tool_call_shape")
                previous = seen.get(identity)
                blocked = terminal and request_index == len(request_paths) - 1 and (
                    resource_stop["resource"] == "tool_rounds" or receipt_index == len(receipts))
                if blocked:
                    sequence.append({"kind": "tool_request_unexecuted", "call_id": identity, "name": name,
                        "arguments": arguments, "state_ref": state, "state_effect": "none",
                        "reason": "agent_resource_limit", "source_request_index": request_index})
                    unexecuted.append(identity)
                    continue
                _need(receipt_index < len(receipts), "missing_tool_receipt")
                receipt = receipts[receipt_index]
                receipt_index += 1
                _need(receipt.get("request_index") == request_index and receipt.get("tool_index") == call_number
                      and receipt.get("call_id") == identity and receipt.get("name") == name
                      and receipt.get("arguments") == arguments and receipt.get("reused") is (previous is not None),
                      "tool_receipt_binding")
                result = receipt.get("result")
                entry = {"kind": "tool_result", "call_id": identity, "name": name,
                         "client_result": result, "reused": previous is not None, "world_operation_ref": None,
                         "state_effect": "none", "source_request_index": request_index}
                if previous is not None:
                    _need(previous[:2] == (name, arguments) and _same(previous[2], result), "reused_tool_mismatch")
                    entry["original_world_operation_ref"] = previous[3]
                else:
                    unique_dispatches += 1
                    try:
                        parsed = json.loads(arguments)
                    except (TypeError, ValueError):
                        _need(_same(result, {"status": "rejected", "reason": "tool arguments must be JSON"}),
                              "invalid_json_receipt")
                        entry["adapter_rejection"] = "invalid_tool_arguments_json"
                    else:
                        _need(tool_index < len(tools), "unmapped_tool")
                        world_number, actual = tools[tool_index]
                        _need(actual.get("name") == name and _same(actual.get("arguments"), parsed)
                              and _same(actual.get("result"), result), "tool_mapping")
                        tool_index += 1
                        operation = f"/tools/{world_number}"
                        entry.update(world_operation_ref=operation, result_ref=operation + "/result",
                                     state_before_ref=operation + "/before", state_after_ref=operation + "/after",
                                     state_effect="recorded_world_operation")
                        state = operation + "/after"
                    seen[identity] = (name, arguments, result, entry["world_operation_ref"])
                sequence.append(entry)
                # Compare parsed receipt contents; whitespace in the wire JSON
                # string is immaterial to the actual tool result.
                expected_messages.append({"role": "tool", "tool_call_id": identity,
                                          "content": json.dumps(result, allow_nan=False)})
            if request_index + 1 < len(request_paths):
                _need(bool(calls), "request_after_completed_turn")
        _need(receipt_index == len(receipts) and tool_index == len(tools), "incomplete_tool_coverage")
        _need(_same(json.loads(read(raw_dir / "history.json")), expected_messages), "final_history_binding")
        previous_history = expected_messages
        _need(_same(json.loads(read(raw_dir / "usage.json")), usage)
              and _same(json.loads(read(raw_dir / "response-transcripts.json")), transcripts)
              and _same(status.get("output_audio_segments"), audio_sidecars), "sidecar_binding")
        _need(read(raw_dir / "response.pcm") == bytes(pcm), "pcm_sidecar")
        if terminal:
            _need(bool(final_calls) and bool(unexecuted) and not (raw_dir / "response.wav").exists(),
                  "incomplete_resource_stop")
            if resource_stop["resource"] == "tool_rounds":
                _need(len(request_paths) == 25, "incomplete_resource_stop")
            else:
                _need(unique_dispatches == 64, "incomplete_resource_stop")
            partial = raw_dir / "response.partial.wav"
            _need((read(partial) == _wav(bytes(pcm))) if pcm else not partial.exists(), "partial_recording_binding")
        else:
            _need(not final_calls and segments and not unexecuted, "incomplete_turn")
            _need(metadata.get("usage") == usage
                  and turn.get("text") == "\n".join(t["transcript"] for t in transcripts), "output_metadata_binding")
            relative = turn.get("response_audio")
            _need(isinstance(relative, str) and relative and not Path(relative).is_absolute()
                  and ".." not in Path(relative).parts, "response_path")
            response_audio = read(directory / relative)
            _need(run.get("media_sha256", {}).get(relative) == _sha(response_audio)
                  and response_audio == read(raw_dir / "response.wav") == _wav(bytes(pcm)), "recording_binding")
        packets[str(index)] = {"response_segments": segments, "response_sequence": sequence,
                              "response_ids": [entry["id"] for entry in usage]}
        if terminal:
            packets[str(index)]["actual_resource_stop"] = {
                "outcome": dict(resource_stop), "model_turn_complete": False,
                "executed_tool_calls": tool_index, "requested_tool_calls": receipt_index + len(unexecuted),
                "audio_output": "partial" if segments else "none",
            }
    return {"inputs": inputs, "turns": packets}, recordings
