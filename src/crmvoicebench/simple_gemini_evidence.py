"""Reconstruct Gemini Live speech/tool chronology from its original wire events.

The adapter's sequence sidecar is an index, not independent evidence. This
planner checks it against the archived Gemini messages, actual CRM receipts and
the exact emitted PCM before exposing native speech segments to evaluation.
"""

from __future__ import annotations

import base64
import io
import json
import wave
from pathlib import Path
from typing import Any


def _messages(path: Path, need) -> list[dict[str, Any]]:
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    need(all(isinstance(event, dict) for event in events), "gemini_event_shape")
    return events


def gemini_resource_stop(run: dict, directory: Path) -> dict | None:
    """Accept only a bound, observed 24-batch Gemini resource termination.

    Private scoring overlays are allowed, but neither inline execution metadata
    nor a historical classification may be loaded from the modified projection.
    """
    from .simple_judge import _recorded_execution_sha256
    from .simple_runtime_outcomes import load_runtime_outcome

    if run.get("agent") != "gemini-live" or run.get("status") != "error":
        return None
    _recorded_execution_sha256(run, directory)
    recorded = json.loads((directory / "run.json").read_bytes())
    outcome = load_runtime_outcome(directory, recorded)
    if outcome is None or outcome["kind"] != "agent_resource_limit":
        return None
    from .simple_native_evidence import _need

    _need(outcome["resource"] == "tool_rounds" and outcome["limit"] == 24
          and outcome["observed"] == 25, "gemini_unsupported_resource_stop")
    _need(bool(run.get("turns")), "gemini_resource_stop_missing_turn")
    return outcome


def _wire_plan(
    events: list[dict[str, Any]], need, *, resource_stop: dict | None = None,
) -> tuple[list[dict], list[list[dict]], list[dict], list[dict]]:
    entries: list[dict] = []
    batches: list[list[dict]] = []
    fragments: list[dict] = []
    usage: list[dict] = []
    pending = bytearray()
    diagnostic: list[str] = []
    first = last = None
    total = 0
    completed = False
    awaiting_tool_continuation = False
    stopped = False
    if resource_stop is not None:
        from .simple_runtime_outcomes import validate_runtime_outcome

        resource_stop = validate_runtime_outcome(resource_stop)
        need(resource_stop["kind"] == "agent_resource_limit"
             and resource_stop["resource"] == "tool_rounds"
             and resource_stop["limit"] == 24 and resource_stop["observed"] == 25,
             "gemini_unsupported_resource_stop")

    def flush() -> None:
        nonlocal first, last, total
        if pending:
            need(len(pending) % 2 == 0, "gemini_odd_pcm")
            entries.append({
                "kind": "audio_segment", "pcm_start": total,
                "pcm_end": total + len(pending), "pcm": bytes(pending),
                "provider_transcript": "".join(diagnostic),
                "first_server_event": first, "last_server_event": last,
            })
            total += len(pending)
        pending.clear()
        diagnostic.clear()
        first = last = None

    for number, event in enumerate(events):
        need("error" not in event, "gemini_provider_error")
        need(not event.get("toolCallCancellation"), "gemini_cancelled_tool")
        if "usageMetadata" in event:
            need(isinstance(event["usageMetadata"], dict), "gemini_usage_shape")
            usage.append(event["usageMetadata"])
        content = event.get("serverContent", {})
        need(isinstance(content, dict), "gemini_content_shape")
        need(not content.get("interrupted"), "gemini_interrupted")
        parts = content.get("modelTurn", {}).get("parts", [])
        need(isinstance(parts, list), "gemini_parts_shape")
        for part in parts:
            need(isinstance(part, dict), "gemini_part_shape")
            if "inlineData" not in part:
                continue
            need(not completed, "gemini_audio_after_completion")
            inline = part["inlineData"]
            need(isinstance(inline, dict), "gemini_inline_shape")
            mime = inline.get("mimeType", "")
            need(isinstance(mime, str), "gemini_audio_mime")
            fields = [field.strip().lower() for field in mime.split(";")]
            need(fields[0] == "audio/pcm" and "rate=24000" in fields[1:], "gemini_audio_mime")
            need(isinstance(inline.get("data"), str), "gemini_audio_payload")
            chunk = base64.b64decode(inline["data"], validate=True)
            if not chunk:
                continue
            if first is None:
                first = number
            last = number
            pending.extend(chunk)
            awaiting_tool_continuation = False
        transcription = content.get("outputTranscription")
        if transcription is not None:
            need(isinstance(transcription, dict) and isinstance(transcription.get("text", ""), str),
                 "gemini_transcript_shape")
            text = transcription.get("text", "")
            fragments.append({"server_event": number, "text": text})
            diagnostic.append(text)
        if "toolCall" in event:
            need(not completed, "gemini_tool_after_completion")
            flush()
            call = event["toolCall"]
            need(isinstance(call, dict) and isinstance(call.get("functionCalls"), list)
                 and bool(call["functionCalls"]), "gemini_tool_batch")
            batch = []
            for function in call["functionCalls"]:
                need(isinstance(function, dict), "gemini_tool_shape")
                identity, name = function.get("id"), function.get("name")
                need(isinstance(identity, str) and bool(identity)
                     and isinstance(name, str) and bool(name), "gemini_tool_identity")
                entry = {"kind": "tool_result", "call_id": identity, "name": name,
                         "arguments": function.get("args", {}), "server_event": number}
                batch.append(entry)
            if resource_stop is not None and len(batches) == resource_stop["limit"]:
                need(number == len(events) - 1, "gemini_events_after_resource_stop")
                stopped = True
                break
            entries.extend(batch)
            batches.append(batch)
            awaiting_tool_continuation = True
        if content.get("turnComplete"):
            need(not completed, "gemini_duplicate_completion")
            flush()
            # Gemini may terminate the function-call generation separately
            # from the audio generation resumed by our functionResponses.
            # That boundary is not a complete assistant reply to the caller.
            if not awaiting_tool_continuation:
                completed = True
    if resource_stop is None:
        need(completed and not pending and entries, "gemini_incomplete_turn")
    else:
        need(stopped and not completed and not pending
             and len(batches) == resource_stop["limit"], "gemini_incomplete_resource_stop")
    return entries, batches, fragments, usage


def build_gemini_plan(run: dict, directory: Path, cache: Path) -> tuple[dict, dict]:
    """Return the standard native evidence plan after checking Gemini sources."""
    # Local import permits simple_native_evidence._plan to dispatch here.
    from .simple_gemini_live import _input_pcm
    from .simple_native_evidence import _need, _pcm, _same, _sha, _wav

    directory, cache = Path(directory), Path(cache)
    inputs: dict[str, str] = {}
    packets: dict[str, dict] = {}
    recordings: dict[str, bytes] = {}
    seen: dict[str, tuple[Any, ...]] = {}
    state = "/initial_state"
    resource_stop = gemini_resource_stop(run, directory)

    def bind(path: Path) -> None:
        _need(path.resolve().is_relative_to(directory.resolve()), "gemini_raw_path")
        inputs[path.relative_to(directory).as_posix()] = _sha(path.read_bytes())

    for turn in run["turns"]:
        index = turn["index"]
        tools = [(number, tool) for number, tool in enumerate(run["tools"]) if tool["turn"] == index]
        for number, event in enumerate(run.get("environment_events", [])):
            if event["turn"] == index:
                state = f"/environment_events/{number}/after"
        metadata = turn.get("metadata", {})
        terminal = resource_stop is not None and index == run["turns"][-1]["index"]
        if metadata.get("native_audio") is not True and not terminal:
            if tools:
                state = f"/tools/{tools[-1][0]}/after"
            continue
        if terminal:
            _need(turn.get("response_audio") is None and turn.get("text") == ""
                  and metadata == {}, "gemini_resource_turn_placeholder")
        else:
            _need(metadata.get("transport") == "gemini_live", "gemini_transport")
        sources = list((directory / "agent" / f"turn-{index:03d}").glob("realtime-*/server-events.jsonl"))
        _need(len(sources) == 1, "gemini_raw_event_population")
        server = sources[0]
        client = server.with_name("client-events.jsonl")
        sequence_path = server.with_name("sequence.json")
        transcript_path = server.with_name("output-transcript.json")
        usage_path = server.with_name("usage.json")
        pcm_path = server.with_name("response.pcm")
        for path in (server, client, sequence_path, transcript_path, usage_path, pcm_path):
            bind(path)
        if terminal:
            status_path = server.with_name("status.json")
            bind(status_path)
            status = json.loads(status_path.read_bytes())
            _need(status.get("status") == "error", "gemini_resource_adapter_status")
            if "runtime_outcome" in status:
                _need(_same(status["runtime_outcome"], resource_stop), "gemini_resource_adapter_outcome")
            classification = directory / "runtime-outcome.json"
            if classification.exists():
                bind(classification)
        events = _messages(server, _need)
        commands = _messages(client, _need)
        original_input = server.with_name("input.original.wav")
        sent_input = server.with_name("input.sent.wav")
        for path in (original_input, sent_input):
            bind(path)
        caller = directory / turn["caller_audio"]
        bind(caller)
        _need(original_input.read_bytes() == caller.read_bytes(), "gemini_original_input_mismatch")
        expected_input = _input_pcm(original_input.read_bytes())
        with wave.open(io.BytesIO(sent_input.read_bytes()), "rb") as audio:
            _need((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000),
                  "gemini_sent_input_format")
            _need(audio.readframes(audio.getnframes()) == expected_input, "gemini_sent_input_mismatch")
        realtime_inputs = [command["realtimeInput"] for command in commands if "realtimeInput" in command]
        _need(len(realtime_inputs) >= 3 and realtime_inputs[0] == {"activityStart": {}}
              and realtime_inputs[-1] == {"activityEnd": {}}, "gemini_input_activity_envelope")
        sent_pcm = bytearray()
        for item in realtime_inputs[1:-1]:
            _need(isinstance(item, dict) and set(item) == {"audio"}
                  and isinstance(item["audio"], dict)
                  and item["audio"].get("mimeType") == "audio/pcm;rate=16000"
                  and isinstance(item["audio"].get("data"), str), "gemini_sent_input_shape")
            sent_pcm.extend(base64.b64decode(item["audio"]["data"], validate=True))
        _need(bytes(sent_pcm) == expected_input, "gemini_wire_input_mismatch")
        wire, batches, fragments, usage = _wire_plan(
            events, _need, resource_stop=resource_stop if terminal else None,
        )
        selected = json.loads(sequence_path.read_bytes())
        _need(selected.get("format") == "crmvoicebench-gemini-live-sequence-v1"
              and selected.get("sample_rate") == 24000
              and selected.get("provider") == "vertex_gemini_live"
              and isinstance(selected.get("entries"), list), "gemini_sequence_shape")
        _need(len(selected["entries"]) == len(wire), "gemini_sequence_population")
        # Transcripts are provider observations. Their exact global ordering is
        # checked, but delayed transcript fragments never set speech/tool order.
        transcript = json.loads(transcript_path.read_bytes())
        _need(transcript == fragments, "gemini_transcript_sidecar")
        if not terminal:
            _need(turn["text"] == "".join(fragment["text"] for fragment in fragments),
                  "gemini_provider_text_mismatch")
            _need(_same(metadata.get("usage"), usage), "gemini_usage_mismatch")
        _need(_same(json.loads(usage_path.read_bytes()), usage), "gemini_usage_sidecar")
        receipts = [command["toolResponse"].get("functionResponses")
                    for command in commands if isinstance(command.get("toolResponse"), dict)]
        _need(len(receipts) == len(batches), "gemini_receipt_batches")
        receipts_by_position = []
        for batch, receipt in zip(batches, receipts, strict=True):
            _need(isinstance(receipt, list) and len(receipt) == len(batch), "gemini_receipt_population")
            for function, result in zip(batch, receipt, strict=True):
                _need(isinstance(result, dict) and result.get("id") == function["call_id"]
                      and result.get("name") == function["name"] and isinstance(result.get("response"), dict),
                      "gemini_receipt_identity")
                receipts_by_position.append(result["response"])
        tool_position = receipt_position = 0
        sequence, segments = [], []
        response_ids: list[str] = []
        full_pcm = bytearray()
        for expected, recorded in zip(wire, selected["entries"], strict=True):
            _need(isinstance(recorded, dict), "gemini_sequence_entry")
            for key, value in expected.items():
                if key != "pcm":
                    _need(key in recorded and _same(recorded[key], value), "gemini_sequence_changed")
            if expected["kind"] == "audio_segment":
                identity = recorded.get("id")
                _need(isinstance(identity, str) and identity and identity not in response_ids,
                      "gemini_segment_identity")
                response_ids.append(identity)
                relative = (cache / f"turn-{index:03d}-response-{len(segments):03d}.wav").relative_to(directory).as_posix()
                raw = _wav(expected["pcm"])
                recordings[relative] = raw
                full_pcm.extend(expected["pcm"])
                segments.append({
                    "response_id": identity, "audio": relative, "sha256": _sha(raw),
                    "state_before_ref": state, "state_after_ref": state,
                    "provider_transcript": {
                        "text": expected["provider_transcript"], "source": "provider_output_transcript",
                        "semantic_authority": False, "timing_authority": False,
                    },
                })
                sequence.append({"kind": "audio_segment", "segment_index": len(segments) - 1,
                                 "response_id": identity, "state_ref": state})
                continue
            identity, name, arguments = expected["call_id"], expected["name"], expected["arguments"]
            result = receipts_by_position[receipt_position]
            receipt_position += 1
            previous = seen.get(identity)
            _need(recorded.get("reused") is (previous is not None)
                  and _same(recorded.get("result"), result), "gemini_tool_sidecar")
            entry = {"kind": "tool_result", "response_id": f"gemini-{index:03d}-event-{expected['server_event']:06d}",
                     "call_id": identity, "name": name, "reused": previous is not None,
                     "client_result": result, "world_operation_ref": None, "state_effect": "none"}
            if previous is not None:
                _need(previous[:2] == (name, arguments) and _same(previous[2], result), "gemini_reused_tool_mismatch")
                entry["original_world_operation_ref"] = previous[3]
            elif not isinstance(arguments, dict):
                _need(_same(result, {"status": "rejected", "reason": "tool arguments must be an object"}),
                      "gemini_invalid_arguments_receipt")
                entry["adapter_rejection"] = "invalid_tool_arguments_object"
            else:
                _need(tool_position < len(tools), "gemini_unmapped_tool")
                number, actual = tools[tool_position]
                _need(actual["name"] == name and _same(actual["arguments"], arguments)
                      and _same(actual["result"], result), "gemini_tool_mapping")
                tool_position += 1
                operation = f"/tools/{number}"
                entry.update(world_operation_ref=operation, result_ref=operation + "/result",
                             state_before_ref=operation + "/before", state_after_ref=operation + "/after",
                             state_effect="recorded_world_operation")
                state = operation + "/after"
            seen[identity] = (name, arguments, result, entry["world_operation_ref"] if previous is None else previous[3])
            sequence.append(entry)
        _need(tool_position == len(tools) and receipt_position == len(receipts_by_position),
              "gemini_incomplete_tool_coverage")
        _need(terminal or bool(segments), "gemini_no_native_audio")
        _need(pcm_path.read_bytes() == bytes(full_pcm), "gemini_pcm_sidecar")
        if terminal:
            partial = server.with_name("response.partial.wav")
            _need(not server.with_name("response.wav").exists(), "gemini_resource_complete_recording")
            if full_pcm:
                bind(partial)
                _need(_pcm(partial.read_bytes()) == bytes(full_pcm), "gemini_recording_pcm_mismatch")
            else:
                _need(not partial.exists(), "gemini_resource_unexpected_recording")
            for request in events[-1]["toolCall"]["functionCalls"]:
                sequence.append({
                    "kind": "tool_request_unexecuted", "call_id": request["id"], "name": request["name"],
                    "arguments": request.get("args", {}), "server_event": len(events) - 1,
                    "state_ref": state, "state_effect": "none", "reason": "agent_resource_limit",
                })
        else:
            response = directory / turn["response_audio"]
            bind(response)
            _need(inputs[turn["response_audio"]] == run["media_sha256"][turn["response_audio"]],
                  "gemini_recording_hash")
            _need(_pcm(response.read_bytes()) == bytes(full_pcm), "gemini_recording_pcm_mismatch")
        packets[str(index)] = {"response_segments": segments, "response_sequence": sequence,
                               "response_ids": response_ids}
        if terminal:
            packets[str(index)]["actual_resource_stop"] = {
                "outcome": dict(resource_stop), "executed_tool_batches": len(batches),
                "requested_tool_batches": len(batches) + 1, "model_turn_complete": False,
                "audio_output": "partial" if segments else "none",
                "provider_transcript": {"text": "".join(fragment["text"] for fragment in fragments),
                                        "source": "provider_output_transcript", "semantic_authority": False,
                                        "timing_authority": False},
            }
    return {"inputs": inputs, "turns": packets}, recordings
