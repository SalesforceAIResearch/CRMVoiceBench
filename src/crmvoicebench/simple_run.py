"""Run an ordinary voice agent against the CRM; evaluation happens afterwards.

There are no expected paths, scoring hooks, source registries, or replayed
operations in this execution path. A case owns one CRM and agent across calls.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import time
from collections.abc import Callable, Iterator
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from threading import get_ident
from typing import Any
from uuid import uuid4

from crmvoicebench.simple_audio import pcm_wav_duration
from crmvoicebench.simple_models import Case, Turn
from crmvoicebench.simple_runtime_outcomes import (
    AgentResourceLimitError,
    AgentRuntimeError,
)
from crmvoicebench.simple_timing import ResponseTiming


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def wav_duration(path: Path) -> float:
    return pcm_wav_duration(path.read_bytes())


def load_cases(path: Path) -> list[tuple[Case, Path]]:
    """A single JSON file or a directory of JSON cases; no fixed matrix."""
    paths = sorted(path.glob("*.json")) if path.is_dir() else [path]
    if not paths:
        raise ValueError("no JSON cases found")
    selected = []
    ids: set[str] = set()
    for source in paths:
        case = Case.model_validate_json(source.read_bytes())
        if case.case_id in ids:
            raise ValueError("duplicate case_id")
        ids.add(case.case_id)
        for turn in case.turns:
            wav_duration((source.parent / turn.audio).resolve())
        selected.append((case, source.parent.resolve()))
    return selected


def load_factory(reference: str) -> Callable:
    if reference == "openai":
        reference = "crmvoicebench.simple_cascade:create_agent"
    elif reference == "realtime":
        reference = "crmvoicebench.simple_realtime:create_agent"
    elif reference == "gemini-live":
        reference = "crmvoicebench.simple_gemini_live:create_agent"
    elif reference == "gemini-cascade":
        reference = "crmvoicebench.simple_gemini_cascade:create_agent"
    elif reference == "eleven-realtime":
        reference = "crmvoicebench.simple_eleven_realtime:create_agent"
    module_name, separator, function = reference.rpartition(":")
    if not separator:
        raise ValueError("adapter must be openai, realtime, gemini-live, gemini-cascade, eleven-realtime or module:create_agent")
    if module_name.endswith(".py"):
        spec = importlib.util.spec_from_file_location("cvb_adapter", module_name)
        if spec is None or spec.loader is None:
            raise ValueError("cannot load adapter")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    factory = getattr(module, function)
    if not callable(factory):
        raise TypeError("adapter factory must be callable")
    return factory


def run_case(
    case: Case,
    source_directory: Path,
    directory: Path,
    *,
    agent_factory: Callable,
    agent_name: str,
    caller_factory: Callable | None = None,
    tts_factory: Callable | None = None,
    max_turns: int = 12,
) -> dict[str, Any]:
    from crmvoicebench.simple_contract import public_crm_schema, public_tool_schemas
    from crmvoicebench.types import AuthenticatedActorContext, ToolAction
    from crmvoicebench.world.database import CRMWorld

    if case.calls and case.turns:
        raise ValueError("dynamic source cases cannot contain prerecorded turns")
    if type(max_turns) is not int or not 1 <= max_turns <= 100:
        raise ValueError("max_turns must be between 1 and 100 per call")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "audio").mkdir()
    started = time.perf_counter()
    runner_thread = get_ident()
    run: dict[str, Any] = {
        "format": "crmvoicebench-simple-v1",
        "case": case.model_dump(mode="json"),
        "agent": agent_name,
        "status": "error",
        "error": None,
        "initial_state": None,
        "final_state": None,
        "tools": [],
        "environment_events": [],
        "public_contract": None,
        "turns": [],
        "media_sha256": {},
        "duration_seconds": 0,
    }
    world = None
    agent = None
    agent_workspace = None
    stage = "prepare"

    def append_event(event: dict[str, Any]) -> None:
        # A request is saved before dispatch, so a transport/process failure
        # does not erase the last attempted operation.
        with (directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

    try:
        default_time = datetime.now(UTC)
        public_contexts, public_times = [], []
        contexts = case.calls if case.calls else case.turns
        for turn in contexts:
            public = deepcopy({**case.public_context, **turn.public_context})
            timestamp = public.get("current_time", default_time.isoformat())
            if not isinstance(timestamp, str):
                raise TypeError("current_time must be an ISO-8601 string")
            instant = datetime.fromisoformat(timestamp)
            if instant.utcoffset() is None:
                raise ValueError("current_time must include a UTC offset")
            instant = instant.astimezone(UTC)
            public["current_time"] = instant.isoformat().replace("+00:00", "Z")
            if case.calls:
                public["interaction_limits"] = {"max_agent_turns_per_call": max_turns}
            public_contexts.append(public)
            public_times.append(instant)
        run["public_contract"] = {
            "crm_schema": public_crm_schema(),
            "tool_schemas": public_tool_schemas(case.tools),
        }
        for index, turn in enumerate(case.turns if not case.calls else []):
            source = (source_directory / turn.audio).resolve()
            wav_duration(source)
            relative = f"audio/caller-{index:03d}.wav"
            shutil.copyfile(source, directory / relative)
            run["case"]["turns"][index]["audio"] = relative
            run["media_sha256"][relative] = file_sha256(directory / relative)

        stage = "initialize_crm"
        clock_time = public_times[0]
        world = CRMWorld.in_memory(clock=lambda: clock_time)
        actor = AuthenticatedActorContext(
            actor_id="simple-agent",
            authentication_event_id="simple-agent-login",
            roles=tuple(case.actor_roles),
            authenticated_at=clock_time,
        )
        world.seed_authenticated_actor(actor)
        for fixture_actor in case.authenticated_actors:
            world.seed_authenticated_actor(fixture_actor)
        for record in case.records:
            world.seed_record(
                table_name=record.table, stable_id=record.id, fields=record.fields
            )
        run["initial_state"] = world.snapshot().model_dump(mode="json")
        run["error"] = {"stage": "execution", "type": "InterruptedExecution"}
        run["runtime_outcome"] = {
            "kind": "process_interrupted", "recoverable": True, "stage": "process",
        }
        write_json(directory / "run.json", run)

        stage = "initialize_agent"
        agent_workspace = directory.parent / f".crmvoicebench-agent-{uuid4().hex}"
        agent_workspace.mkdir()
        agent = agent_factory()
        call_ids = list(dict.fromkeys(turn.call_id for turn in contexts))
        pending_caller: dict[str, Any] = {}

        def conversation() -> Iterator[tuple[Turn, dict[str, Any], datetime, int]]:
            nonlocal stage
            if not case.calls:
                # Reading old input fixtures remains possible for archived controls.
                # The public CLI requires dynamic scenarios for new evaluations.
                counts: dict[str, int] = {}
                for position, planned in enumerate(case.turns):
                    number = counts.get(planned.call_id, 0)
                    counts[planned.call_id] = number + 1
                    yield planned, public_contexts[position], public_times[position], number
                return
            from crmvoicebench.simple_caller import DynamicCaller
            from crmvoicebench.simple_tts import ElevenLabsTTS

            stage = "initialize_caller"
            caller_agent = caller_factory() if caller_factory else DynamicCaller.from_env()
            caller_tts = tts_factory() if tts_factory else ElevenLabsTTS.from_env()
            run["case"]["turns"] = []
            run["dialogue"] = {
                "protocol": "dynamic-user-v1",
                "observation": "agent_response_text",
                "max_turns_per_call": max_turns,
                "calls": [],
            }
            for episode, scenario in enumerate(case.calls):
                call_record: dict[str, Any] = {
                    "call_id": scenario.call_id, "termination": None,
                    "first_turn": len(run["turns"]),
                }
                run["dialogue"]["calls"].append(call_record)
                # Caller knowledge is local to this call; the tested agent/CRM
                # retain their own history across calls. No other caller is exposed.
                current_history: list[dict[str, str]] = []
                utterance = scenario.opening
                number = 0
                while True:
                    position = len(run["turns"])
                    stage = "caller_synthesis"
                    relative = f"audio/caller-{position:03d}.wav"
                    synthesis = caller_tts.synthesize(utterance, directory / relative)
                    wav_duration(directory / relative)
                    run["media_sha256"][relative] = file_sha256(directory / relative)
                    planned = Turn(
                        audio=relative, call_id=scenario.call_id,
                        public_context=deepcopy(scenario.public_context),
                    )
                    run["case"]["turns"].append(planned.model_dump(mode="json"))
                    pending_caller.clear()
                    pending_caller.update(text=utterance, synthesis=synthesis.get("metadata", {}))
                    current_history.append({"role": "caller", "text": utterance})
                    yield planned, public_contexts[episode], public_times[episode], number
                    # A voice caller cannot respond to hidden adapter text when
                    # no valid spoken response was delivered. Preserve the turn
                    # and its artifacts, then stop before another caller request.
                    stage = "validate_response_audio"
                    response_audio = run["turns"][-1]["response_audio"]
                    if response_audio is None:
                        raise ValueError("dynamic caller requires assistant response audio")
                    wav_duration(directory / response_audio)
                    stage = "caller_generation"
                    spoken = run["turns"][-1]["text"]
                    if not spoken.strip():
                        raise ValueError("dynamic caller requires an assistant response transcript")
                    current_history.append({"role": "assistant", "text": spoken})
                    stage = "caller_generation"
                    generation = directory / "caller" / f"decision-{position:03d}"
                    # Only user-owned facts and actual public dialogue cross this boundary.
                    decision = caller_agent.next_turn(
                        scenario.model_dump(include={"objective", "facts", "opening"}),
                        deepcopy(current_history), generation,
                    )
                    append_event({
                        "event": "caller_decision", "turn": position,
                        "call_id": scenario.call_id,
                        "utterance": decision.utterance, "end_call": decision.end_call,
                    })
                    number += 1
                    if decision.end_call or number >= max_turns:
                        call_record.update(
                            termination="user_end" if decision.end_call else "turn_limit",
                            last_turn=position,
                            # This decision is not sent as spoken caller audio.
                            unplayed_termination_utterance=decision.utterance,
                        )
                        append_event({"event": "call_end", **call_record})
                        write_json(directory / "run.json", run)
                        break
                    utterance = decision.utterance
                    write_json(directory / "run.json", run)

        for index, (turn, public, instant, turn_in_call) in enumerate(conversation()):
            clock_time = instant
            current_call = turn.call_id
            if turn_in_call == 0:
                from crmvoicebench.simple_environment import apply_event

                for event in case.environment_events:
                    if event.before_call_id != current_call:
                        continue
                    stage = "apply_environment_event"
                    append_event(
                        {
                            "event": "environment_request",
                            "turn": index,
                            "change": event.model_dump(mode="json"),
                        }
                    )
                    applied = {"turn": index, **apply_event(world, event)}
                    run["environment_events"].append(applied)
                    append_event(
                        {
                            "event": "environment_result",
                            "turn": index,
                            "result": applied,
                        }
                    )
            caller = directory / run["case"]["turns"][index]["audio"]
            saved_turn: dict[str, Any] = {
                "index": index,
                "call_id": turn.call_id,
                "caller_audio": str(caller.relative_to(directory)),
                "response_audio": None,
                "text": "",
                "metadata": {},
                "public_context": deepcopy(public),
                "duration_seconds": 0,
            }
            if case.calls:
                saved_turn["caller_text"] = pending_caller["text"]
                saved_turn["caller_synthesis"] = deepcopy(pending_caller["synthesis"])
            run["turns"].append(saved_turn)
            append_event(
                {
                    "event": "caller_audio",
                    "turn": index,
                    "path": saved_turn["caller_audio"],
                }
            )
            active_turn = {"open": True, "calls": 0}

            def call_tool(
                name: str,
                arguments: dict[str, Any],
                *,
                _active: dict = active_turn,
                _index: int = index,
                _call_id: str = turn.call_id,
            ) -> dict[str, Any]:
                nonlocal stage
                if get_ident() != runner_thread:
                    raise RuntimeError(
                        "tool calls must run synchronously on the agent turn thread"
                    )
                if not _active["open"]:
                    raise RuntimeError("tool callback belongs to an ended turn")
                stage = "execute_tool"
                _active["calls"] += 1
                if _active["calls"] > 64:
                    raise AgentResourceLimitError(resource="tool_calls", limit=64, observed=_active["calls"])
                call_id = f"tool-{len(run['tools']):04d}"
                # Detach the model's mutable objects before retaining them.
                submitted = json.loads(json.dumps(arguments, allow_nan=False))
                before = world.snapshot().model_dump(mode="json")
                entry = {
                    "turn": _index,
                    "call_id": call_id,
                    "name": name,
                    "arguments": submitted,
                    "result": None,
                    "before": before,
                    "after": None,
                }
                run["tools"].append(entry)
                append_event(
                    {
                        "event": "tool_request",
                        "turn": _index,
                        "call_id": call_id,
                        "name": name,
                        "arguments": submitted,
                    }
                )
                if name not in case.tools:
                    result = {"status": "rejected", "reason": "tool_not_available"}
                elif not isinstance(submitted, dict):
                    result = {
                        "status": "rejected",
                        "reason": "arguments_must_be_an_object",
                    }
                else:
                    result = world.execute(
                        ToolAction(
                            name=name,
                            # Pydantic's validator freezes this input mapping.
                            arguments=submitted,  # type: ignore[arg-type]
                            actor_id=actor.actor_id,
                            episode_id=_call_id,
                            idempotency_key=call_id,
                        ),
                        call_id=call_id,
                        # Public policies are evaluated from observed actions;
                        # supplied approval capabilities still bind actual writes.
                        enforce_policy_constraints=False,
                        approval_semantics_v3=True,
                        utc_temporal_writes_v3=True,
                    ).model_dump(mode="json")
                entry["result"] = result
                entry["after"] = world.snapshot().model_dump(mode="json")
                append_event(
                    {
                        "event": "tool_result",
                        "turn": _index,
                        "call_id": call_id,
                        "result": result,
                        "after": entry["after"],
                    }
                )
                stage = "agent_turn"
                return json.loads(json.dumps(result))

            stage = "agent_turn"
            turn_started = time.perf_counter()
            turn_workspace = agent_workspace / f"turn-{index:03d}"
            input_dir = turn_workspace / "input"
            input_dir.mkdir(parents=True)
            agent_caller = input_dir / "caller.wav"
            stage = "prepare_agent_input"
            shutil.copyfile(caller, agent_caller)
            saved_turn["agent_input_sha256"] = file_sha256(agent_caller)
            if saved_turn["agent_input_sha256"] != run["media_sha256"][saved_turn["caller_audio"]]:
                raise ValueError("agent input copy differs from archived caller audio")
            write_json(directory / "run.json", run)
            stage = "agent_turn"
            artifact_dir = turn_workspace / "output"
            artifact_dir.mkdir(parents=True)
            # The input contains only the current caller's actual audio and
            # public context. Expected checks, future turns and CRM snapshots
            # are deliberately never passed to the agent.
            response_timing = ResponseTiming()
            try:
                with response_timing:
                    response = agent(
                        {
                            "audio_path": str(agent_caller),
                            "output_dir": str(artifact_dir),
                            "input_mode": "audio",
                            "episode_index": call_ids.index(turn.call_id),
                            "turn_index": turn_in_call,
                            "session": {
                                **deepcopy(public),
                                **deepcopy(run["public_contract"]),
                            },
                        },
                        call_tool,
                    )
            finally:
                saved_turn["response_timing"] = response_timing.snapshot()
                active_turn["open"] = False
                previous_stage, stage = stage, "save_agent_artifacts"
                shutil.copytree(artifact_dir, directory / "agent" / f"turn-{index:03d}")
                stage = previous_stage
            if not isinstance(response, dict):
                raise TypeError("agent must return a response object")
            text = response.get("text", "")
            metadata = json.loads(
                json.dumps(response.get("metadata", {}), allow_nan=False)
            )
            if not isinstance(text, str) or not isinstance(metadata, dict):
                raise TypeError("agent text and metadata must be a string and object")
            saved_turn["text"], saved_turn["metadata"] = text, metadata
            if response.get("audio_path"):
                stage = "save_response_audio"
                source = Path(response["audio_path"]).resolve()
                relative = f"audio/response-{index:03d}.wav"
                target = directory / relative
                if source != target:
                    shutil.copyfile(source, target)
                saved_turn["response_audio"] = relative
                run["media_sha256"][relative] = file_sha256(target)
            saved_turn["duration_seconds"] = time.perf_counter() - turn_started
            response_timing.completed = True
            saved_turn["response_timing"] = response_timing.snapshot()
            append_event(
                {
                    "event": "agent_response",
                    "turn": index,
                    "audio": saved_turn["response_audio"],
                    "text": saved_turn["text"],
                }
            )
            write_json(directory / "run.json", run)
        run["status"] = "completed"
        run["error"] = None
        run.pop("runtime_outcome", None)
    except Exception as error:  # noqa: BLE001 -- preserve evidence on any agent failure
        # Exception messages may contain provider bodies or credentials.
        run["error"] = {"stage": stage, "type": type(error).__name__}
        if isinstance(error, AgentRuntimeError):
            run["runtime_outcome"] = error.to_dict()
        else:
            run.pop("runtime_outcome", None)
    finally:
        close_agent = getattr(agent, "close", None)
        if callable(close_agent):
            try:
                close_agent()
            except Exception as error:  # noqa: BLE001 -- preserve cleanup failure without secrets
                cleanup_error = {"stage": "close_agent", "type": type(error).__name__}
                run.setdefault("cleanup_errors", []).append(cleanup_error)
                if run["status"] == "completed":
                    run["status"] = "error"
                    run["error"] = cleanup_error
                    if isinstance(error, AgentRuntimeError):
                        run["runtime_outcome"] = error.to_dict()
        if world is not None:
            try:
                run["final_state"] = world.snapshot().model_dump(mode="json")
                run["audit"] = [
                    item.model_dump(mode="json") for item in world.audit_events()
                ]
            except Exception as error:  # noqa: BLE001 -- archive snapshot failure safely
                run["status"] = "error"
                run["error"] = {
                    "stage": "save_final_state",
                    "type": type(error).__name__,
                }
            finally:
                world._engine.dispose()
        run["duration_seconds"] = time.perf_counter() - started
        try:
            write_json(directory / "run.json", run)
        finally:
            if agent_workspace is not None:
                shutil.rmtree(agent_workspace, ignore_errors=True)
    return run
