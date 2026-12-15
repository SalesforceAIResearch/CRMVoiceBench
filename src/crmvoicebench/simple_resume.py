"""Restart explicitly recoverable case attempts without replaying partial CRM state.

The source inventory, case definitions and provider settings are frozen before
dispatch. Completed business judgments are terminal, including FAIL and UNKNOWN.
Every recovery creates a new case/CRM/agent; old attempts are read-only evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .simple_models import Case
from .simple_run import file_sha256, load_factory, run_case, write_json

CONFIG_FORMAT = "crmvoicebench-simple-runtime-config-v1"
DEFAULT_CALLER = "crmvoicebench.simple_caller:create_caller"
DEFAULT_TTS = "crmvoicebench.simple_tts:create_tts"
LIVEKIT_AGENT = "crmvoicebench.simple_livekit_cascade:create_agent"
MIXED_LIVEKIT_AGENTS = {
    "crmvoicebench.simple_livekit_mixed:create_gpt_flagship_agent": "gpt_flagship",
    "crmvoicebench.simple_livekit_mixed:create_claude_light_agent": "claude_light",
    "crmvoicebench.simple_livekit_mixed:create_claude_flagship_agent": "claude_flagship",
}
AUDIO_CHAT_AGENT = "crmvoicebench.simple_audio_chat:create_agent"
_DEFAULTS: dict[str, str | None] = {
    "OPENAI_MODEL": "", "OPENAI_BASE_URL": "https://api.openai.com/v1",
    "OPENAI_ASR_MODEL": None, "OPENAI_TTS_MODEL": "gpt-4o-mini-tts",
    "OPENAI_TTS_VOICE": "alloy", "OPENAI_REALTIME_MODEL": "gpt-realtime-2.1",
    "OPENAI_REALTIME_VOICE": "marin", "OPENAI_REALTIME_TIMEOUT_SECONDS": "180",
    "GEMINI_LIVE_MODEL": "gemini-3.8-live", "GEMINI_LIVE_VOICE": "Aoede",
    "GEMINI_LIVE_TIMEOUT_SECONDS": "180", "CALLER_MODEL": "",
    "CALLER_REASONING_EFFORT": None, "CALLER_MAX_COMPLETION_TOKENS": "32768",
    "ELEVENLABS_MODEL": "eleven_flash_v2_5", "ELEVENLABS_VOICE_ID": "JBFqnCBsd6RMkjVDRZzb",
    "ELEVENLABS_BASE_URL": "https://api.elevenlabs.io/v1", "ELEVENLABS_LANGUAGE": "en",
    "ELEVENLABS_SEED": "0", "ELEVENLABS_ASR_MODEL": "scribe_v3",
    "ELEVENLABS_ASR_BASE_URL": "https://api.elevenlabs.io/v1",
    "OPENAI_JUDGE_MODEL": "gpt-6.1-sol", "OPENAI_JUDGE_REASONING_EFFORT": "high",
    "OPENAI_JUDGE_TIMEOUT_SECONDS": "300",
}
_LEGACY_CONFIG_KEYS = frozenset({
    *_DEFAULTS, "OPENAI_REALTIME_BASE_URL", "GEMINI_LIVE_PROJECT", "GEMINI_LIVE_LOCATION",
    "CALLER_BASE_URL", "OPENAI_JUDGE_BASE_URL", "OPENAI_JUDGE_SOURCE_MODEL",
    "OPENAI_JUDGE_SOURCE_REASONING_EFFORT",
})
_ELEVEN_DEFAULTS = {
    "ELEVEN_REALTIME_MODEL": "eleven_realtime_v1_mini",
    "ELEVEN_REALTIME_VOICE": "brian",
    "ELEVEN_REALTIME_TIMEOUT_SECONDS": "180",
}
_ELEVEN_CONFIG_KEYS = _LEGACY_CONFIG_KEYS | _ELEVEN_DEFAULTS.keys()
_GEMINI_CASCADE_DEFAULTS = {
    "GEMINI_CASCADE_PROJECT": "",
    "GEMINI_CASCADE_MODEL": "gemini-3.8-flash",
    "GEMINI_CASCADE_ASR_MODEL": "gemini-transcribe-1",
    "GEMINI_CASCADE_TTS_MODEL": "gemini-3.8-flash-lite-tts",
    "GEMINI_CASCADE_VOICE": "Kore",
    "GEMINI_CASCADE_TIMEOUT_SECONDS": "1260",
}
_CASCADE_CONFIG_KEYS = _ELEVEN_CONFIG_KEYS | _GEMINI_CASCADE_DEFAULTS.keys()
_PUBLIC_ADAPTER_DEFAULTS: dict[str, str | None] = {
    "OPENAI_AUDIO_CHAT_MODEL": "gpt-audio-1.5", "OPENAI_AUDIO_CHAT_VOICE": "alloy",
    "OPENAI_AUDIO_CHAT_TIMEOUT_SECONDS": "180", "OPENAI_AUDIO_CHAT_BASE_URL": None,
    "OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS": None,
    "MIXED_CASCADE_TIMEOUT_SECONDS": "1260",
    "ANTHROPIC_BACKEND": "api", "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
    "ANTHROPIC_MODEL": None, "ANTHROPIC_LIGHT_MODEL": None, "ANTHROPIC_FLAGSHIP_MODEL": None,
    "GOOGLE_CLOUD_PROJECT": "", "GOOGLE_CLOUD_LOCATION": None,
}
CONFIG_KEYS = _CASCADE_CONFIG_KEYS | _PUBLIC_ADAPTER_DEFAULTS.keys()


class ResumeValidationError(ValueError):
    """An intentionally public, credential-free recovery validation message."""


def _need(condition: Any, message: str) -> None:
    if not condition:
        raise ResumeValidationError(message)


def validate_runtime_configuration(configuration: Any) -> dict[str, Any]:
    _need(isinstance(configuration, dict) and configuration.get("format") == CONFIG_FORMAT,
          "source lacks a frozen runtime configuration; migrate it explicitly before resume")
    _need(configuration.get("tool_round_batches_per_turn") == 24,
          "resume cannot change the shared tool-round budget")
    environment = configuration.get("environment")
    _need(isinstance(environment, dict)
          and set(environment) in (CONFIG_KEYS, _CASCADE_CONFIG_KEYS, _ELEVEN_CONFIG_KEYS, _LEGACY_CONFIG_KEYS),
          "runtime configuration must contain the exact credential-free settings inventory")
    for name, value in environment.items():
        _need(value is None or isinstance(value, str) and len(value) <= 2048
              and not any(character in value for character in "\r\n\x00"),
              "invalid saved runtime setting")
        if name.endswith("_BASE_URL") and value:
            parsed = urlsplit(value)
            _need(parsed.scheme in {"https", "http"} and parsed.hostname
                  and not parsed.username and not parsed.password
                  and not parsed.query and not parsed.fragment
                  and (parsed.scheme == "https" or parsed.hostname in {"localhost", "127.0.0.1", "::1"}),
                  "provider endpoint settings must not contain credentials")
    for name in ("GEMINI_LIVE_TIMEOUT_SECONDS", "OPENAI_REALTIME_TIMEOUT_SECONDS",
                 "OPENAI_JUDGE_TIMEOUT_SECONDS"):
        value = float(environment[name])
        _need(math.isfinite(value) and value > 0, "invalid saved provider timeout")
    for name in ("ELEVEN_REALTIME_TIMEOUT_SECONDS", "GEMINI_CASCADE_TIMEOUT_SECONDS",
                 "OPENAI_AUDIO_CHAT_TIMEOUT_SECONDS", "MIXED_CASCADE_TIMEOUT_SECONDS"):
        if name in environment:
            value = float(environment[name])
            _need(math.isfinite(value) and value > 0, "invalid saved provider timeout")
    _need(int(environment["CALLER_MAX_COMPLETION_TOKENS"]) > 0, "invalid saved caller budget")
    if "ANTHROPIC_BACKEND" in environment:
        _need(environment["ANTHROPIC_BACKEND"] in {"api", "vertex"}, "invalid saved Anthropic backend")
    audio_budget = environment.get("OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS")
    if audio_budget is not None:
        _need(bool(re.fullmatch(r"[1-9][0-9]*", audio_budget)), "invalid saved audio completion budget")
    return deepcopy(configuration)


def capture_runtime_configuration() -> dict[str, Any]:
    """Capture effective built-in provider settings, never credentials or ADC paths."""
    environment = {name: os.environ.get(name, default) for name, default in _DEFAULTS.items()}
    environment.update({name: os.environ.get(name, default) for name, default in _ELEVEN_DEFAULTS.items()})
    environment.update({name: os.environ.get(name, default) for name, default in _GEMINI_CASCADE_DEFAULTS.items()})
    environment.update({name: os.environ.get(name, default) for name, default in _PUBLIC_ADAPTER_DEFAULTS.items()})
    environment.update({
        "GEMINI_LIVE_PROJECT": os.environ.get("GEMINI_LIVE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT", ""),
        "GEMINI_LIVE_LOCATION": os.environ.get("GEMINI_LIVE_LOCATION") or os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
        "GEMINI_CASCADE_PROJECT": os.environ.get("GEMINI_CASCADE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT", ""),
        "OPENAI_REALTIME_BASE_URL": os.environ.get("OPENAI_REALTIME_BASE_URL") or environment["OPENAI_BASE_URL"],
        "OPENAI_AUDIO_CHAT_BASE_URL": os.environ.get("OPENAI_AUDIO_CHAT_BASE_URL") or environment["OPENAI_BASE_URL"],
        "CALLER_BASE_URL": os.environ.get("CALLER_BASE_URL") or environment["OPENAI_BASE_URL"],
        "OPENAI_JUDGE_BASE_URL": os.environ.get("OPENAI_JUDGE_BASE_URL") or environment["OPENAI_BASE_URL"],
        "OPENAI_JUDGE_SOURCE_MODEL": os.environ.get("OPENAI_JUDGE_SOURCE_MODEL") or environment["OPENAI_JUDGE_MODEL"],
        "OPENAI_JUDGE_SOURCE_REASONING_EFFORT": os.environ.get("OPENAI_JUDGE_SOURCE_REASONING_EFFORT", environment["OPENAI_JUDGE_REASONING_EFFORT"]),
    })
    # These settings use truthy fallback rather than getenv's absent-only fallback.
    for name in ("OPENAI_JUDGE_MODEL", "OPENAI_JUDGE_REASONING_EFFORT",
                 "ELEVENLABS_ASR_MODEL", "ELEVENLABS_ASR_BASE_URL"):
        environment[name] = environment[name] or _DEFAULTS[name]
    return validate_runtime_configuration({
        "format": CONFIG_FORMAT, "environment": environment,
        "tool_round_batches_per_turn": 24,
    })


@contextmanager
def runtime_environment(configuration: dict[str, Any]) -> Iterator[None]:
    """Apply one saved configuration around the whole batch, then restore the host."""
    environment = validate_runtime_configuration(configuration)["environment"]
    previous = {name: os.environ.get(name) for name in CONFIG_KEYS}
    try:
        for name in CONFIG_KEYS - environment.keys():
            os.environ.pop(name, None)
        for name, value in environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def freeze_cases(directory: Path, selected: Sequence[tuple[Case, Path]]) -> dict[str, dict[str, str]]:
    """Save the actual initial case inputs, independent of mutable input paths."""
    sources = {}
    for case, _source in selected:
        path = directory / "cases" / f"{case.case_id}.json"
        write_json(path, case.model_dump(mode="json"))
        sources[case.case_id] = {"path": path.relative_to(directory).as_posix(), "sha256": file_sha256(path)}
    return sources


def _read(path: Path, root: Path, hashes: dict[str, str]) -> Any:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _need(key not in result, "duplicate JSON member in saved resume source")
            result[key] = value
        return result

    def nonfinite(_value):
        raise ResumeValidationError("nonfinite saved resume source")

    raw = path.read_bytes()
    value = json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)
    hashes[path.relative_to(root).as_posix()] = hashlib.sha256(raw).hexdigest()
    return value


def _inside(root: Path, name: str) -> Path:
    _need(isinstance(name, str) and name and not Path(name).is_absolute()
          and ".." not in Path(name).parts, "unsafe saved resume source path")
    path = root / name
    _need(path.resolve().is_relative_to(root), "saved resume source escapes its directory")
    return path


def _inactive(manifest: dict[str, Any]) -> None:
    process = manifest.get("process", {})
    if manifest.get("run_state") != "running":
        return
    _need(isinstance(process, dict) and process.get("host") == socket.gethostname(),
          "source batch is running on another or unknown host; verify it stopped before resume")
    pid = process.get("pid")
    _need(type(pid) is int and pid > 0, "invalid source process identity")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    except PermissionError:
        pass
    raise ResumeValidationError("source batch process is still alive; do not resume a running batch")


def plan_resume(source: Path, *, case_ids: Sequence[str] = ()) -> dict[str, Any]:
    """Purely offline selection; never infer recoverability from an error message."""
    from .simple_runtime_outcomes import load_runtime_outcome

    source = source.resolve()
    hashes: dict[str, str] = {}
    absent: list[str] = []
    manifest_path = source / "resume-manifest.json"
    if not manifest_path.exists():
        manifest_path = source / "manifest.json"
    manifest = _read(manifest_path, source, hashes)
    _need(isinstance(manifest, dict) and manifest.get("format") == "crmvoicebench-simple-v1",
          "unsupported batch manifest")
    if manifest_path.name == "resume-manifest.json":
        migration = manifest.get("migration", {})
        bindings = migration.get("source_files_sha256")
        _need(isinstance(bindings, dict) and bindings and migration.get("reason"),
              "historical resume manifest requires explicit original-source SHA bindings")
        for name, expected in bindings.items():
            path = _inside(source, name)
            _need(path != manifest_path and file_sha256(path) == expected,
                  "historical resume source binding mismatch")
            hashes[path.relative_to(source).as_posix()] = expected
    _inactive(manifest)
    inventory = manifest.get("cases")
    _need(isinstance(inventory, list) and inventory
          and all(isinstance(identity, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", identity)
                  for identity in inventory) and len(set(inventory)) == len(inventory),
          "invalid or duplicate batch case inventory")
    _need(len(case_ids) == len(set(case_ids)) and set(case_ids) <= set(inventory),
          "resume case scope contains a duplicate or unknown case")
    scope = set(case_ids) if case_ids else set(inventory)
    configuration = validate_runtime_configuration(manifest.get("runtime_configuration"))
    _need(manifest.get("agent") in {
              "openai", "realtime", "gemini-live", "gemini-cascade", "eleven-realtime",
              LIVEKIT_AGENT, AUDIO_CHAT_AGENT, *MIXED_LIVEKIT_AGENTS,
          }
          and manifest.get("caller") == DEFAULT_CALLER and manifest.get("caller_tts") == DEFAULT_TTS
          and manifest.get("judge") in {"openai", "none"},
          "automatic resume requires a supported adapter with recorded provider settings")
    _need(manifest.get("agent") != "eleven-realtime"
          or _ELEVEN_DEFAULTS.keys() <= configuration["environment"].keys(),
          "ElevenLabs resume requires frozen model, voice and timeout settings")
    _need(manifest.get("agent") not in {"gemini-cascade", LIVEKIT_AGENT}
          or all(configuration["environment"].get(name) for name in _GEMINI_CASCADE_DEFAULTS),
          "Gemini cascade resume requires frozen project, model, ASR, TTS, voice and timeout settings")
    if manifest.get("agent") in {LIVEKIT_AGENT, AUDIO_CHAT_AGENT, *MIXED_LIVEKIT_AGENTS}:
        _need(_PUBLIC_ADAPTER_DEFAULTS.keys() <= configuration["environment"].keys()
              or manifest.get("agent") == LIVEKIT_AGENT,
              "adapter resume requires frozen public provider settings")
        _need(manifest.get("agent_integration") == capture_agent_integration(manifest["agent"], configuration),
              "LiveKit resume requires matching frozen provider APIs, packages and budgets")
    maximum = manifest.get("max_turns_per_call")
    _need(type(maximum) is int and 1 <= maximum <= 100
          and manifest.get("dialogue_protocol") == "dynamic-user-v1",
          "invalid saved dialogue configuration")
    case_sources = manifest.get("case_sources")
    _need(isinstance(case_sources, dict) and set(case_sources) == set(inventory),
          "resume requires a frozen definition for every source case")
    execution = _inside(source, manifest.get("execution_root", "."))
    selected, retained, definitions = [], {}, {}
    for identity in inventory:
        if identity not in scope:
            continue
        binding = case_sources[identity]
        path = _inside(source, binding["path"])
        case = Case.model_validate(_read(path, source, hashes))
        _need(hashes[path.relative_to(source).as_posix()] == binding["sha256"]
              and case.case_id == identity and case.calls and not case.turns,
              f"frozen dynamic case mismatch: {identity}")
        definitions[identity] = case
        directory = execution / identity
        _need(directory.resolve().parent == execution.resolve(), "unsafe case directory")
        run_path, result_path = directory / "run.json", directory / "result.json"
        for candidate in (run_path, result_path, directory / "runtime-outcome.json"):
            if not candidate.exists():
                absent.append(candidate.relative_to(source).as_posix())
        result = _read(result_path, source, hashes) if result_path.exists() else None
        if result is not None:
            _need(result.get("case_id") == identity, "saved result identity mismatch")
            if result.get("status") in {"pass", "fail", "unknown"}:
                retained[identity] = "terminal_business_judgment_" + result["status"]
                continue
            _need(result.get("status") == "error", "invalid saved result status")
        if not run_path.exists():
            _need(result is None, "saved result is missing its bound run")
            _need(not directory.exists() or not (directory / "events.jsonl").exists(),
                  "partial attempt has no run snapshot; inspect before classifying")
            absent.append((directory / "events.jsonl").relative_to(source).as_posix())
            selected.append({"case_id": identity, "reason": "missing_attempt"})
            continue
        run = _read(run_path, source, hashes)
        _need(run.get("case", {}).get("case_id") == identity, "saved run identity mismatch")
        actual = Case.model_validate(run["case"]).model_dump(mode="json", exclude={"turns"})
        _need(actual == case.model_dump(mode="json", exclude={"turns"}),
              "saved run differs from the frozen initial case")
        if result is not None:
            _need(result.get("run_sha256") == hashes[run_path.relative_to(source).as_posix()],
                  "saved result/run SHA256 mismatch")
        if run.get("status") == "completed":
            retained[identity] = "completed_execution_use_eval_for_missing_or_failed_judge"
            continue
        outcome = load_runtime_outcome(directory, run)
        sidecar = directory / "runtime-outcome.json"
        if sidecar.exists():
            saved = _read(sidecar, source, hashes)
            for evidence in saved.get("evidence", []):
                bound = _inside(directory.resolve(), evidence["path"])
                hashes[bound.relative_to(source).as_posix()] = file_sha256(bound)
        if outcome and outcome["kind"] in {"transport_error", "process_interrupted"} and outcome["recoverable"] is True:
            selected.append({"case_id": identity, "reason": outcome["kind"],
                             "runtime_outcome": outcome})
        else:
            retained[identity] = "nonrecoverable_or_unclassified_execution"
    if case_ids:
        rejected = {identity: reason for identity, reason in retained.items() if identity in scope}
        _need(not rejected, f"requested cases are not eligible for restart: {rejected}")
    _need(selected, "no missing or explicitly recoverable cases to resume")
    return {
        "format": "crmvoicebench-simple-resume-plan-v1", "source": str(source),
        "manifest": manifest_path.relative_to(source).as_posix(),
        "manifest_sha256": hashes[manifest_path.relative_to(source).as_posix()],
        "configuration": configuration, "source_manifest": manifest,
        "selected": selected, "retained": retained,
        "source_file_sha256": hashes, "source_files_absent": absent, "definitions": definitions,
        "mode": "restart_whole_case_from_frozen_initial_crm",
    }


def capture_agent_integration(agent: str, configuration: dict[str, Any]) -> dict[str, Any] | None:
    """Bind code-defined adapter settings that are absent from the environment."""
    if agent == AUDIO_CHAT_AGENT:
        environment = validate_runtime_configuration(configuration)["environment"]
        return {
            "format": "crmvoicebench-audio-chat-integration-v1",
            "llm_model": environment["OPENAI_AUDIO_CHAT_MODEL"],
            "llm_generation_protocol": "chat_completions_audio",
            "max_completion_tokens": environment["OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS"],
            "evidence_protocol": "audio_chat_native_v1",
            "tool_round_batches_per_turn": 24, "tool_calls_per_turn": 64,
        }
    if agent in MIXED_LIVEKIT_AGENTS:
        from importlib.metadata import version

        from .simple_livekit_mixed import CONFIGS

        environment = validate_runtime_configuration(configuration)["environment"]
        tier = MIXED_LIVEKIT_AGENTS[agent]
        defaults = CONFIGS[tier]
        if tier == "gpt_flagship":
            model = environment["OPENAI_MODEL"] or defaults["model"]
        else:
            setting = "ANTHROPIC_LIGHT_MODEL" if tier == "claude_light" else "ANTHROPIC_FLAGSHIP_MODEL"
            model = environment[setting] or environment["ANTHROPIC_MODEL"] or defaults["model"]
        return {
            "format": "crmvoicebench-livekit-mixed-integration-v1", "llm_model": model,
            "asr_model": environment["OPENAI_ASR_MODEL"] or defaults["asr"],
            "tts_model": environment["OPENAI_TTS_MODEL"], "voice": environment["OPENAI_TTS_VOICE"],
            "llm_generation_protocol": "openai_responses" if tier == "gpt_flagship" else "anthropic_messages",
            "evidence_protocol": "livekit_cascade_stream_v1",
            "tool_round_batches_per_turn": 24, "tool_calls_per_turn": 64,
            "livekit_max_tool_steps": 25, "provider_http_attempts": 1,
            "packages": {package: version(package) for package in (
                "livekit-agents", "livekit-plugins-openai", "livekit-plugins-anthropic", "openai", "anthropic",
            )},
        }
    if agent == LIVEKIT_AGENT:
        from importlib.metadata import version

        environment = validate_runtime_configuration(configuration)["environment"]
        model = environment["GEMINI_CASCADE_MODEL"]
        carbon = model == "gemini-4-carbon"
        return {
            "format": "crmvoicebench-livekit-cascade-integration-v1", "llm_model": model,
            "llm_api_version": "v1beta1" if carbon else "v1",
            "llm_generation_config": {"maxOutputTokens": 65536} if carbon else {},
            "llm_generation_protocol": "livekit_agent_session_stream_generate_content_v1",
            "thinking_config": "provider_default",
            "asr_transport": "official_livekit_gemini_interactions_api",
            "asr_location": "us", "llm_tts_location": "global",
            "evidence_protocol": "livekit_cascade_stream_v1",
            "tool_round_batches_per_turn": 24, "tool_calls_per_turn": 64,
            "livekit_max_tool_steps": 25, "provider_http_attempts": 1,
            "packages": {package: version(package) for package in (
                "livekit-agents", "livekit-plugins-google", "google-genai",
            )},
        }
    if agent != "gemini-cascade":
        return None
    from .simple_gemini_cascade import (
        _CARBON_CONTINUATION_PROTOCOL,
        _CARBON_OUTPUT_LIMIT,
    )

    model = validate_runtime_configuration(configuration)["environment"]["GEMINI_CASCADE_MODEL"]
    carbon = model == "gemini-4-carbon"
    return {
        "format": "crmvoicebench-gemini-cascade-integration-v1", "llm_model": model,
        "llm_api_version": "v1beta1" if carbon else "v1",
        "llm_generation_config": {"maxOutputTokens": _CARBON_OUTPUT_LIMIT} if carbon else {},
        "llm_generation_protocol": _CARBON_CONTINUATION_PROTOCOL if carbon else "unary_generate_content_v1",
    }


def _guard(plan: dict[str, Any]) -> None:
    source = Path(plan["source"])
    for name, expected in plan["source_file_sha256"].items():
        _need(file_sha256(source / name) == expected, "resume source changed after planning")
    for name in plan["source_files_absent"]:
        _need(not (source / name).exists(), "resume source gained new evidence after planning")


def resume_batch(source: Path, output: Path, *, case_ids: Sequence[str] = (), jobs: int = 1) -> dict[str, Any]:
    """One explicit new attempt per selected case, retaining all source artifacts."""
    from .cli import _judge, _summary
    from .simple_eval import evaluate_run

    _need(type(jobs) is int and jobs > 0, "jobs must be a positive integer")
    source, output = source.resolve(), output.resolve()
    _need(not output.exists() and not output.is_relative_to(source),
          "resume output must be a new directory outside the source batch")
    plan = plan_resume(source, case_ids=case_ids)
    _guard(plan)
    original = plan["source_manifest"]
    integration = capture_agent_integration(original["agent"], plan["configuration"])
    if integration is not None and (
        original["agent"] in {LIVEKIT_AGENT, AUDIO_CHAT_AGENT, *MIXED_LIVEKIT_AGENTS}
        or integration["llm_model"] == "gemini-4-carbon"
    ):
        _need(original.get("agent_integration") == integration,
              "resume requires a matching frozen agent_integration; historical unbound or different "
              "wire settings need an explicitly reviewed integration transition")
    selected = [(plan["definitions"][row["case_id"]], source) for row in plan["selected"]]
    manifest = {key: deepcopy(original[key]) for key in (
        "format", "agent", "judge", "caller", "caller_tts", "max_turns_per_call", "dialogue_protocol",
    )}
    manifest.update({
        "cases": [case.case_id for case, _ in selected], "execution_root": ".",
        "runtime_configuration": plan["configuration"], "run_state": "running",
        "process": {"host": socket.gethostname(), "pid": os.getpid()},
        "created_at_utc": datetime.now(UTC).isoformat(),
        "resume": {key: value for key, value in plan.items()
                   if key not in {"definitions", "source_manifest", "configuration"}},
    })
    if integration is not None:
        manifest["agent_integration"] = integration
    # One process-wide context surrounds all workers; credentials remain supplied
    # by the environment and are never copied into the manifest.
    with runtime_environment(plan["configuration"]):
        factory = load_factory(original["agent"])
        caller_factory = load_factory(original["caller"])
        tts_factory = load_factory(original["caller_tts"])
        evaluator = _judge(original["judge"])
        output.mkdir(parents=True, exist_ok=False)
        manifest["case_sources"] = freeze_cases(output, selected)
        write_json(output / "manifest.json", manifest)
        results = []

        def execute(item):
            case, _ = item
            directory = output / case.case_id
            run_case(case, output / "cases", directory, agent_factory=factory,
                     agent_name=original["agent"], caller_factory=caller_factory,
                     tts_factory=tts_factory, max_turns=original["max_turns_per_call"])
            result = evaluate_run(directory, judge=evaluator)
            _need(result.get("case_id") == case.case_id, "recovered result identity mismatch")
            return result

        def record(result):
            results.append(result)
            positions = {case.case_id: index for index, (case, _) in enumerate(selected)}
            results.sort(key=lambda row: positions[row["case_id"]])
            write_json(output / "results.json", _summary(results))

        try:
            if jobs == 1:
                for item in selected:
                    record(execute(item))
            else:
                with ThreadPoolExecutor(max_workers=jobs) as pool:
                    futures = [pool.submit(execute, item) for item in selected]
                    for future in as_completed(futures):
                        record(future.result())
            _guard(plan)
        except BaseException:
            manifest["run_state"] = "interrupted"
            write_json(output / "manifest.json", manifest)
            raise
        manifest["run_state"] = "finished"
        write_json(output / "manifest.json", manifest)
    return _summary(results)
