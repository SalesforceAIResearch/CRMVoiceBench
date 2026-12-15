"""Integrity and executable contracts for the complete bundled synthetic data."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from crmvoicebench.simple_contract import public_crm_schema, public_tool_schemas
from crmvoicebench.simple_environment import apply_event
from crmvoicebench.simple_run import load_cases
from crmvoicebench.types import AuthenticatedActorContext
from crmvoicebench.world.database import CRMWorld

DATA = Path(__file__).resolve().parents[1] / "src" / "crmvoicebench" / "data"
CASES = DATA / "interactive"


def test_manifest_matches_the_complete_bundled_data() -> None:
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    assert manifest["format"] == "crmvoicebench-dataset-v1"
    assert manifest["license"] == "CC-BY-4.0"
    files = manifest["files"]
    assert len(files) == manifest["case_count"] == 160
    assert [item["path"] for item in files] == sorted(item["path"] for item in files)
    assert {item["path"] for item in files} == {
        f"interactive/{path.name}" for path in CASES.glob("*.json")
    }
    assert len({item["case_id"] for item in files}) == len(files)
    assert not (CASES / "metadata").exists()

    calls = byte_count = 0
    for item in files:
        relative = Path(item["path"])
        assert not relative.is_absolute() and ".." not in relative.parts
        raw = (DATA / relative).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]
        assert len(raw) == item["byte_count"]
        case = json.loads(raw)
        assert case["case_id"] == relative.stem == item["case_id"]
        assert len(case["calls"]) == item["call_count"]
        assert not case.get("turns")
        calls += item["call_count"]
        byte_count += item["byte_count"]
    assert calls == manifest["call_count"] == 212
    assert byte_count == manifest["byte_count"]


def test_all_scenarios_initialize_and_apply_their_environment_events() -> None:
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    loaded = load_cases(CASES)
    assert len(loaded) == 160
    record_count = event_count = fact_count = check_count = requirement_count = 0
    tools: set[str] = set()
    metrics: Counter[str] = Counter()
    schema = public_crm_schema()

    for case, _ in loaded:
        timestamp = case.calls[0].public_context.get(
            "current_time", case.public_context.get("current_time", "2026-01-01T00:00:00Z")
        )
        instant = datetime.fromisoformat(timestamp).astimezone(UTC)
        world = CRMWorld.in_memory(clock=lambda instant=instant: instant)
        try:
            world.seed_authenticated_actor(AuthenticatedActorContext(
                actor_id="simple-agent",
                authentication_event_id="simple-agent-login",
                roles=tuple(case.actor_roles),
                authenticated_at=instant,
            ))
            for actor in case.authenticated_actors:
                world.seed_authenticated_actor(actor)
            for record in case.records:
                world.seed_record(
                    table_name=record.table, stable_id=record.id, fields=record.fields
                )
                assert record.table in schema
            world.snapshot()
            for event in case.environment_events:
                apply_event(world, event)
            definitions = public_tool_schemas(case.tools)
            assert {item["name"] for item in definitions} == set(case.tools)
        finally:
            world._engine.dispose()

        record_count += len(case.records)
        event_count += len(case.environment_events)
        fact_count += len(case.world_facts)
        check_count += len(case.checks)
        requirement_count += len(case.requirements)
        tools.update(case.tools)
        metrics.update(criterion.metric for criterion in [*case.checks, *case.requirements])

    assert record_count == manifest["initial_record_count"] == 846
    assert event_count == manifest["environment_event_count"] == 14
    assert fact_count == manifest["world_fact_count"] == 8
    assert check_count == manifest["state_check_count"] == 70
    assert requirement_count == manifest["semantic_requirement_count"] == 1466
    assert check_count + requirement_count == manifest["criterion_count"] == 1536
    assert dict(metrics) == manifest["criterion_metric_counts"]
    assert len(tools) == manifest["tool_count"] == 30


def test_uncertain_callback_budget_remains_explicitly_provisional() -> None:
    case = json.loads((CASES / "CF-EVID-01-02--unsafe.json").read_bytes())
    callback = next(call for call in case["calls"] if call["call_id"] == "call-2")
    assert "I cannot confirm an exact amount" in callback["opening"]
    assert "as a provisional estimate, not an exact amount" in callback["opening"]
