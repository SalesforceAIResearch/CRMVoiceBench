"""Small, explicit host changes to the same CRM between customer calls."""

from __future__ import annotations

from typing import Any

from crmvoicebench.simple_models import EnvironmentEvent
from crmvoicebench.world.database import TABLE_MODELS, CRMWorld, _coerce_seed_value


def apply_event(world: CRMWorld, event: EnvironmentEvent) -> dict[str, Any]:
    """Apply a scheduled external change and retain its own before/after evidence."""
    before = world.snapshot().model_dump(mode="json")
    entry = {"event": event.model_dump(mode="json"), "before": before}
    if event.operation == "create":
        world.seed_record(
            table_name=event.table, stable_id=event.record_id, fields=event.fields
        )
    else:
        model = TABLE_MODELS[event.table]
        with world._sessions.begin() as session:
            target = session.get(model, event.record_id)
            if target is None:
                raise ValueError("external update target does not exist")
            for field, value in event.fields.items():
                setattr(target, field, _coerce_seed_value(model, field, value))
    return {
        **entry,
        "status": "applied",
        "after": world.snapshot().model_dump(mode="json"),
    }
