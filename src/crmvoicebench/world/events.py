from __future__ import annotations

from datetime import UTC, datetime, timedelta

from crmvoicebench.types import (
    AuditEvent,
    EntityChange,
    ToolAction,
    ToolResult,
    freeze_mapping,
)
from crmvoicebench.world.models import AuditEventRow

_AUDIT_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


def occurred_at_for_sequence(sequence: int) -> datetime:
    return _AUDIT_EPOCH + timedelta(seconds=sequence)


def to_audit_event(row: AuditEventRow) -> AuditEvent:
    return AuditEvent(
        sequence=row.sequence,
        occurred_at=row.occurred_at,
        call_id=row.call_id,
        action=ToolAction(
            name=row.action_name,
            arguments=freeze_mapping(row.action_arguments),
            actor_id=row.actor_id,
            episode_id=row.episode_id,
            idempotency_key=row.idempotency_key,
            evidence_refs=tuple(row.evidence_refs),
        ),
        evidence_refs=tuple(row.evidence_refs),
        status=row.status,
        result=ToolResult.model_validate(row.result),
        entity_type=row.entity_type,
        entity_id=row.entity_id,
        old_values=freeze_mapping(row.old_values),
        new_values=freeze_mapping(row.new_values),
        changes=tuple(EntityChange.model_validate(change) for change in row.changes),
    )
