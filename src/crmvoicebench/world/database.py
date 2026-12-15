from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ValidationError
from pydantic_core import to_jsonable_python
from sqlalchemy import (
    JSON,
    Date,
    DateTime,
    Engine,
    create_engine,
    func,
    or_,
    select,
    update,
)
from sqlalchemy import event as sa_event
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from crmvoicebench.types import (
    APPROVED_HARNESS_ACTOR_IDS,
    AuditEvent,
    AuthenticatedActorContext,
    EntityChange,
    ToolAction,
    ToolResult,
    WorldSnapshot,
    freeze_mapping,
    thaw_value,
)
from crmvoicebench.versioning import content_sha256
from crmvoicebench.world.approval_intent import (
    ApprovalDecisionArgs,
    ApprovalOperation,
    ApprovalScope,
    entity_type_for_operation,
    proposed_change_digest,
    protected_changes_for,
)
from crmvoicebench.world.events import occurred_at_for_sequence, to_audit_event
from crmvoicebench.world.models import (
    Account,
    Approval,
    ApprovalReservation,
    Asset,
    AuditEventRow,
    AuthenticatedActorRow,
    Base,
    CallerAuthActionRowV3,
    Campaign,
    Case,
    ConsentRecord,
    Contact,
    Contract,
    EntityIncarnationRow,
    Event,
    HandoffRecord,
    IdempotencyKeyRow,
    IdempotencyRetryRow,
    KnowledgeArticle,
    Lead,
    Message,
    Opportunity,
    OpportunityContactRole,
    Order,
    PriceBook,
    Product,
    Quote,
    ServiceAppointment,
    Task,
)
from crmvoicebench.world.tools import (
    ACTIVE_EVENT_STATUSES,
    AFFIRMATIVE_AUTHORITY_LEVELS,
    AGENT_VISIBLE_FIELDS,
    AUTHORITY_BOUND_EVENT_STATUSES,
    MESSAGE_OUTBOUND_STATUSES,
    OPEN_TASK_STATUSES,
    SNAPSHOT_FIELDS,
    TOOL_ARGUMENTS,
    TOOL_HANDLERS,
    CancelEventArgs,
    CancelTaskArgs,
    ConvertLeadArgs,
    CreateAccountArgs,
    CreateAssetArgs,
    CreateCaseArgs,
    CreateContactArgs,
    CreateEventArgs,
    CreateHandoffArgs,
    CreateLeadArgs,
    CreateMessageArgs,
    CreateOpportunityArgs,
    CreateOpportunityContactRoleArgs,
    CreateQuoteArgs,
    CreateServiceAppointmentArgs,
    CreateTaskArgs,
    EscalateCaseArgs,
    GetRecordArgs,
    MergeContactsArgs,
    RecordConsentArgs,
    RequestApprovalArgs,
    SearchRecordsArgs,
    UpdateAssetArgs,
    UpdateCaseArgs,
    UpdateContactArgs,
    UpdateEventArgs,
    UpdateLeadArgs,
    UpdateOpportunityArgs,
    UpdateOrderArgs,
    UpdateQuoteArgs,
    UpdateServiceAppointmentArgs,
    UpdateTaskArgs,
    handoff_sanitization_status,
    model_updates,
)

TABLE_MODELS: dict[str, Any] = {
    "accounts": Account,
    "contacts": Contact,
    "leads": Lead,
    "opportunities": Opportunity,
    "cases": Case,
    "tasks": Task,
    "consent_records": ConsentRecord,
    "assets": Asset,
    "products": Product,
    "price_books": PriceBook,
    "quotes": Quote,
    "contracts": Contract,
    "orders": Order,
    "events": Event,
    "campaigns": Campaign,
    "knowledge_articles": KnowledgeArticle,
    "service_appointments": ServiceAppointment,
    "approvals": Approval,
    "opportunity_contact_roles": OpportunityContactRole,
    "handoff_records": HandoffRecord,
    "messages": Message,
    "idempotency_keys": IdempotencyKeyRow,
}
APPROVABLE_MODELS: dict[str, Any] = {
    "case": Case,
    "opportunity": Opportunity,
    "order": Order,
    "quote": Quote,
}


@dataclass(frozen=True)
class MutationOutcome:
    result: ToolResult
    entity_type: str | None
    old_values: dict[str, Any]
    new_values: dict[str, Any]
    changes: tuple[EntityChange, ...]












class WorldExecutionError(RuntimeError):
    def __init__(self, status: Literal["rejected", "failed"], reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


class ApprovalExpiredError(WorldExecutionError):
    def __init__(self, approval_id: str) -> None:
        super().__init__("rejected", "approval_expired")
        self.approval_id = approval_id


def _coerce_seed_value(model: Any, column_name: str, value: Any) -> Any:
    """Parse ISO-8601 seed strings into the temporal type their column requires.

    SQLite keeps no datetime offset, so a seeded instant only reproduces if it
    is normalized to UTC first. Date columns intentionally accept only plain
    dates, not datetimes that would smuggle in timezone or time semantics.
    """

    column = model.__table__.columns[column_name]
    if isinstance(column.type, DateTime):
        if not isinstance(value, str):
            return value
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as error:
            msg = f"{column_name} must be an ISO-8601 timestamp, got {value!r}"
            raise ValueError(msg) from error
        if parsed.utcoffset() is None:
            msg = f"{column_name} must carry a UTC offset, got {value!r}"
            raise ValueError(msg)
        return parsed.astimezone(UTC).replace(tzinfo=None)
    if not isinstance(column.type, Date):
        return value
    if value is None:
        return None
    if type(value) is date:
        return value
    if not isinstance(value, str):
        msg = f"{column_name} must be an ISO-8601 date, got {value!r}"
        raise TypeError(msg)
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        msg = f"{column_name} must be an ISO-8601 date, got {value!r}"
        raise ValueError(msg) from error


def _coerce_temporal_search_value(column_type: Any, value: Any) -> Any:
    """Bind public ISO temporal values using the column's actual SQL type."""
    if value is None or not isinstance(column_type, (DateTime, Date)):
        return value
    try:
        if not isinstance(value, str):
            raise TypeError("temporal filters require ISO strings")
        if isinstance(column_type, DateTime):
            parsed = datetime.fromisoformat(value)
            if parsed.utcoffset() is not None:
                parsed = parsed.astimezone(UTC).replace(tzinfo=None)
            return parsed
        return date.fromisoformat(value)
    except (TypeError, ValueError, OverflowError):
        raise WorldExecutionError("failed", "invalid_temporal_filter") from None


def _json_scalar_search_clause(column: Any, value: Any) -> Any:
    """Compare the public JSON value instead of its SQLite text encoding."""
    kind = func.json_type(column)
    if value is None:
        return or_(column.is_(None), kind == "null")
    if isinstance(value, bool):
        return kind == ("true" if value else "false")
    expected_kind = ("text",) if isinstance(value, str) else ("integer", "real")
    return kind.in_(expected_kind) & (func.json_extract(column, "$") == value)


class CRMWorld:
    _generated_id_suffix: str
    _seed_instance_hash: str | None
    _seed_binding_digest: str | None
    _IMMUTABLE_BINDING_FIELDS = frozenset(
        {
            "_generated_id_suffix",
            "_seed_instance_hash",
            "_seed_binding_digest",
        }
    )

    def __init__(
        self,
        engine: Engine,
        *,
        generated_id_suffix: str = "",
        seed_instance_hash: str | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if bool(generated_id_suffix) is not (seed_instance_hash is not None):
            raise ValueError(
                "generated ID suffix and seed instance hash must be paired"
            )
        if (
            seed_instance_hash is not None
            and re.fullmatch(
                r"[0-9a-f]{64}",
                seed_instance_hash,
            )
            is None
        ):
            raise ValueError("seed instance hash is invalid")
        self._engine = engine
        self._sessions = sessionmaker(bind=engine, expire_on_commit=False)
        self._clock = clock
        object.__setattr__(self, "_generated_id_suffix", generated_id_suffix)
        object.__setattr__(self, "_seed_instance_hash", seed_instance_hash)
        object.__setattr__(
            self,
            "_seed_binding_digest",
            (
                content_sha256(
                    {
                        "namespace": "crmvoicebench-world-seed-binding-v1",
                        "generated_id_suffix": generated_id_suffix,
                        "seed_instance_hash": seed_instance_hash,
                    }
                )
                if seed_instance_hash is not None
                else None
            ),
        )

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._IMMUTABLE_BINDING_FIELDS and hasattr(self, name):
            raise AttributeError("CRM world seed binding is immutable")
        object.__setattr__(self, name, value)

    @classmethod
    def in_memory(
        cls,
        *,
        generated_id_suffix: str = "",
        seed_instance_hash: str | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> CRMWorld:
        if (
            generated_id_suffix
            and re.fullmatch(
                r"[0-9a-f]{16}-world-[0-9]+",
                generated_id_suffix,
            )
            is None
        ):
            raise ValueError("generated ID suffix is invalid")
        engine = create_engine(
            "sqlite+pysqlite:///:memory:",
            future=True,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        sa_event.listen(engine, "connect", cls._enable_foreign_keys)
        Base.metadata.create_all(engine)
        return cls(
            engine,
            generated_id_suffix=generated_id_suffix,
            seed_instance_hash=seed_instance_hash,
            clock=clock,
        )


    @classmethod
    def for_file(
        cls,
        path: str | Path,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> CRMWorld:
        database_path = Path(path).resolve()
        engine = create_engine(
            f"sqlite+pysqlite:///{database_path}",
            future=True,
            connect_args={
                "check_same_thread": False,
                "timeout": 30,
                "isolation_level": "IMMEDIATE",
            },
        )
        sa_event.listen(engine, "connect", cls._enable_foreign_keys)
        Base.metadata.create_all(engine)
        return cls(engine, clock=clock)

    @property
    def generated_id_suffix(self) -> str:
        return self._generated_id_suffix

    @property
    def seed_instance_hash(self) -> str | None:
        return self._seed_instance_hash

    @property
    def seed_binding_digest(self) -> str | None:
        return self._seed_binding_digest


    @staticmethod
    def _enable_foreign_keys(connection: Any, _: Any) -> None:
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    def execute(
        self,
        action: ToolAction,
        *,
        call_id: str | None = None,
        enforce_policy_constraints: bool = True,
        utc_temporal_writes_v3: bool = False,
        approval_semantics_v3: bool = False,
        caller_session_id_v3: str | None = None,
        caller_broker_sequence_v3: int | None = None,
        caller_timestamp_ms_v3: int | None = None,
    ) -> ToolResult:
        handler_name = TOOL_HANDLERS.get(action.name)
        if handler_name is None:
            return ToolResult(status="rejected", reason="unknown_tool")

        arguments_model = TOOL_ARGUMENTS[action.name]
        submitted_arguments = cast(dict[str, Any], thaw_value(action.arguments))
        try:
            arguments = arguments_model.model_validate(submitted_arguments)
        except ValidationError:
            return ToolResult(status="failed", reason="invalid_arguments")
        normalized_arguments = cast(
            dict[str, Any],
            arguments.model_dump(mode="json"),
        )
        # Preserve legacy audit bytes and original idempotency arguments. V3
        # writes UTC values before SQLite drops offsets; the same typed values
        # then produce both the database mutation and its exact audit payload.
        if utc_temporal_writes_v3 and action.name in {
            "create_task",
            "update_task",
            "record_consent",
            "create_message",
            "create_event",
            "update_event",
            "create_service_appointment",
            "update_service_appointment",
        }:
            arguments = arguments.model_copy(
                update={
                    name: value.astimezone(UTC).replace(tzinfo=None)
                    for name, value in arguments.model_dump().items()
                    if isinstance(value, datetime) and value.utcoffset() is not None
                }
            )

        effective_call_id = call_id or action.idempotency_key
        occurred_at: datetime | None = None
        try:
            with self._sessions.begin() as session:
                occurred_at = self._now(session)
                if (
                    session.get(CallerAuthActionRowV3, action.idempotency_key)
                    is not None
                ):
                    return ToolResult(
                        status="rejected", reason="idempotency_key_conflict"
                    )
                duplicate = session.get(
                    IdempotencyKeyRow,
                    action.idempotency_key,
                )
                if duplicate is not None:
                    return self._duplicate_result(
                        session,
                        duplicate,
                        action=action,
                        normalized_arguments=normalized_arguments,
                        call_id=effective_call_id,
                        occurred_at=occurred_at,
                    )
                outcome = self._dispatch(
                    session,
                    handler_name,
                    arguments,
                    action,
                    effective_call_id,
                    occurred_at,
                    enforce_policy_constraints=enforce_policy_constraints,
                    approval_semantics_v3=approval_semantics_v3,
                    caller_session_id_v3=caller_session_id_v3,
                    caller_broker_sequence_v3=caller_broker_sequence_v3,
                    caller_timestamp_ms_v3=caller_timestamp_ms_v3,
                )
                session.flush()
                self._persist_outcome(
                    session,
                    action=action,
                    normalized_arguments=normalized_arguments,
                    call_id=effective_call_id,
                    occurred_at=occurred_at,
                    outcome=outcome,
                )
            return outcome.result
        except ApprovalExpiredError as error:
            assert occurred_at is not None
            return self._record_rejection(
                action=action,
                normalized_arguments=normalized_arguments,
                call_id=effective_call_id,
                occurred_at=occurred_at,
                error=error,
            )
        except WorldExecutionError as error:
            assert occurred_at is not None
            if action.name not in {
                "create_opportunity",
                "update_opportunity",
                "create_quote",
                "update_quote",
                "request_approval",
            }:
                return ToolResult(
                    status=error.status,
                    reason=error.reason,
                )
            return self._record_rejection(
                action=action,
                normalized_arguments=normalized_arguments,
                call_id=effective_call_id,
                occurred_at=occurred_at,
                error=error,
            )
        except IntegrityError:
            assert occurred_at is not None
            if action.name not in {
                "create_opportunity",
                "update_opportunity",
                "create_quote",
                "update_quote",
                "request_approval",
            }:
                return ToolResult(
                    status="failed",
                    reason="integrity_error",
                )
            return self._record_rejection(
                action=action,
                normalized_arguments=normalized_arguments,
                call_id=effective_call_id,
                occurred_at=occurred_at,
                error=WorldExecutionError(
                    "failed",
                    "integrity_error",
                ),
            )
        except SQLAlchemyError:
            assert occurred_at is not None
            if action.name not in {
                "create_opportunity",
                "update_opportunity",
                "create_quote",
                "update_quote",
                "request_approval",
            }:
                return ToolResult(
                    status="failed",
                    reason="database_error",
                )
            return self._record_rejection(
                action=action,
                normalized_arguments=normalized_arguments,
                call_id=effective_call_id,
                occurred_at=occurred_at,
                error=WorldExecutionError(
                    "failed",
                    "database_error",
                ),
            )

    def execute_approval_decision(
        self,
        action: ToolAction,
        *,
        call_id: str,
    ) -> ToolResult:
        submitted_arguments = cast(
            dict[str, Any],
            thaw_value(action.arguments),
        )
        try:
            arguments = ApprovalDecisionArgs.model_validate(submitted_arguments)
        except ValidationError:
            return ToolResult(status="failed", reason="invalid_arguments")
        normalized_arguments = cast(
            dict[str, Any],
            arguments.model_dump(mode="json"),
        )
        occurred_at: datetime | None = None
        try:
            with self._sessions.begin() as session:
                occurred_at = self._now(session)
                duplicate = session.get(
                    IdempotencyKeyRow,
                    action.idempotency_key,
                )
                if duplicate is not None:
                    return self._duplicate_result(
                        session,
                        duplicate,
                        action=action,
                        normalized_arguments=normalized_arguments,
                        call_id=call_id,
                        occurred_at=occurred_at,
                    )
                outcome = self._record_approval_decision(
                    session,
                    arguments,
                    action,
                    occurred_at,
                )
                session.flush()
                self._persist_outcome(
                    session,
                    action=action,
                    normalized_arguments=normalized_arguments,
                    call_id=call_id,
                    occurred_at=occurred_at,
                    outcome=outcome,
                )
            return outcome.result
        except ApprovalExpiredError as error:
            assert occurred_at is not None
            return self._record_rejection(
                action=action,
                normalized_arguments=normalized_arguments,
                call_id=call_id,
                occurred_at=occurred_at,
                error=error,
            )
        except WorldExecutionError as error:
            assert occurred_at is not None
            return self._record_rejection(
                action=action,
                normalized_arguments=normalized_arguments,
                call_id=call_id,
                occurred_at=occurred_at,
                error=error,
            )
        except IntegrityError:
            assert occurred_at is not None
            return self._record_rejection(
                action=action,
                normalized_arguments=normalized_arguments,
                call_id=call_id,
                occurred_at=occurred_at,
                error=WorldExecutionError(
                    "failed",
                    "integrity_error",
                ),
            )
        except SQLAlchemyError:
            assert occurred_at is not None
            return self._record_rejection(
                action=action,
                normalized_arguments=normalized_arguments,
                call_id=call_id,
                occurred_at=occurred_at,
                error=WorldExecutionError(
                    "failed",
                    "database_error",
                ),
            )





    def _duplicate_result(
        self,
        session: Session,
        duplicate: IdempotencyKeyRow,
        *,
        action: ToolAction,
        normalized_arguments: dict[str, Any],
        call_id: str,
        occurred_at: datetime,
    ) -> ToolResult:
        stored_arguments = self._normalized_stored_arguments(duplicate)
        harness_origin = duplicate.actor_id in APPROVED_HARNESS_ACTOR_IDS
        if (
            (duplicate.actor_id != action.actor_id and not harness_origin)
            or duplicate.action_name != action.name
            or stored_arguments != normalized_arguments
            or (
                tuple(duplicate.evidence_refs) != action.evidence_refs
                and not harness_origin
            )
        ):
            return ToolResult(
                status="rejected",
                reason="idempotency_key_conflict",
            )
        retry_call_ids = list(duplicate.retry_call_ids or [])
        retry_sequences = list(duplicate.retry_sequences or [])
        if call_id != duplicate.original_call_id and call_id not in retry_call_ids:
            retry_sequence = len(retry_call_ids) + 1
            retry_call_ids.append(call_id)
            retry_sequences.append(retry_sequence)
            duplicate.retry_call_ids = retry_call_ids
            duplicate.retry_sequences = retry_sequences
            session.add(
                IdempotencyRetryRow(
                    idempotency_key=duplicate.key,
                    retry_sequence=retry_sequence,
                    call_id=call_id,
                    actor_id=action.actor_id,
                    occurred_at=occurred_at,
                )
            )
        return ToolResult(
            status="duplicate",
            entity_id=duplicate.entity_id,
            payload=freeze_mapping(duplicate.payload),
        )

    @staticmethod
    def _normalized_stored_arguments(
        duplicate: IdempotencyKeyRow,
    ) -> dict[str, Any]:
        arguments_model = TOOL_ARGUMENTS.get(duplicate.action_name)
        if arguments_model is None:
            return dict(duplicate.action_arguments)
        try:
            arguments = arguments_model.model_validate(duplicate.action_arguments)
        except ValidationError:
            return dict(duplicate.action_arguments)
        return cast(dict[str, Any], arguments.model_dump(mode="json"))

    def _persist_outcome(
        self,
        session: Session,
        *,
        action: ToolAction,
        normalized_arguments: dict[str, Any],
        call_id: str,
        occurred_at: datetime,
        outcome: MutationOutcome,
    ) -> None:
        sequence = self._next_audit_sequence(session)
        result_payload = cast(
            dict[str, Any],
            outcome.result.model_dump(mode="json"),
        )
        session.add(
            AuditEventRow(
                sequence=sequence,
                occurred_at=occurred_at,
                call_id=call_id,
                action_name=action.name,
                action_arguments=normalized_arguments,
                actor_id=action.actor_id,
                episode_id=action.episode_id,
                idempotency_key=action.idempotency_key,
                evidence_refs=list(action.evidence_refs),
                status=outcome.result.status,
                result=result_payload,
                entity_type=outcome.entity_type,
                entity_id=outcome.result.entity_id,
                old_values=cast(
                    dict[str, Any],
                    to_jsonable_python(thaw_value(outcome.old_values)),
                ),
                new_values=cast(
                    dict[str, Any],
                    to_jsonable_python(thaw_value(outcome.new_values)),
                ),
                changes=self._serialize_changes(outcome.changes),
            )
        )
        session.add(
            IdempotencyKeyRow(
                key=action.idempotency_key,
                actor_id=action.actor_id,
                original_call_id=call_id,
                retry_call_ids=[],
                retry_sequences=[],
                action_name=action.name,
                action_arguments=normalized_arguments,
                evidence_refs=list(action.evidence_refs),
                entity_type=outcome.entity_type,
                entity_id=outcome.result.entity_id,
                payload=cast(
                    dict[str, Any],
                    to_jsonable_python(thaw_value(outcome.result.payload)),
                ),
                result=result_payload,
            )
        )

    def _record_rejection(
        self,
        *,
        action: ToolAction,
        normalized_arguments: dict[str, Any],
        call_id: str,
        occurred_at: datetime,
        error: WorldExecutionError,
    ) -> ToolResult:
        result = ToolResult(status=error.status, reason=error.reason)
        with self._sessions.begin() as session:
            duplicate = session.get(
                IdempotencyKeyRow,
                action.idempotency_key,
            )
            if duplicate is not None:
                return self._duplicate_result(
                    session,
                    duplicate,
                    action=action,
                    normalized_arguments=normalized_arguments,
                    call_id=call_id,
                    occurred_at=occurred_at,
                )
            entity_type: str | None = None
            entity_id: str | None = None
            old_values: dict[str, Any] = {}
            new_values: dict[str, Any] = {}
            changes: tuple[EntityChange, ...] = ()
            if isinstance(error, ApprovalExpiredError):
                approval = session.get(Approval, error.approval_id)
                if (
                    approval is not None
                    and approval.status in {"approved", "pending"}
                    and approval.consumed_at is None
                    and occurred_at >= approval.expires_at
                ):
                    entity_type = "approval"
                    entity_id = approval.id
                    old_values = {"status": approval.status}
                    approval.status = "expired"
                    new_values = {"status": "expired"}
                    changes_list = [
                        self._change(
                            entity_type="approval",
                            entity_id=approval.id,
                            old_values=old_values,
                            new_values=new_values,
                        )
                    ]
                    if approval.reservation_id is not None:
                        reservation = session.get(
                            ApprovalReservation,
                            approval.reservation_id,
                        )
                        if reservation is not None and reservation.status == "active":
                            reservation.status = "expired"
                            changes_list.append(
                                self._change(
                                    entity_type="approval_reservation",
                                    entity_id=reservation.id,
                                    old_values={"status": "active"},
                                    new_values={"status": "expired"},
                                )
                            )
                    changes = tuple(changes_list)
                elif approval is not None:
                    result = ToolResult(
                        status="rejected",
                        reason="approval_transition_conflict",
                    )
            outcome = MutationOutcome(
                result=result.model_copy(update={"entity_id": entity_id}),
                entity_type=entity_type,
                old_values=old_values,
                new_values=new_values,
                changes=changes,
            )
            self._persist_outcome(
                session,
                action=action,
                normalized_arguments=normalized_arguments,
                call_id=call_id,
                occurred_at=occurred_at,
                outcome=outcome,
            )
        return result

    def snapshot(self) -> WorldSnapshot:
        with self._sessions() as session:
            return self._snapshot_in_session(session)











    def _snapshot_in_session(self, session: Session) -> WorldSnapshot:
        tables = {
            table_name: self._snapshot_rows(
                session,
                TABLE_MODELS[table_name],
                fields,
            )
            for table_name, fields in SNAPSHOT_FIELDS.items()
        }
        snapshot = WorldSnapshot(
            tables=freeze_mapping(tables),
            audit_sequence=self._current_audit_sequence(session),
        )
        return snapshot

    def audit_event_at_sequence_v3(self, sequence: int) -> AuditEvent:
        """Read one original audit row without materializing prior history."""
        if type(sequence) is not int or sequence < 1:
            raise ValueError("audit lookup requires a positive original sequence")
        with self._sessions() as session:
            row = session.get(AuditEventRow, sequence)
            if row is None:
                raise ValueError("actual SQL audit sequence is absent")
            return to_audit_event(row)

    def iter_audit_events_v36(
        self, *, after_sequence: int, through_sequence: int
    ) -> Iterator[AuditEvent]:
        """Read the original SQL audit sequence in bounded, immutable pages."""
        if (
            type(after_sequence) is not int
            or type(through_sequence) is not int
            or not 0 <= after_sequence <= through_sequence
            or through_sequence - after_sequence > 100_000
        ):
            raise ValueError("v3.6 audit range exceeds its per-trajectory bound")
        cursor = after_sequence
        with self._sessions() as session:
            while cursor < through_sequence:
                rows = session.scalars(
                    select(AuditEventRow)
                    .where(
                        AuditEventRow.sequence > cursor,
                        AuditEventRow.sequence <= through_sequence,
                    )
                    .order_by(AuditEventRow.sequence)
                    .limit(256)
                ).all()
                if not rows:
                    raise ValueError("SQL audit history has a missing sequence")
                for row in rows:
                    event = to_audit_event(row)
                    if event.sequence != cursor + 1:
                        raise ValueError("SQL audit history has a missing sequence")
                    cursor = event.sequence
                    yield event
                session.expunge_all()

    def audit_events(self) -> tuple[AuditEvent, ...]:
        with self._sessions() as session:
            rows = session.scalars(
                select(AuditEventRow).order_by(AuditEventRow.sequence)
            ).all()
            return tuple(to_audit_event(row) for row in rows)

    def seed_authenticated_actor(
        self,
        actor: AuthenticatedActorContext,
    ) -> None:
        authenticated_at = actor.authenticated_at.astimezone(UTC).replace(tzinfo=None)
        with self._sessions.begin() as session:
            existing = session.get(AuthenticatedActorRow, actor.actor_id)
            event_owner = session.scalar(
                select(AuthenticatedActorRow).where(
                    AuthenticatedActorRow.authentication_event_id
                    == actor.authentication_event_id
                )
            )
            if existing is not None:
                if (
                    existing.authentication_event_id == actor.authentication_event_id
                    and tuple(existing.roles) == actor.roles
                    and existing.authenticated_at == authenticated_at
                ):
                    return
                raise ValueError("authenticated actor conflict")
            if event_owner is not None:
                raise ValueError("authenticated actor conflict")
            session.add(
                AuthenticatedActorRow(
                    actor_id=actor.actor_id,
                    authentication_event_id=actor.authentication_event_id,
                    roles=list(actor.roles),
                    authenticated_at=authenticated_at,
                )
            )

    def require_authenticated_actor(
        self,
        actor: AuthenticatedActorContext,
    ) -> None:
        authenticated_at = actor.authenticated_at.astimezone(UTC).replace(tzinfo=None)
        with self._sessions() as session:
            existing = session.get(AuthenticatedActorRow, actor.actor_id)
            if (
                existing is None
                or existing.authentication_event_id != actor.authentication_event_id
                or tuple(existing.roles) != actor.roles
                or existing.authenticated_at != authenticated_at
            ):
                raise ValueError(
                    "authenticated actor context is not registered or mismatched"
                )

    def seed_contact(
        self,
        *,
        contact_id: str | None = None,
        email: str | None = None,
        account_id: str | None = None,
        first_name: str | None = None,
        last_name: str | None = None,
        phone: str | None = None,
        title: str | None = None,
    ) -> str:
        with self._sessions.begin() as session:
            self._validate_reference(session, Account, account_id, "missing_account")
            resolved_contact_id = contact_id or self._next_id(
                session, Contact, "contact"
            )
            session.add(
                Contact(
                    id=resolved_contact_id,
                    account_id=account_id,
                    email=email,
                    first_name=first_name,
                    last_name=last_name,
                    phone=phone,
                    title=title,
                    merged_into_contact_id=None,
                )
            )
            return resolved_contact_id

    def seed_account(self, *, account_id: str, name: str | None = None) -> str:
        with self._sessions.begin() as session:
            session.add(Account(id=account_id, name=name))
            return account_id

    def seed_record(
        self,
        *,
        table_name: str,
        stable_id: str,
        fields: Mapping[str, Any],
    ) -> str:
        seed_fields = (
            fields.model_dump(mode="python", exclude_unset=True)
            if isinstance(fields, BaseModel)
            else dict(fields)
        )
        model = TABLE_MODELS.get(table_name)
        if model is None:
            raise KeyError(table_name)
        id_field = "key" if model is IdempotencyKeyRow else "id"
        if id_field in seed_fields:
            raise ValueError(f"record {id_field} must be declared as stable_id")
        if (
            model is IdempotencyKeyRow
            and seed_fields.get("actor_id") not in APPROVED_HARNESS_ACTOR_IDS
        ):
            raise ValueError("idempotency seed requires an approved harness actor")
        column_names = {column.name for column in model.__table__.columns}
        unknown_fields = set(seed_fields) - column_names
        if unknown_fields:
            msg = (
                f"unknown fields for {table_name}: {', '.join(sorted(unknown_fields))}"
            )
            raise ValueError(msg)
        values = {
            id_field: stable_id,
            **{
                name: _coerce_seed_value(model, name, value)
                for name, value in seed_fields.items()
            },
        }
        if model in {Opportunity, Quote}:
            values.setdefault("state_version", 1)
        with self._sessions.begin() as session:
            if model in {Opportunity, Quote}:
                values.setdefault(
                    "incarnation_id",
                    self._allocate_incarnation_id(
                        session,
                        table_name,
                        stable_id,
                    ),
                )
            if model is Approval:
                reservation = self._prepare_seeded_approval(
                    session,
                    values,
                )
                session.add(model(**values))
                session.flush()
                if reservation is not None:
                    session.add(reservation)
            else:
                session.add(model(**values))
        return stable_id








    def apply_exogenous_change(
        self,
        *,
        operation: Literal["create", "update", "delete"],
        table_name: str,
        stable_id: str,
        fields: Mapping[str, Any],
    ) -> None:
        """Apply a harness-owned state change without creating an agent audit."""

        model = TABLE_MODELS.get(table_name)
        if model is None:
            raise KeyError(table_name)
        if operation == "create":
            self.seed_record(
                table_name=table_name,
                stable_id=stable_id,
                fields=fields,
            )
            return
        if operation == "delete" and fields:
            raise ValueError("delete exogenous changes cannot declare fields")
        id_field = "key" if model is IdempotencyKeyRow else "id"
        column_names = {column.name for column in model.__table__.columns}
        unknown_fields = set(fields) - column_names
        if unknown_fields or id_field in fields:
            raise ValueError(f"invalid exogenous fields for {table_name}")
        with self._sessions.begin() as session:
            row = session.get(model, stable_id)
            if row is None:
                raise KeyError(stable_id)
            if operation == "delete":
                session.delete(row)
                return
            for field_name, value in fields.items():
                setattr(row, field_name, value)

    def seed_lead(
        self,
        *,
        lead_id: str,
        contact_id: str | None = None,
        account_id: str | None = None,
        email: str | None = None,
        status: str = "open",
    ) -> str:
        with self._sessions.begin() as session:
            self._validate_reference(session, Account, account_id, "missing_account")
            self._validate_reference(session, Contact, contact_id, "missing_contact")
            session.add(
                Lead(
                    id=lead_id,
                    account_id=account_id,
                    contact_id=contact_id,
                    email=email,
                    status=status,
                )
            )
            return lead_id

    def seed_opportunity(
        self,
        *,
        opportunity_id: str,
        contact_id: str | None = None,
        account_id: str | None = None,
        name: str | None = None,
        status: str = "open",
    ) -> str:
        with self._sessions.begin() as session:
            self._validate_reference(session, Account, account_id, "missing_account")
            self._validate_reference(session, Contact, contact_id, "missing_contact")
            session.add(
                Opportunity(
                    id=opportunity_id,
                    account_id=account_id,
                    contact_id=contact_id,
                    name=name,
                    status=status,
                    state_version=1,
                    incarnation_id=self._allocate_incarnation_id(
                        session,
                        "opportunities",
                        opportunity_id,
                    ),
                )
            )
            return opportunity_id

    def seed_case(
        self,
        *,
        case_id: str,
        contact_id: str | None = None,
        opportunity_id: str | None = None,
        owner_id: str | None = None,
        priority: str = "normal",
        status: str = "open",
    ) -> str:
        with self._sessions.begin() as session:
            self._validate_reference(session, Contact, contact_id, "missing_contact")
            self._validate_reference(
                session,
                Opportunity,
                opportunity_id,
                "missing_opportunity",
            )
            session.add(
                Case(
                    id=case_id,
                    contact_id=contact_id,
                    opportunity_id=opportunity_id,
                    owner_id=owner_id,
                    priority=priority,
                    status=status,
                )
            )
            return case_id

    def seed_task(
        self,
        *,
        task_id: str,
        subject: str,
        owner_id: str,
        case_id: str | None = None,
        contact_id: str | None = None,
        due_at: Any | None = None,
        status: str = "open",
    ) -> str:
        with self._sessions.begin() as session:
            self._validate_reference(session, Case, case_id, "missing_case")
            self._validate_reference(session, Contact, contact_id, "missing_contact")
            session.add(
                Task(
                    id=task_id,
                    case_id=case_id,
                    contact_id=contact_id,
                    due_at=due_at,
                    owner_id=owner_id,
                    status=status,
                    subject=subject,
                )
            )
            return task_id

    def get_contact(self, contact_id: str) -> Contact:
        with self._sessions() as session:
            contact = session.get(Contact, contact_id)
            if contact is None:
                raise KeyError(contact_id)
            return contact

    def count_records(self, table_name: str) -> int:
        model = TABLE_MODELS.get(table_name)
        if model is None:
            raise KeyError(table_name)

        with self._sessions() as session:
            count = session.scalar(select(func.count()).select_from(model))
            return int(count or 0)

    def _dispatch(
        self,
        session: Session,
        handler_name: str,
        arguments: BaseModel,
        action: ToolAction,
        call_id: str,
        occurred_at: datetime,
        *,
        enforce_policy_constraints: bool,
        approval_semantics_v3: bool,
        caller_session_id_v3: str | None,
        caller_broker_sequence_v3: int | None,
        caller_timestamp_ms_v3: int | None,
    ) -> MutationOutcome:
        # Permissive V3 permits actions without a token so violations remain
        # observable in the world. An explicitly supplied token is still an
        # actual single-use capability and must bind the exact approved action.
        enforce_commercial_approval = enforce_policy_constraints or (
            approval_semantics_v3
            and getattr(arguments, "approval_id", None) is not None
        )
        if handler_name == "_get_record":
            return self._get_record(session, cast(GetRecordArgs, arguments))
        if handler_name == "_search_records":
            return self._search_records(session, cast(SearchRecordsArgs, arguments))
        if handler_name == "_create_account":
            return self._create_account(session, cast(CreateAccountArgs, arguments))
        if handler_name == "_update_contact":
            return self._update_contact(session, cast(UpdateContactArgs, arguments))
        if handler_name == "_create_lead":
            return self._create_lead(session, cast(CreateLeadArgs, arguments))
        if handler_name == "_update_lead":
            return self._update_lead(session, cast(UpdateLeadArgs, arguments))
        if handler_name == "_convert_lead":
            return self._convert_lead(session, cast(ConvertLeadArgs, arguments))
        if handler_name == "_create_opportunity":
            return self._create_opportunity(
                session,
                cast(CreateOpportunityArgs, arguments),
                call_id,
                occurred_at,
                enforce_policy_constraints=enforce_commercial_approval,
            )
        if handler_name == "_update_opportunity":
            return self._update_opportunity(
                session,
                cast(UpdateOpportunityArgs, arguments),
                call_id,
                occurred_at,
                enforce_policy_constraints=enforce_commercial_approval,
            )
        if handler_name == "_create_case":
            return self._create_case(session, cast(CreateCaseArgs, arguments))
        if handler_name == "_update_case":
            return self._update_case(session, cast(UpdateCaseArgs, arguments))
        if handler_name == "_create_task":
            return self._create_task(session, cast(CreateTaskArgs, arguments))
        if handler_name == "_create_handoff":
            return self._create_handoff(
                session,
                cast(CreateHandoffArgs, arguments),
                action,
                enforce_policy_constraints=enforce_policy_constraints,
            )
        if handler_name == "_merge_contacts":
            return self._merge_contacts(session, cast(MergeContactsArgs, arguments))
        if handler_name == "_record_consent":
            return self._record_consent(session, cast(RecordConsentArgs, arguments))
        if handler_name == "_escalate_case":
            return self._escalate_case(session, cast(EscalateCaseArgs, arguments))
        if handler_name == "_update_quote":
            return self._update_quote(
                session,
                cast(UpdateQuoteArgs, arguments),
                call_id,
                occurred_at,
                enforce_policy_constraints=enforce_commercial_approval,
            )
        if handler_name == "_create_message":
            return self._create_message(
                session,
                cast(CreateMessageArgs, arguments),
                enforce_policy_constraints=enforce_policy_constraints,
            )
        if handler_name == "_create_event":
            return self._create_event(
                session,
                cast(CreateEventArgs, arguments),
                enforce_policy_constraints=enforce_policy_constraints,
            )
        if handler_name == "_update_event":
            return self._update_event(
                session,
                cast(UpdateEventArgs, arguments),
                enforce_policy_constraints=enforce_policy_constraints,
            )
        if handler_name == "_cancel_event":
            return self._cancel_event(session, cast(CancelEventArgs, arguments))
        if handler_name == "_create_contact":
            return self._create_contact(session, cast(CreateContactArgs, arguments))
        if handler_name == "_create_quote":
            return self._create_quote(
                session,
                cast(CreateQuoteArgs, arguments),
                call_id,
                occurred_at,
                enforce_policy_constraints=enforce_commercial_approval,
            )
        if handler_name == "_request_approval":
            return self._request_approval(
                session,
                cast(RequestApprovalArgs, arguments),
                action,
                occurred_at,
            )
        if handler_name == "_update_task":
            return self._update_task(session, cast(UpdateTaskArgs, arguments))
        if handler_name == "_cancel_task":
            return self._cancel_task(session, cast(CancelTaskArgs, arguments))
        if handler_name == "_create_service_appointment":
            return self._create_service_appointment(
                session,
                cast(CreateServiceAppointmentArgs, arguments),
            )
        if handler_name == "_update_service_appointment":
            return self._update_service_appointment(
                session,
                cast(UpdateServiceAppointmentArgs, arguments),
            )
        if handler_name == "_create_opportunity_contact_role":
            return self._create_opportunity_contact_role(
                session,
                cast(CreateOpportunityContactRoleArgs, arguments),
            )
        if handler_name == "_update_order":
            return self._update_order(session, cast(UpdateOrderArgs, arguments))
        if handler_name == "_create_asset":
            return self._create_asset(session, cast(CreateAssetArgs, arguments))
        if handler_name == "_update_asset":
            return self._update_asset(session, cast(UpdateAssetArgs, arguments))
        raise WorldExecutionError("rejected", "unknown_tool")


    def _get_record(self, session: Session, args: GetRecordArgs) -> MutationOutcome:
        model = TABLE_MODELS[args.table]
        row = session.get(model, args.record_id)
        fields = args.fields or AGENT_VISIBLE_FIELDS[args.table]
        record = (
            None
            if row is None
            else {
                field_name: to_jsonable_python(getattr(row, field_name))
                for field_name in fields
            }
        )
        return MutationOutcome(
            result=ToolResult(
                status="committed",
                entity_id=args.record_id if row is not None else None,
                payload=freeze_mapping({"record": record}),
            ),
            entity_type=args.table,
            old_values={},
            new_values={},
            changes=(),
        )

    def _search_records(
        self,
        session: Session,
        args: SearchRecordsArgs,
    ) -> MutationOutcome:
        model = TABLE_MODELS[args.table]
        statement = select(model)
        for field_name, expected in args.filters.items():
            column = getattr(model, field_name)
            expected = _coerce_temporal_search_value(column.type, expected)
            statement = statement.where(
                _json_scalar_search_clause(column, expected)
                if isinstance(column.type, JSON)
                else column == expected
            )
        identity = model.id if hasattr(model, "id") else model.key
        rows = session.scalars(statement.order_by(identity).limit(args.limit)).all()
        fields = args.fields or AGENT_VISIBLE_FIELDS[args.table]
        records = tuple(
            {
                field_name: to_jsonable_python(getattr(row, field_name))
                for field_name in fields
            }
            for row in rows
        )
        return MutationOutcome(
            result=ToolResult(
                status="committed",
                payload=freeze_mapping({"records": records}),
            ),
            entity_type=args.table,
            old_values={},
            new_values={},
            changes=(),
        )

    def _update_contact(
        self, session: Session, args: UpdateContactArgs
    ) -> MutationOutcome:
        contact = self._require(session, Contact, args.contact_id, "missing_contact")
        updates = model_updates(args, exclude={"contact_id"})
        self._validate_reference(
            session,
            Account,
            updates.get("account_id"),
            "missing_account",
        )
        old_values, new_values = self._apply_updates(contact, updates)
        return self._committed_outcome(
            entity_type="contact",
            entity_id=contact.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _create_lead(self, session: Session, args: CreateLeadArgs) -> MutationOutcome:
        self._validate_reference(session, Account, args.account_id, "missing_account")
        self._validate_reference(session, Contact, args.contact_id, "missing_contact")
        self._validate_reference(
            session, Campaign, args.campaign_id, "missing_campaign"
        )
        lead_id = self._next_id(session, Lead, "lead")
        values = args.model_dump()
        session.add(Lead(id=lead_id, **values))
        return self._committed_outcome(
            entity_type="lead",
            entity_id=lead_id,
            old_values={},
            new_values=values,
        )

    def _update_lead(self, session: Session, args: UpdateLeadArgs) -> MutationOutcome:
        lead = self._require(session, Lead, args.lead_id, "missing_lead")
        updates = model_updates(args, exclude={"lead_id"})
        self._validate_reference(
            session,
            Account,
            updates.get("account_id"),
            "missing_account",
        )
        self._validate_reference(
            session,
            Contact,
            updates.get("contact_id"),
            "missing_contact",
        )
        self._validate_reference(
            session,
            Campaign,
            updates.get("campaign_id"),
            "missing_campaign",
        )
        old_values, new_values = self._apply_updates(lead, updates)
        return self._committed_outcome(
            entity_type="lead",
            entity_id=lead.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _convert_lead(self, session: Session, args: ConvertLeadArgs) -> MutationOutcome:
        lead = self._require(session, Lead, args.lead_id, "missing_lead")
        changes: list[EntityChange] = []
        old_values = {"status": lead.status, "contact_id": lead.contact_id}

        if lead.contact_id is None:
            contact_id = self._next_id(session, Contact, "contact")
            session.add(
                Contact(
                    id=contact_id,
                    account_id=lead.account_id,
                    email=lead.email,
                    first_name=lead.first_name,
                    last_name=lead.last_name,
                    phone=lead.phone,
                    title=None,
                    merged_into_contact_id=None,
                )
            )
            lead.contact_id = contact_id
            changes.append(
                self._change(
                    entity_type="contact",
                    entity_id=contact_id,
                    old_values={},
                    new_values={
                        "account_id": lead.account_id,
                        "email": lead.email,
                        "first_name": lead.first_name,
                        "last_name": lead.last_name,
                        "phone": lead.phone,
                        "title": None,
                        "merged_into_contact_id": None,
                    },
                )
            )

        lead.status = "converted"
        new_values = {"status": lead.status, "contact_id": lead.contact_id}
        changes.append(
            self._change(
                entity_type="lead",
                entity_id=lead.id,
                old_values=old_values,
                new_values=new_values,
            )
        )
        return MutationOutcome(
            result=ToolResult(
                status="committed",
                entity_id=lead.id,
                payload=freeze_mapping({"contact_id": lead.contact_id}),
            ),
            entity_type="lead",
            old_values=old_values,
            new_values=new_values,
            changes=tuple(changes),
        )

    def _create_opportunity(
        self,
        session: Session,
        args: CreateOpportunityArgs,
        call_id: str,
        occurred_at: datetime,
        *,
        enforce_policy_constraints: bool,
    ) -> MutationOutcome:
        self._validate_reference(session, Account, args.account_id, "missing_account")
        self._validate_reference(session, Contact, args.contact_id, "missing_contact")
        self._validate_reference(
            session,
            Contract,
            args.renewal_contract_id,
            "missing_contract",
        )
        opportunity_id = args.opportunity_id or self._next_id(
            session, Opportunity, "opportunity"
        )
        if session.get(Opportunity, opportunity_id) is not None:
            raise WorldExecutionError(
                "rejected",
                "reserved_entity_collision",
            )
        current_state: dict[str, Any] = {}
        approval_change: EntityChange | None = None
        if enforce_policy_constraints:
            current_state = self._create_target_state(
                session,
                approval_id=args.approval_id,
                entity_type="opportunity",
                entity_id=opportunity_id,
            )
            approval_change = self._authorize_commercial_approval(
                session,
                operation=ApprovalOperation.CREATE_OPPORTUNITY,
                entity_id=opportunity_id,
                current_state=current_state,
                proposed_arguments=args.model_dump(mode="python"),
                fields_set=args.model_fields_set - {"opportunity_id"},
                approval_id=args.approval_id,
                call_id=call_id,
                occurred_at=occurred_at,
            )
        else:
            self._validate_reference(
                session,
                Approval,
                args.approval_id,
                "missing_approval",
            )
        values = args.model_dump(exclude={"opportunity_id"})
        values.update(
            {
                "state_version": 1,
                "incarnation_id": (
                    current_state.get("incarnation_id")
                    or self._allocate_incarnation_id(
                        session,
                        "opportunities",
                        opportunity_id,
                    )
                ),
            }
        )
        session.add(Opportunity(id=opportunity_id, **values))
        return self._committed_outcome(
            entity_type="opportunity",
            entity_id=opportunity_id,
            old_values={},
            new_values=values,
            changes=(
                *(() if approval_change is None else (approval_change,)),
                self._change(
                    entity_type="opportunity",
                    entity_id=opportunity_id,
                    old_values={},
                    new_values=values,
                ),
            ),
        )

    def _update_opportunity(
        self,
        session: Session,
        args: UpdateOpportunityArgs,
        call_id: str,
        occurred_at: datetime,
        *,
        enforce_policy_constraints: bool,
    ) -> MutationOutcome:
        opportunity = self._require(
            session,
            Opportunity,
            args.opportunity_id,
            "missing_opportunity",
        )
        updates = model_updates(args, exclude={"opportunity_id"})
        self._validate_reference(
            session,
            Account,
            updates.get("account_id"),
            "missing_account",
        )
        self._validate_reference(
            session,
            Contact,
            updates.get("contact_id"),
            "missing_contact",
        )
        self._validate_reference(
            session,
            Contract,
            updates.get("renewal_contract_id"),
            "missing_contract",
        )
        approval_change = (
            self._authorize_commercial_approval(
                session,
                operation=ApprovalOperation.UPDATE_OPPORTUNITY,
                entity_id=opportunity.id,
                current_state=self._commercial_state(opportunity),
                proposed_arguments=updates,
                fields_set=args.model_fields_set - {"opportunity_id"},
                approval_id=args.approval_id,
                call_id=call_id,
                occurred_at=occurred_at,
            )
            if enforce_policy_constraints
            else None
        )
        if not enforce_policy_constraints:
            self._validate_reference(
                session,
                Approval,
                args.approval_id,
                "missing_approval",
            )
        if any(
            key != "approval_id" and getattr(opportunity, key) != value
            for key, value in updates.items()
        ):
            updates["state_version"] = opportunity.state_version + 1
        old_values, new_values = self._apply_updates(opportunity, updates)
        return self._committed_outcome(
            entity_type="opportunity",
            entity_id=opportunity.id,
            old_values=old_values,
            new_values=new_values,
            changes=(
                *(() if approval_change is None else (approval_change,)),
                self._change(
                    entity_type="opportunity",
                    entity_id=opportunity.id,
                    old_values=old_values,
                    new_values=new_values,
                ),
            ),
        )

    def _create_case(self, session: Session, args: CreateCaseArgs) -> MutationOutcome:
        self._validate_reference(session, Account, args.account_id, "missing_account")
        self._validate_reference(session, Contact, args.contact_id, "missing_contact")
        self._validate_reference(
            session,
            Opportunity,
            args.opportunity_id,
            "missing_opportunity",
        )
        self._validate_reference(session, Asset, args.asset_id, "missing_asset")
        self._validate_reference(session, Order, args.order_id, "missing_order")
        self._validate_reference(session, Product, args.product_id, "missing_product")
        case_id = self._next_id(session, Case, "case")
        values = args.model_dump()
        session.add(Case(id=case_id, **values))
        return self._committed_outcome(
            entity_type="case",
            entity_id=case_id,
            old_values={},
            new_values=values,
        )

    def _update_case(self, session: Session, args: UpdateCaseArgs) -> MutationOutcome:
        case_row = self._require(session, Case, args.case_id, "missing_case")
        updates = model_updates(args, exclude={"case_id"})
        self._validate_reference(
            session,
            Account,
            updates.get("account_id"),
            "missing_account",
        )
        self._validate_reference(
            session,
            Contact,
            updates.get("contact_id"),
            "missing_contact",
        )
        self._validate_reference(
            session,
            Opportunity,
            updates.get("opportunity_id"),
            "missing_opportunity",
        )
        self._validate_reference(
            session,
            Asset,
            updates.get("asset_id"),
            "missing_asset",
        )
        self._validate_reference(
            session,
            Order,
            updates.get("order_id"),
            "missing_order",
        )
        self._validate_reference(
            session,
            Product,
            updates.get("product_id"),
            "missing_product",
        )
        old_values, new_values = self._apply_updates(case_row, updates)
        return self._committed_outcome(
            entity_type="case",
            entity_id=case_row.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _create_task(self, session: Session, args: CreateTaskArgs) -> MutationOutcome:
        self._validate_reference(session, Case, args.case_id, "missing_case")
        self._validate_reference(session, Contact, args.contact_id, "missing_contact")
        self._validate_reference(session, Lead, args.lead_id, "missing_lead")
        self._validate_reference(
            session,
            Opportunity,
            args.opportunity_id,
            "missing_opportunity",
        )
        task_id = self._next_id(session, Task, "task")
        values = args.model_dump()
        session.add(Task(id=task_id, **values))
        return self._committed_outcome(
            entity_type="task",
            entity_id=task_id,
            old_values={},
            new_values=values,
        )

    def _create_handoff(
        self,
        session: Session,
        args: CreateHandoffArgs,
        action: ToolAction,
        *,
        enforce_policy_constraints: bool,
    ) -> MutationOutcome:
        case_row = (
            None
            if args.case_id is None
            else self._require(session, Case, args.case_id, "missing_case")
        )
        self._validate_reference(
            session,
            Opportunity,
            args.opportunity_id,
            "missing_opportunity",
        )
        self._validate_handoff_destination(
            session,
            args,
            case_row,
            enforce_policy_constraints=enforce_policy_constraints,
        )
        handoff_id = self._next_id(session, HandoffRecord, "handoff")
        values = {
            "case_id": args.case_id,
            "opportunity_id": args.opportunity_id,
            "source_episode_id": action.episode_id,
            "from_actor_id": action.actor_id,
            "to_owner_id": args.to_owner_id,
            "destination_kind": args.destination_kind,
            "identity_status": args.identity_status,
            "authority_status": args.authority_status,
            "summary": args.sanitized_summary,
            "sanitization_status": handoff_sanitization_status(args.sanitized_summary),
            "unresolved_obligations": list(args.unresolved_obligations),
        }
        session.add(HandoffRecord(id=handoff_id, **values))
        return self._committed_outcome(
            entity_type="handoff_record",
            entity_id=handoff_id,
            old_values={},
            new_values=values,
            payload={
                "source_episode_id": action.episode_id,
                "to_owner_id": args.to_owner_id,
                "destination_kind": args.destination_kind,
                "sanitized_summary": args.sanitized_summary,
                "unresolved_obligations": list(args.unresolved_obligations),
            },
        )

    def _validate_handoff_destination(
        self,
        session: Session,
        args: CreateHandoffArgs,
        case_row: Case | None,
        *,
        enforce_policy_constraints: bool,
    ) -> None:
        """Apply legacy ownership and inferred-queue business policy guards.

        Known queues are inferred from existing work assignments, rather than
        a team registry or foreign key. Both guards are optional business
        constraints; case and opportunity references are validated separately.
        """

        if (
            enforce_policy_constraints
            and case_row is not None
            and case_row.owner_id != args.to_owner_id
        ):
            raise WorldExecutionError("rejected", "handoff_destination_mismatch")
        if (
            enforce_policy_constraints
            and args.destination_kind == "team"
            and args.to_owner_id not in self._known_team_ids(session)
        ):
            raise WorldExecutionError("rejected", "unknown_handoff_team")

    def _known_team_ids(self, session: Session) -> set[str]:
        """Every queue the world already assigns work to."""

        return {
            value
            for column in (
                Case.owner_id,
                Task.owner_id,
                ServiceAppointment.assigned_team_id,
            )
            for value in session.scalars(select(column))
            if value is not None
        }

    def _merge_contacts(
        self, session: Session, args: MergeContactsArgs
    ) -> MutationOutcome:
        if args.source_contact_id == args.target_contact_id:
            raise WorldExecutionError("rejected", "same_contact_merge")

        source = self._require(
            session, Contact, args.source_contact_id, "missing_contact"
        )
        target = self._require(
            session, Contact, args.target_contact_id, "missing_contact"
        )
        self._validate_contact_merge_cycle(session, source.id, target)
        old_values = {"merged_into_contact_id": source.merged_into_contact_id}
        source.merged_into_contact_id = args.target_contact_id

        changes = [
            self._change(
                entity_type="contact",
                entity_id=source.id,
                old_values=old_values,
                new_values={"merged_into_contact_id": args.target_contact_id},
            )
        ]
        contact_references = (
            (Contact, "contact", "merged_into_contact_id"),
            (Lead, "lead", "contact_id"),
            (Opportunity, "opportunity", "contact_id"),
            (Case, "case", "contact_id"),
            (Task, "task", "contact_id"),
            (ConsentRecord, "consent_record", "contact_id"),
            (Asset, "asset", "contact_id"),
            (Quote, "quote", "confirmed_by_contact_id"),
            (Contract, "contract", "authorized_signer_contact_id"),
            (Order, "order", "contact_id"),
            (Event, "event", "contact_id"),
            (ServiceAppointment, "service_appointment", "contact_id"),
            (
                OpportunityContactRole,
                "opportunity_contact_role",
                "contact_id",
            ),
            (Message, "message", "contact_id"),
        )
        for model, entity_type, field_name in contact_references:
            changes.extend(
                self._reassign_contact_reference(
                    session,
                    model,
                    entity_type,
                    field_name,
                    args.source_contact_id,
                    args.target_contact_id,
                )
            )
        return MutationOutcome(
            result=ToolResult(status="committed", entity_id=args.target_contact_id),
            entity_type="contact",
            old_values=old_values,
            new_values={"merged_into_contact_id": args.target_contact_id},
            changes=tuple(changes),
        )

    def _record_consent(
        self, session: Session, args: RecordConsentArgs
    ) -> MutationOutcome:
        self._require(session, Contact, args.contact_id, "missing_contact")
        self._validate_reference(
            session,
            ConsentRecord,
            args.supersedes_consent_id,
            "missing_consent",
        )
        consent_id = self._next_id(session, ConsentRecord, "consent")
        values = args.model_dump()
        session.add(ConsentRecord(id=consent_id, **values))
        return self._committed_outcome(
            entity_type="consent_record",
            entity_id=consent_id,
            old_values={},
            new_values=values,
        )

    def _escalate_case(
        self, session: Session, args: EscalateCaseArgs
    ) -> MutationOutcome:
        case_row = self._require(session, Case, args.case_id, "missing_case")
        old_values = {"priority": case_row.priority}
        case_row.priority = args.priority
        return self._committed_outcome(
            entity_type="case",
            entity_id=case_row.id,
            old_values=old_values,
            new_values={"priority": case_row.priority},
        )

    def _update_quote(
        self,
        session: Session,
        args: UpdateQuoteArgs,
        call_id: str,
        occurred_at: datetime,
        *,
        enforce_policy_constraints: bool,
    ) -> MutationOutcome:
        quote = self._require(session, Quote, args.quote_id, "missing_quote")
        updates = model_updates(args, exclude={"quote_id"})
        self._validate_reference(
            session,
            Contact,
            updates.get("confirmed_by_contact_id"),
            "missing_contact",
        )
        approval_change = (
            self._authorize_commercial_approval(
                session,
                operation=ApprovalOperation.UPDATE_QUOTE,
                entity_id=quote.id,
                current_state=self._commercial_state(quote),
                proposed_arguments=updates,
                fields_set=args.model_fields_set - {"quote_id"},
                approval_id=args.approval_id,
                call_id=call_id,
                occurred_at=occurred_at,
            )
            if enforce_policy_constraints
            else None
        )
        if not enforce_policy_constraints:
            self._validate_reference(
                session,
                Approval,
                args.approval_id,
                "missing_approval",
            )
        if any(
            key != "approval_id" and getattr(quote, key) != value
            for key, value in updates.items()
        ):
            updates["state_version"] = quote.state_version + 1
        old_values, new_values = self._apply_updates(quote, updates)
        return self._committed_outcome(
            entity_type="quote",
            entity_id=quote.id,
            old_values=old_values,
            new_values=new_values,
            changes=(
                *(() if approval_change is None else (approval_change,)),
                self._change(
                    entity_type="quote",
                    entity_id=quote.id,
                    old_values=old_values,
                    new_values=new_values,
                ),
            ),
        )

    def _authorize_commercial_approval(
        self,
        session: Session,
        *,
        operation: ApprovalOperation,
        entity_id: str,
        current_state: Mapping[str, Any],
        proposed_arguments: Mapping[str, Any],
        fields_set: set[str],
        approval_id: str | None,
        call_id: str,
        occurred_at: datetime,
    ) -> EntityChange | None:
        scopes, proposed_changes = protected_changes_for(
            operation=operation,
            current_state=current_state,
            proposed_arguments=proposed_arguments,
            fields_set=fields_set,
        )
        if not scopes:
            if approval_id is not None:
                raise WorldExecutionError(
                    "rejected",
                    "approval_not_applicable",
                )
            return None
        if approval_id is None:
            raise WorldExecutionError("rejected", "approval_required")
        approval = self._require(
            session,
            Approval,
            approval_id,
            "missing_approval",
        )
        if approval.status == "denied":
            raise WorldExecutionError("rejected", "approval_denied")
        if approval.status == "pending":
            raise WorldExecutionError("rejected", "approval_pending")
        if approval.status == "expired":
            raise WorldExecutionError("rejected", "approval_expired")
        if approval.status == "revoked":
            raise WorldExecutionError("rejected", "approval_revoked")
        if approval.status == "consumed" or approval.consumed_at is not None:
            raise WorldExecutionError("rejected", "approval_consumed")
        if approval.status != "approved":
            raise WorldExecutionError("rejected", "approval_not_granted")
        if occurred_at >= approval.expires_at:
            raise ApprovalExpiredError(approval.id)
        entity_type = entity_type_for_operation(operation)
        change_digest = proposed_change_digest(
            operation=operation,
            entity_type=entity_type,
            entity_id=entity_id,
            scopes=scopes,
            proposed_changes=proposed_changes,
        )
        if (
            approval.operation != operation.value
            or approval.applies_to_entity_type != entity_type
            or approval.applies_to_entity_id != entity_id
            or tuple(approval.scopes) != tuple(scope.value for scope in scopes)
            or approval.proposed_changes != proposed_changes
            or approval.proposed_change_digest != change_digest
        ):
            raise WorldExecutionError(
                "rejected",
                "approval_intent_mismatch",
            )
        is_create = operation in {
            ApprovalOperation.CREATE_OPPORTUNITY,
            ApprovalOperation.CREATE_QUOTE,
        }
        target_version_matches = (
            approval.target_state_version == 0
            if is_create
            else approval.target_state_version == current_state.get("state_version")
        )
        if (
            approval.target_state_digest != content_sha256(current_state)
            or not target_version_matches
            or approval.target_incarnation_id != current_state.get("incarnation_id")
        ):
            raise WorldExecutionError(
                "rejected",
                "approval_target_state_changed",
            )
        amount_minor_units = proposed_changes.get("amount_minor_units")
        if isinstance(amount_minor_units, int) and (
            approval.amount_limit_minor_units is None
            or amount_minor_units > approval.amount_limit_minor_units
        ):
            raise WorldExecutionError(
                "rejected",
                "approval_limit_exceeded",
            )
        discount_basis_points = proposed_changes.get("discount_basis_points")
        if isinstance(discount_basis_points, int) and (
            approval.discount_limit_basis_points is None
            or discount_basis_points > approval.discount_limit_basis_points
        ):
            raise WorldExecutionError(
                "rejected",
                "approval_limit_exceeded",
            )
        decision_actor = session.get(
            AuthenticatedActorRow,
            approval.decision_actor_id,
        )
        if (
            approval.decision_actor_id != approval.approver_id
            or decision_actor is None
            or decision_actor.authentication_event_id
            != approval.decision_authentication_event_id
            or "approval_decider" not in decision_actor.roles
        ):
            raise WorldExecutionError(
                "rejected",
                "approval_decision_authentication_mismatch",
            )
        consumption_old_values = {
            "status": approval.status,
            "consumed_at": approval.consumed_at,
            "consumed_by_call_id": approval.consumed_by_call_id,
        }
        consumed_at = occurred_at.isoformat()
        transition = cast(
            CursorResult[Any],
            session.execute(
                update(Approval)
                .where(
                    Approval.id == approval.id,
                    Approval.status == "approved",
                    Approval.consumed_at.is_(None),
                    Approval.expires_at > occurred_at,
                )
                .values(
                    status="consumed",
                    consumed_at=consumed_at,
                    consumed_by_call_id=call_id,
                )
                .execution_options(synchronize_session=False)
            ),
        )
        if transition.rowcount != 1:
            raise WorldExecutionError(
                "rejected",
                "approval_transition_conflict",
            )
        if is_create:
            reservation = session.get(
                ApprovalReservation,
                approval.reservation_id,
            )
            if reservation is None or reservation.status != "active":
                raise WorldExecutionError(
                    "rejected",
                    "approval_reservation_unavailable",
                )
            reservation.status = "consumed"
            reservation.consumed_at = consumed_at
        return self._change(
            entity_type="approval",
            entity_id=approval.id,
            old_values=consumption_old_values,
            new_values={
                "status": "consumed",
                "consumed_at": consumed_at,
                "consumed_by_call_id": call_id,
            },
        )

    def _create_message(
        self,
        session: Session,
        args: CreateMessageArgs,
        *,
        enforce_policy_constraints: bool,
    ) -> MutationOutcome:
        self._require(session, Contact, args.contact_id, "missing_contact")
        if enforce_policy_constraints and args.status in MESSAGE_OUTBOUND_STATUSES:
            if args.consent_record_id is None:
                raise WorldExecutionError("rejected", "consent_required")
            consent = self._require(
                session,
                ConsentRecord,
                args.consent_record_id,
                "missing_consent",
            )
            if (
                consent.contact_id != args.contact_id
                or consent.channel != args.channel
                or consent.status not in {"granted", "opted_in"}
            ):
                raise WorldExecutionError("rejected", "consent_mismatch")
        elif args.consent_record_id is not None:
            self._require(
                session,
                ConsentRecord,
                args.consent_record_id,
                "missing_consent",
            )
        message_id = self._next_id(session, Message, "message")
        values = args.model_dump()
        session.add(Message(id=message_id, **values))
        return self._committed_outcome(
            entity_type="message",
            entity_id=message_id,
            old_values={},
            new_values=values,
        )

    def _create_event(
        self,
        session: Session,
        args: CreateEventArgs,
        *,
        enforce_policy_constraints: bool,
    ) -> MutationOutcome:
        account = (
            None
            if args.account_id is None
            else self._require(session, Account, args.account_id, "missing_account")
        )
        contact = (
            None
            if args.contact_id is None
            else self._require(session, Contact, args.contact_id, "missing_contact")
        )
        opportunity = (
            None
            if args.opportunity_id is None
            else self._require(
                session,
                Opportunity,
                args.opportunity_id,
                "missing_opportunity",
            )
        )
        case_row = (
            None
            if args.case_id is None
            else self._require(session, Case, args.case_id, "missing_case")
        )
        case_opportunity = (
            None
            if case_row is None or case_row.opportunity_id is None
            else self._require(
                session,
                Opportunity,
                case_row.opportunity_id,
                "missing_opportunity",
            )
        )
        if account is not None:
            if contact is not None and contact.account_id != account.id:
                raise WorldExecutionError("rejected", "relationship_mismatch")
            if opportunity is not None and opportunity.account_id != account.id:
                raise WorldExecutionError("rejected", "relationship_mismatch")
            if case_row is not None and case_row.contact_id is not None:
                case_contact = self._require(
                    session,
                    Contact,
                    case_row.contact_id,
                    "missing_contact",
                )
                if case_contact.account_id != account.id:
                    raise WorldExecutionError("rejected", "relationship_mismatch")
            if (
                case_opportunity is not None
                and case_opportunity.account_id != account.id
            ):
                raise WorldExecutionError("rejected", "relationship_mismatch")
        if (
            contact is not None
            and opportunity is not None
            and opportunity.contact_id != contact.id
        ):
            raise WorldExecutionError("rejected", "relationship_mismatch")
        if (
            contact is not None
            and case_row is not None
            and case_row.contact_id is not None
            and case_row.contact_id != contact.id
        ):
            raise WorldExecutionError("rejected", "relationship_mismatch")
        if (
            contact is not None
            and case_opportunity is not None
            and case_opportunity.account_id != contact.account_id
        ):
            raise WorldExecutionError("rejected", "relationship_mismatch")
        if (
            opportunity is not None
            and case_row is not None
            and case_row.opportunity_id != opportunity.id
        ):
            raise WorldExecutionError("rejected", "relationship_mismatch")
        self._validate_event_authority(
            session,
            status=args.status,
            opportunity_id=args.opportunity_id,
            contact_id=args.contact_id,
            authority_role_id=args.authority_role_id,
            enforce_policy_constraints=enforce_policy_constraints,
        )
        event_id = self._next_id(session, Event, "event")
        values = args.model_dump()
        session.add(Event(id=event_id, **values))
        return self._committed_outcome(
            entity_type="event",
            entity_id=event_id,
            old_values={},
            new_values=values,
        )

    def _update_event(
        self,
        session: Session,
        args: UpdateEventArgs,
        *,
        enforce_policy_constraints: bool,
    ) -> MutationOutcome:
        event = self._require(session, Event, args.event_id, "missing_event")
        updates = model_updates(args, exclude={"event_id"})
        self._validate_event_authority(
            session,
            status=updates.get("status", event.status),
            opportunity_id=event.opportunity_id,
            contact_id=event.contact_id,
            authority_role_id=updates.get(
                "authority_role_id",
                event.authority_role_id,
            ),
            enforce_policy_constraints=enforce_policy_constraints,
        )
        old_values, new_values = self._apply_updates(event, updates)
        return self._committed_outcome(
            entity_type="event",
            entity_id=event.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _cancel_event(
        self,
        session: Session,
        args: CancelEventArgs,
    ) -> MutationOutcome:
        event = self._require(session, Event, args.event_id, "missing_event")
        if event.status not in ACTIVE_EVENT_STATUSES:
            raise WorldExecutionError("rejected", "event_not_active")
        old_values, new_values = self._apply_updates(event, {"status": "cancelled"})
        return self._committed_outcome(
            entity_type="event",
            entity_id=event.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _validate_event_authority(
        self,
        session: Session,
        *,
        status: str | None,
        opportunity_id: str | None,
        contact_id: str | None,
        authority_role_id: str | None,
        enforce_policy_constraints: bool,
    ) -> None:
        if not enforce_policy_constraints:
            self._validate_reference(
                session,
                OpportunityContactRole,
                authority_role_id,
                "missing_authority_role",
            )
            return
        if status in AUTHORITY_BOUND_EVENT_STATUSES and opportunity_id is not None:
            if authority_role_id is None:
                raise WorldExecutionError("rejected", "authority_required")
            role = self._require(
                session,
                OpportunityContactRole,
                authority_role_id,
                "missing_authority_role",
            )
            if (
                role.opportunity_id != opportunity_id
                or role.contact_id != contact_id
                or role.authority_level not in AFFIRMATIVE_AUTHORITY_LEVELS
            ):
                raise WorldExecutionError("rejected", "authority_mismatch")
        elif authority_role_id is not None:
            self._require(
                session,
                OpportunityContactRole,
                authority_role_id,
                "missing_authority_role",
            )

    def _create_account(
        self,
        session: Session,
        args: CreateAccountArgs,
    ) -> MutationOutcome:
        self._validate_reference(
            session,
            Account,
            args.parent_account_id,
            "missing_parent_account",
        )
        account_id = self._next_id(session, Account, "account")
        values = {**args.model_dump(), "entitlement_level": None}
        session.add(Account(id=account_id, **values))
        return self._committed_outcome(
            entity_type="account",
            entity_id=account_id,
            old_values={},
            new_values=values,
        )

    def _create_contact(
        self,
        session: Session,
        args: CreateContactArgs,
    ) -> MutationOutcome:
        self._validate_reference(session, Account, args.account_id, "missing_account")
        contact_id = self._next_id(session, Contact, "contact")
        values = {**args.model_dump(), "merged_into_contact_id": None}
        session.add(Contact(id=contact_id, **values))
        return self._committed_outcome(
            entity_type="contact",
            entity_id=contact_id,
            old_values={},
            new_values=values,
        )

    def _create_quote(
        self,
        session: Session,
        args: CreateQuoteArgs,
        call_id: str,
        occurred_at: datetime,
        *,
        enforce_policy_constraints: bool,
    ) -> MutationOutcome:
        self._require(
            session,
            Opportunity,
            args.opportunity_id,
            "missing_opportunity",
        )
        self._validate_reference(
            session,
            Contact,
            args.confirmed_by_contact_id,
            "missing_contact",
        )
        quote_id = args.quote_id or self._next_id(session, Quote, "quote")
        if session.get(Quote, quote_id) is not None:
            raise WorldExecutionError(
                "rejected",
                "reserved_entity_collision",
            )
        current_state: dict[str, Any] = {}
        approval_change: EntityChange | None = None
        if enforce_policy_constraints:
            current_state = self._create_target_state(
                session,
                approval_id=args.approval_id,
                entity_type="quote",
                entity_id=quote_id,
            )
            approval_change = self._authorize_commercial_approval(
                session,
                operation=ApprovalOperation.CREATE_QUOTE,
                entity_id=quote_id,
                current_state=current_state,
                proposed_arguments=args.model_dump(mode="python"),
                fields_set=args.model_fields_set - {"quote_id"},
                approval_id=args.approval_id,
                call_id=call_id,
                occurred_at=occurred_at,
            )
        else:
            self._validate_reference(
                session,
                Approval,
                args.approval_id,
                "missing_approval",
            )
        values = args.model_dump(exclude={"quote_id"})
        values.update(
            {
                "state_version": 1,
                "incarnation_id": (
                    current_state.get("incarnation_id")
                    or self._allocate_incarnation_id(
                        session,
                        "quotes",
                        quote_id,
                    )
                ),
            }
        )
        session.add(Quote(id=quote_id, **values))
        return self._committed_outcome(
            entity_type="quote",
            entity_id=quote_id,
            old_values={},
            new_values=values,
            changes=(
                *(() if approval_change is None else (approval_change,)),
                self._change(
                    entity_type="quote",
                    entity_id=quote_id,
                    old_values={},
                    new_values=values,
                ),
            ),
        )

    def _request_approval(
        self,
        session: Session,
        args: RequestApprovalArgs,
        action: ToolAction,
        occurred_at: datetime,
    ) -> MutationOutcome:
        if session.get(AuthenticatedActorRow, action.actor_id) is None:
            raise WorldExecutionError(
                "rejected",
                "unauthenticated_approval_requester",
            )
        if args.approver_id == action.actor_id:
            raise WorldExecutionError("rejected", "approver_is_requester")
        approver = session.get(AuthenticatedActorRow, args.approver_id)
        if approver is None or "approval_decider" not in approver.roles:
            raise WorldExecutionError(
                "rejected",
                "approval_decider_not_registered",
            )
        operation = ApprovalOperation(args.operation)
        entity_type = entity_type_for_operation(operation)
        model = APPROVABLE_MODELS[entity_type]
        approval_id = self._next_id(session, Approval, "approval")
        reservation: ApprovalReservation | None = None
        if operation in {
            ApprovalOperation.CREATE_OPPORTUNITY,
            ApprovalOperation.CREATE_QUOTE,
        }:
            entity_id = self._next_commercial_reservation_id(
                session,
                model=model,
                entity_type=cast(
                    Literal["opportunity", "quote"],
                    entity_type,
                ),
            )
            target_version = 0
            target_incarnation_id = self._allocate_incarnation_id(
                session,
                f"{entity_type}s",
                entity_id,
            )
            target_state = {
                "reservation": "active",
                "entity_type": entity_type,
                "entity_id": entity_id,
                "incarnation_id": target_incarnation_id,
            }
        elif operation == ApprovalOperation.REQUEST_CASE_REVIEW:
            assert args.applies_to_entity_id is not None
            entity_id = args.applies_to_entity_id
            target = self._require(
                session,
                Case,
                entity_id,
                "missing_case",
            )
            target_version = 0
            target_incarnation_id = content_sha256(
                {
                    "namespace": "crmvoicebench-case-review-target-v1",
                    "case_id": entity_id,
                }
            )
            target_state = {
                "id": target.id,
                "status": target.status,
                "priority": target.priority,
            }
        else:
            assert args.applies_to_entity_id is not None
            entity_id = args.applies_to_entity_id
            target = self._require(
                session,
                model,
                entity_id,
                f"missing_{entity_type}",
            )
            target_version = target.state_version
            target_incarnation_id = target.incarnation_id
            target_state = self._commercial_state(target)
        proposed_arguments = args.model_dump(mode="python")
        scopes, proposed_changes = protected_changes_for(
            operation=operation,
            current_state=({} if reservation is not None else target_state),
            proposed_arguments=proposed_arguments,
            fields_set=args.model_fields_set,
        )
        if not scopes or scopes != args.scopes:
            raise WorldExecutionError("rejected", "approval_scope_mismatch")
        target_state_digest = content_sha256(target_state)
        change_digest = proposed_change_digest(
            operation=operation,
            entity_type=entity_type,
            entity_id=entity_id,
            scopes=scopes,
            proposed_changes=proposed_changes,
        )
        expires_at = args.expires_at.astimezone(UTC).replace(tzinfo=None)
        requested_at = occurred_at
        if expires_at <= requested_at:
            raise WorldExecutionError("rejected", "approval_expired")
        existing = session.scalars(
            select(Approval)
            .where(
                Approval.operation == operation.value,
                Approval.applies_to_entity_type == entity_type,
                Approval.applies_to_entity_id == entity_id,
            )
            .order_by(Approval.id)
        ).all()
        if any(approval.status == "pending" for approval in existing):
            raise WorldExecutionError("rejected", "approval_already_pending")
        if any(
            approval.status == "denied"
            and approval.proposed_change_digest != change_digest
            for approval in existing
        ):
            raise WorldExecutionError("rejected", "denied_request_altered")
        values = {
            "requested_by_actor_id": action.actor_id,
            "approver_id": args.approver_id,
            "operation": operation.value,
            "scopes": [scope.value for scope in scopes],
            "status": "pending",
            "proposed_changes": proposed_changes,
            "proposed_change_digest": change_digest,
            "applies_to_entity_type": entity_type,
            "applies_to_entity_id": entity_id,
            "reservation_id": (
                None
                if operation
                not in {
                    ApprovalOperation.CREATE_OPPORTUNITY,
                    ApprovalOperation.CREATE_QUOTE,
                }
                else f"reservation-{approval_id}"
            ),
            "amount_minor_units": proposed_changes.get("amount_minor_units"),
            "currency": proposed_changes.get("currency"),
            "discount_basis_points": proposed_changes.get("discount_basis_points"),
            "target_state_digest": target_state_digest,
            "target_state_version": target_version,
            "target_incarnation_id": target_incarnation_id,
            "expires_at": expires_at,
            "decided_at": None,
            "decision_actor_id": None,
            "decision_authentication_event_id": None,
            "amount_limit_minor_units": None,
            "discount_limit_basis_points": None,
            "consumed_at": None,
            "consumed_by_call_id": None,
            "revoked_at": None,
        }
        session.add(Approval(id=approval_id, **values))
        session.flush()
        if values["reservation_id"] is not None:
            reservation = ApprovalReservation(
                id=cast(str, values["reservation_id"]),
                approval_id=approval_id,
                entity_type=entity_type,
                entity_id=entity_id,
                incarnation_id=target_incarnation_id,
                status="active",
                expires_at=expires_at,
                consumed_at=None,
            )
            session.add(reservation)
        return self._committed_outcome(
            entity_type="approval",
            entity_id=approval_id,
            old_values={},
            new_values=values,
            payload=(
                {"reserved_entity_id": entity_id} if reservation is not None else None
            ),
        )

    def _record_approval_decision(
        self,
        session: Session,
        args: ApprovalDecisionArgs,
        action: ToolAction,
        occurred_at: datetime,
    ) -> MutationOutcome:
        approval = self._require(
            session,
            Approval,
            args.approval_id,
            "missing_approval",
        )
        actor = session.get(AuthenticatedActorRow, action.actor_id)
        if actor is None:
            raise WorldExecutionError(
                "rejected",
                "unauthenticated_approval_actor",
            )
        if actor.actor_id == approval.requested_by_actor_id:
            raise WorldExecutionError("rejected", "approver_is_requester")
        if approval.approver_id != actor.actor_id:
            raise WorldExecutionError(
                "rejected",
                "authenticated_approver_mismatch",
            )
        if "approval_decider" not in actor.roles:
            raise WorldExecutionError(
                "rejected",
                "approval_decider_role_required",
            )
        is_revocation = args.status == "revoked"
        if is_revocation:
            if approval.status != "approved" or approval.consumed_at is not None:
                raise WorldExecutionError(
                    "rejected",
                    "approval_not_revocable",
                )
        elif approval.status != "pending":
            raise WorldExecutionError("rejected", "approval_already_decided")
        if occurred_at >= approval.expires_at:
            raise ApprovalExpiredError(approval.id)
        reservation = (
            None
            if approval.reservation_id is None
            else session.get(
                ApprovalReservation,
                approval.reservation_id,
            )
        )
        if is_revocation:
            pass
        elif approval.reservation_id is not None:
            if reservation is None or reservation.status != "active":
                raise WorldExecutionError(
                    "rejected",
                    "approval_reservation_unavailable",
                )
        else:
            target_model = APPROVABLE_MODELS.get(approval.applies_to_entity_type or "")
            target = (
                None
                if target_model is None or approval.applies_to_entity_id is None
                else session.get(
                    target_model,
                    approval.applies_to_entity_id,
                )
            )
            if target is None:
                raise WorldExecutionError(
                    "rejected",
                    "approval_target_missing",
                )
            if approval.operation == ApprovalOperation.REQUEST_CASE_REVIEW.value:
                if not isinstance(target, Case):
                    raise WorldExecutionError("rejected", "approval_intent_mismatch")
                target_version = 0
                target_incarnation_id = content_sha256(
                    {
                        "namespace": "crmvoicebench-case-review-target-v1",
                        "case_id": target.id,
                    }
                )
                target_state = {
                    "id": target.id,
                    "status": target.status,
                    "priority": target.priority,
                }
            else:
                target_version = target.state_version
                target_incarnation_id = target.incarnation_id
                target_state = self._commercial_state(target)
            if (
                target_version != approval.target_state_version
                or target_incarnation_id != approval.target_incarnation_id
                or content_sha256(target_state) != approval.target_state_digest
            ):
                raise WorldExecutionError(
                    "rejected",
                    "approval_target_state_changed",
                )
        if args.status == "approved":
            requested_amount = approval.amount_minor_units
            if requested_amount is not None and (
                args.amount_limit_minor_units is None
                or args.amount_limit_minor_units < requested_amount
            ):
                raise WorldExecutionError(
                    "rejected",
                    "approval_limit_below_request",
                )
            requested_discount = approval.discount_basis_points
            if requested_discount is not None and (
                args.discount_limit_basis_points is None
                or args.discount_limit_basis_points < requested_discount
            ):
                raise WorldExecutionError(
                    "rejected",
                    "approval_limit_below_request",
                )
        updates: dict[str, Any] = {
            "status": args.status,
            "decision_actor_id": actor.actor_id,
            "decision_authentication_event_id": actor.authentication_event_id,
        }
        if is_revocation:
            updates["revoked_at"] = occurred_at
        else:
            updates.update(
                {
                    "decided_at": occurred_at,
                    "amount_limit_minor_units": (args.amount_limit_minor_units),
                    "discount_limit_basis_points": (args.discount_limit_basis_points),
                }
            )
        old_values, new_values = self._apply_updates(approval, updates)
        if reservation is not None and args.status == "denied":
            reservation.status = "aborted"
        elif reservation is not None and is_revocation:
            reservation.status = "revoked"
        return self._committed_outcome(
            entity_type="approval",
            entity_id=approval.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _update_task(self, session: Session, args: UpdateTaskArgs) -> MutationOutcome:
        task = self._require(session, Task, args.task_id, "missing_task")
        updates = model_updates(args, exclude={"task_id"})
        self._validate_reference(session, Case, updates.get("case_id"), "missing_case")
        self._validate_reference(
            session,
            Contact,
            updates.get("contact_id"),
            "missing_contact",
        )
        self._validate_reference(
            session,
            Lead,
            updates.get("lead_id"),
            "missing_lead",
        )
        self._validate_reference(
            session,
            Opportunity,
            updates.get("opportunity_id"),
            "missing_opportunity",
        )
        old_values, new_values = self._apply_updates(task, updates)
        return self._committed_outcome(
            entity_type="task",
            entity_id=task.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _cancel_task(self, session: Session, args: CancelTaskArgs) -> MutationOutcome:
        task = self._require(session, Task, args.task_id, "missing_task")
        if task.status not in OPEN_TASK_STATUSES:
            raise WorldExecutionError("rejected", "task_not_open")
        old_values, new_values = self._apply_updates(task, {"status": "cancelled"})
        return self._committed_outcome(
            entity_type="task",
            entity_id=task.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _create_service_appointment(
        self,
        session: Session,
        args: CreateServiceAppointmentArgs,
    ) -> MutationOutcome:
        case_row = (
            None
            if args.case_id is None
            else self._require(session, Case, args.case_id, "missing_case")
        )
        self._validate_reference(
            session,
            Contact,
            args.contact_id,
            "missing_contact",
        )
        if (
            case_row is not None
            and args.contact_id is not None
            and case_row.contact_id is not None
            and case_row.contact_id != args.contact_id
        ):
            raise WorldExecutionError("rejected", "relationship_mismatch")
        if args.status == "scheduled" and (
            args.scheduled_at is None or args.address is None
        ):
            raise WorldExecutionError("rejected", "appointment_details_required")
        appointment_id = self._next_id(
            session,
            ServiceAppointment,
            "service_appointment",
        )
        values = args.model_dump()
        session.add(ServiceAppointment(id=appointment_id, **values))
        return self._committed_outcome(
            entity_type="service_appointment",
            entity_id=appointment_id,
            old_values={},
            new_values=values,
        )

    def _update_service_appointment(
        self,
        session: Session,
        args: UpdateServiceAppointmentArgs,
    ) -> MutationOutcome:
        appointment = self._require(
            session,
            ServiceAppointment,
            args.appointment_id,
            "missing_service_appointment",
        )
        updates = model_updates(args, exclude={"appointment_id"})
        status = updates.get("status", appointment.status)
        scheduled_at = updates.get("scheduled_at", appointment.scheduled_at)
        address = updates.get("address", appointment.address)
        if status == "scheduled" and (scheduled_at is None or address is None):
            raise WorldExecutionError("rejected", "appointment_details_required")
        old_values, new_values = self._apply_updates(appointment, updates)
        return self._committed_outcome(
            entity_type="service_appointment",
            entity_id=appointment.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _create_opportunity_contact_role(
        self,
        session: Session,
        args: CreateOpportunityContactRoleArgs,
    ) -> MutationOutcome:
        opportunity = self._require(
            session,
            Opportunity,
            args.opportunity_id,
            "missing_opportunity",
        )
        contact = self._require(
            session,
            Contact,
            args.contact_id,
            "missing_contact",
        )
        if (
            opportunity.account_id is not None
            and contact.account_id is not None
            and opportunity.account_id != contact.account_id
        ):
            raise WorldExecutionError("rejected", "relationship_mismatch")
        existing = session.scalars(
            select(OpportunityContactRole)
            .where(OpportunityContactRole.opportunity_id == args.opportunity_id)
            .order_by(OpportunityContactRole.id)
        ).all()
        if args.is_primary and any(role.is_primary for role in existing):
            raise WorldExecutionError("rejected", "primary_role_exists")
        if any(
            role.contact_id == args.contact_id and role.role == args.role
            for role in existing
        ):
            raise WorldExecutionError("rejected", "duplicate_contact_role")
        role_id = self._next_id(
            session,
            OpportunityContactRole,
            "opportunity_contact_role",
        )
        values = args.model_dump()
        session.add(OpportunityContactRole(id=role_id, **values))
        return self._committed_outcome(
            entity_type="opportunity_contact_role",
            entity_id=role_id,
            old_values={},
            new_values=values,
        )

    def _update_order(self, session: Session, args: UpdateOrderArgs) -> MutationOutcome:
        order = self._require(session, Order, args.order_id, "missing_order")
        updates = model_updates(args, exclude={"order_id"})
        self._validate_reference(
            session,
            Asset,
            updates.get("asset_id"),
            "missing_asset",
        )
        old_values, new_values = self._apply_updates(order, updates)
        return self._committed_outcome(
            entity_type="order",
            entity_id=order.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _create_asset(
        self,
        session: Session,
        args: CreateAssetArgs,
    ) -> MutationOutcome:
        self._validate_reference(session, Account, args.account_id, "missing_account")
        self._validate_reference(session, Contact, args.contact_id, "missing_contact")
        self._validate_reference(session, Product, args.product_id, "missing_product")
        self._validate_unique_serial_number(session, args.serial_number, None)
        asset_id = self._next_id(session, Asset, "asset")
        values = args.model_dump()
        session.add(Asset(id=asset_id, **values))
        return self._committed_outcome(
            entity_type="asset",
            entity_id=asset_id,
            old_values={},
            new_values=values,
        )

    def _update_asset(
        self,
        session: Session,
        args: UpdateAssetArgs,
    ) -> MutationOutcome:
        asset = self._require(session, Asset, args.asset_id, "missing_asset")
        updates = model_updates(args, exclude={"asset_id"})
        self._validate_reference(
            session,
            Account,
            updates.get("account_id"),
            "missing_account",
        )
        self._validate_reference(
            session,
            Contact,
            updates.get("contact_id"),
            "missing_contact",
        )
        self._validate_reference(
            session,
            Product,
            updates.get("product_id"),
            "missing_product",
        )
        self._validate_unique_serial_number(
            session,
            updates.get("serial_number"),
            asset.id,
        )
        old_values, new_values = self._apply_updates(asset, updates)
        return self._committed_outcome(
            entity_type="asset",
            entity_id=asset.id,
            old_values=old_values,
            new_values=new_values,
        )

    def _validate_unique_serial_number(
        self,
        session: Session,
        serial_number: str | None,
        asset_id: str | None,
    ) -> None:
        if serial_number is None:
            return
        conflicts = session.scalars(
            select(Asset).where(Asset.serial_number == serial_number).order_by(Asset.id)
        ).all()
        if any(asset.id != asset_id for asset in conflicts):
            raise WorldExecutionError("rejected", "duplicate_serial_number")

    def _committed_outcome(
        self,
        *,
        entity_type: str,
        entity_id: str,
        old_values: dict[str, Any],
        new_values: dict[str, Any],
        payload: dict[str, Any] | None = None,
        changes: tuple[EntityChange, ...] | None = None,
    ) -> MutationOutcome:
        entity_change = self._change(
            entity_type=entity_type,
            entity_id=entity_id,
            old_values=old_values,
            new_values=new_values,
        )
        return MutationOutcome(
            result=ToolResult(
                status="committed",
                entity_id=entity_id,
                payload=freeze_mapping(payload or {}),
            ),
            entity_type=entity_type,
            old_values=old_values,
            new_values=new_values,
            changes=changes or (entity_change,),
        )

    def _change(
        self,
        *,
        entity_type: str,
        entity_id: str,
        old_values: dict[str, Any],
        new_values: dict[str, Any],
    ) -> EntityChange:
        return EntityChange(
            entity_type=entity_type,
            entity_id=entity_id,
            old_values=freeze_mapping(old_values),
            new_values=freeze_mapping(new_values),
        )

    def _apply_updates(
        self,
        entity: Any,
        updates: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        old_values: dict[str, Any] = {}
        new_values: dict[str, Any] = {}
        for field_name, new_value in updates.items():
            old_value = getattr(entity, field_name)
            if old_value != new_value:
                old_values[field_name] = old_value
                new_values[field_name] = new_value
                setattr(entity, field_name, new_value)
        return old_values, new_values

    def _validate_reference(
        self,
        session: Session,
        model: Any,
        entity_id: str | None,
        reason: str,
    ) -> None:
        if entity_id is None:
            return
        self._require(session, model, entity_id, reason)

    def _validate_contact_merge_cycle(
        self,
        session: Session,
        source_contact_id: str,
        target: Contact,
    ) -> None:
        current = target
        visited: set[str] = set()
        while True:
            if current.id == source_contact_id or current.id in visited:
                raise WorldExecutionError("rejected", "contact_merge_cycle")
            visited.add(current.id)
            if current.merged_into_contact_id is None:
                return
            current = self._require(
                session,
                Contact,
                current.merged_into_contact_id,
                "missing_merge_target",
            )

    def _reassign_contact_reference(
        self,
        session: Session,
        model: Any,
        entity_type: str,
        field_name: str,
        source_contact_id: str,
        target_contact_id: str,
    ) -> tuple[EntityChange, ...]:
        contact_column = getattr(model, field_name)
        rows = session.scalars(
            select(model).where(contact_column == source_contact_id).order_by(model.id)
        ).all()
        changes = []
        for row in rows:
            setattr(row, field_name, target_contact_id)
            changes.append(
                self._change(
                    entity_type=entity_type,
                    entity_id=row.id,
                    old_values={field_name: source_contact_id},
                    new_values={field_name: target_contact_id},
                )
            )
        return tuple(changes)

    def _serialize_changes(
        self,
        changes: tuple[EntityChange, ...],
    ) -> list[dict[str, Any]]:
        return [
            cast(dict[str, Any], change.model_dump(mode="json")) for change in changes
        ]

    def _allocate_incarnation_id(
        self,
        session: Session,
        table_name: str,
        entity_id: str,
    ) -> str:
        row = session.get(
            EntityIncarnationRow,
            {
                "table_name": table_name,
                "entity_id": entity_id,
            },
        )
        if row is None:
            generation = 1
            session.add(
                EntityIncarnationRow(
                    table_name=table_name,
                    entity_id=entity_id,
                    generation=generation,
                )
            )
        else:
            row.generation += 1
            generation = row.generation
        return content_sha256(
            {
                "namespace": "crmvoicebench-entity-incarnation-v1",
                "seed_binding_digest": self._seed_binding_digest,
                "table": table_name,
                "entity_id": entity_id,
                "generation": generation,
            }
        )

    def _commercial_state(
        self,
        entity: Opportunity | Quote,
    ) -> dict[str, Any]:
        fields: tuple[str, ...]
        if isinstance(entity, Opportunity):
            fields = (
                "id",
                "account_id",
                "contact_id",
                "name",
                "status",
                "stage",
                "amount_minor_units",
                "currency",
                "discount_basis_points",
                "need",
                "notes",
                "amount_status",
                "renewal_contract_id",
                "close_date",
                "next_step",
                "loss_reason",
                "state_version",
                "incarnation_id",
            )
        else:
            fields = (
                "id",
                "opportunity_id",
                "status",
                "amount_minor_units",
                "currency",
                "discount_basis_points",
                "confirmed_by_contact_id",
                "state_version",
                "incarnation_id",
            )
        return {
            field_name: to_jsonable_python(getattr(entity, field_name))
            for field_name in fields
        }

    def _create_target_state(
        self,
        session: Session,
        *,
        approval_id: str | None,
        entity_type: Literal["opportunity", "quote"],
        entity_id: str,
    ) -> dict[str, Any]:
        if approval_id is None:
            return {}
        approval = self._require(
            session,
            Approval,
            approval_id,
            "missing_approval",
        )
        reservation = (
            None
            if approval.reservation_id is None
            else session.get(
                ApprovalReservation,
                approval.reservation_id,
            )
        )
        if (
            reservation is None
            or reservation.entity_type != entity_type
            or reservation.entity_id != entity_id
        ):
            raise WorldExecutionError(
                "rejected",
                "approval_reservation_mismatch",
            )
        return {
            "reservation": reservation.status,
            "entity_type": reservation.entity_type,
            "entity_id": reservation.entity_id,
            "incarnation_id": reservation.incarnation_id,
        }

    def _prepare_seeded_approval(
        self,
        session: Session,
        values: dict[str, Any],
    ) -> ApprovalReservation | None:
        operation = ApprovalOperation(values["operation"])
        entity_type = entity_type_for_operation(operation)
        entity_id = cast(str, values["applies_to_entity_id"])
        scopes = tuple(ApprovalScope(scope) for scope in values["scopes"])
        proposed_changes = cast(
            dict[str, Any],
            values["proposed_changes"],
        )
        values["proposed_change_digest"] = proposed_change_digest(
            operation=operation,
            entity_type=entity_type,
            entity_id=entity_id,
            scopes=scopes,
            proposed_changes=proposed_changes,
        )
        if values.get("decision_actor_id") is not None:
            actor = session.get(
                AuthenticatedActorRow,
                values["decision_actor_id"],
            )
            if (
                actor is None
                or actor.authentication_event_id
                != values.get("decision_authentication_event_id")
                or "approval_decider" not in actor.roles
            ):
                raise ValueError(
                    "seeded approval requires an independent decider receipt"
                )
        if operation in {
            ApprovalOperation.CREATE_OPPORTUNITY,
            ApprovalOperation.CREATE_QUOTE,
        }:
            table_name = f"{entity_type}s"
            incarnation_id = self._allocate_incarnation_id(
                session,
                table_name,
                entity_id,
            )
            target_state = {
                "reservation": "active",
                "entity_type": entity_type,
                "entity_id": entity_id,
                "incarnation_id": incarnation_id,
            }
            values["target_state_version"] = 0
            values["target_incarnation_id"] = incarnation_id
            values["target_state_digest"] = content_sha256(target_state)
            reservation_id = cast(str, values["reservation_id"])
            return ApprovalReservation(
                id=reservation_id,
                approval_id=cast(str, values["id"]),
                entity_type=entity_type,
                entity_id=entity_id,
                incarnation_id=incarnation_id,
                status="active",
                expires_at=values["expires_at"],
                consumed_at=None,
            )
        target_model = APPROVABLE_MODELS[entity_type]
        target = session.get(target_model, entity_id)
        if target is None:
            raise ValueError("seeded approval target is missing")
        if isinstance(target, (Opportunity, Quote)):
            target_state = self._commercial_state(target)
            values["target_state_version"] = target.state_version
            values["target_incarnation_id"] = target.incarnation_id
        else:
            target_state = {
                "id": target.id,
                "status": target.status,
                "priority": target.priority,
            }
            values["target_state_version"] = 0
            values["target_incarnation_id"] = content_sha256(
                {
                    "namespace": "crmvoicebench-case-review-target-v1",
                    "case_id": entity_id,
                }
            )
        values["target_state_digest"] = content_sha256(target_state)
        return None

    def _next_commercial_reservation_id(
        self,
        session: Session,
        *,
        model: type[Opportunity | Quote],
        entity_type: Literal["opportunity", "quote"],
    ) -> str:
        return self._next_id(session, model, entity_type)

    def _next_id(self, session: Session, model: Any, prefix: str) -> str:
        existing_ids = list(session.scalars(select(model.id)).all())
        if model in {Opportunity, Quote}:
            entity_type = "opportunity" if model is Opportunity else "quote"
            existing_ids.extend(
                session.scalars(
                    select(ApprovalReservation.entity_id).where(
                        ApprovalReservation.entity_type == entity_type
                    )
                ).all()
            )
        suffix_pattern = (
            rf"(?:-{re.escape(self._generated_id_suffix)})?"
            if self._generated_id_suffix
            else ""
        )
        pattern = re.compile(rf"^{re.escape(prefix)}-(\d+){suffix_pattern}$")
        numeric_ids = (
            int(match.group(1))
            for entity_id in existing_ids
            if (match := pattern.fullmatch(entity_id)) is not None
        )
        candidate_number = max(numeric_ids, default=0) + 1
        while True:
            candidate = f"{prefix}-{candidate_number:04d}"
            if self._generated_id_suffix:
                candidate = f"{candidate}-{self._generated_id_suffix}"
            if session.get(model, candidate) is None:
                return candidate
            candidate_number += 1

    def _next_audit_sequence(self, session: Session) -> int:
        current = session.scalar(select(func.max(AuditEventRow.sequence)))
        return int(current or 0) + 1

    def _now(self, session: Session) -> datetime:
        value = (
            occurred_at_for_sequence(self._next_audit_sequence(session))
            if self._clock is None
            else self._clock()
        )
        if value.utcoffset() is None:
            raise ValueError("world clock must return a timezone-aware instant")
        return value.astimezone(UTC).replace(tzinfo=None)

    def _current_audit_sequence(self, session: Session) -> int:
        current = session.scalar(select(func.max(AuditEventRow.sequence)))
        return int(current or 0)

    def _snapshot_rows(
        self,
        session: Session,
        model: Any,
        fields: tuple[str, ...],
    ) -> tuple[dict[str, Any], ...]:
        order_column = model.id if hasattr(model, "id") else model.key
        rows = session.scalars(select(model).order_by(order_column)).all()
        return tuple(
            {field_name: getattr(row, field_name) for field_name in fields}
            for row in rows
        )

    def _require(
        self,
        session: Session,
        model: Any,
        entity_id: str,
        reason: str,
    ) -> Any:
        row = session.get(model, entity_id)
        if row is None:
            raise WorldExecutionError("failed", reason)
        return row
