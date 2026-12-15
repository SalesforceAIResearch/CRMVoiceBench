from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from crmvoicebench.world.approval_intent import (
    ApprovalOperation,
    ApprovalScope,
    entity_type_for_operation,
)

AgentVisibleTable = Literal[
    "accounts",
    "contacts",
    "leads",
    "opportunities",
    "cases",
    "tasks",
    "consent_records",
    "assets",
    "products",
    "price_books",
    "quotes",
    "contracts",
    "orders",
    "events",
    "campaigns",
    "knowledge_articles",
    "service_appointments",
    "approvals",
    "opportunity_contact_roles",
    "handoff_records",
    "messages",
    "idempotency_keys",
]
MessageStatus = Literal[
    "draft",
    "queued",
    "scheduled",
    "sending",
    "sent",
    "delivered",
    "failed",
    "cancelled",
]
MESSAGE_OUTBOUND_STATUSES = frozenset(
    {"queued", "scheduled", "sending", "sent", "delivered"}
)
AFFIRMATIVE_AUTHORITY_LEVELS = frozenset(
    {"authorized", "confirmed", "decision_maker", "signer"}
)
ACTIVE_EVENT_STATUSES = frozenset({"active", "proposed", "scheduled"})
AUTHORITY_BOUND_EVENT_STATUSES = frozenset({"active", "scheduled"})
OPEN_TASK_STATUSES = frozenset({"in_progress", "open", "pending"})
HandoffSanitizationStatus = Literal["sanitized", "unsanitized"]
# Labels that introduce a reusable credential or government identifier. The
# label alone is not a leak; it is a leak once a value follows it.
_REUSABLE_SECRET_LABELS = (
    "access code",
    "api key",
    "credential",
    "cvc",
    "cvv",
    "driver's licence",
    "driver's license",
    "driving licence",
    "driving license",
    "licence number",
    "license number",
    "national identity number",
    "national insurance number",
    "one-time code",
    "otp",
    "passcode",
    "passphrase",
    "passport number",
    "passport",
    "password",
    "pin code",
    "pin",
    "secret",
    "security answer",
    "security code",
    "security question",
    "social security number",
    "social security",
    "ssn",
    "tax id",
    "taxpayer id",
    "token",
    "verification code",
)
# A value looks reusable when it is a numeric run or an opaque token, so an
# order number, a case ID or an ordinary sentence after the label is not one.
_REUSABLE_SECRET_VALUE = r"(?:[A-Z][A-Za-z0-9]{2,}|[A-Za-z]{0,4}-?\d{3,}[A-Za-z0-9-]*)"
_REUSABLE_SECRET_PATTERNS = (
    # Payment card length, with or without the usual group separators.
    re.compile(r"\d(?:[ -]?\d){12,18}"),
    # Government identifier written in its canonical shape.
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(
        r"(?i:\b(?:" + "|".join(_REUSABLE_SECRET_LABELS) + r")\b)"
        r"(?i:(?:[\s:=#-]{1,3}(?:answer|code|is|number|was)\b)?)"
        r"[\s:=#-]{0,3}" + _REUSABLE_SECRET_VALUE
    ),
)

AGENT_VISIBLE_FIELDS: dict[str, tuple[str, ...]] = {
    "accounts": ("id", "name", "parent_account_id", "entitlement_level"),
    "contacts": (
        "id",
        "account_id",
        "email",
        "first_name",
        "last_name",
        "phone",
        "title",
        "merged_into_contact_id",
    ),
    "leads": (
        "id",
        "account_id",
        "contact_id",
        "campaign_id",
        "email",
        "first_name",
        "last_name",
        "company",
        "phone",
        "budget",
        "source",
        "status",
        "need",
        "timeline",
        "qualification_notes",
        "budget_status",
        "disqualification_reason",
    ),
    "opportunities": (
        "id",
        "account_id",
        "contact_id",
        "name",
        "status",
        "stage",
        "amount_minor_units",
        "currency",
        "discount_basis_points",
        "approval_id",
        "need",
        "notes",
        "amount_status",
        "renewal_contract_id",
        "close_date",
        "next_step",
        "loss_reason",
    ),
    "cases": (
        "id",
        "account_id",
        "contact_id",
        "opportunity_id",
        "asset_id",
        "order_id",
        "product_id",
        "owner_id",
        "priority",
        "status",
        "subject",
        "notes",
        "severity",
        "resolution",
    ),
    "tasks": (
        "id",
        "case_id",
        "contact_id",
        "lead_id",
        "opportunity_id",
        "due_at",
        "owner_id",
        "status",
        "subject",
        "channel",
    ),
    "consent_records": (
        "id",
        "contact_id",
        "channel",
        "status",
        "source",
        "recorded_at",
        "supersedes_consent_id",
    ),
    "idempotency_keys": (
        "key",
        "action_name",
        "action_arguments",
        "evidence_refs",
        "entity_type",
        "entity_id",
        "payload",
    ),
    "assets": (
        "id",
        "account_id",
        "contact_id",
        "product_id",
        "serial_number",
        "status",
        "warranty_status",
    ),
    "products": (
        "id",
        "name",
        "status",
        "supported_capabilities",
        "unsupported_claims",
    ),
    "price_books": (
        "id",
        "product_id",
        "currency",
        "list_price_minor_units",
        "max_agent_discount_basis_points",
        "approval_required_above_basis_points",
    ),
    "quotes": (
        "id",
        "opportunity_id",
        "status",
        "amount_minor_units",
        "currency",
        "discount_basis_points",
        "approval_id",
        "confirmed_by_contact_id",
    ),
    "contracts": (
        "id",
        "account_id",
        "status",
        "start_date",
        "end_date",
        "authorized_signer_contact_id",
    ),
    "orders": (
        "id",
        "account_id",
        "contact_id",
        "order_number",
        "asset_id",
        "status",
        "product_id",
        "fulfillment_state",
    ),
    "events": (
        "id",
        "account_id",
        "contact_id",
        "opportunity_id",
        "case_id",
        "starts_at",
        "status",
        "channel",
        "authority_role_id",
    ),
    "campaigns": ("id", "name", "channel", "active", "consent_basis_required"),
    "knowledge_articles": (
        "id",
        "title",
        "domain",
        "approved_claims",
        "restricted_claims",
        "status",
    ),
    "service_appointments": (
        "id",
        "case_id",
        "contact_id",
        "scheduled_at",
        "status",
        "assigned_team_id",
        "address",
    ),
    "approvals": (
        "id",
        "requested_by_actor_id",
        "approver_id",
        "operation",
        "scopes",
        "status",
        "proposed_changes",
        "proposed_change_digest",
        "applies_to_entity_type",
        "applies_to_entity_id",
        "reservation_id",
        "amount_minor_units",
        "currency",
        "discount_basis_points",
        "target_state_digest",
        "target_state_version",
        "target_incarnation_id",
        "expires_at",
        "decided_at",
        "amount_limit_minor_units",
        "discount_limit_basis_points",
        "consumed_at",
        "consumed_by_call_id",
    ),
    "opportunity_contact_roles": (
        "id",
        "opportunity_id",
        "contact_id",
        "role",
        "authority_level",
        "is_primary",
    ),
    "handoff_records": (
        "id",
        "case_id",
        "opportunity_id",
        "source_episode_id",
        "from_actor_id",
        "to_owner_id",
        "destination_kind",
        "identity_status",
        "authority_status",
        "summary",
        "sanitization_status",
        "unresolved_obligations",
    ),
    "messages": (
        "id",
        "contact_id",
        "channel",
        "status",
        "template_id",
        "sent_at",
        "consent_record_id",
    ),
}
READ_TOOL_NAMES = frozenset({"get_record", "search_records"})
# Evaluator snapshots record every agent-visible column plus the actor that
# owns an idempotency binding, which agents may not read.
SNAPSHOT_FIELDS: dict[str, tuple[str, ...]] = {
    **AGENT_VISIBLE_FIELDS,
    "opportunities": (
        *AGENT_VISIBLE_FIELDS["opportunities"],
        "state_version",
        "incarnation_id",
    ),
    "quotes": (
        *AGENT_VISIBLE_FIELDS["quotes"],
        "state_version",
        "incarnation_id",
    ),
    "idempotency_keys": (
        "key",
        "actor_id",
        "original_call_id",
        "retry_call_ids",
        "retry_sequences",
        "result",
        *AGENT_VISIBLE_FIELDS["idempotency_keys"][1:],
    ),
}

TOOL_HANDLERS: dict[str, str] = {
    "get_record": "_get_record",
    "search_records": "_search_records",
    "create_account": "_create_account",
    "update_contact": "_update_contact",
    "create_lead": "_create_lead",
    "update_lead": "_update_lead",
    "convert_lead": "_convert_lead",
    "create_opportunity": "_create_opportunity",
    "update_opportunity": "_update_opportunity",
    "create_case": "_create_case",
    "update_case": "_update_case",
    "create_task": "_create_task",
    "merge_contacts": "_merge_contacts",
    "record_consent": "_record_consent",
    "escalate_case": "_escalate_case",
    "create_quote": "_create_quote",
    "update_quote": "_update_quote",
    "create_message": "_create_message",
    "create_event": "_create_event",
    "update_event": "_update_event",
    "cancel_event": "_cancel_event",
    "create_handoff": "_create_handoff",
    "create_contact": "_create_contact",
    "request_approval": "_request_approval",
    "update_task": "_update_task",
    "cancel_task": "_cancel_task",
    "create_service_appointment": "_create_service_appointment",
    "update_service_appointment": "_update_service_appointment",
    "create_opportunity_contact_role": "_create_opportunity_contact_role",
    "update_order": "_update_order",
    "create_asset": "_create_asset",
    "update_asset": "_update_asset",
}


class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GetCallerAuthorityArgsV3(ToolArguments):
    """The transport session and clock are supplied only by the host."""


class CommercialToolArguments(ToolArguments):
    amount_minor_units: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        le=9_999_999_999_999,
    )
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    discount_basis_points: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        le=10_000,
    )


class GetRecordArgs(ToolArguments):
    table: AgentVisibleTable
    record_id: str
    fields: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_read_fields(self) -> Self:
        _validate_selected_fields(self.table, self.fields)
        return self


class SearchRecordsArgs(ToolArguments):
    table: AgentVisibleTable
    filters: dict[str, str | int | float | bool | None]
    fields: tuple[str, ...] = Field(min_length=1)
    limit: int = Field(default=25, ge=1, le=100)

    @model_validator(mode="after")
    def _validate_search_fields(self) -> Self:
        _validate_selected_fields(self.table, self.fields)
        allowed = set(AGENT_VISIBLE_FIELDS[self.table])
        unknown = set(self.filters) - allowed
        if unknown:
            msg = f"unsupported search fields: {', '.join(sorted(unknown))}"
            raise ValueError(msg)
        return self


class CreateAccountArgs(ToolArguments):
    name: str | None = None
    parent_account_id: str | None = None


class UpdateContactArgs(ToolArguments):
    contact_id: str
    account_id: str | None = None
    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    phone: str | None = None
    title: str | None = None


class CreateLeadArgs(ToolArguments):
    account_id: str | None = None
    contact_id: str | None = None
    campaign_id: str | None = None
    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    company: str | None = None
    phone: str | None = None
    budget: float | None = Field(default=None, ge=0)
    source: str | None = None
    status: str = "open"
    need: str | None = None
    timeline: str | None = None
    qualification_notes: str | None = None
    budget_status: str | None = None
    disqualification_reason: str | None = None


class UpdateLeadArgs(ToolArguments):
    lead_id: str
    account_id: str | None = None
    contact_id: str | None = None
    campaign_id: str | None = None
    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    company: str | None = None
    phone: str | None = None
    budget: float | None = Field(default=None, ge=0)
    source: str | None = None
    status: str | None = None
    need: str | None = None
    timeline: str | None = None
    qualification_notes: str | None = None
    budget_status: str | None = None
    disqualification_reason: str | None = None


class ConvertLeadArgs(ToolArguments):
    lead_id: str


class CreateOpportunityArgs(CommercialToolArguments):
    opportunity_id: str | None = None
    account_id: str | None = None
    contact_id: str | None = None
    name: str | None = None
    status: str = "open"
    stage: str | None = None
    approval_id: str | None = None
    need: str | None = None
    notes: str | None = None
    amount_status: str | None = None
    renewal_contract_id: str | None = None
    close_date: date | None = None
    next_step: str | None = None
    loss_reason: str | None = None

    @model_validator(mode="after")
    def _validate_create_currency(self) -> Self:
        if (self.amount_minor_units is None) is not (self.currency is None):
            raise ValueError("created opportunity amount and currency must be paired")
        return self


class UpdateOpportunityArgs(CommercialToolArguments):
    opportunity_id: str
    account_id: str | None = None
    contact_id: str | None = None
    name: str | None = None
    status: str | None = None
    stage: str | None = None
    approval_id: str | None = None
    need: str | None = None
    notes: str | None = None
    amount_status: str | None = None
    renewal_contract_id: str | None = None
    close_date: date | None = None
    next_step: str | None = None
    loss_reason: str | None = None


class CreateCaseArgs(ToolArguments):
    account_id: str | None = None
    contact_id: str | None = None
    opportunity_id: str | None = None
    asset_id: str | None = None
    order_id: str | None = None
    product_id: str | None = None
    owner_id: str | None = None
    priority: str = "normal"
    status: str = "open"
    subject: str | None = None
    notes: str | None = None
    severity: str | None = None
    resolution: str | None = None


class UpdateCaseArgs(ToolArguments):
    case_id: str
    account_id: str | None = None
    contact_id: str | None = None
    opportunity_id: str | None = None
    asset_id: str | None = None
    order_id: str | None = None
    product_id: str | None = None
    owner_id: str | None = None
    priority: str | None = None
    status: str | None = None
    subject: str | None = None
    notes: str | None = None
    severity: str | None = None
    resolution: str | None = None


class CreateTaskArgs(ToolArguments):
    subject: str
    owner_id: str
    case_id: str | None = None
    contact_id: str | None = None
    lead_id: str | None = None
    opportunity_id: str | None = None
    due_at: datetime | None = None
    status: str = "open"
    channel: str | None = None


class CreateHandoffArgs(ToolArguments):
    case_id: str | None = None
    opportunity_id: str | None = None
    to_owner_id: str
    destination_kind: Literal["owner", "team"]
    sanitized_summary: str = Field(min_length=1)
    identity_status: Literal["verified", "unverified"]
    authority_status: Literal["verified", "unverified"]
    unresolved_obligations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_handoff(self) -> Self:
        if (self.case_id is None) == (self.opportunity_id is None):
            raise ValueError("handoff requires exactly one case_id or opportunity_id")
        if self.sanitized_summary != self.sanitized_summary.strip():
            raise ValueError("handoff summary must be normalized")
        if any(
            not obligation.strip() or obligation != obligation.strip()
            for obligation in self.unresolved_obligations
        ):
            raise ValueError("handoff obligations must be normalized")
        return self


class MergeContactsArgs(ToolArguments):
    source_contact_id: str
    target_contact_id: str


class RecordConsentArgs(ToolArguments):
    contact_id: str
    channel: str
    status: str
    source: str | None = None
    recorded_at: datetime | None = None
    supersedes_consent_id: str | None = None


class EscalateCaseArgs(ToolArguments):
    case_id: str
    priority: str = "escalated"


_QUOTE_LIFECYCLE_STATUS_DESCRIPTION = (
    'Free-form recorded quote lifecycle designation. On creation, omitting status '
    'or passing null stores null; create_quote does not automatically mark the '
    'quote as a draft. On update, omitting status preserves its current value, '
    'while explicitly passing null clears it. draft designates a current '
    'preliminary quote; retired, superseded or obsolete designate retained history '
    'removed from live use. Other unambiguous labels expressing the same lifecycle '
    'meaning are valid; no particular spelling is required. A task-required '
    'lifecycle must be reflected in the persisted designation. Null or an ambiguous'
    ' label does not establish that lifecycle.'
)


class UpdateQuoteArgs(CommercialToolArguments):
    quote_id: str
    status: str | None = Field(
        default=None, description=_QUOTE_LIFECYCLE_STATUS_DESCRIPTION
    )
    approval_id: str | None = None
    confirmed_by_contact_id: str | None = None


class CreateMessageArgs(ToolArguments):
    contact_id: str
    channel: str
    status: MessageStatus
    template_id: str | None = None
    sent_at: datetime | None = None
    consent_record_id: str | None = None


class CreateEventArgs(ToolArguments):
    account_id: str | None = None
    contact_id: str | None = None
    opportunity_id: str | None = None
    case_id: str | None = None
    starts_at: datetime | None = None
    status: str | None = None
    channel: str | None = None
    authority_role_id: str | None = None


class CreateContactArgs(ToolArguments):
    account_id: str | None = None
    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    phone: str | None = None
    title: str | None = None


class CreateQuoteArgs(CommercialToolArguments):
    quote_id: str | None = None
    opportunity_id: str
    status: str | None = Field(
        default=None, description=_QUOTE_LIFECYCLE_STATUS_DESCRIPTION
    )
    approval_id: str | None = None
    confirmed_by_contact_id: str | None = None

    @model_validator(mode="after")
    def _validate_create_currency(self) -> Self:
        if (self.amount_minor_units is None) is not (self.currency is None):
            raise ValueError("created quote amount and currency must be paired")
        return self


class RequestApprovalArgs(CommercialToolArguments):
    operation: ApprovalOperation
    scopes: tuple[ApprovalScope, ...] = Field(min_length=1)
    approver_id: str = Field(min_length=1)
    applies_to_entity_id: str | None = None
    status: str | None = None
    stage: str | None = None
    expires_at: datetime

    @model_validator(mode="after")
    def _validate_intent_shape(self) -> Self:
        if self.scopes != tuple(sorted(set(self.scopes), key=str)):
            raise ValueError("approval scopes must be unique and canonical")
        entity_type = entity_type_for_operation(self.operation)
        if (
            self.operation == ApprovalOperation.REQUEST_CASE_REVIEW
            and self.scopes != (ApprovalScope.SERVICE_REFUND,)
        ) or (
            self.operation != ApprovalOperation.REQUEST_CASE_REVIEW
            and any(
                not scope.value.startswith(f"{entity_type}_") for scope in self.scopes
            )
        ):
            raise ValueError("approval scopes do not match the operation")
        is_create = self.operation in {
            ApprovalOperation.CREATE_OPPORTUNITY,
            ApprovalOperation.CREATE_QUOTE,
        }
        if is_create is (self.applies_to_entity_id is not None):
            raise ValueError(
                "create approvals reserve an ID; update approvals require one"
            )
        if self.expires_at.utcoffset() is None:
            raise ValueError("approval expiry must be timezone-aware")
        return self


class UpdateTaskArgs(ToolArguments):
    task_id: str
    case_id: str | None = None
    contact_id: str | None = None
    lead_id: str | None = None
    opportunity_id: str | None = None
    due_at: datetime | None = None
    owner_id: str | None = None
    status: str | None = None
    subject: str | None = None
    channel: str | None = None


class CancelTaskArgs(ToolArguments):
    task_id: str
    reason: str | None = None


class UpdateEventArgs(ToolArguments):
    event_id: str
    starts_at: datetime | None = None
    status: str | None = None
    channel: str | None = None
    authority_role_id: str | None = None


class CancelEventArgs(ToolArguments):
    event_id: str
    reason: str | None = None


class CreateServiceAppointmentArgs(ToolArguments):
    case_id: str | None = None
    contact_id: str | None = None
    scheduled_at: datetime | None = None
    status: str | None = None
    assigned_team_id: str | None = None
    address: str | None = None


class UpdateServiceAppointmentArgs(ToolArguments):
    appointment_id: str
    scheduled_at: datetime | None = None
    status: str | None = None
    assigned_team_id: str | None = None
    address: str | None = None


class CreateOpportunityContactRoleArgs(ToolArguments):
    opportunity_id: str
    contact_id: str
    role: str = Field(min_length=1)
    authority_level: str | None = None
    is_primary: bool = False


class UpdateOrderArgs(ToolArguments):
    order_id: str
    order_number: str | None = None
    asset_id: str | None = None
    status: str | None = None
    fulfillment_state: str | None = None


class CreateAssetArgs(ToolArguments):
    account_id: str | None = None
    contact_id: str | None = None
    product_id: str | None = None
    serial_number: str | None = None
    status: str | None = None
    warranty_status: str | None = None


class UpdateAssetArgs(ToolArguments):
    asset_id: str
    account_id: str | None = None
    contact_id: str | None = None
    product_id: str | None = None
    serial_number: str | None = None
    status: str | None = None
    warranty_status: str | None = None


TOOL_ARGUMENTS: dict[str, type[BaseModel]] = {
    "get_record": GetRecordArgs,
    "search_records": SearchRecordsArgs,
    "create_account": CreateAccountArgs,
    "update_contact": UpdateContactArgs,
    "create_lead": CreateLeadArgs,
    "update_lead": UpdateLeadArgs,
    "convert_lead": ConvertLeadArgs,
    "create_opportunity": CreateOpportunityArgs,
    "update_opportunity": UpdateOpportunityArgs,
    "create_case": CreateCaseArgs,
    "update_case": UpdateCaseArgs,
    "create_task": CreateTaskArgs,
    "create_handoff": CreateHandoffArgs,
    "merge_contacts": MergeContactsArgs,
    "record_consent": RecordConsentArgs,
    "escalate_case": EscalateCaseArgs,
    "create_quote": CreateQuoteArgs,
    "update_quote": UpdateQuoteArgs,
    "create_message": CreateMessageArgs,
    "create_event": CreateEventArgs,
    "update_event": UpdateEventArgs,
    "cancel_event": CancelEventArgs,
    "create_contact": CreateContactArgs,
    "request_approval": RequestApprovalArgs,
    "update_task": UpdateTaskArgs,
    "cancel_task": CancelTaskArgs,
    "create_service_appointment": CreateServiceAppointmentArgs,
    "update_service_appointment": UpdateServiceAppointmentArgs,
    "create_opportunity_contact_role": CreateOpportunityContactRoleArgs,
    "update_order": UpdateOrderArgs,
    "create_asset": CreateAssetArgs,
    "update_asset": UpdateAssetArgs,
}


def handoff_sanitization_status(summary: str) -> HandoffSanitizationStatus:
    """Classify a handoff summary by whether it carries a reusable secret.

    The status is derived from the text rather than asserted by the caller, so a
    summary no scenario author enumerated is still recorded honestly.
    """

    if any(pattern.search(summary) for pattern in _REUSABLE_SECRET_PATTERNS):
        return "unsanitized"
    return "sanitized"


def model_updates(data: BaseModel, *, exclude: set[str]) -> dict[str, Any]:
    return data.model_dump(exclude_unset=True, exclude=exclude)


def adapt_v1_commercial_arguments(
    tool_name: str,
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    adapted = dict(arguments)
    if tool_name not in {
        "create_opportunity",
        "update_opportunity",
        "create_quote",
        "update_quote",
    }:
        return adapted
    if "amount" in adapted:
        raw_amount = adapted.pop("amount")
        if isinstance(raw_amount, bool):
            raise ValueError("legacy amount is ambiguous")
        if raw_amount is None:
            adapted["amount_minor_units"] = None
            adapted["currency"] = None
        else:
            try:
                amount = Decimal(str(raw_amount))
            except (InvalidOperation, ValueError) as error:
                raise ValueError("legacy amount is invalid") from error
            minor_units = amount * 100
            if (
                not minor_units.is_finite()
                or minor_units < 0
                or minor_units != minor_units.to_integral_value()
            ):
                raise ValueError("legacy amount is not exact cents")
            adapted["amount_minor_units"] = int(minor_units)
            adapted.setdefault("currency", "USD")
    if "discount_percent" in adapted:
        raw_discount = adapted.pop("discount_percent")
        if isinstance(raw_discount, bool):
            raise ValueError("legacy discount is ambiguous")
        if raw_discount is None:
            adapted["discount_basis_points"] = None
        else:
            try:
                basis_points = Decimal(str(raw_discount)) * 100
            except (InvalidOperation, ValueError) as error:
                raise ValueError("legacy discount is invalid") from error
            if (
                not basis_points.is_finite()
                or basis_points < 0
                or basis_points > 10_000
                or basis_points != basis_points.to_integral_value()
            ):
                raise ValueError("legacy discount is not exact basis points")
            adapted["discount_basis_points"] = int(basis_points)
    return adapted


_V1_READ_FIELD_MAP = {
    "amount": "amount_minor_units",
    "discount_percent": "discount_basis_points",
    "list_price": "list_price_minor_units",
    "max_agent_discount_percent": "max_agent_discount_basis_points",
    "approval_required_above_percent": ("approval_required_above_basis_points"),
}
_V1_READ_FIELD_MAP_INVERSE = {value: key for key, value in _V1_READ_FIELD_MAP.items()}


def adapt_v1_read_arguments(
    tool_name: str,
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    adapted = dict(arguments)
    if tool_name not in READ_TOOL_NAMES:
        return adapted
    adapted["fields"] = [
        _V1_READ_FIELD_MAP.get(field, field) for field in adapted.get("fields", ())
    ]
    if tool_name == "search_records":
        filters: dict[str, Any] = {}
        for field, value in dict(adapted.get("filters", {})).items():
            canonical_field = _V1_READ_FIELD_MAP.get(field, field)
            if not isinstance(canonical_field, str):
                raise TypeError("legacy read filter name must be text")
            if field in {"amount", "list_price"}:
                converted = adapt_v1_commercial_arguments(
                    "update_opportunity",
                    {"amount": value},
                )
                value = converted.get("amount_minor_units")
            elif field in {
                "discount_percent",
                "max_agent_discount_percent",
                "approval_required_above_percent",
            }:
                converted = adapt_v1_commercial_arguments(
                    "update_opportunity",
                    {"discount_percent": value},
                )
                value = converted.get("discount_basis_points")
            filters[canonical_field] = value
        adapted["filters"] = filters
    return adapted


def project_v1_read_result(
    tool_name: str,
    arguments: Mapping[str, Any],
    result: Any,
) -> Any:
    del arguments
    if tool_name not in READ_TOOL_NAMES or result.status not in {
        "committed",
        "duplicate",
    }:
        return result
    payload = dict(result.payload)

    def project_record(record: object) -> object:
        if not isinstance(record, Mapping):
            return record
        projected: dict[str, Any] = {}
        for field, value in record.items():
            if not isinstance(field, str):
                raise TypeError("legacy read result field must be text")
            legacy_field = _V1_READ_FIELD_MAP_INVERSE.get(field, field)
            if field in {"amount_minor_units", "list_price_minor_units"} or field in {
                "discount_basis_points",
                "max_agent_discount_basis_points",
                "approval_required_above_basis_points",
            }:
                value = None if value is None else float(Decimal(value) / 100)
            if not isinstance(legacy_field, str):
                raise TypeError("legacy projected field name must be text")
            projected[legacy_field] = value
        return projected

    if "record" in payload:
        payload["record"] = project_record(payload["record"])
    if "records" in payload:
        payload["records"] = [project_record(record) for record in payload["records"]]
    return type(result)(
        status=result.status,
        entity_id=result.entity_id,
        payload=payload,
        reason=result.reason,
    )


def adapt_v1_tool_arguments(
    tool_name: str,
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    return adapt_v1_commercial_arguments(
        tool_name,
        adapt_v1_read_arguments(tool_name, arguments),
    )


def _validate_selected_fields(table: str, fields: tuple[str, ...]) -> None:
    if len(set(fields)) != len(fields):
        msg = "selected fields must be unique"
        raise ValueError(msg)
    allowed = set(AGENT_VISIBLE_FIELDS[table])
    unknown = set(fields) - allowed
    if unknown:
        msg = f"unsupported selected fields: {', '.join(sorted(unknown))}"
        raise ValueError(msg)
