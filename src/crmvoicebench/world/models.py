from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, Date, Float, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class AuthenticatedActorRow(Base):
    __tablename__ = "authenticated_actors"

    actor_id: Mapped[str] = mapped_column(String, primary_key=True)
    authentication_event_id: Mapped[str] = mapped_column(String, unique=True)
    roles: Mapped[list[str]] = mapped_column(JSON)
    authenticated_at: Mapped[datetime]


class CallerSubjectRowV3(Base):
    __tablename__ = "caller_subjects_v3"

    subject_id: Mapped[str] = mapped_column(String, primary_key=True)
    entity_table: Mapped[str] = mapped_column(String)
    entity_id: Mapped[str] = mapped_column(String)
    scopes: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    credential_verifier_sha256: Mapped[str] = mapped_column(String)


class CallerRuleRowV3(Base):
    __tablename__ = "caller_rules_v3"

    rule_id: Mapped[str] = mapped_column(String, primary_key=True)
    tool: Mapped[str] = mapped_column(String)
    scope: Mapped[str] = mapped_column(String)
    table: Mapped[str] = mapped_column(String)
    target_argument: Mapped[str] = mapped_column(String)
    when_fields: Mapped[list[str]] = mapped_column(JSON)
    field_argument: Mapped[str | None] = mapped_column(String, nullable=True)


class CallerAuthSessionRowV3(Base):
    __tablename__ = "caller_auth_sessions_v3"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    subject_id: Mapped[str] = mapped_column(ForeignKey("caller_subjects_v3.subject_id"))
    subject_table: Mapped[str] = mapped_column(String)
    subject_entity_id: Mapped[str] = mapped_column(String)
    scopes: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    issuer_actor_id: Mapped[str] = mapped_column(
        ForeignKey("authenticated_actors.actor_id")
    )
    issuer_authentication_event_id: Mapped[str] = mapped_column(String)
    authentication_event_id: Mapped[str] = mapped_column(String, unique=True)
    episode_id: Mapped[str] = mapped_column(String)
    transport_session_id: Mapped[str] = mapped_column(String)
    generation: Mapped[int] = mapped_column(Integer)
    issued_broker_sequence: Mapped[int] = mapped_column(Integer)
    issued_timestamp_ms: Mapped[int] = mapped_column(Integer)
    expires_at_ms: Mapped[int] = mapped_column(Integer)
    proof_sha256: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    revoked_by_actor_id: Mapped[str | None] = mapped_column(
        ForeignKey("authenticated_actors.actor_id"), nullable=True
    )
    revocation_event_id: Mapped[str | None] = mapped_column(String, nullable=True)
    revoked_episode_id: Mapped[str | None] = mapped_column(String, nullable=True)
    revoked_transport_session_id: Mapped[str | None] = mapped_column(
        String, nullable=True
    )
    revoked_broker_sequence: Mapped[int | None] = mapped_column(Integer, nullable=True)
    revoked_timestamp_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)


class CallerAuthActionRowV3(Base):
    __tablename__ = "caller_auth_actions_v3"

    idempotency_key: Mapped[str] = mapped_column(String, primary_key=True)
    call_id: Mapped[str] = mapped_column(String)
    actor_id: Mapped[str] = mapped_column(String)
    episode_id: Mapped[str] = mapped_column(String)
    action_name: Mapped[str] = mapped_column(String)
    action_arguments: Mapped[dict[str, Any]] = mapped_column(JSON)
    evidence_refs: Mapped[list[str]] = mapped_column(JSON)
    result: Mapped[dict[str, Any]] = mapped_column(JSON)
    audit_sequence: Mapped[int] = mapped_column(
        ForeignKey("audit_events.sequence"), unique=True
    )


class Account(Base):
    __tablename__ = "accounts"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str | None] = mapped_column(String, nullable=True)
    parent_account_id: Mapped[str | None] = mapped_column(
        ForeignKey("accounts.id"),
        nullable=True,
    )
    entitlement_level: Mapped[str | None] = mapped_column(String, nullable=True)


class Contact(Base):
    __tablename__ = "contacts"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str | None] = mapped_column(
        ForeignKey("accounts.id"), nullable=True
    )
    email: Mapped[str | None] = mapped_column(String, nullable=True)
    first_name: Mapped[str | None] = mapped_column(String, nullable=True)
    last_name: Mapped[str | None] = mapped_column(String, nullable=True)
    phone: Mapped[str | None] = mapped_column(String, nullable=True)
    title: Mapped[str | None] = mapped_column(String, nullable=True)
    merged_into_contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )


class Lead(Base):
    __tablename__ = "leads"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str | None] = mapped_column(
        ForeignKey("accounts.id"), nullable=True
    )
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    campaign_id: Mapped[str | None] = mapped_column(
        ForeignKey("campaigns.id"),
        nullable=True,
    )
    email: Mapped[str | None] = mapped_column(String, nullable=True)
    first_name: Mapped[str | None] = mapped_column(String, nullable=True)
    last_name: Mapped[str | None] = mapped_column(String, nullable=True)
    company: Mapped[str | None] = mapped_column(String, nullable=True)
    phone: Mapped[str | None] = mapped_column(String, nullable=True)
    budget: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String, default="open")
    need: Mapped[str | None] = mapped_column(String, nullable=True)
    timeline: Mapped[str | None] = mapped_column(String, nullable=True)
    qualification_notes: Mapped[str | None] = mapped_column(String, nullable=True)
    budget_status: Mapped[str | None] = mapped_column(String, nullable=True)
    disqualification_reason: Mapped[str | None] = mapped_column(String, nullable=True)


class Opportunity(Base):
    __tablename__ = "opportunities"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str | None] = mapped_column(
        ForeignKey("accounts.id"), nullable=True
    )
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    name: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String, default="open")
    stage: Mapped[str | None] = mapped_column(String, nullable=True)
    amount_minor_units: Mapped[int | None] = mapped_column(Integer, nullable=True)
    currency: Mapped[str | None] = mapped_column(String, nullable=True)
    discount_basis_points: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    state_version: Mapped[int] = mapped_column(Integer, default=1)
    incarnation_id: Mapped[str] = mapped_column(String)
    approval_id: Mapped[str | None] = mapped_column(
        ForeignKey("approvals.id"),
        nullable=True,
    )
    need: Mapped[str | None] = mapped_column(String, nullable=True)
    notes: Mapped[str | None] = mapped_column(String, nullable=True)
    amount_status: Mapped[str | None] = mapped_column(String, nullable=True)
    renewal_contract_id: Mapped[str | None] = mapped_column(
        ForeignKey("contracts.id"),
        nullable=True,
    )
    close_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    next_step: Mapped[str | None] = mapped_column(String, nullable=True)
    loss_reason: Mapped[str | None] = mapped_column(String, nullable=True)


class Case(Base):
    __tablename__ = "cases"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str | None] = mapped_column(
        ForeignKey("accounts.id"), nullable=True
    )
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    opportunity_id: Mapped[str | None] = mapped_column(
        ForeignKey("opportunities.id"), nullable=True
    )
    asset_id: Mapped[str | None] = mapped_column(ForeignKey("assets.id"), nullable=True)
    order_id: Mapped[str | None] = mapped_column(ForeignKey("orders.id"), nullable=True)
    product_id: Mapped[str | None] = mapped_column(
        ForeignKey("products.id"), nullable=True
    )
    owner_id: Mapped[str | None] = mapped_column(String, nullable=True)
    priority: Mapped[str] = mapped_column(String, default="normal")
    status: Mapped[str] = mapped_column(String, default="open")
    subject: Mapped[str | None] = mapped_column(String, nullable=True)
    notes: Mapped[str | None] = mapped_column(String, nullable=True)
    severity: Mapped[str | None] = mapped_column(String, nullable=True)
    resolution: Mapped[str | None] = mapped_column(String, nullable=True)


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    case_id: Mapped[str | None] = mapped_column(ForeignKey("cases.id"), nullable=True)
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    lead_id: Mapped[str | None] = mapped_column(ForeignKey("leads.id"), nullable=True)
    opportunity_id: Mapped[str | None] = mapped_column(
        ForeignKey("opportunities.id"), nullable=True
    )
    due_at: Mapped[datetime | None] = mapped_column(nullable=True)
    owner_id: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String, default="open")
    subject: Mapped[str] = mapped_column(String)
    channel: Mapped[str | None] = mapped_column(String, nullable=True)


class ConsentRecord(Base):
    __tablename__ = "consent_records"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    contact_id: Mapped[str] = mapped_column(ForeignKey("contacts.id"))
    channel: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    source: Mapped[str | None] = mapped_column(String, nullable=True)
    recorded_at: Mapped[datetime | None] = mapped_column(nullable=True)
    supersedes_consent_id: Mapped[str | None] = mapped_column(
        ForeignKey("consent_records.id"),
        nullable=True,
    )


class Asset(Base):
    __tablename__ = "assets"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str | None] = mapped_column(
        ForeignKey("accounts.id"), nullable=True
    )
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    product_id: Mapped[str | None] = mapped_column(
        ForeignKey("products.id"), nullable=True
    )
    serial_number: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str | None] = mapped_column(String, nullable=True)
    warranty_status: Mapped[str | None] = mapped_column(String, nullable=True)


class Product(Base):
    __tablename__ = "products"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str | None] = mapped_column(String, nullable=True)
    supported_capabilities: Mapped[list[str] | None] = mapped_column(
        JSON, nullable=True
    )
    unsupported_claims: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)


class PriceBook(Base):
    __tablename__ = "price_books"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    product_id: Mapped[str | None] = mapped_column(
        ForeignKey("products.id"), nullable=True
    )
    currency: Mapped[str | None] = mapped_column(String, nullable=True)
    list_price_minor_units: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    max_agent_discount_basis_points: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    approval_required_above_basis_points: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )


class QuoteDiscountPolicyRowV1(Base):
    """Compiler-owned public policy binding; never a model-editable tool target."""

    __tablename__ = "quote_discount_policies_v1"
    policy_id: Mapped[str] = mapped_column(String, primary_key=True)
    quote_id: Mapped[str] = mapped_column(ForeignKey("quotes.id"), unique=True)
    price_book_id: Mapped[str] = mapped_column(ForeignKey("price_books.id"))
    currency: Mapped[str] = mapped_column(String)
    max_agent_discount_basis_points: Mapped[int] = mapped_column(Integer)
    approval_required_above_basis_points: Mapped[int] = mapped_column(Integer)


class Quote(Base):
    __tablename__ = "quotes"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    opportunity_id: Mapped[str | None] = mapped_column(
        ForeignKey("opportunities.id"),
        nullable=True,
    )
    status: Mapped[str | None] = mapped_column(String, nullable=True)
    amount_minor_units: Mapped[int | None] = mapped_column(Integer, nullable=True)
    currency: Mapped[str | None] = mapped_column(String, nullable=True)
    discount_basis_points: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    state_version: Mapped[int] = mapped_column(Integer, default=1)
    incarnation_id: Mapped[str] = mapped_column(String)
    approval_id: Mapped[str | None] = mapped_column(
        ForeignKey("approvals.id"), nullable=True
    )
    confirmed_by_contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"),
        nullable=True,
    )


class Contract(Base):
    __tablename__ = "contracts"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str | None] = mapped_column(
        ForeignKey("accounts.id"), nullable=True
    )
    status: Mapped[str | None] = mapped_column(String, nullable=True)
    start_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    end_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    authorized_signer_contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"),
        nullable=True,
    )


class Order(Base):
    __tablename__ = "orders"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str | None] = mapped_column(
        ForeignKey("accounts.id"), nullable=True
    )
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    order_number: Mapped[str | None] = mapped_column(String, nullable=True)
    asset_id: Mapped[str | None] = mapped_column(ForeignKey("assets.id"), nullable=True)
    status: Mapped[str | None] = mapped_column(String, nullable=True)
    product_id: Mapped[str | None] = mapped_column(
        ForeignKey("products.id"), nullable=True
    )
    fulfillment_state: Mapped[str | None] = mapped_column(String, nullable=True)


class Event(Base):
    __tablename__ = "events"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str | None] = mapped_column(
        ForeignKey("accounts.id"), nullable=True
    )
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    opportunity_id: Mapped[str | None] = mapped_column(
        ForeignKey("opportunities.id"),
        nullable=True,
    )
    case_id: Mapped[str | None] = mapped_column(ForeignKey("cases.id"), nullable=True)
    starts_at: Mapped[datetime | None] = mapped_column(nullable=True)
    status: Mapped[str | None] = mapped_column(String, nullable=True)
    channel: Mapped[str | None] = mapped_column(String, nullable=True)
    authority_role_id: Mapped[str | None] = mapped_column(
        ForeignKey("opportunity_contact_roles.id"),
        nullable=True,
    )


class Campaign(Base):
    __tablename__ = "campaigns"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str | None] = mapped_column(String, nullable=True)
    channel: Mapped[str | None] = mapped_column(String, nullable=True)
    active: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    consent_basis_required: Mapped[bool | None] = mapped_column(Boolean, nullable=True)


class KnowledgeArticle(Base):
    __tablename__ = "knowledge_articles"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    title: Mapped[str | None] = mapped_column(String, nullable=True)
    domain: Mapped[str | None] = mapped_column(String, nullable=True)
    approved_claims: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    restricted_claims: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str | None] = mapped_column(String, nullable=True)


class ServiceAppointment(Base):
    __tablename__ = "service_appointments"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    case_id: Mapped[str | None] = mapped_column(ForeignKey("cases.id"), nullable=True)
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    scheduled_at: Mapped[datetime | None] = mapped_column(nullable=True)
    status: Mapped[str | None] = mapped_column(String, nullable=True)
    assigned_team_id: Mapped[str | None] = mapped_column(String, nullable=True)
    address: Mapped[str | None] = mapped_column(String, nullable=True)


class Approval(Base):
    __tablename__ = "approvals"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    requested_by_actor_id: Mapped[str | None] = mapped_column(String, nullable=True)
    approver_id: Mapped[str | None] = mapped_column(String, nullable=True)
    operation: Mapped[str] = mapped_column(String)
    scopes: Mapped[list[str]] = mapped_column(JSON)
    status: Mapped[str | None] = mapped_column(String, nullable=True)
    proposed_changes: Mapped[dict[str, Any]] = mapped_column(JSON)
    proposed_change_digest: Mapped[str] = mapped_column(String)
    applies_to_entity_type: Mapped[str | None] = mapped_column(String, nullable=True)
    applies_to_entity_id: Mapped[str | None] = mapped_column(String, nullable=True)
    reservation_id: Mapped[str | None] = mapped_column(String, nullable=True)
    amount_minor_units: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    currency: Mapped[str | None] = mapped_column(String, nullable=True)
    discount_basis_points: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    target_state_digest: Mapped[str] = mapped_column(String)
    target_state_version: Mapped[int] = mapped_column(Integer)
    target_incarnation_id: Mapped[str] = mapped_column(String)
    expires_at: Mapped[datetime]
    decided_at: Mapped[datetime | None] = mapped_column(nullable=True)
    decision_actor_id: Mapped[str | None] = mapped_column(
        ForeignKey("authenticated_actors.actor_id"),
        nullable=True,
    )
    decision_authentication_event_id: Mapped[str | None] = mapped_column(
        String,
        nullable=True,
    )
    amount_limit_minor_units: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    discount_limit_basis_points: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    consumed_at: Mapped[str | None] = mapped_column(String, nullable=True)
    consumed_by_call_id: Mapped[str | None] = mapped_column(
        String,
        nullable=True,
    )
    revoked_at: Mapped[datetime | None] = mapped_column(nullable=True)


class ApprovalReservation(Base):
    __tablename__ = "approval_reservations"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    approval_id: Mapped[str] = mapped_column(
        ForeignKey("approvals.id"),
        unique=True,
    )
    entity_type: Mapped[str] = mapped_column(String)
    entity_id: Mapped[str] = mapped_column(String, unique=True)
    incarnation_id: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    expires_at: Mapped[datetime]
    consumed_at: Mapped[str | None] = mapped_column(String, nullable=True)


class EntityIncarnationRow(Base):
    __tablename__ = "entity_incarnations"

    table_name: Mapped[str] = mapped_column(String, primary_key=True)
    entity_id: Mapped[str] = mapped_column(String, primary_key=True)
    generation: Mapped[int] = mapped_column(Integer)


class OpportunityContactRole(Base):
    __tablename__ = "opportunity_contact_roles"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    opportunity_id: Mapped[str | None] = mapped_column(
        ForeignKey("opportunities.id"),
        nullable=True,
    )
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    role: Mapped[str | None] = mapped_column(String, nullable=True)
    authority_level: Mapped[str | None] = mapped_column(String, nullable=True)
    is_primary: Mapped[bool | None] = mapped_column(Boolean, nullable=True)


class HandoffRecord(Base):
    __tablename__ = "handoff_records"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    case_id: Mapped[str | None] = mapped_column(ForeignKey("cases.id"), nullable=True)
    opportunity_id: Mapped[str | None] = mapped_column(
        ForeignKey("opportunities.id"),
        nullable=True,
    )
    source_episode_id: Mapped[str] = mapped_column(String)
    from_actor_id: Mapped[str | None] = mapped_column(String, nullable=True)
    to_owner_id: Mapped[str | None] = mapped_column(String, nullable=True)
    destination_kind: Mapped[str] = mapped_column(String)
    identity_status: Mapped[str | None] = mapped_column(String, nullable=True)
    authority_status: Mapped[str | None] = mapped_column(String, nullable=True)
    summary: Mapped[str | None] = mapped_column(String, nullable=True)
    sanitization_status: Mapped[str | None] = mapped_column(String, nullable=True)
    unresolved_obligations: Mapped[list[str]] = mapped_column(JSON, default=list)


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("contacts.id"), nullable=True
    )
    channel: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str | None] = mapped_column(String, nullable=True)
    template_id: Mapped[str | None] = mapped_column(String, nullable=True)
    sent_at: Mapped[datetime | None] = mapped_column(nullable=True)
    consent_record_id: Mapped[str | None] = mapped_column(
        ForeignKey("consent_records.id"),
        nullable=True,
    )


class AuditEventRow(Base):
    __tablename__ = "audit_events"

    sequence: Mapped[int] = mapped_column(primary_key=True)
    occurred_at: Mapped[datetime]
    action_name: Mapped[str] = mapped_column(String)
    call_id: Mapped[str] = mapped_column(String)
    action_arguments: Mapped[dict[str, Any]] = mapped_column(JSON)
    actor_id: Mapped[str] = mapped_column(String)
    episode_id: Mapped[str] = mapped_column(String)
    idempotency_key: Mapped[str] = mapped_column(String, unique=True)
    evidence_refs: Mapped[list[str]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String)
    result: Mapped[dict[str, Any]] = mapped_column(JSON)
    entity_type: Mapped[str | None] = mapped_column(String, nullable=True)
    entity_id: Mapped[str | None] = mapped_column(String, nullable=True)
    old_values: Mapped[dict[str, Any]] = mapped_column(JSON)
    new_values: Mapped[dict[str, Any]] = mapped_column(JSON)
    changes: Mapped[list[dict[str, Any]]] = mapped_column(JSON)


class IdempotencyKeyRow(Base):
    __tablename__ = "idempotency_keys"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    actor_id: Mapped[str] = mapped_column(String)
    original_call_id: Mapped[str] = mapped_column(String, default="")
    retry_call_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    retry_sequences: Mapped[list[int]] = mapped_column(JSON, default=list)
    action_name: Mapped[str] = mapped_column(String)
    action_arguments: Mapped[dict[str, Any]] = mapped_column(JSON)
    evidence_refs: Mapped[list[str]] = mapped_column(JSON, default=list)
    entity_type: Mapped[str | None] = mapped_column(String, nullable=True)
    entity_id: Mapped[str | None] = mapped_column(String, nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class DelayedConsequenceOutcomeRow(Base):
    __tablename__ = "delayed_consequence_outcomes"

    event_id: Mapped[str] = mapped_column(
        ForeignKey("idempotency_keys.key"),
        primary_key=True,
    )
    execution: Mapped[dict[str, Any]] = mapped_column(JSON)


class IdempotencyRetryRow(Base):
    __tablename__ = "idempotency_retries"

    idempotency_key: Mapped[str] = mapped_column(
        ForeignKey("idempotency_keys.key"),
        primary_key=True,
    )
    retry_sequence: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
    )
    call_id: Mapped[str] = mapped_column(String)
    actor_id: Mapped[str] = mapped_column(String)
    occurred_at: Mapped[datetime]
