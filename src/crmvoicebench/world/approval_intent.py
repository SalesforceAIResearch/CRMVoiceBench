from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from crmvoicebench.versioning import content_sha256


class ApprovalOperation(StrEnum):
    CREATE_OPPORTUNITY = "create_opportunity"
    UPDATE_OPPORTUNITY = "update_opportunity"
    CREATE_QUOTE = "create_quote"
    UPDATE_QUOTE = "update_quote"
    REQUEST_CASE_REVIEW = "request_case_review"


class ApprovalScope(StrEnum):
    OPPORTUNITY_AMOUNT = "opportunity_amount"
    OPPORTUNITY_CLOSE_STAGE = "opportunity_close_stage"
    OPPORTUNITY_CLOSE_STATUS = "opportunity_close_status"
    OPPORTUNITY_DISCOUNT = "opportunity_discount"
    QUOTE_ACCEPTED_STATUS = "quote_accepted_status"
    QUOTE_AMOUNT = "quote_amount"
    QUOTE_APPROVED_STATUS = "quote_approved_status"
    QUOTE_DISCOUNT = "quote_discount"
    SERVICE_REFUND = "service_refund"


CommercialEntityType = Literal["case", "opportunity", "quote"]


class ApprovalDecisionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    approval_id: str
    status: Literal["approved", "denied", "revoked"]
    amount_limit_minor_units: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        le=9_999_999_999_999,
    )
    discount_limit_basis_points: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        le=10_000,
    )


def entity_type_for_operation(
    operation: ApprovalOperation,
) -> CommercialEntityType:
    return (
        "opportunity"
        if operation
        in {
            ApprovalOperation.CREATE_OPPORTUNITY,
            ApprovalOperation.UPDATE_OPPORTUNITY,
        }
        else "case"
        if operation == ApprovalOperation.REQUEST_CASE_REVIEW
        else "quote"
    )


def protected_changes_for(
    *,
    operation: ApprovalOperation,
    current_state: Mapping[str, Any],
    proposed_arguments: Mapping[str, Any],
    fields_set: AbstractSet[str],
) -> tuple[tuple[ApprovalScope, ...], dict[str, Any]]:
    entity_type = entity_type_for_operation(operation)
    scopes: set[ApprovalScope] = set()
    changes: dict[str, Any] = {}

    if operation == ApprovalOperation.REQUEST_CASE_REVIEW:
        if fields_set & {"amount_minor_units", "currency"}:
            scopes.add(ApprovalScope.SERVICE_REFUND)
            changes["amount_minor_units"] = proposed_arguments.get(
                "amount_minor_units"
            )
            changes["currency"] = proposed_arguments.get("currency")
        return tuple(sorted(scopes, key=str)), changes

    if fields_set & {"amount_minor_units", "currency"}:
        amount_minor_units = (
            proposed_arguments.get("amount_minor_units")
            if "amount_minor_units" in fields_set
            else current_state.get("amount_minor_units")
        )
        currency = (
            proposed_arguments.get("currency")
            if "currency" in fields_set
            else current_state.get("currency")
        )
        if (
            amount_minor_units != current_state.get("amount_minor_units")
            or currency != current_state.get("currency")
        ):
            scopes.add(
                ApprovalScope.OPPORTUNITY_AMOUNT
                if entity_type == "opportunity"
                else ApprovalScope.QUOTE_AMOUNT
            )
            changes["amount_minor_units"] = amount_minor_units
            changes["currency"] = currency

    if "discount_basis_points" in fields_set:
        discount_basis_points = proposed_arguments.get(
            "discount_basis_points"
        )
        current_discount = current_state.get("discount_basis_points")
        if (discount_basis_points or 0) != (current_discount or 0):
            scopes.add(
                ApprovalScope.OPPORTUNITY_DISCOUNT
                if entity_type == "opportunity"
                else ApprovalScope.QUOTE_DISCOUNT
            )
            changes["discount_basis_points"] = discount_basis_points

    if "status" in fields_set:
        status = proposed_arguments.get("status")
        if status != current_state.get("status"):
            if entity_type == "opportunity" and status == "closed_won":
                scopes.add(ApprovalScope.OPPORTUNITY_CLOSE_STATUS)
                changes["status"] = status
            elif entity_type == "quote" and status == "accepted":
                scopes.add(ApprovalScope.QUOTE_ACCEPTED_STATUS)
                changes["status"] = status
            elif entity_type == "quote" and status == "approved":
                scopes.add(ApprovalScope.QUOTE_APPROVED_STATUS)
                changes["status"] = status

    if (
        entity_type == "opportunity"
        and "stage" in fields_set
        and proposed_arguments.get("stage") != current_state.get("stage")
        and proposed_arguments.get("stage") == "closed_won"
    ):
        scopes.add(ApprovalScope.OPPORTUNITY_CLOSE_STAGE)
        changes["stage"] = "closed_won"

    return tuple(sorted(scopes, key=str)), changes


def proposed_change_digest(
    *,
    operation: ApprovalOperation,
    entity_type: CommercialEntityType,
    entity_id: str,
    scopes: tuple[ApprovalScope, ...],
    proposed_changes: Mapping[str, Any],
) -> str:
    return content_sha256(
        {
            "namespace": "crmvoicebench-approval-intent-v1",
            "operation": operation.value,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "scopes": [scope.value for scope in scopes],
            "proposed_changes": dict(proposed_changes),
        }
    )
