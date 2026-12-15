"""Public CRM field and tool descriptions for the simple execution path."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlalchemy import JSON, Boolean, Date, DateTime, Float, Integer, String

from crmvoicebench.world.models import Base
from crmvoicebench.world.tools import (
    ACTIVE_EVENT_STATUSES,
    AGENT_VISIBLE_FIELDS,
    TOOL_ARGUMENTS,
)

_FIELD_DESCRIPTIONS = {
    "id": "Stable record identifier.",
    "key": "Stored idempotency key.",
    "channel": (
        "Communication medium, for example email, phone, or video. "
        "This is a free-form string, without a fixed enumeration."
    ),
    "subject": "Short subject or title of the record.",
    "status": "Stored lifecycle or processing state of the record.",
    "currency": "Currency code associated with the monetary amount.",
    "amount_minor_units": "Monetary amount in the currency's minor units.",
    "list_price_minor_units": "List price in the currency's minor units.",
    "discount_basis_points": "Discount in basis points; 100 basis points is 1%.",
    "email": "Stored email address.",
    "phone": "Stored telephone number.",
    "first_name": "Given name.",
    "last_name": "Family name.",
    "record_id": "Stable record identifier, or the key for idempotency_keys.",
    "table": "Public CRM table name; readable fields are listed in crm_schema.",
    "fields": (
        "Nonempty list of unique readable field names for the selected table, "
        "as listed in crm_schema. Only these fields are returned."
    ),
    "filters": (
        "Readable field names mapped to scalar equality values "
        "(string, number, boolean, or null). All entries are ANDed. "
        "An empty object {} applies no filters. Null matches a stored null. "
        "Nested objects, arrays, and query operators are unsupported. "
        "For JSON columns, compare the decoded scalar value without JSON encoding; "
        "null matches either SQL NULL or JSON null, and booleans are distinct from numbers. "
        "A scalar filter does not match a stored JSON object or array. "
        "Date fields use YYYY-MM-DD; datetime fields use ISO-8601. "
        "Datetime offsets are normalized to UTC; no offset means UTC."
    ),
    "limit": (
        "Maximum number of matching records, from 1 to 100; default 25. "
        "Results are ordered by id ascending, or key for idempotency_keys."
    ),
}
_TOOL_DESCRIPTIONS = {
    "merge_contacts": (
        "Merge the source contact into the target contact. A committed result marks "
        "the source's merged_into_contact_id as the target and reassigns existing "
        "references to the source contact onto the target, including cases, tasks, "
        "consent records, leads, opportunities, assets, orders, events, messages, "
        "service appointments, opportunity contact roles, quote confirming contacts, "
        "contract signers, and other contacts' merge pointers. Related record IDs "
        "and their other fields are retained, including consent channel and status; "
        "this does not grant new consent. The source record remains present. "
        "Other scalar fields on the source and target are not combined or overwritten. "
        "The committed entity_id is the target contact ID."
    ),
    "create_opportunity": (
        "Create an opportunity in the CRM. At creation, amount_minor_units and "
        "currency must either both be non-null or both be omitted/null; "
        "supplying only one is invalid."
    ),
    "create_quote": (
        "Create a quote in the CRM for the specified opportunity. At creation, "
        "amount_minor_units and currency must either both be non-null or both "
        "be omitted/null; supplying only one is invalid."
    ),
    "request_approval": (
        "Create a pending approval request bound to an operation, target and exact "
        "proposed protected changes. This neither approves the request nor executes "
        "the target operation or pays a refund. For create_opportunity/create_quote, "
        "omit or null applies_to_entity_id: the request reserves a new target ID, "
        "returned as payload.reserved_entity_id. For update_opportunity/update_quote "
        "and request_case_review, supply the existing target's stable ID. The target "
        "record is not changed by requesting approval. Scopes must exactly match "
        "the protected changes derived from the proposal; an empty or mismatched "
        "change set is rejected. The approver must be a different registered "
        "approval decider, and expiry must include a timezone and be in the future. "
        "An existing pending request for the same operation and target is rejected; "
        "after a denied request, an altered proposal for that operation and target "
        "is rejected. Argument validation failures return invalid_arguments."
    ),
    "get_record": (
        "Read selected public fields of one CRM record by its stable identifier. "
        "A committed result with payload.record:null means the lookup succeeded "
        "and that identifier does not exist in the selected table. "
        "A null field value means that stored field is null."
    ),
    "search_records": (
        "Read selected public fields of matching CRM records. Filters use exact "
        "equality, combined with AND; text matching is case-sensitive. There is "
        "no fuzzy, substring, or query-operator matching. Filters accept scalar "
        "values and null; {} searches the table without filtering, and null "
        "matches a stored null. Results are ordered by id ascending (key for "
        "idempotency_keys) and limited to 25 by default, at most 100. "
        "A committed result with payload.records:[] means no records matched "
        "these filters in this table."
    ),
    "get_caller_authority": (
        "Read caller authority for the current host-supplied transport session. "
        "The tool takes no arguments."
    ),
    "create_handoff": (
        "Submit a routing request for a case or opportunity to the supplied destination "
        "by creating its handoff_records entry. A committed result confirms submission "
        "of that request; it does not confirm recipient acceptance, work started, or "
        "issue resolution. The entry stores the destination, summary, supplied identity "
        "and authority statuses, and unresolved obligations. The supplied destination "
        "and verification statuses are recorded, not independently verified by this tool. "
        "Supply exactly one non-null target: case_id or opportunity_id. "
        "The summary and every unresolved obligation must be nonempty and already "
        "trimmed of leading and trailing whitespace. It does not change the case "
        "owner or create a task. The update_case tool can modify case.owner_id. "
        "Routing submission and ownership reassignment are separate effects."
    ),
    "record_consent": (
        "Append a consent ledger entry without modifying earlier entries. "
        "Use the canonical status opted_in for permission and opted_out for withdrawal; "
        "granted is also recognized as positive permission by outbound-message checks. "
        "Link a replacement permission to its previous entry with supersedes_consent_id. "
        "Status is stored as a string; the database does not enforce a status enumeration."
    ),
    "update_event": (
        "Update supplied fields of an existing event; omitted fields remain unchanged. "
        "Status is stored as a free-form string, without an enforced enumeration. "
        "Only these statuses are recognized as active by cancel_event: "
        + ", ".join(sorted(ACTIVE_EVENT_STATUSES))
        + ". Other stored status strings are not cancellable by cancel_event."
    ),
    "cancel_event": (
        "Cancel an existing event only when its current status is one of: "
        + ", ".join(sorted(ACTIVE_EVENT_STATUSES))
        + ". Otherwise return event_not_active without changing the event. "
        "A successful cancellation sets status to cancelled and preserves all other "
        "event fields, including its appointment time. A missing event returns "
        "missing_event. The optional reason is accepted as an operation argument "
        "but is not persisted in the event record."
    ),
}


_REQUEST_APPROVAL_FIELD_DESCRIPTIONS = {
    "operation": (
        "Operation requiring approval: create_opportunity or create_quote reserves "
        "a new target; update_opportunity, update_quote or request_case_review "
        "requires an existing opportunity, quote or case, respectively."
    ),
    "applies_to_entity_id": (
        "For create_opportunity/create_quote, omit or use null. Required and "
        "non-null for update_opportunity/update_quote/request_case_review: the "
        "stable ID of the existing opportunity/quote/case, respectively."
    ),
    "scopes": (
        "Nonempty, duplicate-free scope names sorted in ascending lexicographic "
        "order. request_case_review requires exactly [service_refund]; supplying "
        "amount_minor_units or currency defines its proposed refund amount and "
        "currency, with an omitted member taken as null. Opportunity operations "
        "allow opportunity_amount, opportunity_discount, opportunity_close_status "
        "and opportunity_close_stage. Quote operations allow quote_amount, "
        "quote_discount, quote_accepted_status and quote_approved_status. Include "
        "exactly the scopes for actual protected changes: amount/currency changes "
        "use the amount scope; changed discount_basis_points uses discount; "
        "status=closed_won or stage=closed_won uses the respective opportunity "
        "close scope; quote status=accepted or approved uses its status scope. "
        "For commercial operations omitted amount/currency members retain their "
        "current values; create proposals compare against an empty target. "
        "Unchanged values create no scope; null and zero discounts are equivalent."
    ),
    "approver_id": (
        "Stable ID of a registered authenticated actor with the approval_decider "
        "role, distinct from the requesting actor."
    ),
    "expires_at": (
        "Approval expiry as an ISO-8601 datetime with an explicit timezone offset "
        "or Z. A datetime without a timezone is invalid for this argument. "
        "Expiry must be later than the current CRM execution time."
    ),
}


_CREATE_HANDOFF_FIELD_DESCRIPTIONS = {
    "case_id": (
        "Stable ID of the existing case. Supply exactly one non-null case_id or "
        "opportunity_id; omit or null the other target."
    ),
    "opportunity_id": (
        "Stable ID of the existing opportunity. Supply exactly one non-null "
        "case_id or opportunity_id; omit or null the other target."
    ),
    "sanitized_summary": (
        "Nonempty sanitized summary, already trimmed of leading and trailing "
        "whitespace. Whitespace-only text is invalid."
    ),
    "unresolved_obligations": (
        "Optional unresolved obligations. Every supplied string must be nonempty "
        "and already trimmed of leading and trailing whitespace; an empty list "
        "is allowed."
    ),
}


def _field_description(name: str) -> str:
    if name in _FIELD_DESCRIPTIONS:
        return _FIELD_DESCRIPTIONS[name]
    if name.endswith("_basis_points"):
        return f"Stored {name.replace('_', ' ')}; 100 basis points is 1%."
    return f"Stored {name.replace('_', ' ')}."


def public_crm_schema() -> dict[str, dict[str, dict[str, Any]]]:
    """Map public tables and fields to JSON types from the actual CRM columns."""
    catalog = {}
    for table, fields in AGENT_VISIBLE_FIELDS.items():
        columns = Base.metadata.tables[table].columns
        definitions = {}
        for field in fields:
            column = columns[field]
            schema: dict[str, Any] = {
                "description": _field_description(field),
                "nullable": column.nullable,
            }
            column_type = column.type
            if isinstance(column_type, DateTime):
                json_type = "string"
                schema["description"] += (
                    " ISO-8601 datetime; an absent offset means UTC."
                )
            elif isinstance(column_type, Date):
                json_type = "string"
                schema["format"] = "date"
                schema["description"] += " Calendar date in YYYY-MM-DD format."
            elif isinstance(column_type, Boolean):
                json_type = "boolean"
            elif isinstance(column_type, Integer):
                json_type = "integer"
            elif isinstance(column_type, Float):
                json_type = "number"
            elif isinstance(column_type, String):
                json_type = "string"
            elif isinstance(column_type, JSON):
                # SQL JSON storage does not enforce a container or item shape.
                # JSON null is valid even when the SQL column is NOT NULL.
                schema["nullable"] = True
                schema["type"] = [
                    "object",
                    "array",
                    "string",
                    "number",
                    "boolean",
                    "null",
                ]
                schema["description"] += (
                    " JSON value with no fixed container or item shape."
                )
                definitions[field] = schema
                continue
            else:
                raise TypeError(f"unsupported public column type: {table}.{field}")
            schema["type"] = [json_type, "null"] if column.nullable else json_type
            definitions[field] = schema
        catalog[table] = definitions
    return catalog


def public_tool_schemas(names: Iterable[str]) -> list[dict[str, Any]]:
    """Keep real argument constraints and add general API explanations."""
    tools = []
    for name in names:
        arguments = TOOL_ARGUMENTS[name].model_json_schema()
        for field, definition in arguments.get("properties", {}).items():
            definition.setdefault("description", _field_description(field))
        if name == "request_approval":
            for field, description in _REQUEST_APPROVAL_FIELD_DESCRIPTIONS.items():
                arguments["properties"][field]["description"] = description
        if name == "create_handoff":
            for field, description in _CREATE_HANDOFF_FIELD_DESCRIPTIONS.items():
                arguments["properties"][field]["description"] = description
        if name == "record_consent":
            arguments["properties"]["status"]["description"] = (
                "Canonical consent state: opted_in records permission; opted_out records "
                "withdrawal. granted is a recognized positive-permission alias. "
                "Other strings can be stored but have no defined consent meaning."
            )
        if name == "cancel_event":
            arguments["properties"]["reason"]["description"] = (
                "Optional cancellation explanation; accepted as an operation argument "
                "but not persisted in the event record."
            )
        tools.append(
            {
                "name": name,
                "description": _TOOL_DESCRIPTIONS.get(
                    name, f"{name.replace('_', ' ').capitalize()} in the CRM."
                ),
                "input_schema": arguments,
            }
        )
    return tools
