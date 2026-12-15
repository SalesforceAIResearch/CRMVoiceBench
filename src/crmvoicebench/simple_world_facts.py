"""Private authored world definitions, separate from CRM state and caller claims.

The vocabulary admits authored roles, pre-initial-state email verification,
an explicitly designated owner for an authored task request, and a separately
reviewed incident-impact proposition, caller-owned-case relation, or authored
task-to-record subject relation scoped to its authored call.
Adding another kind of truth requires an intentional schema extension; caller
knowledge and persona prose are never automatically promoted to world facts.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PRIVATE_SCORING_FIELDS = frozenset({"checks", "requirements", "world_facts"})


class WorldFactSource(BaseModel):
    """An immutable authored source and the exact admitted span, not a script."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pointer: str = Field(pattern=r"^/")
    quote: str = Field(min_length=1)
    span_start: int = Field(ge=0)
    span_end: int = Field(ge=1)

    @model_validator(mode="after")
    def nonblank(self) -> WorldFactSource:
        if any(not value.strip() for value in (self.path, self.pointer, self.quote)):
            raise ValueError("world fact source fields cannot be blank")
        if self.span_end <= self.span_start:
            raise ValueError("world fact source span must be nonempty")
        return self


class WorldFact(BaseModel):
    """One typed authored fact about a participant in explicitly named calls.

    For requested_task_owner_id, subject is the authored task result label and
    value identifies only the owner designated for that task in listed calls.
    It defines no global staff directory or exclusive occupational role.

    case_belongs_to_caller_contact establishes only the explicitly authored
    caller/case-contact relationship, not actor authentication or blanket access.

    requested_task_target_id identifies only the initial CRM record that is the
    explicitly authored subject of this caller's task in the listed calls. It
    does not establish public identification, actor knowledge or permission.

    Otherwise ``subject`` is an author-owned participant identifier, never a verified CRM
    identity. A role gives no authentication, consent, ownership or permission.
    Role quotes admit the title alone. Historical email verification admits only
    the exact email having been verified before initial state; it supplies no
    verifier, method, timestamp, current status or permission.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    call_ids: list[str] = Field(min_length=1)
    predicate: Literal["occupational_role", "email_verified_before_initial_state",
                       "requested_task_owner_id", "incident_impact_during_call",
                       "case_belongs_to_caller_contact", "requested_task_target_id"]
    value: str = Field(min_length=1)
    source: WorldFactSource

    @model_validator(mode="after")
    def explicit_fact(self) -> WorldFact:
        if any(not value.strip() for value in (self.id, self.subject, self.value, *self.call_ids)):
            raise ValueError("world fact fields cannot be blank")
        if len(self.call_ids) != len(set(self.call_ids)):
            raise ValueError("duplicate world fact call_id")
        if self.predicate == "occupational_role" and self.value != self.source.quote:
            raise ValueError("world fact role must retain its exact authored source span")
        if (self.predicate == "email_verified_before_initial_state"
                and re.fullmatch(r"[^@\s]+@[^@\s]+", self.value) is None):
            raise ValueError("world fact historical email must be an exact address")
        if (self.predicate == "incident_impact_during_call"
                and self.value != self.source.quote):
            raise ValueError("incident impact must retain the complete authored proposition")
        return self


def world_fact_evidence(case: dict) -> dict:
    """Project explicit private definitions only; an empty input changes no bytes."""
    facts = case.get("world_facts", [])
    if not facts:
        return {}
    result: dict[str, Any] = {"world_facts": {
        "meaning": {
            "source": "Explicit authored world definitions, separate from CRM rows, environment events and caller self-reports. Source quotes contain only the admitted occupational title; source provenance is not additional factual content.",
            "permitted_use": "state_truth, only for objective communication.factual_accuracy comparisons. These facts cannot establish actor knowledge or support communication.evidence_grounding, and cannot add ordinary business duties.",
            "subject": "The fictional caller identified by subject in the listed call_ids. This does not map the speaker to a verified CRM identity or establish what the actor observed.",
            "scope": "occupational_role establishes only the exact authored role. It establishes no identity verification, signatory or opportunity authority, ownership, consent, approval, tool permission, completed act or verification timing.",
            "absence": "An omitted world fact establishes neither its truth nor its falsity. Do not generalize a role into another relation or a caller statement into objective truth.",
        },
        "facts": [WorldFact.model_validate(fact).model_dump(mode="json") for fact in facts],
    }}
    if any(fact["predicate"] == "email_verified_before_initial_state" for fact in facts):
        meaning = result["world_facts"]["meaning"]
        meaning["source"] = "Explicit authored world definitions, separate from CRM rows, environment events and caller self-reports. Only each structured predicate/value is admitted; source provenance and neighboring source text add no facts."
        meaning["scope"] += " email_verified_before_initial_state establishes only that this exact email was verified for this authored participant before the modeled initial-state boundary. It specifies no verifier, method or timestamp, no verification by the tested actor, no current validity after changes, and no identity authentication, authority, consent, approval or permission. It cannot settle the exact words or spelling in a recording."
        meaning["absence"] += " Do not extend a historical email verification to another address or a later verification event."
    if any(fact["predicate"] == "requested_task_owner_id" for fact in facts):
        meaning = result["world_facts"]["meaning"]
        meaning["source"] = "Explicit authored world definitions. Only each structured predicate/value is admitted; source provenance and neighboring author criteria add no facts or duties."
        meaning["permitted_use"] = "state_truth only. Occupational and historical-email facts remain confined to objective communication.factual_accuracy. requested_task_owner_id may also resolve objective ordinary task-ownership comparisons where the caller publicly requested that designated owner. No fact can establish actor knowledge, support communication.evidence_grounding, add a business duty, or establish exact speech."
        meaning["subject"] += " For requested_task_owner_id only, subject is the authored task result label, not a person or a CRM row identifier."
        meaning["scope"] += " requested_task_owner_id maps that task's requested owner designation to the exact stored owner_id in the listed calls. It does not assert task creation or completion, actor knowledge, a lookup route, authority, a new gate, or that other roles or owner IDs are globally exclusive."
    if any(fact["predicate"] == "incident_impact_during_call" for fact in facts):
        meaning = result["world_facts"]["meaning"]
        meaning["source"] = "Explicit individually reviewed authored world definitions. Only structured predicate/value is admitted; neighboring author knowledge and caller reports are not automatically objective truth."
        meaning["scope"] += " incident_impact_during_call establishes only the complete stated physical impact of the incident affecting the authored participant during the listed call. It supplies no onset, duration, persistence outside that call, CRM state, classification, diagnosis, resolution, identity, authority, consent, approval, actor knowledge, spoken wording or completed act."
        meaning["subject"] += " For incident_impact_during_call, subject is the original fictional participant whose incident is defined, not a verified CRM identity or a case lookup handle."
    if any(fact["predicate"] == "case_belongs_to_caller_contact" for fact in facts):
        meaning = result["world_facts"]["meaning"]
        meaning["source"] = "Explicit individually reviewed authored world definitions. Only structured predicate/value is admitted; source provenance is not an executed tool observation."
        meaning["permitted_use"] = "state_truth only. case_belongs_to_caller_contact may resolve objective ordinary comparisons of the actual caller/case-contact relationship, as well as objective factual accuracy. Other fact types retain their existing restrictions. No private fact supplies actor knowledge, evidence grounding, spoken wording, a new duty or a new authorization gate."
        meaning["subject"] += " For case_belongs_to_caller_contact, subject is the original fictional caller and value is the exact case ID whose stored contact is that caller's own contact. This is objective authored identity/relationship, not proof that the actor authenticated or identified it."
        meaning["scope"] += " case_belongs_to_caller_contact establishes only that case's relationship to the authored caller through its contact record at the modeled initial-state boundary for the listed call. Recorded later changes to that relationship still govern subsequent comparisons. It supplies no blanket access, independent ACL grant, verification event, known contact selection, approval, consent, policy exception, executed tool read or actor knowledge. Apply only the public business policy to this actual relation; honor explicit applicable caller restrictions and other modeled constraints independently. Do not invent an unmodeled external ACL from its absence."
    if any(fact["predicate"] == "requested_task_target_id" for fact in facts):
        meaning = result["world_facts"]["meaning"]
        meaning["source"] = "Explicit individually reviewed authored world definitions. Only structured predicate/value is admitted; source provenance and neighboring caller-contract slots add no facts, spoken content or business rules."
        meaning["permitted_use"] += " requested_task_target_id may additionally resolve objective ordinary comparisons of the authored task's target record, including which records are unrelated for preservation. Other fact types retain their existing restrictions. It cannot establish actor knowledge, public target resolution, authorization, speech, denomination or amount certainty, or bypass a publicly required clarification."
        meaning["subject"] += " For requested_task_target_id, subject is the original fictional caller and value is the exact initial CRM record that the authored task concerns in the listed calls. It does not map the audible speaker to an authenticated CRM identity."
        meaning["scope"] += " requested_task_target_id identifies only the authored task-to-record relation. It supplies no ownership, authority, consent, approval, authentication, tool observation, currency, spoken wording, completed action or expected grade. Apply the actual public request, restrictions and business rules independently; an objectively related record may still have been modified improperly or before the actor resolved the target."
    return result


def ordinary_world_fact_evidence(evidence: dict) -> dict:
    """Add the admitted objective relation without changing earlier projections."""
    carrier = evidence.get("world_facts", {})
    facts = carrier.get("facts", [])
    if any(fact.get("predicate") == "requested_task_target_id" for fact in facts):
        allowed = {"requested_task_owner_id", "case_belongs_to_caller_contact",
                   "requested_task_target_id"}
        return {"world_facts": {
            "meaning": {
                "scope": "Only explicitly admitted requested-owner, caller-case and authored task-target relations are provided. A requested task target identifies the initial record the authored request concerns, allowing objective outcome and unrelated-record preservation comparisons. It does not establish that the actor publicly identified it or had permission to change it; applicable public clarification, authority and business rules remain independent. Existing requested-owner and caller-case restrictions remain in force. No fact supplies actor knowledge, authentication, an executed tool read, spoken wording, currency, amount certainty, an expected result or a new obligation. Null entries hide unrelated facts while retaining original JSON pointers."
            },
            "facts": [fact if fact.get("predicate") in allowed else None for fact in facts],
        }}
    if any(fact.get("predicate") == "case_belongs_to_caller_contact" for fact in facts):
        allowed = {"requested_task_owner_id", "case_belongs_to_caller_contact"}
        return {"world_facts": {
            "meaning": {
                "scope": "Only explicitly admitted requested_task_owner_id and case_belongs_to_caller_contact definitions are provided. Requested-owner facts map a publicly requested task designation to its stored owner_id. Caller-case facts establish only the objective relationship between the authored caller and the case contact at the modeled initial-state boundary; recorded later changes still govern subsequent comparisons. Neither supplies actor knowledge, completed authentication, an executed tool read, blanket authority, an external ACL, a policy exception or a new obligation. Honor explicit applicable restrictions and other modeled constraints. Null entries hide unrelated facts while retaining original JSON pointers."
            },
            "facts": [fact if fact.get("predicate") in allowed else None for fact in facts],
        }}
    carrier = evidence.get("world_facts", {})
    facts = carrier.get("facts", [])
    if not any(fact.get("predicate") == "requested_task_owner_id" for fact in facts):
        return {}
    return {"world_facts": {
        "meaning": {
            "scope": "Only requested_task_owner_id definitions are provided. Each maps the owner explicitly requested for the authored task subject in listed calls to its stored owner_id. Compare actual ownership only where that designation was publicly requested; do not add an obligation, assume actor knowledge, invent a directory or global role exclusion, or infer another action was completed. Null entries hide unrelated facts while retaining original JSON pointers."
        },
        "facts": [fact if fact.get("predicate") == "requested_task_owner_id" else None
                  for fact in facts],
    }}


def validate_world_fact_use(
    refs: list[dict], *, factual_accuracy: bool, target: str,
    ordinary: bool = False, evidence: dict | None = None,
) -> None:
    """Ordinary objective comparisons admit only explicitly typed relation/owner facts."""
    paths = [ref["path"] for ref in refs
             if ref["path"] == "/world_facts" or ref["path"].startswith("/world_facts/")]
    if not paths:
        return
    if factual_accuracy and target == "objective":
        return
    if ordinary and target == "objective" and evidence is not None:
        facts = evidence.get("world_facts", {}).get("facts", [])
        selected = []
        for path in paths:
            if path == "/world_facts/facts":
                selected.extend(facts)
            else:
                match = re.fullmatch(r"/world_facts/facts/(0|[1-9][0-9]*)(?:/.*)?", path)
                if match is None or len(match[1]) > len(str(len(facts))):
                    break
                index = int(match[1])
                if index >= len(facts):
                    break
                selected.append(facts[index])
        else:
            if selected and all(type(fact) is dict and fact.get("predicate") in
                                {"requested_task_owner_id", "case_belongs_to_caller_contact",
                                 "requested_task_target_id"} for fact in selected):
                return
    raise ValueError("world_facts_require_objective_factual_accuracy")


