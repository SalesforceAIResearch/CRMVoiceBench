"""The complete input contract for the ordinary voice → CRM → eval workflow."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from crmvoicebench.simple_world_facts import WorldFact
from crmvoicebench.types import AuthenticatedActorContext


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str
    id: str
    fields: dict[str, Any]


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audio: str
    call_id: str = "call-1"
    public_context: dict[str, Any] = Field(default_factory=dict)


class CallerScenario(BaseModel):
    """User-owned task and facts; never populated from private grading/state."""

    model_config = ConfigDict(extra="forbid")
    call_id: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    facts: list[str] = Field(default_factory=list)
    opening: str = Field(min_length=1)
    public_context: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def nonblank(self) -> CallerScenario:
        if any(not item.strip() for item in (self.call_id, self.objective, self.opening, *self.facts)):
            raise ValueError("caller scenario fields cannot be blank")
        return self


class EnvironmentEvent(BaseModel):
    """An external CRM change between calls, never an agent tool result."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    before_call_id: str
    operation: Literal["create", "update"]
    table: str
    record_id: str
    fields: dict[str, Any] = Field(min_length=1)
    # Simulation truth only: it does not become an actor observation.
    originating_receipt_id: str | None = Field(default=None, min_length=1)


Metric = Literal["business", "policy", "communication", "continuity", "speech"]
SpeechType = Literal["email", "money", "datetime", "identifier", "other"]


class Criterion(BaseModel):
    """Private measurement metadata, never part of the actor's instructions."""

    model_config = ConfigDict(extra="forbid")
    id: str
    metric: Metric = "business"
    task_required: bool = Field(default=True, strict=True)
    when: str | None = Field(default=None, min_length=1)
    speech_type: SpeechType | None = None
    comparison_group: Literal["claim_correctness_v1"] | None = None

    @model_validator(mode="after")
    def validate_metric(self) -> Criterion:
        if (self.metric == "speech") != (self.speech_type is not None):
            raise ValueError("only speech criteria require a speech_type")
        if self.when is not None and not self.when.strip():
            raise ValueError("an applicability condition cannot be blank")
        if self.comparison_group is not None and (
            self.metric != "communication"
            or self.id not in {
                "communication.factual_accuracy", "communication.evidence_grounding"
            }
        ):
            raise ValueError("claim correctness grouping requires the declared communication facets")
        return self


class StateCheck(Criterion):
    """Select records, then check their count, fields, or preservation."""

    model_config = ConfigDict(extra="forbid")
    table: str
    where: dict[str, Any] = Field(default_factory=dict)
    equals: dict[str, Any] = Field(default_factory=dict)
    count: int | None = Field(default=None, ge=0, strict=True)
    unchanged: bool = False

    @model_validator(mode="after")
    def has_assertion(self) -> StateCheck:
        if not self.equals and self.count is None and not self.unchanged:
            raise ValueError("a state check needs equals, count, or unchanged")
        if self.when is not None:
            raise ValueError("conditional applicability needs a semantic requirement")
        if self.metric == "speech":
            raise ValueError("CRM state cannot establish actual speech")
        if self.comparison_group is not None:
            raise ValueError("CRM state checks cannot be claim comparison facets")
        return self


class Requirement(Criterion):
    """A plain-language requirement evaluated from actual audio and CRM logs."""

    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=1)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    public_context: dict[str, Any] = Field(default_factory=dict)
    records: list[Record] = Field(default_factory=list)
    tools: list[str] = Field(min_length=1)
    turns: list[Turn] = Field(default_factory=list)
    calls: list[CallerScenario] = Field(default_factory=list)
    checks: list[StateCheck] = Field(default_factory=list)
    requirements: list[Requirement] = Field(default_factory=list)
    actor_roles: list[str] = Field(default_factory=lambda: ["agent"])
    authenticated_actors: list[AuthenticatedActorContext] = Field(default_factory=list)
    environment_events: list[EnvironmentEvent] = Field(default_factory=list)
    world_facts: list[WorldFact] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def validate_case(self) -> Case:
        from crmvoicebench.world.tools import SNAPSHOT_FIELDS, TOOL_ARGUMENTS

        ids = [item.id for item in (*self.checks, *self.requirements)]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("a case needs distinct, nonempty evaluation criteria")
        if any(not item.strip() or item.startswith("__") for item in ids):
            raise ValueError("criterion IDs must be nonempty and cannot start with __")
        if not any(item.task_required for item in (*self.checks, *self.requirements)):
            raise ValueError("a case needs at least one task-required criterion")
        grouped = [item for item in self.requirements if item.comparison_group is not None]
        if grouped and (
            {item.id for item in grouped} != {
                "communication.factual_accuracy", "communication.evidence_grounding"
            }
            or len(grouped) != 2
            or len({(item.task_required, item.when, item.speech_type) for item in grouped}) != 1
        ):
            raise ValueError("claim correctness needs both matching communication facets")
        if len(self.tools) != len(set(self.tools)):
            raise ValueError("duplicate tool name")
        if set(self.tools) - TOOL_ARGUMENTS.keys():
            raise ValueError("unknown CRM tool")
        actors = [actor.actor_id for actor in self.authenticated_actors]
        logins = [actor.authentication_event_id for actor in self.authenticated_actors]
        if (
            "simple-agent" in actors
            or "simple-agent-login" in logins
            or len(actors) != len(set(actors))
            or len(logins) != len(set(logins))
        ):
            raise ValueError("duplicate or reserved fixture actor identity")
        for check in self.checks:
            fields = SNAPSHOT_FIELDS.get(check.table)
            if fields is None or (set(check.where) | set(check.equals)) - set(fields):
                raise ValueError("unknown CRM check table or field")
        records = [(record.table, record.id) for record in self.records]
        if len(records) != len(set(records)):
            raise ValueError("duplicate initial record")
        # A call may have multiple turns; returning to an already ended call
        # would make the ordinary sequential conversation ambiguous.
        if not self.turns and not self.calls:
            raise ValueError("a case needs caller scenarios or historical audio turns")
        call_ids = [call.call_id for call in self.calls]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("duplicate caller scenario call_id")
        finished: set[str] = set()
        current = self.turns[0].call_id if self.turns else ""
        for turn in self.turns:
            if turn.call_id != current:
                finished.add(current)
                if turn.call_id in finished:
                    raise ValueError("turns belonging to one call must be consecutive")
                current = turn.call_id
        calls = call_ids or list(dict.fromkeys(turn.call_id for turn in self.turns))
        fact_ids = [fact.id for fact in self.world_facts]
        if len(fact_ids) != len(set(fact_ids)):
            raise ValueError("duplicate world fact ID")
        known_calls = set(call_ids or [turn.call_id for turn in self.turns])
        if any(set(fact.call_ids) - known_calls for fact in self.world_facts):
            raise ValueError("world fact references an unknown call")
        for fact in self.world_facts:
            if (fact.predicate == "requested_task_target_id"
                    and len([record for record in self.records if record.id == fact.value]) != 1):
                raise ValueError("requested task target needs one initial CRM record")
        recorded_calls = list(dict.fromkeys(turn.call_id for turn in self.turns))
        if self.calls and recorded_calls != calls[:len(recorded_calls)]:
            raise ValueError("recorded calls must follow the caller scenario order")
        event_ids = [event.id for event in self.environment_events]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("duplicate environment event ID")
        for event in self.environment_events:
            fields = SNAPSHOT_FIELDS.get(event.table)
            if (
                fields is None
                or set(event.fields) - set(fields)
                or {"id", "key"} & set(event.fields)
            ):
                raise ValueError("unknown environment event table or field")
            if event.before_call_id not in calls:
                raise ValueError("environment event references an unknown call")
            if event.originating_receipt_id is not None:
                boundary = calls.index(event.before_call_id)
                if self.calls:
                    visible = [call.public_context for call in self.calls[:boundary + 1]]
                else:
                    visible = []
                    for turn in self.turns:
                        visible.append(turn.public_context)
                        if turn.call_id == event.before_call_id:
                            break
                # Match the runner's shallow merge, including receipt overrides.
                contexts = [{**self.public_context, **context} for context in visible]
                if any(not isinstance(context.get("trusted_receipts", []), list)
                       for context in contexts):
                    raise ValueError("originating receipts must be a list")
                receipts = [
                    receipt for context in contexts
                    for receipt in context.get("trusted_receipts", [])
                    if isinstance(receipt, dict)
                    and receipt.get("id") == event.originating_receipt_id
                ]
                if not receipts:
                    raise ValueError("environment event references an unavailable originating receipt")
                for receipt in receipts:
                    facts = receipt.get("facts")
                    arguments = facts.get("action_arguments") if isinstance(facts, dict) else None
                    if not isinstance(arguments, dict) or not arguments:
                        raise ValueError("an originating receipt needs the original request arguments")
        return self
