"""Typed request understanding produced by the planner model (or the deterministic stub).

The model only has to understand the request; service resolution, capability matching and
graph wiring are deterministic so a small local model never has to connect nodes itself.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ServiceMode = Literal["named", "delegated", "undecided", "not_needed"]


class ServiceRef(BaseModel):
    """Who picks the service: the user named it, delegated the choice, or still has to decide."""

    mode: ServiceMode = "undecided"
    name: str | None = None

    @field_validator("name", mode="before")
    @classmethod
    def _blank_to_none(cls, v: Any) -> Any:
        return None if v is None or not str(v).strip() else str(v).strip()


class ScheduleSpec(BaseModel):
    frequency: Literal["hourly", "daily", "weekly"] = "daily"
    weekday: str | None = None
    hour: int = 8


class TriggerSpec(BaseModel):
    kind: Literal["event", "schedule", "manual", "unknown"] = "unknown"
    event: str = ""
    object: str = ""
    service: ServiceRef = Field(default_factory=ServiceRef)
    schedule: ScheduleSpec | None = None


ActionKind = Literal["external", "local", "branch", "respond", "notify"]


class ActionSpec(BaseModel):
    verb: str
    object: str = ""
    service: ServiceRef = Field(default_factory=ServiceRef)
    operation_hint: str = ""
    destination: str = ""
    details: str = ""
    required_fields: list[str] = Field(default_factory=list)
    # Stable identity across follow-ups (preferred over action:idx when set).
    step_id: str = ""
    # local = transform/validate/extract; external = API call; notify/respond/branch as named.
    kind: ActionKind | None = None
    # User-facing business label (preserved separately from capability ids).
    label: str = ""


class IntentSpec(BaseModel):
    result_type: Literal["intent"] = "intent"
    goal: str = ""
    trigger: TriggerSpec = Field(default_factory=TriggerSpec)
    actions: list[ActionSpec] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    # Monotonic request revision; bumps when the user edits the original request or starts over.
    revision: int = 1


class PlannerClarification(BaseModel):
    result_type: Literal["clarification"] = "clarification"
    question: str
    affects: str = ""
    missing: str = "other"
    draft: IntentSpec | None = None


class IntentResponse(BaseModel):
    """Structured-output envelope the model must fill: an intent or one clarification."""

    result_type: Literal["intent", "clarification"]
    goal: str = ""
    trigger: TriggerSpec | None = None
    actions: list[ActionSpec] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    question: str = ""
    affects: str = ""
    missing: str = ""

    def to_result(self) -> IntentSpec | PlannerClarification:
        if self.result_type == "clarification":
            if not self.question.strip():
                raise ValueError("model returned a clarification without a question")
            return PlannerClarification(
                question=self.question.strip(), affects=self.affects.strip(), missing=self.missing or "other",
                draft=self._intent() if self.trigger and self.actions else None,
            )
        if self.trigger is None and not self.actions:
            raise ValueError("model returned an intent with neither trigger nor actions")
        return self._intent()

    def _intent(self) -> IntentSpec:
        return IntentSpec(
            goal=self.goal,
            trigger=self.trigger or TriggerSpec(),
            actions=self.actions,
            checks=self.checks,
            constraints=self.constraints,
        )


class Decision(BaseModel):
    """A resolved choice that must survive follow-up turns."""

    role: str
    integration: str
    capability: str | None = None
    source: Literal["named", "delegated", "default", "answer"] = "named"
    reason: str = ""


class Turn(BaseModel):
    question: str = ""
    answer: str
    missing: str = ""
    revision: int = 1
    target_role: str = ""
    field: str = ""
    applied: list[str] = Field(default_factory=list)


class ConversationState(BaseModel):
    original_request: str
    turns: list[Turn] = Field(default_factory=list)
    decisions: dict[str, Decision] = Field(default_factory=dict)
    asked: list[str] = Field(default_factory=list)
    revision: int = 1
    pending_role: str = ""
    pending_field: str = ""


class ModelCall(BaseModel):
    """What actually ran: correlates a request id with the Ollama call (no credentials)."""

    analyzer: str
    model: str | None = None
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    num_ctx: int | None = None
    duration_ms: int | None = None
    response_sha: str | None = None
    result_type: str | None = None
