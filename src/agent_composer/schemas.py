from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class FieldMapping(BaseModel):
    target: str
    source: str
    notes: str | None = None


class BranchCondition(BaseModel):
    name: str
    expression: str = ""
    true_next: str | None = None
    false_next: str | None = None
    step_id: str | None = None
    # For Switch nodes: connect this output index to true_next (false_next unused).
    output_index: int | None = None


class PlanStep(BaseModel):
    id: str
    kind: Literal[
        "trigger",
        "http",
        "graphql",
        "set",
        "if",
        "switch",
        "lookup",
        "noop",
        "shopify_get",
        "code",
        "review",
        "fail",
        "respond",
    ]
    title: str
    operation_ref: str | None = None
    node_type: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    mappings: list[FieldMapping] = Field(default_factory=list)
    on_error: Literal["stop", "continue", "retry"] = "retry"
    next: str | None = None


class WorkflowPlan(BaseModel):
    result_type: Literal["workflow_plan"] = "workflow_plan"
    name: str
    summary: str
    trigger: PlanStep
    steps: list[PlanStep]
    branches: list[BranchCondition] = Field(default_factory=list)
    operation_refs: list[str] = Field(default_factory=list)
    placeholders: list[str] = Field(default_factory=list)
    setup_notes: list[str] = Field(default_factory=list)
    idempotency: str | None = None
    guarantees: list[str] = Field(default_factory=list)
    revision: int = 1
    required_outcomes: list[str] = Field(default_factory=list)


DEFAULT_CLARIFICATION_QUESTION = (
    "Which verified platforms or operations should this automation use?"
)


class ClarificationResult(BaseModel):
    result_type: Literal["clarification"] = "clarification"
    question: str = DEFAULT_CLARIFICATION_QUESTION
    missing_contract: str | None = None
    reason: str = "Missing information"
    # Request revision + unresolved decision this question must resolve.
    revision: int = 1
    target_role: str = ""
    field: str = ""
    # After a follow-up: whether the last answer was applied (echoed to the UI).
    answer_applied: list[str] = Field(default_factory=list)
    answer_rejected: list[str] = Field(default_factory=list)

    @field_validator("question", mode="before")
    @classmethod
    def _coerce_question(cls, value: Any) -> str:
        text = ("" if value is None else str(value)).strip()
        return text or DEFAULT_CLARIFICATION_QUESTION

    @field_validator("reason", mode="before")
    @classmethod
    def _coerce_reason(cls, value: Any) -> str:
        text = ("" if value is None else str(value)).strip()
        return text or "Missing information"


class PlannerResponse(BaseModel):
    """Union wrapper for structured model output."""

    result_type: Literal["workflow_plan", "clarification"]
    name: str | None = None
    summary: str | None = None
    trigger: PlanStep | None = None
    steps: list[PlanStep] | None = None
    branches: list[BranchCondition] | None = None
    operation_refs: list[str] | None = None
    placeholders: list[str] | None = None
    setup_notes: list[str] | None = None
    idempotency: str | None = None
    guarantees: list[str] | None = None
    question: str | None = None
    missing_contract: str | None = None
    reason: str | None = None

    def to_result(self) -> WorkflowPlan | ClarificationResult:
        if self.result_type == "clarification":
            question = (self.question or "").strip() or (self.reason or "").strip()
            return ClarificationResult(
                question=question or DEFAULT_CLARIFICATION_QUESTION,
                missing_contract=self.missing_contract,
                reason=self.reason or "Missing information",
            )
        if not self.name or not self.trigger or self.steps is None:
            # Never crash the generator — ask the user instead.
            return ClarificationResult(
                question=(
                    "I could not complete a valid workflow plan from the model output. "
                    "Which source event and destination APIs should this automation use?"
                ),
                missing_contract="incomplete_plan",
                reason="workflow_plan requires name, trigger, and steps",
            )
        return WorkflowPlan(
            name=self.name,
            summary=self.summary or "",
            trigger=self.trigger,
            steps=self.steps,
            branches=self.branches or [],
            operation_refs=self.operation_refs or [],
            placeholders=self.placeholders or [],
            setup_notes=self.setup_notes or [],
            idempotency=self.idempotency,
            guarantees=self.guarantees or [],
        )
