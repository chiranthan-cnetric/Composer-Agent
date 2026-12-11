from __future__ import annotations

from typing import Protocol

from agent_composer.schemas import ClarificationResult, WorkflowPlan


class PlannerClient(Protocol):
    def plan(
        self,
        request: str,
        context: str,
        *,
        correction_errors: list[str] | None = None,
    ) -> WorkflowPlan | ClarificationResult:
        """Return a typed workflow plan or a clarification request."""
