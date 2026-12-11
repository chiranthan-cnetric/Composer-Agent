from __future__ import annotations

from typing import Any

from agent_composer.schemas import BranchCondition, PlanStep


class PlanBuilder:
    """Small helper so compiler recipes read as a graph, not as PlanStep boilerplate."""

    def __init__(self) -> None:
        self.steps: list[PlanStep] = []
        self.branches: list[BranchCondition] = []

    def add(self, step_id: str, kind: str, title: str, **kw: Any) -> str:
        node_type = kw.pop("node_type", None) or {
            "code": "n8n-nodes-base.code",
            "if": "n8n-nodes-base.if",
            "switch": "n8n-nodes-base.switch",
            "noop": "n8n-nodes-base.noOp",
            "review": "n8n-nodes-base.noOp",
            "http": "n8n-nodes-base.httpRequest",
            "set": "n8n-nodes-base.set",
            "respond": "n8n-nodes-base.respondToWebhook",
        }[kind]
        self.steps.append(
            PlanStep(
                id=step_id,
                kind=kind,  # type: ignore[arg-type]
                title=title,
                node_type=node_type,
                on_error=kw.pop("on_error", "stop"),
                **kw,
            )
        )
        return step_id

    def code(self, step_id: str, title: str, classifier: str, nxt: str | None = None, **params: Any) -> str:
        return self.add(step_id, "code", title, parameters={"classifier": classifier, **params}, next=nxt)

    def http(
        self,
        step_id: str,
        title: str,
        op: str,
        nxt: str | None = None,
        *,
        on_error: str = "continue",
        **params: Any,
    ) -> str:
        return self.add(step_id, "http", title, operation_ref=op, parameters=params, next=nxt, on_error=on_error)

    def end(self, step_id: str, title: str, review: bool = False) -> str:
        return self.add(step_id, "review" if review else "noop", title)

    def if_(self, step_id: str, title: str, condition: str, true_next: str, false_next: str) -> str:
        self.add(step_id, "if", title, parameters={"condition": condition})
        self.branches.append(
            BranchCondition(
                name=step_id,
                step_id=step_id,
                expression=condition,
                true_next=true_next,
                false_next=false_next,
            )
        )
        return step_id

    def switch(
        self,
        step_id: str,
        title: str,
        left: str,
        cases: list[tuple[str, str]],
        fallback: str,
    ) -> str:
        rules = [{"key": v, "leftValue": left, "rightValue": v, "outputKey": v} for v, _ in cases]
        self.add(step_id, "switch", title, parameters={"fallback": True, "rules": rules})
        for idx, (value, target) in enumerate(cases):
            self.branches.append(
                BranchCondition(name=f"{step_id}_{value}", step_id=step_id, true_next=target, output_index=idx)
            )
        self.branches.append(
            BranchCondition(
                name=f"{step_id}_fallback", step_id=step_id, true_next=fallback, output_index=len(cases)
            )
        )
        return step_id
