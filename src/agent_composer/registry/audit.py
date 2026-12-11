"""Registry-wide capability audit: resolve → render → static checks for every advertised op."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agent_composer.config import Config
from agent_composer.intent.resolve import match_event, match_operation, package_missing
from agent_composer.intent.schema import ActionSpec, ServiceRef, TriggerSpec
from agent_composer.planning.pipeline import generate_workflow
from agent_composer.registry.loader import Registry, load_registry
from agent_composer.registry.models import Capability
from agent_composer.render.workflow import render_workflow
from agent_composer.schemas import PlanStep, WorkflowPlan


@dataclass
class AuditRow:
    service: str
    capability: str
    kind: str  # trigger | action
    resource: str | None
    operation_or_event: str | None
    expected_node: str | None
    actual_node: str | None
    status: str  # pass | fail | blocked
    layer: str  # static | import | runtime
    detail: str = ""
    package: str | None = None
    availability: str = "available"


def _representative_action(cap: Capability) -> ActionSpec:
    resource = cap.resource or ""
    op = (cap.operation or "").lower()
    intents = cap.extras.get("intents") or []
    hint = " ".join(
        [
            str(cap.trigger_or_operation or ""),
            " ".join(str(k) for k in (cap.extras.get("keywords") or [])),
            cap.id.split(".", 1)[-1].replace("_", " "),
        ]
    )
    display = cap.integration.replace("_", " ")
    if intents:
        words = str(intents[0]).split()
        verb = words[0] if words else "read"
        obj = " ".join(words[1:]) if len(words) > 1 else resource or "record"
        return ActionSpec(
            verb=verb,
            object=obj,
            service=ServiceRef(mode="named", name=display),
            operation_hint=hint,
        )
    verb = "read" if op in {"get", "getall", "list", "query", ""} else op or "read"
    return ActionSpec(
        verb=verb,
        object=resource or "record",
        service=ServiceRef(mode="named", name=display),
        operation_hint=hint,
    )


def _representative_trigger(cap: Capability) -> TriggerSpec:
    event = cap.event or (cap.extras.get("events") or ["event"])[0]
    return TriggerSpec(kind="event", event=str(event), object=cap.resource or "", service=ServiceRef(mode="named", name=cap.integration))


def _is_trigger(cap: Capability) -> bool:
    node = (cap.n8n_node or "").lower()
    if "schedule" in cap.id or node.endswith("scheduletrigger"):
        return True
    if node.endswith("trigger"):
        return True
    if cap.extras.get("events"):
        return True
    if node.endswith("webhook") and not cap.method and not (cap.operation or "").strip():
        return True
    return False


def _mini_plan(cap: Capability) -> WorkflowPlan:
    """Single-step plan used to render and inspect the exported node for one capability."""
    node = cap.n8n_node or "n8n-nodes-base.httpRequest"
    if _is_trigger(cap):
        return WorkflowPlan(
            name=f"Audit {cap.id}",
            summary=cap.trigger_or_operation,
            trigger=PlanStep(
                id="trigger",
                kind="trigger",
                title=cap.id,
                operation_ref=cap.id,
                node_type=node,
                parameters={"n8n_parameters": dict(cap.extras.get("n8n_parameters") or {})}
                if cap.extras.get("n8n_parameters")
                else {},
            ),
            steps=[PlanStep(id="done", kind="noop", title="Done", node_type="n8n-nodes-base.noOp")],
            operation_refs=[cap.id],
        )
    trigger = PlanStep(
        id="trigger",
        kind="trigger",
        title="Audit Webhook",
        operation_ref="core.webhook",
        node_type="n8n-nodes-base.webhook",
        parameters={"path": "audit", "authentication": "headerAuth"},
        next="action",
    )
    action = PlanStep(
        id="action",
        kind="http",
        title=cap.id,
        operation_ref=cap.id,
        node_type=node,
        parameters={},
        next="done",
        on_error="continue",
    )
    done = PlanStep(id="done", kind="noop", title="Done", node_type="n8n-nodes-base.noOp")
    return WorkflowPlan(
        name=f"Audit {cap.id}",
        summary=cap.trigger_or_operation,
        trigger=trigger,
        steps=[action, done],
        operation_refs=[cap.id, "core.webhook"],
    )


def _find_exported_node(workflow: dict[str, Any], cap: Capability) -> dict[str, Any] | None:
    expected = cap.n8n_node
    for n in workflow.get("nodes") or []:
        if n.get("type") == expected and n.get("name") not in {"Setup Note", "Done", "Audit Webhook"}:
            return n
        # Trigger-only workflows: the trigger is the capability node.
        if _is_trigger(cap) and n.get("type") == expected:
            return n
    # Fallback: node whose parameters encode the operation_ref via name containing cap suffix
    suffix = cap.id.split(".", 1)[-1].replace("_", " ")
    for n in workflow.get("nodes") or []:
        if expected and n.get("type") == expected:
            return n
        if suffix.lower() in str(n.get("name", "")).lower() and n.get("type") not in {
            "n8n-nodes-base.stickyNote",
            "n8n-nodes-base.noOp",
            "n8n-nodes-base.webhook",
        }:
            return n
    return None


def audit_capability(cap: Capability, registry: Registry) -> AuditRow:
    kind = "trigger" if _is_trigger(cap) else "action"
    expected = cap.n8n_node
    row = AuditRow(
        service=cap.integration,
        capability=cap.id,
        kind=kind,
        resource=cap.resource,
        operation_or_event=cap.event if kind == "trigger" else (cap.operation or cap.trigger_or_operation),
        expected_node=expected,
        actual_node=None,
        status="pass",
        layer="static",
        package=cap.package,
        availability=cap.availability,
    )

    if cap.availability in {"unsupported"}:
        row.status = "blocked"
        row.detail = "capability marked unsupported"
        return row
    blocked_reason = ""
    if cap.availability == "requires_package" and cap.package:
        blocked_reason = f"requires package {cap.package} on the target n8n instance"
    elif cap.availability == "deployment_specific":
        blocked_reason = "deployment-specific; requires target wiring"

    # Resolve check (skip event matching for generic core webhooks/schedules without events list)
    if kind == "trigger" and cap.extras.get("events"):
        matched = match_event(registry, cap.integration, _representative_trigger(cap))
        if matched is None or matched.id != cap.id:
            ok = matched is not None and (
                matched.id == cap.id
                or (matched.event and cap.event and matched.event == cap.event)
            )
            if not ok:
                row.status = "fail"
                row.detail = f"event resolve got {getattr(matched, 'id', None)}"
                return row
    elif kind == "action":
        matched = match_operation(registry, cap.integration, _representative_action(cap))
        if matched is None or matched.id != cap.id:
            if matched is None or (matched.resource != cap.resource) or (
                (matched.operation or "") != (cap.operation or "") and cap.operation
            ):
                row.status = "fail"
                row.detail = f"operation resolve got {getattr(matched, 'id', None)}"
                return row

    if not expected:
        row.status = "fail"
        row.detail = "capability has no n8n_node"
        return row
    if expected not in registry.nodes:
        row.status = "fail"
        row.detail = f"node type {expected} missing from data/nodes"
        return row

    try:
        plan = _mini_plan(cap)
        workflow = render_workflow(plan, registry)
    except Exception as exc:  # noqa: BLE001
        row.status = "fail"
        row.detail = f"render error: {exc}"
        return row

    node = _find_exported_node(workflow, cap)
    row.actual_node = node.get("type") if node else None
    if not node or node.get("type") != expected:
        row.status = "fail"
        row.detail = f"exported node {row.actual_node!r} != expected {expected!r}"
        return row

    params = node.get("parameters") or {}
    n8n_params = cap.extras.get("n8n_parameters") or {}
    if n8n_params.get("resource") and params.get("resource") not in {None, n8n_params["resource"]}:
        row.status = "fail"
        row.detail = f"resource param {params.get('resource')!r} != {n8n_params['resource']!r}"
        return row
    if n8n_params.get("operation") and params.get("operation") not in {None, n8n_params["operation"]}:
        row.status = "fail"
        row.detail = f"operation param {params.get('operation')!r} != {n8n_params['operation']!r}"
        return row
    if n8n_params.get("topic") and params.get("topic") not in {None, n8n_params["topic"]}:
        row.status = "fail"
        row.detail = f"topic param {params.get('topic')!r} != {n8n_params['topic']!r}"
        return row

    # Credentials must stay unbound
    for cred in (node.get("credentials") or {}).values():
        if isinstance(cred, dict) and cred.get("id") not in {None, ""}:
            row.status = "fail"
            row.detail = "credential binding is set; must remain unbound"
            return row

    if blocked_reason:
        row.status = "blocked"
        row.detail = blocked_reason + (f"; {row.detail}" if row.detail else "")
    else:
        row.status = "pass"
        row.detail = row.detail or "resolve+render ok"
    return row


def audit_registry(registry: Registry | None = None, data_dir: Path | None = None) -> list[AuditRow]:
    reg = registry or load_registry(data_dir or Path(__file__).resolve().parents[3] / "data")
    rows = [audit_capability(cap, reg) for cap in sorted(reg.capabilities.values(), key=lambda c: c.id)]
    return rows


def audit_report(rows: list[AuditRow]) -> dict[str, Any]:
    summary = {"pass": 0, "fail": 0, "blocked": 0}
    for r in rows:
        summary[r.status] = summary.get(r.status, 0) + 1
    return {
        "summary": summary,
        "rows": [asdict(r) for r in rows],
    }


def write_audit_report(path: Path, rows: list[AuditRow] | None = None) -> dict[str, Any]:
    rows = rows or audit_registry()
    report = audit_report(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
