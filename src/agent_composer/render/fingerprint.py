from __future__ import annotations

import hashlib
import json
from typing import Any

WRITE_HINTS = ("put", "post", "patch", "create", "decision")


def plan_fingerprint(plan: Any) -> str | None:
    """Semantic hash of a plan: trigger, ordered step kinds/ops, branch topology."""
    if plan is None or not hasattr(plan, "steps"):
        return None
    payload = {
        "trigger": [plan.trigger.kind, plan.trigger.operation_ref, plan.trigger.node_type],
        "steps": sorted(
            [s.kind, s.operation_ref or "", s.node_type or ""] for s in plan.steps
        ),
        "branches": len(plan.branches),
        "ops": sorted(set(plan.operation_refs)),
    }
    return _h(payload)


def graph_summary(workflow: dict[str, Any]) -> dict[str, Any]:
    """Cosmetic-free graph facts used to compare semantic equivalence."""
    nodes = [n for n in workflow.get("nodes", []) if n.get("type") != "n8n-nodes-base.stickyNote"]
    by_name = {n["name"]: n for n in nodes}
    triggers = sorted(
        n["type"]
        for n in nodes
        if n["type"].endswith("Trigger") or n["type"] == "n8n-nodes-base.webhook"
    )
    type_counts: dict[str, int] = {}
    for n in nodes:
        type_counts[n["type"]] = type_counts.get(n["type"], 0) + 1
    edges = 0
    switch_outputs = []
    for src, spec in (workflow.get("connections") or {}).items():
        outs = (spec or {}).get("main") or []
        edges += sum(len(o or []) for o in outs)
        if by_name.get(src, {}).get("type") == "n8n-nodes-base.switch":
            switch_outputs.append(len(outs))
    writes = 0
    for n in nodes:
        if n["type"] == "n8n-nodes-base.httpRequest":
            method = str((n.get("parameters") or {}).get("method", "GET")).upper()
            if method in {"POST", "PUT", "PATCH", "DELETE"}:
                writes += 1
    return {
        "triggers": triggers,
        "type_counts": dict(sorted(type_counts.items())),
        "edges": edges,
        "switch_outputs": sorted(switch_outputs),
        "write_nodes": writes,
    }


def graph_fingerprint(workflow: dict[str, Any] | None) -> str | None:
    if not workflow:
        return None
    return _h(graph_summary(workflow))


def _h(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]
