from __future__ import annotations

from typing import Any

from agent_composer.registry.loader import Registry
from agent_composer.render.workflow import WRITE_NODE_NAMES, reachable_write_nodes


REQUIRED_WORKFLOW_KEYS = {"name", "nodes", "connections", "settings"}
REQUIRED_NODE_KEYS = {"id", "name", "type", "typeVersion", "position", "parameters"}


def validate_workflow_json(workflow: dict[str, Any], registry: Registry) -> list[str]:
    errors: list[str] = []
    for key in REQUIRED_WORKFLOW_KEYS:
        if key not in workflow:
            errors.append(f"Workflow missing required key '{key}'")

    if workflow.get("active") is not False:
        errors.append("Workflow must be exported inactive (active=false)")

    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        errors.append("nodes must be an array")
        return errors

    names: set[str] = set()
    ids: set[str] = set()
    by_name = {}
    for node in nodes:
        if not isinstance(node, dict):
            errors.append("Each node must be an object")
            continue
        for key in REQUIRED_NODE_KEYS:
            if key not in node:
                errors.append(f"Node missing '{key}': {node.get('name')}")
        name = node.get("name")
        nid = node.get("id")
        if name in names:
            errors.append(f"Duplicate node name '{name}'")
        if nid in ids:
            errors.append(f"Duplicate node id '{nid}'")
        names.add(name)
        ids.add(nid)
        by_name[name] = node
        ntype = node.get("type")
        expected = (registry.baseline.get("node_versions") or {}).get(ntype)
        if expected is not None and node.get("typeVersion") != expected:
            if ntype in registry.nodes:
                errors.append(
                    f"Node '{name}' typeVersion {node.get('typeVersion')} != baseline {expected}"
                )
        creds = node.get("credentials") or {}
        for cred in creds.values():
            if isinstance(cred, dict) and "id" in cred and cred["id"] is not None:
                errors.append(f"Credential on '{name}' must be unbound (id null) for file import")
        _validate_expressions(node, errors)

    connections = workflow.get("connections")
    if not isinstance(connections, dict):
        errors.append("connections must be an object")
    else:
        for src, spec in connections.items():
            if src not in names:
                errors.append(f"Connection source '{src}' is not a node name")
            for branch in (spec or {}).get("main") or []:
                for link in branch or []:
                    dst = link.get("node")
                    if dst not in names:
                        errors.append(f"Connection target '{dst}' is not a node name")

    # Shopify paid trigger checks
    for node in nodes:
        if node.get("type") == "n8n-nodes-base.shopifyTrigger":
            topic = (node.get("parameters") or {}).get("topic")
            if topic != "orders/paid" and any("Fluent Create Order" == n.get("name") for n in nodes):
                errors.append("Shopify→Fluent workflow trigger must be orders/paid")
            if node.get("retryOnFail"):
                errors.append("Shopify Trigger must not enable retryOnFail")

    # Duplicate branch must not reach writes
    if "Duplicate Paid Event No-Op" in names:
        writes = reachable_write_nodes(workflow, "Duplicate Paid Event No-Op")
        if writes:
            errors.append(
                "Duplicate Paid Event No-Op reaches write nodes: " + ", ".join(sorted(writes))
            )
        # Also ensure no outbound connections from the noop
        if (connections or {}).get("Duplicate Paid Event No-Op"):
            outs = (connections or {}).get("Duplicate Paid Event No-Op", {}).get("main") or []
            if any(branch for branch in outs):
                errors.append("Duplicate Paid Event No-Op must have zero outbound connections")

    # Create order must not blind-retry
    create = by_name.get("Fluent Create Order")
    if create and create.get("retryOnFail"):
        errors.append("Fluent Create Order must not set retryOnFail (reconcile/review instead)")

    # Fluent URLs must use consistent env config
    for node in nodes:
        if node.get("type") != "n8n-nodes-base.httpRequest":
            continue
        if "Fluent" not in (node.get("name") or ""):
            continue
        url = str((node.get("parameters") or {}).get("url") or "")
        if "FLUENT_GRAPHQL_URL" not in url:
            errors.append(f"Fluent node '{node.get('name')}' must use FLUENT_GRAPHQL_URL")
        if "+ '/graphql'" in url or '+ "/graphql"' in url:
            errors.append(f"Fluent node '{node.get('name')}' double-appends /graphql")

    # Sticky note honesty
    sticky = next((n for n in nodes if n.get("type") == "n8n-nodes-base.stickyNote"), None)
    if sticky and "Fluent Create Order" in names:
        content = (sticky.get("parameters") or {}).get("content") or ""
        if "MISSING CONTRACT" not in content and "unique" not in content.lower():
            errors.append("Setup sticky note must document missing concurrent uniqueness/gate contract")

    return errors


def _validate_expressions(node: dict[str, Any], errors: list[str]) -> None:
    def walk(value: Any, path: str) -> None:
        if isinstance(value, str):
            if "{{" in value and not value.startswith("="):
                errors.append(
                    f"Expression at {node.get('name')}.{path} must start with '='"
                )
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, f"{path}[{i}]")

    walk(node.get("parameters") or {}, "parameters")
