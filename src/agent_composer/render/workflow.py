from __future__ import annotations

import json
import re
import uuid
from typing import Any

from agent_composer.registry.loader import Registry
from agent_composer.registry.models import Capability
from agent_composer.render.classifiers import EXTRA_CLASSIFIERS
from agent_composer.render.sticky_note import build_sticky_content, sticky_note_size
from agent_composer.schemas import PlanStep, WorkflowPlan

WRITE_NODE_NAMES = {
    "Fluent Create Customer",
    "Fluent Create Order",
}

TERMINAL_KINDS = {"noop", "review", "fail"}


def render_workflow(plan: WorkflowPlan, registry: Registry) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    connections: dict[str, Any] = {}

    sticky_content = build_sticky_content(plan, registry)
    sticky_height, sticky_width = sticky_note_size(sticky_content)
    sticky = {
        "parameters": {
            "content": sticky_content,
            "height": sticky_height,
            "width": sticky_width,
            "color": 5,
        },
        "id": _nid(),
        "name": "Setup Note",
        "type": "n8n-nodes-base.stickyNote",
        "typeVersion": _version(registry, "n8n-nodes-base.stickyNote", 1),
        "position": [-520, 40],
    }
    nodes.append(sticky)

    ordered_steps = [plan.trigger, *plan.steps]
    # Same step emitted twice is a planner/renderer bug — reject before export.
    seen_ids: set[str] = set()
    for step in ordered_steps:
        if step.id in seen_ids:
            raise ValueError(f"Duplicate step emission for id '{step.id}'")
        seen_ids.add(step.id)
    by_id = {s.id: s for s in ordered_steps}
    edges = plan_edges(plan)
    inbound: dict[str, list[str]] = {}
    for src, _idx, dst in edges:
        inbound.setdefault(dst, [])
        if src not in inbound[dst]:
            inbound[dst].append(src)
    positions = _layout_positions(ordered_steps, edges)

    # Stable step ids are graph identity; display names must be unique for n8n.
    name_by_id = _unique_display_names(ordered_steps)
    # Rewrite $('Node') / carry references inside step parameters to final display names.
    _rewrite_expression_names(ordered_steps, name_by_id)

    for step in ordered_steps:
        x, y = positions[step.id]
        carry: list[str] = []
        if step.kind == "code":
            # A Code node right after an HTTP node only sees the HTTP response;
            # carry the workflow state from whatever fed that HTTP node.
            http_parents = [p for p in inbound.get(step.id, []) if by_id[p].kind == "http"]
            for hp in http_parents:
                for grand in inbound.get(hp, []):
                    if name_by_id[grand] not in carry:
                        carry.append(name_by_id[grand])
        node = _render_step(step, registry, x, y, carry=carry, display_name=name_by_id[step.id])
        nodes.append(node)

    for src, idx, dst in edges:
        _connect(connections, name_by_id[src], name_by_id[dst], output_index=idx)

    # Reject ambiguous display names before export.
    seen_names: dict[str, str] = {}
    for sid, name in name_by_id.items():
        if name in seen_names:
            raise ValueError(
                f"Ambiguous node display name '{name}' for steps '{seen_names[name]}' and '{sid}'"
            )
        seen_names[name] = sid
    exported = [n["name"] for n in nodes if n["type"] != "n8n-nodes-base.stickyNote"]
    if len(exported) != len(set(exported)):
        raise ValueError(f"Duplicate n8n node display names in export: {exported}")

    return {
        "name": plan.name,
        "nodes": nodes,
        "connections": connections,
        "active": False,
        "settings": {
            "executionOrder": "v1",
            **(registry.baseline.get("workflow_settings") or {}),
        },
        "pinData": {},
        "meta": {
            "templateCredsSetupCompleted": False,
            "agentComposerVersion": "0.1.0",
        },
    }


def plan_edges(plan: WorkflowPlan) -> list[tuple[str, int, str]]:
    """(source step id, output index, target step id) for every connection in the plan."""
    steps = [plan.trigger, *plan.steps]
    branched = {b.step_id for b in plan.branches if b.step_id}
    if_ids = [s.id for s in plan.steps if s.kind == "if"]
    edges: list[tuple[str, int, str]] = []
    # Linear plans may omit `next`: list order is the chain.
    linear = not plan.branches and not any(s.kind in {"if", "switch"} for s in plan.steps)
    for i, step in enumerate(steps):
        if step.id in branched or step.kind in TERMINAL_KINDS:
            continue
        nxt = step.next or (steps[i + 1].id if linear and i + 1 < len(steps) else None)
        if nxt:
            edges.append((step.id, 0, nxt))
    for branch in plan.branches:
        src = branch.step_id or (if_ids[0] if len(if_ids) == 1 else None)
        if not src:
            continue
        if branch.output_index is not None:
            if branch.true_next:
                edges.append((src, branch.output_index, branch.true_next))
            continue
        if branch.true_next:
            edges.append((src, 0, branch.true_next))
        if branch.false_next:
            edges.append((src, 1, branch.false_next))
    return edges


def _layout_positions(
    steps: list[PlanStep], edges: list[tuple[str, int, str]]
) -> dict[str, tuple[int, int]]:
    """Tree layout: depth on x, one row per leaf on y, so each branch/lane gets its own band."""
    children: dict[str, list[str]] = {}
    for src, idx, dst in sorted(edges, key=lambda e: e[1]):
        children.setdefault(src, [])
        if dst not in children[src]:
            children[src].append(dst)
    dx, dy = 300, 170
    depth: dict[str, int] = {}
    row: dict[str, float] = {}
    next_row = [0]
    placed: set[str] = set()

    def visit(node_id: str, d: int) -> float:
        placed.add(node_id)
        depth[node_id] = d
        kids = [c for c in children.get(node_id, []) if c not in placed]
        if not kids:
            row[node_id] = next_row[0]
            next_row[0] += 1
            return row[node_id]
        ys = [visit(k, d + 1) for k in kids]
        row[node_id] = sum(ys) / len(ys)
        return row[node_id]

    if steps:
        visit(steps[0].id, 0)
    for step in steps:
        if step.id not in placed:
            visit(step.id, 0)
    return {s.id: (depth[s.id] * dx, int(row[s.id] * dy)) for s in steps}


def _unique_display_names(steps: list[PlanStep]) -> dict[str, str]:
    """Map stable step ids → unique n8n display names (title, with role/id suffix on collision)."""
    used: set[str] = set()
    out: dict[str, str] = {}
    for step in steps:
        base = (step.title or step.id).strip() or step.id
        name = base
        if name in used:
            # Prefer a readable role suffix from the id before a numeric counter.
            role = step.id.replace("_", " ").strip()
            candidate = f"{base} ({role})" if role and role.lower() != base.lower() else f"{base} ({step.id})"
            name = candidate
            n = 2
            while name in used:
                name = f"{base} ({step.id} {n})"
                n += 1
        used.add(name)
        out[step.id] = name
    return out


def _rewrite_expression_names(steps: list[PlanStep], name_by_id: dict[str, str]) -> None:
    """Point $('Old Title') references at final unique display names when titles were renamed."""
    # title → all final names that used to share that title
    by_title: dict[str, list[str]] = {}
    for s in steps:
        if not s.title:
            continue
        by_title.setdefault(s.title, []).append(name_by_id[s.id])
    # Only auto-rewrite when the old title maps to exactly one final name.
    renames = {t: names[0] for t, names in by_title.items() if len(names) == 1 and names[0] != t}
    ambiguous = {t for t, names in by_title.items() if len(set(names)) > 1}

    def rewrite(value: Any) -> Any:
        if isinstance(value, str):
            for old in ambiguous:
                if f"$('{old}')" in value or f'$("{old}")' in value:
                    raise ValueError(
                        f"Ambiguous expression reference $(\"{old}\") — "
                        f"multiple steps share that title; use distinct titles or step ids"
                    )
            out = value
            for old, new in renames.items():
                if old == new:
                    continue
                out = out.replace(f"$('{old}')", f"$('{new}')")
                out = out.replace(f'$("{old}")', f'$("{new}")')
            return out
        if isinstance(value, dict):
            return {k: rewrite(v) for k, v in value.items()}
        if isinstance(value, list):
            return [rewrite(v) for v in value]
        return value

    for step in steps:
        if step.parameters:
            step.parameters = rewrite(step.parameters)
        # Also update the step title so sticky notes / debug match the exported name.
        step.title = name_by_id[step.id]


def _render_step(
    step: PlanStep,
    registry: Registry,
    x: int,
    y: int,
    *,
    carry: list[str] | None = None,
    display_name: str | None = None,
) -> dict[str, Any]:
    cap = registry.get_capability(step.operation_ref) if step.operation_ref else None
    # Registry capability wins for node type so recipes cannot silently force HTTP Request
    # over a verified service-specific node (e.g. Medusa Product → Get).
    node_type = (cap.n8n_node if cap and cap.n8n_node else None) or step.node_type or _default_node_type(step)
    if cap and cap.node_version is not None:
        type_version = cap.node_version
    else:
        type_version = _version(registry, node_type, 1)
    params = dict(step.parameters or {})
    credentials: dict[str, Any] | None = None
    contract_cred = (cap.extras.get("credential") if cap else None) or {}

    # Prefer verified n8n_parameters from the capability when the plan did not supply them.
    if cap and cap.extras.get("n8n_parameters") and "n8n_parameters" not in params:
        params = {"n8n_parameters": dict(cap.extras["n8n_parameters"]), **params}

    if "n8n_parameters" in params:
        # Built-in / community node with parameters taken from the verified contract.
        merged = dict(params["n8n_parameters"])
        # Allow plan-level identifier overrides (productId / orderId expressions).
        for key in ("productId", "orderId", "id", "topic", "authentication"):
            if key in params and key != "n8n_parameters":
                merged[key] = params[key]
        params = merged
        cred_type = contract_cred.get("type") or DEFAULT_NODE_CREDENTIAL.get(node_type)
        if cred_type:
            credentials = {
                cred_type: {"id": None, "name": contract_cred.get("name") or f"PLACEHOLDER_{cred_type.upper()}"}
            }
    elif node_type == "n8n-nodes-base.shopifyTrigger":
        topic = (
            (cap.event if cap and cap.event else None)
            or (cap.extras.get("n8n_parameters") or {}).get("topic")
            or params.get("topic")
        )
        if step.operation_ref == "shopify.orders_paid":
            topic = "orders/paid"
        elif step.operation_ref == "shopify.orders_create":
            topic = "orders/create"
        elif step.operation_ref == "shopify.products_update":
            topic = "products/update"
        params = {
            "authentication": params.get("authentication", "accessToken"),
            "topic": topic or "orders/paid",
        }
        credentials = {
            "shopifyAccessTokenApi": {
                "id": None,
                "name": "PLACEHOLDER_SHOPIFY_ACCESS_TOKEN",
            }
        }
    elif node_type == "n8n-nodes-base.webhook":
        params.setdefault("httpMethod", "POST")
        params.setdefault("path", step.id.replace("_", "-"))
        params.setdefault("authentication", "headerAuth")
        params.setdefault("responseMode", "onReceived")
        credentials = {
            "httpHeaderAuth": {"id": None, "name": "PLACEHOLDER_WEBHOOK_HEADER_AUTH"}
        }
    elif node_type == "n8n-nodes-base.scheduleTrigger":
        hour = int(params.get("triggerAtHour", 6))
        if params.get("hourly"):
            interval = {"field": "hours", "hoursInterval": 1}
        elif params.get("weekday") is not None:
            interval = {"field": "weeks", "weeksInterval": 1, "triggerAtDay": [int(params["weekday"])], "triggerAtHour": hour}
        else:
            interval = {"field": "days", "daysInterval": 1, "triggerAtHour": hour}
        params = {"rule": {"interval": [interval]}}
    elif node_type == "n8n-nodes-base.awsSqsTrigger":
        params.setdefault(
            "queue",
            params.get("queueUrl")
            or "={{ $env.CTP_SQS_QUEUE_URL || 'PLACEHOLDER_SQS_QUEUE_URL' }}",
        )
        credentials = {"aws": {"id": None, "name": "PLACEHOLDER_AWS_CREDENTIALS"}}
    elif node_type == "n8n-nodes-base.httpRequest":
        params = _http_params(step, cap, params)
        body = params.get("jsonBody")
        if isinstance(body, str) and body.startswith("={{") and body.endswith("}}"):
            expression = body[3:-2].strip()
            params["jsonBody"] = (
                "={{ ((value) => typeof value === 'string' ? value : JSON.stringify(value))("
                + expression + ") }}"
            )
        prefix = (step.operation_ref or "").split(".")[0]
        cred_type = contract_cred.get("type") or "httpHeaderAuth"
        cred_name = contract_cred.get("name") or CREDENTIAL_PLACEHOLDERS.get(prefix, "PLACEHOLDER_HTTP_HEADER_AUTH")
        params["genericAuthType"] = cred_type
        credentials = {cred_type: {"id": None, "name": cred_name}}
    elif node_type == "n8n-nodes-base.set":
        assignments = []
        for m in step.mappings:
            assignments.append(
                {
                    "id": _nid(),
                    "name": m.target,
                    "type": "string",
                    "value": _expr(m.source),
                }
            )
        # Set >=3.3 drops input fields unless told otherwise; downstream nodes need them.
        params = {
            "assignments": {"assignments": assignments},
            "includeOtherFields": True,
            "include": "all",
            "options": {},
        }
    elif node_type == "n8n-nodes-base.if":
        condition = params.get("condition") or "={{ true }}"
        params = {
            "conditions": {
                "options": {
                    "caseSensitive": True,
                    "leftValue": "",
                    "typeValidation": "loose",
                },
                "conditions": [
                    {
                        "id": _nid(),
                        "leftValue": _expr(condition),
                        "rightValue": True,
                        "operator": {"type": "boolean", "operation": "true"},
                    }
                ],
                "combinator": "and",
            },
            "options": {},
        }
    elif node_type == "n8n-nodes-base.switch":
        params = _switch_params(params)
    elif node_type == "n8n-nodes-base.respondToWebhook":
        params = {
            "respondWith": params.get("respondWith") or "json",
            "responseBody": _expr(params.get("responseBody") or "={{ $json }}"),
            "options": params.get("options") or {},
        }
    elif node_type == "n8n-nodes-base.code":
        code = params.get("jsCode") or _classifier_code(params.get("classifier", ""))
        if carry:
            code = _with_carry(code, carry)
        params = {
            "mode": "runOnceForAllItems" if params.get("mode") == "all" else "runOnceForEachItem",
            "jsCode": code,
        }
    elif node_type == "n8n-nodes-base.noOp":
        params = {}
    elif node_type == "n8n-nodes-base.stopAndError":
        params = {"errorMessage": params.get("errorMessage") or step.title}

    node: dict[str, Any] = {
        "parameters": params,
        "id": f"ac-{step.id}",
        "name": display_name or step.title,
        "type": node_type,
        "typeVersion": type_version,
        "position": [x, y],
    }
    if credentials:
        node["credentials"] = credentials

    # Never attach retry/continue to triggers, IF, Set, Code, or terminal review/noop.
    if node_type in {
        "n8n-nodes-base.shopifyTrigger",
        "n8n-nodes-base.webhook",
        "n8n-nodes-base.awsSqsTrigger",
        "n8n-nodes-base.if",
        "n8n-nodes-base.switch",
        "n8n-nodes-base.set",
        "n8n-nodes-base.code",
        "n8n-nodes-base.noOp",
        "n8n-nodes-base.stopAndError",
        "n8n-nodes-base.scheduleTrigger",
        "n8n-nodes-base.stickyNote",
    }:
        return node

    method = str(params.get("method", "GET")).upper()
    ref = step.operation_ref or ""
    # Writes whose commit may be unknown after a timeout must reconcile by lookup, not retry.
    blind_retry_ok = method == "GET" or ref in REPLAY_SAFE_WRITES
    if step.on_error == "continue":
        node["onError"] = "continueRegularOutput"
        if blind_retry_ok:
            node["retryOnFail"] = True
            node["maxTries"] = 3
            node["waitBetweenTries"] = 2000
    elif step.on_error == "retry":
        if blind_retry_ok:
            node["retryOnFail"] = True
            node["maxTries"] = 3
            node["waitBetweenTries"] = 1000
    return node


DEFAULT_NODE_CREDENTIAL = {
    "n8n-nodes-base.shopify": "shopifyAccessTokenApi",
    "n8n-nodes-base.shopifyTrigger": "shopifyAccessTokenApi",
    "n8n-nodes-base.emailSend": "smtp",
    "n8n-nodes-base.slack": "slackApi",
    "n8n-nodes-base.awsSqsTrigger": "aws",
    "@blackswampai/n8n-nodes-medusa.medusa": "medusaApi",
}

CREDENTIAL_PLACEHOLDERS = {
    "inventory": "PLACEHOLDER_INVENTORY_HEADER_AUTH",
    "fulfillment": "PLACEHOLDER_FULFILLMENT_HEADER_AUTH",
    "ops": "PLACEHOLDER_OPS_HEADER_AUTH",
    "order_service": "PLACEHOLDER_ORDER_SERVICE_HEADER_AUTH",
    "oms": "PLACEHOLDER_OMS_HEADER_AUTH",
    "streams": "PLACEHOLDER_STREAMS_HEADER_AUTH",
    "custom_rest": "PLACEHOLDER_CUSTOM_REST_HEADER_AUTH",
}

# PUTs the contract documents as "identical replay returns the existing record".
REPLAY_SAFE_WRITES = {
    "inventory.put_reservation",
    "fulfillment.put_order",
    "ops.put_alert",
    "streams.record_event",
    "algolia.upsert_object",
    "openoms.create_order",
    "private_oms.create_order",
    "custom_rest.put_publish_request",
}

CONTRACT_BASE_ENV = {
    "inventory": "INVENTORY_BASE_URL",
    "fulfillment": "FULFILLMENT_BASE_URL",
    "ops": "OPS_BASE_URL",
    "order_service": "ORDER_SERVICE_BASE_URL",
    "oms": "OMS_BASE_URL",
    "streams": "STREAMS_BASE_URL",
    "custom_rest": "CUSTOM_REST_BASE_URL",
}


def _with_carry(code: str, carry: list[str]) -> str:
    """Rebuild `prev` as carried workflow state + this HTTP response."""
    prelude = (
        "const __resp = $input.item.json || {};\n"
        f"const __carryNodes = {json.dumps(carry)};\n"
        "const __carry = (() => {\n"
        "  for (const n of __carryNodes) {\n"
        "    try { if ($(n).isExecuted) { const j = $(n).item.json; if (j) return j; } } catch (e) {}\n"
        "  }\n"
        "  return {};\n"
        "})();\n"
        "const __err = __resp.error ? String(__resp.error.message || __resp.error) : '';\n"
        "const prev = {\n"
        "  ...__carry,\n"
        "  statusCode: __resp.statusCode,\n"
        "  body: __resp.body ?? (__resp.statusCode === undefined && !__err ? __resp : undefined),\n"
        "  __transport_timeout__: !!__err && __resp.statusCode === undefined,\n"
        "  __transport_error__: __err,\n"
        "};"
    )
    marker = "const prev = $input.item.json;"
    if marker in code:
        return code.replace(marker, prelude, 1)
    return code


def _switch_params(params: dict[str, Any]) -> dict[str, Any]:
    rules_in = params.get("rules") or []
    values = []
    for rule in rules_in:
        left = rule.get("leftValue") or "={{ $json.eventType }}"
        right = rule.get("rightValue") or rule.get("key") or ""
        output_key = rule.get("outputKey") or rule.get("key") or str(right)
        values.append(
            {
                "conditions": {
                    "options": {
                        "caseSensitive": True,
                        "leftValue": "",
                        "typeValidation": "loose",
                    },
                    "conditions": [
                        {
                            "id": _nid(),
                            "leftValue": _expr(left),
                            "rightValue": right,
                            "operator": {"type": "string", "operation": "equals"},
                        }
                    ],
                    "combinator": "and",
                },
                "renameOutput": True,
                "outputKey": output_key,
            }
        )
    return {
        "mode": "rules",
        "rules": {"values": values},
        "options": {"fallbackOutput": "extra" if params.get("fallback", True) else "none"},
    }


def _classifier_code(kind: str) -> str:
    if kind in EXTRA_CLASSIFIERS:
        return EXTRA_CLASSIFIERS[kind].strip()
    if kind == "lifecycle_order_reload":
        base = _classifier_code("lifecycle_order_lookup")
        return base.replace(
            "    orderLookupStatus,",
            "    orderLookupStatus,\n    versionRetries: Number(prev.versionRetries || 0) + 1,",
            1,
        )
    if kind == "validate_lifecycle_event":
        return """
const raw = $input.item.json;
const body = raw.body || raw;
const required = ['eventId','storefrontId','orderId','eventType'];
const missing = required.filter((k) => body[k] === undefined || body[k] === null || body[k] === '');
let eventStatus = 'reject';
let rejectReason = '';
// Webhook headerAuth rejects unauthenticated calls before this node; only fail closed if marked.
if (raw.authenticated === false) {
  eventStatus = 'reject';
  rejectReason = 'unauthenticated';
} else if (missing.length) {
  eventStatus = 'reject';
  rejectReason = 'missing fields: ' + missing.join(',');
} else {
  eventStatus = 'process';
}
const orderRef = String(body.storefrontId) + ':' + String(body.orderId);
const eventType = String(body.eventType || '').toUpperCase();
return {
  json: {
    ...body,
    eventStatus,
    rejectReason,
    orderRef,
    eventType,
    eventId: String(body.eventId),
  }
};
""".strip()

    if kind == "event_lookup":
        return """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || prev.status || 0);
const body = prev.body || prev;
// Only 200 and 404 are meaningful; 401/403/5xx/transport errors fail closed before any write.
let eventLookupStatus = 'failed';
if (statusCode === 404) {
  eventLookupStatus = 'absent';
} else if (statusCode === 200 && body && (body.status === 'processed' || body.decision || body.processedAt)) {
  eventLookupStatus = 'processed';
} else if (statusCode === 200 && body && body.status === 'pending') {
  eventLookupStatus = 'pending';
}
return { json: { ...prev, eventLookupStatus, eventLookupHttpStatus: statusCode || null, existingEvent: statusCode === 200 ? body : null } };
""".strip()

    if kind == "lifecycle_order_lookup":
        return """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
const body = (statusCode === 200 && prev.body) ? prev.body : {};
const order = body.order || body;
let orderLookupStatus = 'failed';
if (statusCode === 404) {
  orderLookupStatus = 'absent';
} else if (statusCode === 200 && order && (order.version !== undefined || order.orderId || order.id)) {
  orderLookupStatus = 'loaded';
}
const paymentStatus = String((order.payment && order.payment.status) || prev.paymentStatus || '').toLowerCase();
const riskResult = String((order.risk && order.risk.result) || prev.riskResult || 'approved').toLowerCase();
const orderTotal = Number((order.totals && order.totals.grandTotal) || prev.orderTotal || 0);
const currency = String(order.currency || prev.currency || 'USD').toUpperCase();
const allowSplit = Boolean(order.allowSplit !== undefined ? order.allowSplit : prev.allowSplit);
const alreadyCancelled = String(order.status || '').toLowerCase() === 'cancelled';
const orderLines = order.lines || prev.lineItems || [];
const shippedQty = Number((order.shipment && order.shipment.shippedQuantity) || 0);
const deliverableQty = Number(orderLines.reduce((s,l)=>s+Number(l.quantity||0),0));
const deliveredQty = Number((order.shipment && order.shipment.deliveredQuantity) || 0);
const recordedShipmentVersion = Number((order.shipment && order.shipment.version) || 0);
const shipment = prev.shipment || {};
const shipLines = shipment.lines || [];
const remainingByLine = {};
for (const l of orderLines) {
  const id = String(l.lineId || l.id || '');
  const ordered = Number(l.quantity || 0);
  const alreadyShipped = Number(l.shippedQuantity || 0);
  remainingByLine[id] = Math.max(0, ordered - alreadyShipped);
}
let shipmentInvalid = false;
for (const l of shipLines) {
  const id = String(l.lineId || '');
  if (!(id in remainingByLine)) { shipmentInvalid = true; break; }
  if (Number(l.quantity || 0) > remainingByLine[id]) { shipmentInvalid = true; break; }
}
const closeOrderAfterDelivery = String(shipment.status || '').toUpperCase() === 'DELIVERED'
  && (deliveredQty + Number((shipLines.reduce((s,l)=>s+Number(l.quantity||0),0)))) >= deliverableQty;
const returnItems = prev.returnItems || [];
const priorReturns = (order.returns && order.returns.lines) || [];
const deliveredByLine = {};
for (const l of orderLines) {
  deliveredByLine[String(l.lineId || l.id || '')] = Number(l.deliveredQuantity || (order.shipment && order.shipment.deliveredQuantity) || 0);
}
const priorByLine = {};
for (const l of priorReturns) {
  const id = String(l.lineId || '');
  priorByLine[id] = (priorByLine[id] || 0) + Number(l.quantity || 0);
}
let returnQtyValid = true;
const eligibleReturnItems = [];
const ineligibleReturnItems = [];
const now = Date.now();
for (const l of returnItems) {
  const id = String(l.lineId || '');
  const qty = Number(l.quantity || 0);
  const delivered = Number(deliveredByLine[id] || 0);
  const prior = Number(priorByLine[id] || 0);
  if (qty > Math.max(0, delivered - prior)) returnQtyValid = false;
  const deliveredAt = l.deliveredAt || (order.shipment && order.shipment.deliveredAt);
  const days = deliveredAt ? ((now - Date.parse(deliveredAt)) / 86400000) : 999;
  const returnable = l.returnable !== false && (orderLines.find(x => String(x.lineId||x.id||'')===id) || {}).returnable !== false;
  if (returnable && days <= 30) eligibleReturnItems.push({ lineId: id, sku: String(l.sku||''), quantity: qty });
  else ineligibleReturnItems.push({ lineId: id, sku: String(l.sku||''), quantity: qty });
}
let returnEligibility = 'mixed';
if (!returnItems.length) returnEligibility = 'none_eligible';
else if (!ineligibleReturnItems.length) returnEligibility = 'all_eligible';
else if (!eligibleReturnItems.length) returnEligibility = 'none_eligible';
return {
  json: {
    ...prev,
    orderLookupStatus,
    order,
    orderVersion: order.version,
    paymentStatus,
    riskResult,
    orderTotal,
    currency,
    allowSplit,
    alreadyCancelled,
    shippedQty,
    deliverableQty,
    deliveredQty,
    recordedShipmentVersion,
    shipmentInvalid,
    closeOrderAfterDelivery,
    returnQtyValid,
    returnEligibility,
    eligibleReturnItems,
    ineligibleReturnItems,
    highRiskOrValue: riskResult === 'high' || (currency === 'USD' && orderTotal >= 500),
  }
};
""".strip()

    if kind == "decision_result":
        return """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
const body = prev.body || {};
const code = String(body.code || body.error || body.result || '').toUpperCase();
let decisionStatus = 'failed';
if (statusCode === 409 || code.includes('VERSION')) {
  decisionStatus = 'version_conflict';
} else if (code.includes('INSUFFICIENT')) {
  decisionStatus = 'insufficient_stock';
} else if (prev.__transport_timeout__ || prev.__transport_error__ || !statusCode || statusCode >= 500) {
  // The write may have committed; recover by eventId before any other write.
  decisionStatus = 'unknown';
} else if (statusCode >= 200 && statusCode < 300 && (body.status === 'processed' || body.result || body.decision || body.replayed)) {
  decisionStatus = 'applied';
}
return { json: { ...prev, decisionStatus, decisionResult: body } };
""".strip()

    if kind == "prepare_paid_decision":
        return """
const prev = $input.item.json;
const mode = String(prev.decisionMode || 'primary');
const primary = $env.PRIMARY_WAREHOUSE_ID || 'PLACEHOLDER_PRIMARY_WAREHOUSE_ID';
const backup = $env.BACKUP_WAREHOUSE_ID || 'PLACEHOLDER_BACKUP_WAREHOUSE_ID';
const lines = (prev.lineItems || prev.canonicalLines || (prev.order && prev.order.lines) || []).map((l)=>({
  lineId: String(l.lineId || l.id || ''),
  sku: String(l.sku),
  quantity: Number(l.quantity),
}));
let actions = [];
let reason = mode;
if (mode === 'hold') {
  actions = [{ type: 'hold' }];
} else if (mode === 'payment_failure') {
  actions = [{ type: 'record_payment_failure' }];
} else if (mode === 'primary') {
  actions = [{ type: 'reserve_and_fulfill', warehouseId: primary, lines }];
} else if (mode === 'backup') {
  actions = [{ type: 'reserve_and_fulfill', warehouseId: backup, lines }];
} else if (mode === 'split') {
  const split = prev.splitAllocation || { primary: lines, backup: [] };
  actions = [];
  if ((split.primary || []).length) actions.push({ type: 'reserve_and_fulfill', warehouseId: primary, lines: split.primary });
  if ((split.backup || []).length) actions.push({ type: 'reserve_and_fulfill', warehouseId: backup, lines: split.backup });
} else if (mode === 'backorder') {
  actions = [{ type: 'backorder', lines }, { type: 'ops_alert', reason: 'backorder', affectedSkus: lines.map(l=>l.sku) }];
} else if (mode === 'manual_review') {
  actions = [{ type: 'ops_alert', reason: prev.reviewReason || 'manual_review', affectedSkus: lines.map(l=>l.sku) }];
}
return {
  json: {
    ...prev,
    decisionPayload: {
      orderRef: prev.orderRef,
      expectedOrderVersion: prev.orderVersion,
      actions,
      reason,
    },
  }
};
""".strip()

    if kind == "prepare_cancel_decision":
        return """
const prev = $input.item.json;
const mode = String(prev.cancelMode || 'full_open');
const order = prev.order || {};
const lines = order.lines || prev.lineItems || [];
let actions = [];
let reason = mode;
if (mode === 'full_open') {
  actions = [
    { type: 'cancel_quantities', lines: lines.map(l=>({ lineId: String(l.lineId||l.id||''), quantity: Number(l.quantity||0) })) },
    { type: 'release_reservation' },
  ];
} else if (mode === 'partial') {
  actions = [
    { type: 'cancel_quantities', lines: prev.unshippedLines || [] },
    { type: 'ops_alert', reason: 'partial_cancel_shipped_review', affectedSkus: (prev.shippedLines||[]).map(l=>l.sku) },
  ];
} else if (mode === 'returns_review') {
  actions = [{ type: 'ops_alert', reason: 'cancel_after_full_ship_returns_review', affectedSkus: lines.map(l=>l.sku) }];
}
return {
  json: {
    ...prev,
    decisionPayload: {
      orderRef: prev.orderRef,
      expectedOrderVersion: prev.orderVersion,
      actions,
      reason,
    },
  }
};
""".strip()

    if kind == "prepare_shipment_decision":
        return """
const prev = $input.item.json;
const shipment = prev.shipment || {};
const status = String(shipment.status || prev.shipmentStatus || '').toUpperCase();
const version = Number(shipment.version || prev.shipmentVersion || 0);
let actions = [];
let reason = status || 'shipment';
if (status === 'SHIPPED') {
  actions = [{ type: 'record_shipment', status: 'SHIPPED', version, trackingNumber: shipment.trackingNumber, lines: shipment.lines || [] }];
} else if (status === 'DELIVERED') {
  actions = [{ type: 'record_shipment', status: 'DELIVERED', version, lines: shipment.lines || [] }];
  if (prev.closeOrderAfterDelivery) actions.push({ type: 'close_order' });
} else if (status === 'DELIVERY_EXCEPTION') {
  actions = [{ type: 'ops_alert', reason: 'delivery_exception', affectedSkus: (shipment.lines||[]).map(l=>l.sku) }];
}
return {
  json: {
    ...prev,
    decisionPayload: {
      orderRef: prev.orderRef,
      expectedOrderVersion: prev.orderVersion,
      actions,
      reason,
    },
  }
};
""".strip()

    if kind == "prepare_return_decision":
        return """
const prev = $input.item.json;
const eligible = prev.eligibleReturnItems || [];
const ineligible = prev.ineligibleReturnItems || [];
const actions = [];
if (eligible.length) actions.push({ type: 'authorize_return', lines: eligible });
if (ineligible.length) actions.push({ type: 'ops_alert', reason: 'return_manual_review', affectedSkus: ineligible.map(l=>l.sku) });
if (!actions.length) actions.push({ type: 'ops_alert', reason: 'return_rejected', affectedSkus: [] });
return {
  json: {
    ...prev,
    decisionPayload: {
      orderRef: prev.orderRef,
      expectedOrderVersion: prev.orderVersion,
      actions,
      reason: prev.returnReason || 'return_request',
    },
  }
};
""".strip()

    if kind == "validate_paid_event":
        return """
const raw = $input.item.json;
const body = raw.body || raw;
const required = ['eventId','storefrontId','orderId','eventType','paymentStatus','currency','paidAt','shippingAddress','lineItems'];
const missing = required.filter((k) => body[k] === undefined || body[k] === null || body[k] === '');
const lines = Array.isArray(body.lineItems) ? body.lineItems : null;
let eventStatus = 'reject';
let rejectReason = '';
if (missing.length || !lines || lines.length === 0) {
  eventStatus = 'reject';
  rejectReason = missing.length ? ('missing fields: ' + missing.join(',')) : 'lineItems required';
} else if (String(body.paymentStatus).toLowerCase() !== 'paid') {
  eventStatus = 'ignore';
  rejectReason = 'paymentStatus is not paid';
} else if (['cancelled','canceled'].includes(String(body.eventType || '').toLowerCase())) {
  eventStatus = 'ignore';
  rejectReason = 'cancelled event';
} else {
  const badLine = lines.find((l) => !l || !l.lineId || !l.sku || !(Number(l.quantity) > 0));
  if (badLine) {
    eventStatus = 'reject';
    rejectReason = 'malformed lineItems';
  } else {
    eventStatus = 'process';
  }
}
const externalRef = String(body.storefrontId) + ':' + String(body.orderId);
const canonicalLines = (lines || []).map((l) => ({ lineId: String(l.lineId), sku: String(l.sku), quantity: Number(l.quantity) }))
  .sort((a,b) => a.lineId.localeCompare(b.lineId));
return {
  json: {
    ...body,
    eventStatus,
    rejectReason,
    externalRef,
    canonicalLines,
    affectedSkus: canonicalLines.map((l) => l.sku),
  }
};
""".strip()

    if kind == "fulfillment_lookup":
        return """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || prev.status || 0);
const body = prev.body || prev;
let fulfillmentLookupStatus = 'ambiguous';
let existing = body.order || body;
if (statusCode === 404 || prev.error === '404' || body.error === 'NOT_FOUND') {
  fulfillmentLookupStatus = 'absent';
  existing = null;
} else if (statusCode >= 500 || prev.__transport_timeout__) {
  fulfillmentLookupStatus = 'failed';
} else if (existing && (existing.fulfillmentOrderId || existing.id)) {
  const existingLines = (existing.lineItems || existing.lines || []).map((l) => ({
    lineId: String(l.lineId || l.id || ''),
    sku: String(l.sku),
    quantity: Number(l.quantity),
  })).sort((a,b) => a.lineId.localeCompare(b.lineId));
  const want = JSON.stringify(prev.canonicalLines || []);
  const got = JSON.stringify(existingLines);
  fulfillmentLookupStatus = (want === got) ? 'exists_match' : 'exists_conflict';
} else if (statusCode === 200 || statusCode === 0) {
  fulfillmentLookupStatus = 'ambiguous';
}
return { json: { ...prev, fulfillmentLookupStatus, existingFulfillment: existing } };
""".strip()

    if kind == "reservation_lookup":
        return """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || prev.status || 0);
const body = prev.body || prev;
let reservationLookupStatus = 'ambiguous';
let reservation = body.reservation || body;
if (statusCode === 404 || body.error === 'NOT_FOUND') {
  reservationLookupStatus = 'absent';
  reservation = null;
} else if (reservation && (reservation.reservationId || reservation.id)) {
  reservationLookupStatus = 'exists';
} else if (statusCode >= 500 || prev.__transport_timeout__) {
  reservationLookupStatus = 'failed';
}
return {
  json: {
    ...prev,
    reservationLookupStatus,
    reservationId: reservation ? (reservation.reservationId || reservation.id) : prev.reservationId,
    reservation,
  }
};
""".strip()

    if kind == "reservation_put":
        return """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || prev.status || 0);
const body = prev.body || prev;
let reservationPutStatus = 'failed';
let reservation = body.reservation || body;
const code = String(body.code || body.error || body.reason || '').toUpperCase();
if (code.includes('INSUFFICIENT') || statusCode === 409 && code.includes('STOCK')) {
  reservationPutStatus = 'insufficient';
} else if (reservation && (reservation.reservationId || reservation.id) && statusCode < 400) {
  reservationPutStatus = 'reserved';
} else if (statusCode === 404) {
  reservationPutStatus = 'failed';
} else if (prev.__transport_timeout__ || statusCode >= 500) {
  reservationPutStatus = 'unknown';
}
return {
  json: {
    ...prev,
    reservationPutStatus,
    reservationId: reservation ? (reservation.reservationId || reservation.id) : prev.reservationId,
    reservation,
    insufficientSkus: body.affectedSkus || body.skus || prev.affectedSkus || [],
  }
};
""".strip()

    if kind == "fulfillment_put":
        return """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || prev.status || 0);
const body = prev.body || prev;
let fulfillmentPutStatus = 'failed';
const order = body.order || body;
if (statusCode === 409) {
  fulfillmentPutStatus = 'conflict';
} else if (prev.__transport_timeout__) {
  fulfillmentPutStatus = 'unknown';
} else if (order && (order.fulfillmentOrderId || order.id) && statusCode < 400) {
  fulfillmentPutStatus = body.replayed ? 'exists' : 'created';
} else if (statusCode >= 500) {
  fulfillmentPutStatus = 'unknown';
}
return { json: { ...prev, fulfillmentPutStatus, fulfillmentOrder: order } };
""".strip()

    base = """
const norm = $('Normalize Shopify Order').item.json;
const __resp = $input.item.json || {};
const body = (__resp.body !== undefined || __resp.statusCode !== undefined) ? (__resp.body || {}) : __resp;
const errors = Array.isArray(body.errors) ? body.errors : [];
const hasErrors = errors.length > 0;
const data = body.data;
""".strip()

    if kind in {"order_lookup", "reconcile_lookup"}:
        return f"""{base}
let orderLookupStatus = 'ambiguous';
let fluentOrder = null;
if (hasErrors) {{
  orderLookupStatus = 'failed';
}} else if (data && Object.prototype.hasOwnProperty.call(data, 'order')) {{
  fluentOrder = data.order;
  orderLookupStatus = (fluentOrder && fluentOrder.id) ? 'exists' : 'absent';
}} else {{
  orderLookupStatus = 'ambiguous';
}}
return {{
  json: {{
    ...norm,
    fluentCustomerId: body.fluentCustomerId || norm.fluentCustomerId,
    orderLookupStatus,
    fluentOrder,
    graphqlErrors: errors,
  }}
}};
"""
    if kind == "customer_lookup":
        return f"""{base}
let customerLookupStatus = 'ambiguous';
let fluentCustomer = null;
const edges = (data && data.customers && Array.isArray(data.customers.edges)) ? data.customers.edges : null;
if (hasErrors) {{
  customerLookupStatus = 'failed';
}} else if (edges && edges.length > 1) {{
  customerLookupStatus = 'multiple';
}} else if (edges && edges.length === 1 && edges[0].node && edges[0].node.id) {{
  fluentCustomer = edges[0].node;
  customerLookupStatus = 'exists';
}} else if (data && Object.prototype.hasOwnProperty.call(data, 'customer')) {{
  fluentCustomer = data.customer;
  customerLookupStatus = (fluentCustomer && fluentCustomer.id) ? 'exists' : 'absent';
}} else if (edges && edges.length === 0) {{
  customerLookupStatus = 'absent';
}} else {{
  customerLookupStatus = 'ambiguous';
}}
return {{
  json: {{
    ...norm,
    customerLookupStatus,
    fluentCustomer,
    graphqlErrors: errors,
  }}
}};
"""
    if kind == "customer_create":
        return f"""{base}
let customerCreateStatus = 'failed';
let fluentCustomer = null;
const created = data && data.createCustomer;
if (hasErrors) {{
  customerCreateStatus = 'failed';
}} else if (created && created.id) {{
  customerCreateStatus = 'created';
  fluentCustomer = created;
}} else {{
  customerCreateStatus = 'ambiguous';
}}
return {{
  json: {{
    ...norm,
    customerCreateStatus,
    fluentCustomer,
    graphqlErrors: errors,
  }}
}};
"""
    if kind == "order_create":
        return f"""{base}
let orderCreateStatus = 'failed';
let fluentOrder = null;
const created = data && data.createOrder;
if (hasErrors) {{
  orderCreateStatus = 'failed';
}} else if (created && created.id) {{
  orderCreateStatus = 'created';
  fluentOrder = created;
}} else {{
  orderCreateStatus = 'ambiguous';
}}
return {{
  json: {{
    ...norm,
    fluentCustomerId: $json.fluentCustomerId || norm.fluentCustomerId,
    orderCreateStatus,
    fluentOrder,
    graphqlErrors: errors,
  }}
}};
"""
    return "return { json: $input.item.json };"


def _contract_http_params(cap: Capability, params: dict[str, Any]) -> dict[str, Any]:
    """HTTP Request built only from what the contract declares (URL, body or GraphQL document)."""
    method = (cap.method or "POST").upper()
    out: dict[str, Any] = {
        "method": method,
        "url": cap.extras["url"],
        "authentication": "genericCredentialType",
        "genericAuthType": "httpHeaderAuth",
        "sendHeaders": True,
        "headerParameters": {"parameters": [{"name": "Content-Type", "value": "application/json"}]},
        "options": {
            "timeout": 60000,
            "response": {"response": {"fullResponse": True, "neverError": True}},
        },
    }
    gql = cap.extras.get("graphql")
    if gql:
        variables = params.get("graphql_variables") or gql.get("variables") or "{}"
        out["sendBody"] = True
        out["specifyBody"] = "json"
        out["jsonBody"] = "={{ ({ query: " + json.dumps(gql["query"]) + ", variables: " + variables + " }) }}"
    elif method in {"POST", "PUT", "PATCH"}:
        out["sendBody"] = True
        out["specifyBody"] = "json"
        out["jsonBody"] = cap.extras.get("body") or "={{ $json }}"
    return out


def _http_params(step: PlanStep, cap: Capability | None, params: dict[str, Any]) -> dict[str, Any]:
    if cap and cap.extras.get("url"):
        return _contract_http_params(cap, params)
    method = params.get("method") or (cap.method if cap and cap.method else "POST")
    url = params.get("url")
    if not url and cap and cap.path:
        base = _base_url_for(cap.integration)
        if base.startswith("={{") and base.endswith("}}"):
            inner = base[3:-2].strip()
            # Fluent GraphQL URL is already the full endpoint — do not append /graphql again.
            if cap.integration == "fluent_commerce" or cap.path == "/graphql":
                url = base
            else:
                url = "={{ (" + inner + ") + " + _path_expr(cap.path) + " }}"
        else:
            url = f"{base.rstrip('/')}{cap.path}"
    if not url:
        url = "={{ $env.PLACEHOLDER_API_URL }}"

    # Normalize Fluent URL: always env FLUENT_GRAPHQL_URL with host placeholder fallback.
    if step.operation_ref and step.operation_ref.startswith("fluent."):
        url = "={{ $env.FLUENT_GRAPHQL_URL || 'https://PLACEHOLDER_FLUENT_HOST/graphql' }}"

    demo_url = _demo_http_url(step, params)
    if demo_url:
        url = demo_url
    elif cap and cap.path and (step.operation_ref or "").split(".")[0] in CONTRACT_BASE_ENV:
        # Model-supplied URLs are never trusted for contract ops; derive from the contract path.
        url = _contract_url(step.operation_ref or "", cap.path, params.get("pathParams") or {})
    if cap and cap.method and (step.operation_ref or "").split(".")[0] in CONTRACT_BASE_ENV:
        method = cap.method

    out: dict[str, Any] = {
        "method": method,
        "url": _expr(url) if isinstance(url, str) else url,
        "authentication": "genericCredentialType",
        "genericAuthType": "httpHeaderAuth",
        "sendHeaders": True,
        "headerParameters": {
            "parameters": [
                {"name": "Content-Type", "value": "application/json"},
            ]
        },
        "options": {
            "timeout": 60000,
            "response": {"response": {"fullResponse": True, "neverError": True}},
        },
    }

    if step.operation_ref in {
        "inventory.get_reservation",
        "inventory.put_reservation",
        "fulfillment.get_order",
        "fulfillment.put_order",
        "ops.put_alert",
        "order_service.get_order",
        "order_service.get_event",
        "order_service.put_decision",
        "custom_rest.get_product",
        "custom_rest.put_publish_request",
    } or (step.operation_ref or "").split(".")[0] in CONTRACT_BASE_ENV:
        demo_body = params.get("body") or _demo_http_body(step, params)
        if params.get("body") == "publish_readiness":
            demo_body = _demo_http_body(step, params)
        if method in {"POST", "PUT", "PATCH"}:
            out["sendBody"] = True
            out["specifyBody"] = "json"
            out["jsonBody"] = demo_body or "={{ $json }}"
        return out

    if (
        step.kind == "graphql"
        or (cap and "graphql" in (cap.trigger_or_operation or "").lower())
        or params.get("query")
        or (step.operation_ref or "").startswith("fluent.")
    ):
        query = params.get("query") or _default_graphql(step.operation_ref)
        out["sendBody"] = True
        out["specifyBody"] = "json"
        out["jsonBody"] = (
            "={{({ query: "
            + _js_string(query)
            + ", variables: "
            + _graphql_variables_expr(step)
            + " })}}"
        )
        return out

    if method in {"POST", "PUT", "PATCH"}:
        out["sendBody"] = True
        out["specifyBody"] = "json"
        if step.operation_ref == "algolia.upsert_object":
            out["jsonBody"] = "={{ $json }}"
            out["headerParameters"] = {
                "parameters": [
                    {"name": "Content-Type", "value": "application/json"},
                    {
                        "name": "X-Algolia-Application-Id",
                        "value": "={{ $env.ALGOLIA_APP_ID || 'PLACEHOLDER_ALGOLIA_APP_ID' }}",
                    },
                    {
                        "name": "X-Algolia-API-Key",
                        "value": "={{ $env.ALGOLIA_API_KEY || 'PLACEHOLDER_ALGOLIA_API_KEY' }}",
                    },
                ]
            }
        elif step.operation_ref == "openoms.create_order":
            out["jsonBody"] = (
                "={{({ external_id: $json.externalOrderId || $json.id, "
                "items: $json.items || [] })}}"
            )
        elif step.operation_ref == "private_oms.create_order":
            out["jsonBody"] = "={{ $json }}"
        else:
            out["jsonBody"] = "={{ $json }}"
    return out


def _default_graphql(op_ref: str | None) -> str:
    mapping = {
        "fluent.order_by_ref": "query ($ref: String!) { order(ref: $ref) { id ref status } }",
        "fluent.get_customer": (
            "query ($customerRef: String!) { "
            "customer(ref: $customerRef) { id ref username primaryEmail } "
            "customers(ref: $customerRef) { edges { node { id ref username primaryEmail } } } "
            "}"
        ),
        "fluent.create_customer": (
            "mutation ($input: CreateCustomerInput!) { createCustomer(input: $input) { id ref username } }"
        ),
        "fluent.create_order": (
            "mutation ($input: CreateOrderInput!) { createOrder(input: $input) { id ref status } }"
        ),
    }
    return mapping.get(op_ref or "", "query { __typename }")


def _graphql_variables_expr(step: PlanStep) -> str:
    if step.operation_ref == "fluent.order_by_ref":
        # Prefer scoped external ref; fall back for first lookup after normalize.
        return (
            "{ ref: String($json.externalOrderRef || "
            "$('Normalize Shopify Order').item.json.externalOrderRef) }"
        )
    if step.operation_ref == "fluent.get_customer":
        return "{ customerRef: String($('Normalize Shopify Order').item.json.customerRef) }"
    if step.operation_ref == "fluent.create_customer":
        return (
            "{ input: { username: $('Normalize Shopify Order').item.json.customerRef, "
            "primaryEmail: $('Normalize Shopify Order').item.json.customerEmail, "
            "retailer: { id: $('Normalize Shopify Order').item.json.fluentRetailerId } } }"
        )
    if step.operation_ref == "fluent.create_order":
        return (
            "{ input: { ref: String($json.externalOrderRef || "
            "$('Normalize Shopify Order').item.json.externalOrderRef), "
            "type: ($json.fluentOrderType || $('Normalize Shopify Order').item.json.fluentOrderType), "
            "retailer: { id: ($json.fluentRetailerId || $('Normalize Shopify Order').item.json.fluentRetailerId) }, "
            "customer: { id: $json.fluentCustomerId }, "
            "items: ($json.fluentItems || [{ ref: 'line-1', productRef: 'PLACEHOLDER_PRODUCT_REF', quantity: 1 }]) } }"
        )
    return "{}"


def _demo_http_url(step: PlanStep, params: dict[str, Any]) -> str | None:
    ref = step.operation_ref or ""
    if ref == "order_service.get_order":
        return (
            "={{ ($env.ORDER_SERVICE_BASE_URL || 'https://PLACEHOLDER_ORDER_SERVICE_BASE_URL') "
            "+ '/orders/' + encodeURIComponent($json.orderRef) }}"
        )
    if ref == "order_service.get_event":
        return (
            "={{ ($env.ORDER_SERVICE_BASE_URL || 'https://PLACEHOLDER_ORDER_SERVICE_BASE_URL') "
            "+ '/events/' + encodeURIComponent($json.eventId) }}"
        )
    if ref == "order_service.put_decision":
        return (
            "={{ ($env.ORDER_SERVICE_BASE_URL || 'https://PLACEHOLDER_ORDER_SERVICE_BASE_URL') "
            "+ '/events/' + encodeURIComponent($json.eventId) + '/decision' }}"
        )
    if ref == "inventory.get_reservation":
        return (
            "={{ ($env.INVENTORY_BASE_URL || 'https://PLACEHOLDER_INVENTORY_BASE_URL') "
            "+ '/reservations/' + encodeURIComponent($json.externalRef) }}"
        )
    if ref == "inventory.put_reservation":
        return (
            "={{ ($env.INVENTORY_BASE_URL || 'https://PLACEHOLDER_INVENTORY_BASE_URL') "
            "+ '/reservations/' + encodeURIComponent($json.externalRef) }}"
        )
    if ref == "fulfillment.get_order":
        return (
            "={{ ($env.FULFILLMENT_BASE_URL || 'https://PLACEHOLDER_FULFILLMENT_BASE_URL') "
            "+ '/orders/' + encodeURIComponent($json.externalRef) }}"
        )
    if ref == "fulfillment.put_order":
        return (
            "={{ ($env.FULFILLMENT_BASE_URL || 'https://PLACEHOLDER_FULFILLMENT_BASE_URL') "
            "+ '/orders/' + encodeURIComponent($json.externalRef) }}"
        )
    if ref == "ops.put_alert":
        reason = params.get("alertReason") or "ops"
        return (
            "={{ ($env.OPS_BASE_URL || 'https://PLACEHOLDER_OPS_BASE_URL') "
            f"+ '/alerts/' + encodeURIComponent($json.externalRef + ':{reason}') }}"
        )
    if ref == "custom_rest.get_product":
        return (
            "={{ ($env.CUSTOM_REST_BASE_URL || 'https://PLACEHOLDER_CUSTOM_REST_BASE_URL') "
            "+ '/products/' + encodeURIComponent(String($json.productId || '')) }}"
        )
    if ref == "custom_rest.put_publish_request":
        return (
            "={{ ($env.CUSTOM_REST_BASE_URL || 'https://PLACEHOLDER_CUSTOM_REST_BASE_URL') "
            "+ '/publish-requests/' + encodeURIComponent(String($json.requestId || '')) }}"
        )
    return None


def _path_expr(path: str) -> str:
    """'/v2/members/{email}' → "'/v2/members/' + encodeURIComponent(String($json.email ?? ''))"."""
    parts = []
    for piece in re.split(r"(\{[^}]+\})", path):
        if not piece:
            continue
        if piece.startswith("{"):
            parts.append(f"encodeURIComponent(String($json.{piece[1:-1]} ?? ''))")
        else:
            parts.append("'" + piece.replace("'", "\\'") + "'")
    return " + ".join(parts) or "''"


def _contract_url(op_ref: str, path: str, path_params: dict[str, str]) -> str:
    import re

    env = CONTRACT_BASE_ENV[op_ref.split(".")[0]]
    pieces = re.split(r"(\{[^}]+\})", path)
    js = []
    for piece in pieces:
        if not piece:
            continue
        if piece.startswith("{") and piece.endswith("}"):
            name = piece[1:-1]
            src = path_params.get(name) or f"$json.{name}"
            js.append(f"encodeURIComponent(String({src}))")
        else:
            js.append(json.dumps(piece).replace('"', "'"))
    return (
        f"={{{{ ($env.{env} || 'https://PLACEHOLDER_{env}') + "
        + " + ".join(js)
        + " }}"
    )


def _demo_http_body(step: PlanStep, params: dict[str, Any]) -> str | None:
    ref = step.operation_ref or ""
    if ref == "order_service.put_decision":
        return "={{ $json.decisionPayload }}"
    if ref == "inventory.put_reservation":
        env_name = params.get("warehouseEnv") or "PRIMARY_WAREHOUSE_ID"
        placeholder = params.get("warehousePlaceholder") or "PLACEHOLDER_PRIMARY_WAREHOUSE_ID"
        return (
            "={{({ warehouseId: ($env."
            + env_name
            + " || '"
            + placeholder
            + "'), lines: ($json.canonicalLines || []).map(l => ({ sku: l.sku, quantity: l.quantity })) })}}"
        )
    if ref == "fulfillment.put_order":
        return (
            "={{({ reservationId: $json.reservationId, shippingAddress: $json.shippingAddress, "
            "currency: $json.currency, lineItems: $json.canonicalLines })}}"
        )
    if ref == "ops.put_alert" and params.get("alertBody") == "stream":
        reason = params.get("alertReason") or "stream_exception"
        return (
            "={{({ stream: $json.stream, eventType: $json.eventType, eventId: $json.eventId, "
            "reason: '" + reason + "', detail: $json.exceptionDetail || null })}}"
        )
    if ref == "ops.put_alert" and params.get("alertBody") == "inventory_diff":
        return (
            "={{({ reason: 'inventory_difference', sku: $json.sku, warehouseA: $json.warehouseA, "
            "warehouseB: $json.warehouseB, availableA: $json.availableA, availableB: $json.availableB, "
            "difference: $json.difference, threshold: $json.threshold })}}"
        )
    if ref == "ops.put_alert":
        reason = params.get("alertReason") or "ops"
        return (
            "={{({ storefrontId: $json.storefrontId, orderId: $json.orderId, reason: '"
            + reason
            + "', affectedSkus: ($json.insufficientSkus || $json.affectedSkus || []), "
            "externalRef: $json.externalRef })}}"
        )
    if ref == "custom_rest.put_publish_request" or params.get("body") == "publish_readiness":
        return (
            "={{({ requestId: $json.requestId, productId: $json.productId, "
            "status: $json.readinessStatus, issues: $json.issues || [], "
            "ready: !!$json.ready, checkedAt: $json.checkedAt, publication: 'manual' })}}"
        )
    return None


def _base_url_for(integration: str) -> str:
    mapping = {
        "medusa": "={{ $env.MEDUSA_ADMIN_URL || 'https://PLACEHOLDER_MEDUSA_ADMIN_URL' }}",
        "openoms": "={{ $env.OPENOMS_URL || 'https://PLACEHOLDER_OPENOMS_URL' }}",
        "algolia": "={{ 'https://' + ($env.ALGOLIA_APP_ID || 'PLACEHOLDER_ALGOLIA_APP_ID') + '-dsn.algolia.net' }}",
        "ibm_sterling_oms": "={{ $env.STERLING_BASE_URL || 'https://PLACEHOLDER_STERLING_BASE_URL' }}",
        "hcl_commerce": "={{ $env.HCL_HOST || 'https://PLACEHOLDER_HCL_HOST' }}",
        "private_oms": "={{ $env.PRIVATE_OMS_URL || 'https://PLACEHOLDER_PRIVATE_OMS_URL' }}",
        "fluent_commerce": "={{ $env.FLUENT_GRAPHQL_URL || 'https://PLACEHOLDER_FLUENT_HOST/graphql' }}",
    }
    if integration in mapping:
        return mapping[integration]
    env = re.sub(r"[^A-Z0-9]+", "_", integration.upper()).strip("_") + "_BASE_URL"
    return "={{ $env." + env + " || 'https://PLACEHOLDER_" + env + "' }}"


def _default_node_type(step: PlanStep) -> str:
    if step.kind == "trigger":
        return "n8n-nodes-base.webhook"
    if step.kind == "if":
        return "n8n-nodes-base.if"
    if step.kind == "switch":
        return "n8n-nodes-base.switch"
    if step.kind == "set":
        return "n8n-nodes-base.set"
    if step.kind == "respond":
        return "n8n-nodes-base.respondToWebhook"
    if step.kind in {"noop", "review"}:
        return "n8n-nodes-base.noOp"
    if step.kind == "fail":
        return "n8n-nodes-base.stopAndError"
    if step.kind == "code":
        return "n8n-nodes-base.code"
    return "n8n-nodes-base.httpRequest"


def _version(registry: Registry, node_type: str, default: float | int) -> float | int:
    node = registry.nodes.get(node_type)
    if node:
        return node.type_version
    versions = registry.baseline.get("node_versions") or {}
    return versions.get(node_type, default)


def _connect(
    connections: dict[str, Any],
    src: str,
    dst: str,
    *,
    output_index: int = 0,
) -> None:
    entry = connections.setdefault(src, {"main": []})
    main = entry["main"]
    while len(main) <= output_index:
        main.append([])
    # Avoid duplicate links
    link = {"node": dst, "type": "main", "index": 0}
    if link not in main[output_index]:
        main[output_index].append(link)


def _nid() -> str:
    return str(uuid.uuid4())


def _expr(value: str) -> str:
    if value.startswith("="):
        return value
    if "{{" in value:
        return "=" + value
    return value


def _js_string(value: str) -> str:
    return json.dumps(value)


def reachable_write_nodes(workflow: dict[str, Any], start_name: str) -> set[str]:
    """BFS from start_name over connections; return write node names reached."""
    graph: dict[str, list[str]] = {}
    for src, spec in (workflow.get("connections") or {}).items():
        targets: list[str] = []
        for branch in (spec or {}).get("main") or []:
            for link in branch or []:
                targets.append(link["node"])
        graph[src] = targets
    seen: set[str] = set()
    stack = [start_name]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for nxt in graph.get(cur, []):
            stack.append(nxt)
    return {n for n in seen if n in WRITE_NODE_NAMES}
