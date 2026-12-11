"""Medusa Order → Get preview: validate orderId, lookup, reply 200/400/502."""

from __future__ import annotations

from agent_composer.llm.plan_builder import PlanBuilder
from agent_composer.schemas import PlanStep, WorkflowPlan

CLASSIFY_ORDER_JS = """
const prev = $input.item.json || {};
const original = $('Read Webhook Body').item.json || {};
const body = (prev.body !== undefined || prev.statusCode !== undefined) ? (prev.body || {}) : prev;
const order = body.order || (body.id ? body : null) || prev.order || null;
const err = prev.error || (Array.isArray(body.errors) && body.errors.length) || prev.__transport_error__;
const statusCode = Number(prev.statusCode || 0);
let lookupStatus = 'failed';
if (!err && order && (order.id || order.items) && (statusCode === 0 || (statusCode >= 200 && statusCode < 300))) {
  lookupStatus = 'ok';
}
return {
  json: {
    ...original,
    ...prev,
    orderId: original.orderId || prev.orderId || (order && order.id) || null,
    order,
    total: order && (order.total ?? order.total_cents ?? null),
    items: (order && (order.items || order.line_items)) || [],
    lookupStatus,
  },
};
""".strip()


def build_medusa_order_lookup_plan() -> WorkflowPlan:
    b = PlanBuilder()
    b.add(
        "read_body",
        "code",
        "Read Webhook Body",
        parameters={
            "jsCode": (
                "const j = $input.item.json || {};\n"
                "const body = j.body || j;\n"
                "const orderId = String(body.orderId ?? body.order_id ?? '').trim();\n"
                "return { json: { orderId, simulateFailure: !!body.simulateFailure } };"
            )
        },
        next="order_id_present",
    )
    b.if_(
        "order_id_present",
        "Order ID Present?",
        "={{ !!$json.orderId }}",
        "get_order",
        "invalid_input",
    )
    b.http(
        "get_order",
        "Medusa Order Get",
        "medusa.admin_get_order",
        "classify_order",
        orderId="={{ $json.orderId }}",
    )
    b.add(
        "classify_order",
        "code",
        "Classify Order Lookup",
        parameters={"jsCode": CLASSIFY_ORDER_JS},
        next="lookup_ok",
    )
    b.if_(
        "lookup_ok",
        "Order Lookup OK?",
        "={{ $json.lookupStatus === 'ok' }}",
        "respond_ok",
        "lookup_failure",
    )
    for step_id, title, response, status in (
        (
            "respond_ok",
            "Respond Order Found",
            "={{ ({ orderId: $json.orderId, total: $json.total, items: $json.items }) }}",
            200,
        ),
        (
            "invalid_input",
            "Respond Invalid Order ID",
            "={{ ({ error: 'invalid_input', fields: ['orderId'] }) }}",
            400,
        ),
        (
            "lookup_failure",
            "Respond Lookup Failure",
            "={{ ({ error: 'lookup_failed', platform: 'Medusa' }) }}",
            502,
        ),
    ):
        b.add(
            step_id,
            "respond",
            title,
            parameters={
                "respondWith": "json",
                "responseBody": response,
                "options": {"responseCode": status},
            },
        )

    return WorkflowPlan(
        name="Medusa Order Lookup Preview",
        summary=(
            "Authenticated webhook receives orderId, looks up the order with Medusa "
            "Order → Get, and returns orderId, total, and items (or HTTP 400 / 502)."
        ),
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Order Lookup Webhook",
            operation_ref="core.webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={
                "httpMethod": "POST",
                "path": "medusa-order-lookup",
                "authentication": "headerAuth",
                "responseMode": "responseNode",
            },
            on_error="stop",
            next="read_body",
        ),
        steps=b.steps,
        branches=b.branches,
        operation_refs=["core.webhook", "medusa.admin_get_order"],
        placeholders=["PLACEHOLDER_MEDUSA_API"],
        setup_notes=[
            "Install @blackswampai/n8n-nodes-medusa and bind medusaApi before activating.",
            "Workflow is exported inactive; leave webhook credential unbound for the draft.",
        ],
        guarantees=["blank orderId never calls Medusa", "lookup failure returns HTTP 502"],
        revision=1,
        required_outcomes=["validate orderId", "Medusa Order Get", "respond caller"],
    )
