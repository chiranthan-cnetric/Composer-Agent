from __future__ import annotations

from agent_composer.llm.plan_builder import PlanBuilder
from agent_composer.schemas import PlanStep, WorkflowPlan


def build_oms_paid_order_plan() -> WorkflowPlan:
    b = PlanBuilder()
    b.code("validate", "Validate Paid Order Event", "validate_oms_paid", "event_ok")
    b.if_("event_ok", "Paid And Well-Formed?", "={{ $json.eventStatus === 'process' }}", "get_order", "reject")
    b.end("reject", "Reject Or Ignore Event", review=True)

    b.http("get_order", "Lookup Order In OMS", "oms.get_order", "classify_order")
    b.code("classify_order", "Classify Order Lookup", "oms_order_lookup", "order_switch")
    b.switch(
        "order_switch",
        "Order Already Exists?",
        "={{ $json.orderLookupStatus }}",
        [("exists", "duplicate_end"), ("absent", "get_customer")],
        "review_order_lookup",
    )
    b.end("duplicate_end", "Duplicate Paid Order End Without Writes")
    b.end("review_order_lookup", "Review Order Lookup Failure", review=True)

    b.http("get_customer", "Lookup Customer In OMS", "oms.find_customer", "classify_customer")
    b.code("classify_customer", "Classify Customer Lookup", "oms_customer_lookup", "customer_switch")
    b.switch(
        "customer_switch",
        "Customer Decision",
        "={{ $json.customerLookupStatus }}",
        [("exists", "create_order"), ("absent", "create_customer")],
        "review_customer_lookup",
    )
    b.end("review_customer_lookup", "Review Customer Lookup Failure", review=True)

    b.http(
        "create_customer",
        "Create Customer In OMS",
        "oms.create_customer",
        "classify_customer_create",
        body="={{({ customerRef: $json.customerRef, email: $json.customerEmail, storefrontId: $json.storefrontId })}}",
    )
    b.code("classify_customer_create", "Classify Customer Create", "oms_customer_create", "customer_created")
    b.if_(
        "customer_created",
        "Customer Created?",
        "={{ $json.customerCreateStatus === 'created' }}",
        "create_order",
        "review_customer_create",
    )
    b.end("review_customer_create", "Review Customer Create Failure", review=True)

    b.http(
        "create_order",
        "Create Order In OMS",
        "oms.create_order",
        "classify_order_create",
        body="={{({ orderRef: $json.orderRef, customerId: $json.customerId, lineItems: $json.lineItems, sourceEventId: $json.eventId })}}",
    )
    b.code("classify_order_create", "Classify Order Create", "oms_order_create", "order_created")
    b.if_(
        "order_created",
        "Order Created?",
        "={{ $json.orderCreateStatus === 'created' }}",
        "created_end",
        "order_unknown",
    )
    b.end("created_end", "Order Created")
    b.if_(
        "order_unknown",
        "Create Outcome Unknown?",
        "={{ $json.orderCreateStatus === 'unknown' }}",
        "reconcile_order",
        "review_order_create",
    )
    b.http("reconcile_order", "Reconcile Order After Unknown Create", "oms.get_order", "classify_reconcile")
    b.code("classify_reconcile", "Classify Order Reconcile", "oms_order_lookup", "reconcile_found")
    b.if_(
        "reconcile_found",
        "Order Found After Timeout?",
        "={{ $json.orderLookupStatus === 'exists' }}",
        "reconciled_end",
        "review_order_create",
    )
    b.end("reconciled_end", "Order Reconciled After Timeout")
    b.end("review_order_create", "Review Order Create Failure", review=True)

    return WorkflowPlan(
        name="Paid Order To OMS With Customer Resolution",
        summary=(
            "Paid-order webhook → OMS order lookup (exists → end without writes) → customer "
            "lookup → reuse or create customer → create order once per orderRef."
        ),
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Paid Order Webhook",
            operation_ref="oms.paid_order_webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={"httpMethod": "POST", "path": "oms-order-paid", "authentication": "headerAuth"},
            on_error="stop",
            next="validate",
        ),
        steps=b.steps,
        branches=b.branches,
        operation_refs=[
            "oms.paid_order_webhook",
            "oms.get_order",
            "oms.find_customer",
            "oms.create_customer",
            "oms.create_order",
        ],
        placeholders=["OMS_BASE_URL", "PLACEHOLDER_WEBHOOK_HEADER_AUTH", "PLACEHOLDER_OMS_HEADER_AUTH"],
        setup_notes=[
            "Leave inactive on import; bind webhook header auth and OMS httpHeaderAuth.",
            "Env: OMS_BASE_URL.",
            "orderRef = storefrontId:orderId; customerRef = storefrontId:lowercased email.",
            "Existing order → 'Duplicate Paid Order End Without Writes' (no customer or order writes).",
            "Order create is not blind-retried; an unknown outcome reconciles with GET /orders/{orderRef}.",
            "Synthetic tests: duplicate paid event; new order + existing customer; new order + new customer; create timeout.",
        ],
        idempotency="OMS PUT /orders/{orderRef} creates once per orderRef; replay returns existing.",
        guarantees=[
            "duplicate paid event performs zero customer and order writes",
            "existing customer is reused (zero customer creates)",
        ],
    )
