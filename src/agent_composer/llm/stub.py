from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agent_composer.llm.order_lifecycle_plan import build_order_lifecycle_plan
from agent_composer.llm.paid_fulfillment_plan import build_paid_fulfillment_plan
from agent_composer.llm.shopify_fluent_plan import build_shopify_fluent_plan
from agent_composer.llm.inventory_compare_plan import build_inventory_compare_plan
from agent_composer.llm.oms_paid_plan import build_oms_paid_order_plan
from agent_composer.llm.stream_router_plan import build_stream_router_plan
from agent_composer.schemas import (
    ClarificationResult,
    FieldMapping,
    PlanStep,
    WorkflowPlan,
)


class StubPlanner:
    """Deterministic planner for tests and offline demo generation."""

    def __init__(self, fixture_dir: Path | None = None) -> None:
        self.fixture_dir = fixture_dir

    def plan(
        self,
        request: str,
        context: str,
        *,
        correction_errors: list[str] | None = None,
    ) -> WorkflowPlan | ClarificationResult:
        text = request.lower()
        if correction_errors:
            # Correction path: if previous plan had invent-ops, still refuse.
            if any("unknown operation" in e.lower() for e in correction_errors):
                return ClarificationResult(
                    question="Which verified operation should replace the invented one?",
                    missing_contract="operation_ref",
                    reason="; ".join(correction_errors),
                )

        if re.search(r"\binvent(ed|s)?\b|\bteleport|\bmade-up\b", text):
            return ClarificationResult(
                question="That operation is not in the verified registry. Provide a documented API operation or local contract file.",
                missing_contract="unknown_operation",
                reason="Request references an unverified/invented capability",
            )

        if "ambiguous" in text or ("sync orders" in text and "which" not in text and "shopify" not in text and "medusa" not in text):
            if "shopify or medusa" not in text and "from shopify" not in text and "from medusa" not in text:
                if re.search(r"\bsync orders\b", text) and "fluent" not in text and "openoms" not in text:
                    return ClarificationResult(
                        question="Which source platform emits the order event (Shopify orders/paid, Medusa order.placed, or commercetools Subscription)?",
                        missing_contract="trigger_event",
                        reason="Source platform/event is ambiguous",
                    )

        if "algolia" in text:
            return _algolia_plan()
        if "commercetools" in text or "commerce tools" in text:
            return _commercetools_plan()
        if "shopify" in text and ("fluent" in text or "paid" in text):
            if "orders/create" in text or "order is created" in text or "order created" in text:
                if "paid" not in text:
                    return ClarificationResult(
                        question="Should this workflow run on Shopify orders/paid (payment captured) or orders/create (order created, possibly unpaid)?",
                        missing_contract="shopify.orders_paid",
                        reason="Shopify order-created vs order-paid distinction is required",
                    )
            return _shopify_fluent_plan()
        if "medusa" in text and ("openoms" in text or "open oms" in text):
            return _medusa_openoms_plan()
        if "sterling" in text:
            return _sterling_plan()
        if "hcl" in text and "inventory" in text:
            return _hcl_inventory_plan()
        if "vendura" in text:
            return ClarificationResult(
                question="Provide the target Vendura.js deployment event schema or local contract for the order/checkout event to forward into n8n.",
                missing_contract="vendura.event_forwarding",
                reason="Vendura.js public coverage is partial; deployment routes/events required",
            )
        if "local contract" in text or "openapi" in text or "private service" in text:
            if "custom.private" in context or "private_oms" in context or "PrivateOMS" in context:
                return _local_contract_plan()
            return ClarificationResult(
                question="Provide a local OpenAPI JSON or structured integration contract for the private service.",
                missing_contract="local_contract",
                reason="Private/unfamiliar service requires a supplied contract",
            )

        from agent_composer.planning.intent import (
            score_inventory_compare_intent,
            score_oms_paid_intent,
            score_order_lifecycle_intent,
            score_paid_fulfillment_intent,
            score_stream_router_intent,
        )

        # Capability-first recipes (lifecycle before paid-only)
        life = score_order_lifecycle_intent(text)
        paid = score_paid_fulfillment_intent(text)
        if life.score >= 8 and life.score >= paid.score:
            return build_order_lifecycle_plan()
        if paid.score >= 6:
            return build_paid_fulfillment_plan()
        if life.score >= 6:
            return build_order_lifecycle_plan()

        intents = [
            score_stream_router_intent(text),
            score_inventory_compare_intent(text),
            score_oms_paid_intent(text),
        ]
        best = max(intents, key=lambda m: m.score)
        if best.score >= 6:
            if best.kind == "stream_router":
                return build_stream_router_plan(_contract_streams())
            if best.kind == "inventory_compare":
                return build_inventory_compare_plan()
            return build_oms_paid_order_plan()

        # Fixture override by keyword file
        if self.fixture_dir:
            path = self.fixture_dir / "default_plan.json"
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                return WorkflowPlan.model_validate(data)

        return ClarificationResult(
            question="Which verified platforms and operations should this automation use?",
            missing_contract="platform_selection",
            reason="Could not map the request to seeded contracts",
        )


def _contract_streams() -> dict[str, list[str]]:
    import yaml

    from agent_composer.config import DATA_DIR

    path = DATA_DIR / "contracts" / "demo_streams.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return raw.get("streams") or {}


def _shopify_fluent_plan() -> WorkflowPlan:
    return build_shopify_fluent_plan()


def _medusa_openoms_plan() -> WorkflowPlan:
    return WorkflowPlan(
        name="Medusa Order Placed to OpenOMS",
        summary="Receive Medusa order.placed via authenticated webhook, fetch Admin order, create OpenOMS order.",
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Medusa Order Placed Webhook",
            operation_ref="medusa.order_placed_webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={
                "httpMethod": "POST",
                "path": "medusa-order-placed",
                "authentication": "headerAuth",
            },
        ),
        steps=[
            PlanStep(
                id="fetch_order",
                kind="http",
                title="Medusa Get Order",
                operation_ref="medusa.admin_get_order",
                node_type="n8n-nodes-base.httpRequest",
                next="map_fields",
            ),
            PlanStep(
                id="map_fields",
                kind="set",
                title="Map Verified Fields",
                node_type="n8n-nodes-base.set",
                mappings=[
                    FieldMapping(target="externalOrderId", source="={{ $json.id }}"),
                ],
                next="create_openoms",
            ),
            PlanStep(
                id="create_openoms",
                kind="http",
                title="OpenOMS Create Order",
                operation_ref="openoms.create_order",
                node_type="n8n-nodes-base.httpRequest",
                on_error="retry",
            ),
        ],
        operation_refs=[
            "medusa.order_placed_webhook",
            "medusa.admin_get_order",
            "openoms.create_order",
        ],
        placeholders=["PLACEHOLDER_MEDUSA_ADMIN_URL", "PLACEHOLDER_OPENOMS_URL", "httpHeaderAuth"],
        setup_notes=[
            "Medusa has no native n8n trigger. Deploy a subscriber for order.placed that POSTs to this webhook with shared header auth.",
            "Event payload provides order id only; Admin GET loads verified fields before OpenOMS write.",
        ],
        idempotency="OpenOMS external reference placeholder; configure if deployment supports idempotent create",
    )


def _commercetools_plan() -> WorkflowPlan:
    return WorkflowPlan(
        name="commercetools Order Event from SQS",
        summary="Consume commercetools Subscription notifications from Amazon SQS and extract the order reference.",
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="AWS SQS Trigger",
            operation_ref="commercetools.order_subscription_sqs",
            node_type="n8n-nodes-base.awsSqsTrigger",
            parameters={"queueUrl": "={{ $env.CTP_SQS_QUEUE_URL || 'PLACEHOLDER_SQS_QUEUE_URL' }}"},
        ),
        steps=[
            PlanStep(
                id="extract",
                kind="set",
                title="Extract Order Reference",
                node_type="n8n-nodes-base.set",
                mappings=[
                    FieldMapping(target="orderId", source="={{ $json.resource.id }}"),
                    FieldMapping(target="projectKey", source="={{ $json.projectKey }}"),
                    FieldMapping(target="sequenceNumber", source="={{ $json.sequenceNumber }}"),
                ],
            )
        ],
        operation_refs=["commercetools.order_subscription_sqs"],
        placeholders=["PLACEHOLDER_SQS_QUEUE_URL", "aws"],
        setup_notes=[
            "Create a commercetools Subscription with SQSDestination and messages resourceTypeId=order.",
            "At-least-once delivery: dedupe with resource.id + sequenceNumber.",
        ],
    )


def _algolia_plan() -> WorkflowPlan:
    return WorkflowPlan(
        name="Algolia Product Upsert",
        summary="Upsert a product search record with a stable objectID into a configurable index.",
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Catalog Change Webhook",
            operation_ref="core.webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={"httpMethod": "POST", "path": "catalog-product-changed", "authentication": "headerAuth"},
        ),
        steps=[
            PlanStep(
                id="upsert",
                kind="http",
                title="Algolia Upsert Product",
                operation_ref="algolia.upsert_object",
                node_type="n8n-nodes-base.httpRequest",
                parameters={
                    "method": "PUT",
                    "url": "=https://{{ $env.ALGOLIA_APP_ID }}-dsn.algolia.net/1/indexes/{{ $env.ALGOLIA_INDEX_NAME || 'PLACEHOLDER_ALGOLIA_INDEX' }}/{{ $json.objectID }}",
                },
                on_error="retry",
            )
        ],
        operation_refs=["algolia.upsert_object"],
        placeholders=["PLACEHOLDER_ALGOLIA_INDEX", "ALGOLIA_APP_ID", "X-Algolia-API-Key"],
        setup_notes=["Index name is configurable via ALGOLIA_INDEX_NAME / PLACEHOLDER_ALGOLIA_INDEX."],
        idempotency="Algolia objectID replace semantics (addOrUpdateObject)",
    )


def _sterling_plan() -> WorkflowPlan:
    return WorkflowPlan(
        name="IBM Sterling Order Status Lookup",
        summary="Look up order status via Sterling REST getOrderDetails-style detail API.",
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Manual or Webhook Lookup",
            operation_ref="core.webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={"httpMethod": "POST", "path": "sterling-order-status", "authentication": "headerAuth"},
        ),
        steps=[
            PlanStep(
                id="get_order",
                kind="http",
                title="Sterling Get Order Details",
                operation_ref="sterling.get_order_details",
                node_type="n8n-nodes-base.httpRequest",
            )
        ],
        operation_refs=["sterling.get_order_details"],
        placeholders=["PLACEHOLDER_STERLING_BASE_URL", "EnterpriseKey", "DocumentType"],
        setup_notes=["Host/context root and templates are deployment-specific; supply a local contract to override."],
    )


def _hcl_inventory_plan() -> WorkflowPlan:
    return WorkflowPlan(
        name="HCL Commerce Inventory Lookup",
        summary="Retrieve inventory availability for catalog entry IDs.",
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Inventory Lookup Webhook",
            operation_ref="core.webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={"httpMethod": "POST", "path": "hcl-inventory-lookup", "authentication": "headerAuth"},
        ),
        steps=[
            PlanStep(
                id="lookup",
                kind="http",
                title="HCL Inventory Availability",
                operation_ref="hcl.inventory_availability",
                node_type="n8n-nodes-base.httpRequest",
            )
        ],
        operation_refs=["hcl.inventory_availability"],
        placeholders=["PLACEHOLDER_HCL_HOST", "storeId"],
    )


def _local_contract_plan() -> WorkflowPlan:
    return WorkflowPlan(
        name="Private OMS Create Order",
        summary="Create an order using a locally supplied private OMS contract.",
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Order Event Webhook",
            operation_ref="core.webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={"httpMethod": "POST", "path": "private-oms-order", "authentication": "headerAuth"},
        ),
        steps=[
            PlanStep(
                id="create",
                kind="http",
                title="Private OMS Create Order",
                operation_ref="private_oms.create_order",
                node_type="n8n-nodes-base.httpRequest",
                on_error="retry",
            )
        ],
        operation_refs=["private_oms.create_order"],
        placeholders=["PLACEHOLDER_PRIVATE_OMS_URL"],
    )
