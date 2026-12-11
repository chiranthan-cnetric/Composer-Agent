"""Verified product-readiness / publish-request workflow.

Webhook (requestId, productId) → product lookup → branch:
  already live | needs fixes | ready for review | lookup failure

Needs-fixes and ready-for-review save via PUT /publish-requests/{requestId}.
Already-live and lookup failure perform zero writes. Publication stays manual.
"""

from __future__ import annotations

from agent_composer.llm.plan_builder import PlanBuilder
from agent_composer.schemas import PlanStep, WorkflowPlan

MIN_DESCRIPTION_CHARS = 40

PRODUCT_SOURCES = {
    "custom_rest": {
        "op": "custom_rest.get_product",
        "title": "GET Product",
        "note": "Product lookup uses GET /products/{productId} under the Custom REST API contract.",
        "placeholders": ["PLACEHOLDER_CUSTOM_REST_HEADER_AUTH", "CUSTOM_REST_BASE_URL"],
    },
    "shopify": {
        "op": "shopify.admin_product_get",
        "title": "Shopify Product Query",
        "note": "Product lookup uses the verified Shopify Admin GraphQL product query.",
        "placeholders": [
            "PLACEHOLDER_SHOPIFY_ADMIN_TOKEN_HEADER",
            "SHOPIFY_SHOP_DOMAIN",
            "SHOPIFY_API_VERSION",
        ],
    },
    "medusa": {
        "op": "medusa.admin_get_product",
        "title": "Medusa Product Get",
        "note": (
            "Product lookup uses the Medusa community node Product → Get "
            "(@blackswampai/n8n-nodes-medusa) with productId. Order → Get is not used."
        ),
        "placeholders": ["PLACEHOLDER_MEDUSA_API", "@blackswampai/n8n-nodes-medusa"],
    },
}


def build_product_readiness_plan(*, product_source: str = "custom_rest") -> WorkflowPlan:
    """Build the readiness graph. product_source: custom_rest | shopify | medusa."""
    source = PRODUCT_SOURCES.get(product_source, PRODUCT_SOURCES["custom_rest"])
    get_op = source["op"]
    get_title = source["title"]
    put_op = "custom_rest.put_publish_request"

    b = PlanBuilder()
    b.code("read_body", "Read requestId And productId", "read_publish_request", "get_product")

    get_params: dict = {}
    if product_source == "shopify":
        get_params["graphql_variables"] = (
            "{ id: String($json.productId || '').startsWith('gid://') "
            "? $json.productId "
            ": ('gid://shopify/Product/' + $json.productId) }"
        )
    elif product_source == "medusa":
        # Renderer pulls resource/operation/productId from the verified capability.
        get_params["productId"] = "={{ $json.productId }}"
    else:
        get_params["pathParams"] = {"productId": "$json.productId"}

    b.http("get_product", get_title, get_op, "classify_lookup", **get_params)
    b.code("classify_lookup", "Classify Product Lookup", "product_lookup", "lookup_ok")
    b.if_(
        "lookup_ok",
        "Product Lookup OK?",
        "={{ $json.lookupStatus === 'ok' }}",
        "evaluate",
        "lookup_failure",
    )
    b.code("evaluate", "Evaluate Product Readiness", "evaluate_publish_readiness", "outcome_switch")
    b.switch(
        "outcome_switch",
        "Readiness Outcome",
        "={{ $json.readinessStatus }}",
        [
            ("already_live", "already_live"),
            ("needs_fixes", "save_needs_fixes"),
            ("ready_for_review", "save_ready"),
        ],
        "lookup_failure",
    )

    def _respond(step_id: str, title: str) -> None:
        b.add(
            step_id,
            "respond",
            title,
            node_type="n8n-nodes-base.respondToWebhook",
            parameters={"respondWith": "json", "responseBody": "={{ $json }}"},
        )

    _respond("already_live", "Already Live — No Write")
    b.http(
        "save_needs_fixes",
        "PUT Publish Request (Needs Fixes)",
        put_op,
        "respond_needs_fixes",
        on_error="continue",
        pathParams={"requestId": "$json.requestId"},
        body="publish_readiness",
    )
    b.http(
        "save_ready",
        "PUT Publish Request (Ready For Review)",
        put_op,
        "respond_ready",
        on_error="continue",
        pathParams={"requestId": "$json.requestId"},
        body="publish_readiness",
    )
    _respond("respond_needs_fixes", "Return Needs Fixes")
    _respond("respond_ready", "Return Ready For Review")
    _respond("lookup_failure", "Lookup Failure — No Write")

    placeholders = [
        "PLACEHOLDER_WEBHOOK_HEADER_AUTH",
        "PLACEHOLDER_CUSTOM_REST_HEADER_AUTH",
        "CUSTOM_REST_BASE_URL",
        *source["placeholders"],
    ]

    return WorkflowPlan(
        name="Product Publish Readiness",
        summary=(
            "Authenticated webhook → read requestId/productId → fetch product → "
            "branch already live / needs fixes / ready for review / lookup failure. "
            "Save readiness with PUT /publish-requests/{requestId} only for needs-fixes "
            "and ready-for-review. Return the result. Never auto-publish. No Slack."
        ),
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Publish Request Webhook",
            operation_ref="custom_rest.publish_request_webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={
                "httpMethod": "POST",
                "path": "publish-request",
                "authentication": "headerAuth",
                "responseMode": "responseNode",
            },
            on_error="stop",
            next="read_body",
        ),
        steps=b.steps,
        branches=b.branches,
        operation_refs=[
            "custom_rest.publish_request_webhook",
            get_op,
            put_op,
        ],
        placeholders=list(dict.fromkeys(placeholders)),
        setup_notes=[
            source["note"],
            "Save path: PUT /publish-requests/{requestId} for needs_fixes and ready_for_review only.",
            "Already-live products and failed lookups perform zero writes.",
            "Publication stays manual — this workflow never publishes a product.",
            "Slack / email notifications are intentionally omitted.",
            "Leave inactive on import; bind credentials before activating.",
            f"Description shorter than {MIN_DESCRIPTION_CHARS} characters counts as an issue.",
        ],
        idempotency="PUT publish-request upserts by requestId; replay updates the same record.",
        guarantees=[
            "zero writes on already_live",
            "zero writes on lookup failure",
            "manual publication only",
            "no Slack",
            "required write is PUT /publish-requests/{requestId}",
            f"product lookup via {get_op}",
        ],
    )
