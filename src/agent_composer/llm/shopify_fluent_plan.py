from __future__ import annotations

from agent_composer.schemas import BranchCondition, FieldMapping, PlanStep, WorkflowPlan

FLUENT_URL = "={{ $env.FLUENT_GRAPHQL_URL || 'https://PLACEHOLDER_FLUENT_HOST/graphql' }}"


def build_shopify_fluent_plan() -> WorkflowPlan:
    return WorkflowPlan(
        name="Shopify Paid Order to Fluent Commerce",
        summary=(
            "On Shopify orders/paid only, classify Fluent order lookup, reuse or create customer "
            "after confirmed miss, reconcile by scoped external ref before create. Concurrent "
            "at-most-one create requires a deployment durable uniqueness/gate contract."
        ),
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Shopify Order Paid",
            operation_ref="shopify.orders_paid",
            node_type="n8n-nodes-base.shopifyTrigger",
            parameters={"topic": "orders/paid", "authentication": "accessToken"},
            on_error="stop",
            next="normalize",
        ),
        steps=[
            PlanStep(
                id="normalize",
                kind="set",
                title="Normalize Shopify Order",
                node_type="n8n-nodes-base.set",
                mappings=[
                    FieldMapping(target="shopifyOrderId", source="={{ String($json.id) }}"),
                    FieldMapping(
                        target="shopDomain",
                        source="={{ String($env.SHOPIFY_SHOP_DOMAIN || 'PLACEHOLDER_SHOP_DOMAIN') }}",
                    ),
                    FieldMapping(
                        target="externalOrderRef",
                        source="={{ 'shopify:' + String($env.SHOPIFY_SHOP_DOMAIN || 'PLACEHOLDER_SHOP_DOMAIN') + ':' + String($json.id) }}",
                    ),
                    FieldMapping(
                        target="customerEmail",
                        source="={{ $json.email || $json.customer?.email || '' }}",
                    ),
                    FieldMapping(
                        target="customerRef",
                        source="={{ String($env.FLUENT_RETAILER_ID || 'PLACEHOLDER_RETAILER_ID') + '_' + String($json.email || $json.customer?.email || $json.customer?.id || $json.id) }}",
                    ),
                    FieldMapping(
                        target="fluentRetailerId",
                        source="={{ $env.FLUENT_RETAILER_ID || 'PLACEHOLDER_RETAILER_ID' }}",
                    ),
                    FieldMapping(
                        target="fluentOrderType",
                        source="={{ $env.FLUENT_ORDER_TYPE || 'PLACEHOLDER_ORDER_TYPE' }}",
                    ),
                    FieldMapping(
                        target="fluentGraphqlUrl",
                        source=FLUENT_URL,
                    ),
                ],
                on_error="stop",
                next="lookup_order",
            ),
            PlanStep(
                id="lookup_order",
                kind="graphql",
                title="Fluent Lookup Order By Ref",
                operation_ref="fluent.order_by_ref",
                node_type="n8n-nodes-base.httpRequest",
                parameters={"method": "POST", "url": FLUENT_URL},
                on_error="stop",
                next="classify_order_lookup",
            ),
            PlanStep(
                id="classify_order_lookup",
                kind="code",
                title="Classify Order Lookup",
                node_type="n8n-nodes-base.code",
                parameters={"classifier": "order_lookup"},
                on_error="stop",
                next="order_lookup_ok",
            ),
            PlanStep(
                id="order_lookup_ok",
                kind="if",
                title="Order Lookup OK?",
                node_type="n8n-nodes-base.if",
                parameters={
                    "condition": "={{ $json.orderLookupStatus === 'exists' || $json.orderLookupStatus === 'absent' }}"
                },
                on_error="stop",
            ),
            PlanStep(
                id="review_order_lookup",
                kind="review",
                title="Review Order Lookup Failure",
                node_type="n8n-nodes-base.noOp",
                on_error="stop",
            ),
            PlanStep(
                id="order_exists",
                kind="if",
                title="Fluent Order Exists?",
                node_type="n8n-nodes-base.if",
                parameters={"condition": "={{ $json.orderLookupStatus === 'exists' }}"},
                on_error="stop",
            ),
            PlanStep(
                id="duplicate_noop",
                kind="noop",
                title="Duplicate Paid Event No-Op",
                node_type="n8n-nodes-base.noOp",
                on_error="stop",
            ),
            PlanStep(
                id="get_customer",
                kind="graphql",
                title="Fluent Get Customer",
                operation_ref="fluent.get_customer",
                node_type="n8n-nodes-base.httpRequest",
                parameters={"method": "POST", "url": FLUENT_URL},
                on_error="stop",
                next="classify_customer_lookup",
            ),
            PlanStep(
                id="classify_customer_lookup",
                kind="code",
                title="Classify Customer Lookup",
                node_type="n8n-nodes-base.code",
                parameters={"classifier": "customer_lookup"},
                on_error="stop",
                next="customer_lookup_ok",
            ),
            PlanStep(
                id="customer_lookup_ok",
                kind="if",
                title="Customer Lookup OK?",
                node_type="n8n-nodes-base.if",
                parameters={
                    "condition": "={{ $json.customerLookupStatus === 'exists' || $json.customerLookupStatus === 'absent' }}"
                },
                on_error="stop",
            ),
            PlanStep(
                id="review_customer_lookup",
                kind="review",
                title="Review Customer Lookup Failure",
                node_type="n8n-nodes-base.noOp",
                on_error="stop",
            ),
            PlanStep(
                id="customer_exists",
                kind="if",
                title="Fluent Customer Exists?",
                node_type="n8n-nodes-base.if",
                parameters={"condition": "={{ $json.customerLookupStatus === 'exists' }}"},
                on_error="stop",
            ),
            PlanStep(
                id="reuse_customer",
                kind="set",
                title="Reuse Fluent Customer ID",
                node_type="n8n-nodes-base.set",
                mappings=_carry_normalized_with_customer("={{ $json.fluentCustomer.id }}"),
                on_error="stop",
                next="reconcile_before_create",
            ),
            PlanStep(
                id="create_customer",
                kind="graphql",
                title="Fluent Create Customer",
                operation_ref="fluent.create_customer",
                node_type="n8n-nodes-base.httpRequest",
                parameters={"method": "POST", "url": FLUENT_URL},
                on_error="stop",
                next="classify_customer_create",
            ),
            PlanStep(
                id="classify_customer_create",
                kind="code",
                title="Classify Customer Create",
                node_type="n8n-nodes-base.code",
                parameters={"classifier": "customer_create"},
                on_error="stop",
                next="customer_create_ok",
            ),
            PlanStep(
                id="customer_create_ok",
                kind="if",
                title="Customer Create Succeeded?",
                node_type="n8n-nodes-base.if",
                parameters={"condition": "={{ $json.customerCreateStatus === 'created' }}"},
                on_error="stop",
            ),
            PlanStep(
                id="review_customer_create",
                kind="review",
                title="Review Customer Create Failure",
                node_type="n8n-nodes-base.noOp",
                on_error="stop",
            ),
            PlanStep(
                id="use_created_customer",
                kind="set",
                title="Use Created Fluent Customer ID",
                node_type="n8n-nodes-base.set",
                mappings=_carry_normalized_with_customer("={{ $json.fluentCustomer.id }}"),
                on_error="stop",
                next="reconcile_before_create",
            ),
            PlanStep(
                id="reconcile_before_create",
                kind="graphql",
                title="Reconcile Order By External Ref",
                operation_ref="fluent.order_by_ref",
                node_type="n8n-nodes-base.httpRequest",
                parameters={"method": "POST", "url": FLUENT_URL},
                on_error="stop",
                next="classify_reconcile",
            ),
            PlanStep(
                id="classify_reconcile",
                kind="code",
                title="Classify Reconcile Lookup",
                node_type="n8n-nodes-base.code",
                parameters={"classifier": "reconcile_lookup"},
                on_error="stop",
                next="reconcile_ok",
            ),
            PlanStep(
                id="reconcile_ok",
                kind="if",
                title="Reconcile Lookup OK?",
                node_type="n8n-nodes-base.if",
                parameters={
                    "condition": "={{ $json.orderLookupStatus === 'exists' || $json.orderLookupStatus === 'absent' }}"
                },
                on_error="stop",
            ),
            PlanStep(
                id="review_reconcile",
                kind="review",
                title="Review Reconcile Failure",
                node_type="n8n-nodes-base.noOp",
                on_error="stop",
            ),
            PlanStep(
                id="reconcile_exists",
                kind="if",
                title="Order Appeared During Reconcile?",
                node_type="n8n-nodes-base.if",
                parameters={"condition": "={{ $json.orderLookupStatus === 'exists' }}"},
                on_error="stop",
            ),
            PlanStep(
                id="reconcile_duplicate_noop",
                kind="noop",
                title="Reconcile Found Existing Order",
                node_type="n8n-nodes-base.noOp",
                on_error="stop",
            ),
            PlanStep(
                id="create_order",
                kind="graphql",
                title="Fluent Create Order",
                operation_ref="fluent.create_order",
                node_type="n8n-nodes-base.httpRequest",
                parameters={"method": "POST", "url": FLUENT_URL},
                on_error="stop",
                next="classify_order_create",
            ),
            PlanStep(
                id="classify_order_create",
                kind="code",
                title="Classify Order Create",
                node_type="n8n-nodes-base.code",
                parameters={"classifier": "order_create"},
                on_error="stop",
                next="order_create_ok",
            ),
            PlanStep(
                id="order_create_ok",
                kind="if",
                title="Order Create Succeeded?",
                node_type="n8n-nodes-base.if",
                parameters={"condition": "={{ $json.orderCreateStatus === 'created' }}"},
                on_error="stop",
            ),
            PlanStep(
                id="order_create_done",
                kind="noop",
                title="Order Create Complete",
                node_type="n8n-nodes-base.noOp",
                on_error="stop",
            ),
            PlanStep(
                id="review_order_create",
                kind="review",
                title="Review Order Create Unknown Or Failed",
                node_type="n8n-nodes-base.noOp",
                on_error="stop",
            ),
        ],
        branches=[
            BranchCondition(
                name="order_lookup_ok",
                step_id="order_lookup_ok",
                expression="={{ $json.orderLookupStatus === 'exists' || $json.orderLookupStatus === 'absent' }}",
                true_next="order_exists",
                false_next="review_order_lookup",
            ),
            BranchCondition(
                name="order_exists",
                step_id="order_exists",
                expression="={{ $json.orderLookupStatus === 'exists' }}",
                true_next="duplicate_noop",
                false_next="get_customer",
            ),
            BranchCondition(
                name="customer_lookup_ok",
                step_id="customer_lookup_ok",
                expression="={{ $json.customerLookupStatus === 'exists' || $json.customerLookupStatus === 'absent' }}",
                true_next="customer_exists",
                false_next="review_customer_lookup",
            ),
            BranchCondition(
                name="customer_exists",
                step_id="customer_exists",
                expression="={{ $json.customerLookupStatus === 'exists' }}",
                true_next="reuse_customer",
                false_next="create_customer",
            ),
            BranchCondition(
                name="customer_create_ok",
                step_id="customer_create_ok",
                expression="={{ $json.customerCreateStatus === 'created' }}",
                true_next="use_created_customer",
                false_next="review_customer_create",
            ),
            BranchCondition(
                name="reconcile_ok",
                step_id="reconcile_ok",
                expression="={{ $json.orderLookupStatus === 'exists' || $json.orderLookupStatus === 'absent' }}",
                true_next="reconcile_exists",
                false_next="review_reconcile",
            ),
            BranchCondition(
                name="reconcile_exists",
                step_id="reconcile_exists",
                expression="={{ $json.orderLookupStatus === 'exists' }}",
                true_next="reconcile_duplicate_noop",
                false_next="create_order",
            ),
            BranchCondition(
                name="order_create_ok",
                step_id="order_create_ok",
                expression="={{ $json.orderCreateStatus === 'created' }}",
                true_next="order_create_done",
                false_next="review_order_create",
            ),
        ],
        operation_refs=[
            "shopify.orders_paid",
            "fluent.order_by_ref",
            "fluent.get_customer",
            "fluent.create_customer",
            "fluent.create_order",
        ],
        placeholders=[
            "FLUENT_GRAPHQL_URL",
            "FLUENT_RETAILER_ID",
            "FLUENT_ORDER_TYPE",
            "SHOPIFY_SHOP_DOMAIN",
            "shopifyAccessTokenApi",
            "httpHeaderAuth (Fluent)",
        ],
        setup_notes=[
            "Trigger is n8n Shopify Trigger topic orders/paid (typeVersion 1). orders/create must never start this graph.",
            "Configure Fluent via n8n env vars only: FLUENT_GRAPHQL_URL (full GraphQL URL), FLUENT_RETAILER_ID, FLUENT_ORDER_TYPE. Optional SHOPIFY_SHOP_DOMAIN scopes the external ref.",
            "External order ref: shopify:{shopDomain}:{orderId} — used as Fluent createOrder.ref.",
            "Duplicate paid events terminate at Duplicate Paid Event No-Op with zero customer/order writes.",
            "GraphQL classifiers treat errors[] and missing data as failure/ambiguous — never as an empty miss.",
            "Create Customer runs only after a successful customer lookup confirms absent.",
            "Before createOrder, reconcile by external ref. Unknown create status goes to review — no blind create retry.",
            "MISSING CONTRACT: concurrent at-most-one Fluent order is not guaranteed by lookup-then-create. Provide retailer-scoped unique constraint on order.ref or a durable atomic gate/outbox before activation.",
            "Workflow stays inactive until that uniqueness/gate contract is configured.",
        ],
        idempotency=(
            "Scoped external ref shopify:{shop}:{orderId} + pre-create reconcile lookup. "
            "Concurrent at-most-one requires deployment unique constraint or durable gate (not verified in registry)."
        ),
        guarantees=[
            "orders/create cannot trigger this graph",
            "duplicate branch has no path to Fluent create customer or create order",
            "failed/ambiguous GraphQL lookups route to review, not write",
            "customer create only after confirmed customer miss",
            "createOrder is not blind-retried after timeout; review/reconcile path is required",
            "concurrent at-most-one is NOT claimed without deployment uniqueness/gate contract",
        ],
    )


def _carry_normalized_with_customer(customer_id_expr: str) -> list[FieldMapping]:
    return [
        FieldMapping(target="fluentCustomerId", source=customer_id_expr),
        FieldMapping(
            target="externalOrderRef",
            source="={{ $('Normalize Shopify Order').item.json.externalOrderRef }}",
        ),
        FieldMapping(
            target="fluentRetailerId",
            source="={{ $('Normalize Shopify Order').item.json.fluentRetailerId }}",
        ),
        FieldMapping(
            target="fluentOrderType",
            source="={{ $('Normalize Shopify Order').item.json.fluentOrderType }}",
        ),
        FieldMapping(
            target="fluentGraphqlUrl",
            source="={{ $('Normalize Shopify Order').item.json.fluentGraphqlUrl }}",
        ),
        FieldMapping(
            target="shopifyOrderId",
            source="={{ $('Normalize Shopify Order').item.json.shopifyOrderId }}",
        ),
        FieldMapping(
            target="customerRef",
            source="={{ $('Normalize Shopify Order').item.json.customerRef }}",
        ),
        FieldMapping(
            target="customerEmail",
            source="={{ $('Normalize Shopify Order').item.json.customerEmail }}",
        ),
    ]
