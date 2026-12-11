from __future__ import annotations

from agent_composer.llm.plan_builder import PlanBuilder
from agent_composer.schemas import PlanStep, WorkflowPlan


def build_inventory_compare_plan(threshold: int = 2, hour: int = 6) -> WorkflowPlan:
    b = PlanBuilder()
    b.code("load_skus", "Load Selected SKUs", "load_sku_list", "get_mapping", mode="all")
    b.http("get_mapping", "Lookup SKU Mapping", "inventory.get_sku_mapping", "classify_mapping")
    b.code("classify_mapping", "Classify SKU Mapping", "sku_mapping", "mapping_switch")
    b.switch(
        "mapping_switch",
        "SKU Mapping Found?",
        "={{ $json.mappingStatus }}",
        [("found", "get_stock_a"), ("missing", "review_missing_mapping")],
        "review_mapping_failure",
    )
    b.end("review_missing_mapping", "Review Missing SKU Mapping", review=True)
    b.end("review_mapping_failure", "Review SKU Mapping Lookup Failure", review=True)

    b.http(
        "get_stock_a",
        "Get Stock Warehouse A",
        "inventory.get_stock",
        "capture_a",
        pathParams={"warehouseId": "$json.warehouseA", "sku": "$json.skuA"},
    )
    b.code("capture_a", "Capture Warehouse A Stock", "stock_capture_a", "get_stock_b")
    b.http(
        "get_stock_b",
        "Get Stock Warehouse B",
        "inventory.get_stock",
        "compare",
        pathParams={"warehouseId": "$json.warehouseB", "sku": "$json.skuB"},
    )
    b.code("compare", "Compare Warehouse Stock", "stock_compare", "stock_ok")
    b.if_(
        "stock_ok",
        "Both Stock Lookups OK?",
        "={{ $json.stockStatus === 'ok' }}",
        "over_threshold",
        "review_stock_failure",
    )
    b.end("review_stock_failure", "Review Stock Lookup Failure", review=True)
    b.if_(
        "over_threshold",
        f"Difference Greater Than {threshold}?",
        "={{ Number($json.difference) > Number($json.threshold) }}",
        "alert",
        "within_tolerance",
    )
    b.http(
        "alert",
        "Alert Inventory Difference",
        "ops.put_alert",
        on_error="retry",
        alertReason="inventory_difference",
        alertBody="inventory_diff",
    )
    b.end("within_tolerance", "Within Tolerance No Alert")

    return WorkflowPlan(
        name="Daily Warehouse Inventory Comparison",
        summary=(
            f"Daily schedule → per selected SKU: mapping lookup (missing → review) → stock in "
            f"warehouses A and B → alert only when |A−B| > {threshold}. Read-only except alerts."
        ),
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Every Morning",
            operation_ref="core.schedule_daily",
            node_type="n8n-nodes-base.scheduleTrigger",
            parameters={"triggerAtHour": hour},
            on_error="stop",
            next="load_skus",
        ),
        steps=b.steps,
        branches=b.branches,
        operation_refs=[
            "core.schedule_daily",
            "inventory.get_sku_mapping",
            "inventory.get_stock",
            "ops.put_alert",
        ],
        placeholders=[
            "INVENTORY_BASE_URL",
            "OPS_BASE_URL",
            "SELECTED_SKUS",
            "WAREHOUSE_A_ID",
            "WAREHOUSE_B_ID",
            "PLACEHOLDER_INVENTORY_HEADER_AUTH",
            "PLACEHOLDER_OPS_HEADER_AUTH",
        ],
        setup_notes=[
            "Leave inactive on import; bind inventory and ops httpHeaderAuth; set workflow timezone.",
            f"Runs daily at {hour:02d}:00. Env: SELECTED_SKUS (comma list), WAREHOUSE_A_ID, WAREHOUSE_B_ID, INVENTORY_DIFF_THRESHOLD (default {threshold}).",
            "Missing SKU mapping → 'Review Missing SKU Mapping'; no alert and no stock calls for that SKU.",
            "No order, reservation or fulfillment writes. The only write is the ops alert.",
            f"Synthetic tests: diff {threshold + 1} → one alert; diff {threshold} → no alert; missing mapping → review.",
        ],
        idempotency="Alert ref inventory:<sku>:<date> upserts, so a rerun the same day updates one alert.",
        guarantees=["zero order writes", f"alert only when difference > {threshold}"],
    )
