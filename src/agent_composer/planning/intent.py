from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from agent_composer.llm.inventory_compare_plan import build_inventory_compare_plan
from agent_composer.llm.oms_paid_plan import build_oms_paid_order_plan
from agent_composer.llm.product_compare_plan import build_product_compare_plan
from agent_composer.llm.product_readiness_plan import build_product_readiness_plan
from agent_composer.llm.stream_router_plan import build_stream_router_plan
from agent_composer.planning.requirements import derive_requirements, slack_preference

if TYPE_CHECKING:
    from agent_composer.registry.loader import Registry
from agent_composer.llm.order_lifecycle_plan import build_order_lifecycle_plan
from agent_composer.llm.paid_fulfillment_plan import build_paid_fulfillment_plan
from agent_composer.llm.shopify_fluent_plan import build_shopify_fluent_plan
from agent_composer.schemas import ClarificationResult, WorkflowPlan


@dataclass(frozen=True)
class IntentMatch:
    kind: str
    score: int
    reason: str


def match_verified_recipe(
    request: str, registry: Registry | None = None
) -> WorkflowPlan | ClarificationResult | None:
    """Map a request to a verified plan using capability intent, not vendor brand names.

    Prefer named-vendor recipes when both sides are explicit; otherwise select the
    best matching demo/commerce pattern from the registry-backed recipes.
    """
    match = select_recipe(request, registry)
    return match[1] if match else None


def select_recipe(
    request: str, registry: Registry | None = None
) -> tuple[str, WorkflowPlan | ClarificationResult] | None:
    text = request.lower()

    shopify_fluent = _shopify_fluent(text)
    if shopify_fluent is not None:
        return "shopify_fluent", shopify_fluent

    compare = score_product_compare_intent(text)
    if compare.score >= 7:
        use_graphql = "graphql" in text and "built-in shopify" not in text
        compare_skus = bool(re.search(r"\bskus?\b|variants", text))
        notify = slack_preference(request) is True
        channel = re.search(r"(?<![\w&])#[a-z0-9][\w-]*|\bSLACK_[A-Z0-9_]*CHANNEL[A-Z0-9_]*\b", request)
        return compare.kind, build_product_compare_plan(
            shopify_graphql=use_graphql,
            compare_skus=compare_skus,
            notify=notify,
            channel=channel.group(0) if channel else "SLACK_COMPARE_CHANNEL_ID",
        )

    readiness = score_product_readiness_intent(text)
    if readiness.score >= 6:
        if re.search(r"\bmedusa(js|\.js)?\b", text):
            source = "medusa"
        elif re.search(r"\bshopify(\s+plus)?\b", text):
            source = "shopify"
        else:
            source = "custom_rest"
        return readiness.kind, build_product_readiness_plan(product_source=source)

    candidates = [
        score_stream_router_intent(text),
        score_inventory_compare_intent(text),
        score_oms_paid_intent(text),
    ]
    best = max(candidates, key=lambda m: m.score)
    if best.score >= 6:
        if best.kind == "stream_router":
            return best.kind, _stream_router(request, registry)
        if best.kind == "inventory_compare":
            t = re.search(r"(?:greater than|more than|over|exceeds?|above|>)\s*(\d+)", text)
            return best.kind, build_inventory_compare_plan(threshold=int(t.group(1)) if t else 2)
        return best.kind, build_oms_paid_order_plan()

    legacy = _legacy_recipe(text)
    return legacy


def _legacy_recipe(text: str) -> tuple[str, WorkflowPlan] | None:

    # Broader lifecycle (paid + cancel + shipment + return) before paid-only fulfillment
    lifecycle = score_order_lifecycle_intent(text)
    paid = score_paid_fulfillment_intent(text)

    if lifecycle.score >= 8 and lifecycle.score >= paid.score:
        return "order_lifecycle", build_order_lifecycle_plan()

    if paid.score >= 6:
        return "paid_fulfillment", build_paid_fulfillment_plan()

    if lifecycle.score >= 6:
        return "order_lifecycle", build_order_lifecycle_plan()

    return None


def _hits(text: str, table: list[tuple[int, str, tuple[str, ...]]]) -> tuple[int, list[str]]:
    score, reasons = 0, []
    for points, label, needles in table:
        if any(re.search(n, text) for n in needles):
            score += points
            reasons.append(label)
    return score, reasons


def score_stream_router_intent(text: str) -> IntentMatch:
    score, reasons = _hits(
        text,
        [
            (3, "fork_by_stream", (r"fork by stream", r"route by stream", r"switch (on|by) stream", r"per[- ]stream")),
            (2, "envelope", (r"envelope",)),
            (2, "lanes", (r"\blanes?\b", r"each stream", r"its own event[- ]type")),
            (1, "unknown_stream", (r"unknown[- ]stream",)),
            (1, "webhook", (r"webhook",)),
        ],
    )
    return IntentMatch("stream_router", score, ",".join(reasons) or "none")


def score_product_compare_intent(text: str) -> IntentMatch:
    score, reasons = _hits(
        text,
        [
            (3, "dual_catalog", (r"\bmedusa\b.*\bshopify\b|\bshopify\b.*\bmedusa\b",)),
            (2, "compare", (r"\bcompare\b", r"\bmismatch\b", r"\bdiffer")),
            (2, "slack_alert", (r"\bslack\b", r"mismatch alert", r"notify")),
            (1, "product", (r"\bproduct\b",)),
            (1, "webhook", (r"webhook", r"productid")),
        ],
    )
    return IntentMatch("product_compare", score, ",".join(reasons) or "none")


def score_product_readiness_intent(text: str) -> IntentMatch:
    score, reasons = _hits(
        text,
        [
            (3, "publish_request", (r"publish[- ]request", r"/publish-requests", r"publish request")),
            (2, "readiness", (r"product readiness", r"ready for review", r"needs fixes", r"already live")),
            (2, "product_get", (r"get /products", r"/products/\{", r"fetch the product", r"product query")),
            (1, "webhook", (r"webhook", r"requestid", r"productid")),
            (1, "manual", (r"manual", r"do not publish", r"never publish", r"keep publication")),
            (1, "no_slack", (r"\bno slack\b", r"remove slack", r"without slack")),
        ],
    )
    if re.search(r"metafields?set|products/update", text) and "publish-request" not in text and "publish request" not in text:
        score = max(0, score - 4)
        reasons.append("shopify_metafield_readiness_penalty")
    return IntentMatch("product_readiness", score, ",".join(reasons) or "none")


def score_inventory_compare_intent(text: str) -> IntentMatch:
    score, reasons = _hits(
        text,
        [
            (2, "compare", (r"\bcompare\b", r"\bdifferences?\b", r"\bdiscrepanc")),
            (2, "two_warehouses", (r"(two|both|across) warehouses", r"warehouse a", r"warehouses")),
            (1, "inventory", (r"inventory", r"\bstock\b")),
            (1, "skus", (r"\bskus?\b",)),
            (1, "schedule", (r"every (morning|day|night)", r"\bdaily\b", r"\bnightly\b")),
            (1, "threshold", (r"(greater|more) than \d+", r"exceeds? \d+")),
        ],
    )
    if re.search(r"order is paid|create (the )?order|webhook", text):
        score = max(0, score - 4)
        reasons.append("order_flow_penalty")
    return IntentMatch("inventory_compare", score, ",".join(reasons) or "none")


def score_oms_paid_intent(text: str) -> IntentMatch:
    score, reasons = _hits(
        text,
        [
            (2, "paid_event", (r"order is paid", r"paid order", r"orders/paid")),
            (2, "exists_check", (r"already exists", r"if it exists", r"exists in")),
            (2, "customer", (r"resolve the customer", r"existing customer", r"create (the )?customer")),
            (1, "create_order", (r"create (the )?order",)),
            (1, "oms", (r"order management", r"\boms\b")),
            (1, "no_writes", (r"without writes", r"no writes")),
        ],
    )
    if re.search(r"fulfil|reservation|warehouse|cancell|shipment|return", text):
        score = max(0, score - 4)
        reasons.append("fulfillment_or_lifecycle_penalty")
    return IntentMatch("oms_paid_order", score, ",".join(reasons) or "none")


def _stream_router(request: str, registry: Registry | None) -> WorkflowPlan | ClarificationResult:
    contract_streams: dict[str, list[str]] = {}
    if registry is not None:
        for integ in registry.integrations.values():
            contract_streams.update(integ.get("streams") or {})
    requested = derive_requirements(request).streams
    if not contract_streams:
        return ClarificationResult(
            question="Which event contract defines the streams and their event types?",
            missing_contract="streams",
            reason="No registry contract declares streams/event types for a stream router",
        )
    by_lower = {k.lower(): k for k in contract_streams}
    unsupported = [s for s in requested if s.lower() not in by_lower]
    if unsupported:
        return ClarificationResult(
            question=(
                "These streams have no contract with event types: "
                + ", ".join(unsupported)
                + ". Add a contract for them, or confirm the router should omit them?"
            ),
            missing_contract="streams:" + ",".join(unsupported),
            reason="Requested streams exceed the verified stream contract",
        )
    selected = (
        {by_lower[s.lower()]: contract_streams[by_lower[s.lower()]] for s in requested}
        if requested
        else contract_streams
    )
    return build_stream_router_plan(selected)


def score_order_lifecycle_intent(text: str) -> IntentMatch:
    score = 0
    reasons: list[str] = []

    def hit(points: int, label: str, *needles: str) -> None:
        nonlocal score
        if any(n in text for n in needles):
            score += points
            reasons.append(label)

    hit(2, "webhook", "webhook", "authenticated webhook", "one authenticated webhook")
    hit(2, "paid_fork", "order_paid", "paid order", "orders/paid", "whenever an order is paid")
    hit(2, "cancel_fork", "order_cancelled", "cancellation", "cancelled", "canceled")
    hit(2, "shipment_fork", "shipment_updated", "shipment update", "shipment", "tracking")
    hit(2, "return_fork", "return_requested", "return request", "return authorization", "returns")
    hit(1, "switch_visible", "switch", "visible switch", "event type")
    hit(1, "order_ref", "storefront", "order reference", "orderref", "order id")
    hit(1, "split_or_backorder", "allowsplit", "allow split", "backorder", "split fulfillment")
    hit(1, "decision_api", "decision", "order service", "event id")
    hit(1, "duplicate_gate", "duplicate", "already processed")
    hit(1, "manual_review", "manual review", "operations")

    forks = sum(
        1
        for label in reasons
        if label in {"paid_fork", "cancel_fork", "shipment_fork", "return_fork"}
    )
    if forks >= 3:
        score += 3
        reasons.append("multi_fork_bundle")

    return IntentMatch(kind="order_lifecycle", score=score, reason=",".join(reasons) or "none")


def score_paid_fulfillment_intent(text: str) -> IntentMatch:
    score = 0
    reasons: list[str] = []

    def hit(points: int, label: str, *needles: str) -> None:
        nonlocal score
        if any(n in text for n in needles):
            score += points
            reasons.append(label)

    hit(2, "paid_event", "paid order", "order is paid", "payment status", "orders/paid", "whenever an order is paid")
    hit(2, "webhook", "webhook", "authenticated webhook")
    hit(2, "fulfillment", "fulfillment", "fulfililment")  # tolerate typo
    hit(2, "inventory_or_reservation", "inventory", "reservation", "reserve", "warehouse", "stock")
    hit(1, "external_ref", "external", "storefront", "order number", "order id")
    hit(1, "duplicate", "duplicate", "retry", "concurrent", "idempoten")
    hit(1, "shortage", "insufficient", "shortage", "on hold", "backup warehouse", "primary warehouse")
    hit(1, "ops_alert", "operations", "manual review", "alert", "notify")

    if "single warehouse" in text or "entire order" in text or "complete basket" in text:
        score += 1
        reasons.append("single_warehouse_policy")

    # Down-rank when the request is clearly a multi-event lifecycle
    if sum(
        1
        for n in ("cancellation", "cancelled", "shipment", "return request", "return_requested")
        if n in text
    ) >= 2:
        score = max(0, score - 4)
        reasons.append("lifecycle_penalty")

    return IntentMatch(kind="paid_fulfillment", score=score, reason=",".join(reasons) or "none")


def _shopify_fluent(text: str) -> WorkflowPlan | ClarificationResult | None:
    if "shopify" in text and "fluent" in text:
        created = (
            "orders/create" in text
            or "order is created" in text
            or "order created" in text
        )
        paid = "paid" in text or "orders/paid" in text
        if created and not paid:
            return ClarificationResult(
                question=(
                    "Should this workflow run on Shopify orders/paid (payment captured) "
                    "or orders/create (order created, possibly unpaid)?"
                ),
                missing_contract="shopify.orders_paid",
                reason="Shopify order-created vs order-paid distinction is required",
            )
        if paid:
            return build_shopify_fluent_plan()
    return None
