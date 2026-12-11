from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from agent_composer.runtime.fluent_mock import FluentMock


ORDER_LOOKUP = "query ($ref: String!) { order(ref: $ref) { id ref status } }"
CUSTOMER_LOOKUP = (
    "query ($customerRef: String!) { "
    "customer(ref: $customerRef) { id ref username primaryEmail } "
    "customers(ref: $customerRef) { edges { node { id ref username primaryEmail } } } "
    "}"
)
CREATE_CUSTOMER = (
    "mutation ($input: CreateCustomerInput!) { createCustomer(input: $input) { id ref username } }"
)
CREATE_ORDER = (
    "mutation ($input: CreateOrderInput!) { createOrder(input: $input) { id ref status } }"
)


@dataclass
class SimulationResult:
    outcome: str
    terminal_node: str
    customer_creates: int = 0
    order_creates: int = 0
    writes: list[str] = field(default_factory=list)
    fluent_customer_id: str | None = None
    fluent_order_id: str | None = None
    external_order_ref: str | None = None
    error: str | None = None
    success: bool = False


def simulate_shopify_fluent(
    *,
    event: dict[str, Any],
    topic: str,
    fluent: FluentMock,
    config: dict[str, str] | None = None,
    credentials_bound: bool = True,
) -> SimulationResult:
    """Execute the verified Shopify paid → Fluent control flow against a synthetic Fluent."""
    config = config or {
        "FLUENT_GRAPHQL_URL": "https://mock.fluent.local/graphql",
        "FLUENT_RETAILER_ID": fluent.retailer_id,
        "FLUENT_ORDER_TYPE": "HD",
        "SHOPIFY_SHOP_DOMAIN": "demo-shop.myshopify.com",
    }

    if topic != "orders/paid":
        return SimulationResult(
            outcome="ignored_non_paid_topic",
            terminal_node="Shopify Order Paid",
            success=True,
            error=f"topic {topic} does not enter this workflow",
        )

    missing = [k for k in ("FLUENT_GRAPHQL_URL", "FLUENT_RETAILER_ID", "FLUENT_ORDER_TYPE") if not config.get(k)]
    if missing or not credentials_bound:
        what = []
        if missing:
            what.append("missing env: " + ", ".join(missing))
        if not credentials_bound:
            what.append("unbound credentials: shopifyAccessTokenApi, httpHeaderAuth (Fluent)")
        return SimulationResult(
            outcome="config_failure",
            terminal_node="Setup Note",
            success=False,
            error="; ".join(what),
        )

    shop = config["SHOPIFY_SHOP_DOMAIN"]
    order_id = str(event["id"])
    email = event.get("email") or (event.get("customer") or {}).get("email") or ""
    external_ref = f"shopify:{shop}:{order_id}"
    customer_ref = f"{config['FLUENT_RETAILER_ID']}_{email or order_id}"
    norm = {
        "shopifyOrderId": order_id,
        "shopDomain": shop,
        "externalOrderRef": external_ref,
        "customerEmail": email,
        "customerRef": customer_ref,
        "fluentRetailerId": config["FLUENT_RETAILER_ID"],
        "fluentOrderType": config["FLUENT_ORDER_TYPE"],
        "fluentGraphqlUrl": config["FLUENT_GRAPHQL_URL"],
    }

    # 1) Order lookup
    lookup = fluent.execute(ORDER_LOOKUP, {"ref": external_ref})
    status, order = _classify_order(lookup)
    if status in {"failed", "ambiguous"}:
        return _result("review_order_lookup", "Review Order Lookup Failure", fluent, norm, success=False)
    if status == "exists":
        return _result("duplicate_noop", "Duplicate Paid Event No-Op", fluent, norm, success=True)

    # 2) Customer lookup
    cust_lookup = fluent.execute(CUSTOMER_LOOKUP, {"customerRef": customer_ref})
    c_status, customer = _classify_customer(cust_lookup)
    if c_status in {"failed", "ambiguous", "multiple"}:
        return _result(
            "review_customer_lookup",
            "Review Customer Lookup Failure",
            fluent,
            norm,
            success=False,
            error=f"customerLookupStatus={c_status}",
        )

    if c_status == "exists":
        fluent_customer_id = customer["id"]
    else:
        created = fluent.execute(
            CREATE_CUSTOMER,
            {
                "input": {
                    "username": customer_ref,
                    "primaryEmail": email,
                    "retailer": {"id": config["FLUENT_RETAILER_ID"]},
                }
            },
        )
        cc_status, created_customer = _classify_customer_create(created)
        if cc_status != "created":
            return _result(
                "review_customer_create",
                "Review Customer Create Failure",
                fluent,
                norm,
                success=False,
            )
        fluent_customer_id = created_customer["id"]

    norm["fluentCustomerId"] = fluent_customer_id

    # 3) Reconcile before create
    reconcile = fluent.execute(ORDER_LOOKUP, {"ref": external_ref})
    r_status, r_order = _classify_order(reconcile)
    if r_status in {"failed", "ambiguous"}:
        return _result("review_reconcile", "Review Reconcile Failure", fluent, norm, success=False)
    if r_status == "exists":
        return _result(
            "reconcile_duplicate_noop",
            "Reconcile Found Existing Order",
            fluent,
            norm,
            success=True,
            order_id=r_order["id"] if r_order else None,
        )

    # 4) Create order
    created_order = fluent.execute(
        CREATE_ORDER,
        {
            "input": {
                "ref": external_ref,
                "type": config["FLUENT_ORDER_TYPE"],
                "retailer": {"id": config["FLUENT_RETAILER_ID"]},
                "customer": {"id": fluent_customer_id},
                "items": [{"ref": "line-1", "productRef": "PLACEHOLDER_PRODUCT_REF", "quantity": 1}],
            }
        },
    )
    if created_order.get("__transport_timeout__"):
        # Unknown commit status → reconcile; must not create again
        again = fluent.execute(ORDER_LOOKUP, {"ref": external_ref})
        a_status, a_order = _classify_order(again)
        if a_status == "exists":
            return _result(
                "reconcile_after_timeout",
                "Reconcile Found Existing Order",
                fluent,
                norm,
                success=True,
                order_id=a_order["id"] if a_order else None,
            )
        return _result(
            "review_order_create",
            "Review Order Create Unknown Or Failed",
            fluent,
            norm,
            success=False,
            error="timeout with unknown commit status and reconcile miss",
        )

    o_status, order_row = _classify_order_create(created_order)
    if o_status != "created":
        return _result(
            "review_order_create",
            "Review Order Create Unknown Or Failed",
            fluent,
            norm,
            success=False,
            error="createOrder GraphQL errors or ambiguous payload",
        )
    return _result(
        "order_create_done",
        "Order Create Complete",
        fluent,
        norm,
        success=True,
        order_id=order_row["id"] if order_row else None,
    )


def simulate_concurrent_paid_events(
    *,
    event: dict[str, Any],
    fluent: FluentMock,
    workers: int = 2,
) -> list[SimulationResult]:
    """Two concurrent deliveries against the mock uniqueness gate."""

    def _one(_: int) -> SimulationResult:
        return simulate_shopify_fluent(event=event, topic="orders/paid", fluent=fluent)

    results: list[SimulationResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, i) for i in range(workers)]
        for fut in as_completed(futs):
            results.append(fut.result())
    return results


def _classify_order(resp: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    errors = resp.get("errors") or []
    if errors:
        return "failed", None
    data = resp.get("data")
    if not isinstance(data, dict) or "order" not in data:
        return "ambiguous", None
    order = data.get("order")
    if order and order.get("id"):
        return "exists", order
    return "absent", None


def _classify_customer(resp: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    errors = resp.get("errors") or []
    if errors:
        return "failed", None
    data = resp.get("data")
    if not isinstance(data, dict):
        return "ambiguous", None
    edges = None
    if isinstance(data.get("customers"), dict):
        edges = data["customers"].get("edges")
    if isinstance(edges, list):
        if len(edges) > 1:
            return "multiple", None
        if len(edges) == 1 and edges[0].get("node", {}).get("id"):
            return "exists", edges[0]["node"]
        if len(edges) == 0:
            # fall through to singular customer field if present
            pass
    if "customer" in data:
        customer = data.get("customer")
        if customer and customer.get("id"):
            return "exists", customer
        if edges == [] or customer is None:
            return "absent", None
    if edges == []:
        return "absent", None
    return "ambiguous", None


def _classify_customer_create(resp: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    errors = resp.get("errors") or []
    if errors:
        return "failed", None
    created = ((resp.get("data") or {}) or {}).get("createCustomer")
    if created and created.get("id"):
        return "created", created
    return "ambiguous", None


def _classify_order_create(resp: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    errors = resp.get("errors") or []
    if errors:
        return "failed", None
    created = ((resp.get("data") or {}) or {}).get("createOrder")
    if created and created.get("id"):
        return "created", created
    return "ambiguous", None


def _result(
    outcome: str,
    terminal: str,
    fluent: FluentMock,
    norm: dict[str, Any],
    *,
    success: bool,
    order_id: str | None = None,
    error: str | None = None,
) -> SimulationResult:
    customer_creates = sum(1 for w in fluent.writes if w.kind == "create_customer")
    order_creates = sum(1 for w in fluent.writes if w.kind == "create_order")
    return SimulationResult(
        outcome=outcome,
        terminal_node=terminal,
        customer_creates=customer_creates,
        order_creates=order_creates,
        writes=[w.kind for w in fluent.writes],
        fluent_customer_id=norm.get("fluentCustomerId"),
        fluent_order_id=order_id,
        external_order_ref=norm.get("externalOrderRef"),
        error=error,
        success=success,
    )
