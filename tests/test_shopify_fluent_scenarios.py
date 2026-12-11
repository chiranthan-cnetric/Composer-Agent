from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

from agent_composer.config import Config
from agent_composer.planning.pipeline import compose_workflow
from agent_composer.render.workflow import reachable_write_nodes
from agent_composer.runtime.fluent_mock import FluentMock
from agent_composer.runtime.workflow_sim import (
    simulate_concurrent_paid_events,
    simulate_shopify_fluent,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPORT = ROOT / "shopify-fluent-order.json"

SHOPIFY_FLUENT = (
    "When a Shopify order is paid, resolve the customer in Fluent Commerce and create the order. "
    "Use the Shopify order ID as the external reference and handle duplicate webhook deliveries "
    "without creating duplicate orders."
)


@pytest.fixture(scope="module")
def stub_config() -> Config:
    return Config(llm_backend="stub", data_dir=DATA, model="qwen2.5:7b")


@pytest.fixture(scope="module")
def workflow_json(stub_config: Config, tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("wf") / "shopify-fluent-order.json"
    result = compose_workflow(
        SHOPIFY_FLUENT,
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert result.ok, result.errors
    # Also refresh repo sample via same generator path
    compose_workflow(SHOPIFY_FLUENT, EXPORT, config=stub_config, run_import_check=False)
    return json.loads(out.read_text(encoding="utf-8"))


def _paid_event(order_id: str = "1001", email: str = "buyer@example.com") -> dict:
    return {"id": order_id, "email": email, "financial_status": "paid"}


def test_generator_graph_invariants(workflow_json: dict) -> None:
    """Generator/graph checks (not runtime)."""
    wf = workflow_json
    assert wf["active"] is False
    trigger = next(n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.shopifyTrigger")
    assert trigger["parameters"]["topic"] == "orders/paid"
    assert reachable_write_nodes(wf, "Duplicate Paid Event No-Op") == set()
    classify = next(n for n in wf["nodes"] if n["name"] == "Classify Customer Lookup")
    assert "multiple" in classify["parameters"]["jsCode"]
    create = next(n for n in wf["nodes"] if n["name"] == "Fluent Create Order")
    assert not create.get("retryOnFail")


def test_scenario_01_unpaid_created_zero_writes() -> None:
    fluent = FluentMock()
    result = simulate_shopify_fluent(
        event={"id": "u1", "email": "a@b.com", "financial_status": "pending"},
        topic="orders/create",
        fluent=fluent,
    )
    assert result.outcome == "ignored_non_paid_topic"
    assert result.customer_creates == 0
    assert result.order_creates == 0
    assert fluent.writes == []


def test_scenario_02_paid_already_exists_noop() -> None:
    fluent = FluentMock()
    event = _paid_event("2002")
    ref = "shopify:demo-shop.myshopify.com:2002"
    cust = fluent.seed_customer(ref="retailer-1_buyer@example.com", email="buyer@example.com")
    fluent.seed_order(ref=ref, customer_id=cust["id"])
    fluent.reset_writes()
    result = simulate_shopify_fluent(event=event, topic="orders/paid", fluent=fluent)
    assert result.terminal_node == "Duplicate Paid Event No-Op"
    assert result.customer_creates == 0
    assert result.order_creates == 0
    assert all(w.kind != "create_customer" for w in fluent.writes)
    assert all(w.kind != "create_order" for w in fluent.writes)


def test_scenario_03_new_paid_existing_customer() -> None:
    fluent = FluentMock()
    event = _paid_event("3003", email="exist@example.com")
    fluent.seed_customer(ref="retailer-1_exist@example.com", email="exist@example.com")
    fluent.reset_writes()
    result = simulate_shopify_fluent(event=event, topic="orders/paid", fluent=fluent)
    assert result.success
    assert result.customer_creates == 0
    assert result.order_creates == 1
    assert result.fluent_customer_id
    assert fluent.orders_by_ref[result.external_order_ref]["customer"]["id"] == result.fluent_customer_id


def test_scenario_04_new_paid_no_customer() -> None:
    fluent = FluentMock()
    event = _paid_event("4004", email="new@example.com")
    result = simulate_shopify_fluent(event=event, topic="orders/paid", fluent=fluent)
    assert result.success
    assert result.customer_creates == 1
    assert result.order_creates == 1
    order = fluent.orders_by_ref[result.external_order_ref]
    assert order["customer"]["id"] == result.fluent_customer_id


def test_scenario_05_multiple_customer_matches() -> None:
    fluent = FluentMock()
    ref = "retailer-1_multi@example.com"
    fluent.seed_customer(ref=ref, email="multi@example.com")
    fluent.seed_customer(ref=ref, email="multi@example.com")
    fluent.reset_writes()
    result = simulate_shopify_fluent(
        event=_paid_event("5005", email="multi@example.com"),
        topic="orders/paid",
        fluent=fluent,
    )
    assert result.terminal_node == "Review Customer Lookup Failure"
    assert result.customer_creates == 0
    assert result.order_creates == 0
    assert result.success is False


def test_scenario_06_sequential_and_concurrent_idempotency() -> None:
    """Exercises the mock unique-ref gate (not live Fluent concurrency)."""
    fluent = FluentMock()
    event = _paid_event("6006", email="once@example.com")
    first = simulate_shopify_fluent(event=event, topic="orders/paid", fluent=fluent)
    assert first.order_creates == 1
    fluent.reset_writes()
    second = simulate_shopify_fluent(event=event, topic="orders/paid", fluent=fluent)
    assert second.terminal_node == "Duplicate Paid Event No-Op"
    assert second.order_creates == 0
    assert len([r for r in fluent.orders_by_ref if r.endswith(":6006")]) == 1

    # Concurrent deliveries for a fresh order — mock uniqueness gate
    fluent2 = FluentMock()
    event2 = _paid_event("6007", email="race@example.com")
    results = simulate_concurrent_paid_events(event=event2, fluent=fluent2, workers=2)
    successes = [r for r in results if r.order_creates > 0 or r.outcome == "order_create_done"]
    # Exactly one Fluent order for the external ref
    refs = [r for r in fluent2.orders_by_ref if r.endswith(":6007")]
    assert len(refs) == 1
    create_writes = [w for w in fluent2.writes if w.kind == "create_order"]
    assert len(create_writes) == 1
    assert len(results) == 2


def test_scenario_07_timeout_after_commit_reconciles() -> None:
    fluent = FluentMock(timeout_after_commit=True)
    result = simulate_shopify_fluent(
        event=_paid_event("7007", email="timeout@example.com"),
        topic="orders/paid",
        fluent=fluent,
    )
    assert result.success
    assert result.terminal_node == "Reconcile Found Existing Order"
    assert result.order_creates == 1  # committed once inside mock before timeout
    assert len(fluent.orders_by_ref) == 1
    # No second create after reconcile
    assert sum(1 for w in fluent.writes if w.kind == "create_order") == 1


def test_scenario_08_graphql_errors_zero_writes() -> None:
    fluent = FluentMock()
    fluent.force_graphql_errors_on.add("order")
    result = simulate_shopify_fluent(
        event=_paid_event("8008"),
        topic="orders/paid",
        fluent=fluent,
    )
    assert result.terminal_node == "Review Order Lookup Failure"
    assert result.customer_creates == 0
    assert result.order_creates == 0
    assert result.success is False

    fluent2 = FluentMock()
    fluent2.seed_customer(ref="retailer-1_buyer@example.com", email="buyer@example.com")
    fluent2.force_graphql_errors_on.add("create_order")
    fluent2.reset_writes()
    result2 = simulate_shopify_fluent(event=_paid_event("8009"), topic="orders/paid", fluent=fluent2)
    assert result2.success is False
    assert result2.terminal_node == "Review Order Create Unknown Or Failed"
    assert result2.order_creates == 0


def test_scenario_09_customer_ok_order_fail_then_replay() -> None:
    fluent = FluentMock(fail_order_create_times=1)
    event = _paid_event("9009", email="replay@example.com")
    first = simulate_shopify_fluent(event=event, topic="orders/paid", fluent=fluent)
    assert first.success is False
    assert first.customer_creates == 1
    assert first.order_creates == 0
    # Customer persisted
    assert fluent.customers_by_ref["retailer-1_replay@example.com"]

    fluent.reset_writes()
    second = simulate_shopify_fluent(event=event, topic="orders/paid", fluent=fluent)
    assert second.success
    assert second.customer_creates == 0  # reused existing customer (no new create_customer write)
    assert second.order_creates == 1
    assert second.fluent_customer_id in {
        cid for cid in fluent.customers
    }


def test_scenario_10_missing_config_or_credentials() -> None:
    fluent = FluentMock()
    result = simulate_shopify_fluent(
        event=_paid_event("1010"),
        topic="orders/paid",
        fluent=fluent,
        config={"FLUENT_GRAPHQL_URL": "", "FLUENT_RETAILER_ID": "", "FLUENT_ORDER_TYPE": "", "SHOPIFY_SHOP_DOMAIN": "x"},
        credentials_bound=False,
    )
    assert result.outcome == "config_failure"
    assert "missing env" in (result.error or "")
    assert "unbound credentials" in (result.error or "")
    assert result.customer_creates == 0
    assert result.order_creates == 0
    assert fluent.writes == []


def test_n8n_import_and_runtime_probe(workflow_json: dict) -> None:
    """n8n import/runtime checks — separate from generator/graph and mock runtime."""
    base = os.environ.get("AGENT_COMPOSER_N8N_URL", "http://127.0.0.1:5678")
    try:
        health = httpx.get(f"{base.rstrip('/')}/healthz", timeout=2.0)
        reachable = health.status_code < 500
    except Exception as exc:
        pytest.skip(f"n8n unreachable: {exc}")

    if not reachable:
        pytest.skip("n8n health check failed")

    api_key = os.environ.get("N8N_API_KEY") or os.environ.get("AGENT_COMPOSER_N8N_API_KEY")
    if not api_key:
        pytest.skip(
            "n8n reachable but N8N_API_KEY/AGENT_COMPOSER_N8N_API_KEY not set; "
            "import/runtime against n8n skipped (mock runtime scenarios still ran)"
        )

    payload = {
        "name": workflow_json["name"] + " [test import]",
        "nodes": workflow_json["nodes"],
        "connections": workflow_json["connections"],
        "settings": workflow_json.get("settings") or {"executionOrder": "v1"},
    }
    resp = httpx.post(
        f"{base.rstrip('/')}/api/v1/workflows",
        headers={"X-N8N-API-KEY": api_key},
        json=payload,
        timeout=5.0,
    )
    assert resp.status_code in {200, 201}, resp.text
    # Exercising Shopify Trigger against live Shopify is forbidden; mock runtime covers behavior.
    pytest.skip(
        "n8n import passed; Shopify Trigger runtime against live Shopify skipped by policy "
        "(scenarios 1–10 covered via synthetic Fluent mock)"
    )
