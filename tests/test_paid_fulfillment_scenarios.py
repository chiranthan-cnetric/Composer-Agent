from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_composer.config import Config
from agent_composer.planning.intent import match_verified_recipe, score_paid_fulfillment_intent
from agent_composer.planning.pipeline import compose_workflow
from agent_composer.runtime.commerce_mock import CommerceMock
from agent_composer.runtime.paid_fulfillment_sim import (
    simulate_concurrent_paid_events,
    simulate_paid_fulfillment,
)
from agent_composer.schemas import WorkflowPlan

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPORT = ROOT / "paid-order-fulfillment.json"

PAID_FULFILLMENT = (
    "Build a workflow for an online store that needs to send paid orders to a fulfillment system. "
    "Orders can come from multiple storefronts, and the same order number can exist in more than one storefront. "
    "Receive an authenticated webhook whenever an order is paid. "
    "Build a stable external order reference from the storefront ID and order ID. "
    "Before creating the fulfillment order, reserve the complete basket from a single warehouse "
    "(primary then backup). On inventory shortage notify operations. "
    "Handle duplicate events, retries, and temporary failures without creating duplicate fulfillment orders."
)


@pytest.fixture(scope="module")
def stub_config() -> Config:
    return Config(llm_backend="stub", data_dir=DATA, model="qwen2.5:7b")


@pytest.fixture(scope="module")
def workflow_json(stub_config: Config, tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("wf") / "paid-order-fulfillment.json"
    result = compose_workflow(
        PAID_FULFILLMENT,
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert result.ok, result.errors
    compose_workflow(PAID_FULFILLMENT, EXPORT, config=stub_config, run_import_check=False)
    return json.loads(out.read_text(encoding="utf-8"))


def _paid_event(
    *,
    storefront: str = "sf-a",
    order_id: str = "1001",
    sku: str = "SKU-1",
    qty: int = 1,
) -> dict:
    return {
        "eventId": f"evt-{storefront}-{order_id}",
        "storefrontId": storefront,
        "orderId": order_id,
        "eventType": "order.paid",
        "paymentStatus": "paid",
        "currency": "USD",
        "paidAt": "2026-05-01T12:00:00Z",
        "shippingAddress": {"line1": "1 Main", "city": "Austin", "country": "US"},
        "lineItems": [{"lineId": "L1", "sku": sku, "quantity": qty}],
    }


def test_intent_matches_without_vendor_names() -> None:
    score = score_paid_fulfillment_intent(PAID_FULFILLMENT.lower())
    assert score.score >= 6
    plan = match_verified_recipe(PAID_FULFILLMENT)
    assert isinstance(plan, WorkflowPlan)
    assert "demo.paid_order_webhook" in plan.operation_refs
    assert "inventory.put_reservation" in plan.operation_refs
    assert "fulfillment.put_order" in plan.operation_refs


def test_generator_inactive_unbound(workflow_json: dict) -> None:
    wf = workflow_json
    assert wf["active"] is False
    assert any(n["type"] == "n8n-nodes-base.stickyNote" for n in wf["nodes"])
    trigger = next(n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.webhook")
    assert trigger["parameters"]["path"] == "order-paid"
    assert trigger["credentials"]["httpHeaderAuth"]["id"] is None
    for node in wf["nodes"]:
        for cred in (node.get("credentials") or {}).values():
            assert cred.get("id") is None
    sticky = next(n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.stickyNote")
    content = sticky["parameters"]["content"]
    assert "INVENTORY_BASE_URL" in content
    assert "PRIMARY_WAREHOUSE_ID" in content
    assert "BACKUP_WAREHOUSE_ID" in content


def test_scenario_01_primary_warehouse() -> None:
    commerce = CommerceMock()
    commerce.seed_stock(commerce.primary_warehouse, "SKU-1", 5)
    result = simulate_paid_fulfillment(_paid_event(order_id="1"), commerce=commerce)
    assert result.success
    assert result.terminal_node == "Fulfillment Complete"
    assert result.reservation_writes == 1
    assert result.fulfillment_writes == 1
    assert commerce.reservations[result.external_ref]["warehouseId"] == commerce.primary_warehouse


def test_scenario_02_backup_warehouse() -> None:
    commerce = CommerceMock()
    commerce.seed_stock(commerce.backup_warehouse, "SKU-1", 5)
    result = simulate_paid_fulfillment(_paid_event(order_id="2"), commerce=commerce)
    assert result.success
    assert result.reservation_writes == 1
    assert commerce.reservations[result.external_ref]["warehouseId"] == commerce.backup_warehouse


def test_scenario_03_shortage_one_alert() -> None:
    commerce = CommerceMock()
    event = _paid_event(order_id="3")
    result = simulate_paid_fulfillment(event, commerce=commerce)
    assert result.success is False
    assert result.terminal_node == "Alert Inventory Shortage Hold"
    assert result.alert_writes == 1
    assert result.reservation_writes == 0
    assert result.fulfillment_writes == 0
    # Repeated shortage updates same alert ref without duplicate write accounting as new create
    again = simulate_paid_fulfillment(event, commerce=commerce)
    assert again.terminal_node == "Alert Inventory Shortage Hold"
    assert len(commerce.alerts) == 1


def test_scenario_04_concurrent_duplicates() -> None:
    commerce = CommerceMock()
    commerce.seed_stock(commerce.primary_warehouse, "SKU-1", 10)
    event = _paid_event(order_id="4")
    results = simulate_concurrent_paid_events(event, commerce=commerce, workers=2)
    assert all(r.success for r in results)
    assert len(commerce.reservations) == 1
    assert len(commerce.orders) == 1
    assert sum(r.reservation_writes for r in results) == 1
    assert sum(r.fulfillment_writes for r in results) == 1


def test_scenario_05_fulfillment_timeout_reconcile() -> None:
    commerce = CommerceMock()
    commerce.seed_stock(commerce.primary_warehouse, "SKU-1", 5)
    result = simulate_paid_fulfillment(
        _paid_event(order_id="5"),
        commerce=commerce,
        drop_fulfillment_response=True,
    )
    assert result.success
    assert result.terminal_node == "Reconcile Found Existing Fulfillment"
    assert result.fulfillment_writes == 1
    assert len(commerce.orders) == 1


def test_scenario_06_conflicting_quantities_manual_review() -> None:
    commerce = CommerceMock()
    commerce.seed_stock(commerce.primary_warehouse, "SKU-1", 10)
    first = simulate_paid_fulfillment(_paid_event(order_id="6", qty=1), commerce=commerce)
    assert first.success
    commerce.reset_writes()
    second = simulate_paid_fulfillment(_paid_event(order_id="6", qty=9), commerce=commerce)
    assert second.success is False
    assert second.terminal_node == "Alert Conflicting Order Details"
    assert second.alert_writes == 1
    assert second.fulfillment_writes == 0
    assert len(commerce.orders) == 1
