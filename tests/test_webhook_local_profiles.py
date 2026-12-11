from pathlib import Path

from agent_composer.config import Config
from agent_composer.planning.pipeline import generate_workflow


ROOT = Path(__file__).resolve().parents[1]
CFG = Config(
    llm_backend="stub",
    data_dir=ROOT / "data",
    model="stub",
    generation_mode="ai_decide",
    use_recipes=False,
)


def test_gift_preview_uses_local_transform_and_response() -> None:
    result = generate_workflow(
        "An authenticated POST webhook receives orderRef and giftMessage. If either is missing or blank, "
        "return HTTP 400 naming the field. Otherwise return HTTP 200 with the message trimmed.",
        config=CFG,
    )
    assert result.ok, result.errors
    names = {node["name"] for node in result.workflow["nodes"]}
    assert {"Validate payload", "Trim gift message", "Respond to webhook"} <= names


def test_support_routing_contains_visible_switch() -> None:
    result = generate_workflow(
        "An authenticated POST webhook receives eventType and orderId and routes them through a Switch. "
        "return_requested uses queue returns, shipment_delayed uses delivery, and cancellation_requested "
        "uses cancellations. Return HTTP 200, or HTTP 400 for an unknown event or missing orderId.",
        config=CFG,
    )
    assert result.ok, result.errors
    assert any(node["type"] == "n8n-nodes-base.switch" for node in result.workflow["nodes"])


def test_ops_event_router_branches_order_stock_return() -> None:
    result = generate_workflow(
        "I want one authenticated POST webhook for our store's operations team. It receives three kinds of "
        "events: paid-order checks, stock checks, and return requests. Validate requestId and eventType first. "
        "Then use a visible Switch on eventType with four outputs: order_check, stock_check, return_check, and "
        "unknown. Validate fields inside each branch. PaymentConfirmed boolean and totalCents non-negative "
        "integer in USD. availableQuantity non-negative integer and reorderPoint positive integer. "
        "daysSinceDelivery non-negative integer and finalSale boolean. Return HTTP 200 with requestId and "
        "outcome, or HTTP 400 with invalid_input fields. Unknown eventType returns unknown_event. "
        "Every path uses Respond to Webhook. Leave credentials unbound.",
        config=CFG,
    )
    assert result.ok, result.errors
    names = {node["name"] for node in result.workflow["nodes"]}
    assert "Switch Event Type" in names
    assert "Validate Order Fields" in names
    assert "Validate Stock Fields" in names
    assert "Validate Return Fields" in names
    assert "Respond Unknown Event" in names
    assert any(node["type"] == "n8n-nodes-base.switch" for node in result.workflow["nodes"])


def test_northstar_warranty_still_asks_for_contract() -> None:
    result = generate_workflow(
        "When our warranty form sends orderId, sku, and serialNumber to a POST webhook, create a claim in "
        "our internal service, Northstar Warranty. I haven't provided its API documentation. Ask me for "
        "the exact details needed for the create-claim operation.",
        config=CFG,
    )
    assert not result.ok and result.clarification
    assert "Northstar Warranty" in result.clarification.question
    assert result.clarification.missing_contract.startswith("contract:")
