from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_composer.config import Config
from agent_composer.planning.intent import match_verified_recipe, score_order_lifecycle_intent
from agent_composer.planning.pipeline import compose_workflow
from agent_composer.schemas import ClarificationResult, PlannerResponse, WorkflowPlan

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPORT = ROOT / "order-lifecycle.json"

LIFECYCLE = (
    "Create one workflow that handles paid orders, cancellations, shipment updates, and return requests. "
    "Receive all events through one authenticated webhook. Use a visible Switch for event types. "
    "Build an order reference from storefrontId and orderId. Check duplicates before writes. "
    "For paid orders try primary then backup warehouse, allowSplit for split fulfillment, otherwise backorder. "
    "Handle partial cancellation, stale shipments, and mixed return eligibility. No refunds."
)


@pytest.fixture(scope="module")
def stub_config() -> Config:
    return Config(llm_backend="stub", data_dir=DATA, model="qwen2.5:7b")


@pytest.fixture(scope="module")
def workflow_json(stub_config: Config, tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("wf") / "order-lifecycle.json"
    result = compose_workflow(LIFECYCLE, out, config=stub_config, run_import_check=False)
    assert result.ok, result.errors
    compose_workflow(LIFECYCLE, EXPORT, config=stub_config, run_import_check=False)
    return json.loads(out.read_text(encoding="utf-8"))


def test_clarification_empty_question_does_not_crash() -> None:
    parsed = PlannerResponse(result_type="clarification", question=None, reason="need more")
    result = parsed.to_result()
    assert isinstance(result, ClarificationResult)
    assert result.question

    empty = PlannerResponse(result_type="clarification", question="", reason="")
    result2 = empty.to_result()
    assert isinstance(result2, ClarificationResult)
    assert result2.question.strip()

    incomplete = PlannerResponse(result_type="workflow_plan", name=None, trigger=None, steps=None)
    result3 = incomplete.to_result()
    assert isinstance(result3, ClarificationResult)
    assert "source event" in result3.question.lower() or "workflow" in result3.question.lower()


def test_intent_selects_lifecycle_without_vendor_names() -> None:
    score = score_order_lifecycle_intent(LIFECYCLE.lower())
    assert score.score >= 8
    plan = match_verified_recipe(LIFECYCLE)
    assert isinstance(plan, WorkflowPlan)
    assert plan.name == "Order Lifecycle Webhook Router"
    assert "order_service.put_decision" in plan.operation_refs


def test_generator_switch_and_inactive(workflow_json: dict) -> None:
    wf = workflow_json
    assert wf["active"] is False
    switches = [n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.switch"]
    assert any(n["name"] == "Switch Event Type" for n in switches)
    assert any(n["name"] == "Switch Payment Status" for n in switches)
    assert any(n["name"] == "Switch Cancel Shipment State" for n in switches)
    assert any(n["name"] == "Switch Shipment Status" for n in switches)
    assert any(n["name"] == "Switch Return Eligibility" for n in switches)

    event_switch = next(n for n in switches if n["name"] == "Switch Event Type")
    outs = wf["connections"]["Switch Event Type"]["main"]
    assert len(outs) >= 5  # 4 event types + fallback
    targets = {link["node"] for branch in outs for link in (branch or [])}
    assert "Switch Payment Status" in targets
    assert "Manual Review Unknown Event Type" in targets

    for node in wf["nodes"]:
        for cred in (node.get("credentials") or {}).values():
            assert cred.get("id") is None

    sticky = next(n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.stickyNote")
    content = sticky["parameters"]["content"]
    assert "ORDER_SERVICE_BASE_URL" in content
    assert "primary success" in content.lower() or "Synthetic tests" in content
    assert "duplicate" in content.lower()

    # Duplicate / invalid terminals exist and are not HTTP writes
    names = {n["name"] for n in wf["nodes"]}
    assert "Duplicate Event End" in names
    assert "Reject Invalid Input" in names
    assert "Paid Path Complete" in names
    assert "Stale Shipment End" in names
    assert "Return Path Complete" in names


def test_setup_note_lists_required_cases(workflow_json: dict) -> None:
    sticky = next(n for n in workflow_json["nodes"] if n["type"] == "n8n-nodes-base.stickyNote")
    content = sticky["parameters"]["content"].lower()
    for needle in (
        "primary success",
        "backup success",
        "split fulfillment",
        "backorder",
        "partial cancellation",
        "stale shipment",
        "mixed return",
        "duplicate",
    ):
        assert needle in content, needle
