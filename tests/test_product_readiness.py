"""Regression: product-readiness must keep the required PUT and never swap in Slack."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_composer.config import Config
from agent_composer.planning.pipeline import generate_workflow
from agent_composer.render.workflow import render_workflow
from agent_composer.registry.loader import load_registry

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

REQUEST = (
    "When an authenticated webhook delivers a product publish request with requestId and productId, "
    "fetch the product using GET /products/{productId} under the Custom REST API contract. "
    "Create visible branches for already live, needs fixes, ready for review, and lookup failure. "
    "For needs fixes and ready for review, save the result using PUT /publish-requests/{requestId}. "
    "Return the result to the caller. Already-live products and failed lookups must result in zero writes. "
    "Keep publication manual. Remove Slack from this workflow."
)

SHOPIFY_REQUEST = (
    REQUEST
    + " Use Shopify for the product lookup (verified Shopify Admin GraphQL product query)."
)


@pytest.fixture
def cfg() -> Config:
    return Config(llm_backend="stub", data_dir=DATA, model="stub", use_recipes=True)


def _puts(workflow: dict) -> list[dict]:
    out = []
    for n in workflow["nodes"]:
        if n["type"] != "n8n-nodes-base.httpRequest":
            continue
        p = n.get("parameters") or {}
        if str(p.get("method", "")).upper() == "PUT" and "/publish-requests/" in str(p.get("url", "")):
            out.append(n)
    return out


def test_required_put_present_and_slack_absent(cfg: Config) -> None:
    res = generate_workflow(REQUEST, config=cfg)
    assert res.ok, res.errors
    assert res.compiler_path == "recipe:product_readiness"
    assert "custom_rest.put_publish_request" in res.plan.operation_refs
    assert "custom_rest.get_product" in res.plan.operation_refs
    names = [n["name"].lower() for n in res.workflow["nodes"]]
    types = [n["type"] for n in res.workflow["nodes"]]
    assert any("needs fixes" in n for n in names)
    assert any("ready for review" in n for n in names)
    assert any("already live" in n for n in names)
    assert any("lookup failure" in n for n in names)
    assert "n8n-nodes-base.slack" not in types
    assert not any("slack" in n for n in names)
    assert len(_puts(res.workflow)) >= 1


def test_required_api_action_not_replaced_by_unrelated(cfg: Config) -> None:
    """Regression: fail if the required PUT is missing or swapped for Slack/email."""
    res = generate_workflow(REQUEST, config=cfg)
    assert res.ok, res.errors
    writes = [
        n for n in res.workflow["nodes"]
        if n["type"] in {"n8n-nodes-base.httpRequest", "n8n-nodes-base.slack", "n8n-nodes-base.emailSend"}
        and (
            n["type"] != "n8n-nodes-base.httpRequest"
            or str((n.get("parameters") or {}).get("method", "")).upper() in {"POST", "PUT", "PATCH", "DELETE"}
        )
    ]
    puts = _puts(res.workflow)
    assert puts, "required API action PUT /publish-requests/{requestId} is missing"
    bad = [n for n in writes if n["type"] != "n8n-nodes-base.httpRequest" or n not in puts]
    # GET is not a write; filter HTTP writes that are not the publish-request PUT
    http_writes = [
        n for n in writes
        if n["type"] == "n8n-nodes-base.httpRequest"
        and "/publish-requests/" not in str((n.get("parameters") or {}).get("url", ""))
    ]
    unrelated = [n for n in writes if n["type"] in {"n8n-nodes-base.slack", "n8n-nodes-base.emailSend"}] + http_writes
    assert not unrelated, f"required API write replaced by unrelated operation: {[n['name'] for n in unrelated]}"


def test_shopify_named_uses_product_query(cfg: Config) -> None:
    res = generate_workflow(SHOPIFY_REQUEST, config=cfg)
    assert res.ok, res.errors
    assert "shopify.admin_product_get" in res.plan.operation_refs
    assert "custom_rest.put_publish_request" in res.plan.operation_refs
    bodies = [
        str((n.get("parameters") or {}).get("jsonBody", ""))
        for n in res.workflow["nodes"]
        if n["type"] == "n8n-nodes-base.httpRequest"
    ]
    assert any("ProductReadiness" in b or "product(id" in b for b in bodies)


def test_plan_validation_rejects_slack_stand_in(cfg: Config) -> None:
    """If a plan dropped the PUT for Slack, check_requirements must fail."""
    from agent_composer.llm.product_readiness_plan import build_product_readiness_plan
    from agent_composer.planning.requirements import check_requirements
    from agent_composer.schemas import PlanStep

    plan = build_product_readiness_plan()
    # Sabotage: replace PUT steps with Slack notify
    for s in plan.steps:
        if s.operation_ref == "custom_rest.put_publish_request":
            s.operation_ref = "slack.post_message"
            s.node_type = "n8n-nodes-base.slack"
            s.kind = "http"
    reg = load_registry(DATA)
    problems = check_requirements(REQUEST, plan, reg)
    assert any("replaced" in p or "missing" in p for p in problems), problems
