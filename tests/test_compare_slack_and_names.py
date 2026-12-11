"""Regressions: Slack operation-answer binding + unique n8n display names."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from agent_composer.config import Config
from agent_composer.intent.compile import compile_intent
from agent_composer.intent.resolve import match_operation
from agent_composer.intent.schema import (
    ActionSpec,
    ConversationState,
    IntentSpec,
    ServiceRef,
    TriggerSpec,
    Turn,
)
from agent_composer.planning.pipeline import generate_workflow
from agent_composer.registry.loader import load_registry
from agent_composer.render.workflow import render_workflow
from agent_composer.schemas import PlanStep, WorkflowPlan

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

COMPARE = (
    "When an authenticated webhook delivers a productId, fetch the product from Medusa with Product → Get "
    "and from Shopify with the Admin GraphQL product query. Compare the two products for readiness "
    "(title, description, images). If they mismatch, notify a Slack mismatch alert to #ops. "
    "If both lookups succeed and they match, summarize the product. Keep publication manual."
)
SLACK_ANSWER = "Use slack.post_message, POST /api/chat.postMessage."


@pytest.fixture
def registry():
    return load_registry(DATA)


def test_slack_n8n_message_resource_does_not_block_notify(registry) -> None:
    cap = match_operation(
        registry,
        "slack",
        ActionSpec(verb="notify", object="mismatch alert", service=ServiceRef(mode="named", name="Slack")),
    )
    assert cap and cap.id == "slack.post_message"


def test_exact_operation_answer_binds_and_clears_question(registry) -> None:
    """Follow-up naming slack.post_message must bind to notify mismatch alert and clear the gap."""
    intent = IntentSpec(
        goal="compare products",
        trigger=TriggerSpec(
            kind="event",
            event="product compare",
            object="product",
            service=ServiceRef(mode="undecided", name=None),
        ),
        actions=[
            ActionSpec(verb="notify", object="a", service=ServiceRef(mode="named", name="Slack"), destination="ops"),
        ],
    )
    state = ConversationState(
        original_request=COMPARE,
        turns=[Turn(question="Slack is resolved, but the registry has no verified operation to notify a.", answer=SLACK_ANSWER)],
        asked=["Slack is resolved, but the registry has no verified operation to notify a."],
    )
    from agent_composer.intent.compile import _apply_operation_answers

    bound = _apply_operation_answers(intent, state, registry)
    assert bound.actions[0].object == "mismatch alert"
    assert "slack.post_message" in bound.actions[0].operation_hint

    out = compile_intent(intent, registry, state)
    assert out.plan is not None, out.missing
    assert "slack.post_message" in out.plan.operation_refs
    notify = next(s for s in out.plan.steps if s.operation_ref == "slack.post_message")
    assert "mismatch alert" in notify.title.lower()
    assert notify.operation_ref == "slack.post_message"


def test_pipeline_followup_clears_slack_operation_question() -> None:
    cfg = Config(llm_backend="stub", data_dir=DATA, model="stub", use_recipes=False,
                 installed_n8n_packages=frozenset({"@blackswampai/n8n-nodes-medusa"}))
    r1 = generate_workflow(COMPARE, config=cfg)
    # Recipe may take over when use_recipes True; this test forces intent path.
    if r1.ok:
        pytest.skip("intent path already succeeded without clarification")
    assert r1.clarification, r1.errors
    q = r1.clarification.question
    assert "operation" in q.lower() or "slack" in q.lower() or "notify" in q.lower()
    r2 = generate_workflow(
        COMPARE,
        config=cfg,
        clarification_answers=[(q, SLACK_ANSWER)],
        decisions={k: v.model_dump() for k, v in (r1.state.decisions if r1.state else {}).items()},
    )
    assert r2.ok, (r2.errors, r2.clarification.question if r2.clarification else None)
    assert r2.clarification is None or r2.ok
    types = {n["type"] for n in r2.workflow["nodes"]}
    assert "n8n-nodes-base.slack" in types
    slack = next(n for n in r2.workflow["nodes"] if n["type"] == "n8n-nodes-base.slack")
    assert slack["parameters"].get("resource") == "message"
    assert slack["parameters"].get("operation") == "post"


def test_compare_recipe_slack_only_on_mismatch_branch() -> None:
    cfg = Config(llm_backend="stub", data_dir=DATA, model="stub", use_recipes=True,
                 installed_n8n_packages=frozenset({"@blackswampai/n8n-nodes-medusa"}))
    res = generate_workflow(COMPARE, config=cfg)
    assert res.ok, res.errors
    assert res.compiler_path == "recipe:product_compare"
    assert "medusa.admin_get_product" in res.plan.operation_refs
    assert "shopify.admin_product_get" in res.plan.operation_refs
    assert "slack.post_message" in res.plan.operation_refs
    nodes = {n["name"]: n for n in res.workflow["nodes"]}
    assert nodes["Medusa Product Get"]["type"] == "@blackswampai/n8n-nodes-medusa.medusa"
    assert nodes["Medusa Product Get"]["parameters"]["resource"] == "product"
    shop = nodes["Shopify Product Query"]
    assert shop["type"] == "n8n-nodes-base.httpRequest"
    slack = nodes["Slack Mismatch Alert"]
    assert slack["type"] == "n8n-nodes-base.slack"
    # Slack only reachable from mismatch branch (not from lookup failure / match summarize)
    conns = res.workflow["connections"]
    # Find who connects into Slack
    sources = []
    for src, outs in conns.items():
        for branch in outs.get("main") or []:
            for link in branch or []:
                if link.get("node") == "Slack Mismatch Alert":
                    sources.append(src)
    assert sources == ["Products Mismatch?"]
    # Both lookup OK gates exist before compare/slack
    assert "Medusa Lookup OK?" in nodes and "Shopify Lookup OK?" in nodes
    assert "Both Product Lookups OK?" in nodes


def test_distinct_steps_sharing_display_name_get_unique_names(registry) -> None:
    plan = WorkflowPlan(
        name="Dup titles",
        summary="two evaluates",
        trigger=PlanStep(
            id="trigger", kind="trigger", title="Hook", operation_ref="core.webhook",
            node_type="n8n-nodes-base.webhook", next="evaluate_product",
        ),
        steps=[
            PlanStep(id="evaluate_product", kind="code", title="Evaluate Product Readiness",
                     node_type="n8n-nodes-base.code", parameters={"jsCode": "return { json: $json };"}, next="evaluate_product_2"),
            PlanStep(id="evaluate_product_2", kind="code", title="Evaluate Product Readiness",
                     node_type="n8n-nodes-base.code", parameters={"jsCode": "return { json: $json };"}, next="summarize_product"),
            PlanStep(id="summarize_product", kind="code", title="Summarize Product",
                     node_type="n8n-nodes-base.code", parameters={"jsCode": "return { json: $json };"}, next="summarize_product_2"),
            PlanStep(id="summarize_product_2", kind="code", title="Summarize Product",
                     node_type="n8n-nodes-base.code", parameters={"jsCode": "return { json: $json };"}, next="done"),
            PlanStep(id="done", kind="noop", title="Done", node_type="n8n-nodes-base.noOp"),
        ],
        operation_refs=["core.webhook"],
    )
    wf = render_workflow(plan, registry)
    names = [n["name"] for n in wf["nodes"] if n["type"] != "n8n-nodes-base.stickyNote"]
    assert len(names) == len(set(names)), Counter(names)
    ids = [n["id"] for n in wf["nodes"]]
    assert len(ids) == len(set(ids))
    # Connections use final unique names
    for src, outs in wf["connections"].items():
        assert src in names or src == "Setup Note"
        for branch in outs.get("main") or []:
            for link in branch or []:
                assert link["node"] in names


def test_renderer_rejects_duplicate_step_emission(registry) -> None:
    """Same step id listed twice must fail before export (not silently duplicate a node)."""
    dup = PlanStep(id="a", kind="noop", title="Same", node_type="n8n-nodes-base.noOp")
    plan = WorkflowPlan(
        name="Dup emit",
        summary="t",
        trigger=PlanStep(id="trigger", kind="trigger", title="T", operation_ref="core.webhook",
                         node_type="n8n-nodes-base.webhook", next="a"),
        steps=[dup, dup],
        operation_refs=["core.webhook"],
    )
    with pytest.raises(ValueError, match="Duplicate step emission"):
        render_workflow(plan, registry)


def test_expression_refs_rewrite_to_unique_names(registry) -> None:
    plan = WorkflowPlan(
        name="Expr",
        summary="t",
        trigger=PlanStep(id="trigger", kind="trigger", title="Hook", operation_ref="core.webhook",
                         node_type="n8n-nodes-base.webhook", next="only"),
        steps=[
            PlanStep(
                id="only",
                kind="code",
                title="Only Step",
                node_type="n8n-nodes-base.code",
                parameters={"jsCode": "return $('Only Step').first().json;"},
            ),
        ],
        operation_refs=["core.webhook"],
    )
    wf = render_workflow(plan, registry)
    code = next(n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.code")
    assert "$('Only Step')" in code["parameters"]["jsCode"]
    names = [n["name"] for n in wf["nodes"] if n["type"] != "n8n-nodes-base.stickyNote"]
    assert len(names) == len(set(names))
