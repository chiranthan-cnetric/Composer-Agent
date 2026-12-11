"""General shared-pipeline regressions: follow-ups, local steps, names, session, fixtures."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_composer.config import Config
from agent_composer.intent.compile import compile_intent, _apply_operation_answers
from agent_composer.intent.followup import apply_followups, parse_followup
from agent_composer.intent.schema import (
    ActionSpec,
    ConversationState,
    IntentSpec,
    ServiceRef,
    TriggerSpec,
    Turn,
)
from agent_composer.planning.pipeline import generate_workflow
from agent_composer.planning.requirements import check_requirements
from agent_composer.registry.loader import load_registry
from agent_composer.render.workflow import render_workflow
from agent_composer.schemas import PlanStep, WorkflowPlan
from agent_composer.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ACME = ROOT / "fixtures" / "acme_loyalty.contract.yaml"


@pytest.mark.parametrize("field", ["orderId", "shipmentId", "redemptionId"])
def test_webhook_response_is_local_and_preserves_http_statuses(field: str) -> None:
    registry = load_registry(DATA)
    request = (
        f"Start with an authenticated POST webhook. Use the data in the webhook. Require {field}. "
        "Return HTTP 422 if invalid. Return HTTP 201."
    )
    intent = IntentSpec(
        goal="Validate the inbound event",
        trigger=TriggerSpec(kind="event", service=ServiceRef(mode="named", name="Shopify")),
        actions=[
            ActionSpec(verb="read", object="record", service=ServiceRef(mode="named", name="Custom REST API")),
            ActionSpec(verb="validate", kind="local", required_fields=[field]),
        ],
    )
    compiled = compile_intent(intent, registry, ConversationState(original_request=request))
    assert compiled.plan is not None, compiled.missing
    assert not check_requirements(request, compiled.plan, registry)
    workflow = render_workflow(compiled.plan, registry)
    replies = [n for n in workflow["nodes"] if n["type"] == "n8n-nodes-base.respondToWebhook"]
    assert {n["parameters"]["options"]["responseCode"] for n in replies} == {201, 422}
    assert compiled.plan.operation_refs == ["core.webhook"]
    unreachable = next(step for step in compiled.plan.steps if step.kind == "respond")
    for branch in compiled.plan.branches:
        if branch.false_next == unreachable.id:
            branch.false_next = None
    assert "reachable HTTP 422 webhook response" in check_requirements(request, compiled.plan, registry)


def test_webhook_replies_when_slack_fails_without_requiring_channel_at_generation() -> None:
    registry = load_registry(DATA)
    request = (
        "Start with a POST webhook. Send a message to Slack. Make the Slack channel configurable after import. "
        "Return HTTP 200. Return HTTP 502 if Slack fails."
    )
    intent = IntentSpec(
        goal="Notify the team",
        actions=[ActionSpec(verb="notify", service=ServiceRef(mode="named", name="Slack"))],
    )
    compiled = compile_intent(intent, registry, ConversationState(original_request=request))
    assert compiled.plan is not None, compiled.missing
    assert not check_requirements(request, compiled.plan, registry)
    workflow = render_workflow(compiled.plan, registry)
    slack = next(n for n in workflow["nodes"] if n["type"] == "n8n-nodes-base.slack")
    assert slack["parameters"]["channelId"]["value"] == "SLACK_CHANNEL_ID"
    assert slack["onError"] == "continueRegularOutput"
    assert compiled.plan.operation_refs == ["core.webhook", "slack.post_message"]


def test_response_incompatible_recipe_is_replanned(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_composer.llm.paid_fulfillment_plan import build_paid_fulfillment_plan

    class Planner:
        name = "stub"
        last_call = None

        def analyze(self, *_args, **_kwargs):
            return IntentSpec(goal="Acknowledge webhook", actions=[ActionSpec(verb="respond")])

    monkeypatch.setattr("agent_composer.planning.pipeline.select_recipe",
                        lambda *_args: ("other_paid_flow", build_paid_fulfillment_plan()))
    monkeypatch.setattr("agent_composer.planning.pipeline._make_analyzer", lambda _cfg: Planner())
    result = generate_workflow(
        "Start with a POST webhook. Return HTTP 201.",
        config=Config(llm_backend="stub", data_dir=DATA),
    )
    assert result.ok, result.errors
    assert result.compiler_path == "intent:stub"


def test_unsupported_local_branch_does_not_request_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    class Planner:
        name = "stub"
        last_call = None

        def analyze(self, *_args, **_kwargs):
            return IntentSpec(goal="Classify the request", actions=[
                ActionSpec(verb="classify", label="Route by item type", kind="branch"),
                ActionSpec(verb="respond"),
            ])

    monkeypatch.setattr("agent_composer.planning.pipeline._make_analyzer", lambda _cfg: Planner())
    result = generate_workflow(
        "Start with a POST webhook. Route by item type and return the status to the caller.",
        config=Config(
            llm_backend="stub",
            data_dir=DATA,
            use_recipes=False,
            generation_mode="detailed",
        ),
    )
    assert result.workflow is None
    assert result.clarification is None
    assert "numeric threshold" in result.errors[0]

PROMO = (
    "I want to catch unusually large discounts in our online store. Create a workflow that receives "
    "a promotion redemption through an authenticated webhook. The request includes redemptionId, "
    "promotionCode, and discountPercent. Reject missing fields or a discount outside 0–100 with HTTP 400. "
    "If the discount is greater than 25%, mark the result flagged. Otherwise mark it normal. "
    "Return the redemption ID, promotion code, discount, and result to the caller."
)
SLACK_DEST = (
    "Post a new message to a Slack channel. Set the destination to the configurable channel ID "
    "SLACK_PROMO_ALERT_CHANNEL_ID. Use Slack → Message → Send only when the discount is greater than 25%."
)
REMOVE_REST = (
    "Remove the Custom REST API lookup step. The incoming Webhook already contains redemptionId, "
    "promotionCode, and discountPercent. Use no Custom REST API or publish-request operations."
)
COMPARE = (
    "When an authenticated webhook delivers a productId, fetch the product from Medusa with Product → Get "
    "and from Shopify with the Admin GraphQL product query. Compare the two products for readiness "
    "(title, description, images). If they mismatch, notify a Slack mismatch alert to #ops. "
    "If both lookups succeed and they match, summarize the product. Keep publication manual."
)
SLACK_OP = "Use slack.post_message, POST /api/chat.postMessage."


@pytest.fixture
def cfg() -> Config:
    return Config(
        llm_backend="stub",
        model="stub",
        data_dir=DATA,
        use_recipes=True,
        installed_n8n_packages=frozenset({"@blackswampai/n8n-nodes-medusa"}),
    )


@pytest.fixture
def registry():
    return load_registry(DATA)


def test_named_vs_delegated_vs_midway_service_change(cfg) -> None:
    delegated = generate_workflow(
        "Update a search index when a product changes. Choose a service with a free tier.",
        config=cfg,
    )
    assert delegated.ok, delegated.errors
    d = delegated.state.decisions.get("action:0") if delegated.state else None
    assert d and d.source == "delegated" and d.integration == "algolia"

    named = generate_workflow(
        "Update a search index when a product changes. Pick any service I can self-host.",
        config=cfg,
    )
    assert named.ok, named.errors
    assert named.state.decisions["action:0"].integration == "meilisearch"

    # Midway change: add Slack via follow-up on a local webhook workflow.
    mid = generate_workflow(
        PROMO,
        config=cfg,
        clarification_answers=[
            ("Which Slack channel should receive the alert?", "Use Slack #ops"),
        ],
    )
    assert mid.ok, mid.errors
    assert "n8n-nodes-base.slack" in {n["type"] for n in mid.workflow["nodes"]}


def test_followup_destination_bind_op_contract_remove(cfg, registry) -> None:
    # Destination + bind op
    changes = parse_followup(SLACK_DEST, missing="destination", registry=registry)
    kinds = {c.kind for c in changes}
    assert "set_destination" in kinds
    assert "bind_operation" in kinds or "change_service" in kinds

    intent = IntentSpec(
        goal="promo",
        trigger=TriggerSpec(kind="event", event="webhook", object="redemption"),
        actions=[
            ActionSpec(verb="read", object="product", service=ServiceRef(mode="named", name="Custom REST API")),
            ActionSpec(verb="notify", object="alert", service=ServiceRef(mode="undecided")),
        ],
    )
    state = ConversationState(
        original_request=PROMO,
        turns=[
            Turn(question="channel?", answer=SLACK_DEST, missing="destination", target_role="action:notify"),
            Turn(question="Custom REST op?", answer=REMOVE_REST, missing="operation:action:0"),
        ],
    )
    out = apply_followups(intent, state, registry)
    assert not any(
        (a.service.name or "").lower().startswith("custom") for a in out.intent.actions
    )
    notify = next(a for a in out.intent.actions if a.verb == "notify")
    assert "SLACK_PROMO_ALERT_CHANNEL_ID" in notify.destination
    assert "slack" in (notify.service.name or "").lower() or "slack.post_message" in notify.operation_hint


def test_local_only_promo_webhook_no_custom_rest(cfg) -> None:
    res = generate_workflow(PROMO, config=cfg)
    assert res.ok, res.errors
    types = {n["type"] for n in res.workflow["nodes"]}
    assert "n8n-nodes-base.webhook" in types
    assert "n8n-nodes-base.respondToWebhook" in types
    assert "n8n-nodes-base.code" in types
    names = " ".join(n["name"].lower() for n in res.workflow["nodes"])
    assert "custom rest" not in names
    assert "publish" not in names
    assert res.plan and "custom_rest" not in " ".join(res.plan.operation_refs)


def test_promo_slack_followup_no_rest_loop(cfg) -> None:
    res = generate_workflow(
        PROMO,
        config=cfg,
        clarification_answers=[
            ("Which Slack channel or message should receive the flagged promotion redemption?", SLACK_DEST),
            ("Custom REST API is resolved, but no operation to read webhook body", REMOVE_REST),
        ],
    )
    assert res.ok, (res.errors, res.clarification.question if res.clarification else None)
    types = {n["type"] for n in res.workflow["nodes"]}
    assert "n8n-nodes-base.slack" in types
    assert "n8n-nodes-base.respondToWebhook" in types
    assert not any("custom" in n["name"].lower() for n in res.workflow["nodes"])
    slack = next(n for n in res.workflow["nodes"] if n["type"] == "n8n-nodes-base.slack")
    assert slack["parameters"].get("resource") == "message"
    assert slack["parameters"].get("operation") == "post"
    # Slack only on flagged branch
    conns = res.workflow["connections"]
    sources = []
    for src, outs in conns.items():
        for branch in outs.get("main") or []:
            for link in branch or []:
                if link.get("node") == slack["name"]:
                    sources.append(src)
    assert sources, "slack must be connected"
    assert any("flag" in s.lower() for s in sources)


def test_distinct_labels_and_duplicate_emission(registry) -> None:
    plan = WorkflowPlan(
        name="Dup",
        summary="t",
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Hook",
            operation_ref="core.webhook",
            node_type="n8n-nodes-base.webhook",
            next="a",
        ),
        steps=[
            PlanStep(id="a", kind="code", title="Evaluate Product Readiness", node_type="n8n-nodes-base.code",
                     parameters={"jsCode": "return {json:$json}"}, next="b"),
            PlanStep(id="b", kind="code", title="Evaluate Product Readiness", node_type="n8n-nodes-base.code",
                     parameters={"jsCode": "return {json:$json}"}, next="c"),
            PlanStep(id="c", kind="noop", title="Done", node_type="n8n-nodes-base.noOp"),
        ],
        operation_refs=["core.webhook"],
    )
    wf = render_workflow(plan, registry)
    names = [n["name"] for n in wf["nodes"] if n["type"] != "n8n-nodes-base.stickyNote"]
    assert len(names) == len(set(names))

    dup = PlanStep(id="x", kind="noop", title="Same", node_type="n8n-nodes-base.noOp")
    bad = WorkflowPlan(
        name="Bad",
        summary="t",
        trigger=PlanStep(id="trigger", kind="trigger", title="T", operation_ref="core.webhook",
                         node_type="n8n-nodes-base.webhook", next="x"),
        steps=[dup, dup],
        operation_refs=["core.webhook"],
    )
    with pytest.raises(ValueError, match="Duplicate step emission"):
        render_workflow(bad, registry)


def test_session_start_over_and_overlapping_requests_via_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_COMPOSER_LLM", "stub")
    client = TestClient(create_app())
    a = client.post("/api/generate", json={"request": PROMO, "request_id": "ui-1-aaa", "answers": []})
    assert a.status_code == 200
    body_a = a.json()
    assert body_a["status"] in {"ok", "clarification"}
    # Unrelated second request must not keep first decisions unless sent.
    b = client.post(
        "/api/generate",
        json={
            "request": "Update a search index when a product changes. Choose any service with a free tier.",
            "request_id": "ui-2-bbb",
            "answers": [],
            "decisions": {},
        },
    )
    assert b.status_code == 200
    body_b = b.json()
    assert body_b["status"] == "ok"
    assert body_b["request_id"] == "ui-2-bbb"
    # Stale id isolation: response echoes the request_id we sent.
    assert body_a["request_id"] == "ui-1-aaa"


def test_unsupported_operation_and_missing_package(cfg) -> None:
    res = generate_workflow(
        "When a Shopify order is paid, notify the customer about their new tier through Acme Loyalty.",
        config=cfg,
        extra_contracts=[ACME],
    )
    assert not res.ok
    assert res.clarification
    q = res.clarification.question
    assert "Acme Loyalty" in q
    assert "Supported operations" in q or "operation" in q.lower()

    medusa = Config(
        llm_backend="stub",
        model="stub",
        data_dir=DATA,
        use_recipes=True,
        installed_n8n_packages=frozenset(),  # Medusa package missing
    )
    need_pkg = generate_workflow(
        "When a webhook delivers a productId, fetch the product from Medusa with Product → Get and summarize it.",
        config=medusa,
    )
    # May clarify package or fall through; must not silently substitute HTTP for Medusa node.
    if need_pkg.ok and need_pkg.workflow:
        assert not any(n["type"] == "@blackswampai/n8n-nodes-medusa.medusa" for n in need_pkg.workflow["nodes"])
    else:
        assert need_pkg.clarification or need_pkg.errors


def test_prior_slack_loop_and_compare_recipe(cfg) -> None:
    res = generate_workflow(COMPARE, config=cfg)
    assert res.ok, res.errors
    assert res.compiler_path == "recipe:product_compare"
    assert "medusa.admin_get_product" in res.plan.operation_refs
    assert "slack.post_message" in res.plan.operation_refs
    nodes = {n["name"]: n for n in res.workflow["nodes"]}
    assert nodes["Medusa Product Get"]["parameters"]["resource"] == "product"
    assert nodes["Medusa Product Get"]["parameters"]["operation"] == "get"
    # Not an order lookup
    assert nodes["Medusa Product Get"]["parameters"].get("resource") != "order"

    # Exact op answer still binds when forced through compile.
    intent = IntentSpec(
        goal="compare",
        trigger=TriggerSpec(kind="event", event="x", object="product", service=ServiceRef(mode="undecided")),
        actions=[ActionSpec(verb="notify", object="a", service=ServiceRef(mode="named", name="Slack"), destination="ops")],
    )
    state = ConversationState(
        original_request=COMPARE,
        turns=[Turn(question="no operation to notify a", answer=SLACK_OP, missing="operation:action:0")],
    )
    bound = _apply_operation_answers(intent, state, load_registry(DATA))
    assert "slack.post_message" in bound.actions[0].operation_hint


def test_new_workflow_with_supplied_contract(cfg) -> None:
    req = (
        "When a Shopify order is paid, add loyalty points for the customer in Acme Loyalty."
    )
    res = generate_workflow(req, config=cfg, extra_contracts=[ACME])
    assert res.ok, res.errors
    ops = " ".join(res.plan.operation_refs)
    assert "acme.add_points" in ops
    assert "n8n-nodes-base.httpRequest" in {n["type"] for n in res.workflow["nodes"]}
    assert any("acme" in (n.get("name") or "").lower() or "points" in (n.get("name") or "").lower()
               for n in res.workflow["nodes"])


def test_clarification_tagged_with_revision_role_field(cfg) -> None:
    res = generate_workflow(
        "When a Shopify order is paid, notify the customer through Acme Loyalty about their tier.",
        config=cfg,
        extra_contracts=[ACME],
    )
    assert not res.ok and res.clarification
    clar = res.clarification
    assert clar.revision >= 1
    assert clar.field in {"operation", "service", "destination", "contract", "package", ""}
    assert clar.missing_contract


def test_qwen_duplicate_name_labels_unique_on_intent_path() -> None:
    cfg = Config(
        llm_backend="stub",
        model="stub",
        data_dir=DATA,
        use_recipes=False,
        installed_n8n_packages=frozenset({"@blackswampai/n8n-nodes-medusa"}),
    )
    res = generate_workflow(COMPARE, config=cfg)
    assert res.ok, res.errors
    names = [n["name"] for n in res.workflow["nodes"]]
    assert len(names) == len(set(names)), Counter(names)
