"""Acceptance tests for free-form requests: named, delegated, ambiguous, custom contract, distinct, model down."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_composer.config import Config
from agent_composer.intent.resolve import find_integration
from agent_composer.planning.pipeline import generate_workflow
from agent_composer.registry.loader import load_registry
from agent_composer.render.fingerprint import graph_fingerprint, graph_summary
from agent_composer.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ACME = ROOT / "fixtures" / "acme_loyalty.contract.yaml"

READINESS = (
    "Check Shopify product readiness. When a product changes, read it and decide whether it is ready to publish "
    "(title, description, at least one image, price, SKU), then save the readiness result on the product."
)
READINESS_ANSWER = (
    "Use Shopify Plus. Read the product with Shopify Admin GraphQL's product query and save the result using metafieldsSet."
)
SEARCH = "Update a search index when a product changes. Choose a service with a free tier."
WEEKLY = "Every Monday at 8am, email a weekly report of last week's Shopify orders to ops@example.com."
NOTIFY = "Send a notification when an order is ready."


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config(llm_backend="stub", data_dir=DATA, model="stub")


def _gen(text, cfg, **kw):
    return generate_workflow(text, config=cfg, **kw)


def _nodes(wf):
    return {n["name"]: n for n in wf["nodes"]}


def test_aliases_resolve_to_canonical_registry_entry() -> None:
    reg = load_registry(DATA)
    for alias in ["Shopify Plus", "shopify", "Shopify Admin GraphQL", "SHOPIFY ADMIN API"]:
        assert find_integration(reg, alias) == "shopify_plus", alias
    assert find_integration(reg, "Mars OMS") is None


def test_readiness_answer_is_used_not_reasked_through_api(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_COMPOSER_LLM", "stub")
    monkeypatch.setenv("AGENT_COMPOSER_MODEL", "stub")
    client = TestClient(create_app())
    first = client.post("/api/generate", json={"request": READINESS}).json()
    # Shopify is named, so the platform must not be re-opened.
    assert first.get("missing_contract") != "platform_selection"
    # The browser repro: the user answers the old generic question; the answer must be applied.
    follow = client.post("/api/generate", json={
        "request": READINESS,
        "answers": [{"question": "Which verified platforms and operations should this automation use?",
                     "answer": READINESS_ANSWER}],
        "decisions": first["state"]["decisions"],
    }).json()
    assert follow["status"] == "ok", follow
    assert follow.get("question") is None
    ops = {d["capability"] for d in follow["state"]["decisions"].values()}
    assert {"shopify.admin_product_get", "shopify.metafields_set", "shopify.products_update"} <= ops
    body = " ".join(str(n["parameters"]) for n in follow["workflow"]["nodes"])
    assert "metafieldsSet" in body and "product(id: $id)" in body


def test_named_service_resolves_or_names_the_exact_missing_operation(cfg) -> None:
    res = _gen("Use Shopify Plus to check product readiness.", cfg)
    assert res.ok, res.errors
    assert res.state.decisions["trigger"].capability == "shopify.products_update"
    assert any(n["name"] == "Evaluate Product Readiness" for n in res.workflow["nodes"])
    missing = _gen("Use Shopify Plus to delete every customer's loyalty tier.", cfg)
    if not missing.ok and missing.clarification:
        assert "platform" not in missing.clarification.question.lower()


def test_resolved_platform_survives_unavailable_operation(cfg) -> None:
    res = _gen("When a Shopify order is paid, add loyalty points for the customer in Acme Loyalty, then notify "
               "the customer about their new tier through Acme Loyalty.", cfg, extra_contracts=[ACME])
    assert not res.ok and res.workflow is None
    assert res.state.decisions["trigger"].integration == "shopify_plus"
    assert res.state.decisions["action:1"].integration == "acme_loyalty"
    q = res.clarification.question
    assert "Acme Loyalty" in q and "notify" in q
    assert "Supported operations" in q or "operation" in q.lower()


def test_delegated_choice_picks_free_tier_service_without_asking(cfg) -> None:
    res = _gen(SEARCH, cfg)
    assert res.ok and res.clarification is None, res.errors
    d = res.state.decisions["action:0"]
    assert d.source == "delegated" and d.integration == "algolia" and "free tier" in d.reason
    sticky = _nodes(res.workflow)["Setup Note"]["parameters"]["content"]
    assert "delegated" in sticky and "algolia" in sticky.lower()


def test_delegated_self_hosted_constraint_changes_choice(cfg) -> None:
    res = _gen("Update a search index when a product changes. Pick any service I can self-host.", cfg)
    assert res.ok, res.errors
    assert res.state.decisions["action:0"].integration == "meilisearch"


def test_real_ambiguity_asks_specific_question_then_advances(cfg) -> None:
    first = _gen(NOTIFY, cfg)
    assert not first.ok and first.clarification
    q = first.clarification.question.lower()
    assert "notification" in q and ("email" in q or "slack" in q) and "platform" not in q
    second = _gen(NOTIFY, cfg, clarification_answers=[(first.clarification.question, "Email warehouse@example.com.")])
    assert second.ok, second.errors
    email = next(n for n in second.workflow["nodes"] if n["type"] == "n8n-nodes-base.emailSend")
    assert email["parameters"]["toEmail"] == "warehouse@example.com"


def test_custom_contract_is_used_for_requested_operation(cfg) -> None:
    res = _gen("When a Shopify order is paid, add loyalty points for the customer in Acme Loyalty.", cfg,
               extra_contracts=[ACME])
    assert res.ok, res.errors
    assert "acme.add_points" in res.plan.operation_refs
    http = [n for n in res.workflow["nodes"] if n["type"] == "n8n-nodes-base.httpRequest"]
    assert any("/v2/members/" in n["parameters"]["url"] for n in http)


def test_unknown_service_asks_for_its_contract(cfg) -> None:
    res = _gen("When an order is placed, send it to Mars OMS.", cfg)
    assert not res.ok and res.workflow is None
    assert "Mars OMS" in res.clarification.question and "contract" in res.clarification.question


def test_distinct_requests_in_same_session_differ(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_COMPOSER_LLM", "stub")
    monkeypatch.setenv("AGENT_COMPOSER_MODEL", "stub")
    client = TestClient(create_app())
    a = client.post("/api/generate", json={"request": SEARCH, "request_id": "s1"}).json()
    b = client.post("/api/generate", json={"request": WEEKLY, "request_id": "s2"}).json()
    assert a["status"] == b["status"] == "ok"
    sa, sb = graph_summary(a["workflow"]), graph_summary(b["workflow"])
    assert sa["triggers"] == ["n8n-nodes-base.webhook"] and sb["triggers"] == ["n8n-nodes-base.scheduleTrigger"]
    assert graph_fingerprint(a["workflow"]) != graph_fingerprint(b["workflow"])
    assert {d["capability"] for d in a["state"]["decisions"].values()} != {d["capability"] for d in b["state"]["decisions"].values()}


def test_new_request_does_not_inherit_prior_decisions(cfg) -> None:
    first = _gen(SEARCH, cfg)
    fresh = _gen(WEEKLY, cfg)
    assert "algolia" not in {d.integration for d in fresh.state.decisions.values()}
    assert first.state is not fresh.state


class _ScriptedAnalyzer:
    """Replays intents shaped like the ones qwen2.5:7b actually produced in live runs."""

    name = "scripted"

    def __init__(self, result):
        self.result = result
        self.last_call = None

    def analyze(self, state, registry, feedback=None):
        return self.result


def _with_model(monkeypatch, intent):
    from agent_composer.planning import pipeline as pl

    monkeypatch.setattr(pl, "_make_analyzer", lambda c: _ScriptedAnalyzer(intent))


def test_live_model_slips_are_normalized_not_exported_wrong(cfg, monkeypatch) -> None:
    from agent_composer.intent.schema import ActionSpec as A, IntentSpec, ScheduleSpec, ServiceRef as S, TriggerSpec

    # Live slip 1: extra "read product" with a delegated service although the trigger carries the product.
    _with_model(monkeypatch, IntentSpec(goal="Update a search index when a product changes", constraints=["free_tier"],
        trigger=TriggerSpec(kind="event", event="product changes", object="product"),
        actions=[A(verb="read", object="product", service=S(mode="delegated")),
                 A(verb="update", object="search index", service=S(mode="delegated"), destination="n/a")]))
    res = _gen(SEARCH, cfg)
    assert res.ok, res.errors
    assert {d.integration for d in res.state.decisions.values()} == {"core", "algolia"}

    # Live slip 2: "check orders" on a schedule with no read and no summary → read + summarize are restored.
    _with_model(monkeypatch, IntentSpec(goal="Email a weekly report of last week's Shopify orders",
        trigger=TriggerSpec(kind="schedule", schedule=ScheduleSpec(frequency="weekly", weekday="monday", hour=8)),
        actions=[A(verb="check", object="orders", service=S(mode="named", name="Shopify Plus"), operation_hint="shopify.get_order"),
                 A(verb="notify", object="orders", service=S(mode="named", name="Email (SMTP)"), destination="ops@example.com")]))
    res = _gen(WEEKLY, cfg)
    assert res.ok, res.errors
    types = [n["type"] for n in res.workflow["nodes"]]
    assert "n8n-nodes-base.shopify" in types and "n8n-nodes-base.emailSend" in types
    shop = next(n for n in res.workflow["nodes"] if n["type"] == "n8n-nodes-base.shopify")
    assert shop["parameters"]["operation"] == "getAll"
    assert any(n["name"].startswith("Summarize") for n in res.workflow["nodes"])

    # Live slip 3: "notify order" via email plus a read through "Core n8n" → email still resolves.
    _with_model(monkeypatch, IntentSpec(goal="Send a notification when an order is ready",
        trigger=TriggerSpec(kind="event", event="order is ready", object="order"),
        actions=[A(verb="read", object="order", service=S(mode="named", name="Core n8n")),
                 A(verb="notify", object="order", service=S(mode="named", name="Email (SMTP)"), destination="warehouse@example.com")]))
    res = _gen(NOTIFY, cfg)
    assert res.ok, res.errors
    assert "email.send" in {d.capability for d in res.state.decisions.values()}


def test_model_platform_question_is_overridden_when_user_delegated(cfg, monkeypatch) -> None:
    from agent_composer.intent.schema import PlannerClarification

    _with_model(monkeypatch, PlannerClarification(question="Which search platform should I use?", missing="service"))
    res = _gen(SEARCH, cfg)
    # The model may not make the user pick when the choice was delegated: no platform question is returned.
    assert not (res.clarification and "platform" in res.clarification.question.lower())


def test_model_unavailable_shows_error_and_no_workflow(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_COMPOSER_LLM", "ollama")
    monkeypatch.setenv("AGENT_COMPOSER_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("AGENT_COMPOSER_OLLAMA_HOST", "http://127.0.0.1:9")
    client = TestClient(create_app())
    res = client.post("/api/generate", json={"request": SEARCH, "request_id": "down-1"})
    data = res.json()
    assert res.status_code == 503 and data["status"] == "error" and data["error_kind"] == "model_unavailable"
    assert data["workflow"] is None and "Ollama" in data["message"]
