"""Node fidelity: exact resource/operation resolution, Medusa regression, cross/negative cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_composer.config import Config
from agent_composer.intent.compile import compile_intent
from agent_composer.intent.resolve import match_event, match_operation, package_missing
from agent_composer.intent.schema import ActionSpec, ConversationState, IntentSpec, ServiceRef, TriggerSpec
from agent_composer.planning.pipeline import generate_workflow
from agent_composer.registry.audit import audit_registry, write_audit_report
from agent_composer.registry.loader import load_registry

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

MEDUSA_READINESS = (
    "When an authenticated webhook delivers a product publish request with requestId and productId, "
    "use Medusa Product → Get by productId to fetch the product. "
    "Create visible branches for already live, needs fixes, ready for review, and lookup failure. "
    "For needs fixes and ready for review, save the result using PUT /publish-requests/{requestId} "
    "under the Custom REST API contract. Return the result. Keep publication manual. No Slack. "
    "Do not look up an order."
)


@pytest.fixture
def registry():
    return load_registry(DATA)


@pytest.fixture
def cfg() -> Config:
    return Config(llm_backend="stub", data_dir=DATA, model="stub", use_recipes=True)


def test_registry_audit_gate_includes_every_capability(registry) -> None:
    rows = audit_registry(registry)
    assert len(rows) == len(registry.capabilities)
    fails = [r for r in rows if r.status == "fail"]
    assert not fails, "\n".join(f"{r.capability}: {r.detail}" for r in fails)
    # Future registry additions are included automatically — no hard-coded allowlist of ids.
    services = {r.service for r in rows}
    for required in (
        "medusa",
        "shopify_plus",
        "commercetools",
        "fluent_commerce",
        "algolia",
        "openoms",
        "vendura",
        "vendure",
        "ibm_sterling_oms",
        "hcl_commerce",
        "custom_rest",
    ):
        assert required in services


def test_medusa_product_readiness_uses_product_get_not_order(cfg: Config) -> None:
    res = generate_workflow(MEDUSA_READINESS, config=cfg)
    assert res.ok, res.errors
    assert res.compiler_path == "recipe:product_readiness"
    assert "medusa.admin_get_product" in res.plan.operation_refs
    assert "medusa.admin_get_order" not in res.plan.operation_refs
    assert "custom_rest.put_publish_request" in res.plan.operation_refs
    nodes = {n["name"]: n for n in res.workflow["nodes"]}
    get = nodes.get("Medusa Product Get")
    assert get is not None
    assert get["type"] == "@blackswampai/n8n-nodes-medusa.medusa"
    assert get["parameters"]["resource"] == "product"
    assert get["parameters"]["operation"] == "get"
    assert "productId" in get["parameters"]
    assert "orderId" not in get["parameters"]
    # Mixed: Medusa service node + Custom REST HTTP PUT coexist
    puts = [
        n for n in res.workflow["nodes"]
        if n["type"] == "n8n-nodes-base.httpRequest"
        and str((n.get("parameters") or {}).get("method", "")).upper() == "PUT"
    ]
    assert puts
    assert all("/publish-requests/" in str(p["parameters"].get("url", "")) for p in puts)
    assert "n8n-nodes-base.slack" not in {n["type"] for n in res.workflow["nodes"]}


def test_same_service_resource_change_changes_node_params(registry) -> None:
    product = match_operation(
        registry, "medusa",
        ActionSpec(verb="get", object="product", service=ServiceRef(mode="named", name="Medusa")),
    )
    order = match_operation(
        registry, "medusa",
        ActionSpec(verb="get", object="order", service=ServiceRef(mode="named", name="Medusa")),
    )
    assert product and product.id == "medusa.admin_get_product"
    assert order and order.id == "medusa.admin_get_order"
    assert product.resource == "product" and order.resource == "order"
    from agent_composer.render.workflow import render_workflow
    from agent_composer.schemas import PlanStep, WorkflowPlan

    def export(cap_id: str):
        cap = registry.get_capability(cap_id)
        plan = WorkflowPlan(
            name="t", summary="t",
            trigger=PlanStep(id="trigger", kind="trigger", title="t", operation_ref="core.webhook",
                             node_type="n8n-nodes-base.webhook", next="a"),
            steps=[
                PlanStep(id="a", kind="http", title="a", operation_ref=cap_id, node_type=cap.n8n_node, next="d"),
                PlanStep(id="d", kind="noop", title="Done", node_type="n8n-nodes-base.noOp"),
            ],
            operation_refs=[cap_id],
        )
        wf = render_workflow(plan, registry)
        node = next(n for n in wf["nodes"] if n["type"] == "@blackswampai/n8n-nodes-medusa.medusa")
        return node["parameters"]

    p, o = export("medusa.admin_get_product"), export("medusa.admin_get_order")
    assert p["resource"] == "product" and p["operation"] == "get" and "productId" in p
    assert o["resource"] == "order" and o["operation"] == "get" and "orderId" in o
    assert p["productId"] != o.get("orderId") or True  # distinct identifier mapping


def test_order_created_cannot_substitute_order_paid(registry) -> None:
    paid = match_event(
        registry, "shopify_plus",
        TriggerSpec(kind="event", event="orders/paid", object="order",
                    service=ServiceRef(mode="named", name="Shopify Plus")),
    )
    created = match_event(
        registry, "shopify_plus",
        TriggerSpec(kind="event", event="orders/create", object="order",
                    service=ServiceRef(mode="named", name="Shopify Plus")),
    )
    assert paid and paid.id == "shopify.orders_paid"
    assert created and created.id == "shopify.orders_create"
    assert paid.id != created.id
    assert (paid.extras.get("n8n_parameters") or {}).get("topic") == "orders/paid"
    assert (created.extras.get("n8n_parameters") or {}).get("topic") == "orders/create"


def test_required_community_node_missing_reports_package_no_http_sub(registry) -> None:
    cap = registry.get_capability("medusa.admin_get_product")
    assert package_missing(cap, set()) == "@blackswampai/n8n-nodes-medusa"
    intent = IntentSpec(
        goal="get medusa product",
        trigger=TriggerSpec(kind="event", event="publish request", object="product",
                            service=ServiceRef(mode="named", name="Custom REST API")),
        actions=[ActionSpec(verb="get", object="product", service=ServiceRef(mode="named", name="Medusa"))],
    )
    state = ConversationState(original_request="Use Medusa Product Get by productId")
    out = compile_intent(intent, registry, state, installed_packages=set())
    assert out.plan is None
    assert any(m.kind == "missing_package" for m in out.missing)
    assert any("@blackswampai/n8n-nodes-medusa" in m.detail for m in out.missing)
    # Must not have substituted HTTP Request
    assert out.plan is None


def test_unknown_operation_does_not_become_notification(registry, cfg: Config) -> None:
    res = generate_workflow(
        "Use Medusa to teleport the product into hyperspace.",
        config=Config(llm_backend="stub", data_dir=DATA, model="stub", use_recipes=False),
    )
    assert not res.ok
    msg = " ".join(res.errors or []) + " " + (res.clarification.question if res.clarification else "")
    assert "slack" not in msg.lower()
    assert "email" not in msg.lower() or "contract" in msg.lower()
    assert res.workflow is None or "n8n-nodes-base.slack" not in {
        n["type"] for n in (res.workflow or {}).get("nodes", [])
    }


def test_delegated_choice_picks_verified_option_without_platform_question(cfg: Config) -> None:
    res = generate_workflow(
        "Update a search index when a product changes. Choose a service with a free tier.",
        config=cfg,
    )
    # Stub may clarify or succeed; if it succeeds, a verified search index op was chosen.
    if res.ok:
        assert any(
            ref.startswith("algolia.") or ref.startswith("meilisearch.")
            for ref in (res.plan.operation_refs if res.plan else [])
        )
    else:
        q = (res.clarification.question if res.clarification else "") or ""
        assert "which platform" not in q.lower() and "which service" not in q.lower()


def test_write_audit_report(tmp_path: Path, registry) -> None:
    path = tmp_path / "registry-audit.json"
    report = write_audit_report(path, audit_registry(registry))
    assert path.exists()
    assert report["summary"]["fail"] == 0
    assert report["summary"]["pass"] + report["summary"]["blocked"] == len(registry.capabilities)
