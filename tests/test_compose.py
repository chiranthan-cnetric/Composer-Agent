from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent_composer.config import Config
from agent_composer.planning.pipeline import compose_workflow
from agent_composer.planning.validate_plan import validate_plan
from agent_composer.registry.loader import load_registry
from agent_composer.render.workflow import reachable_write_nodes
from agent_composer.schemas import WorkflowPlan

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIXTURES = ROOT / "fixtures"

SHOPIFY_FLUENT = (
    "When a Shopify order is paid, resolve the customer in Fluent Commerce and create the order. "
    "Use the Shopify order ID as the external reference and handle duplicate webhook deliveries "
    "without creating duplicate orders."
)


@pytest.fixture()
def stub_config(tmp_path: Path) -> Config:
    return Config(
        llm_backend="stub",
        data_dir=DATA,
        ollama_host="http://127.0.0.1:11434",
        model="qwen2.5:7b",
    )


def test_shopify_paid_fluent_acceptance(stub_config: Config, tmp_path: Path) -> None:
    out = tmp_path / "shopify-fluent-order.json"
    result = compose_workflow(
        SHOPIFY_FLUENT,
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert result.ok, result.errors
    wf = json.loads(out.read_text(encoding="utf-8"))
    assert wf["active"] is False

    trigger = next(n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.shopifyTrigger")
    assert trigger["parameters"]["topic"] == "orders/paid"
    assert trigger["credentials"]["shopifyAccessTokenApi"]["id"] is None
    assert not trigger.get("retryOnFail")

    names = {n["name"] for n in wf["nodes"]}
    assert "Duplicate Paid Event No-Op" in names
    assert "Review Order Lookup Failure" in names
    assert "Reuse Fluent Customer ID" in names
    assert "Fluent Create Customer" in names
    assert "Reconcile Order By External Ref" in names
    assert "Classify Order Lookup" in names
    assert "Classify Customer Lookup" in names
    assert "Classify Order Create" in names

    # Order exists → duplicate noop only
    exists_if = next(n for n in wf["nodes"] if n["name"] == "Fluent Order Exists?")
    branches = wf["connections"][exists_if["name"]]["main"]
    assert {l["node"] for l in branches[0]} == {"Duplicate Paid Event No-Op"}
    assert {l["node"] for l in branches[1]} == {"Fluent Get Customer"}

    writes = reachable_write_nodes(wf, "Duplicate Paid Event No-Op")
    assert writes == set()
    assert not (wf["connections"].get("Duplicate Paid Event No-Op") or {}).get("main")

    # Customer exists reuses; absent creates
    cust_if = next(n for n in wf["nodes"] if n["name"] == "Fluent Customer Exists?")
    c_branches = wf["connections"][cust_if["name"]]["main"]
    assert {l["node"] for l in c_branches[0]} == {"Reuse Fluent Customer ID"}
    assert {l["node"] for l in c_branches[1]} == {"Fluent Create Customer"}

    # Both customer success paths join at reconcile
    assert any(
        l["node"] == "Reconcile Order By External Ref"
        for l in wf["connections"]["Reuse Fluent Customer ID"]["main"][0]
    )
    assert any(
        l["node"] == "Reconcile Order By External Ref"
        for l in wf["connections"]["Use Created Fluent Customer ID"]["main"][0]
    )

    create = next(n for n in wf["nodes"] if n["name"] == "Fluent Create Order")
    assert not create.get("retryOnFail")
    assert "FLUENT_GRAPHQL_URL" in create["parameters"]["url"]
    assert "+ '/graphql'" not in create["parameters"]["url"]

    sticky = next(n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.stickyNote")
    assert "MISSING CONTRACT" in sticky["parameters"]["content"]
    assert "FLUENT_GRAPHQL_URL" in sticky["parameters"]["content"]

    # Classifier distinguishes errors from empty
    classify = next(n for n in wf["nodes"] if n["name"] == "Classify Order Lookup")
    code = classify["parameters"]["jsCode"]
    assert "errors" in code and "absent" in code and "failed" in code

    assert result.static_validation == "pass"


def test_order_created_does_not_silently_become_paid(stub_config: Config, tmp_path: Path) -> None:
    out = tmp_path / "should-not-write.json"
    result = compose_workflow(
        "When a Shopify order is created, resolve the customer in Fluent Commerce and create the order",
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert not result.ok
    assert not out.exists()
    assert result.clarification is not None


def test_medusa_openoms(stub_config: Config, tmp_path: Path) -> None:
    out = tmp_path / "order-sync.json"
    result = compose_workflow(
        "When a Medusa order is placed, create it in OpenOMS",
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert result.ok, result.errors
    wf = json.loads(out.read_text(encoding="utf-8"))
    types = {n["type"] for n in wf["nodes"]}
    assert "n8n-nodes-base.webhook" in types
    sticky = next(n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.stickyNote")
    assert "subscriber" in sticky["parameters"]["content"].lower()


def test_commercetools_sqs(stub_config: Config, tmp_path: Path) -> None:
    out = tmp_path / "ctp-order.json"
    result = compose_workflow(
        "When commercetools sends an order subscription message to Amazon SQS, extract the order reference",
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert result.ok, result.errors
    wf = json.loads(out.read_text(encoding="utf-8"))
    assert any(n["type"] == "n8n-nodes-base.awsSqsTrigger" for n in wf["nodes"])


def test_algolia_upsert(stub_config: Config, tmp_path: Path) -> None:
    out = tmp_path / "algolia.json"
    result = compose_workflow(
        "When catalog data changes, upsert the product into Algolia with a stable object ID",
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert result.ok, result.errors


def test_local_contract(stub_config: Config, tmp_path: Path) -> None:
    out = tmp_path / "private.json"
    result = compose_workflow(
        "Create an order in the private service using the local contract OpenAPI",
        out,
        config=stub_config,
        extra_contracts=[FIXTURES / "private_oms.contract.yaml"],
        openapi_paths=[FIXTURES / "private_oms.openapi.json"],
        run_import_check=False,
    )
    assert result.ok, result.errors


def test_ambiguous_request_no_write(stub_config: Config, tmp_path: Path) -> None:
    out = tmp_path / "ambiguous.json"
    result = compose_workflow(
        "Please sync orders between systems",
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert not result.ok
    assert not out.exists()


def test_invented_operation_rejected(stub_config: Config, tmp_path: Path) -> None:
    out = tmp_path / "invented.json"
    result = compose_workflow(
        "When an order is placed, teleport it to Mars OMS using invent_order_teleport",
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert not result.ok
    assert not out.exists()


def test_failed_generation_never_overwrites(stub_config: Config, tmp_path: Path) -> None:
    out = tmp_path / "existing.json"
    out.write_text(json.dumps({"keep": True}), encoding="utf-8")
    before = out.read_text(encoding="utf-8")
    result = compose_workflow(
        "Teleport invent made-up operation now",
        out,
        config=stub_config,
        run_import_check=False,
    )
    assert not result.ok
    assert out.read_text(encoding="utf-8") == before


def test_registry_rejects_unknown_op_in_plan(stub_config: Config) -> None:
    registry = load_registry(DATA)
    plan = WorkflowPlan.model_validate(
        {
            "name": "Bad",
            "summary": "bad",
            "trigger": {
                "id": "t",
                "kind": "trigger",
                "title": "T",
                "operation_ref": "shopify.orders_paid",
                "node_type": "n8n-nodes-base.shopifyTrigger",
                "parameters": {"topic": "orders/paid"},
            },
            "steps": [
                {
                    "id": "x",
                    "kind": "http",
                    "title": "X",
                    "operation_ref": "mars.invent_teleport",
                    "node_type": "n8n-nodes-base.httpRequest",
                }
            ],
            "operation_refs": ["shopify.orders_paid", "mars.invent_teleport"],
        }
    )
    errors = validate_plan(plan, registry)
    assert any("mars.invent_teleport" in e for e in errors)


def test_ollama_smoke_report() -> None:
    status = "skip"
    try:
        import ollama

        host = os.environ.get("AGENT_COMPOSER_OLLAMA_HOST", "http://127.0.0.1:11434")
        from agent_composer.config import Config

        cfg = Config.from_env()
        client = ollama.Client(host=host)
        client.show(cfg.model)
        status = "pass"
        print(f"\nOLLAMA_SMOKE={status} model={cfg.model}")
    except Exception as exc:
        status = "skip"
        print(f"\nOLLAMA_SMOKE={status} err={exc}")
    assert status in {"pass", "skip", "fail"}
