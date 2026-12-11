"""Regression tests for the "different requests → same workflow" smoke failure."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_composer.config import Config
from agent_composer.intent.schema import ActionSpec, IntentSpec, PlannerClarification, ServiceRef, TriggerSpec
from agent_composer.planning import pipeline as pl
from agent_composer.planning.requirements import check_requirements
from agent_composer.registry.loader import load_registry
from agent_composer.render.fingerprint import graph_fingerprint, graph_summary
from agent_composer.schemas import BranchCondition, ClarificationResult, PlanStep, WorkflowPlan
from agent_composer.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

A = (
    "When an order is paid, check whether it already exists in the order management system. "
    "If it exists, end without writes. Otherwise resolve the customer and create the order."
)
B = (
    "Create one authenticated webhook workflow. Immediately after envelope validation, fork by "
    "stream into Orders, Payments, Inventory, Delivery, and Returns, plus an unknown-stream output. "
    "Give each stream its own event-type Switch and nested success and exception branches."
)
C = (
    "Every morning, compare inventory for selected SKUs across two warehouses. Send an alert only "
    "for differences greater than 2 units. Route a missing SKU mapping to review."
)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config(llm_backend="stub", data_dir=DATA)


def _gen(text: str, config: Config, **kw):
    return pl.generate_workflow(text, config=config, run_import_check=False, **kw)


def _collapsed_plan() -> WorkflowPlan:
    """The shape qwen2.5:7b returned for both A and C: GET → IF → write, no real branches."""
    return WorkflowPlan(
        name="Generic",
        summary="",
        trigger=PlanStep(
            id="t", kind="trigger", title="Webhook", node_type="n8n-nodes-base.webhook", next="get"
        ),
        steps=[
            PlanStep(id="get", kind="http", title="Get", operation_ref="inventory.get_reservation",
                     node_type="n8n-nodes-base.httpRequest", next="check"),
            PlanStep(id="check", kind="if", title="Exists?", node_type="n8n-nodes-base.if",
                     parameters={"condition": "={{ $json.statusCode === 200 }}"}),
            PlanStep(id="put", kind="http", title="Put", operation_ref="inventory.put_reservation",
                     node_type="n8n-nodes-base.httpRequest"),
            PlanStep(id="end", kind="noop", title="End", node_type="n8n-nodes-base.noOp"),
        ],
        branches=[BranchCondition(name="check", step_id="check", true_next="end", false_next="put")],
    )


class FixedAnalyzer:
    """Stands in for the model: returns the same result for every request."""

    name = "fixed"

    def __init__(self, result):
        self.result = result
        self.seen: list[str] = []
        self.last_call = None

    def analyze(self, state, registry, feedback=None):
        self.seen.append(state.original_request)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _collapsed_intent() -> IntentSpec:
    """One generic intent for every request — what a model ignoring the request would emit."""
    return IntentSpec(
        goal="Generic",
        trigger=TriggerSpec(kind="event", event="something happens"),
        actions=[ActionSpec(verb="update", object="product", service=ServiceRef(mode="named", name="Shopify"))],
    )


def test_a_b_c_produce_distinct_semantic_graphs(cfg: Config) -> None:
    results = {k: _gen(t, cfg) for k, t in {"A": A, "B": B, "C": C}.items()}
    for key, res in results.items():
        assert res.ok, (key, res.errors)
    fps = {k: graph_fingerprint(r.workflow) for k, r in results.items()}
    assert len(set(fps.values())) == 3, fps
    assert fps["A"] != fps["B"]


def test_recipes_off_never_exports_one_stock_graph_for_a_b_c(cfg: Config) -> None:
    off = replace(cfg, use_recipes=False)
    results = {k: _gen(t, off) for k, t in {"A": A, "B": B, "C": C}.items()}
    exported = {k: graph_fingerprint(r.workflow) for k, r in results.items() if r.ok}
    assert len(set(exported.values())) == len(exported), exported
    for res in results.values():
        assert res.ok or res.workflow is None


def test_b_keeps_five_lanes_and_unknown_output(cfg: Config) -> None:
    wf = _gen(B, cfg).workflow
    names = {n["name"]: n for n in wf["nodes"]}
    stream = names["Switch Stream"]
    outputs = [r["outputKey"] for r in stream["parameters"]["rules"]["values"]]
    assert outputs == ["Orders", "Payments", "Inventory", "Delivery", "Returns"]
    assert stream["parameters"]["options"]["fallbackOutput"] == "extra"
    conns = wf["connections"]["Switch Stream"]["main"]
    assert len(conns) == 6
    for lane, out in zip(outputs, conns[:5]):
        assert out[0]["node"] == f"{lane}: Switch Event Type"
    assert conns[5][0]["node"] == "Review Unknown Stream"
    # Stream switch is the first branch after envelope validation.
    assert wf["connections"]["Envelope Valid?"]["main"][0][0]["node"] == "Switch Stream"


def test_c_is_scheduled_with_threshold_and_no_order_writes(cfg: Config) -> None:
    wf = _gen(C, cfg).workflow
    summary = graph_summary(wf)
    assert summary["triggers"] == ["n8n-nodes-base.scheduleTrigger"]
    urls = [n["parameters"].get("url", "") for n in wf["nodes"] if n["type"].endswith("httpRequest")]
    assert not any("/orders" in u or "/reservations" in u for u in urls)
    assert any(n["name"] == "Review Missing SKU Mapping" for n in wf["nodes"])


def test_collapsed_model_plan_is_rejected_not_exported(cfg: Config, monkeypatch) -> None:
    registry = load_registry(DATA)
    assert check_requirements(A, _collapsed_plan(), registry)
    assert check_requirements(C, _collapsed_plan(), registry)
    analyzer = FixedAnalyzer(_collapsed_intent())
    monkeypatch.setattr(pl, "_make_analyzer", lambda c: analyzer)
    for text in (A, B, C):
        res = _gen(text, replace(cfg, use_recipes=False))
        assert not res.ok and res.workflow is None, text


def test_unsupported_stream_is_reported_not_dropped(cfg: Config) -> None:
    text = B.replace("and Returns", "Returns, and Loyalty")
    res = _gen(text, cfg)
    assert not res.ok and res.workflow is None
    assert "Loyalty" in res.clarification.question


def test_invalid_model_response_returns_no_workflow(cfg: Config, monkeypatch) -> None:
    monkeypatch.setattr(pl, "_make_analyzer", lambda c: FixedAnalyzer(ValueError("bad json")))
    res = _gen("Sync something vague between two systems", replace(cfg, use_recipes=False))
    assert not res.ok and res.workflow is None
    assert "unusable response" in " ".join(res.errors or [])


def test_model_input_keeps_distinguishing_suffix(cfg: Config, monkeypatch) -> None:
    prefix = "Process commerce events carefully and validate inputs. " * 40
    analyzer = FixedAnalyzer(PlannerClarification(question="Which one?"))
    monkeypatch.setattr(pl, "_make_analyzer", lambda c: analyzer)
    off = replace(cfg, use_recipes=False)
    _gen(prefix + "Ending ALPHA.", off)
    _gen(prefix + "Ending BRAVO.", off)
    assert analyzer.seen[0].endswith("Ending ALPHA.") and analyzer.seen[1].endswith("Ending BRAVO.")


class _FakeOllamaClient:
    calls: list[dict] = []

    def __init__(self, host=None, timeout=None):
        self.timeout = timeout

    def show(self, model):
        return {}

    def chat(self, model, messages, format, options, think=None):
        _FakeOllamaClient.calls.append({"messages": messages, "options": options})
        # Mimic Ollama overflow: far fewer tokens evaluated than the prompt contains.
        return {"message": {"content": "{}"}, "prompt_eval_count": 200, "eval_count": 3}


def test_truncated_ollama_prompt_is_never_accepted(cfg: Config, monkeypatch) -> None:
    import ollama

    from agent_composer.intent.analyzer import OllamaAnalyzer

    _FakeOllamaClient.calls.clear()
    monkeypatch.setattr(ollama, "Client", _FakeOllamaClient)
    monkeypatch.setattr(pl, "_make_analyzer", lambda c: OllamaAnalyzer(host="http://x", model="m", timeout_s=5))
    res = _gen(B, replace(cfg, use_recipes=False))
    assert not res.ok and res.workflow is None
    assert "truncated" in " ".join(res.errors or []).lower()
    sent = _FakeOllamaClient.calls[0]
    assert sent["options"]["num_ctx"] >= 4096
    assert B in sent["messages"][1]["content"]


def test_clarification_follow_up_uses_original_and_new_request_starts_fresh(cfg: Config) -> None:
    vague = "Sync orders somewhere"
    first = _gen(vague, cfg)
    assert first.clarification and first.workflow is None
    follow = _gen(vague, cfg, clarification_answers=[(first.clarification.question, "Medusa to OpenOMS")])
    assert follow.effective_request.startswith(vague)
    fresh = _gen(C, cfg)
    assert fresh.ok and "Clarification" not in fresh.effective_request


def test_api_overlapping_requests_get_their_own_graph(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_COMPOSER_LLM", "stub")
    monkeypatch.setenv("AGENT_COMPOSER_MODEL", "stub")
    client = TestClient(create_app())

    def call(item):
        rid, text = item
        return rid, client.post("/api/generate", json={"request": text, "request_id": rid}).json()

    jobs = [("a1", A), ("b1", B), ("c1", C), ("a2", A), ("b2", B)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        out = dict(pool.map(call, jobs))
    for rid, data in out.items():
        assert data["request_id"] == rid
        assert data["trace"]["graph_fp"] == graph_fingerprint(data["workflow"])
    assert out["a1"]["trace"]["graph_fp"] == out["a2"]["trace"]["graph_fp"]
    assert out["b1"]["trace"]["graph_fp"] == out["b2"]["trace"]["graph_fp"]
    assert len({out[k]["trace"]["graph_fp"] for k in ("a1", "b1", "c1")}) == 3


def test_api_clarification_never_returns_previous_workflow(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_COMPOSER_LLM", "stub")
    monkeypatch.setenv("AGENT_COMPOSER_MODEL", "stub")
    client = TestClient(create_app())
    ok = client.post("/api/generate", json={"request": A}).json()
    assert ok["status"] == "ok"
    clar = client.post("/api/generate", json={"request": "Sync orders somewhere"}).json()
    assert clar["status"] == "clarification" and clar["workflow"] is None
    assert json.dumps(clar).find("Duplicate Paid Order") == -1
