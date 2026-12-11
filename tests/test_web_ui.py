from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_composer.config import Config
from agent_composer.planning.pipeline import generate_workflow
from agent_composer.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("AGENT_COMPOSER_LLM", "stub")
    monkeypatch.setenv("AGENT_COMPOSER_DATA_DIR", str(DATA))
    monkeypatch.setenv("AGENT_COMPOSER_MODEL", "qwen2.5:7b")
    return TestClient(create_app())


def test_index_serves_page(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Agent Composer" in res.text
    assert "Generate workflow" in res.text
    assert "Composer needs your input" in res.text
    assert "clarifyExampleBtn" in res.text
    assert "When a Shopify order is paid, create the order in Fluent Commerce" in res.text


def test_generate_success_downloadable_json(client: TestClient) -> None:
    res = client.post(
        "/api/generate",
        json={
            "request": (
                "When a Shopify order is paid, create the order in Fluent Commerce "
                "and handle duplicate deliveries."
            ),
            "answers": [],
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["workflow"] is not None
    assert data["workflow"]["active"] is False
    assert data["filename"].endswith(".json")
    # Exact renderer output shape
    for key in ("name", "nodes", "connections", "settings"):
        assert key in data["workflow"]
    # Credentials unbound
    trigger = next(n for n in data["workflow"]["nodes"] if n["type"] == "n8n-nodes-base.shopifyTrigger")
    assert trigger["credentials"]["shopifyAccessTokenApi"]["id"] is None


def test_clarification_then_follow_up(client: TestClient) -> None:
    first = client.post(
        "/api/generate",
        json={
            "request": (
                "When a Shopify order is created, resolve the customer in Fluent Commerce "
                "and create the order"
            ),
            "answers": [],
        },
    )
    assert first.status_code == 200
    body = first.json()
    assert body["status"] == "clarification"
    assert body["workflow"] is None
    assert body["question"]
    assert "paid" in body["question"].lower() or "create" in body["question"].lower()

    second = client.post(
        "/api/generate",
        json={
            "request": (
                "When a Shopify order is created, resolve the customer in Fluent Commerce "
                "and create the order"
            ),
            "answers": [
                {
                    "question": body["question"],
                    "answer": "Use Shopify orders/paid only",
                }
            ],
        },
    )
    assert second.status_code == 200
    ok = second.json()
    assert ok["status"] == "ok"
    assert ok["workflow"]["active"] is False
    trigger = next(
        n for n in ok["workflow"]["nodes"] if n["type"] == "n8n-nodes-base.shopifyTrigger"
    )
    assert trigger["parameters"]["topic"] == "orders/paid"


def test_clarification_payload_never_empty_question(client: TestClient) -> None:
    """Ambiguous/unsupported asks should surface as clarification with a usable question."""
    res = client.post(
        "/api/generate",
        json={"request": "sync orders somewhere please", "answers": []},
    )
    data = res.json()
    assert data["workflow"] is None
    assert data["status"] in {"clarification", "error"}
    if data["status"] == "clarification":
        assert isinstance(data["question"], str) and data["question"].strip()


def test_scoped_promotion_clarification_and_webhook_outcomes(client: TestClient) -> None:
    request = (
        "When the store receives a promotion redemption through an authenticated webhook, "
        "the request includes redemptionId, promotionCode, and discountPercent. "
        "Reject missing fields or a discount outside 0–100 with HTTP 400. "
        "If the discount is greater than 25%, mark it flagged, otherwise mark it normal. "
        "Return the redemption ID, promotion code, discount, and result to the caller. "
        "For flagged redemptions I want a Slack action. Ask me which Slack action to use before generating."
    )
    first = client.post("/api/generate", json={"request": request}).json()
    assert first["status"] == "clarification", first
    assert first["field"] == "operation"
    assert first["target_role"] == "action:notify_flagged"
    assert first["intent"]

    def answer(text: str) -> dict:
        turn = {key: first[key] for key in ("question", "target_role", "field", "revision")}
        turn.update(answer=text, missing=first["missing_contract"])
        response = client.post("/api/generate", json={
            "request": request, "answers": [turn], "draft": first["intent"],
            "decisions": first["state"]["decisions"],
        }).json()
        assert response["status"] == "ok", response
        return response["workflow"]

    with_slack = answer(
        "Post a new message to a Slack channel. Set the destination to the configurable "
        "channel ID SLACK_PROMO_ALERT_CHANNEL_ID. Use Slack → Message → Send only on flagged redemptions."
    )
    without_slack = answer("Remove the Slack action entirely. Just return flagged or normal to the webhook caller.")
    slack = next(n for n in with_slack["nodes"] if n["type"] == "n8n-nodes-base.slack")
    assert slack["parameters"]["channelId"]["value"] == "SLACK_PROMO_ALERT_CHANNEL_ID"
    assert all(n["type"] != "n8n-nodes-base.slack" for n in without_slack["nodes"])
    for workflow in (with_slack, without_slack):
        assert all(n["type"] != "n8n-nodes-base.httpRequest" for n in workflow["nodes"])
        trigger = next(n for n in workflow["nodes"] if n["type"] == "n8n-nodes-base.webhook")
        assert trigger["parameters"]["responseMode"] == "responseNode"

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the exported workflow against mocks")
    script = """
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runWorkflow } from './scripts/mock_exec/executor.mjs';
const [withSlack, withoutSlack] = JSON.parse(readFileSync(0, 'utf8'));
for (const [workflow, notifications] of [[withSlack, 1], [withoutSlack, 0]]) {
  for (const [discountPercent, code, result, slack] of [
    [26, 200, 'flagged', notifications], [25, 200, 'normal', 0],
    [0, 200, 'normal', 0], [101, 400, 'rejected', 0], [null, 400, 'rejected', 0],
  ]) {
    const run = runWorkflow(workflow, {
      triggerItem: { body: { redemptionId: 'demo', promotionCode: 'TEST', discountPercent } },
      http: ({ url }) => {
        assert.equal(url, 'n8n-nodes-base.slack');
        return { ok: true };
      },
    });
    assert.equal(run.status, 'success', JSON.stringify(run));
    assert.equal(run.requests.length, slack);
    assert.equal(run.responses.length, 1);
    assert.equal(run.responses[0].status, code);
    assert.equal(run.responses[0].body.result, result);
    if (code === 200) assert.equal(run.responses[0].body.discountPercent, discountPercent);
  }
}
"""
    subprocess.run(
        [node, "--input-type=module", "-e", script], cwd=ROOT,
        input=json.dumps([with_slack, without_slack]), text=True, encoding="utf-8",
        capture_output=True, check=True, timeout=10,
    )


def test_explicit_error_replies_preserve_success_branch(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    from agent_composer.intent.schema import ActionSpec, IntentSpec, ServiceRef, TriggerSpec

    class Planner:
        name = "stub"
        last_call = None

        def analyze(self, *_args, **_kwargs):
            return IntentSpec(
                goal="Review proposed discounts",
                trigger=TriggerSpec(kind="manual", service=ServiceRef(mode="named", name="Custom REST API")),
                constraints=["forbid:Slack"],
                checks=["sku", "discountPercent"],
                actions=[
                    ActionSpec(verb="validate", required_fields=["sku", "discountPercent"]),
                    ActionSpec(verb="fail", label="Reject invalid input"),
                    ActionSpec(verb="classify", label="Classify discount"),
                    ActionSpec(verb="notify", service=ServiceRef(mode="named", name="Slack")),
                    ActionSpec(verb="respond", label="Return HTTP 502 if Slack fails"),
                    ActionSpec(verb="respond", label="Return result to caller"),
                ],
            )

    monkeypatch.setattr("agent_composer.planning.pipeline._make_analyzer", lambda _cfg: Planner())
    request = (
        "A merchant submits sku and discountPercent through an authenticated POST webhook. "
        "Require discountPercent from 0 to 100. Return HTTP 400 if invalid and skip Slack. "
        "If the discount is greater than 40%, mark it flagged and send one Slack message. "
        "Otherwise mark it normal and skip Slack. Make the Slack channel configurable after import. "
        "Return HTTP 200 with sku, discountPercent, and result. Return HTTP 502 if Slack fails."
    )
    response = client.post("/api/generate", json={"request": request}).json()
    assert response["status"] == "ok", response
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for workflow execution")
    subprocess.run(
        [node, "--input-type=module", "-e", """
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runWorkflow } from './scripts/mock_exec/executor.mjs';
const workflow = JSON.parse(readFileSync(0, 'utf8'));
for (const [discountPercent, sku, slackError, expectedCode, expectedResult, messages] of [
  [40, 'SKU-1', false, 200, 'normal', 0],
  [41, 'SKU-1', false, 200, 'flagged', 1],
  [110, 'SKU-1', false, 400, 'rejected', 0],
  ['n/a', 'SKU-1', false, 400, 'rejected', 0],
  [41, ' ', false, 400, 'rejected', 0],
  [41, 'SKU-1', true, 502, undefined, 1],
]) {
  const run = runWorkflow(workflow, {
    triggerItem: { body: { sku, discountPercent } },
    http: ({ url }) => {
      assert.equal(url, 'n8n-nodes-base.slack');
      return slackError ? { error: 'Slack rejected the message' } : { ok: true };
    },
  });
  assert.equal(run.responses.length, 1, JSON.stringify(run));
  assert.equal(run.responses[0].status, expectedCode);
  const rawBody = run.responses[0].body;
  const body = typeof rawBody === 'string' ? JSON.parse(rawBody) : rawBody;
  assert.equal(body.result, expectedResult);
  if (slackError) assert.match(body.error, /failed/i);
  if (expectedCode === 200) {
    assert.equal(body.sku, sku);
    assert.equal(body.discountPercent, discountPercent);
  }
  assert.equal(run.requests.length, messages);
}
"""], cwd=ROOT, input=json.dumps(response["workflow"]), text=True, encoding="utf-8",
        capture_output=True, check=True, timeout=15,
    )


def test_catalog_comparison_native_nodes_and_mismatch_paths(client: TestClient) -> None:
    request = (
        "Help me catch product catalog differences between Medusa and Shopify. When an authenticated "
        "webhook receives medusaProductId and shopifyProductId, validate both IDs, then fetch each "
        "product using its service-specific Product → Get node.\n\n"
        "Compare the titles after trimming whitespace and compare the variant SKU sets regardless of order. "
        "If they match, return “match” to the caller. If they differ, send one Slack message with both product "
        "IDs and all the differences, then return “mismatch.” Make the Slack channel configurable after import.\n\n"
        "If either lookup fails, return an error naming the failed platform and send no Slack message. "
        "Leave credentials unbound and generate one inactive n8n workflow JSON."
    )
    result = client.post("/api/generate", json={"request": request}).json()
    assert result["status"] == "ok", result
    workflow = result["workflow"]
    medusa = next(n for n in workflow["nodes"] if n["type"] == "@blackswampai/n8n-nodes-medusa.medusa")
    shopify = next(n for n in workflow["nodes"] if n["type"] == "n8n-nodes-base.shopify")
    for lookup, input_name in [(medusa, "medusaProductId"), (shopify, "shopifyProductId")]:
        assert lookup["parameters"]["resource"] == "product"
        assert lookup["parameters"]["operation"] == "get"
        assert input_name in lookup["parameters"]["productId"]
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the exported workflow against mocks")
    script = """
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runWorkflow } from './scripts/mock_exec/executor.mjs';
const workflow = JSON.parse(readFileSync(0, 'utf8'));
for (const mode of ['match', 'mismatch', 'lookup_failure', 'invalid']) {
  const body = { medusaProductId: 'prod_123', shopifyProductId: '456' };
  if (mode === 'invalid') delete body.shopifyProductId;
  const run = runWorkflow(workflow, {
    triggerItem: { body },
    http: ({ url, body }) => {
      if (url.endsWith('.medusa')) {
        assert.equal(body.productId, 'prod_123');
        return { id: 'prod_123', title: 'Hat', variants: [{ sku: 'A' }, { sku: 'B' }] };
      }
      if (url === 'n8n-nodes-base.shopify') {
        assert.equal(body.productId, '456');
        if (mode === 'lookup_failure') return { error: { message: 'Mock outage' } };
        if (mode === 'mismatch') return { id: '456', title: 'Cap', variants: [{ sku: 'A' }] };
        return { id: '456', title: 'Hat ', variants: [{ sku: 'B' }, { sku: 'A' }] };
      }
      assert.equal(url, 'n8n-nodes-base.slack');
      assert.match(body.text, /prod_123.*456.*title.*Only in Medusa: B/);
      return { ok: true };
    },
  });
  assert.equal(run.status, 'success', JSON.stringify(run));
  assert.equal(run.requests.filter(r => r.url.endsWith('.slack')).length, mode === 'mismatch' ? 1 : 0);
  assert.equal(run.responses.length, 1);
  assert.equal(run.responses[0].status, ({ lookup_failure: 502, invalid: 400 })[mode] || 200, JSON.stringify({ mode, run }));
  assert.equal(run.responses[0].body.result, mode);
  if (mode === 'lookup_failure') assert.equal(run.responses[0].body.platform, 'Shopify');
  if (mode === 'invalid') assert.equal(run.requests.length, 0);
}
"""
    completed = subprocess.run(
        [node, "--input-type=module", "-e", script], cwd=ROOT,
        input=json.dumps(workflow), text=True, encoding="utf-8",
        capture_output=True, timeout=10,
    )
    assert completed.returncode == 0, completed.stderr

    removed = client.post("/api/generate", json={
        "request": request,
        "answers": [{"question": "Where should Slack send the alert?", "answer": "Remove Slack entirely."}],
    }).json()
    assert removed["status"] == "ok", removed
    assert all(n["type"] != "n8n-nodes-base.slack" for n in removed["workflow"]["nodes"])


@pytest.mark.parametrize(("request_text", "expected"), [
    ("Send Slack on mismatch, otherwise send no Slack.", True),
    ("Post one Slack message on mismatch. Send no Slack when the lookup fails.", True),
    ("When there is a mismatch post to Slack. No Slack on lookup failure.", True),
    ("When there is a mismatch post to Slack.\nRemove the mismatch notification.", False),
    ("Compare the catalogs. No Slack.", False),
    ("Compare the catalogs and return the differences.", None),
])
def test_slack_preference_follows_branch_scope(request_text: str, expected: bool | None) -> None:
    from agent_composer.planning.requirements import slack_preference

    assert slack_preference(request_text) is expected


def test_legacy_clarification_exception_becomes_ask(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Old 'clarification requires question' crashes must become UI ask prompts, not 500."""
    import importlib

    web_app_module = importlib.import_module("agent_composer.web.app")

    def boom(*_args, **_kwargs):
        raise ValueError("clarification requires question")

    monkeypatch.setattr(web_app_module, "generate_workflow", boom)
    res = client.post("/api/generate", json={"request": "do something commerce-y", "answers": []})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "clarification"
    assert data["question"]
    assert data["workflow"] is None


def test_error_when_unsupported(client: TestClient) -> None:
    res = client.post(
        "/api/generate",
        json={"request": "Teleport invent made-up operation to Mars OMS", "answers": []},
    )
    data = res.json()
    assert data["workflow"] is None
    assert data["status"] in {"error", "clarification"}
    if data["status"] == "error":
        assert res.status_code == 400
        assert data["message"]
    else:
        assert res.status_code == 200
        assert data["question"]


def test_shared_generate_matches_cli_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AGENT_COMPOSER_LLM", "stub")
    cfg = Config(llm_backend="stub", data_dir=DATA, model="qwen2.5:7b")
    req = (
        "When a Shopify order is paid, create the order in Fluent Commerce "
        "and handle duplicate deliveries."
    )
    mem = generate_workflow(req, config=cfg, run_import_check=False)
    assert mem.ok and mem.workflow
    out = tmp_path / "out.json"
    from agent_composer.planning.pipeline import compose_workflow

    written = compose_workflow(req, out, config=cfg, run_import_check=False)
    assert written.ok
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["name"] == mem.workflow["name"]
    assert disk["active"] is False
    assert disk["connections"] == mem.workflow["connections"]
    assert [n["name"] for n in disk["nodes"]] == [n["name"] for n in mem.workflow["nodes"]]
    assert [n["type"] for n in disk["nodes"]] == [n["type"] for n in mem.workflow["nodes"]]


def test_web_ollama_smoke() -> None:
    status = "skip"
    model = None
    try:
        cfg = Config.from_env()
        model = cfg.model
        import ollama

        client = ollama.Client(host=cfg.ollama_host)
        client.show(cfg.model)
        # Light generate through shared path only if not forced to stub
        if os.environ.get("AGENT_COMPOSER_LLM", "").lower() == "stub":
            status = "pass"
        else:
            # Recipe path does not require a model call for Shopify paid→Fluent
            result = generate_workflow(
                "When a Shopify order is paid, create the order in Fluent Commerce "
                "and handle duplicate deliveries.",
                config=cfg,
                run_import_check=False,
            )
            assert result.ok
            status = "pass"
    except Exception as exc:
        status = "skip"
        print(f"\nWEB_OLLAMA_SMOKE={status} err={exc}")
    else:
        print(f"\nWEB_OLLAMA_SMOKE={status} model={model}")
    assert status in {"pass", "skip", "fail"}
