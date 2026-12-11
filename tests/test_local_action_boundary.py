from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from agent_composer.config import Config
from agent_composer.intent.compile import compile_intent
from agent_composer.intent.resolve import match_operation
from agent_composer.intent.schema import ActionSpec, ConversationState, IntentSpec, ServiceRef, TriggerSpec
from agent_composer.planning.pipeline import generate_workflow
from agent_composer.registry.loader import load_registry

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REQUEST = (
    "On Shopify product updates, update the search index by Shopify product ID and include the title and handle. "
    "If the event is missing the product ID or title, stop before writing and make the reason visible. "
    "If the search service rejects the update, surface that failure. Make the search index name configurable after import."
)


@pytest.mark.parametrize("provider,operation", [
    ("Meilisearch", "meilisearch.upsert_documents"),
    ("Algolia", "algolia.upsert_object"),
])
@pytest.mark.parametrize("verb", ["check/validate", "verify and ensure", "validate required fields", "classify"])
def test_model_local_guard_cannot_be_resolved_to_the_write_provider(
    monkeypatch: pytest.MonkeyPatch, provider: str, operation: str, verb: str,
) -> None:
    service = ServiceRef(mode="named", name=provider)
    intent = IntentSpec(
        goal="Sync search records",
        trigger=TriggerSpec(kind="event", object="product", event="product updated",
                            service=ServiceRef(mode="delegated")),
        actions=[
            ActionSpec(verb="read", object="product", service=ServiceRef(mode="named", name="Shopify")),
            ActionSpec(verb="read", object="search index configuration", service=service),
            ActionSpec(
                verb=verb, object="product_id, product_title", label="Check required fields",
                kind="external", service=service, operation_hint=operation,
            ),
            ActionSpec(verb="update", object="search_index", service=service),
            ActionSpec(verb="notify", label="Notify user", service=ServiceRef(mode="named", name="Slack")),
            ActionSpec(verb="send", label="Send failure report", service=ServiceRef(mode="named", name="SMTP")),
            ActionSpec(verb="respond", label="Generate setup note"),
        ],
    )
    class Planner:
        name = "stub"
        last_call = None

        def analyze(self, *_args, **_kwargs):
            return intent.model_copy(deep=True)

    monkeypatch.setattr("agent_composer.planning.pipeline._make_analyzer", lambda _cfg: Planner())
    result = generate_workflow(REQUEST, config=Config(llm_backend="stub", data_dir=DATA, use_recipes=False))
    assert result.ok, result.errors
    assert result.plan.operation_refs == ["shopify.products_update", operation]
    assert len([node for node in result.workflow["nodes"] if node["type"].endswith(".httpRequest")]) == 1
    assert not any(node["type"] == "n8n-nodes-base.shopify" for node in result.workflow["nodes"])
    assert not any(node["type"] == "n8n-nodes-base.respondToWebhook" for node in result.workflow["nodes"])

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to execute runtime fixtures")
    script = """
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runWorkflow } from './scripts/mock_exec/executor.mjs';
const workflow = JSON.parse(readFileSync(0, 'utf8'));
const env = { MEILISEARCH_URL: 'https://search.example.invalid', ALGOLIA_APP_ID: 'TEST', ALGOLIA_INDEX_NAME: 'products' };
for (const [item, responseStatus, expectedWrites, message] of [
  [{ id: 23, title: 'Hat', handle: 'hat' }, 202, 1, null],
  [{ title: 'Hat', handle: 'hat' }, 202, 0, /Invalid input: product_ID/i],
  [{ id: 23, title: ' ', handle: 'hat' }, 202, 0, /Invalid input: title/i],
  [{ id: 23, title: 'Hat', handle: 'hat' }, 422, 1, /HTTP 422/i],
]) {
  const run = runWorkflow(workflow, {
    triggerItem: item, env,
    http: ({ body, method }) => {
      assert.equal(method, 'PUT');
      const record = Array.isArray(body) ? body[0] : body;
      assert.equal(String(record.objectID || record.id), '23');
      assert.equal(record.title, 'Hat');
      assert.equal(record.handle, 'hat');
      return { status: responseStatus, body: {} };
    },
  });
  assert.equal(run.requests.length, expectedWrites, JSON.stringify(run));
  if (message) assert.match(run.error, message);
  else assert.equal(run.status, 'success', JSON.stringify(run));
}
"""
    completed = subprocess.run(
        [node, "--input-type=module", "-e", script], cwd=ROOT, text=True, encoding="utf-8",
        input=json.dumps(result.workflow), timeout=10, capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("verb", [
    "check/validate", "verify", "parse/extract", "map/normalize", "summarize", "return/reply",
    "compare", "deduplicate", "format and transform",
])
def test_local_verbs_never_match_external_operation_hints(verb: str) -> None:
    registry = load_registry(DATA)
    action = ActionSpec(verb=verb, operation_hint="slack.post_message", kind="external")
    assert match_operation(registry, "slack", action) is None


def test_unknown_local_rule_reports_local_gap_instead_of_external_contract() -> None:
    registry = load_registry(DATA)
    intent = IntentSpec(
        trigger=TriggerSpec(kind="event"),
        actions=[ActionSpec(verb="calculate", object="conversion rate", service=ServiceRef(mode="named", name="Meilisearch"))],
    )
    outcome = compile_intent(intent, registry, ConversationState(original_request="Calculate a conversion rate from the payload."))
    assert outcome.plan is None
    missing = outcome.missing[0]
    assert missing.kind == "local_rule"
    assert missing.service is None


def test_delegated_destination_does_not_reuse_a_named_source() -> None:
    request = """I want my store’s search results to stay up to date when the team edits a product in Shopify. Build a workflow that runs on Shopify’s product-updated event and updates the corresponding record in a search index.

Choose a search service with a free tier that supports updating records by ID. Use the Shopify product ID as the search record ID, so repeated updates overwrite the same record. Include the product title and handle in the record.

If the event is missing the product ID or title, stop before writing and make the reason visible. If the search service rejects the update, surface that failure. Make the search index name configurable after import.

Generate one inactive, importable n8n workflow with credentials unbound. In the setup note, name the search service you chose and explain why."""
    result = generate_workflow(request, config=Config(llm_backend="stub", data_dir=DATA, use_recipes=False))
    assert result.ok, result.errors
    assert result.plan.operation_refs == ["shopify.products_update", "algolia.upsert_object"]
    assert any(value.source == "delegated" and value.integration == "algolia" for value in result.state.decisions.values())
    names = {node["name"] for node in result.workflow["nodes"]}
    assert {"Payload Valid?", "Reject Invalid Payload"} <= names
