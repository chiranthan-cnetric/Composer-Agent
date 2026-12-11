"""Vendura checkout → Medusa Product → Get → SKU match/mismatch preview."""

from __future__ import annotations

from agent_composer.llm.plan_builder import PlanBuilder
from agent_composer.schemas import PlanStep, WorkflowPlan

CLASSIFY_PRODUCT_JS = """
const prev = $input.item.json || {};
const body = (prev.body !== undefined || prev.statusCode !== undefined) ? (prev.body || {}) : prev;
const product = body.product || (body.id && body.variants ? body : null) || prev.product || null;
const err = prev.error || (Array.isArray(body.errors) && body.errors.length) || prev.__transport_error__;
const statusCode = Number(prev.statusCode || 0);
let lookupStatus = 'failed';
if (!err && product && (product.id || product.variants) && (statusCode === 0 || (statusCode >= 200 && statusCode < 300))) {
  lookupStatus = 'ok';
}
const original = $('Read Checkout Fields').item.json || {};
return {
  json: {
    ...original,
    ...prev,
    product,
    lookupStatus,
  },
};
""".strip()

COMPARE_SKU_JS = """
const j = $input.item.json || {};
const wanted = String(j.sku || '').trim();
const raw = (j.product && (j.product.variants && j.product.variants.nodes)) || (j.product && j.product.variants) || [];
const list = Array.isArray(raw) ? raw : [];
const match = list.some(v => String((v && v.sku) || '').trim() === wanted);
return { json: { ...j, result: match ? 'match' : 'mismatch' } };
""".strip()


def build_vendura_medusa_sku_plan() -> WorkflowPlan:
    b = PlanBuilder()
    b.add(
        "read_body",
        "code",
        "Read Checkout Fields",
        parameters={
            "jsCode": (
                "const j = $input.item.json || {};\n"
                "const body = j.body || j;\n"
                "const checkoutId = String(body.checkoutId ?? '').trim();\n"
                "const medusaProductId = String(body.medusaProductId ?? body.catalogProductId ?? body.productId ?? '').trim();\n"
                "const sku = String(body.sku ?? '').trim();\n"
                "const missing = [];\n"
                "if (!checkoutId) missing.push('checkoutId');\n"
                "if (!medusaProductId) missing.push('medusaProductId');\n"
                "if (!sku) missing.push('sku');\n"
                "missing.sort();\n"
                "return { json: {\n"
                "  checkoutId, medusaProductId, sku, missing, fieldsOk: missing.length === 0,\n"
                "  simulateFailure: !!body.simulateFailure,\n"
                "  fixtureMode: String(body.fixtureMode || 'match'),\n"
                "} };"
            )
        },
        next="fields_ok",
    )
    b.if_(
        "fields_ok",
        "Checkout Fields Valid?",
        "={{ $json.fieldsOk === true }}",
        "get_product",
        "invalid_input",
    )
    b.http(
        "get_product",
        "Medusa Product Get",
        "medusa.admin_get_product",
        "classify_product",
        productId="={{ $json.medusaProductId }}",
    )
    b.add(
        "classify_product",
        "code",
        "Classify Product Lookup",
        parameters={"jsCode": CLASSIFY_PRODUCT_JS},
        next="lookup_ok",
    )
    b.if_(
        "lookup_ok",
        "Product Lookup OK?",
        "={{ $json.lookupStatus === 'ok' }}",
        "compare_sku",
        "lookup_failure",
    )
    b.add(
        "compare_sku",
        "code",
        "Compare Submitted SKU",
        parameters={"jsCode": COMPARE_SKU_JS},
        next="is_match",
    )
    b.if_(
        "is_match",
        "SKU Match?",
        "={{ $json.result === 'match' }}",
        "respond_match",
        "respond_mismatch",
    )
    for step_id, title, response, status in (
        (
            "respond_match",
            "Respond SKU Match",
            "={{ ({ checkoutId: $json.checkoutId, result: 'match' }) }}",
            200,
        ),
        (
            "respond_mismatch",
            "Respond SKU Mismatch",
            "={{ ({ checkoutId: $json.checkoutId, result: 'mismatch' }) }}",
            200,
        ),
        (
            "invalid_input",
            "Respond Invalid Input",
            "={{ ({ error: 'invalid_input', fields: $json.missing }) }}",
            400,
        ),
        (
            "lookup_failure",
            "Respond Medusa Failure",
            "={{ ({ error: 'lookup_failed', platform: 'Medusa' }) }}",
            502,
        ),
    ):
        b.add(
            step_id,
            "respond",
            title,
            parameters={
                "respondWith": "json",
                "responseBody": response,
                "options": {"responseCode": status},
            },
        )

    return WorkflowPlan(
        name="Vendura Checkout Medusa SKU Check",
        summary=(
            "Vendura.js checkout webhook validates checkoutId, medusaProductId, and sku, "
            "looks up the Medusa product, and returns match or mismatch (or HTTP 400 / 502)."
        ),
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Vendura Checkout Webhook",
            operation_ref="core.webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={
                "httpMethod": "POST",
                "path": "vendura-medusa-sku",
                "authentication": "headerAuth",
                "responseMode": "responseNode",
            },
            on_error="stop",
            next="read_body",
        ),
        steps=b.steps,
        branches=b.branches,
        operation_refs=["core.webhook", "medusa.admin_get_product"],
        placeholders=["PLACEHOLDER_MEDUSA_API"],
        setup_notes=[
            "Vendura.js is deployment-specific; this draft uses a built-in n8n Webhook for the forwarded event.",
            "Install @blackswampai/n8n-nodes-medusa and bind medusaApi before activating.",
            "Workflow is exported inactive; leave credentials unbound for the draft.",
        ],
        guarantees=["blank fields never call Medusa", "lookup failure returns HTTP 502"],
        revision=1,
        required_outcomes=["validate checkout fields", "Medusa Product Get", "SKU compare", "respond caller"],
    )
