"""Medusa + Shopify product comparison with Slack alert only on mismatch."""

from __future__ import annotations

import json

from agent_composer.llm.plan_builder import PlanBuilder
from agent_composer.schemas import PlanStep, WorkflowPlan

COMPARE_JS = """
const j = $input.item.json || {};
const m = j.medusa_product || {};
const s = j.shopify_product || {};
const issues = [];
const mTitle = String(m.title || '').trim();
const sTitle = String(s.title || '').trim();
if (mTitle !== sTitle) issues.push('title: Medusa "' + mTitle + '", Shopify "' + sTitle + '"');
const mDesc = String(m.description || m.descriptionHtml || '').replace(/<[^>]*>/g, '').trim();
const sDesc = String(s.descriptionHtml || s.description || s.body_html || '').replace(/<[^>]*>/g, '').trim();
if (__COMPARE_DETAILS__ && mDesc !== sDesc) issues.push('description');
const mImg = Number((Array.isArray(m.images) ? m.images.length : 0));
const sImg = Number((s.mediaCount && s.mediaCount.count) || (Array.isArray(s.images) ? s.images.length : 0) || 0);
if (__COMPARE_DETAILS__ && mImg !== sImg) issues.push('images');
const skuSet = p => new Set((p.variants?.nodes || p.variants || []).map(v => String(v.sku || '').trim()).filter(Boolean));
if (__COMPARE_SKUS__) {
  const medusaSkus = skuSet(m);
  const shopifySkus = skuSet(s);
  const onlyMedusa = [...medusaSkus].filter(sku => !shopifySkus.has(sku)).sort();
  const onlyShopify = [...shopifySkus].filter(sku => !medusaSkus.has(sku)).sort();
  if (onlyMedusa.length) issues.push('Only in Medusa: ' + onlyMedusa.join(', '));
  if (onlyShopify.length) issues.push('Only in Shopify: ' + onlyShopify.join(', '));
}
const bothOk = !!(m.id || mTitle) && !!(s.id || sTitle);
return {
  json: {
    ...j,
    bothLookupsOk: bothOk,
    mismatch: bothOk && issues.length > 0,
    match: bothOk && issues.length === 0,
    issues,
    summary: bothOk
      ? (issues.length ? ('Mismatch (Medusa ' + j.medusaProductId + ', Shopify ' + j.shopifyProductId + '): ' + issues.join('; ')) : ('Match: ' + (mTitle || sTitle)))
      : 'Lookup incomplete',
  }
};
"""


def build_product_compare_plan(
    *,
    shopify_graphql: bool = True,
    compare_skus: bool = False,
    notify: bool = True,
    channel: str = "SLACK_COMPARE_CHANNEL_ID",
) -> WorkflowPlan:
    b = PlanBuilder()
    shopify_ref = "shopify.admin_product_get" if shopify_graphql else "shopify.get_product"
    b.add(
        "read_body", "code", "Read Catalog Product IDs",
        parameters={"jsCode": """
const body = $input.item.json.body || {};
const medusaProductId = String(body.medusaProductId ?? body.productId ?? '').trim();
const shopifyProductId = String(body.shopifyProductId ?? body.productId ?? '').trim();
return { json: { medusaProductId, shopifyProductId } };
""".strip()},
        next="ids_present",
    )
    b.if_("ids_present", "Both Product IDs Provided?",
          "={{ !!$json.medusaProductId && !!$json.shopifyProductId }}", "get_medusa", "invalid_input")
    b.http(
        "get_medusa",
        "Medusa Product Get",
        "medusa.admin_get_product",
        "classify_medusa",
        productId="={{ $json.medusaProductId }}",
    )
    b.code("classify_medusa", "Classify Medusa Lookup", "product_lookup", "medusa_ok")
    b.if_(
        "medusa_ok",
        "Medusa Lookup OK?",
        "={{ $json.lookupStatus === 'ok' }}",
        "stash_medusa",
        "medusa_failure",
    )
    b.add(
        "stash_medusa",
        "code",
        "Keep Medusa Product",
        parameters={
            "jsCode": (
                "const j = $input.item.json || {};\n"
                "const original = $('Read Catalog Product IDs').item.json;\n"
                "return { json: { ...original, medusa_product: j.product || null } };"
            )
        },
        next="get_shopify",
    )
    b.http(
        "get_shopify",
        "Shopify Product Query" if shopify_graphql else "Shopify Product Get",
        shopify_ref,
        "classify_shopify",
        productId="={{ $json.shopifyProductId }}",
        graphql_variables=(
            "{ id: String($json.shopifyProductId || '').startsWith('gid://') "
            "? $json.shopifyProductId : ('gid://shopify/Product/' + $json.shopifyProductId) }"
        ),
    )
    b.code("classify_shopify", "Classify Shopify Lookup", "product_lookup", "shopify_ok")
    b.if_(
        "shopify_ok",
        "Shopify Lookup OK?",
        "={{ $json.lookupStatus === 'ok' }}",
        "stash_shopify",
        "shopify_failure",
    )
    b.add(
        "stash_shopify",
        "code",
        "Keep Shopify Product",
        parameters={
            "jsCode": (
                "const j = $input.item.json || {};\n"
                "const prev = $('Keep Medusa Product').item.json || {};\n"
                "const shopify = j.product || (j.body && j.body.data && j.body.data.product) || null;\n"
                "return { json: { ...prev, ...j, shopify_product: shopify, "
                "medusa_product: prev.medusa_product || null } };"
            )
        },
        next="compare",
    )
    b.add(
        "compare",
        "code",
        "Evaluate Product Readiness",
        parameters={"jsCode": COMPARE_JS.replace("__COMPARE_SKUS__", json.dumps(compare_skus))
                    .replace("__COMPARE_DETAILS__", json.dumps(not compare_skus))},
        next="both_ok",
    )
    b.if_(
        "both_ok",
        "Both Product Lookups OK?",
        "={{ $json.bothLookupsOk === true }}",
        "mismatch_if",
        "lookup_failure",
    )
    b.if_(
        "mismatch_if",
        "Products Mismatch?",
        "={{ $json.mismatch === true }}",
        "notify_slack" if notify else "done_mismatch",
        "summarize",
    )
    if notify:
        b.add(
        "notify_slack",
        "http",
        "Slack Mismatch Alert",
        operation_ref="slack.post_message",
        node_type="n8n-nodes-base.slack",
        parameters={
            "n8n_parameters": {
                "authentication": "accessToken",
                "resource": "message",
                "operation": "post",
                "select": "channel",
                "channelId": {"__rl": True, "mode": "name" if channel.startswith("#") else "id", "value": channel},
                "text": (
                    "={{ $json.summary || ('Product mismatch: ' + JSON.stringify($json.issues || [])) }}"
                ),
                "otherOptions": {},
            }
        },
        next="done_mismatch",
        on_error="stop",
        )
    b.add(
        "summarize",
        "code",
        "Summarize Product",
        parameters={
            "jsCode": (
                "const j = $input.item.json || {};\n"
                "return { json: { ...j, reportText: j.summary || 'Products match' } };"
            )
        },
        next="done_match",
    )
    for step_id, title, response, status in (
        ("done_match", "Respond Match", "={{ ({ result: 'match' }) }}", 200),
        ("done_mismatch", "Respond Mismatch",
         "={{ ({ result: 'mismatch', issues: $('Evaluate Product Readiness').item.json.issues }) }}", 200),
        ("lookup_failure", "Respond Lookup Incomplete", "={{ ({ result: 'lookup_failure' }) }}", 502),
        ("medusa_failure", "Respond Medusa Failure", "={{ ({ result: 'lookup_failure', platform: 'Medusa' }) }}", 502),
        ("shopify_failure", "Respond Shopify Failure", "={{ ({ result: 'lookup_failure', platform: 'Shopify' }) }}", 502),
        ("invalid_input", "Respond Invalid Input", "={{ ({ result: 'invalid', reason: 'Both product IDs are required' }) }}", 400),
    ):
        b.add(step_id, "respond", title, parameters={"respondWith": "json", "responseBody": response,
                                                   "options": {"responseCode": status}})

    return WorkflowPlan(
        name="Medusa Shopify Product Compare",
        summary=(
            "Compare two catalog products using independent Medusa and Shopify IDs."
            + (" Send Slack only if successful lookups differ." if notify else "")
        ),
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Product Compare Webhook",
            operation_ref="core.webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={
                "httpMethod": "POST",
                "path": "product-compare",
                "authentication": "headerAuth",
                "responseMode": "responseNode",
            },
            on_error="stop",
            next="read_body",
        ),
        steps=b.steps,
        branches=b.branches,
        operation_refs=[
            "core.webhook",
            "medusa.admin_get_product",
            shopify_ref,
            *(["slack.post_message"] if notify else []),
        ],
        placeholders=[
            "PLACEHOLDER_WEBHOOK_HEADER_AUTH",
            "PLACEHOLDER_MEDUSA_API",
            "@blackswampai/n8n-nodes-medusa",
            "PLACEHOLDER_SHOPIFY_ADMIN_TOKEN_HEADER" if shopify_graphql else "PLACEHOLDER_SHOPIFY_ACCESS_TOKEN",
            *(["PLACEHOLDER_SLACK_BOT", channel] if notify else []),
        ],
        setup_notes=[
            "Medusa uses community node Product → Get.",
            "Shopify uses Admin GraphQL product query." if shopify_graphql else "Shopify uses the built-in Product → Get node.",
            *(["Slack Message → Send runs only on mismatch.", f"Slack destination: {channel}."] if notify else []),
        ],
        guarantees=[
            "both product lookups required before a comparison",
        ],
    )
