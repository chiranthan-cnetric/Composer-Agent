"""Code-node bodies for the OMS paid-order, stream-router and inventory-compare compilers.

Bodies that follow an HTTP node start with `const prev = $input.item.json;`; the renderer
replaces that line with a prelude that merges carried workflow state with the response
(`prev.statusCode`, `prev.body`, `prev.__transport_timeout__`).
"""

VALIDATE_OMS_PAID = """
const raw = $input.item.json;
const body = raw.body || raw;
const email = String((body.customer && body.customer.email) || body.email || '').trim().toLowerCase();
const required = ['eventId','storefrontId','orderId','paymentStatus'];
const missing = required.filter((k) => body[k] === undefined || body[k] === null || body[k] === '');
let eventStatus = 'process';
let rejectReason = '';
if (missing.length) { eventStatus = 'reject'; rejectReason = 'missing fields: ' + missing.join(','); }
else if (!email) { eventStatus = 'reject'; rejectReason = 'missing customer.email'; }
else if (String(body.paymentStatus).toLowerCase() !== 'paid') { eventStatus = 'ignore'; rejectReason = 'paymentStatus is not paid'; }
return {
  json: {
    eventId: String(body.eventId || ''),
    storefrontId: String(body.storefrontId || ''),
    orderId: String(body.orderId || ''),
    orderRef: String(body.storefrontId) + ':' + String(body.orderId),
    customerRef: String(body.storefrontId) + ':' + email,
    customerEmail: email,
    lineItems: Array.isArray(body.lineItems) ? body.lineItems : [],
    eventStatus,
    rejectReason,
  }
};
"""

OMS_ORDER_LOOKUP = """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
let orderLookupStatus = 'failed';
if (statusCode === 404) orderLookupStatus = 'absent';
else if (statusCode === 200 && prev.body && (prev.body.orderRef || prev.body.id)) orderLookupStatus = 'exists';
return { json: { ...prev, orderLookupStatus, existingOrder: statusCode === 200 ? prev.body : null } };
"""

OMS_CUSTOMER_LOOKUP = """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
let customerLookupStatus = 'failed';
let customerId = null;
if (statusCode === 404) customerLookupStatus = 'absent';
else if (statusCode === 200 && prev.body && prev.body.customerId) { customerLookupStatus = 'exists'; customerId = prev.body.customerId; }
return { json: { ...prev, customerLookupStatus, customerId } };
"""

OMS_CUSTOMER_CREATE = """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
let customerCreateStatus = 'failed';
let customerId = prev.customerId || null;
if (statusCode >= 200 && statusCode < 300 && prev.body && prev.body.customerId) { customerCreateStatus = 'created'; customerId = prev.body.customerId; }
else if (prev.__transport_timeout__) customerCreateStatus = 'unknown';
return { json: { ...prev, customerCreateStatus, customerId } };
"""

OMS_ORDER_CREATE = """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
let orderCreateStatus = 'failed';
if (statusCode === 409) orderCreateStatus = 'conflict';
else if (prev.__transport_timeout__ || statusCode >= 500) orderCreateStatus = 'unknown';
else if (statusCode >= 200 && statusCode < 300 && prev.body && (prev.body.orderRef || prev.body.id)) orderCreateStatus = 'created';
return { json: { ...prev, orderCreateStatus } };
"""

VALIDATE_STREAM_ENVELOPE = """
const raw = $input.item.json;
const body = raw.body || raw;
const required = ['eventId','stream','eventType'];
const missing = required.filter((k) => body[k] === undefined || body[k] === null || body[k] === '');
const streamRaw = String(body.stream || '').trim();
const stream = streamRaw ? streamRaw.charAt(0).toUpperCase() + streamRaw.slice(1).toLowerCase() : '';
let envelopeStatus = 'valid';
let rejectReason = '';
if (missing.length) { envelopeStatus = 'reject'; rejectReason = 'missing fields: ' + missing.join(','); }
return {
  json: {
    ...body,
    eventId: String(body.eventId || ''),
    stream,
    eventType: String(body.eventType || '').toUpperCase(),
    outcome: String(body.outcome || 'success').toLowerCase(),
    externalRef: stream + ':' + String(body.eventId || ''),
    envelopeStatus,
    rejectReason,
  }
};
"""

LOAD_SKU_LIST = """
const raw = String($env.SELECTED_SKUS || 'PLACEHOLDER_SKU_1,PLACEHOLDER_SKU_2');
const skus = raw.split(',').map((s) => s.trim()).filter(Boolean);
const warehouseA = $env.WAREHOUSE_A_ID || 'PLACEHOLDER_WAREHOUSE_A_ID';
const warehouseB = $env.WAREHOUSE_B_ID || 'PLACEHOLDER_WAREHOUSE_B_ID';
const threshold = Number($env.INVENTORY_DIFF_THRESHOLD || 2);
const runDate = new Date().toISOString().slice(0, 10);
return skus.map((sku) => ({ json: { sku, warehouseA, warehouseB, threshold, runDate } }));
"""

SKU_MAPPING = """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
let mappingStatus = 'failed';
let skuA = null;
let skuB = null;
if (statusCode === 404) mappingStatus = 'missing';
else if (statusCode === 200 && prev.body && prev.body.warehouseSkus) {
  skuA = prev.body.warehouseSkus[prev.warehouseA] || null;
  skuB = prev.body.warehouseSkus[prev.warehouseB] || null;
  mappingStatus = (skuA && skuB) ? 'found' : 'missing';
}
return { json: { ...prev, mappingStatus, skuA, skuB } };
"""

STOCK_CAPTURE_A = """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
const ok = statusCode === 200 && prev.body && prev.body.available !== undefined;
return { json: { ...prev, stockAStatus: ok ? 'ok' : 'failed', availableA: ok ? Number(prev.body.available) : null } };
"""

STOCK_COMPARE = """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
const okB = statusCode === 200 && prev.body && prev.body.available !== undefined;
const availableB = okB ? Number(prev.body.available) : null;
const stockStatus = (prev.stockAStatus === 'ok' && okB) ? 'ok' : 'failed';
const difference = stockStatus === 'ok' ? Math.abs(Number(prev.availableA) - availableB) : null;
return {
  json: {
    ...prev,
    availableB,
    stockStatus,
    difference,
    externalRef: 'inventory:' + prev.sku + ':' + prev.runDate,
  }
};
"""

READ_PUBLISH_REQUEST = """
const raw = $input.item.json;
const body = raw.body || raw;
const requestId = String(body.requestId || body.request_id || '').trim();
const productId = String(body.productId || body.product_id || '').trim();
return {
  json: {
    requestId,
    productId,
    missingFields: [!requestId && 'requestId', !productId && 'productId'].filter(Boolean),
  }
};
"""

PRODUCT_LOOKUP = """
const prev = $input.item.json;
const statusCode = Number(prev.statusCode || 0);
const body = prev.body || {};
const gqlProduct = body.data && body.data.product;
const restProduct = (body.id || body.productId) ? body : (body.product || null);
// Medusa / Shopify app nodes return the record (or { product }) without an HTTP envelope.
const direct = prev.product || ((prev.id || prev.title) && !prev.statusCode ? prev : null);
const product = gqlProduct || restProduct || direct;
let lookupStatus = 'failed';
if (prev.__transport_timeout__ || prev.error || (Array.isArray(body.errors) && body.errors.length)) lookupStatus = 'failed';
else if (statusCode === 404 || (body.data && body.data.product === null)) lookupStatus = 'failed';
else if (product && (statusCode === 0 || (statusCode >= 200 && statusCode < 300) || gqlProduct || direct)) lookupStatus = 'ok';
return { json: { ...prev, requestId: prev.requestId, productId: prev.productId || (product && product.id) || null, product, lookupStatus, readinessStatus: lookupStatus === 'ok' ? undefined : 'lookup_failure' } };
"""

EVALUATE_PUBLISH_READINESS = """
const prev = $input.item.json;
const p = prev.product || {};
const status = String(p.status || p.publishStatus || '').toUpperCase();
const live = ['ACTIVE', 'PUBLISHED', 'LIVE'].includes(status); // Medusa uses published
const description = String(p.descriptionHtml || p.description || p.body_html || '').replace(/<[^>]*>/g, '').trim();
const minDesc = 40;
const images = Number(
  (p.mediaCount && p.mediaCount.count) ||
  (Array.isArray(p.images) ? p.images.length : 0) ||
  (Array.isArray(p.media) ? p.media.length : 0) ||
  0
);
const issues = [];
if (!description || description.length < minDesc) issues.push('description');
if (images < 1) issues.push('image');
let readinessStatus = 'ready_for_review';
if (live) readinessStatus = 'already_live';
else if (issues.length) readinessStatus = 'needs_fixes';
return {
  json: {
    ...prev,
    requestId: prev.requestId,
    productId: prev.productId || p.id || null,
    ready: !live && issues.length === 0,
    issues,
    readinessStatus,
    checkedAt: new Date().toISOString(),
    publication: 'manual',
  }
};
"""

EXTRA_CLASSIFIERS = {
    "validate_oms_paid": VALIDATE_OMS_PAID,
    "oms_order_lookup": OMS_ORDER_LOOKUP,
    "oms_customer_lookup": OMS_CUSTOMER_LOOKUP,
    "oms_customer_create": OMS_CUSTOMER_CREATE,
    "oms_order_create": OMS_ORDER_CREATE,
    "validate_stream_envelope": VALIDATE_STREAM_ENVELOPE,
    "load_sku_list": LOAD_SKU_LIST,
    "sku_mapping": SKU_MAPPING,
    "stock_capture_a": STOCK_CAPTURE_A,
    "stock_compare": STOCK_COMPARE,
    "read_publish_request": READ_PUBLISH_REQUEST,
    "product_lookup": PRODUCT_LOOKUP,
    "evaluate_publish_readiness": EVALUATE_PUBLISH_READINESS,
}
