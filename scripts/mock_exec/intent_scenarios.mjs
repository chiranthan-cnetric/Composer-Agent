// Behavior checks for intent-compiled graphs (readiness, delegated search index, notification, custom contract, weekly report).
// Usage: node scripts/mock_exec/intent_scenarios.mjs <dir with R-*.json 2-*.json 3-*.json 4a-*.json 5-*.json> <suffix>
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { runWorkflow } from './executor.mjs';

const [dir, suffix] = process.argv.slice(2);
const load = (id) => {
  const p = join(dir, `${id}-${suffix}.json`);
  return existsSync(p) ? JSON.parse(readFileSync(p, 'utf8')) : null;
};
const ENV = {
  SHOPIFY_SHOP_DOMAIN: 'mock-shop.myshopify.com', ALGOLIA_APP_ID: 'APP', ALGOLIA_INDEX_NAME: 'products',
  NOTIFY_FROM_EMAIL: 'bot@example.com', ACME_LOYALTY_BASE_URL: 'http://mock.acme',
};
const results = [];
const check = (name, cond, detail) => results.push({ name, pass: !!cond, detail });
const gql = (body) => (typeof body === 'object' ? body : JSON.parse(body));

const product = (over = {}) => ({
  id: 'gid://shopify/Product/1', title: 'Desk', descriptionHtml: '<p>Oak</p>', status: 'DRAFT',
  mediaCount: { count: 2 }, variants: { nodes: [{ id: 'v1', sku: 'DESK-1', price: '120.00' }] }, ...over,
});
const shopify = (prod, userErrors = []) => ({ method, url, body }) => {
  const q = gql(body).query;
  if (q.includes('product(id')) return { status: 200, body: { data: { product: prod } } };
  if (q.includes('metafieldsSet')) return { status: 200, body: { data: { metafieldsSet: { metafields: [], userErrors } } } };
  return { status: 404, body: {} };
};
const trig = { id: 1, admin_graphql_api_id: 'gid://shopify/Product/1', title: 'Desk' };

const R = load('R');
if (R) {
  let run = runWorkflow(R, { triggerItem: trig, env: ENV, http: shopify(product()) });
  const set = run.requests.find((r) => gql(r.body || '{}').query?.includes('metafieldsSet'));
  const mf = set && gql(set.body).variables.metafields[0];
  check('Readiness: complete product → metafieldsSet ready=true on the same product',
    run.status === 'success' && mf && mf.ownerId === 'gid://shopify/Product/1' && JSON.parse(mf.value).ready === true
      && run.requests[0].url === 'https://mock-shop.myshopify.com/admin/api/2026-10/graphql.json' && run.visited.at(-1) === 'Done',
    { end: run.visited.at(-1), mf });
  run = runWorkflow(R, { triggerItem: trig, env: ENV, http: shopify(product({ mediaCount: { count: 0 }, variants: { nodes: [{ sku: '', price: '0' }] } })) });
  const mf2 = gql(run.requests.find((r) => gql(r.body).query.includes('metafieldsSet')).body).variables.metafields[0];
  const v2 = JSON.parse(mf2.value);
  check('Readiness: missing image/price/SKU → ready=false with exact missing fields',
    v2.ready === false && ['image', 'price', 'sku'].every((f) => v2.missing.includes(f)) && !v2.missing.includes('title'), v2);
  run = runWorkflow(R, { triggerItem: trig, env: ENV, http: shopify(product(), [{ field: ['value'], message: 'bad', code: 'INVALID' }]) });
  check('Readiness: metafieldsSet userErrors → review branch, not Done', run.visited.at(-1).startsWith('Review'), { end: run.visited.at(-1) });
  run = runWorkflow(R, { triggerItem: trig, env: ENV, http: () => ({ status: 401, body: { errors: 'unauthorized' } }) });
  check('Readiness: product query 401 → review before any write',
    run.visited.at(-1).startsWith('Review') && run.requests.length === 1, { end: run.visited.at(-1) });
}

const S = load('2');
if (S) {
  const calls = [];
  const run = runWorkflow(S, {
    triggerItem: { headers: { 'x-secret': 's' }, body: { id: 'p-9', title: 'Lamp', price: 30 } }, env: ENV,
    http: (r) => { calls.push(r); return { status: 200, body: { objectID: 'p-9', taskID: 1 } }; },
  });
  const c = calls[0];
  check('Search index: Algolia PUT with stable objectID, payload excludes webhook headers',
    run.status === 'success' && c && c.method === 'PUT' && c.url === 'https://APP.algolia.net/1/indexes/products/p-9'
      && c.body.objectID === 'p-9' && c.body.headers === undefined && run.visited.at(-1) === 'Done',
    { url: c?.url, body: c?.body });
}

const N = load('3');
if (N) {
  const calls = [];
  const run = runWorkflow(N, { triggerItem: { body: { orderId: 'o-1', status: 'ready' } }, env: ENV,
    http: (r) => { calls.push(r); return { messageId: 'm1' }; } });
  check('Notification: email to the answered address', run.status === 'success' && calls[0]?.body.toEmail === 'warehouse@example.com'
    && calls[0].body.fromEmail === 'bot@example.com', calls[0]?.body);
}

const L = load('4a');
if (L) {
  const calls = [];
  // Shopify orders/paid payloads carry the buyer email at the top level and under customer.
  const run = runWorkflow(L, { triggerItem: { id: 77, email: 'a@b.co', total_price: '42.50', customer: { email: 'a@b.co' } }, env: ENV,
    http: (r) => { calls.push(r); return r.method === 'GET' ? { status: 200, body: { memberId: 'm-1', tier: 'gold' } } : { status: 201, body: { balance: 42 } }; } });
  const adds = calls.filter((c) => c.method === 'POST' && c.url.endsWith('/points'));
  check('Custom contract: Acme add_points called once with idempotency key from the order',
    run.status === 'success' && adds.length === 1 && adds[0].url === 'http://mock.acme/v2/members/a%40b.co/points'
      && adds[0].body.points === 42 && adds[0].body.idempotencyKey === 'order:77', calls);
}

const W = load('5');
if (W) {
  const calls = [];
  const run = runWorkflow(W, { triggerItem: { timestamp: '2026-12-07T08:00:00Z' }, env: ENV,
    http: (r) => {
      calls.push(r);
      if (r.url === 'n8n-nodes-base.shopify') return [{ id: 1, total_price: '10.00', currency: 'USD' }, { id: 2, total_price: '15.50', currency: 'USD' }, { id: 3, total_price: '4.50', currency: 'USD' }];
      return { messageId: 'm2' };
    } });
  const shop = calls.find((c) => c.url === 'n8n-nodes-base.shopify');
  const mail = calls.filter((c) => c.url === 'n8n-nodes-base.emailSend');
  check('Weekly report: getAll orders since 7 days, one email with the summary',
    run.status === 'success' && shop && shop.body.operation === 'getAll' && mail.length === 1
      && mail[0].body.toEmail === 'ops@example.com' && /3 orders .* total 30\.00 USD/.test(mail[0].body.text),
    { since: shop?.body?.options?.createdAtMin, text: mail[0]?.body?.text });
}

let failed = 0;
for (const r of results) {
  if (!r.pass) failed += 1;
  console.log(`${r.pass ? 'PASS' : 'FAIL'}  ${r.name}${r.pass ? '' : '  ' + JSON.stringify(r.detail)}`);
}
console.log(`\n${results.length - failed}/${results.length} intent scenarios passed`);
process.exit(failed ? 1 : 0);
