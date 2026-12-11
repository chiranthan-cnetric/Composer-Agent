// Behavior checks for the product-readiness / publish-request workflow.
// Usage: node scripts/mock_exec/product_readiness_scenarios.mjs <workflow.json>
import { readFileSync } from 'node:fs';
import { runWorkflow } from './executor.mjs';

const workflow = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const ENV = { CUSTOM_REST_BASE_URL: 'http://mock.custom-rest' };
const results = [];
const check = (name, cond, detail) => results.push({ name, pass: !!cond, detail });

const trigger = (over = {}) => ({
  headers: { 'x-secret': 's' },
  body: { requestId: 'req-1', productId: 'prod-9', ...over },
});

const draftShortNoImages = {
  id: 'prod-9',
  title: 'Lamp',
  description: 'Tiny', // < 40 chars → description issue
  status: 'DRAFT',
  images: [],
};

const liveProduct = {
  id: 'prod-9',
  title: 'Lamp',
  description: 'A carefully written product description that is long enough to pass.',
  status: 'ACTIVE',
  images: [{ src: 'https://cdn/x.jpg' }],
};

const readyDraft = {
  id: 'prod-9',
  title: 'Lamp',
  description: 'A carefully written product description that is long enough to pass.',
  status: 'DRAFT',
  images: [{ src: 'https://cdn/x.jpg' }],
};

const httpFor = (product, { failLookup = false } = {}) => (r) => {
  if (failLookup && r.method === 'GET') return { status: 404, body: { error: 'not found' } };
  if (r.method === 'GET' && String(r.url).includes('/products/')) {
    return { status: 200, body: product };
  }
  if (r.method === 'PUT' && String(r.url).includes('/publish-requests/')) {
    return { status: 200, body: { requestId: 'req-1', status: 'saved' } };
  }
  return { status: 404, body: {} };
};

// Structural: required PUT present, Slack absent
const nodes = workflow.nodes || [];
const puts = nodes.filter(
  (n) =>
    n.type === 'n8n-nodes-base.httpRequest' &&
    String((n.parameters || {}).method || '').toUpperCase() === 'PUT' &&
    String((n.parameters || {}).url || '').includes('/publish-requests/'),
);
const slack = nodes.filter((n) => n.type === 'n8n-nodes-base.slack' || /slack/i.test(n.name || ''));
check(
  'Regression: required PUT /publish-requests present and Slack absent',
  puts.length >= 1 && slack.length === 0,
  { puts: puts.map((n) => n.name), slack: slack.map((n) => n.name) },
);

// Draft with short description + no images → exactly one PUT containing both issues
{
  const run = runWorkflow(workflow, {
    triggerItem: trigger(),
    env: ENV,
    http: httpFor(draftShortNoImages),
  });
  const putCalls = run.requests.filter(
    (r) => r.method === 'PUT' && String(r.url).includes('/publish-requests/'),
  );
  const body = putCalls[0]?.body || {};
  const issues = body.issues || [];
  check(
    'Draft short description + no images → one PUT with both issues',
    run.status === 'success' &&
      putCalls.length === 1 &&
      issues.includes('description') &&
      issues.includes('image') &&
      body.status === 'needs_fixes',
    { puts: putCalls.length, body, end: run.visited.at(-1), err: run.error },
  );
}

// Lookup failure → zero PUTs
{
  const run = runWorkflow(workflow, {
    triggerItem: trigger(),
    env: ENV,
    http: httpFor(draftShortNoImages, { failLookup: true }),
  });
  const putCalls = run.requests.filter(
    (r) => r.method === 'PUT' && String(r.url).includes('/publish-requests/'),
  );
  check(
    'API lookup failure → zero PUTs',
    putCalls.length === 0 && run.visited.some((n) => /lookup failure/i.test(n)),
    { puts: putCalls.length, visited: run.visited, err: run.error },
  );
}

// Already live → zero PUTs
{
  const run = runWorkflow(workflow, {
    triggerItem: trigger(),
    env: ENV,
    http: httpFor(liveProduct),
  });
  const putCalls = run.requests.filter(
    (r) => r.method === 'PUT' && String(r.url).includes('/publish-requests/'),
  );
  check(
    'Already live → zero PUTs',
    putCalls.length === 0 && run.visited.some((n) => /already live/i.test(n)),
    { puts: putCalls.length, visited: run.visited },
  );
}

// Ready draft → one PUT ready_for_review
{
  const run = runWorkflow(workflow, {
    triggerItem: trigger(),
    env: ENV,
    http: httpFor(readyDraft),
  });
  const putCalls = run.requests.filter(
    (r) => r.method === 'PUT' && String(r.url).includes('/publish-requests/'),
  );
  check(
    'Ready draft → one PUT ready_for_review',
    putCalls.length === 1 && putCalls[0].body?.status === 'ready_for_review',
    { puts: putCalls.length, body: putCalls[0]?.body },
  );
}

let failed = 0;
for (const r of results) {
  if (!r.pass) failed += 1;
  console.log(`${r.pass ? 'PASS' : 'FAIL'}  ${r.name}${r.pass ? '' : '  ' + JSON.stringify(r.detail)}`);
}
console.log(`\n${results.length - failed}/${results.length} product-readiness checks passed`);
process.exit(failed ? 1 : 0);
