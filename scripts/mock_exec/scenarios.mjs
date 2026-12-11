// Behavior scenarios for generated graphs. Usage:
//   node scripts/mock_exec/scenarios.mjs smoke-out/A-stub.json smoke-out/B-stub.json smoke-out/C-stub.json smoke-out/lifecycle.json
import { readFileSync } from 'node:fs';
import { runWorkflow } from './executor.mjs';

// Pass "-" to skip a graph.
const [aPath, bPath, cPath, lifePath] = process.argv.slice(2).map((p) => (p === '-' ? '' : p));
const load = (p) => JSON.parse(readFileSync(p, 'utf8'));

const ENV = {
  OMS_BASE_URL: 'http://mock.oms',
  STREAMS_BASE_URL: 'http://mock.streams',
  OPS_BASE_URL: 'http://mock.ops',
  INVENTORY_BASE_URL: 'http://mock.inventory',
  ORDER_SERVICE_BASE_URL: 'http://mock.orders',
  FULFILLMENT_BASE_URL: 'http://mock.fulfillment',
  SELECTED_SKUS: 'SKU-1',
  WAREHOUSE_A_ID: 'WH-A',
  WAREHOUSE_B_ID: 'WH-B',
  PRIMARY_WAREHOUSE_ID: 'WH-A',
  BACKUP_WAREHOUSE_ID: 'WH-B',
  MAX_VERSION_RETRIES: '2',
};

const results = [];
function check(name, cond, detail) {
  results.push({ name, pass: !!cond, detail });
}

const isWrite = (r) => ['POST', 'PUT', 'PATCH', 'DELETE'].includes(r.method);
const path = (url) => url.replace(/^https?:\/\/[^/]+/, '');
const noUndefined = (run) => run.requests.every((r) => !/undefined|null(?=\/|$)/.test(r.url));
const last = (run) => run.visited[run.visited.length - 1];

function router(routes) {
  return ({ method, url, body, node }) => {
    const p = decodeURIComponent(path(url));
    for (const [m, re, fn] of routes) {
      if (m === method && re.test(p)) return fn({ p, body, node, match: p.match(re) });
    }
    return { status: 404, body: { error: 'NOT_FOUND', path: p } };
  };
}

// ---------------- A: paid order → OMS with customer resolution ----------------
if (aPath) {
  const wf = load(aPath);
  const paid = {
    headers: {},
    body: {
      eventId: 'evt-1', storefrontId: 'eu', orderId: '1001', paymentStatus: 'paid',
      customer: { email: 'Ana@Example.com' }, lineItems: [{ sku: 'SKU-1', quantity: 1 }],
    },
  };

  let run = runWorkflow(wf, {
    triggerItem: paid, env: ENV,
    http: router([[ 'GET', /^\/orders\/eu:1001$/, () => ({ status: 200, body: { orderRef: 'eu:1001' } }) ]]),
  });
  check('A duplicate paid event → 0 customer and 0 order writes',
    run.status === 'success' && run.requests.filter(isWrite).length === 0 && /Duplicate/.test(last(run)),
    { end: last(run), writes: run.requests.filter(isWrite).length });

  run = runWorkflow(wf, {
    triggerItem: paid, env: ENV,
    http: router([
      ['GET', /^\/customers\/eu:ana@example\.com$/, () => ({ status: 200, body: { customerId: 'C-9' } })],
      ['PUT', /^\/orders\/eu:1001$/, ({ body }) => ({ status: 201, body: { orderRef: 'eu:1001', customerId: body.customerId } })],
    ]),
  });
  const orderPuts = run.requests.filter((r) => r.method === 'PUT' && /\/orders\//.test(r.url));
  const custPuts = run.requests.filter((r) => r.method === 'PUT' && /\/customers\//.test(r.url));
  check('A new order + existing customer → 1 order write, 0 customer creates',
    run.status === 'success' && orderPuts.length === 1 && custPuts.length === 0
      && orderPuts[0].body.customerId === 'C-9' && noUndefined(run),
    { end: last(run), orderPuts: orderPuts.length, custPuts: custPuts.length, customerId: orderPuts[0]?.body?.customerId });

  run = runWorkflow(wf, {
    triggerItem: paid, env: ENV,
    http: router([
      ['PUT', /^\/customers\//, () => ({ status: 201, body: { customerId: 'C-NEW' } })],
      ['PUT', /^\/orders\//, () => ({ status: 201, body: { orderRef: 'eu:1001' } })],
    ]),
  });
  check('A new order + new customer → 1 customer create then 1 order write',
    run.status === 'success'
      && run.requests.filter((r) => r.method === 'PUT' && /customers/.test(r.url)).length === 1
      && run.requests.filter((r) => r.method === 'PUT' && /orders/.test(r.url)).length === 1
      && run.requests.find((r) => r.method === 'PUT' && /orders/.test(r.url)).body.customerId === 'C-NEW',
    { end: last(run) });

  // Timeout after the OMS committed the write: must reconcile by GET, never re-PUT.
  let committed = false;
  run = runWorkflow(wf, {
    triggerItem: paid, env: ENV,
    http: router([
      ['GET', /^\/orders\/eu:1001$/, () => (committed ? { status: 200, body: { orderRef: 'eu:1001' } } : { status: 404, body: {} })],
      ['GET', /^\/customers\//, () => ({ status: 200, body: { customerId: 'C-9' } })],
      ['PUT', /^\/orders\//, () => { committed = true; throw new Error('ETIMEDOUT'); }],
    ]),
  });
  check('A timeout after committed write → reconcile by ref before any other write',
    run.status === 'success' && /Reconciled/.test(last(run))
      && run.requests.filter((r) => r.method === 'PUT' && /orders/.test(r.url)).length === 1,
    { end: last(run), orderPutAttempts: run.requests.filter((r) => r.method === 'PUT').length });

  run = runWorkflow(wf, {
    triggerItem: paid, env: ENV,
    http: router([['GET', /^\/orders\//, () => ({ status: 401, body: { error: 'unauthorized' } })]]),
  });
  check('A order lookup 401 → review before any write',
    run.requests.filter(isWrite).length === 0 && /Review Order Lookup/.test(last(run)), { end: last(run) });
}

// ---------------- B: five-stream router ----------------
if (bPath) {
  const wf = load(bPath);
  const lanes = {
    Orders: 'ORDER_CREATED', Payments: 'PAYMENT_CAPTURED', Inventory: 'STOCK_ADJUSTED',
    Delivery: 'SHIPMENT_DISPATCHED', Returns: 'RETURN_REQUESTED',
  };
  const streamRouter = () => router([
    ['PUT', /^\/streams\/[^/]+\/events\/[^/]+$/, () => ({ status: 200, body: { stored: true } })],
    ['PUT', /^\/alerts\//, () => ({ status: 200, body: { alerted: true } })],
  ]);
  for (const [stream, type] of Object.entries(lanes)) {
    for (const outcome of ['success', 'exception']) {
      const payload = { eventId: `e-${stream}-${outcome}`, stream: stream.toLowerCase(), eventType: type, outcome };
      if (stream !== 'Inventory') payload.orderId = 'o-1';
      const run = runWorkflow(wf, { triggerItem: { body: payload }, env: ENV, http: streamRouter() });
      const w = run.requests.filter(isWrite);
      const expect = outcome === 'success' ? `/streams/${stream}/events/` : '/alerts/';
      check(`B ${stream} ${outcome} → ${outcome === 'success' ? 'record' : 'alert'}`,
        run.status === 'success' && w.length === 1 && w[0].url.includes(expect) && noUndefined(run)
          && run.visited.includes(`${stream}: Switch Event Type`),
        { end: last(run), writes: w.map((r) => path(r.url)) });
    }
  }
  let run = runWorkflow(wf, { triggerItem: { body: { eventId: 'inv-1', stream: 'Inventory', eventType: 'STOCK_RESERVED' } }, env: ENV, http: streamRouter() });
  check('B inventory event without orderId → reaches Inventory lane',
    run.visited.includes('Inventory: Switch Event Type') && run.requests.filter(isWrite).length === 1 && noUndefined(run),
    { end: last(run) });
  run = runWorkflow(wf, { triggerItem: { body: { eventId: 'x-1', stream: 'Loyalty', eventType: 'POINTS' } }, env: ENV, http: streamRouter() });
  check('B unknown stream → unknown output, 0 writes',
    last(run) === 'Review Unknown Stream' && run.requests.length === 0, { end: last(run) });
  run = runWorkflow(wf, { triggerItem: { body: { eventId: 'x-2', stream: 'Orders', eventType: 'ORDER_TELEPORTED' } }, env: ENV, http: streamRouter() });
  check('B unknown event type in a lane → lane review, 0 writes',
    last(run) === 'Orders: Review Unknown Event Type' && run.requests.length === 0, { end: last(run) });
  run = runWorkflow(wf, { triggerItem: { body: { stream: 'Orders' } }, env: ENV, http: streamRouter() });
  check('B invalid envelope → reject before Switch Stream',
    last(run) === 'Reject Invalid Envelope' && !run.visited.includes('Switch Stream'), { end: last(run) });
}

// ---------------- C: daily warehouse inventory comparison ----------------
if (cPath) {
  const wf = load(cPath);
  const inv = (a, b, mapping = true) => router([
    ['GET', /^\/sku-mappings\/SKU-1$/, () => (mapping
      ? { status: 200, body: { warehouseSkus: { 'WH-A': 'A-SKU-1', 'WH-B': 'B-SKU-1' } } }
      : { status: 404, body: {} })],
    ['GET', /^\/stock\/WH-A\/A-SKU-1$/, () => ({ status: 200, body: { available: a } })],
    ['GET', /^\/stock\/WH-B\/B-SKU-1$/, () => ({ status: 200, body: { available: b } })],
    ['PUT', /^\/alerts\//, () => ({ status: 200, body: {} })],
  ]);
  const trig = { timestamp: '2026-12-08T06:00:00Z' };
  let run = runWorkflow(wf, { triggerItem: trig, env: ENV, http: inv(10, 7) });
  check('C difference 3 > 2 → one alert, zero order writes',
    run.requests.filter(isWrite).length === 1 && run.requests.filter(isWrite)[0].url.includes('/alerts/')
      && run.requests.filter(isWrite)[0].body.difference === 3 && noUndefined(run),
    { end: last(run), urls: run.requests.map((r) => `${r.method} ${path(r.url)}`) });
  run = runWorkflow(wf, { triggerItem: trig, env: ENV, http: inv(10, 8) });
  check('C difference 2 → no alert', run.requests.filter(isWrite).length === 0 && /Within Tolerance/.test(last(run)), { end: last(run) });
  run = runWorkflow(wf, { triggerItem: trig, env: ENV, http: inv(10, 8, false) });
  check('C missing SKU mapping → review, no stock calls, no writes',
    last(run) === 'Review Missing SKU Mapping' && !run.requests.some((r) => /\/stock\//.test(r.url)) && !run.requests.some(isWrite),
    { end: last(run) });
}

// ---------------- Lifecycle router: lookup errors and version conflicts ----------------
if (lifePath) {
  const wf = load(lifePath);
  const paidEvent = {
    headers: {},
    body: {
      eventId: 'L-1', storefrontId: 'eu', orderId: '77', eventType: 'ORDER_PAID',
      lineItems: [{ lineId: 'l1', sku: 'SKU-1', quantity: 1 }],
    },
  };
  const order = (version = 1) => ({
    status: 200,
    body: { order: { orderId: '77', version, payment: { status: 'confirmed' }, risk: { result: 'approved' },
      totals: { grandTotal: 50 }, currency: 'USD', allowSplit: false, lines: [{ lineId: 'l1', sku: 'SKU-1', quantity: 1 }] } },
  });

  let run = runWorkflow(wf, {
    triggerItem: paidEvent, env: ENV,
    http: router([
      ['GET', /^\/orders\/eu:77$/, () => order()],
      ['PUT', /^\/events\/L-1\/decision$/, () => ({ status: 200, body: { status: 'processed', result: 'reserved' } })],
    ]),
  });
  const orderGet = run.requests.find((r) => r.method === 'GET' && /\/orders\//.test(r.url));
  check('Lifecycle event lookup 404 → identifiers survive, no undefined URL',
    noUndefined(run) && orderGet && orderGet.url.endsWith('/orders/eu%3A77')
      && run.requests.some((r) => r.method === 'PUT' && r.url.endsWith('/events/L-1/decision')),
    { urls: run.requests.map((r) => `${r.method} ${path(r.url)}`), end: last(run) });

  run = runWorkflow(wf, {
    triggerItem: paidEvent, env: ENV,
    http: router([['GET', /^\/events\//, () => ({ status: 401, body: { error: 'unauthorized' } })]]),
  });
  check('Lifecycle event lookup 401 → explicit failure before any write',
    run.status === 'error' && /Event Lookup/.test(run.failedNode || '') && !run.requests.some(isWrite),
    { status: run.status, failedNode: run.failedNode });

  let puts = 0;
  run = runWorkflow(wf, {
    triggerItem: paidEvent, env: ENV,
    http: router([
      ['GET', /^\/orders\//, () => order(1 + puts)],
      ['PUT', /^\/events\/L-1\/decision$/, () => { puts += 1; return puts === 1 ? { status: 409, body: { code: 'VERSION_CONFLICT' } } : { status: 200, body: { status: 'processed', result: 'reserved' } }; }],
    ]),
  });
  check('Lifecycle version conflict once → reload, reevaluate, apply',
    puts === 2 && run.requests.filter((r) => r.method === 'GET' && /\/orders\//.test(r.url)).length === 2,
    { puts, end: last(run) });

  puts = 0;
  run = runWorkflow(wf, {
    triggerItem: paidEvent, env: ENV,
    http: router([
      ['GET', /^\/orders\//, () => order(1)],
      ['PUT', /^\/events\/L-1\/decision$/, () => { puts += 1; return { status: 409, body: { code: 'VERSION_CONFLICT' } }; }],
    ]),
  });
  check('Lifecycle persistent version conflict → review after retry limit',
    run.status === 'success' && /Retries Exhausted/.test(last(run)) && puts === 3,
    { puts, end: last(run) });

  let decided = false;
  run = runWorkflow(wf, {
    triggerItem: paidEvent, env: ENV,
    http: router([
      ['GET', /^\/events\/L-1$/, () => (decided ? { status: 200, body: { status: 'processed', decision: { result: 'reserved' } } } : { status: 404, body: {} })],
      ['GET', /^\/orders\//, () => order(1)],
      ['PUT', /^\/events\/L-1\/decision$/, () => { decided = true; throw new Error('ETIMEDOUT'); }],
    ]),
  });
  check('Lifecycle timeout after committed decision → reconcile by eventId, no second write',
    run.requests.filter((r) => r.method === 'PUT').length === 1
      && run.requests.filter((r) => r.method === 'GET' && /\/events\/L-1$/.test(r.url)).length >= 2,
    { end: last(run), puts: run.requests.filter((r) => r.method === 'PUT').length });
}

let failed = 0;
for (const r of results) {
  if (!r.pass) failed += 1;
  console.log(`${r.pass ? 'PASS' : 'FAIL'}  ${r.name}${r.pass ? '' : '  ' + JSON.stringify(r.detail)}`);
}
console.log(`\n${results.length - failed}/${results.length} scenarios passed`);
process.exit(failed ? 1 : 0);
