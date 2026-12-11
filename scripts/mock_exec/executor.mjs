// Minimal n8n graph interpreter for smoke tests. Executes generated workflow JSON against
// in-process mock services (no network). Covers the node types the composer emits.
//
// Semantics mirrored from n8n 1.x:
//  - Expressions: "=..." strings with {{ }} blocks; a lone block returns the raw value.
//  - Code (v2): runOnceForEachItem / runOnceForAllItems, $input, $json, $env, $('Node').item/.isExecuted.
//  - IF (v2): boolean-true condition on leftValue → output 0 (true) / 1 (false).
//  - Switch (v3): first matching rule wins; fallbackOutput "extra" → output rules.length.
//  - Set (v3.4): assignments, includeOtherFields keeps input fields.
//  - HTTP (v4.2): fullResponse+neverError → {statusCode, body, headers}; retryOnFail/maxTries;
//    onError continueRegularOutput → {error:{message}} on transport failure.
//  - stopAndError: fails the execution.

export class ExecutionError extends Error {
  constructor(message, node) {
    super(message);
    this.node = node;
  }
}

// Minimal stand-in for n8n's Luxon `$now` (minus/plus/toISO only).
function luxonLike(ms) {
  const unit = { days: 864e5, hours: 36e5, minutes: 6e4 };
  const shift = (d, sign) => Object.entries(d).reduce((t, [k, v]) => t + sign * v * (unit[k] || 0), ms);
  return {
    minus: (d) => luxonLike(shift(d, -1)),
    plus: (d) => luxonLike(shift(d, 1)),
    toISO: () => new Date(ms).toISOString(),
    toString: () => new Date(ms).toISOString(),
  };
}

function evalJs(expr, scope) {
  const names = Object.keys(scope);
  // eslint-disable-next-line no-new-func
  const fn = new Function(...names, `return (${expr});`);
  return fn(...names.map((n) => scope[n]));
}

export function evaluate(value, scope) {
  if (typeof value !== 'string' || !value.startsWith('=')) return value;
  const tpl = value.slice(1);
  const blocks = [...tpl.matchAll(/\{\{([\s\S]*?)\}\}/g)];
  if (blocks.length === 1 && blocks[0][0].trim() === tpl.trim()) {
    return evalJs(blocks[0][1], scope);
  }
  return tpl.replace(/\{\{([\s\S]*?)\}\}/g, (_, e) => {
    const v = evalJs(e, scope);
    return typeof v === 'object' ? JSON.stringify(v) : String(v);
  });
}

export function runWorkflow(workflow, { triggerItem, env = {}, http, maxSteps = 5000 }) {
  const nodes = Object.fromEntries(workflow.nodes.map((n) => [n.name, n]));
  const conns = workflow.connections || {};
  const trigger = workflow.nodes.find(
    (n) => n.type === 'n8n-nodes-base.webhook' || n.type.endsWith('Trigger'),
  );
  const visited = [];
  const requests = [];
  const responses = [];
  const executed = new Set();
  let status = 'success';
  let error = null;
  let failedNode = null;

  // An item carries its lineage so $('Node').item resolves like n8n paired items.
  const queue = [{ node: trigger.name, items: [{ json: triggerItem, lineage: {} }] }];
  let steps = 0;

  const scopeFor = (item, allItems) => {
    const $ = (name) => {
      const hit = item.lineage[name];
      return {
        isExecuted: executed.has(name),
        item: hit ? { json: hit } : undefined,
        first: () => (hit ? { json: hit } : undefined),
        all: () => (hit ? [{ json: hit }] : []),
      };
    };
    return {
      $json: item.json,
      $env: env,
      $,
      $input: {
        item: { json: item.json },
        first: () => ({ json: (allItems[0] || item).json }),
        all: () => allItems.map((i) => ({ json: i.json })),
      },
      $now: luxonLike(Date.now()),
      DateTime: undefined,
    };
  };

  const emit = (name, outputs, srcItemsByOutput) => {
    const outs = (conns[name] && conns[name].main) || [];
    outputs.forEach((items, idx) => {
      if (!items.length) return;
      for (const target of outs[idx] || []) {
        queue.push({ node: target.node, items });
      }
    });
  };

  const withLineage = (parent, json, nodeName) => ({
    json,
    lineage: { ...parent.lineage, [nodeName]: json },
  });

  try {
    while (queue.length) {
      if (++steps > maxSteps) throw new ExecutionError('max steps exceeded (loop?)', null);
      const { node: name, items } = queue.shift();
      const node = nodes[name];
      if (!node) throw new ExecutionError(`connection to missing node ${name}`, name);
      executed.add(name);
      visited.push(name);
      const p = node.parameters || {};
      const type = node.type;

      if (type === 'n8n-nodes-base.webhook' || type.endsWith('Trigger')) {
        emit(name, [items.map((i) => withLineage(i, i.json, name))]);
        continue;
      }
      if (type === 'n8n-nodes-base.respondToWebhook') {
        const item = items[0];
        const scope = scopeFor(item, items);
        responses.push({
          status: Number(evaluate(p.options?.responseCode ?? 200, scope)),
          body: evaluate(p.responseBody, scope),
        });
        emit(name, [items.map((i) => withLineage(i, i.json, name))]);
        continue;
      }
      if (type === 'n8n-nodes-base.noOp') {
        emit(name, [items.map((i) => withLineage(i, i.json, name))]);
        continue;
      }
      if (type === 'n8n-nodes-base.stopAndError') {
        const message = p.errorMessage && evaluate(p.errorMessage, scopeFor(items[0], items));
        throw new ExecutionError(message || 'stopAndError', name);
      }
      if (type === 'n8n-nodes-base.code') {
        const code = p.jsCode || '';
        // eslint-disable-next-line no-new-func
        const make = (scope) => new Function(...Object.keys(scope), code);
        let out = [];
        if (p.mode === 'runOnceForAllItems') {
          const scope = scopeFor(items[0], items);
          const res = make(scope)(...Object.values(scope));
          const arr = Array.isArray(res) ? res : [res];
          out = arr.map((r) => withLineage(items[0], r.json, name));
        } else {
          for (const item of items) {
            const scope = scopeFor(item, items);
            const res = make(scope)(...Object.values(scope));
            const arr = Array.isArray(res) ? res : [res];
            for (const r of arr) out.push(withLineage(item, r.json, name));
          }
        }
        emit(name, [out]);
        continue;
      }
      if (type === 'n8n-nodes-base.if') {
        const t = [];
        const f = [];
        for (const item of items) {
          const scope = scopeFor(item, items);
          const conds = (p.conditions && p.conditions.conditions) || [];
          const ok = conds.every((c) => evaluate(c.leftValue, scope) === true);
          (ok ? t : f).push(withLineage(item, item.json, name));
        }
        emit(name, [t, f]);
        continue;
      }
      if (type === 'n8n-nodes-base.switch') {
        const rules = (p.rules && p.rules.values) || [];
        const outputs = Array.from({ length: rules.length + 1 }, () => []);
        for (const item of items) {
          const scope = scopeFor(item, items);
          let idx = rules.findIndex((r) =>
            (r.conditions.conditions || []).every(
              (c) => String(evaluate(c.leftValue, scope)) === String(c.rightValue),
            ),
          );
          if (idx < 0) {
            if ((p.options || {}).fallbackOutput !== 'extra') continue;
            idx = rules.length;
          }
          outputs[idx].push(withLineage(item, item.json, name));
        }
        emit(name, outputs);
        continue;
      }
      if (type === 'n8n-nodes-base.set') {
        const out = items.map((item) => {
          const scope = scopeFor(item, items);
          const base = p.includeOtherFields ? { ...item.json } : {};
          for (const a of (p.assignments && p.assignments.assignments) || []) {
            base[a.name] = evaluate(a.value, scope);
          }
          return withLineage(item, base, name);
        });
        emit(name, [out]);
        continue;
      }
      if (type === 'n8n-nodes-base.httpRequest') {
        const out = [];
        for (const item of items) {
          const scope = scopeFor(item, items);
          const method = String(p.method || 'GET').toUpperCase();
          const url = String(evaluate(p.url, scope));
          let body;
          if (p.sendBody && p.jsonBody !== undefined) {
            body = evaluate(p.jsonBody, scope);
            if (typeof body === 'string') {
              try { body = JSON.parse(body); } catch { /* keep string */ }
            }
          }
          const tries = node.retryOnFail ? Number(node.maxTries || 3) : 1;
          let result;
          let lastErr;
          for (let attempt = 1; attempt <= tries; attempt++) {
            requests.push({ node: name, method, url, body, attempt });
            try {
              const res = http({ method, url, body, node: name });
              result = { statusCode: res.status, body: res.body ?? {}, headers: {} };
              lastErr = null;
              break;
            } catch (e) {
              lastErr = e;
            }
          }
          if (lastErr) {
            if (node.onError === 'continueRegularOutput') {
              result = { error: { message: String(lastErr.message || lastErr) } };
            } else {
              throw new ExecutionError(`${name}: ${lastErr.message || lastErr}`, name);
            }
          }
          out.push(withLineage(item, result, name));
        }
        emit(name, [out]);
        continue;
      }
      if (['n8n-nodes-base.shopify', 'n8n-nodes-base.emailSend', 'n8n-nodes-base.slack', '@blackswampai/n8n-nodes-medusa.medusa'].includes(type)) {
        // Built-in app nodes: evaluate parameters exactly as n8n would and hand them to the mock service.
        const evalDeep = (v, scope) => (typeof v === 'string' ? evaluate(v, scope)
          : Array.isArray(v) ? v.map((x) => evalDeep(x, scope))
          : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, evalDeep(x, scope)]))
          : v);
        const out = [];
        for (const item of items) {
          const scope = scopeFor(item, items);
          const body = evalDeep(p, scope);
          requests.push({ node: name, method: 'NODE', url: type, body, attempt: 1 });
          const res = http({ method: 'NODE', url: type, body, node: name });
          for (const r of Array.isArray(res) ? res : [res]) out.push(withLineage(item, r, name));
        }
        emit(name, [out]);
        continue;
      }
      throw new ExecutionError(`unsupported node type ${type}`, name);
    }
  } catch (e) {
    status = 'error';
    error = String(e.message || e);
    failedNode = e.node || null;
  }
  return { status, error, failedNode, visited, requests, responses };
}
