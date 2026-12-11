// Re-introduce each original lifecycle bug into a copy of the fixed graph and confirm the
// matching scenario fails, so a green run means the harness actually discriminates.
import { readFileSync, writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';

const src = process.argv[2];
const base = JSON.parse(readFileSync(src, 'utf8'));
const dir = mkdtempSync(join(tmpdir(), 'negctl-'));

const mutations = {
  'drop identifier carry (HTTP response replaces item)': (wf) => {
    for (const n of wf.nodes) {
      if (n.type === 'n8n-nodes-base.code' && n.parameters.jsCode.includes('...__carry,')) {
        n.parameters.jsCode = n.parameters.jsCode.replace('...__carry,', '');
      }
    }
  },
  '401 treated as absent (no failure gate)': (wf) => {
    wf.connections['Event Lookup OK?'].main[1] = wf.connections['Event Lookup OK?'].main[0];
  },
  'no version retry limit': (wf) => {
    wf.connections['Version Retries Left?'].main[1] = wf.connections['Version Retries Left?'].main[0];
  },
};

let ok = true;
for (const [label, mutate] of Object.entries(mutations)) {
  const wf = structuredClone(base);
  mutate(wf);
  const p = join(dir, 'mut.json');
  writeFileSync(p, JSON.stringify(wf));
  let out = '';
  let code = 0;
  try {
    out = execFileSync('node', ['scripts/mock_exec/scenarios.mjs', '-', '-', '-', p], { encoding: 'utf8' });
  } catch (e) {
    out = e.stdout;
    code = e.status;
  }
  const fails = out.split('\n').filter((l) => l.startsWith('FAIL')).map((l) => l.split('  ')[1]);
  const caught = code !== 0;
  ok &&= caught;
  console.log(`${caught ? 'CAUGHT ' : 'MISSED '} ${label} → ${fails.join(' | ') || 'no failures'}`);
}
process.exit(ok ? 0 : 1);
