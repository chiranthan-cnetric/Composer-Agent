# Agent Composer

**Turn a plain-English commerce request into an importable n8n workflow.**

Agent Composer sits between your ops / commerce description and n8n. You describe what should happen (webhook validation, Medusa lookups, OpenOMS sync, Slack rules, etc.). It plans against a **verified service registry**, compiles a real node graph, and exports **inactive** workflow JSON with unbound credentials for review.

```
English request  →  analyze (Ollama or stub)  →  compile + validate  →  n8n JSON  →  import & activate
```

Built for teams that want local-first generation (Ollama), contract-gated private APIs, and predictable webhook/OMS shapes—not free-form LLM JSON dumped into n8n.

---

## Why it exists

Hand-building n8n graphs for every checkout preview, order lookup, or OMS handoff is slow and inconsistent. Agent Composer:

- Keeps **platform knowledge in `data/contracts/`** (Medusa, OpenOMS, Shopify Plus, Fluent, Slack, core webhook nodes, …)
- Lets a **local model** propose intent, then a **deterministic compiler** wires triggers, IFs, responds, and HTTP/community nodes
- Exports workflows **inactive** so nothing fires until credentials and placeholders are bound

---

## Requirements

| Need | Notes |
|------|--------|
| Python **3.11+** | Required |
| [Ollama](https://ollama.com/) | Recommended for live planning (`qwen3.5:9b` or `qwen2.5:7b`) |
| [n8n](https://n8n.io/) | Optional; needed to run the exported JSON |
| Stub mode | `AGENT_COMPOSER_LLM=stub` works fully offline (heuristic planner) |

---

## Install

```bash
git clone https://github.com/chiranthan-cnetric/Composer-Agent.git
cd Composer-Agent

python -m venv .venv
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ollama pull qwen3.5:9b
```

**macOS / Linux**

```bash
source .venv/bin/activate
pip install -e ".[dev]"
ollama pull qwen3.5:9b
```

---

## Run the UI

```powershell
# Windows
.\run_ui.ps1
```

```bash
# Any OS
python -m agent_composer.web
```

Open **http://127.0.0.1:8765/**

1. Pick model + mode (**Let AI decide** vs **Detailed**)
2. Describe the automation (or paste a private contract)
3. **Generate workflow** → download JSON
4. Import into n8n → bind credentials → activate when ready

---

## CLI

```bash
# Live Ollama
export AGENT_COMPOSER_MODEL=qwen3.5:9b   # PowerShell: $env:AGENT_COMPOSER_MODEL="qwen3.5:9b"

agent-composer "Authenticated POST webhook receives checkoutId, cartId, paymentStatus. Missing or blank -> HTTP 400. Else HTTP 200 echoing those three fields. No Slack." \
  --out checkout-echo.json
```

Offline / deterministic:

```bash
export AGENT_COMPOSER_LLM=stub
agent-composer "When a Medusa order is placed, create it in OpenOMS" --out order-sync.json
```

Private API (no guessing endpoints):

```bash
agent-composer "Create an order using the local private OMS contract" \
  --contract fixtures/private_oms.contract.yaml \
  --openapi fixtures/private_oms.openapi.json \
  --out private-order.json
```

---

## Import into n8n

1. n8n → **Workflows → Import from File**
2. Open the Setup sticky note — bind listed credentials
3. Replace `PLACEHOLDER_*` values
4. Complete provider wiring if needed (Medusa subscriber, Shopify trigger, …)
5. Activate only after review (exports are inactive by default)

---

## Configuration

| Variable | Meaning | Default |
|----------|---------|---------|
| `AGENT_COMPOSER_LLM` | `ollama` \| `stub` \| `hf` | `ollama` |
| `AGENT_COMPOSER_MODEL` | Model id | auto-detect (`qwen3.5:9b` preferred) |
| `AGENT_COMPOSER_OLLAMA_HOST` | Ollama URL | `http://127.0.0.1:11434` |
| `AGENT_COMPOSER_MODE` | `ai_decide` or `detailed` | `ai_decide` |
| `AGENT_COMPOSER_RECIPES` | `0` / `false` = skip recipe short-circuit | on |
| `AGENT_COMPOSER_DATA_DIR` | Contracts root | `./data` |
| `AGENT_COMPOSER_N8N_URL` | n8n base for helpers | `http://127.0.0.1:5678` |

---

## Repository layout

```
src/agent_composer/     Planner, compiler, CLI, web UI
data/contracts/         Verified commerce + n8n capabilities
fixtures/               Sample private OpenAPI / contracts
scripts/                mock_exec + acceptance helpers
tests/                  Stub-backed regression suite
run_ui.ps1 / run_ui.py  UI launchers
```

---

## Tests

```bash
export AGENT_COMPOSER_LLM=stub    # PowerShell: $env:AGENT_COMPOSER_LLM="stub"
pytest -q
```

---

## Design notes

- **Analyzer** proposes structured intent (Ollama JSON or heuristics).
- **Compiler** owns edges, respond paths, and registry-safe operations—models do not invent private APIs.
- Recognised local webhook shapes (checkout echo, gift note, restock, refund, Medusa order/SKU previews, ops router) use deterministic profiles so behaviour stays stable.
- Set `AGENT_COMPOSER_RECIPES=0` when you want every prompt to go through the live analyzer path.

---

## Maintainer

**chiranthan-cnetric** — [chiranthan@cnetric.com](mailto:chiranthan@cnetric.com)

Repository: [github.com/chiranthan-cnetric/Composer-Agent](https://github.com/chiranthan-cnetric/Composer-Agent)
