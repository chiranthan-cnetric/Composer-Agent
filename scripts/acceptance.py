"""Acceptance cases through the shared generation path (same code the CLI and web UI call).

Usage: .venv\\Scripts\\python.exe scripts\\acceptance.py [--backend stub|ollama] [--model NAME] [--only 0,1,2]
Writes smoke-out/acceptance-<backend>-<model>.json with per-turn traces.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_composer.config import Config  # noqa: E402
from agent_composer.planning import pipeline as pl  # noqa: E402
from agent_composer.render.fingerprint import graph_fingerprint, graph_summary  # noqa: E402

ACME = ROOT / "fixtures" / "acme_loyalty.contract.yaml"
CASES = [
    {"id": "R", "name": "readiness repro",
     "request": "Check Shopify product readiness. When a product changes, read it and decide whether it is ready to "
                "publish (title, description, at least one image, price, SKU), then save the readiness result on the product.",
     "answers": ["Use Shopify Plus. Read the product with Shopify Admin GraphQL's product query and save the result using metafieldsSet."]},
    {"id": "1", "name": "named service", "request": "Use Shopify Plus to check product readiness.",
     "answers": ["Use Shopify Plus. Read the product with Shopify Admin GraphQL's product query and save the result using metafieldsSet."]},
    {"id": "2", "name": "delegated service",
     "request": "Update a search index when a product changes. Choose a service with a free tier.", "answers": []},
    {"id": "3", "name": "real ambiguity", "request": "Send a notification when an order is ready.",
     "answers": ["Email the warehouse team at warehouse@example.com."]},
    {"id": "4a", "name": "custom contract",
     "request": "When a Shopify order is paid, add loyalty points for the customer in Acme Loyalty.",
     "answers": [], "contracts": [ACME]},
    {"id": "4b", "name": "custom contract, missing endpoint",
     "request": "When a Shopify order is paid, add loyalty points for the customer in Acme Loyalty, then notify the customer about their new tier through Acme Loyalty.",
     "answers": [], "contracts": [ACME]},
    {"id": "5", "name": "weekly report (after search index)",
     "request": "Every Monday at 8am, email a weekly report of last week's Shopify orders to ops@example.com.",
     "answers": []},
]


def run_case(case: dict, cfg: Config) -> dict:
    stale = ROOT / "smoke-out" / "acceptance" / f"{case['id']}-{cfg.llm_backend}-{cfg.model.replace(':', '_')}.json"
    stale.unlink(missing_ok=True)  # never let an earlier run's file stand in for this one
    answers: list[tuple[str, str]] = []
    decisions: dict = {}
    turns = []
    queue = list(case.get("answers") or [])
    for _ in range(4):
        t0 = time.perf_counter()
        res = pl.generate_workflow(case["request"], config=cfg, clarification_answers=answers,
                                   decisions=decisions, extra_contracts=case.get("contracts"))
        ms = round((time.perf_counter() - t0) * 1000)
        turn = {
            "answers_sent": len(answers),
            "ok": res.ok,
            "compiler_path": res.compiler_path,
            "ms": ms,
            "model_calls": [c.model_dump() for c in res.model_calls],
            "intent": res.intent.model_dump() if res.intent else None,
            "decisions": {k: v.model_dump() for k, v in (res.state.decisions if res.state else {}).items()},
            "clarification": res.clarification.model_dump() if res.clarification else None,
            "errors": res.errors,
        }
        if res.workflow:
            s = graph_summary(res.workflow)
            turn["graph"] = {"fp": graph_fingerprint(res.workflow), "triggers": s["triggers"],
                             "types": s["type_counts"], "writes": s["write_nodes"],
                             "nodes": [n["name"] for n in res.workflow["nodes"]]}
            out = ROOT / "smoke-out" / "acceptance" / f"{case['id']}-{cfg.llm_backend}-{cfg.model.replace(':', '_')}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res.workflow, indent=2), encoding="utf-8")
            turn["output"] = str(out)
        turns.append(turn)
        decisions = turn["decisions"]
        if res.ok or not res.clarification or not queue:
            break
        answers.append((res.clarification.question, queue.pop(0)))
    return {"id": case["id"], "name": case["name"], "request": case["request"], "turns": turns}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="stub")
    ap.add_argument("--model", default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    base = Config.from_env()
    cfg = Config(ollama_host=base.ollama_host, model=args.model or base.model, llm_backend=args.backend,
                 data_dir=base.data_dir)
    picked = [c for c in CASES if not args.only or c["id"] in args.only.split(",")]
    report = []
    for case in picked:
        row = run_case(case, cfg)
        report.append(row)
        last = row["turns"][-1]
        calls = [t for turn in row["turns"] for t in turn["model_calls"]]
        print(f"[{row['id']}] {row['name']}: turns={len(row['turns'])} ok={last['ok']} "
              f"q={'|'.join((t['clarification'] or {}).get('question', '')[:90] for t in row['turns'] if t['clarification'])} "
              f"graph={(last.get('graph') or {}).get('fp')} calls={len(calls)} "
              f"gen_tokens={sum(c.get('generated_tokens') or 0 for c in calls)} ms={sum(t['ms'] for t in row['turns'])}",
              flush=True)
    out = ROOT / "smoke-out" / f"acceptance-{args.backend}-{cfg.model.replace(':', '_')}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
