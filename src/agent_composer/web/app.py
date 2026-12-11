from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from agent_composer.config import UI_MODELS, Config
from agent_composer.intent.schema import IntentSpec, Turn
from agent_composer.planning.pipeline import generate_workflow

STATIC_DIR = Path(__file__).resolve().parent / "static"


class GenerateRequest(BaseModel):
    request: str = Field(min_length=1)
    answers: list[Turn] = Field(default_factory=list)
    draft: IntentSpec | None = None
    request_id: str | None = None
    # Decisions resolved on earlier turns (e.g. Shopify Plus → shopify_plus); empty on a new request.
    decisions: dict[str, Any] = Field(default_factory=dict)
    # Optional user-supplied contract text: contract YAML/JSON or an OpenAPI JSON document.
    contract: str | None = None
    # Per-request model override (Ollama id or Hugging Face router id).
    model: str | None = None
    # detailed = ask when commerce is ambiguous; ai_decide = assume and export.
    generation_mode: str | None = None
    # Optional second AI pass note (recorded in trace; composer still validates statically).
    ai_review: bool = False


def _trace(body: GenerateRequest, cfg: Config, result: Any | None) -> dict[str, Any]:
    from agent_composer.render.fingerprint import graph_fingerprint, plan_fingerprint

    text = body.request.strip()
    return {
        "request_id": body.request_id or uuid.uuid4().hex[:12],
        "request_len": len(text),
        "request_sha": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "answers": len(body.answers),
        "backend": cfg.llm_backend,
        "model": cfg.model,
        "compiler_path": getattr(result, "compiler_path", None),
        "plan_fp": plan_fingerprint(getattr(result, "plan", None)),
        "graph_fp": graph_fingerprint(getattr(result, "workflow", None)) if result and result.ok else None,
        # Exactly what ran: model name, token counts, duration, response hash. No prompts or credentials.
        "model_calls": [c.model_dump() for c in getattr(result, "model_calls", None) or []],
        "contract_supplied": bool(body.contract),
        "generation_mode": cfg.generation_mode,
        "ai_review": cfg.ai_review,
        "ai_review_applied": bool(getattr(result, "ai_review_applied", False)),
        "ai_review_notes": list(getattr(result, "ai_review_notes", None) or []),
    }


def create_app() -> FastAPI:
    app = FastAPI(title="Agent Composer", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        cfg = Config.from_env()
        ollama_ok = False
        model_ok = False
        detail = None
        installed: list[str] = []
        try:
            import ollama

            client = ollama.Client(host=cfg.ollama_host)
            installed = [m.model for m in client.list().models]
            ollama_ok = True
            model_ok = cfg.model in installed
            if not model_ok:
                detail = f"Configured model '{cfg.model}' not found. Available: {', '.join(installed) or '(none)'}"
        except Exception as exc:
            detail = str(exc)
        choices = []
        for item in UI_MODELS:
            hid = item["id"]
            if hid.startswith("openai/"):
                choices.append({**item, "installed": bool(cfg.hf_token)})
            else:
                choices.append({**item, "installed": hid in installed})
        hf_ok = bool(cfg.hf_token) if cfg.llm_backend in {"hf", "huggingface"} or str(cfg.model).startswith("openai/") else False
        return {
            "ok": True,
            "llm_backend": cfg.llm_backend,
            "ollama_host": cfg.ollama_host,
            "model": cfg.model,
            "ollama_reachable": ollama_ok,
            "model_available": model_ok or cfg.llm_backend == "stub" or hf_ok,
            "detail": detail,
            "installed_models": installed,
            "model_choices": choices,
            "generation_mode": cfg.generation_mode,
            "ai_review": cfg.ai_review,
            "hf_configured": bool(cfg.hf_token),
        }

    @app.post("/api/generate")
    def generate(body: GenerateRequest) -> JSONResponse:
        cfg = Config.from_env()
        overrides: dict[str, Any] = {}
        if body.generation_mode in {"detailed", "ai_decide"}:
            overrides["generation_mode"] = body.generation_mode
        if body.ai_review:
            overrides["ai_review"] = True
        if body.model:
            model = body.model.strip()
            overrides["model"] = model
            if model.startswith("openai/") or model.startswith("huggingface"):
                overrides["llm_backend"] = "hf"
            else:
                overrides["llm_backend"] = "ollama"
        if overrides:
            cfg = replace(cfg, **overrides)
        answers = [a for a in body.answers if a.answer.strip()]
        result = None
        try:
            with _contract_files(body.contract) as (contracts, openapis):
                result = generate_workflow(
                    body.request.strip(),
                    config=cfg,
                    clarification_turns=answers,
                    draft=body.draft if answers else None,
                    decisions=body.decisions,
                    extra_contracts=contracts,
                    openapi_paths=openapis,
                    run_import_check=False,
                )
            response = _respond(result, cfg)
        except ContractError as exc:
            response = JSONResponse(status_code=400, content={
                "status": "error", "message": f"The supplied contract could not be read: {exc}",
                "errors": [str(exc)], "workflow": None})
        except Exception as exc:  # pragma: no cover
            response = _respond_exception(exc, cfg)
        payload = json.loads(response.body)
        payload["trace"] = _trace(body, cfg, result)
        payload["request_id"] = payload["trace"]["request_id"]
        state = getattr(result, "state", None)
        payload["state"] = {
            "decisions": {k: v.model_dump() for k, v in (state.decisions if state else {}).items()},
        }
        intent = getattr(result, "intent", None)
        payload["intent"] = intent.model_dump() if intent else None
        if payload.get("status") != "ok":
            payload["workflow"] = None
        return JSONResponse(status_code=response.status_code, content=payload)

    return app


class ContractError(ValueError):
    pass


@contextmanager
def _contract_files(text: str | None):
    """Write a pasted contract to a temp file so the shared loader can read it."""
    if not text or not text.strip():
        yield [], []
        return
    import yaml

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ContractError(f"not valid YAML/JSON ({exc.__class__.__name__})") from exc
    if not isinstance(data, dict):
        raise ContractError("expected a mapping with 'capabilities' (contract) or 'paths' (OpenAPI)")
    with tempfile.TemporaryDirectory(prefix="composer-contract-") as tmp:
        if "openapi" in data or "swagger" in data:
            path = Path(tmp) / "supplied.openapi.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            yield [], [path]
        else:
            if not isinstance(data.get("capabilities"), list):
                raise ContractError("contract needs a 'capabilities' list")
            path = Path(tmp) / "supplied.contract.yaml"
            path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            yield [path], []


def _respond_exception(exc: Exception, cfg: Config) -> JSONResponse:
    from agent_composer.schemas import ClarificationResult

    msg = str(exc)
    lower = msg.lower()
    # Always turn incomplete-plan / empty-clarification failures into an ask prompt.
    if any(
        s in lower
        for s in (
            "clarification requires question",
            "workflow_plan requires",
            "incomplete",
            "validation error",
        )
    ):
        clar = ClarificationResult(
            question=(
                "I could not finish a workflow plan from the model output. "
                "Which source event and destination APIs should this use?"
            ),
            missing_contract="incomplete_plan",
            reason=msg,
        )
        return JSONResponse(content=_clarification_payload(clar, [msg], cfg))
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": f"Unexpected generator failure: {exc}",
            "errors": [msg],
            "workflow": None,
        },
    )


def _respond(result: Any, cfg: Config) -> JSONResponse:
    if result.clarification and not result.ok:
        return JSONResponse(
            content=_clarification_payload(result.clarification, result.errors, cfg)
        )

    if not result.ok:
        message = _error_message(result.errors or [], cfg)
        model_down = _is_model_failure(result.errors or [])
        timed_out = model_down and "timed out" in " ".join(result.errors or []).lower()
        return JSONResponse(
            status_code=504 if timed_out else (503 if model_down else 400),
            content={
                "status": "error",
                "error_kind": "model_timeout" if timed_out else ("model_unavailable" if model_down else "generation_failed"),
                "message": message,
                "errors": result.errors or [],
                "workflow": None,
                "static_validation": result.static_validation,
                "model": cfg.model,
                "llm_backend": cfg.llm_backend,
            },
        )

    assert result.workflow is not None
    review_notes = list(getattr(result, "ai_review_notes", None) or [])
    review_applied = bool(getattr(result, "ai_review_applied", False))
    message = "Workflow generated and validated."
    if cfg.ai_review:
        message = (
            "Workflow generated, validated, and revised after AI review."
            if review_applied
            else "Workflow generated and validated (AI review ran)."
        )
    return JSONResponse(
        content={
            "status": "ok",
            "message": message,
            "workflow": result.workflow,
            "filename": result.suggested_filename or "workflow.json",
            "static_validation": result.static_validation,
            "active": result.workflow.get("active", False),
            "model": cfg.model,
            "llm_backend": cfg.llm_backend,
            "ai_review_applied": review_applied,
            "ai_review_notes": review_notes,
        }
    )


def _clarification_payload(
    clarification: Any,
    errors: list[str] | None,
    cfg: Config,
) -> dict[str, Any]:
    question = (getattr(clarification, "question", None) or "").strip()
    if not question:
        question = (
            getattr(clarification, "reason", None)
            or "Which verified platforms or operations should this automation use?"
        )
    return {
        "status": "clarification",
        "message": getattr(clarification, "reason", None) or "Clarification needed",
        "question": question,
        "affects": getattr(clarification, "reason", None) or "",
        "missing_contract": getattr(clarification, "missing_contract", None),
        "revision": getattr(clarification, "revision", 1),
        "target_role": getattr(clarification, "target_role", "") or "",
        "field": getattr(clarification, "field", "") or "",
        "answer_applied": getattr(clarification, "answer_applied", None) or [],
        "answer_rejected": getattr(clarification, "answer_rejected", None) or [],
        "errors": errors or [],
        "workflow": None,
        "model": cfg.model,
        "llm_backend": cfg.llm_backend,
    }


def _is_model_failure(errors: list[str]) -> bool:
    lower = " ".join(errors).lower()
    return any(k in lower for k in ("ollama", "unusable response", "truncated", "model '"))


def _error_message(errors: list[str], cfg: Config) -> str:
    joined = " ".join(errors)
    lower = joined.lower()
    if "ollama" in lower and ("timed out" in lower or "timeout" in lower):
        return f"The Ollama request for '{cfg.model}' timed out. Try again or select another installed model."
    if "unusable response" in lower:
        return f"The planner model '{cfg.model}' returned output that could not be used. Nothing was generated. {joined}"
    if "ollama" in lower or "unavailable" in lower:
        return (
            f"Ollama is unavailable or model '{cfg.model}' is missing at {cfg.ollama_host}. "
            f"Nothing was generated. Start Ollama / run: ollama pull {cfg.model}. Details: {joined}"
        )
    if "validation" in lower or result_looks_like_validation(errors):
        return "Generated workflow failed validation. " + joined
    return joined or "Generation failed."


def result_looks_like_validation(errors: list[str]) -> bool:
    keys = ("typeversion", "duplicate", "missing", "expression", "credential", "active")
    blob = " ".join(errors).lower()
    return any(k in blob for k in keys)


app = create_app()
