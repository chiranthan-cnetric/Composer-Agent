from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from agent_composer.config import Config
from agent_composer.intent.analyzer import HeuristicAnalyzer, OllamaAnalyzer
from agent_composer.intent.engine import decisions_from
from agent_composer.intent.engine import run as run_engine
from agent_composer.intent.local_actions import requests_webhook_response
from agent_composer.intent.schema import ConversationState, IntentSpec, ModelCall, Turn
from agent_composer.planning.intent import select_recipe
from agent_composer.planning.requirements import check_requirements
from agent_composer.planning.validate_plan import validate_plan
from agent_composer.registry.loader import Registry, load_registry
from agent_composer.render.workflow import render_workflow
from agent_composer.schemas import ClarificationResult, WorkflowPlan
from agent_composer.validate.workflow_json import validate_workflow_json


def is_webhook_response_gap(gap: str) -> bool:
    return "webhook response" in gap or "use response nodes" in gap


def _is_local_webhook_request(request: str) -> bool:
    low = (request or "").lower()
    # Recognised Medusa webhook previews are local-compiler hybrids (not live-model recipes).
    from agent_composer.intent.analyzer import _medusa_webhook_hybrid

    if _medusa_webhook_hybrid(low):
        return True
    if "webhook" not in low and not re.search(r"\bauthenticated\s+post\b", low):
        return False
    if any(x in low for x in ("medusa", "fetch the product", "publish-request", "fluent commerce")):
        return False
    return any(
        x in low
        for x in (
            "receives",
            "incoming",
            "redemption",
            "discount",
            "sku",
            "gift",
            "batch",
            "quantity",
            "eventtype",
            "event type",
            "orderref",
            "order id",
            "orderid",
            "requestedview",
            "unitpricecents",
            "availablequantity",
            "previousquantity",
            "promotioncode",
            "serialnumber",
            "clearance",
            "refund",
            "restock",
            "duplicate",
            "fulfill",
            "support events",
            "wholesale",
            "buyeremail",
            "companyname",
            "requestid",
            "sends",
            "giftmessage",
            "orderref",
            "order_check",
            "stock_check",
            "return_check",
            "paymentconfirmed",
            "totalcents",
            "reorderpoint",
            "dayssincedelivery",
            "finalsale",
            "checkoutid",
            "cartid",
            "paymentstatus",
            "medusaproductid",
            "catalogproductid",
        )
    )


def _local_webhook_recovery_enabled() -> bool:
    # Default on for export resilience; demos that require a pure Ollama plan set this to 0.
    return os.environ.get("AGENT_COMPOSER_LOCAL_WEBHOOK_RECOVERY", "1").lower() not in {
        "0", "false", "off",
    }


def _recover_local_webhook_plan(
    *,
    state: ConversationState,
    registry: Registry,
    cfg: Config,
    generation_mode: str,
):
    """Rebuild a local webhook plan with the deterministic analyzer."""
    fresh = ConversationState(
        original_request=state.original_request,
        revision=state.revision,
        turns=list(state.turns),
    )
    return run_engine(
        fresh,
        registry,
        HeuristicAnalyzer(generation_mode=generation_mode),
        installed_packages=set(cfg.installed_n8n_packages)
        if cfg.installed_n8n_packages is not None
        else None,
        generation_mode=generation_mode,
    )


@dataclass
class ComposeResult:
    ok: bool
    output_path: Path | None = None
    workflow: dict | None = None
    plan: WorkflowPlan | None = None
    clarification: ClarificationResult | None = None
    errors: list[str] | None = None
    static_validation: str = "not_run"
    import_check: str = "skipped"
    suggested_filename: str | None = None
    compiler_path: str = "none"
    effective_request: str = ""
    model_calls: list[ModelCall] = field(default_factory=list)
    intent: IntentSpec | None = None
    state: ConversationState | None = None
    ai_review_notes: list[str] = field(default_factory=list)
    ai_review_applied: bool = False


def build_effective_request(
    request: str,
    clarification_answers: list[tuple[str, str]] | None = None,
) -> str:
    """Preserve the original request and prior clarification Q/A turns."""
    parts = [request.strip()]
    for question, answer in clarification_answers or []:
        q = (question or "").strip()
        a = (answer or "").strip()
        if not a:
            continue
        if q:
            parts.append(f"Clarification ({q}): {a}")
        else:
            parts.append(f"Clarification answer: {a}")
    return "\n".join(parts)


def _incomplete(reason: str) -> ClarificationResult:
    return ClarificationResult(
        question=(
            "The model returned an incomplete workflow plan. "
            "Which source event and destination operations should this automation use?"
        ),
        missing_contract="incomplete_plan",
        reason=reason,
    )


def _plan_problems(request: str, plan: WorkflowPlan, registry: Registry) -> tuple[list[str], list[str]]:
    return validate_plan(plan, registry), check_requirements(request, plan, registry)


def generate_workflow(
    request: str,
    *,
    config: Config | None = None,
    extra_contracts: list[Path] | None = None,
    openapi_paths: list[Path] | None = None,
    clarification_answers: list[tuple[str, str]] | None = None,
    clarification_turns: list[Turn] | None = None,
    draft: IntentSpec | None = None,
    interactive_answer: str | None = None,
    ask: Callable[[str], str] | None = None,
    run_import_check: bool = False,
    decisions: dict | None = None,
) -> ComposeResult:
    """Shared generation path for CLI and web UI (in-memory; no file write)."""
    cfg = config or Config.from_env()
    turns = (
        [turn.model_copy(deep=True) for turn in clarification_turns]
        if clarification_turns is not None
        else [Turn(question=q, answer=a) for q, a in clarification_answers or []]
    )
    answers = [(turn.question, turn.answer) for turn in turns]
    effective = build_effective_request(request, answers)
    calls: list[ModelCall] = []
    intent: IntentSpec | None = None
    state: ConversationState | None = None

    def user_instructions() -> str:
        return "\n".join([request.strip(), *(answer for _, answer in answers)])

    def fail(**kw) -> ComposeResult:
        kw.setdefault("model_calls", calls)
        kw.setdefault("intent", intent)
        kw.setdefault("state", state)
        return ComposeResult(ok=False, effective_request=effective, **kw)

    try:
        registry = load_registry(
            cfg.data_dir,
            extra_contract_paths=extra_contracts,
            openapi_paths=openapi_paths,
        )
        analyzer = _make_analyzer(cfg)

        def recipe_for(text: str):
            if not cfg.use_recipes:
                return None
            selected = select_recipe(text, registry)
            if selected and isinstance(selected[1], WorkflowPlan):
                if requests_webhook_response(text) and any(
                    is_webhook_response_gap(gap)
                    for gap in check_requirements(text, selected[1], registry)
                ):
                    return None
            return selected

        def answer_and_follow(question: str) -> str | None:
            if ask is None:
                return None
            answer = interactive_answer if interactive_answer is not None else ask(question)
            if not (answer or "").strip():
                return None  # no answer: stop and surface the question instead of guessing
            answers.append((question, answer))
            return build_effective_request(request, answers)

        plan: WorkflowPlan | None = None
        compiler_path = "none"

        selected = recipe_for(user_instructions()) if draft is None else None
        if selected and isinstance(selected[1], ClarificationResult):
            # ai_decide never asks follow-ups — skip clarifying recipes and use the intent path.
            if cfg.generation_mode == "ai_decide":
                selected = None
            else:
                follow = answer_and_follow(selected[1].question)
                if follow is None:
                    return fail(clarification=selected[1], errors=[selected[1].question], compiler_path=f"recipe:{selected[0]}")
                effective = follow
                selected = recipe_for(user_instructions())
                if selected and isinstance(selected[1], ClarificationResult):
                    return fail(clarification=selected[1], errors=[selected[1].question], compiler_path=f"recipe:{selected[0]}")

        if selected:
            assert isinstance(selected[1], WorkflowPlan)
            plan = selected[1]
            compiler_path = f"recipe:{selected[0]}"
        else:
            compiler_path = f"intent:{analyzer.name}"
            state = ConversationState(
                original_request=request.strip(),
                turns=turns,
                decisions=decisions_from(decisions),
                asked=[q for q, _ in answers if q],
                revision=len(turns) + 1,
            )
            # Stub-only shortcut: skip the live model for recognised local webhook profiles.
            # With Ollama/HF the analyzer must run first (recovery below can still repair).
            if draft is None and analyzer.name == "stub" and _is_local_webhook_request(request):
                local = _recover_local_webhook_plan(
                    state=state,
                    registry=registry,
                    cfg=cfg,
                    generation_mode=cfg.generation_mode,
                )
                calls.extend(local.calls)
                if local.clarification and not local.plan:
                    return fail(
                        clarification=local.clarification,
                        errors=[local.clarification.question],
                        compiler_path="intent:local-first",
                        model_calls=calls,
                        intent=local.intent,
                        state=state,
                    )
                if local.plan is not None:
                    structural0, missing0 = _plan_problems(user_instructions(), local.plan, registry)
                    if not structural0 and not any(is_webhook_response_gap(g) for g in missing0):
                        plan = local.plan
                        intent = local.intent
                        compiler_path = "intent:local-first"
            # Older CLI clients send question/answer pairs without a target.
            for t in state.turns:
                if t.field or t.missing or t.target_role:
                    continue
                low_q = (t.question or "").lower()
                if "no verified operation" in low_q or "supported operations" in low_q:
                    t.missing = "operation"
                    t.field = "operation"
                elif "channel" in low_q or "destination" in low_q or "where should" in low_q:
                    t.missing = "destination"
                    t.field = "destination"
                    t.target_role = "action:notify"
                elif "contract" in low_q:
                    t.missing = "contract"
                    t.field = "contract"
            for _turn in range(4):
                if plan is not None:
                    break
                try:
                    engine = run_engine(
                        state,
                        registry,
                        analyzer,
                        draft=draft,
                        installed_packages=set(cfg.installed_n8n_packages)
                        if cfg.installed_n8n_packages is not None
                        else None,
                        generation_mode=cfg.generation_mode,
                    )
                except ValueError as exc:
                    calls.extend(getattr(analyzer, "calls", []) or ([analyzer.last_call] if getattr(analyzer, "last_call", None) else []))
                    # Invalid JSON means there is no live plan to keep — salvage recognised
                    # local webhook profiles (gift/restock/refund) so export still works.
                    if analyzer.name != "stub" and _is_local_webhook_request(request):
                        recovery = _recover_local_webhook_plan(
                            state=state,
                            registry=registry,
                            cfg=cfg,
                            generation_mode=cfg.generation_mode,
                        )
                        calls.extend(recovery.calls)
                        if recovery.plan is not None:
                            plan = recovery.plan
                            intent = recovery.intent
                            compiler_path = f"{compiler_path}+json-local-recovery"
                            break
                    return fail(errors=[f"Planner model returned an unusable response: {exc}"],
                                static_validation="error", compiler_path=compiler_path,
                                model_calls=calls, state=state)
                calls.extend(engine.calls)
                intent = engine.intent
                if engine.plan is not None:
                    plan = engine.plan
                    break
                clar = engine.clarification
                if (
                    clar
                    and cfg.generation_mode == "ai_decide"
                    and not str(clar.missing_contract or "").startswith("contract:")
                ):
                    # No follow-up UI in Let-AI-decide — surface a final error, not a question.
                    return fail(
                        clarification=None,
                        errors=engine.gaps or [clar.question] or ["Could not build a final workflow from this prompt."],
                        compiler_path=compiler_path,
                        model_calls=calls,
                        intent=intent,
                        state=state,
                    )
                follow = answer_and_follow(clar.question) if clar else None
                if follow is None:
                    return fail(clarification=clar, errors=[clar.question] if clar else engine.gaps,
                                compiler_path=compiler_path, model_calls=calls, intent=intent, state=state)
                effective = follow
                state.turns.append(Turn(
                    question=clar.question,
                    answer=answers[-1][1],
                    missing=clar.missing_contract or "",
                    revision=getattr(clar, "revision", state.revision) or state.revision,
                    target_role=getattr(clar, "target_role", "") or state.pending_role,
                    field=getattr(clar, "field", "") or state.pending_field,
                ))
                state.asked.append(clar.question)
                state.revision += 1
                draft = engine.intent
                state.pending_role = getattr(clar, "target_role", "") or ""
                state.pending_field = getattr(clar, "field", "") or ""
            if plan is None:
                return fail(errors=["Clarification limit reached without a complete plan"],
                            compiler_path=compiler_path, model_calls=calls, intent=intent, state=state)

        structural, missing = _plan_problems(user_instructions(), plan, registry)
        if (
            (structural or missing)
            and state is not None
            and analyzer.name != "stub"
            and _is_local_webhook_request(request)
            and _local_webhook_recovery_enabled()
        ):
            # Live models often emit unreachable IF/Slack/respond graphs or drop response
            # nodes. Prefer a deterministic local rebuild over failing the export.
            recovery = _recover_local_webhook_plan(
                state=state,
                registry=registry,
                cfg=cfg,
                generation_mode=cfg.generation_mode,
            )
            calls.extend(recovery.calls)
            if recovery.clarification and not recovery.plan:
                if cfg.generation_mode == "ai_decide" and not str(
                    getattr(recovery.clarification, "missing_contract", "") or ""
                ).startswith("contract:"):
                    pass
                else:
                    return fail(
                        clarification=recovery.clarification,
                        errors=[recovery.clarification.question],
                        compiler_path=f"{compiler_path}+local-recovery",
                    )
            if recovery.plan is not None:
                plan = recovery.plan
                intent = recovery.intent or intent
                compiler_path = f"{compiler_path}+local-recovery"
                structural, missing = _plan_problems(user_instructions(), plan, registry)
        if structural:
            return fail(plan=plan, errors=structural, compiler_path=compiler_path)
        if missing:
            response_gaps = [gap for gap in missing if is_webhook_response_gap(gap)]
            if response_gaps and state is not None and analyzer.name != "stub":
                retry = run_engine(
                    state, registry, analyzer, max_model_retries=0,
                    feedback=[
                        *response_gaps,
                        "The caller's response uses the built-in n8n Webhook and Respond to Webhook nodes. "
                        "Return the revised intent, preserving the original branches and required response bodies.",
                    ],
                    installed_packages=set(cfg.installed_n8n_packages)
                    if cfg.installed_n8n_packages is not None else None,
                    generation_mode=cfg.generation_mode,
                )
                calls.extend(retry.calls)
                if retry.plan is not None:
                    plan, intent = retry.plan, retry.intent or intent
                    structural, missing = _plan_problems(user_instructions(), plan, registry)
                if (
                    (structural or any(is_webhook_response_gap(gap) for gap in missing))
                    and _is_local_webhook_request(request)
                    and _local_webhook_recovery_enabled()
                ):
                    recovery = _recover_local_webhook_plan(
                        state=state,
                        registry=registry,
                        cfg=cfg,
                        generation_mode=cfg.generation_mode,
                    )
                    calls.extend(recovery.calls)
                    if recovery.plan is not None:
                        plan = recovery.plan
                        intent = recovery.intent or intent
                        compiler_path = f"{compiler_path}+response-local-recovery"
                        structural, missing = _plan_problems(user_instructions(), plan, registry)
            if structural or any(is_webhook_response_gap(gap) for gap in missing):
                return fail(
                    plan=plan, errors=structural or [
                        "Composer could not build the requested webhook response paths. "
                        "Webhook replies use built-in n8n nodes. Incomplete: " + "; ".join(missing)
                    ], compiler_path=compiler_path, static_validation="fail",
                )
        if missing:
            # Live models sometimes drop local classify/threshold on webhook-payload workflows.
            # Recover with the deterministic local analyzer when the request is clearly local-first.
            if (
                _is_local_webhook_request(request)
                and state is not None
                and analyzer.name != "stub"
                and _local_webhook_recovery_enabled()
            ):
                recovery = _recover_local_webhook_plan(
                    state=state,
                    registry=registry,
                    cfg=cfg,
                    generation_mode=cfg.generation_mode,
                )
                calls.extend(recovery.calls)
                if recovery.clarification and not recovery.plan:
                    intent = recovery.intent
                    if cfg.generation_mode == "ai_decide" and not str(
                        getattr(recovery.clarification, "missing_contract", "") or ""
                    ).startswith("contract:"):
                        return fail(
                            clarification=None,
                            errors=[recovery.clarification.question],
                            compiler_path=f"{compiler_path}+local-recovery",
                        )
                    return fail(
                        clarification=recovery.clarification,
                        errors=[recovery.clarification.question],
                        compiler_path=f"{compiler_path}+local-recovery",
                    )
                if recovery.plan is not None:
                    plan = recovery.plan
                    intent = recovery.intent or intent
                    compiler_path = f"{compiler_path}+local-recovery"
                    structural, missing = _plan_problems(user_instructions(), plan, registry)
            if missing:
                # ai_decide: soft-fail optional coverage (threshold / extra branches) so layman
                # prompts still export a usable graph; only hard-fail clearly required gaps.
                if cfg.generation_mode == "ai_decide":
                    optional_prefixes = (
                        "threshold branch",
                        "visible branch",
                        "lane needs",
                        "unknown-stream",
                        "missing SKU mapping",
                        "stream switch",
                        "requested slack",
                        "requested email",
                    )
                    hard_missing = [
                        gap for gap in missing
                        if not any(gap.lower().startswith(p) or p in gap.lower() for p in optional_prefixes)
                    ]
                    if not hard_missing:
                        # Optional gaps only — continue to render with the plan we have.
                        missing = []
                    else:
                        return fail(
                            plan=plan,
                            clarification=None,
                            errors=[
                                "Could not cover every part of this request from verified contracts. Missing: "
                                + "; ".join(hard_missing)
                            ],
                            compiler_path=compiler_path,
                        )
                if missing:
                    return fail(
                        plan=plan,
                        clarification=ClarificationResult(
                            question=(
                                "I can't build every part of this request from verified contracts yet. Missing: "
                                + "; ".join(missing)
                                + ". Add the contracts or narrow the request?"
                            ),
                            missing_contract="unsupported_capability",
                            reason="Plan does not cover: " + "; ".join(missing),
                            revision=state.revision if state else 1,
                        ),
                        errors=missing,
                        compiler_path=compiler_path,
                    )

        workflow = render_workflow(plan, registry)
        static_errors = validate_workflow_json(workflow, registry)
        if static_errors:
            return fail(
                plan=plan,
                workflow=None,  # never expose invalid JSON as downloadable workflow
                errors=static_errors,
                static_validation="fail",
                compiler_path=compiler_path,
            )

        review_notes: list[str] = []
        review_applied = False
        if (
            cfg.ai_review
            and state is not None
            and analyzer.name != "stub"
            and intent is not None
        ):
            feedback = _review_feedback(effective or request, plan, workflow)
            if feedback:
                review_notes = list(feedback)
                retry = run_engine(
                    state,
                    registry,
                    analyzer,
                    draft=intent,
                    max_model_retries=0,
                    feedback=[
                        *feedback,
                        "Revise the intent so the compiled workflow matches the user request. "
                        "Do not invent Slack, email, or SaaS steps the user did not ask for. "
                        "Prefer result_type=intent.",
                    ],
                    installed_packages=set(cfg.installed_n8n_packages)
                    if cfg.installed_n8n_packages is not None
                    else None,
                    generation_mode=cfg.generation_mode,
                )
                calls.extend(retry.calls)
                if retry.plan is not None:
                    candidate = render_workflow(retry.plan, registry)
                    cand_errors = validate_workflow_json(candidate, registry)
                    if not cand_errors:
                        plan = retry.plan
                        intent = retry.intent or intent
                        workflow = candidate
                        review_applied = True
                        compiler_path = f"{compiler_path}+ai-review"
                    else:
                        review_notes.append(
                            "AI review proposed changes that failed static validation; kept the first valid export."
                        )
                elif retry.clarification:
                    review_notes.append(
                        "AI review wanted clarification instead of a fix; kept the first valid export."
                    )

        import_status = "skipped"
        if run_import_check:
            from agent_composer.import_check import maybe_import_check

            import_status = maybe_import_check(workflow, cfg.n8n_base_url)

        return ComposeResult(
            ok=True,
            workflow=workflow,
            plan=plan,
            static_validation="pass",
            import_check=import_status,
            suggested_filename=_suggested_filename(plan.name),
            compiler_path=compiler_path,
            effective_request=effective,
            model_calls=calls,
            intent=intent,
            state=state,
            ai_review_notes=review_notes,
            ai_review_applied=review_applied,
        )
    except Exception as exc:
        # Never surface raw generator exceptions to the UI as opaque 500s.
        msg = str(exc)
        lower = msg.lower()
        if any(
            s in lower
            for s in (
                "clarification requires question",
                "workflow_plan requires",
                "incomplete",
                "validation error",
            )
        ):
            return fail(clarification=_incomplete(msg), errors=[msg], static_validation="error")
        if isinstance(exc, RuntimeError):
            return fail(errors=[msg], static_validation="error")
        # A generator bug is an error to report, never a generic "pick a platform" question.
        return fail(errors=[f"Generator error ({type(exc).__name__}): {msg}"], static_validation="error")


def compose_workflow(
    request: str,
    out_path: Path,
    *,
    config: Config | None = None,
    extra_contracts: list[Path] | None = None,
    openapi_paths: list[Path] | None = None,
    interactive_answer: str | None = None,
    ask: Callable[[str], str] | None = None,
    run_import_check: bool = True,
    clarification_answers: list[tuple[str, str]] | None = None,
    decisions: dict | None = None,
) -> ComposeResult:
    """CLI-facing helper: generate then atomically write validated workflow JSON."""
    result = generate_workflow(
        request,
        config=config,
        extra_contracts=extra_contracts,
        openapi_paths=openapi_paths,
        clarification_answers=clarification_answers,
        interactive_answer=interactive_answer,
        ask=ask,
        run_import_check=run_import_check,
        decisions=decisions,
    )
    if not result.ok or not result.workflow:
        return result

    out_path = out_path.resolve()
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result.workflow, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    result.output_path = out_path
    return result


def _suggested_filename(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "workflow"
    return f"{slug}.json"


def _review_feedback(request: str, plan: WorkflowPlan, workflow: dict) -> list[str]:
    """Heuristic pre-check before spending a second model call on AI review."""
    notes: list[str] = []
    low = (request or "").lower()
    node_names = [str(n.get("name", "")) for n in (workflow.get("nodes") or [])]
    joined = " | ".join(node_names).lower()
    wants_notify = any(w in low for w in ("slack", "email", "notify", "alert", "teams", "discord"))
    if not wants_notify and any(x in joined for x in ("slack", "send email", "gmail", "microsoft teams")):
        notes.append(
            "Review: the workflow includes a notification/Slack/email step the user did not request. Remove it."
        )
    if "custom rest" in joined and "custom rest" not in low and "http request" not in low and "api" not in low:
        # Soft signal only when request looks purely local/webhook.
        if "webhook" in low and any(x in low for x in ("respond", "reply", "discount", "threshold", "classify")):
            notes.append(
                "Review: Custom REST appears in a webhook/local classify flow. Prefer local extract/validate/respond."
            )
    if not notes:
        # Always give the model a concrete checklist so the optional pass is useful.
        steps = ", ".join(n.name for n in plan.steps) if plan.steps else "(none)"
        notes.append(
            f"Review the compiled steps [{steps}] against the original request. "
            "Keep only requested integrations; preserve webhook respond paths; fix missing or extra steps."
        )
    return notes


def _make_analyzer(cfg: Config):
    if cfg.llm_backend == "stub":
        return HeuristicAnalyzer()
    if cfg.llm_backend in {"hf", "huggingface"} or str(cfg.model).startswith("openai/gpt-oss"):
        from agent_composer.intent.hf_analyzer import HuggingFaceAnalyzer

        return HuggingFaceAnalyzer(
            model=cfg.model if str(cfg.model).startswith("openai/") else "openai/gpt-oss-120b:cerebras",
            api_key=cfg.hf_token,
            base_url=cfg.hf_base_url,
            generation_mode=cfg.generation_mode,
        )
    return OllamaAnalyzer(
        host=cfg.ollama_host,
        model=cfg.model,
        generation_mode=cfg.generation_mode,
    )
