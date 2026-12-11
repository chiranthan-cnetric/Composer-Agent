"""Conversation loop: analyze → resolve/compile → (one model retry with exact gaps) → plan or one question."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from agent_composer.intent.ai_decide import (
    drop_actions_for_roles,
    force_webhook_trigger,
    prepare_intent as prepare_ai_decide,
)
from agent_composer.intent.analyzer import EMAIL_RE, SLACK_RE, delegates_choice
from agent_composer.intent.compile import compile_intent
from agent_composer.intent.followup import action_role, assign_action_ids
from agent_composer.intent.local_actions import requests_local_error, requests_webhook_response
from agent_composer.intent.resolve import Missing, canonical_verb, find_integration
from agent_composer.intent.schema import ConversationState, Decision, IntentSpec, ModelCall, PlannerClarification
from agent_composer.registry.loader import Registry
from agent_composer.schemas import ClarificationResult, WorkflowPlan


def _canonical_verb_safe(action) -> str:
    try:
        return canonical_verb(action.verb)
    except Exception:
        return (action.verb or "").lower()


def _find_integration_safe(registry: Registry, action) -> str | None:
    try:
        return find_integration(registry, action.service.name or "") if action.service.name else None
    except Exception:
        return None

PLATFORM_WORDS = ("platform", "which service", "what service", "which tool", "which provider", "which system")
# Ask about the most specific gap first: a missing endpoint on a resolved service beats a vague one.
GAP_PRIORITY = {
    "missing_package": 0,
    "no_operation": 1,
    "needs_destination": 2,
    "local_rule": 2,
    "unknown_service": 3,
    "no_trigger": 4,
    "undecided_service": 5,
}


@dataclass
class EngineResult:
    plan: WorkflowPlan | None = None
    clarification: ClarificationResult | None = None
    intent: IntentSpec | None = None
    state: ConversationState | None = None
    calls: list[ModelCall] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)


def question_for(m: Missing, state: ConversationState) -> ClarificationResult:
    applied = state.turns[-1].applied if state.turns else []
    base_kw = {
        "revision": state.revision,
        "target_role": m.role or "",
        "answer_applied": list(applied),
    }
    if m.kind == "unknown_service":
        q = (f"{m.service} isn't in the verified registry, so I can't confirm its endpoints or auth. "
             f"Can you provide its API contract (OpenAPI JSON or contract YAML) for this step?")
        return ClarificationResult(
            question=q, missing_contract=f"contract:{m.service}", reason=m.detail,
            field="contract", **base_kw,
        )
    if m.kind == "missing_package":
        return ClarificationResult(
            question=m.detail,
            missing_contract=f"package:{m.role}",
            reason=m.hint or m.detail,
            field="package",
            **base_kw,
        )
    if m.kind == "no_operation":
        if m.hint and m.hint.lower().startswith("supported"):
            delimiter = " " if m.detail.endswith((".", "?", "!")) else ". "
            q = f"{m.detail}{delimiter}{m.hint}"
        else:
            q = (
                f"{m.detail}. Please supply a verified operation id (e.g. slack.post_message) "
                f"or method/path that matches a contract — or tell me to use a different operation."
                + (f" {m.hint}" if m.hint else "")
            )
        return ClarificationResult(
            question=q, missing_contract=f"operation:{m.role}", reason=m.detail,
            field="operation", **base_kw,
        )
    if m.kind == "local_rule":
        return ClarificationResult(
            question=f"{m.detail}. {m.hint}",
            missing_contract=f"rule:{m.role}", reason=m.detail, field="rule", **base_kw,
        )
    if m.kind == "no_trigger":
        return ClarificationResult(
            question=f"{m.detail}. Should a generic authenticated webhook start the workflow instead, or can you supply the event contract?",
            missing_contract="trigger", reason=m.detail, field="trigger", **base_kw)
    if m.kind == "needs_destination":
        return ClarificationResult(
            question=f"Which {m.detail.removeprefix('which ')}?",
            missing_contract=f"destination:{m.role}" if m.role else "destination",
            reason="the notification node needs a recipient",
            field="destination",
            **base_kw,
        )
    return ClarificationResult(
        question=f"Which service should handle this step: {m.detail.removeprefix('no service chosen for ')}? "
                 "You can also say 'choose one for me'.",
        missing_contract=f"service:{m.role}", reason=m.detail, field="service", **base_kw)


def _is_platform_question(q: str) -> bool:
    low = q.lower()
    return any(w in low for w in PLATFORM_WORDS)


def _requested_operation_question(state: ConversationState, intent: IntentSpec, registry: Registry) -> ClarificationResult | None:
    if state.turns or not re.search(
        r"\bask me (?:which|what)\b[^.\n]{0,80}\b(?:action|operation)\s+to use",
        state.original_request,
        re.I,
    ):
        return None
    named = [
        (action_role(action, i), action)
        for i, action in enumerate(intent.actions)
        if canonical_verb(action.verb) == "notify" and action.service.name
    ]
    if len(named) != 1:
        return None
    role, action = named[0]
    service = find_integration(registry, action.service.name)
    if not service:
        return None
    operations = ", ".join(cap.id for cap in registry.capabilities.values() if cap.integration == service and not cap.event)
    return question_for(
        Missing(role, "no_operation", action.service.name,
                f"Which {action.service.name} operation should handle {action.object or 'the notification'}?",
                f"Supported operations: {operations}"),
        state,
    )


def run(
    state: ConversationState,
    registry: Registry,
    analyzer,
    *,
    max_model_retries: int = 1,
    installed_packages: set[str] | None = None,
    draft: IntentSpec | None = None,
    feedback: list[str] | None = None,
    generation_mode: str = "ai_decide",
) -> EngineResult:
    out = EngineResult(state=state)
    text = "\n".join([state.original_request, *[t.answer for t in state.turns]])
    if draft is not None and state.turns:
        compiled = compile_intent(draft, registry, state, installed_packages=installed_packages)
        if state.turns[-1].applied:
            out.intent = draft
            state.decisions = compiled.decisions
            if compiled.plan is not None:
                out.plan = compiled.plan
                return out
            missing = min(compiled.missing, key=lambda item: GAP_PRIORITY.get(item.kind, 9))
            if missing.kind == "unsupported_branch":
                out.gaps = [f"{missing.detail}. {missing.hint}"]
                return out
            out.clarification = question_for(missing, state)
            out.clarification.answer_rejected = compiled.answer_rejected
            return out
    for attempt in range(max_model_retries + 1):
        try:
            result = analyzer.analyze(state, registry, feedback=feedback)
        except Exception as exc:
            # ai_decide: never leave the user with a bare timeout — fall back to heuristics.
            # Ollama/httpx may raise ReadTimeout / TimeoutException / RuntimeError wrappers.
            timed_out = any(
                s in f"{type(exc).__name__} {exc}".lower()
                for s in ("timed out", "timeout", "time-out", "readtimeout", "timeoutexception")
            )
            allow_stub = os.environ.get("AGENT_COMPOSER_STUB_ON_TIMEOUT", "1").lower() not in {
                "0", "false", "off",
            }
            if generation_mode == "ai_decide" and timed_out and allow_stub:
                from agent_composer.intent.analyzer import HeuristicAnalyzer

                fallback = HeuristicAnalyzer(generation_mode="ai_decide")
                result = fallback.analyze(state, registry, feedback=feedback)
                if fallback.last_call:
                    fallback.last_call.analyzer = "stub-after-timeout"
                    out.calls.append(fallback.last_call)
                if isinstance(result, PlannerClarification):
                    out.gaps = [f"Planner timed out ({exc}). Could not recover a workflow."]
                    return out
            else:
                raise
        if getattr(analyzer, "last_call", None):
            out.calls.append(analyzer.last_call)
        if isinstance(result, PlannerClarification):
            delegated = delegates_choice(text)
            repeated = any(result.question.strip().lower() == q.strip().lower() for q in state.asked)
            platform_q = delegated and _is_platform_question(result.question)
            qlow = result.question.lower()
            if requests_webhook_response(text) and re.search(
                r"\b(?:webhook response|respond to (?:the )?webhook|response to the (?:webhook )?caller)\b",
                qlow,
            ) and re.search(r"\b(?:contract|operation|service|platform|endpoint)\b", qlow):
                if attempt < max_model_retries:
                    feedback = ["Use a local respond action for the built-in n8n webhook reply. "
                                "No external service or contract is needed for that action."]
                    continue
                out.gaps = ["Composer could not plan the built-in webhook response."]
                return out
            if requests_local_error(text) and re.search(
                r"\b(?:email|slack|recipient|notification|channel|destination)\b", qlow
            ):
                if attempt < max_model_retries:
                    feedback = [
                        "The user asked to show an execution error. Represent it as a local failure branch "
                        "and continue composing the requested external actions."
                    ]
                    continue
                out.gaps = ["The planner did not produce a usable local error branch."]
                return out
            # Never ask the user to pick a Custom REST operation for reading the webhook body.
            bogus_rest = (
                "custom rest" in qlow
                and ("webhook body" in qlow or "read webhook" in qlow or "incoming webhook" in text.lower())
            ) or (
                "validate the incoming webhook" in qlow and "external api" in qlow
            ) or (
                "authenticated webhook" in qlow
                and ("which service" in qlow or "which external" in qlow or "receive the authenticated" in qlow)
            )
            # Let-AI-decide: never surface a follow-up — force an intent.
            # Exception: user explicitly asked us to request a missing private API contract.
            contract_ask = bool(
                re.search(
                    r"\bask me\b|\bhaven'?t (?:provided|supplied)\b|\bapi documentation\b|"
                    r"\bwithout guessing\b|\bmissing (?:api )?contract\b",
                    text,
                    re.I,
                )
            ) or (isinstance(result, PlannerClarification) and str(getattr(result, "missing", "") or "").startswith("contract:"))
            if generation_mode == "ai_decide" and contract_ask and isinstance(result, PlannerClarification):
                out.clarification = ClarificationResult(
                    question=result.question,
                    missing_contract=result.missing or "contract",
                    reason=result.affects or "private API contract required",
                    revision=state.revision,
                    field="contract",
                )
                return out
            if generation_mode == "ai_decide":
                if attempt < max_model_retries:
                    feedback = [
                        "MODE=ai_decide: do NOT ask questions. Return result_type=intent only. "
                        "Use service.mode='delegated' when unnamed. Unnamed events use a webhook. "
                        "Omit notify/Slack unless the user asked for a notification. "
                        "If a notify destination is missing, set destination to PLACEHOLDER_CHANNEL_ID."
                    ]
                    continue
                from agent_composer.intent.analyzer import HeuristicAnalyzer

                fallback = HeuristicAnalyzer(generation_mode="ai_decide")
                result = fallback.analyze(state, registry)
                if fallback.last_call:
                    fallback.last_call.analyzer = "stub-ai-decide"
                    out.calls.append(fallback.last_call)
                if isinstance(result, PlannerClarification):
                    if str(getattr(result, "missing", "") or "").startswith("contract:"):
                        out.clarification = ClarificationResult(
                            question=result.question,
                            missing_contract=result.missing or "contract",
                            reason=result.affects or "private API contract required",
                            revision=state.revision,
                            field="contract",
                        )
                        return out
                    # Last resort: minimal webhook ack intent (prepare_intent may add notify).
                    from agent_composer.intent.schema import ActionSpec, ServiceRef, TriggerSpec

                    result = IntentSpec(
                        goal=state.original_request.strip() or "Handle webhook",
                        trigger=TriggerSpec(kind="event", event="incoming request", object="payload"),
                        actions=[
                            ActionSpec(
                                verb="extract",
                                object="webhook body",
                                service=ServiceRef(mode="not_needed"),
                                kind="local",
                            ),
                            ActionSpec(
                                verb="respond",
                                object="webhook",
                                service=ServiceRef(mode="not_needed"),
                                kind="respond",
                                details="status ok",
                            ),
                        ],
                        constraints=["delegated"],
                    )
                    result = prepare_ai_decide(result, text)
                # IntentSpec from heuristic — compile below (skip clarification returns).
            elif bogus_rest and attempt < max_model_retries:
                feedback = [
                    "The webhook already carries the payload fields. Do NOT use Custom REST or any external "
                    "API to read/validate the webhook body. Use local extract/validate/classify/respond steps, "
                    "and Slack only if the user asked to notify. Return an intent, not a clarification."
                ]
                continue
            elif generation_mode != "ai_decide":
                if bogus_rest:
                    from agent_composer.intent.analyzer import HeuristicAnalyzer

                    fallback = HeuristicAnalyzer()
                    result = fallback.analyze(state, registry)
                    if fallback.last_call:
                        fallback.last_call.analyzer = "stub-override-local-webhook"
                        out.calls.append(fallback.last_call)
                    if not isinstance(result, PlannerClarification):
                        out.intent = result
                        compiled = compile_intent(
                            result, registry, state, installed_packages=installed_packages
                        )
                        state.decisions.update(compiled.decisions)
                        if compiled.plan is not None:
                            out.plan = compiled.plan
                            return out
                        out.clarification = question_for(compiled.missing[0], state)
                        return out
                if platform_q or repeated:
                    # Never make the user pick when they delegated; never loop on the same question.
                    if attempt < max_model_retries:
                        feedback = [
                            "The user delegated the service choice; return an intent with service.mode='delegated'."
                            if delegated else
                            f"That question was already answered: {result.question}. Use the answer."
                        ]
                        continue
                    if platform_q:
                        from agent_composer.intent.analyzer import HeuristicAnalyzer

                        fallback = HeuristicAnalyzer()
                        result = fallback.analyze(state, registry)
                        if fallback.last_call:
                            fallback.last_call.analyzer = "stub-override"
                            out.calls.append(fallback.last_call)
                        if not isinstance(result, PlannerClarification):
                            out.intent = result
                            compiled = compile_intent(
                                result, registry, state, installed_packages=installed_packages
                            )
                            state.decisions.update(compiled.decisions)
                            if compiled.plan is not None:
                                out.plan = compiled.plan
                                return out
                            out.clarification = question_for(compiled.missing[0], state)
                            return out
                    if repeated:
                        out.clarification = ClarificationResult(
                            question=("I still can't resolve this from your answer: "
                                      + (state.turns[-1].answer if state.turns else "")
                                      + ". Could you name the exact service and operation, or attach its contract?"),
                            missing_contract=result.missing or "other",
                            reason="answer did not resolve the earlier question")
                        return out
                if isinstance(result, PlannerClarification):
                    out.intent = result.draft
                    field = result.missing.partition(":")[0]
                    out.clarification = ClarificationResult(
                        question=result.question, missing_contract=result.missing or "other",
                        reason=result.affects or "needed to build the workflow", revision=state.revision,
                        field=field, target_role="action:notify" if field == "destination" else "")
                    return out

        if isinstance(result, PlannerClarification):
            # ai_decide should have converted clarifications above; treat leftover as a hard gap.
            out.gaps = [result.question or "Model asked a follow-up instead of returning an intent."]
            return out

        assign_action_ids(result)
        if generation_mode == "ai_decide":
            result = prepare_ai_decide(result, text)
            assign_action_ids(result)
        out.intent = result
        compiled = compile_intent(result, registry, state, installed_packages=installed_packages)
        user_question = _requested_operation_question(state, result, registry)
        if user_question is not None and generation_mode != "ai_decide":
            out.clarification = user_question
            return out
        if not state.turns and sum(m.kind == "needs_destination" for m in compiled.missing) == 1:
            # The model may miss a recipient that is plainly in the text; use it rather than ask.
            email, channel = EMAIL_RE.search(text), SLACK_RE.search(text)
            import re as _re
            ph = _re.search(r"\b([A-Z][A-Z0-9_]*(?:CHANNEL|DEST|ID)[A-Z0-9_]*)\b", text)
            found = (
                email.group(0) if email
                else (f"#{channel.group(1)}" if channel else (ph.group(1) if ph else ""))
            )
            if found:
                patched = result.model_copy(deep=True)
                notify_actions = [a for a in patched.actions if canonical_verb(a.verb) == "notify"]
                if len(notify_actions) == 1 and not notify_actions[0].destination.strip():
                    notify_actions[0].destination = found
                out.intent = result = patched
                compiled = compile_intent(result, registry, state, installed_packages=installed_packages)
        # ai_decide: recover from missing events/ops without asking.
        if generation_mode == "ai_decide" and compiled.plan is None and compiled.missing:
            roles = {m.role for m in compiled.missing if m.role.startswith("action:")}
            soft_kinds = {
                "undecided_service",
                "no_operation",
                "unsupported_branch",
                "local_rule",
                "needs_destination",
                "no_trigger",
            }
            if any(m.kind in soft_kinds for m in compiled.missing):
                patched = result.model_copy(deep=True)
                if any(m.kind == "no_trigger" for m in compiled.missing):
                    patched = force_webhook_trigger(patched)
                for a in patched.actions:
                    if canonical_verb(a.verb) == "notify" and not (a.destination or "").strip():
                        a.destination = "PLACEHOLDER_CHANNEL_ID"
                if roles:
                    patched = drop_actions_for_roles(patched, roles)
                # Also strip classify actions that still lack a threshold after prepare.
                patched.actions = [
                    a for a in patched.actions
                    if not (
                        _canonical_verb_safe(a) == "classify"
                        and any(m.kind == "unsupported_branch" for m in compiled.missing)
                    )
                ] or patched.actions
                assign_action_ids(patched)
                patched = prepare_ai_decide(patched, text)
                assign_action_ids(patched)
                retry = compile_intent(patched, registry, state, installed_packages=installed_packages)
                if retry.plan is not None:
                    out.intent = result = patched
                    compiled = retry
                elif roles or any(m.kind == "no_trigger" for m in compiled.missing):
                    # Second pass: drop every failing role again after prepare.
                    roles2 = {m.role for m in retry.missing if m.role.startswith("action:")}
                    patched2 = drop_actions_for_roles(patched, roles2 or roles)
                    if any(m.kind == "no_trigger" for m in retry.missing):
                        patched2 = force_webhook_trigger(patched2)
                    assign_action_ids(patched2)
                    patched2 = prepare_ai_decide(patched2, text)
                    assign_action_ids(patched2)
                    retry2 = compile_intent(patched2, registry, state, installed_packages=installed_packages)
                    if retry2.plan is not None:
                        out.intent = result = patched2
                        compiled = retry2
        state.decisions = compiled.decisions
        if compiled.plan is not None:
            out.plan = compiled.plan
            return out
        out.gaps = [m.detail for m in compiled.missing]
        hard = [m for m in compiled.missing if m.kind in {"no_operation", "unknown_service", "missing_package"}]
        # Rewrite bogus "no operation to read webhook body" on Custom REST into a local extract and retry once.
        bogus_missing = [
            m for m in hard
            if m.kind == "no_operation"
            and "webhook body" in (m.detail or "").lower()
            and "custom rest" in (m.detail or "").lower()
        ]
        if bogus_missing and attempt < max_model_retries:
            patched = result.model_copy(deep=True)
            new_actions = []
            for a in patched.actions:
                if _canonical_verb_safe(a) == "read" and "webhook" in (a.object or "").lower():
                    new_actions.append(a.model_copy(update={
                        "verb": "extract", "object": "webhook body",
                        "service": a.service.model_copy(update={"mode": "not_needed", "name": None}),
                        "operation_hint": "", "kind": "local",
                    }))
                elif _find_integration_safe(registry, a) == "custom_rest" and any(
                    x in text.lower() for x in ("discount", "redemption", "promotion")
                ):
                    continue
                else:
                    new_actions.append(a)
            patched.actions = new_actions
            patched.constraints = list(dict.fromkeys([*patched.constraints, "forbid:custom_rest"]))
            out.intent = result = patched
            feedback = ["Replaced Custom REST webhook-body read with a local extract. Continue."]
            continue
        if attempt < max_model_retries and getattr(analyzer, "name", "") != "stub" and not hard:
            feedback = out.gaps
            continue
        remaining = compiled.missing
        if not remaining:
            if generation_mode == "ai_decide":
                out.gaps = ["Applied assumptions but still could not finish a complete plan."]
                return out
            out.clarification = ClarificationResult(
                question="I applied your answer but still could not finish the plan. What should change next?",
                missing_contract="other",
                reason="follow-up applied without a complete plan",
                revision=state.revision,
                answer_applied=list(state.turns[-1].applied) if state.turns else [],
            )
            return out
        m = sorted(remaining, key=lambda x: GAP_PRIORITY.get(x.kind, 9) + (0 if x.service else 0.5))[0]
        if m.kind == "unsupported_branch":
            out.gaps = [f"{m.detail}. {m.hint}"]
            return out
        if generation_mode == "ai_decide":
            # Patch missing notify destinations then retry compile once; never ask.
            if m.kind == "needs_destination" and out.intent is not None:
                patched = out.intent.model_copy(deep=True)
                for a in patched.actions:
                    if canonical_verb(a.verb) == "notify" and not (a.destination or "").strip():
                        a.destination = "PLACEHOLDER_CHANNEL_ID"
                compiled2 = compile_intent(patched, registry, state, installed_packages=installed_packages)
                state.decisions = compiled2.decisions
                if compiled2.plan is not None:
                    out.intent = patched
                    out.plan = compiled2.plan
                    return out
            out.gaps = [m.detail for m in remaining]
            return out
        # Narrower follow-up when the same role is still open after an applied answer.
        clar = question_for(m, state)
        clar.answer_rejected = compiled.answer_rejected
        if state.turns and state.turns[-1].applied and state.turns[-1].missing == clar.missing_contract:
            clar.question = (
                f"Your last answer was applied ({'; '.join(state.turns[-1].applied)}), "
                f"but {m.detail} is still unresolved. "
                f"Name the exact verified operation id or say which step to remove."
            )
            clar.answer_applied = list(state.turns[-1].applied)
        state.pending_role = m.role or ""
        state.pending_field = clar.field
        out.clarification = clar
        return out
    return out


def decisions_from(raw: dict | None) -> dict[str, Decision]:
    out: dict[str, Decision] = {}
    for k, v in (raw or {}).items():
        try:
            out[k] = Decision.model_validate(v)
        except Exception:
            continue
    return out
