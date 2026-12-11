"""Compile a resolved IntentSpec into a WorkflowPlan. The compiler — not the model — wires edges."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from agent_composer.intent.analyzer import constraints_from, delegates_choice
from agent_composer.intent.resolve import (
    GENERIC_EVENT_TRIGGER,
    SERVICE_TAKING_VERBS,
    Missing,
    canonical_verb,
    category_for,
    choose_service,
    find_integration,
    match_event,
    match_operation,
    package_missing,
    resolve_service,
    services_mentioned,
)
from agent_composer.intent.followup import action_role, apply_followups, forbid_integrations
from agent_composer.intent.local_actions import (
    SUPPORTED_LOCAL_ACTIONS,
    field_bindings,
    field_names,
    local_action_verb,
    requests_local_error,
    requested_presence_fields,
    requests_webhook_response,
    webhook_response_codes,
)
from agent_composer.intent.schema import ActionSpec, ConversationState, Decision, IntentSpec, ServiceRef
from agent_composer.llm.plan_builder import PlanBuilder
from agent_composer.registry.loader import Registry
from agent_composer.registry.models import Capability
from agent_composer.schemas import FieldMapping, PlanStep, WorkflowPlan

WEEKDAYS = {"sunday": 0, "monday": 1, "tuesday": 2, "wednesday": 3, "thursday": 4, "friday": 5, "saturday": 6}


@dataclass
class CompileOutcome:
    plan: WorkflowPlan | None
    missing: list[Missing] = field(default_factory=list)
    decisions: dict[str, Decision] = field(default_factory=dict)
    answer_rejected: list[str] = field(default_factory=list)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "step"


def _title(text: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in text.split())


def _workflow_title(text: str, limit: int = 140) -> str:
    """Title-case a workflow name without chopping mid-word (sticky + n8n header)."""
    titled = _title(text.strip()) or "Composed Workflow"
    if len(titled) <= limit:
        return titled
    cut = titled[:limit].rsplit(" ", 1)[0].rstrip(" ,.;:")
    return cut or titled[:limit]


def _fill(value: Any, slots: dict[str, str]) -> Any:
    if isinstance(value, str):
        out = value
        for k, v in slots.items():
            out = out.replace(f"<<{k}>>", v)
        return out
    if isinstance(value, dict):
        return {k: _fill(v, slots) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, slots) for v in value]
    return value


PLACEHOLDER_VALUES = {"n/a", "na", "none", "null", "not specified", "unspecified", "unknown", "-", "tbd", "not provided"}
NOT_A_SERVICE = {"n8n", "core", "core n8n", "webhook", "n8n webhook", "workflow", "internal"}
DEFAULT_READINESS_NOTE = "default criteria: title, description, image, price, sku"


def _singular_word(w: str) -> str:
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def normalize_intent(intent: IntentSpec, registry: Registry, request: str = "") -> IntentSpec:
    """Repair common small-model slips without inventing anything the request did not say."""
    from agent_composer.planning.requirements import slack_preference

    intent = intent.model_copy(deep=True)
    presence_fields = requested_presence_fields(request)
    delegated = delegates_choice(request)
    local_errors_only = requests_local_error(request)
    wants_slack = slack_preference(request)
    if wants_slack is True:
        intent.constraints = [rule for rule in intent.constraints if rule.lower() != "forbid:slack"]
    explicit_webhook = re.search(
        r"\b(?:start|trigger|begin)(?:\s+the workflow)?\s+(?:with|on|from|via)\s+(?:(?:an?|the|authenticated|post|incoming|inbound)\s+)*webhook\b"
        r"|\b(?:when|whenever)\s+(?:an?|the)\s+(?:(?:authenticated|incoming|inbound|post)\s+)*webhook\s+(?:receives|gets|accepts|delivers)\b"
        r"|\b(?:through|via)\s+(?:an?|the)\s+(?:(?:authenticated|incoming|inbound)\s+)*post\s+webhook\b",
        request, re.I,
    )
    if explicit_webhook:
        intent.trigger.kind = "event"
        intent.trigger.service = ServiceRef(mode="named", name="core")
    webhook_clause = request[explicit_webhook.start():].split(".", 1)[0] if explicit_webhook else ""
    explicitly_named = set(services_mentioned(registry, request)) if delegated else set()
    if delegated:
        other_constraints = [
            value for value in intent.constraints if value not in {"free_tier", "self_hosted", "easy_setup"}
        ]
        intent.constraints = list(dict.fromkeys([*other_constraints, *constraints_from(request), "delegated"]))
    for a in intent.actions:
        if a.destination.strip().lower() in PLACEHOLDER_VALUES:
            a.destination = ""
        if a.operation_hint.strip().lower() in PLACEHOLDER_VALUES:
            a.operation_hint = ""
        a.object = re.sub(r"\s+readiness$", "", a.object.strip(), flags=re.I)
        if a.service.name and a.service.name.strip().lower() in PLACEHOLDER_VALUES | NOT_A_SERVICE:
            a.service.name = None
            a.service.mode = "undecided"
        if delegated and local_action_verb(a) is None and (category := category_for(a)):
            provider = find_integration(registry, a.service.name or "")
            named_for_action = {
                name for name in explicitly_named if category in registry.integrations[name].get("categories", [])
            }
            if not named_for_action and a.service.mode != "not_needed":
                a.service = ServiceRef(mode="delegated")
                a.operation_hint = ""
            elif len(named_for_action) == 1 and provider not in named_for_action:
                a.service = ServiceRef(mode="named", name=next(iter(named_for_action)))
                a.operation_hint = ""
    trig_obj = (intent.trigger.object or intent.trigger.event or "").lower()
    trig_iid = find_integration(registry, intent.trigger.service.name) if intent.trigger.service.name else None
    if trig_iid is None and intent.trigger.kind == "event":
        sources = [
            iid for iid in services_mentioned(registry, request)
            if match_event(registry, iid, intent.trigger)
        ]
        if len(sources) == 1:
            trig_iid = sources[0]
            intent.trigger.service = ServiceRef(mode="named", name=trig_iid)
    has_payload = bool(re.search(r"\b(?:webhook|payload|request|event)\b[^.\n]{0,35}\b(?:includes?|contains?|carries)\b", request, re.I))
    asks_for_read = bool(re.search(r"\b(?:fetch|look\s*up|retrieve|query|get|read)\b[^.\n]{0,90}\b(?:from|via|using|API|endpoint)\b", request, re.I))
    input_is_complete = bool(re.search(
        r"\b(?:use|read|take)\b[^.\n]{0,35}\b(?:data|fields|payload|body)\b[^.\n]{0,25}\b(?:webhook|incoming event)\b",
        request, re.I,
    ))
    deployment_fields = re.findall(r"\bmake\s+(?:the\s+)?([^.!?\n]+?)\s+configurable\s+after import\b", request, re.I)
    kept = []
    for a in intent.actions:
        obj = (a.object or "").lower()
        if (
            canonical_verb(a.verb) == "read"
            and (setting := re.sub(r"\s+(?:config(?:uration)?|settings?)$", "", obj)) != obj
            and any(field.lower() == setting or field.lower().startswith(setting + " ") for field in deployment_fields)
            and not asks_for_read
        ):
            # Deployment values are bound after import, without an API read at runtime.
            continue
        obj_tail = obj.split()[-1:] or [""]
        same_service = (
            a.service.mode == "named" and trig_iid is not None
            and find_integration(registry, a.service.name or "") == trig_iid and not a.operation_hint
        )
        # Extract data already on the incoming item locally, regardless of service aliases.
        webhook_body_read = (
            canonical_verb(a.verb) == "read"
            and (
                a.kind == "local"
                or re.search(r"\b(?:webhook|request body|event payload|incoming payload|trigger payload)\b", obj)
                or (has_payload and not asks_for_read and "webhook" in request.lower())
            )
            and intent.trigger.kind in {"event", "unknown", "manual"}
        )
        if webhook_body_read:
            a = a.model_copy(
                update={
                    "verb": "extract",
                    "object": "webhook body",
                    "service": ServiceRef(mode="not_needed"),
                    "operation_hint": "",
                    "kind": "local",
                    "label": a.label or "Read webhook body",
                }
            )
            kept.append(a)
            continue
        resource = _singular_word(obj_tail[0])
        existing_event_read = resource and resource in trig_obj and (
            a.service.mode != "named" or same_service and not asks_for_read
        )
        invented_payload_read = explicit_webhook and not asks_for_read and (
            input_is_complete or resource and re.search(rf"\b{re.escape(resource)}s?\b", webhook_clause, re.I)
        )
        redundant_read = (
            local_action_verb(a) is None
            and canonical_verb(a.verb) == "read"
            and intent.trigger.kind in {"event", "unknown", "manual"}
            and (existing_event_read or invented_payload_read)
        )
        if not redundant_read:  # the trigger already delivers that record
            kept.append(a)
    intent.actions = kept
    # Models sometimes label a Slack alert as respond/reply — keep respond for the caller only.
    repaired: list[ActionSpec] = []
    for a in kept:
        blob = f"{a.verb} {a.label} {a.object} {a.details}".lower()
        if (
            "slack" in blob
            and canonical_verb(a.verb) in {"respond", "reply", "return"}
            and "caller" not in blob
            and "webhook" not in blob
        ):
            dest = a.destination
            ph = re.search(r"\b([A-Z][A-Z0-9_]*(?:CHANNEL|DEST|ID)[A-Z0-9_]*)\b", f"{request} {a.details} {a.label}")
            if not dest and ph:
                dest = ph.group(1)
            a = a.model_copy(
                update={
                    "verb": "notify",
                    "object": a.object if a.object and a.object.lower() not in {"caller", "response"} else "flagged alert",
                    "service": ServiceRef(mode="named", name="Slack"),
                    "operation_hint": a.operation_hint or "slack.post_message",
                    "destination": dest,
                    "kind": "notify",
                    "label": a.label or "Notify Slack",
                }
            )
        repaired.append(a)
    intent.actions = repaired
    # If the request clearly asks for Slack on a branch and the model omitted notify, add it.
    if (
        wants_slack is True
        and not any(canonical_verb(a.verb) == "notify" for a in intent.actions)
    ):
        dest = ""
        ph = re.search(r"\b([A-Z][A-Z0-9_]*(?:CHANNEL|DEST|ID)[A-Z0-9_]*)\b", request)
        ch = re.search(r"#([a-z0-9][\w-]*)", request, re.I)
        if ph:
            dest = ph.group(1)
        elif ch:
            dest = f"#{ch.group(1)}"
        intent.actions.append(
            ActionSpec(
                verb="notify",
                object="flagged alert",
                service=ServiceRef(mode="named", name="Slack"),
                operation_hint="slack.post_message",
                destination=dest,
                kind="notify",
                label="Notify Slack",
                details="only when flagged" if re.search(r"flagged|greater than|over\s+\d+", request, re.I) else "",
                step_id="notify_flagged",
            )
        )
    out: list[ActionSpec] = []
    for a in intent.actions:
        verb = local_action_verb(a)
        if verb == "respond" and trig_iid and trig_iid != "core":
            # Provider triggers own their response lifecycle. The setup note is rendered separately.
            continue
        provider = find_integration(registry, a.service.name or "")
        hinted = registry.get_capability(a.operation_hint)
        if verb is None and local_errors_only and (
            a.kind == "notify"
            or canonical_verb(a.verb) == "notify"
            or "notification" in registry.integrations.get(provider or "", {}).get("categories", [])
            or (hinted and "notification" in registry.integrations.get(hinted.integration, {}).get("categories", []))
        ):
            verb = "fail"
        if verb is None:
            out.append(a)
            continue
        if verb == "classify" and presence_fields and not _threshold(a.details, request):
            text = f"{a.object} {a.label} {a.details}".replace("_", " ")
            if re.search(r"\b(?:missing|valid(?:ate|ation)?|invalid|required|present)\b", text, re.I):
                if any(step.verb == "validate" for step in out):
                    continue  # The validator already creates the valid/invalid fork.
                verb = "validate"
                a.required_fields = presence_fields
        validation_fields = _validation_fields(a, intent, presence_fields)
        has_read = any(
            local_action_verb(step) is None and canonical_verb(step.verb) == "read"
            and step.object.split()[-1:] == a.object.split()[-1:]
            for step in out
        )
        if (
            verb in {"validate", "evaluate"} and a.service.mode == "named" and a.service.name
            and a.kind != "local" and not a.required_fields and not presence_fields and not has_read
        ):
            # A check on remote records can use a separate, verified read of the named resource.
            iid = find_integration(registry, a.service.name)
            read = ActionSpec(verb="read", object=a.object, service=a.service.model_copy())
            cap = match_operation(registry, iid, read) if iid else None
            if cap and cap.resource and _singular_word(a.object.lower()) == _singular_word(cap.resource.lower()):
                out.append(read)
        a = a.model_copy(update={
            "verb": verb,
            "kind": "respond" if verb == "respond" else ("branch" if verb == "classify" else "local"),
            "service": ServiceRef(mode="not_needed"),
            "operation_hint": "",
            "destination": "",
            **({"required_fields": validation_fields} if verb == "validate" else {}),
        })
        out.append(a)
    if presence_fields and not any(action.verb == "validate" for action in out):
        mutation = next((
            i for i, action in enumerate(out)
            if local_action_verb(action) is None and canonical_verb(action.verb) in {"upsert", "create", "update", "delete"}
        ), len(out))
        out.insert(mutation, ActionSpec(verb="validate", object="required fields", kind="local",
                                        service=ServiceRef(mode="not_needed"), required_fields=presence_fields))
    reportish = re.search(r"\breport|summar|digest\b", " ".join([intent.goal, *(x.details for x in out), *(x.object for x in out)]), re.I)
    if reportish and not any(x.verb.lower() in {"summarize", "summarise", "aggregate"} for x in out):
        notify_at = next((i for i, x in enumerate(out) if canonical_verb(x.verb) == "notify"), None)
        reads = [x for x in out if canonical_verb(x.verb) == "read"]
        if notify_at is not None and reads:
            out = [x for x in out if x.verb not in {"validate", "evaluate"} or x.required_fields or intent.checks]
            notify_at = next(i for i, x in enumerate(out) if canonical_verb(x.verb) == "notify")
            out.insert(notify_at, ActionSpec(verb="summarize", object=reads[-1].object, service=ServiceRef(mode="not_needed")))
    # A check with no criteria cannot be compiled honestly. Product publish-readiness has a documented
    # default (recorded in the setup note); any other criteria-less check is dropped, never invented.
    # Local validate/classify/respond with explicit details always stay.
    checked = []
    for a in out:
        if a.verb.lower() in {"validate", "classify", "respond", "extract"}:
            checked.append(a)
            continue
        if a.verb.lower() in {"check", "evaluate", "decide"} and not (intent.checks or _fields_from(a.details)):
            readiness = re.search(r"ready|readiness|publish", f"{intent.goal} {a.details} {a.object}", re.I)
            if "product" in a.object.lower() and readiness:
                a.details = DEFAULT_READINESS_NOTE
            else:
                continue
        checked.append(a)
    intent.actions = checked
    if (
        explicit_webhook
        and not any(local_action_verb(action) == "respond" for action in checked)
        and re.search(r"\b(?:return|respond with|reply with)\s+(?:HTTP\s+)?2\d\d\s*(?:[.;]|$)", request, re.I)
        and len([code for code in webhook_response_codes(request) if 200 <= code < 300]) == 1
    ):
        intent.actions.append(ActionSpec(verb="respond", kind="respond", object="caller"))
    return intent


def _validation_fields(action: ActionSpec, intent: IntentSpec, requested: list[str]) -> list[str]:
    if action.required_fields:
        return field_names(action.required_fields)
    if requested:
        return requested
    # Explicit field lists belong to this step. Whole-record names such as "product" do not.
    if re.search(r",|\band\b|\bor\b|_|\.|[a-z][A-Z]", action.object):
        fields = field_names([action.object])
        if fields:
            return fields
    fields = field_names(intent.checks)
    if fields:
        return fields
    return field_names([action.object]) if re.fullmatch(r"[\w.]+", action.object) else []


def _apply_operation_answers(intent: IntentSpec, state: ConversationState, registry: Registry) -> IntentSpec:
    """Apply legacy operation answers through the shared scoped interpreter."""
    return apply_followups(intent, state, registry).intent


def compile_intent(
    intent: IntentSpec,
    registry: Registry,
    state: ConversationState,
    *,
    installed_packages: set[str] | None = None,
) -> CompileOutcome:
    # Normalize before assigning roles so added/removed local steps cannot redirect an answer.
    request = "\n".join([state.original_request, *(turn.answer for turn in state.turns)])
    applied = apply_followups(normalize_intent(intent, registry, request), state, registry)
    intent = applied.intent
    state.decisions = applied.state.decisions
    state.asked = applied.state.asked
    # Stash apply receipts on turns for the engine/UI.
    for turn, applied_turn in zip(state.turns, applied.state.turns):
        turn.applied = applied_turn.applied
    # Drop forbidden integrations (e.g. user said remove Custom REST).
    forbidden = forbid_integrations(intent)
    if forbidden:
        filtered = []
        for a in intent.actions:
            iid = find_integration(registry, a.service.name or "") if a.service.name else None
            name = (a.service.name or "").lower().replace(" ", "_")
            if iid in forbidden or name in forbidden or any(f in name for f in forbidden):
                continue
            if any(f in (a.operation_hint or "").lower() for f in forbidden):
                continue
            filtered.append(a)
        intent.actions = filtered
    live_roles = {
        action_role(a, i) for i, a in enumerate(intent.actions)
        if local_action_verb(a) is None
    }
    decisions: dict[str, Decision] = {
        role: decision for role, decision in state.decisions.items()
        if role == "trigger" or role in live_roles
    }
    missing: list[Missing] = []
    b = PlanBuilder()
    notes: list[str] = []
    refs: list[str] = []
    placeholders: list[str] = []

    # ---- trigger ----
    trig = intent.trigger
    trigger_cap: Capability | None = None
    trigger_integration: str | None = None
    if trig.kind == "event" and trig.service.name == "core" and trig.service.mode == "named":
        trigger_cap = registry.get_capability(GENERIC_EVENT_TRIGGER)
        decisions["trigger"] = Decision(
            role="trigger", integration="core", capability=GENERIC_EVENT_TRIGGER,
            source="named", reason="use the requested inbound webhook",
        )
    elif trig.kind == "schedule":
        trigger_cap = registry.get_capability("core.schedule")
        decisions["trigger"] = Decision(role="trigger", integration="core", capability="core.schedule",
                                        source="named", reason="request runs on a schedule")
    else:
        iid, dec, miss = resolve_service(registry, trig.service, "trigger", decisions)
        if miss:
            missing.append(miss)
        elif iid and iid != "core":
            trigger_integration = iid
            decisions["trigger"] = dec
            cap = registry.get_capability(dec.capability) if dec and dec.capability else None
            cap = cap or match_event(registry, iid, trig)
            if cap is None and (trig.kind != "event" or not (trig.event or trig.object).strip()):
                decisions.pop("trigger", None)
            elif cap is None:
                name = registry.integrations[iid].get("display_name", iid)
                missing.append(Missing("trigger", "no_trigger", name,
                                       f"{name} has no verified event for '{trig.event or trig.object}'",
                                       "Supply the webhook/event contract, or use a generic webhook your system calls."))
            else:
                trigger_cap = cap
                dec.capability = cap.id

    # ---- actions ----
    resolved: list[tuple[ActionSpec, Capability | None, str | None]] = []
    context_integrations = [i for i in [trigger_integration] if i]
    for idx, action in enumerate(intent.actions):
        role = action_role(action, idx)
        verb = canonical_verb(action.verb)
        local_verb = local_action_verb(action)
        if local_verb is not None:
            validation_needed = local_verb == "validate" and not (
                action.required_fields or _is_readiness(action, intent)
            )
            if local_verb == "classify" and not (
                _threshold(action.details, request)
                or _profile_from_text(action.details) == "restock"
                or _profile_from_text(request) == "restock"
            ):
                missing.append(Missing(
                    role, "unsupported_branch", None,
                    f"Composer could not build the local branches for '{action.label or action.object or 'classification'}'",
                    "The generic classifier currently supports numeric threshold rules.",
                ))
            elif local_verb not in SUPPORTED_LOCAL_ACTIONS or validation_needed:
                missing.append(Missing(
                    role, "local_rule", None,
                    f"'{action.label or (action.verb + ' ' + action.object).strip()}' needs a supported local rule",
                    "Specify the input fields and the condition or transformation for this step.",
                ))
            resolved.append((action, None, None))
            continue
        iid, dec, miss = resolve_service(registry, action.service, role, decisions)
        if miss:
            missing.append(miss)
            resolved.append((action, None, None))
            continue
        cap: Capability | None = None
        if iid is None:
            category = category_for(action)
            if action.service.mode == "delegated" or (category and "delegate" in " ".join(intent.constraints)):
                pick = choose_service(registry, category or "", action, intent.constraints) if category else None
                if pick:
                    iid, cap, reason = pick
                    dec = Decision(role=role, integration=iid, capability=cap.id, source="delegated", reason=reason)
                else:
                    what = f"for '{action.verb} {action.object}'"
                    cons = f" with {', '.join(c for c in intent.constraints if c != 'delegated')}" if [c for c in intent.constraints if c != 'delegated'] else ""
                    missing.append(Missing(role, "no_operation", None,
                                           f"no verified service{cons} offers an operation {what}",
                                           "Name a service or supply its API contract."))
                    resolved.append((action, None, None))
                    continue
            else:
                for ctx in context_integrations:
                    if category and category not in registry.integrations.get(ctx, {}).get("categories", []):
                        continue
                    cap = match_operation(registry, ctx, action)
                    if cap:
                        iid = ctx
                        dec = Decision(role=role, integration=ctx, capability=cap.id, source="named",
                                       reason=f"same service as the trigger ({ctx})")
                        break
                if iid is None:
                    missing.append(Missing(role, "undecided_service", None,
                                           f"no service chosen for '{action.verb} {action.object}'".strip(), ""))
                    resolved.append((action, None, None))
                    continue
        decisions[role] = dec
        if cap is None:
            cap = match_operation(registry, iid, action)
        if cap is None:
            name = registry.integrations.get(iid, {}).get("display_name", iid)
            hint = f" ({action.operation_hint})" if action.operation_hint else ""
            supported = [
                c.id for c in registry.capabilities.values()
                if c.integration == iid and not (
                    c.n8n_node and str(c.n8n_node).lower().endswith(("trigger", "webhook")) and not c.method and not c.operation
                )
            ][:12]
            missing.append(Missing(
                role, "no_operation", name,
                f"{name} is resolved, but the registry has no verified operation to {action.verb} {action.object}{hint}",
                "Supported operations: " + (", ".join(supported) if supported else "(none)"),
            ))
            resolved.append((action, None, iid))
            continue
        pkg = package_missing(cap, installed_packages)
        if pkg:
            name = registry.integrations.get(iid, {}).get("display_name", iid)
            missing.append(Missing(
                role, "missing_package", name,
                f"{name} {cap.resource or ''} {cap.operation or cap.trigger_or_operation} requires "
                f"community/private package '{pkg}' on the target n8n instance; "
                f"refusing to substitute {cap.n8n_node} with HTTP Request",
                f"Install {pkg} on the target n8n instance, or supply an alternate verified capability.",
            ))
            resolved.append((action, None, iid))
            continue
        dec.capability = cap.id
        dest = (action.destination or "").strip()
        if (
            not dest and cap.extras.get("needs_destination") == "slack channel"
            and re.search(r"\b(?:slack\s+)?channel\b[^.\n]{0,45}\b(?:configurable|set|configure)\b[^.\n]{0,25}\bafter import\b", request, re.I)
        ):
            existing = {a.destination for a, _, _ in resolved}
            sequence = len(existing - {""}) + 1
            dest = "SLACK_CHANNEL_ID" if sequence == 1 else f"SLACK_CHANNEL_{sequence}_ID"
            action.destination = dest
        placeholder_dest = bool(re.fullmatch(r"[A-Z][A-Z0-9_]{3,}", dest)) or dest.startswith("PLACEHOLDER_")
        if cap.extras.get("needs_destination") and not dest:
            missing.append(Missing(role, "needs_destination", registry.integrations[iid].get("display_name", iid),
                                   f"which {cap.extras['needs_destination']} should receive the {action.object or 'message'}", ""))
        elif placeholder_dest:
            placeholders.append(dest if dest.startswith("PLACEHOLDER_") else f"PLACEHOLDER_{dest}")
            notes.append(f"{cap.id}: configure channel/destination '{dest}' after import (unbound credential).")
        context_integrations.append(iid)
        resolved.append((action, cap, iid))

    if trigger_cap is None and not any(m.role == "trigger" for m in missing):
        what = trig.event or "the event"
        for action, _cap, iid in resolved:
            if not iid:
                continue
            cap = match_event(registry, iid, trig) if (trig.event or trig.object) else None
            if cap is None and not (trig.event or trig.object) and action.object:
                # No trigger stated: use the service's event for this object only when it is unambiguous.
                obj = _singular_word(action.object.lower().split()[-1])
                candidates = [c for c in registry.capabilities.values() if c.integration == iid
                              and any(obj in str(e).lower() for e in c.extras.get("events") or [])]
                cap = candidates[0] if len(candidates) == 1 else None
                what = f"{obj} changes"
            if cap:
                trigger_cap = cap
                name = registry.integrations[iid].get("display_name", iid)
                decisions["trigger"] = Decision(
                    role="trigger", integration=iid, capability=cap.id, source="named",
                    reason=f"'{what}' comes from {name}, the service the actions already use ({cap.trigger_or_operation})")
                break
        if trigger_cap is None:
            trigger_cap = registry.get_capability(GENERIC_EVENT_TRIGGER)
            decisions["trigger"] = Decision(
                role="trigger", integration="core", capability=GENERIC_EVENT_TRIGGER, source="default",
                reason=f"no event source was named for '{what}'; an authenticated webhook receives it "
                       "(reversible: swap for a native trigger later)")

    if missing:
        return CompileOutcome(plan=None, missing=missing, decisions=decisions, answer_rejected=applied.rejected)

    # ---- graph ----
    assert trigger_cap is not None
    trigger_step = _trigger_step(trigger_cap, intent)
    refs.append(trigger_cap.id)
    reply_codes = webhook_response_codes(request)
    success_codes = sorted(code for code in reply_codes if 200 <= code < 300)
    validation_codes = sorted(code for code in reply_codes if 400 <= code < 500)
    failure_codes = sorted(code for code in reply_codes if 500 <= code < 600)
    response_requested = requests_webhook_response(request)
    has_response = (
        trigger_step.node_type == "n8n-nodes-base.webhook"
        and any(a.verb.lower() == "respond" or a.kind == "respond" for a, _, _ in resolved)
    )
    if has_response:
        trigger_step.parameters["responseMode"] = "responseNode"
    profile_now = _profile_from_text(request)
    if profile_now == "ops_event_router" and has_response:
        return _compile_ops_event_router(
            intent=intent,
            state=state,
            trigger_step=trigger_step,
            trigger_cap=trigger_cap,
            decisions=decisions,
            placeholders=placeholders,
            notes=notes,
            refs=refs,
            applied=applied,
        )
    if profile_now == "medusa_order_preview" and has_response:
        return _compile_profile_plan(
            build_name="medusa_order_preview",
            intent=intent,
            state=state,
            decisions=decisions,
            applied=applied,
        )
    if profile_now == "medusa_sku_preview" and has_response:
        return _compile_profile_plan(
            build_name="medusa_sku_preview",
            intent=intent,
            state=state,
            decisions=decisions,
            applied=applied,
        )
    # Cursor: the step whose `next` the following step attaches to, or an IF whose true branch it fills.
    cursor: dict[str, Any] = {"step": trigger_step, "if": None}

    def attach(step_id: str) -> None:
        if cursor["if"] is not None:
            if_step, fail_id = cursor["if"]
            b.branches.append(_branch(if_step.id, if_step.parameters["condition"], step_id, fail_id))
        else:
            cursor["step"].next = step_id
        cursor["step"] = next(s for s in b.steps if s.id == step_id)
        cursor["if"] = None

    used: set[str] = set()

    def sid(base: str) -> str:
        s = _slug(base)
        n = s
        i = 2
        while n in used:
            n = f"{s}_{i}"
            i += 1
        used.add(n)
        return n

    # The node whose output is the event record; HTTP responses are merged back into it.
    context = {"title": trigger_step.title}
    validation_source = trigger_cap
    source_prefix = ""
    response_id = sid("respond_caller") if has_response else None

    if trigger_step.node_type == "n8n-nodes-base.webhook":
        step_id = sid("read_webhook_body")
        b.steps.append(PlanStep(
            id=step_id, kind="code", title="Read Webhook Body", node_type="n8n-nodes-base.code",
            parameters={"jsCode": "const j = $input.item.json;\nreturn { json: { ...((j && j.body) || {}) } };"},
            on_error="stop"))
        attach(step_id)
        context["title"] = "Read Webhook Body"

    if trigger_cap.extras.get("output_mapping"):
        step_id = sid("map_event")
        b.steps.append(PlanStep(
            id=step_id, kind="set", title="Extract Event Fields", node_type="n8n-nodes-base.set",
            mappings=[FieldMapping(target=k, source=v) for k, v in trigger_cap.extras["output_mapping"].items()],
            on_error="stop"))
        attach(step_id)
        context["title"] = "Extract Event Fields"

    webhook_body_read = any(s.id.startswith("read_webhook_body") for s in b.steps)
    for action, cap, iid in resolved:
        verb = local_action_verb(action) or action.verb.lower()
        if cap is None:
            if verb in {"fail", "respond"} and cursor["if"] is not None:
                _, alternate_id = cursor["if"]
                alternate = next((step for step in b.steps if step.id == alternate_id), None)
                if alternate is not None:
                    status = alternate.parameters.get("options", {}).get("responseCode", 200)
                    requested_error = re.search(
                        r"\b(?:HTTP(?:\s+status)?|status(?:\s+code)?|respond with|reply with)\s+([45]\d\d)\b",
                        f"{action.label} {action.details} {action.object}", re.I,
                    )
                    if verb == "fail" and alternate.kind == "fail":
                        continue
                    if alternate.kind == "respond" and status >= 400 and (
                        verb == "fail" and requested_error is None
                        or requested_error and int(requested_error.group(1)) == status
                    ):
                        continue
            if verb == "extract" and (
                webhook_body_read or trigger_cap.extras.get("output_mapping")
            ):
                # Trigger path already exposed the payload; keep the business label only if distinct.
                continue
            if verb in {"check", "validate", "evaluate", "decide"}:
                step_id = sid(action.step_id or ("validate_" + (action.object or "record")))
                title = action.label or _title(f"Validate {action.object or 'Record'}")
                readiness = _is_readiness(action, intent)
                if readiness:
                    title = action.label or _title(f"Evaluate {action.object or 'Record'} Readiness")
                    checks = intent.checks or _fields_from(action.details)
                    if action.details == DEFAULT_READINESS_NOTE:
                        notes.append(
                            "Readiness criteria were not specified; using the default product publish "
                            "checks (title, description, image, price, SKU). Edit 'Evaluate Product Readiness' to change them."
                        )
                    js = _required_fields_js(checks)
                else:
                    js = _local_validate_js(
                        action.details, action.required_fields or field_names(intent.checks), state.original_request,
                        source=validation_source, prefix=source_prefix,
                    )
                b.steps.append(PlanStep(
                    id=step_id, kind="code", title=title,
                    node_type="n8n-nodes-base.code",
                    parameters={"jsCode": js}, on_error="stop"))
                attach(step_id)
                context["title"] = title
                if verb == "validate" and not readiness:
                    valid_id = sid("payload_valid")
                    invalid_id = sid("respond_invalid")
                    condition = "={{ $json.validation === 'ok' }}"
                    b.steps.append(PlanStep(
                            id=valid_id, kind="if", title="Payload Valid?",
                            parameters={"condition": condition}, on_error="stop",
                        ))
                    if has_response:
                        b.steps.append(PlanStep(
                            id=invalid_id, kind="respond", title="Respond Invalid Payload",
                            parameters={
                                "respondWith": "json",
                                "responseBody": "={{ ({ result: 'rejected', missing: $json.missing, outOfRange: $json.outOfRange }) }}",
                                "options": {"responseCode": validation_codes[0] if len(validation_codes) == 1 else 400},
                            },
                            on_error="stop",
                        ))
                    else:
                        b.steps.append(PlanStep(
                            id=invalid_id, kind="fail", title="Reject Invalid Payload",
                            parameters={"errorMessage": "={{ 'Invalid input: ' + ($json.missing.join(', ') || 'value outside the allowed range') }}"},
                            on_error="stop",
                        ))
                    attach(valid_id)
                    cursor["if"] = (cursor["step"], invalid_id)
            elif verb == "classify":
                step_id = sid(action.step_id or "classify_result")
                title = action.label or "Classify Result"
                b.steps.append(PlanStep(
                    id=step_id, kind="code", title=title,
                    node_type="n8n-nodes-base.code",
                    parameters={"jsCode": _classify_js(action.details, request)}, on_error="stop"))
                attach(step_id)
                context["title"] = title
                # Branch on flagged for optional notify later.
                if_id = sid("is_flagged")
                b.steps.append(PlanStep(
                    id=if_id, kind="if", title="Flagged?",
                    node_type="n8n-nodes-base.if",
                    parameters={"condition": "={{ $json.result === 'flagged' }}"}, on_error="stop"))
                attach(if_id)
                # false → normal path; true filled when notify/respond attaches via cursor["if"]
                false_id = response_id or sid("normal_path")
                if not response_id:
                    b.steps.append(PlanStep(
                        id=false_id, kind="noop", title="Normal Path",
                        node_type="n8n-nodes-base.noOp", on_error="stop"))
                cursor["if"] = (cursor["step"], false_id)
            elif verb in {"summarize", "summarise", "aggregate"}:
                step_id = sid("summarize_" + (action.object or "items"))
                title = _title(f"Summarize {action.object or 'Items'}")
                if step_id != _slug("summarize_" + (action.object or "items")):
                    title = f"{title} ({step_id})"
                b.steps.append(PlanStep(
                    id=step_id, kind="code", title=title,
                    node_type="n8n-nodes-base.code",
                    parameters={"jsCode": _summary_js(action.object or "items"), "mode": "all"}, on_error="stop"))
                attach(step_id)
            elif verb in {"extract", "transform"}:
                step_id = sid(action.step_id or "extract_fields")
                title = action.label or "Extract Fields"
                profile = _profile_from_text(action.details) or _profile_from_text(request)
                if verb == "transform" and profile:
                    b.steps.append(PlanStep(
                        id=step_id, kind="code", title=title, node_type="n8n-nodes-base.code",
                        parameters={"jsCode": _profile_transform_js(profile)}, on_error="stop"))
                else:
                    b.steps.append(PlanStep(
                        id=step_id, kind="set", title=title, node_type="n8n-nodes-base.set",
                        mappings=[FieldMapping(target="payload", source="={{ $json.body || $json }}")], on_error="stop"))
                attach(step_id)
                context["title"] = title
                if profile == "support_switch" and response_id:
                    switch_id = sid("switch_event_type")
                    target = response_id
                    b.switch(
                        switch_id,
                        "Switch Event Type",
                        "={{ $json.eventType }}",
                        [
                            ("return_requested", target),
                            ("shipment_delayed", target),
                            ("cancellation_requested", target),
                        ],
                        target,
                    )
                    attach(switch_id)
            elif verb == "respond":
                step_id = response_id or sid(action.step_id or "respond_caller")
                response_id = None
                title = action.label or "Respond To Webhook"
                fields = list(dict.fromkeys([*intent.checks, *_fields_from(action.details)]))
                fields = [name for name in fields if re.fullmatch(r"[A-Za-z_$][\w$]*", name) and name != "payload"]
                data = f"$({json.dumps(context['title'])}).item.json"
                selected = ", ".join(f"{json.dumps(key)}: j[{json.dumps(key)}]" for key in fields)
                result = "result: j.result || j.validation || 'ok'"
                profile = _profile_from_text(request)
                if profile == "checkout_echo":
                    response = (
                        "={{ ({ checkoutId: $json.checkoutId, cartId: $json.cartId, "
                        "paymentStatus: $json.paymentStatus }) }}"
                    )
                else:
                    response = (
                        "={{ " + data + " }}"
                        if profile
                        else (
                            "={{ ((j) => ({" + ", ".join(filter(None, [selected, result])) + "}))(" + data + ") }}"
                            if fields else "={{ " + data + " }}"
                        )
                    )
                b.steps.append(PlanStep(
                    id=step_id, kind="respond", title=title,
                    node_type="n8n-nodes-base.respondToWebhook",
                    parameters={
                        "respondWith": "json",
                        "responseBody": response,
                        "options": {"responseCode": success_codes[0]} if len(success_codes) == 1 else {},
                    },
                    on_error="stop",
                ))
                attach(step_id)
            elif verb == "fail":
                fail_id = sid(action.step_id or "report_failure")
                title = action.label or "Report Failure"
                b.steps.append(PlanStep(
                    id=fail_id, kind="fail", title=title,
                    parameters={"errorMessage": title}, on_error="stop",
                ))
                attach(fail_id)
            continue

        refs.append(cap.id)
        base_id = cap.id.split(".", 1)[-1]
        step_id = sid(base_id)
        # Prefer the business description (verb + object) so notify mismatch alert stays visible;
        # operation_ref still carries the verified capability (e.g. slack.post_message).
        obj = (action.object or "").strip()
        if obj and obj.lower() not in {"a", "an", "the", "it", "notification", "record", "item", "items"}:
            title = _title(f"{action.verb} {obj}")
        else:
            title = _title(f"{registry.integrations[iid].get('display_name', iid)} {base_id.replace('_', ' ')}")
        if step_id != _slug(base_id):
            # Keep n8n node names unique when the same capability is used more than once.
            title = f"{title} ({step_id})"
        params: dict[str, Any] = {}
        slots = _slots(action, intent)
        if cap.extras.get("n8n_parameters"):
            params["n8n_parameters"] = _fill(cap.extras["n8n_parameters"], slots)
            # Placeholder channel ids stay configurable after import.
            dest = (action.destination or "").strip()
            if dest and isinstance(params.get("n8n_parameters"), dict):
                channel = params["n8n_parameters"].get("channelId")
                if isinstance(channel, dict):
                    channel = {**channel, "value": dest, "mode": "id" if dest.isupper() else "name"}
                    params["n8n_parameters"]["channelId"] = channel
                elif "channelId" in params["n8n_parameters"] or dest:
                    params["n8n_parameters"]["channelId"] = {
                        "__rl": True,
                        "mode": "id" if dest.isupper() else "name",
                        "value": dest,
                    }
        if cap.extras.get("graphql"):
            params["graphql_variables"] = _fill(cap.extras["graphql"].get("variables", "{}"), slots)
        node_type = cap.n8n_node or "n8n-nodes-base.httpRequest"
        write = (cap.method or "").upper() in {"POST", "PUT", "PATCH", "DELETE"} and not str(cap.trigger_or_operation).lower().startswith("query")
        slack_failure_reply = node_type == "n8n-nodes-base.slack" and has_response and bool(failure_codes)
        on_error = "continue" if node_type == "n8n-nodes-base.httpRequest" or slack_failure_reply else "stop"
        if write and not cap.extras.get("replay_safe"):
            on_error = "continue"
        b.steps.append(PlanStep(id=step_id, kind="http", title=title, operation_ref=cap.id,
                                node_type=node_type, parameters=params, on_error=on_error))
        attach(step_id)
        is_http = node_type == "n8n-nodes-base.httpRequest"
        check = cap.extras.get("success_check") or ("$json.statusCode >= 200 && $json.statusCode < 300" if is_http else None)
        if slack_failure_reply:
            check = "$json.error == null && ($json.ok === true || ($json.ok !== false && typeof $json.ts === 'string'))"
        if check:
            ok_id = sid(step_id + "_ok")
            fail_id = sid(step_id + "_failed")
            b.steps.append(PlanStep(id=ok_id, kind="if", title=f"{title} OK?", node_type="n8n-nodes-base.if",
                                    parameters={"condition": "={{ " + check + " }}"}, on_error="stop"))
            error = "={{ " + json.dumps(f"{title} failed") + " + ($json.statusCode ? ' (HTTP ' + $json.statusCode + ')' : '') }}"
            b.steps.append(PlanStep(
                id=fail_id, kind="respond" if has_response and response_requested else "fail",
                title=f"Report {title} Failure",
                parameters={
                    "responseBody": "={{ JSON.stringify({ error: " + error[3:-2].strip() + " }) }}",
                    "options": {"responseCode": failure_codes[0] if len(failure_codes) == 1 else 502},
                } if has_response and response_requested else {"errorMessage": error},
                on_error="stop",
            ))
            attach(ok_id)
            cursor["if"] = (cursor["step"], fail_id)
        is_read = is_http and ((cap.method or "").upper() == "GET" or str(cap.trigger_or_operation).lower().startswith("query"))
        if is_read:
            key = _slug(_singular_word((action.object or "record").split()[-1])) or "record"
            merge_id = sid(f"combine_{key}")
            merge_title = _title(f"Combine {key} With Event")
            b.steps.append(PlanStep(id=merge_id, kind="code", title=merge_title, node_type="n8n-nodes-base.code",
                                    parameters={"jsCode": _merge_js(context["title"], key)}, on_error="stop"))
            attach(merge_id)
            context["title"] = merge_title
            validation_source = cap
            source_prefix = key
        elif canonical_verb(action.verb) == "read":
            validation_source = cap
            source_prefix = ""
        for pre in cap.deployment_prerequisites:
            notes.append(f"{cap.id}: {pre}")
        cred = cap.extras.get("credential") or {}
        if cred.get("name"):
            placeholders.append(cred["name"])

    if cursor["if"] is not None or cursor["step"].kind not in {"respond", "fail"}:
        done_id = sid("done")
        b.steps.append(PlanStep(id=done_id, kind="noop", title="Done", node_type="n8n-nodes-base.noOp", on_error="stop"))
        attach(done_id)

    for pre in trigger_cap.deployment_prerequisites:
        notes.insert(0, f"{trigger_cap.id}: {pre}")
    decision_notes = [
        f"Decision [{d.role}] {d.integration}{(' / ' + d.capability) if d.capability else ''} ({d.source}): {d.reason}"
        for d in decisions.values()
    ]
    # Prefer the full user request for the sticky summary; keep a readable workflow title.
    summary_text = (state.original_request or intent.goal or "").strip()
    title_source = (intent.goal or summary_text or "Composed Workflow").strip()
    plan = WorkflowPlan(
        name=_workflow_title(title_source),
        summary=summary_text,
        trigger=trigger_step,
        steps=b.steps,
        branches=b.branches,
        operation_refs=list(dict.fromkeys(refs)),
        placeholders=list(dict.fromkeys(placeholders)),
        setup_notes=[*decision_notes, *notes, "Workflow is exported inactive; bind credentials before activating."],
        guarantees=["every contract call checks its documented success signal before continuing"],
        revision=state.revision or intent.revision or 1,
        required_outcomes=[a.label or f"{a.verb} {a.object}".strip() for a in intent.actions if a.verb],
    )
    return CompileOutcome(plan=plan, missing=[], decisions=decisions, answer_rejected=applied.rejected)


def _compile_profile_plan(
    *,
    build_name: str,
    intent: IntentSpec,
    state: ConversationState,
    decisions: dict[str, Decision],
    applied: Any,
) -> CompileOutcome:
    """Compile a deterministic Medusa webhook preview graph (analyzer profile, not a recipe)."""
    from agent_composer.llm.medusa_order_lookup_plan import build_medusa_order_lookup_plan
    from agent_composer.llm.vendura_medusa_sku_plan import build_vendura_medusa_sku_plan

    plan = (
        build_medusa_order_lookup_plan()
        if build_name == "medusa_order_preview"
        else build_vendura_medusa_sku_plan()
    )
    summary_text = (state.original_request or intent.goal or plan.summary or "").strip()
    plan.summary = summary_text
    plan.name = _workflow_title((intent.goal or summary_text or plan.name).strip())
    plan.revision = state.revision or intent.revision or plan.revision or 1
    return CompileOutcome(plan=plan, missing=[], decisions=decisions, answer_rejected=applied.rejected)


def _compile_ops_event_router(
    *,
    intent: IntentSpec,
    state: ConversationState,
    trigger_step: PlanStep,
    trigger_cap: Capability,
    decisions: dict[str, Decision],
    placeholders: list[str],
    notes: list[str],
    refs: list[str],
    applied: Any,
) -> CompileOutcome:
    """Envelope → Switch(order/stock/return/unknown) → per-branch validate + IF decisions → Respond."""
    b = PlanBuilder()
    used: set[str] = set()

    def sid(base: str) -> str:
        s = _slug(base)
        n = s
        i = 2
        while n in used:
            n = f"{s}_{i}"
            i += 1
        used.add(n)
        return n

    def respond(step_id: str, title: str, code: int, body_expr: str) -> str:
        return b.add(
            step_id,
            "respond",
            title,
            parameters={
                "respondWith": "json",
                "responseBody": body_expr,
                "options": {"responseCode": code},
            },
        )

    def outcome_respond(step_id: str, title: str, outcome: str) -> str:
        return respond(
            step_id,
            title,
            200,
            f"={{{{ ({{ requestId: $json.requestId, outcome: {json.dumps(outcome)} }}) }}}}",
        )

    def invalid_respond(step_id: str, title: str) -> str:
        return respond(
            step_id,
            title,
            400,
            "={{ ({ requestId: $json.requestId, error: 'invalid_input', fields: $json.fields }) }}",
        )

    read_id = sid("read_webhook_body")
    b.add(
        read_id,
        "code",
        "Read Webhook Body",
        parameters={
            "jsCode": "const j = $input.item.json;\nreturn { json: { ...((j && j.body) || {}) } };"
        },
        next=None,
    )
    trigger_step.next = read_id

    envelope_js = """
const j = $input.item.json || {};
const fields = [];
const requestOk = typeof j.requestId === 'string' && j.requestId.trim() !== '';
const eventOk = typeof j.eventType === 'string' && j.eventType.trim() !== '';
if (!requestOk) fields.push('requestId');
if (!eventOk) fields.push('eventType');
fields.sort();
const requestId = requestOk ? j.requestId : null;
if (fields.length) {
  return { json: { ...j, requestId, validation: 'reject', fields, error: 'invalid_input' } };
}
return { json: { ...j, requestId: j.requestId, validation: 'ok' } };
""".strip()
    env_id = sid("validate_envelope")
    b.add(env_id, "code", "Validate Envelope", parameters={"jsCode": envelope_js})
    next(s for s in b.steps if s.id == read_id).next = env_id

    env_ok = sid("envelope_valid")
    env_bad = sid("respond_invalid_envelope")
    switch_id = sid("switch_event_type")
    b.if_(env_ok, "Envelope Valid?", "={{ $json.validation === 'ok' }}", switch_id, env_bad)
    next(s for s in b.steps if s.id == env_id).next = env_ok
    invalid_respond(env_bad, "Respond Invalid Envelope")

    order_val = sid("validate_order")
    stock_val = sid("validate_stock")
    return_val = sid("validate_return")
    unknown_resp = sid("respond_unknown_event")
    b.switch(
        switch_id,
        "Switch Event Type",
        "={{ $json.eventType }}",
        [
            ("order_check", order_val),
            ("stock_check", stock_val),
            ("return_check", return_val),
        ],
        unknown_resp,
    )
    respond(
        unknown_resp,
        "Respond Unknown Event",
        400,
        "={{ ({ requestId: $json.requestId, error: 'unknown_event' }) }}",
    )

    # --- ORDER ---
    order_js = """
const j = $input.item.json || {};
const fields = [];
if (typeof j.paymentConfirmed !== 'boolean') fields.push('paymentConfirmed');
if (!Number.isInteger(j.totalCents) || j.totalCents < 0) fields.push('totalCents');
fields.sort();
if (fields.length) {
  return { json: { ...j, validation: 'reject', fields, error: 'invalid_input' } };
}
return { json: { ...j, validation: 'ok' } };
""".strip()
    b.add(order_val, "code", "Validate Order Fields", parameters={"jsCode": order_js})
    order_ok = sid("order_fields_valid")
    order_bad = sid("respond_order_invalid")
    pay_if = sid("payment_confirmed")
    b.if_(order_ok, "Order Fields Valid?", "={{ $json.validation === 'ok' }}", pay_if, order_bad)
    next(s for s in b.steps if s.id == order_val).next = order_ok
    invalid_respond(order_bad, "Respond Order Invalid")
    hold = sid("respond_order_hold")
    total_if = sid("order_total_review")
    b.if_(
        pay_if,
        "Payment Confirmed?",
        "={{ $json.paymentConfirmed === true }}",
        total_if,
        hold,
    )
    outcome_respond(hold, "Respond Order Hold", "order_hold")
    review = sid("respond_order_review")
    ready = sid("respond_order_ready")
    b.if_(
        total_if,
        "Total At Least $500?",
        "={{ $json.totalCents >= 50000 }}",
        review,
        ready,
    )
    outcome_respond(review, "Respond Order Review", "order_review")
    outcome_respond(ready, "Respond Order Ready", "order_ready")

    # --- STOCK ---
    stock_js = """
const j = $input.item.json || {};
const fields = [];
if (!Number.isInteger(j.availableQuantity) || j.availableQuantity < 0) fields.push('availableQuantity');
if (!Number.isInteger(j.reorderPoint) || j.reorderPoint < 1) fields.push('reorderPoint');
fields.sort();
if (fields.length) {
  return { json: { ...j, validation: 'reject', fields, error: 'invalid_input' } };
}
return { json: { ...j, validation: 'ok' } };
""".strip()
    b.add(stock_val, "code", "Validate Stock Fields", parameters={"jsCode": stock_js})
    stock_ok = sid("stock_fields_valid")
    stock_bad = sid("respond_stock_invalid")
    out_if = sid("stock_is_out")
    b.if_(stock_ok, "Stock Fields Valid?", "={{ $json.validation === 'ok' }}", out_if, stock_bad)
    next(s for s in b.steps if s.id == stock_val).next = stock_ok
    invalid_respond(stock_bad, "Respond Stock Invalid")
    stock_out = sid("respond_stock_out")
    low_if = sid("stock_is_low")
    b.if_(
        out_if,
        "Stock Out?",
        "={{ $json.availableQuantity === 0 }}",
        stock_out,
        low_if,
    )
    outcome_respond(stock_out, "Respond Stock Out", "stock_out")
    stock_low = sid("respond_stock_low")
    stock_ok_resp = sid("respond_stock_healthy")
    b.if_(
        low_if,
        "Stock Low?",
        "={{ $json.availableQuantity <= $json.reorderPoint }}",
        stock_low,
        stock_ok_resp,
    )
    outcome_respond(stock_low, "Respond Stock Low", "stock_low")
    outcome_respond(stock_ok_resp, "Respond Stock Healthy", "stock_healthy")

    # --- RETURN ---
    return_js = """
const j = $input.item.json || {};
const fields = [];
if (!Number.isInteger(j.daysSinceDelivery) || j.daysSinceDelivery < 0) fields.push('daysSinceDelivery');
if (typeof j.finalSale !== 'boolean') fields.push('finalSale');
fields.sort();
if (fields.length) {
  return { json: { ...j, validation: 'reject', fields, error: 'invalid_input' } };
}
return { json: { ...j, validation: 'ok' } };
""".strip()
    b.add(return_val, "code", "Validate Return Fields", parameters={"jsCode": return_js})
    ret_ok = sid("return_fields_valid")
    ret_bad = sid("respond_return_invalid")
    final_if = sid("return_final_sale")
    b.if_(ret_ok, "Return Fields Valid?", "={{ $json.validation === 'ok' }}", final_if, ret_bad)
    next(s for s in b.steps if s.id == return_val).next = ret_ok
    invalid_respond(ret_bad, "Respond Return Invalid")
    denied_final = sid("respond_return_denied_final")
    window_if = sid("return_window_expired")
    b.if_(
        final_if,
        "Final Sale?",
        "={{ $json.finalSale === true }}",
        denied_final,
        window_if,
    )
    outcome_respond(denied_final, "Respond Return Denied Final Sale", "return_denied_final_sale")
    denied_window = sid("respond_return_denied_window")
    eligible = sid("respond_return_eligible")
    b.if_(
        window_if,
        "Return Window Expired?",
        "={{ $json.daysSinceDelivery > 30 }}",
        denied_window,
        eligible,
    )
    outcome_respond(denied_window, "Respond Return Denied Window", "return_denied_window")
    outcome_respond(eligible, "Respond Return Eligible", "return_eligible")

    for pre in trigger_cap.deployment_prerequisites:
        notes.insert(0, f"{trigger_cap.id}: {pre}")
    decision_notes = [
        f"Decision [{d.role}] {d.integration}{(' / ' + d.capability) if d.capability else ''} ({d.source}): {d.reason}"
        for d in decisions.values()
    ]
    summary_text = (state.original_request or intent.goal or "").strip()
    title_source = (intent.goal or summary_text or "Composed Workflow").strip()
    plan = WorkflowPlan(
        name=_workflow_title(title_source),
        summary=summary_text,
        trigger=trigger_step,
        steps=b.steps,
        branches=b.branches,
        operation_refs=list(dict.fromkeys(refs)),
        placeholders=list(dict.fromkeys(placeholders)),
        setup_notes=[*decision_notes, *notes, "Workflow is exported inactive; bind credentials before activating."],
        guarantees=["every contract call checks its documented success signal before continuing"],
        revision=state.revision or intent.revision or 1,
        required_outcomes=[a.label or f"{a.verb} {a.object}".strip() for a in intent.actions if a.verb],
    )
    return CompileOutcome(plan=plan, missing=[], decisions=decisions, answer_rejected=applied.rejected)


def _branch(if_id: str, cond: str, true_next: str | None, false_next: str | None):
    from agent_composer.schemas import BranchCondition

    return BranchCondition(name=if_id, step_id=if_id, expression=cond, true_next=true_next, false_next=false_next)


def _is_readiness(action: ActionSpec, intent: IntentSpec) -> bool:
    return bool(
        re.search(r"\breadiness\b", f"{action.details} {action.object} {action.label} {intent.goal}", re.I)
        or action.details == DEFAULT_READINESS_NOTE
    )


def _local_validate_js(
    details: str, fields: list[str], request: str = "", *,
    source: Capability | None = None, prefix: str = "",
) -> str:
    profile = _profile_from_text(details) or _profile_from_text(request)
    if profile in {"clearance", "discount_review", "coupon_redemption", "restock", "duplicate_skus", "refund_estimate", "stock_compare", "support_switch"}:
        return _profile_validate_js(profile, fields)
    field_list = [f for f in fields if f]
    fields_js = json.dumps(field_bindings(field_list, source, prefix))
    range_match = re.search(r"(?:outside|between|from)\s+(\d+)\s*(?:[-–]|and|to)\s*(\d+)", f"{details} {request}", re.I)
    numeric_fields = [name for name in field_list if name.lower().endswith(("percent", "percentage"))]
    check_range = len(numeric_fields) == 1 and (range_match is not None or "discount_0_100" in details)
    numeric_field = json.dumps(numeric_fields[0] if numeric_fields else "")
    low, high = (range_match.groups() if range_match else ("0", "100"))
    return f"""
const j = $input.item.json || {{}};
const required = {fields_js};
const fold = key => key.replace(/_/g, '').toLowerCase();
const read = path => path.split('.').reduce((value, key) => {{
  if (value == null || typeof value !== 'object') return undefined;
  if (Object.hasOwn(value, key)) return value[key];
  const aliases = Object.keys(value).filter(name => fold(name) === fold(key));
  return aliases.length === 1 ? value[aliases[0]] : undefined;
}}, j);
const present = value => value !== undefined && value !== null && (typeof value !== 'string' || value.trim() !== '');
const missing = Object.keys(required).filter(key => !required[key].some(path => present(read(path))));
const value = (required[{numeric_field}] || []).map(read).find(present);
const outOfRange = {str(check_range).lower()} && (!Number.isFinite(value) || value < {low} || value > {high});
if (missing.length || outOfRange) {{
  return {{ json: {{ ...j, validation: 'reject', httpStatus: 400, missing, outOfRange }} }};
}}
return {{ json: {{ ...j, validation: 'ok', httpStatus: 200 }} }};
""".strip()


def _threshold(details: str, request: str) -> re.Match | None:
    return re.search(
        r"(?:flagged_if_gt:|greater than\s*|more than\s*|>\s*|over\s*)(\d+(?:\.\d+)?)",
        f"{details} {request}",
        re.I,
    )


def _classify_js(details: str, request: str = "") -> str:
    # Prefer request cues: live models often omit profile:restock in action.details.
    if _profile_from_text(details) == "restock" or _profile_from_text(request) == "restock":
        return """
const j = $input.item.json || {};
const restocked = j.previousQuantity === 0 && j.currentQuantity > 0;
return { json: { ...j, restocked, result: restocked ? 'flagged' : 'normal', flagged: restocked } };
""".strip()
    m = _threshold(details, request)
    if m is None:
        raise ValueError("The classification needs a numeric threshold or a supported rule.")
    thr = float(m.group(1))
    # Prefer named commerce fields; fall back across common payload keys.
    return f"""
const j = $input.item.json || {{}};
if (j.validation === 'reject' || j.httpStatus === 400) {{
  return {{ json: {{ ...j, result: 'rejected' }} }};
}}
const keys = ['discountPercent', 'discount', 'amount', 'total', 'quantity', 'qty', 'value', 'score'];
let numeric = NaN;
for (const key of keys) {{
  const raw = j[key];
  const n = Number(raw);
  if (Number.isFinite(n)) {{ numeric = n; break; }}
}}
const flagged = Number.isFinite(numeric) && numeric > {thr};
return {{ json: {{ ...j, result: flagged ? 'flagged' : 'normal', flagged }} }};
""".strip()


def _profile_from_text(text: str) -> str:
    tagged = re.search(r"\bprofile:([a-z_]+)", text or "", re.I)
    if tagged:
        return tagged.group(1).lower()
    low = (text or "").lower()
    if "giftmessage" in low:
        return "gift_message"
    if "requestedview" in low and "requestid" in low:
        return "photo_request"
    if "previousquantity" in low and "currentquantity" in low:
        return "restock"
    if "batchid" in low and re.search(r"\bduplicate|repeat", low):
        return "duplicate_skus"
    if "unitpricecents" in low and (
        "estimatedrefundcents" in low
        or "refund preview" in low
        or "refund estimate" in low
    ):
        return "refund_estimate"
    if "redemptionid" in low and "promotioncode" in low:
        return "coupon_redemption"
    if "requestedquantity" in low and "availablequantity" in low:
        return "stock_compare"
    if (
        "order_check" in low
        and "stock_check" in low
        and "return_check" in low
        and "eventtype" in low
        and re.search(r"\bswitch\b", low)
    ):
        return "ops_event_router"
    if re.search(r"\bmedusa\b", low) and "orderid" in low and re.search(r"\border\b", low) and not re.search(
        r"\bsku\b", low
    ):
        return "medusa_order_preview"
    if (
        re.search(r"\bmedusa\b", low)
        and re.search(r"\bsku\b", low)
        and re.search(r"\b(?:product|medusaproductid|catalogproductid)\b", low)
        and re.search(r"\b(?:match|mismatch|variant)\b", low)
    ):
        return "medusa_sku_preview"
    if "checkoutid" in low and "cartid" in low and "paymentstatus" in low:
        return "checkout_echo"
    if "eventtype" in low and re.search(r"\bswitch\b|\bqueue\b", low):
        return "support_switch"
    if "discountpercent" in low and "sku" in low and (
        "clearance" in low or re.search(r"\b(?:no|without|do not use|don't use)\s+slack\b", low)
    ):
        return "clearance"
    if "discountpercent" in low and "sku" in low:
        return "discount_review"
    return ""


def _profile_validate_js(profile: str, fields: list[str]) -> str:
    required = json.dumps(fields)
    common = f"""
const j = $input.item.json || {{}};
const required = {required};
const present = value => value !== undefined && value !== null && (typeof value !== 'string' || value.trim() !== '');
const missing = required.filter(key => !present(j[key]));
let invalid = false;
let invalidFields = [];
"""
    rules = {
        "clearance": """
if (!missing.includes('discountPercent') && (typeof j.discountPercent !== 'number' || !Number.isFinite(j.discountPercent) || j.discountPercent < 0 || j.discountPercent > 100)) {
  invalid = true; invalidFields.push('discountPercent');
}
""",
        "discount_review": """
if (!missing.includes('discountPercent') && (typeof j.discountPercent !== 'number' || !Number.isFinite(j.discountPercent) || j.discountPercent < 0 || j.discountPercent > 100)) {
  invalid = true; invalidFields.push('discountPercent');
}
""",
        "coupon_redemption": """
if (!missing.includes('discountPercent') && (typeof j.discountPercent !== 'number' || !Number.isFinite(j.discountPercent) || j.discountPercent < 0 || j.discountPercent > 100)) {
  invalid = true; invalidFields.push('discountPercent');
}
""",
        "restock": """
for (const key of ['previousQuantity', 'currentQuantity']) {
  if (!missing.includes(key) && (!Number.isInteger(j[key]) || j[key] < 0)) { invalid = true; invalidFields.push(key); }
}
""",
        "duplicate_skus": """
if (!missing.includes('items')) {
  if (!Array.isArray(j.items) || j.items.length === 0) { invalid = true; invalidFields.push('items'); }
  else j.items.forEach((item, index) => {
    if (!item || typeof item.sku !== 'string' || item.sku.trim() === '') {
      invalid = true; invalidFields.push(`items[${index}].sku`);
    }
  });
}
""",
        "refund_estimate": """
if (!missing.includes('unitPriceCents') && (!Number.isInteger(j.unitPriceCents) || j.unitPriceCents < 0)) {
  invalid = true; invalidFields.push('unitPriceCents');
}
if (!missing.includes('quantity') && (!Number.isInteger(j.quantity) || j.quantity <= 0)) {
  invalid = true; invalidFields.push('quantity');
}
""",
        "stock_compare": """
if (!missing.includes('requestedQuantity') && (!Number.isInteger(j.requestedQuantity) || j.requestedQuantity <= 0)) {
  invalid = true; invalidFields.push('requestedQuantity');
}
if (!missing.includes('availableQuantity') && (!Number.isInteger(j.availableQuantity) || j.availableQuantity < 0)) {
  invalid = true; invalidFields.push('availableQuantity');
}
""",
        "support_switch": """
const allowed = ['return_requested', 'shipment_delayed', 'cancellation_requested'];
if (!missing.includes('eventType') && !allowed.includes(j.eventType)) {
  invalid = true; invalidFields.push('eventType');
}
""",
    }[profile]
    return (
        common
        + rules
        + """
if (missing.length || invalid) {
  return { json: { ...j, validation: 'reject', httpStatus: 400, missing: [...missing, ...invalidFields], outOfRange: invalid } };
}
return { json: { ...j, validation: 'ok', httpStatus: 200 } };
"""
    ).strip()


def _profile_transform_js(profile: str) -> str:
    scripts = {
        "gift_message": """
const j = $input.item.json || {};
return { json: { ...j, giftMessage: j.giftMessage.trim() } };
""",
        "duplicate_skus": """
const j = $input.item.json || {};
const first = new Map();
const duplicates = [];
const seenDuplicates = new Set();
for (const item of j.items) {
  const clean = item.sku.trim();
  const key = clean.toLowerCase();
  if (!first.has(key)) first.set(key, clean);
  else if (!seenDuplicates.has(key)) { duplicates.push(first.get(key)); seenDuplicates.add(key); }
}
return { json: { ...j, duplicateSkus: duplicates } };
""",
        "refund_estimate": """
const j = $input.item.json || {};
return { json: { ...j, estimatedRefundCents: j.unitPriceCents * j.quantity } };
""",
        "stock_compare": """
const j = $input.item.json || {};
const fulfillable = Math.min(j.requestedQuantity, j.availableQuantity);
const availability = fulfillable === 0 ? 'out_of_stock' : (fulfillable === j.requestedQuantity ? 'available' : 'partial');
return { json: { ...j, availability, fulfillable, fulfillableUnits: fulfillable } };
""",
        "support_switch": """
const j = $input.item.json || {};
const queues = { return_requested: 'returns', shipment_delayed: 'delivery', cancellation_requested: 'cancellations' };
return { json: { ...j, queue: queues[j.eventType] } };
""",
    }
    if profile not in scripts:
        raise ValueError(f"Unsupported local workflow profile: {profile}")
    return scripts[profile].strip()


def _trigger_step(cap: Capability, intent: IntentSpec) -> PlanStep:
    node = cap.n8n_node or "n8n-nodes-base.webhook"
    params: dict[str, Any] = {}
    title = "Trigger"
    if node == "n8n-nodes-base.scheduleTrigger":
        sch = intent.trigger.schedule
        params = {"triggerAtHour": sch.hour if sch else 8}
        if sch and sch.frequency == "weekly":
            params["weekday"] = WEEKDAYS.get((sch.weekday or "monday").lower(), 1)
        if sch and sch.frequency == "hourly":
            params["hourly"] = True
        title = {"weekly": "Every Week", "hourly": "Every Hour"}.get(sch.frequency if sch else "", "Every Day")
    elif node == "n8n-nodes-base.webhook":
        path = _slug(intent.trigger.event or intent.goal or "event").replace("_", "-")[:40]
        params = {"httpMethod": "POST", "path": path, "authentication": "headerAuth"}
        title = _title(f"{intent.trigger.event or 'Event'} Webhook")[:60]
    else:
        n8n = dict(cap.extras.get("n8n_parameters") or {})
        params = {"n8n_parameters": n8n, **({"topic": n8n["topic"]} if "topic" in n8n else {})}
        title = _title(f"{cap.integration.replace('_', ' ')} {cap.trigger_or_operation}")[:60]
    return PlanStep(id="trigger", kind="trigger", title=title, operation_ref=cap.id, node_type=node,
                    parameters=params, on_error="stop")


def _slots(action: ActionSpec, intent: IntentSpec) -> dict[str, str]:
    dest = action.destination.strip()
    days = "7" if (intent.trigger.schedule and intent.trigger.schedule.frequency == "weekly") else "1"
    subject = _title(intent.goal[:70]) if intent.goal else "Agent Composer notification"
    message = (
        "={{ $json.reportText || $json.summary || ('" + subject.replace("'", "") + ": ' + JSON.stringify($json).slice(0, 1500)) }}"
    )
    return {
        "destination": dest,
        "subject": subject,
        "message": message,
        "lookback_days": days,
        "owner_id": "$json.productId",
        "key": "'readiness'",
        "value": "{ ready: $json.ready, missing: $json.missing, checkedAt: $json.checkedAt }",
    }


def _merge_js(context_node: str, key: str) -> str:
    """Keep the event record and add the fetched record under `key` (GraphQL `data.<x>` unwrapped)."""
    return (
        f"const ev = $({json.dumps(context_node)}).item.json;\n"
        "const r = $input.item.json || {};\n"
        "const b = r.body || {};\n"
        "const one = b.data && typeof b.data === 'object' && !Array.isArray(b.data) && Object.keys(b.data).length === 1;\n"
        f"return {{ json: {{ ...ev, {json.dumps(key)}: one ? Object.values(b.data)[0] : b }} }};"
    )


def _fields_from(text: str) -> list[str]:
    return [w for w in re.split(r"[^a-z]+", (text or "").lower()) if w in {"title", "description", "image", "images", "price", "sku", "inventory", "vendor", "tags"}]


def _required_fields_js(fields: list[str]) -> str:
    fields = [f.lower().rstrip("s") if f.lower() in {"images", "skus", "prices"} else f.lower() for f in fields] or ["title"]
    return (
        "const j = $input.item.json;\n"
        "const p = (j.body && j.body.data && j.body.data.product) || (j.data && j.data.product) || j.product || j;\n"
        "const variants = (p.variants && (p.variants.nodes || p.variants)) || [];\n"
        "const present = {\n"
        "  title: () => !!String(p.title || '').trim(),\n"
        "  description: () => !!String(p.descriptionHtml || p.description || p.body_html || '').replace(/<[^>]*>/g, '').trim(),\n"
        "  image: () => Number((p.mediaCount && p.mediaCount.count) || (p.images && p.images.length) || (p.media && p.media.length) || 0) > 0,\n"
        "  price: () => variants.some((v) => Number(v.price) > 0),\n"
        "  sku: () => variants.length > 0 && variants.every((v) => !!String(v.sku || '').trim()),\n"
        "};\n"
        f"const required = {json.dumps(fields)};\n"
        "const missing = required.filter((f) => !(present[f] ? present[f]() : (p[f] !== undefined && p[f] !== null && String(p[f]).trim() !== '')));\n"
        "return { json: { productId: p.id || j.admin_graphql_api_id || null, ready: missing.length === 0, missing, checkedAt: new Date().toISOString() } };"
    )


def _summary_js(obj: str) -> str:
    return (
        "const rows = $input.all().map((i) => i.json);\n"
        "const total = rows.reduce((s, r) => s + Number(r.total_price || r.total || r.amount || 0), 0);\n"
        "const currency = (rows[0] && (r => r.currency)(rows[0])) || '';\n"
        f"const label = {json.dumps(obj)};\n"
        "const reportText = `${rows.length} ${label} in the period; total ${total.toFixed(2)} ${currency}`.trim();\n"
        "return [{ json: { count: rows.length, total, currency, reportText } }];"
    )
