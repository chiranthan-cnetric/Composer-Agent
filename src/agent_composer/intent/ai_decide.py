"""General assumptions for generation_mode=ai_decide (any layman prompt)."""

from __future__ import annotations

import re

from agent_composer.intent.resolve import SERVICE_TAKING_VERBS, canonical_verb
from agent_composer.intent.schema import ActionSpec, IntentSpec, ServiceRef, TriggerSpec

_NUMERIC_THRESHOLD = re.compile(
    r"(?:flagged_if_gt:|greater than\s*|more than\s*|>\s*|over\s*)(\d+(?:\.\d+)?)",
    re.I,
)
_SOFT_BRANCH = re.compile(
    r"\b(big|low|high|vip|eligible|possible|ready|risk|abandoned|failed|missing)\b",
    re.I,
)
_SLACK_CHANNEL = re.compile(r"#([A-Za-z0-9_-]+)")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def prepare_intent(intent: IntentSpec, request: str) -> IntentSpec:
    """Promote undecided services, placeholders, and soft rules so compile can finish."""
    from agent_composer.intent.compile import _profile_from_text
    from agent_composer.intent.local_actions import requests_webhook_response

    out = intent.model_copy(deep=True)
    out.constraints = list(dict.fromkeys([*out.constraints, "delegated"]))
    profile = _profile_from_text(request)
    webhook_reply = requests_webhook_response(request)
    # Known local webhook field sets — used when the model skips validate / misuses fail.
    profile_fields = {
        "checkout_echo": ["checkoutId", "cartId", "paymentStatus"],
        "gift_message": ["orderRef", "giftMessage"],
        "refund_estimate": ["orderId", "unitPriceCents", "quantity"],
        "restock": ["sku", "previousQuantity", "currentQuantity"],
    }
    kept: list[ActionSpec] = []
    for action in out.actions:
        a = action.model_copy(deep=True)
        verb = _verb(a)
        # Truncate runaway model "thinking" dumped into labels (seen with 9b).
        if a.label and len(a.label) > 100:
            a.label = a.label[:97].rstrip() + "…"
        if a.details and len(a.details) > 240:
            a.details = a.details[:237].rstrip() + "…"
        # "sync" is not a compile verb — treat as upsert/update.
        if (a.verb or "").lower().strip() == "sync":
            a.verb = "upsert"
            verb = "upsert"
        # fail is a terminal plan kind — chaining fail→respond leaves respond unreachable.
        # Webhook 400s are validate+Respond Invalid, not Stop-and-Error.
        if verb == "fail" and webhook_reply:
            continue
        # Empty-object external reads are compile poison ("read ").
        if verb in SERVICE_TAKING_VERBS and verb != "notify" and not (a.object or "").strip():
            continue
        if verb in SERVICE_TAKING_VERBS and a.service.mode in {"undecided", ""}:
            a.service = ServiceRef(mode="delegated", name=None)
        if a.service.mode == "named" and (a.service.name or "").strip().lower() in {
            "unknown service",
            "unknown",
            "a service",
            "the service",
            "our system",
            "the system",
        }:
            a.service = ServiceRef(mode="delegated", name=None)
        if verb == "notify":
            a = _normalize_notify(a, request)
        if verb == "classify":
            # Named local profiles beat generic "greater than N" threshold rewriting.
            if profile == "restock":
                a.details = "profile:restock"
                a.kind = a.kind or "branch"
            else:
                blob = f"{a.details} {a.label} {request}"
                if not _NUMERIC_THRESHOLD.search(blob):
                    if _SOFT_BRANCH.search(blob):
                        # Soft business language → placeholder numeric rule (rebind after import).
                        a.details = ((a.details or "").strip() + " flagged_if_gt:0").strip()
                    else:
                        # Drop unusable classify rather than hard-fail the whole graph.
                        continue
        if verb == "transform" and profile and "profile:" not in (a.details or "").lower():
            a.details = f"profile:{profile}"
        if verb == "respond":
            a.kind = "respond"
            # Keep labels short so fail-heuristics cannot reclassify respond steps.
            if a.label and re.search(r"\b(?:400|fail|invalid)\b", a.label, re.I):
                a.label = "Respond to webhook"
        if verb == "validate" and profile in profile_fields and not a.required_fields:
            a.required_fields = list(profile_fields[profile])
            if "profile:" not in (a.details or "").lower():
                a.details = ((a.details or "").strip() + f" profile:{profile}").strip()
        kept.append(a)
    if not kept:
        # Minimal useful automation: accept a webhook and acknowledge.
        kept = [
            ActionSpec(
                verb="extract",
                object="webhook body",
                service=ServiceRef(mode="not_needed"),
                kind="local",
                label="Read webhook body",
            ),
            ActionSpec(
                verb="respond",
                object="webhook",
                service=ServiceRef(mode="not_needed"),
                kind="respond",
                label="Acknowledge webhook",
                details="status ok",
            ),
        ]
        if out.trigger.kind in {"unknown", ""}:
            out.trigger.kind = "event"
    # Never drop a requested Slack/email ping when the model emitted empty reads / bad ops.
    if not any(_verb(a) == "notify" for a in kept):
        injected = _notify_from_request(request)
        if injected is not None:
            # Prefer extract → notify over bare respond-only graphs.
            without_respond = [a for a in kept if _verb(a) != "respond"]
            kept = (without_respond or kept) + [injected]
    # Schedule digests: drop unverified generic "read records" so summarize/notify can compile.
    if out.trigger.kind == "schedule":
        cleaned: list[ActionSpec] = []
        for a in kept:
            if _verb(a) == "read" and (a.object or "").strip().lower() in {"records", "record", ""}:
                if a.service.mode in {"delegated", "undecided", ""}:
                    continue
            cleaned.append(a)
        if any(_verb(a) == "summarize" for a in cleaned):
            kept = cleaned
            if not any(_verb(a) == "notify" for a in kept):
                injected = _notify_from_request(request)
                kept.append(
                    injected
                    or ActionSpec(
                        verb="notify",
                        object="report digest",
                        service=ServiceRef(mode="delegated"),
                        kind="notify",
                        destination="PLACEHOLDER_CHANNEL_ID",
                    )
                )
    # Live models often skip the compute step; inject profile transforms before respond.
    transform_profiles = {
        "gift_message",
        "refund_estimate",
        "duplicate_skus",
        "stock_compare",
        "support_switch",
    }
    if profile in transform_profiles and not any(_verb(a) == "transform" for a in kept):
        transform = ActionSpec(
            verb="transform",
            object=profile.replace("_", " "),
            service=ServiceRef(mode="not_needed"),
            kind="local",
            label=f"Apply {profile} transform",
            details=f"profile:{profile}",
        )
        insert_at = next((i for i, a in enumerate(kept) if _verb(a) == "respond"), len(kept))
        kept.insert(insert_at, transform)
    if profile == "restock" and not any(_verb(a) == "classify" for a in kept):
        classify = ActionSpec(
            verb="classify",
            object="restock",
            service=ServiceRef(mode="not_needed"),
            kind="branch",
            label="Classify restock",
            details="profile:restock",
        )
        insert_at = next((i for i, a in enumerate(kept) if _verb(a) == "respond"), len(kept))
        kept.insert(insert_at, classify)
    # Ensure extract → validate → (transform/classify) → respond for known local webhooks.
    if webhook_reply and profile in profile_fields:
        fields = profile_fields[profile]
        if not any(_verb(a) == "extract" for a in kept):
            kept.insert(
                0,
                ActionSpec(
                    verb="extract",
                    object="webhook body",
                    service=ServiceRef(mode="not_needed"),
                    kind="local",
                    label="Read webhook body",
                ),
            )
        if not any(_verb(a) == "validate" for a in kept):
            validate = ActionSpec(
                verb="validate",
                object="payload",
                service=ServiceRef(mode="not_needed"),
                kind="local",
                label="Validate payload",
                details=f"profile:{profile}",
                required_fields=fields,
            )
            insert_at = next(
                (
                    i
                    for i, a in enumerate(kept)
                    if _verb(a) in {"transform", "classify", "respond"}
                ),
                len(kept),
            )
            kept.insert(insert_at, validate)
        if not any(_verb(a) == "respond" for a in kept):
            kept.append(
                ActionSpec(
                    verb="respond",
                    object="webhook",
                    service=ServiceRef(mode="not_needed"),
                    kind="respond",
                    label="Respond to webhook",
                )
            )
    out.actions = kept
    return out


def _normalize_notify(action: ActionSpec, request: str) -> ActionSpec:
    a = action.model_copy(deep=True)
    low = f"{request} {a.details} {a.label}".lower()
    channel = _SLACK_CHANNEL.search(request)
    email = _EMAIL.search(request)
    if "slack" in low or channel:
        a.service = ServiceRef(mode="named", name="Slack")
        if channel and not (a.destination or "").strip():
            a.destination = f"#{channel.group(1)}"
        elif not (a.destination or "").strip():
            a.destination = "PLACEHOLDER_CHANNEL_ID"
        elif (a.destination or "").strip() and not a.destination.startswith("#") and not a.destination.startswith("PLACEHOLDER"):
            # Heuristic often stores channel without '#'.
            if re.fullmatch(r"[A-Za-z0-9_-]+", a.destination.strip()):
                a.destination = f"#{a.destination.strip()}"
    elif "email" in low or email or "smtp" in low:
        a.service = ServiceRef(mode="named", name="Email (SMTP)")
        if email and not (a.destination or "").strip():
            a.destination = email.group(0)
        elif not (a.destination or "").strip():
            a.destination = "PLACEHOLDER_EMAIL"
    elif not (a.destination or "").strip():
        a.destination = "PLACEHOLDER_CHANNEL_ID"
    a.kind = a.kind or "notify"
    return a


def _notify_from_request(request: str) -> ActionSpec | None:
    """Recover notify when the user clearly asked to ping Slack/email but actions were stripped."""
    low = request.lower()
    # Negations like "do not notify Slack" / "no Slack" must not invent a notify step.
    if re.search(
        r"\b(?:no|without|do not use|don't use)\s+slack\b|"
        r"\bdo not notify\b|\bdon'?t notify\b|\bno\s+slack\b|"
        r"\bwithout\s+(?:any\s+)?(?:slack|notification)",
        low,
    ):
        return None
    channel = _SLACK_CHANNEL.search(request)
    email = _EMAIL.search(request)
    wants_slack = bool(channel) or bool(re.search(r"(?<![\w-])slack(?![\w-])", low))
    wants_email = bool(email) or bool(re.search(r"\b(e-?mail|smtp)\b", low))
    wants_notify = bool(
        re.search(
            r"\b(ping|notify|notification|alert|tell|message|post|send)\b",
            low,
        )
    ) or wants_slack or wants_email
    if not wants_notify or not (wants_slack or wants_email):
        return None
    if wants_slack:
        dest = f"#{channel.group(1)}" if channel else "PLACEHOLDER_CHANNEL_ID"
        return ActionSpec(
            verb="notify",
            object="ops" if channel else "notification",
            service=ServiceRef(mode="named", name="Slack"),
            kind="notify",
            destination=dest,
            label="Notify Slack",
        )
    dest = email.group(0) if email else "PLACEHOLDER_EMAIL"
    return ActionSpec(
        verb="notify",
        object="notification",
        service=ServiceRef(mode="named", name="Email (SMTP)"),
        kind="notify",
        destination=dest,
        label="Send email",
    )


def force_webhook_trigger(intent: IntentSpec) -> IntentSpec:
    """Use core webhook when a named platform has no verified inbound event."""
    out = intent.model_copy(deep=True)
    out.trigger = TriggerSpec(
        kind="event",
        event=out.trigger.event or out.trigger.object or "incoming event",
        object=out.trigger.object or "payload",
        service=ServiceRef(mode="named", name="core"),
    )
    return out


def drop_actions_for_roles(intent: IntentSpec, roles: set[str]) -> IntentSpec:
    """Remove actions whose compile roles failed; keep a workable remainder."""
    out = intent.model_copy(deep=True)
    kept: list[ActionSpec] = []
    for index, action in enumerate(out.actions):
        role = f"action:{action.step_id or index}"
        if role in roles:
            continue
        kept.append(action)
    if not kept:
        return prepare_intent(
            IntentSpec(
                goal=out.goal,
                trigger=out.trigger,
                actions=[],
                checks=out.checks,
                constraints=out.constraints,
            ),
            out.goal or "",
        )
    out.actions = kept
    return out


def _verb(action: ActionSpec) -> str:
    try:
        return canonical_verb(action.verb)
    except Exception:
        return (action.verb or "").lower().strip()
