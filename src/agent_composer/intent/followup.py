"""Interpret free-text clarification answers as structured plan changes."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_composer.intent.local_actions import local_action_verb
from agent_composer.intent.resolve import canonical_verb, find_integration, services_mentioned
from agent_composer.intent.schema import ActionSpec, ConversationState, IntentSpec, ServiceRef, Turn
from agent_composer.registry.loader import Registry

ChangeKind = Literal[
    "answer_field",
    "set_destination",
    "bind_operation",
    "change_service",
    "delegate_service",
    "remove_action",
    "remove_service",
    "add_contract",
    "revise_rule",
    "noop",
]


class FollowUpChange(BaseModel):
    kind: ChangeKind
    target_role: str = ""
    field: str = ""
    value: str = ""
    service_name: str | None = None
    operation_id: str | None = None
    reason: str = ""


class ApplyResult(BaseModel):
    intent: IntentSpec
    state: ConversationState
    changes: list[FollowUpChange] = Field(default_factory=list)
    applied: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)


_PLACEHOLDER_DEST = re.compile(
    r"\b([A-Z][A-Z0-9_]*(?:CHANNEL|DEST|WEBHOOK|URL|ID)[A-Z0-9_]*)\b"
)
_REMOVE_SERVICE = re.compile(
    r"\b(?:remove|drop|delete|without|no|don't use|do not use)\b.{0,40}?\b(custom rest|custom_rest|publish[- ]request|"
    r"medusa|shopify|slack|fluent|acme|loyalty|[\w][\w .-]{1,40})\b",
    re.I,
)
_SLACK_SEND = re.compile(
    r"slack\s*(?:→|->)?\s*message\s*(?:→|->)?\s*send|slack\.post_message|chat\.postMessage|post (?:a )?new message to a slack",
    re.I,
)


def action_role(action: ActionSpec, index: int) -> str:
    return f"action:{action.step_id or index}"


def assign_action_ids(intent: IntentSpec) -> None:
    used: set[str] = set()
    for index, action in enumerate(intent.actions):
        base = action.step_id or str(index)
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        action.step_id = candidate
        used.add(candidate)


def parse_followup(
    answer: str,
    *,
    question: str = "",
    missing: str = "",
    target_role: str = "",
    field: str = "",
    registry: Registry | None = None,
) -> list[FollowUpChange]:
    """Turn one free-text answer into zero or more structured changes."""
    text = (answer or "").strip()
    if not text:
        return []
    low = text.lower()
    changes: list[FollowUpChange] = []
    kind, _, inferred_role = missing.partition(":")
    field = field or (kind if kind in {"operation", "service", "destination", "contract", "trigger", "package"} else "")
    role = target_role or (inferred_role if inferred_role.startswith("action:") else "")
    notification_role = role or "action:notify"
    removal = re.search(r"\b(?:remove|drop|delete|skip|don't do|do not do|omit)\b", low)
    if role.startswith("action:") and (
        re.search(r"\b(?:this|that|the pending|the current)\s+(?:step|action|notification)\b", low)
        or re.search(r"\b(?:mismatch alert|notification)\b", low)
    ) and removal and not re.search(r"\b(?:instead|replace)\b", low):
        return [FollowUpChange(kind="remove_action", target_role=role)]
    if role.startswith("action:") and field in {"service", "operation"} and re.search(
        r"\b(?:choose|pick|select)\s+(?:any|one|for me|the best)\b", low
    ):
        return [FollowUpChange(kind="delegate_service", target_role=role)]

    # Remove a service / pending external step.
    for m in _REMOVE_SERVICE.finditer(text):
        name = m.group(1).strip()
        if name.lower() in {"webhook", "incoming webhook", "authenticated webhook"}:
            continue
        changes.append(
            FollowUpChange(
                kind="remove_service",
                target_role=role,
                field="service",
                value=name,
                service_name=name,
                reason=f"user asked to remove {name}",
            )
        )

    # Destination / placeholder channel.
    ph = _PLACEHOLDER_DEST.search(text)
    channel = re.search(r"#([a-z0-9][\w-]*)", text, re.I)
    email = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text)
    explicit_destination = ph or channel or email
    if not changes and (field == "destination" or (field in {"", "operation"} and explicit_destination)):
        dest = (
            ph.group(1)
            if ph
            else (f"#{channel.group(1)}" if channel else (email.group(0) if email else text[:120]))
        )
        changes.append(
            FollowUpChange(
                kind="set_destination",
                target_role=notification_role,
                field="destination",
                value=dest,
                reason="destination supplied in follow-up",
            )
        )

    # Bind verified operation (never match generic core.webhook just because the answer says "webhook").
    op_ids: list[str] = []
    removal_requested = any(change.kind == "remove_service" for change in changes)
    if registry is not None and not removal_requested:
        for cap in registry.capabilities.values():
            cid = cap.id.lower()
            if cid.startswith("core."):
                continue
            if re.search(rf"(?<![\w.]){re.escape(cid)}(?![\w.])", low):
                op_ids.append(cap.id)
            method = cap.method or cap.extras.get("api_method")
            path = cap.path or cap.extras.get("api_path")
            if method and path and re.search(
                rf"\b{re.escape(method.lower())}\s+(?:https?://[^/\s]+)?{re.escape(path.lower())}(?=$|[\s?.`])", low
            ):
                op_ids.append(cap.id)
        if _SLACK_SEND.search(text) and "slack.post_message" in registry.capabilities:
            op_ids.append("slack.post_message")
    if len(set(op_ids)) == 1:
        op = op_ids[0]
        changes.append(
            FollowUpChange(
                kind="bind_operation",
                target_role=role or ("action:notify" if op.startswith("slack.") else ""),
                field="operation",
                value=op,
                operation_id=op,
                reason="verified operation named in follow-up",
            )
        )
    if field == "service" and registry is not None and not changes:
        hits = list(dict.fromkeys(services_mentioned(registry, text)))
        if len(hits) == 1:
            changes.append(FollowUpChange(kind="change_service", target_role=role, service_name=hits[0]))

    # Explicit contract paste is handled by the API contract field; mark intent.
    if "openapi" in low or "capabilities:" in low or re.search(r"\bid:\s*\w+", text):
        changes.append(
            FollowUpChange(
                kind="add_contract",
                target_role=role,
                field="contract",
                value=text[:500],
                reason="answer looks like a contract fragment",
            )
        )

    # Business rule revision (threshold / keep webhook validation).
    if not changes and re.search(r"\b(?:greater than|less than|only when|threshold)\b", low):
        changes.append(
            FollowUpChange(
                kind="revise_rule",
                target_role=role,
                field="rule",
                value=text[:240],
                reason="business rule revised in follow-up",
            )
        )

    if not changes:
        changes.append(FollowUpChange(kind="noop", value=text[:120], reason="no structured change detected"))
    return changes


def apply_followups(
    intent: IntentSpec,
    state: ConversationState,
    registry: Registry,
) -> ApplyResult:
    """Apply all turn answers as structured changes; clear decisions for removed steps."""
    intent = intent.model_copy(deep=True)
    state = state.model_copy(deep=True)
    assign_action_ids(intent)
    applied: list[str] = []
    rejected: list[str] = []
    all_changes: list[FollowUpChange] = []

    for turn in state.turns:
        changes = parse_followup(
            turn.answer,
            question=turn.question,
            missing=turn.missing,
            target_role=turn.target_role,
            field=turn.field,
            registry=registry,
        )
        turn.applied = []
        all_changes.extend(changes)
        for ch in changes:
            ok, detail = _apply_one(intent, state, registry, ch, turn)
            if ok:
                applied.append(detail)
                turn.applied.append(detail)
            else:
                rejected.append(detail)

    # Drop empty/garbage actions left after removals.
    intent.actions = [
        a
        for a in intent.actions
        if a.verb.strip()
        and not (
            a.service.mode == "named"
            and (a.service.name or "").lower() in {"", "none", "n/a"}
        )
    ]
    return ApplyResult(intent=intent, state=state, changes=all_changes, applied=applied, rejected=rejected)


def _apply_one(
    intent: IntentSpec,
    state: ConversationState,
    registry: Registry,
    ch: FollowUpChange,
    turn: Turn,
) -> tuple[bool, str]:
    if ch.kind == "noop":
        return False, f"could not interpret answer as a plan change: {ch.value[:80]}"

    if ch.kind == "remove_action":
        targets = _target_actions(intent, ch.target_role)
        if len(targets) != 1:
            return False, "the action to remove could not be identified"
        intent.actions = [action for action in intent.actions if action is not targets[0]]
        state.decisions.pop(ch.target_role, None)
        return True, f"removed {ch.target_role}"

    if ch.kind == "remove_service":
        name = (ch.service_name or ch.value or "").strip()
        iid = find_integration(registry, name) if name else None
        aliases = {value for value in (name.lower(), (iid or "").lower(), name.lower().replace(" ", "_")) if value}
        if "custom rest" in name.lower() or "custom_rest" in name.lower():
            aliases.update({"custom_rest", "custom rest api", "custom rest"})
        if "publish" in name.lower():
            aliases.add("publish request")
        before = len(intent.actions)
        kept: list[ActionSpec] = []
        removed_roles: list[str] = []
        for i, a in enumerate(intent.actions):
            role = action_role(a, i)
            svc = (a.service.name or "").lower()
            hint = (a.operation_hint or "").lower()
            obj = (a.object or "").lower()
            hit = (
                svc in aliases
                or any(x in svc for x in aliases if x)
                or any(x in hint for x in aliases if len(x) > 3)
                or ("publish" in name.lower() and "publish" in obj)
                or (iid and find_integration(registry, a.service.name or "") == iid)
            )
            if hit and a.service.mode != "not_needed":
                removed_roles.append(role)
                continue
            kept.append(a)
        intent.actions = kept
        for role in list(state.decisions):
            if role in removed_roles or (
                state.decisions[role].integration
                and state.decisions[role].integration in aliases
            ):
                state.decisions.pop(role, None)
        # Clear asked questions that targeted removed roles.
        state.asked = [q for q in state.asked if not any(r in q for r in removed_roles)]
        if len(kept) < before or removed_roles:
            return True, f"removed service/actions for {name}"
        # Still treat as applied if user forbade inventing that service later.
        intent.constraints = list(dict.fromkeys([*intent.constraints, f"forbid:{name.lower()}"]))
        return (iid is not None, f"recorded forbid constraint for {name}")

    if ch.kind == "set_destination":
        targets = [
            a for a in _target_actions(intent, ch.target_role, prefer_notify=True)
            if a.kind == "notify" or canonical_verb(a.verb) == "notify"
        ]
        if not targets:
            # Older clients may add a notification with an unscoped destination answer.
            if ch.target_role != "action:notify" or any(canonical_verb(a.verb) == "notify" for a in intent.actions):
                return False, "could not identify the notification that needs this destination"
            intent.actions.append(
                ActionSpec(
                    verb="notify",
                    object="alert",
                    service=ServiceRef(mode="named", name="Slack")
                    if "slack" in (ch.value + turn.answer).lower() or ch.value.isupper()
                    else ServiceRef(mode="undecided"),
                    destination=ch.value,
                )
            )
            return True, f"added notify with destination {ch.value}"
        if len(targets) != 1:
            return False, "more than one notification could use this destination"
        targets[0].destination = ch.value
        return True, f"set destination={ch.value}"

    if ch.kind == "bind_operation":
        op = ch.operation_id or ch.value
        capability = registry.get_capability(op)
        if capability is None:
            return False, f"{op} is not a verified operation"
        targets = _target_actions(intent, ch.target_role, prefer_notify="slack" in op.lower())
        op_iid = capability.integration
        matching = [
            a for a in targets
            if local_action_verb(a) is None
            and a.service.mode != "not_needed"
            and (not op.startswith("slack.") or canonical_verb(a.verb) == "notify")
            and (not a.service.name or find_integration(registry, a.service.name) == op_iid)
        ]
        if len(matching) != 1:
            return False, f"could not uniquely bind operation {op} to the intended action"
        a = matching[0]
        a.service = ServiceRef(mode="named", name=registry.integrations[op_iid].get("display_name", op_iid))
        a.operation_hint = op
        role = next(action_role(item, i) for i, item in enumerate(intent.actions) if item is a)
        state.decisions.pop(role, None)
        if a.object.strip().lower() in {"", "a", "an", "the", "it", "notification"} and "mismatch" in (
            state.original_request + " " + turn.answer
        ).lower():
            a.object = "mismatch alert"
        return True, f"bound operation {op}"

    if ch.kind in {"change_service", "delegate_service"}:
        targets = _target_actions(intent, ch.target_role)
        if len(targets) != 1 or local_action_verb(targets[0]) is not None or targets[0].service.mode == "not_needed":
            return False, "the external action to change could not be identified"
        a = targets[0]
        name = ch.service_name
        a.service = ServiceRef(mode="delegated") if ch.kind == "delegate_service" else ServiceRef(mode="named", name=name)
        a.operation_hint = ""
        state.decisions.pop(ch.target_role, None)
        return True, f"changed service to {name or 'delegated choice'}"

    if ch.kind == "revise_rule":
        return False, "business rule revision needs replanning"

    if ch.kind == "add_contract":
        return False, "contract text needs loading and replanning"

    if ch.kind == "answer_field":
        if ch.field == "destination":
            return _apply_one(
                intent,
                state,
                registry,
                FollowUpChange(
                    kind="set_destination",
                    target_role=ch.target_role,
                    field="destination",
                    value=ch.value,
                ),
                turn,
            )
        if ch.field == "operation":
            return _apply_one(
                intent,
                state,
                registry,
                FollowUpChange(
                    kind="bind_operation",
                    target_role=ch.target_role,
                    field="operation",
                    value=ch.value,
                    operation_id=ch.value.split()[0],
                ),
                turn,
            )
        return True, f"recorded answer for {ch.field}"

    return False, f"unhandled change {ch.kind}"


def _target_actions(
    intent: IntentSpec, target_role: str, *, prefer_notify: bool = False
) -> list[ActionSpec]:
    if target_role.startswith("action:") and target_role != "action:notify":
        return [a for index, a in enumerate(intent.actions) if action_role(a, index) == target_role]
    if prefer_notify or target_role.endswith("notify"):
        notes = [a for a in intent.actions if a.verb.lower() in {"notify", "alert", "email", "send"}]
        return notes
    if intent.actions:
        # Prefer actions still missing operation/service over the first read.
        open_acts = [
            a
            for a in intent.actions
            if a.service.mode in {"undecided", "delegated"}
            or (a.verb.lower() in {"notify", "update", "create"} and not a.operation_hint)
        ]
        return open_acts or [a for a in intent.actions if a.service.mode != "not_needed"]
    return []


def forbid_integrations(intent: IntentSpec) -> set[str]:
    out: set[str] = set()
    for c in intent.constraints:
        if c.startswith("forbid:"):
            out.add(c.split(":", 1)[1].strip().lower().replace(" ", "_"))
    return out
