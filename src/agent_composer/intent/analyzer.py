"""Request understanding: a live Ollama model or a deterministic stub with the same output type."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any

from agent_composer.intent.resolve import find_integration, services_mentioned
from agent_composer.intent.schema import (
    ActionSpec,
    ConversationState,
    IntentResponse,
    IntentSpec,
    ModelCall,
    PlannerClarification,
    ScheduleSpec,
    ServiceRef,
    TriggerSpec,
)
from agent_composer.registry.loader import Registry

DELEGATION_RE = re.compile(
    r"\b(choose|pick|select|recommend)\b[^.]{0,30}\b(any|a|the best|best|one|suitable|appropriate)\b[^.]{0,25}"
    r"\b(service|tool|option|provider|platform|one)\b|\byou (choose|pick|decide)\b|\bwhatever (works|is best)\b|"
    r"\bany service\b|\bbest option\b|\bup to you\b",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
SLACK_RE = re.compile(r"(?<![\w&])#([a-z0-9][\w-]*)", re.IGNORECASE)
OBJECTS = ["product", "order", "customer", "inventory", "catalog", "report", "shipment", "member", "points", "record"]
WEEKDAY_RE = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b", re.I)


def delegates_choice(text: str) -> bool:
    return bool(DELEGATION_RE.search(text)) or bool(re.search(r"\bwith a free tier\b|\bfree[- ]tier\b", text, re.I) and re.search(r"\bchoose|pick|select|any\b", text, re.I))


def constraints_from(text: str) -> list[str]:
    low = text.lower()
    out = []
    if re.search(r"free[- ]tier|free plan|\bfree\b", low):
        out.append("free_tier")
    if re.search(r"self[- ]host", low):
        out.append("self_hosted")
    if re.search(r"easy|simple (to )?set ?up|quick to set up", low):
        out.append("easy_setup")
    m = re.search(r"(?:we (?:already )?use|our stack is|existing stack[: ]+)\s+([\w .]+)", low)
    if m:
        out.append("existing_stack:" + m.group(1).strip())
    return out


def _conversation_text(state: ConversationState) -> str:
    return "\n".join([state.original_request, *[t.answer for t in state.turns]])


# --------------------------------------------------------------------------- stub
class HeuristicAnalyzer:
    """Deterministic request parser used as the stub model in tests and offline runs."""

    name = "stub"

    def __init__(self, generation_mode: str = "detailed") -> None:
        self.last_call: ModelCall | None = None
        self.generation_mode = generation_mode if generation_mode in {"detailed", "ai_decide"} else "detailed"

    def analyze(self, state: ConversationState, registry: Registry, feedback: list[str] | None = None):
        t0 = time.perf_counter()
        result = self._analyze(state, registry)
        self.last_call = ModelCall(
            analyzer="stub", model="heuristic", duration_ms=round((time.perf_counter() - t0) * 1000),
            result_type=result.result_type,
            response_sha=hashlib.sha256(result.model_dump_json().encode()).hexdigest()[:16],
        )
        return result

    def _analyze(self, state: ConversationState, registry: Registry) -> IntentSpec | PlannerClarification:
        text = _conversation_text(state)
        low = text.lower()
        delegated = delegates_choice(text)
        mentioned = services_mentioned(registry, text)
        unknown = _unknown_named_service(state.original_request, registry)

        # User explicitly asked for a private API contract — ask before any local stub.
        asks_for_contract = bool(
            re.search(
                r"\bask me\b|\bhaven'?t (?:provided|supplied)\b|\bapi documentation\b|"
                r"\bwithout guessing\b|\bmissing (?:api )?contract\b",
                low,
            )
        )
        if asks_for_contract and (
            unknown
            or re.search(r"\binternal service\b|\bprivate (?:service|api|system)\b", low)
        ):
            label = unknown or "your internal service"
            return PlannerClarification(
                question=(
                    f"{label} isn't in the verified registry, so I can't confirm its endpoints or auth. "
                    f"Can you provide its API contract (OpenAPI JSON or contract YAML) for the create-claim step?"
                ),
                affects=f"the create/write step targeting {label}",
                missing=f"contract:{label}",
            )

        # Webhook payload workflows are local-first: do not invent Custom REST / product reads.
        local_intent = _analyze_webhook_local(state, registry, text, low)
        if local_intent is not None:
            return local_intent

        trigger = _parse_trigger(state.original_request, low, registry)
        actions: list[ActionSpec] = []
        checks = [f for f in ["title", "description", "image", "price", "sku"] if re.search(rf"\b{f}s?\b", low)]
        commerce = [m for m in mentioned if "commerce_platform" in registry.integrations[m].get("categories", [])]
        local = [i for i, meta in registry.integrations.items() if meta.get("user_supplied")]

        def svc(clause: str, fallback: list[str] | None = None) -> ServiceRef:
            names = [n for n in services_mentioned(registry, clause)
                     if "notification" not in registry.integrations[n].get("categories", [])]
            if names:
                return ServiceRef(mode="named", name=registry.integrations[names[-1]]["display_name"])
            if delegated:
                return ServiceRef(mode="delegated")
            for f in fallback or []:
                return ServiceRef(mode="named", name=registry.integrations[f]["display_name"])
            return ServiceRef(mode="undecided")

        hint_read = "product query" if re.search(r"product query|productquery", low) else ""
        hint_write = "metafieldsSet" if "metafieldsset" in low or "metafield" in low else ""
        # Apply operation ids from clarification answers onto later notify/update actions.
        answer_text = " ".join(t.answer for t in state.turns)

        # Answers refine the request, so parse request clauses first, then answer clauses.
        body = re.sub(r"^\s*(?:when(?:ever)?|every)\b[^,]*,\s*", "", state.original_request, flags=re.I)
        clauses = [c.strip() for c in re.split(r"[.;]|,\s*then\b|\bthen\b|,\s*and\b", body) if c.strip()]
        for clause in clauses:
            cl = clause.lower()
            if re.search(
                r"readiness|ready to publish|before (we )?publish|decide whether|"
                r"check(?:ed)?(?:\s+\w+){0,3}\s+(?:for\s+)?(?:missing|product)|"
                r"check (the )?product|compare .+product|missing (?:title|image|price|sku)",
                cl,
            ):
                # Explicit dual-catalog reads (Medusa + Shopify) before a shared check/compare.
                if re.search(r"\bmedusa\b", cl) and not any(
                    a.verb == "read" and a.object == "product" and (a.service.name or "").lower().startswith("medusa")
                    for a in actions
                ):
                    actions.append(ActionSpec(
                        verb="read", object="product",
                        service=ServiceRef(mode="named", name="Medusa"),
                        operation_hint="Product → Get",
                    ))
                if re.search(r"\bshopify\b", cl) and not any(
                    a.verb == "read" and a.object == "product" and "shopify" in (a.service.name or "").lower()
                    for a in actions
                ):
                    actions.append(ActionSpec(
                        verb="read", object="product",
                        service=ServiceRef(mode="named", name="Shopify Plus"),
                        operation_hint="product query",
                    ))
                if not any(a.verb == "read" and a.object == "product" for a in actions):
                    actions.append(ActionSpec(verb="read", object="product", service=svc(clause, commerce), operation_hint=hint_read))
                if not any(a.verb == "check" for a in actions):
                    actions.append(ActionSpec(verb="check", object="product", service=ServiceRef(mode="not_needed"),
                                              details=", ".join(checks) or "compare readiness"))
            elif re.search(r"\b(read|fetch|load|get)\b.*\bproduct|\bread it\b", cl) and not re.search(r"order", cl):
                if re.search(r"\bmedusa\b", cl):
                    actions.append(ActionSpec(
                        verb="read", object="product",
                        service=ServiceRef(mode="named", name="Medusa"),
                        operation_hint="Product → Get",
                    ))
                elif re.search(r"\bshopify\b", cl):
                    actions.append(ActionSpec(
                        verb="read", object="product",
                        service=ServiceRef(mode="named", name="Shopify Plus"),
                        operation_hint=hint_read or "product query",
                    ))
                else:
                    actions.append(ActionSpec(verb="read", object="product", service=svc(clause, commerce), operation_hint=hint_read))
            if re.search(r"\bsummar", cl):
                obj = "product" if "product" in cl else ("orders" if "order" in cl else "records")
                actions.append(ActionSpec(verb="summarize", object=obj, service=ServiceRef(mode="not_needed")))
            if re.search(r"\b(save|store|write|record|flag|update)\b.*\bpublish[- ]request", cl) or re.search(
                r"put\s+/publish-requests|save (the )?result using .+publish", cl
            ):
                ref = svc(clause, local or commerce)
                actions.append(ActionSpec(
                    verb="update", object="publish request", service=ref,
                    operation_hint="PUT /publish-requests/{requestId}" if "publish-request" in cl or "publish request" in cl else "",
                ))
            elif re.search(r"\b(save|store|write|record|flag)\b.*\b(on|to) (the )?product|metafield", cl):
                actions.append(ActionSpec(verb="update", object="product", service=svc(clause, commerce), operation_hint=hint_write))
            if re.search(r"search index|\bindex\b|\bupsert\b", cl):
                if (
                    re.search(r"\b(?:update|upsert|sync|index)\b", cl)
                    and not any(a.object == "product search index" for a in actions)
                ):
                    search_services = [i for i in mentioned if "search_index" in registry.integrations[i].get("categories", [])]
                    if len(search_services) == 1:
                        ref = ServiceRef(mode="named", name=search_services[0])
                    else:
                        ref = ServiceRef(mode="delegated" if delegated else "undecided")
                    actions.append(ActionSpec(verb="upsert", object="product search index", service=ref))
                continue
            m_create = re.search(r"\bcreate (?:it|an? order|the order)\b(?: in ([\w .]+))?", clause, re.I)
            if m_create and "customer" not in cl:
                target = (m_create.group(1) or "").strip()
                ref = ServiceRef(mode="named", name=target) if target else svc(clause)
                if re.search(r"private service|local contract|custom contract|our api|my api", low) and local:
                    ref = ServiceRef(mode="named", name=local[0])
                actions.append(ActionSpec(verb="create", object="order", service=ref))
                continue
            if re.search(r"\bextract\b", cl):
                actions.append(ActionSpec(verb="extract", object="order reference", service=ServiceRef(mode="not_needed")))
                continue
            if re.search(r"\breport\b|\bsummary\b|\bsummar|catalog report", cl) and trigger.kind == "schedule":
                obj = "orders" if "order" in cl else ("catalog" if "catalog" in cl else "records")
                # External read only when a concrete commerce/API source is named; else local digest.
                src = svc(clause, commerce)
                if src.mode == "named" or (src.mode == "delegated" and commerce):
                    if src.mode == "delegated" and commerce:
                        src = ServiceRef(
                            mode="named",
                            name=registry.integrations[commerce[0]]["display_name"],
                        )
                    actions.append(ActionSpec(verb="read", object=obj if obj != "catalog" else "product", service=src))
                actions.append(ActionSpec(verb="summarize", object=obj, service=ServiceRef(mode="not_needed")))
                decide = self.generation_mode == "ai_decide"
                if not any(a.verb == "notify" for a in actions):
                    actions.append(ActionSpec(
                        verb="notify",
                        object="report digest",
                        service=ServiceRef(mode="delegated" if delegated or decide else "undecided"),
                        kind="notify",
                        destination="PLACEHOLDER_CHANNEL_ID" if (delegated or decide) else "",
                    ))
            if re.search(
                r"\b(notify|notification|alert|ping|tell|email|e-mail|"
                r"send (a |the )?(message|report)|slack)\b|#[A-Za-z0-9_-]+",
                cl,
            ):
                note = _notify_action(clause, text, registry, delegated, svc)
                actions.append(note)
                continue
            m_gen = re.search(r"\b(add|award|give|credit|update|record|post|delete|remove|send|push|forward)\b\s+(?:\w+\s+){0,2}?(points|order|customer|member|product|inventory|stock|record|it)s?\b", cl)
            names = [n for n in services_mentioned(registry, clause) if n not in commerce or not trigger.service.name]
            target_unknown = unknown if unknown and unknown.lower() in cl else None
            if m_gen and (names or local or target_unknown):
                if target_unknown and not names:
                    ref = ServiceRef(mode="named", name=target_unknown)
                else:
                    ref = svc(clause) if names else ServiceRef(mode="named", name=local[0])
                obj = trigger.object or "record" if m_gen.group(2) == "it" else m_gen.group(2)
                verb = "create" if m_gen.group(1) in {"send", "push", "forward"} else m_gen.group(1)
                actions.append(ActionSpec(verb=verb, object=obj, service=ref))
        if answer_text and not any(a.verb == "notify" for a in actions) and re.search(r"\b(email|slack|notify)\b", answer_text, re.I) and "notif" in low:
            actions.append(_notify_action(answer_text, text, registry, delegated, svc))
        # Layman product QA: "checked for missing title/image/price before we publish".
        # Do not treat "missing product ID" validation on an upsert flow as readiness.
        if (
            checks
            and commerce
            and not any(a.verb in {"check", "read"} and a.object == "product" for a in actions)
            and not any(a.verb in {"upsert", "update", "create"} for a in actions)
            and re.search(
                r"before (we )?publish|readiness|ready to publish|"
                r"checked for missing|missing (?:title|image|price|sku|description)",
                low,
            )
        ):
            actions.append(ActionSpec(
                verb="read", object="product",
                service=ServiceRef(mode="named", name=registry.integrations[commerce[0]]["display_name"]),
                operation_hint=hint_read or "product query",
            ))
            actions.append(ActionSpec(
                verb="check", object="product",
                service=ServiceRef(mode="not_needed"),
                details=", ".join(checks),
            ))
            if trigger.kind == "unknown":
                trigger.kind = "event"
                trigger.event = trigger.event or "product updated"
                trigger.object = trigger.object or "product"
                if trigger.service.mode in {"undecided", ""}:
                    trigger.service = ServiceRef(
                        mode="named",
                        name=registry.integrations[commerce[0]]["display_name"],
                    )
        # Layman notify: "ping #ops on Slack" / "tell support on Slack".
        forbids_slack = bool(
            re.search(
                r"\b(?:no|without|do not use|don't use)\s+slack\b|"
                r"\bdo not notify(?:\s+via)?\s+slack\b|"
                r"\bdon'?t notify(?:\s+via)?\s+slack\b|"
                r"\bno\s+slack\b",
                low,
            )
        )
        if (
            not forbids_slack
            and not any(a.verb == "notify" for a in actions)
            and re.search(r"\b(slack|ping|notify|alert|tell)\b|#[A-Za-z0-9_-]+", low)
            and re.search(r"\b(slack|email|e-mail|notify|ping|alert|tell|#)\b", low)
        ):
            if re.search(r"\bslack\b|#[A-Za-z0-9_-]+|\bemail\b|\be-mail\b", low):
                actions.append(_notify_action(state.original_request, text, registry, delegated, svc))
        # Layman cancel → webhook + optional Slack (no verified refund op in catalog).
        if re.search(r"\bcancel", low) and "order" in low and trigger.kind == "unknown":
            trigger = TriggerSpec(
                kind="event",
                event="order cancelled",
                object="order",
                service=ServiceRef(mode="undecided"),
            )
            if not any(a.verb == "extract" for a in actions):
                actions.insert(
                    0,
                    ActionSpec(
                        verb="extract",
                        object="webhook body",
                        service=ServiceRef(mode="not_needed"),
                        kind="local",
                    ),
                )
        if re.search(r"\bteleport\b|\binvent", low) and not actions:
            actions.append(ActionSpec(verb="teleport", object="order",
                                      service=ServiceRef(mode="named", name=unknown or "unknown service")))
        if re.search(r"\bsync\b", low) and not actions:
            actions.append(ActionSpec(verb="sync", object="order", service=ServiceRef(mode="undecided")))

        if unknown and not any(a.service.mode == "named" and a.service.name == unknown for a in actions):
            for a in actions:
                if a.service.mode in {"undecided", "named"} and a.verb in {"teleport", "create", "sync"}:
                    a.service = ServiceRef(mode="named", name=unknown)

        # --- clarifications only for material decisions with no safe default ---
        ai_decide = self.generation_mode == "ai_decide"
        if not actions and trigger.kind in {"unknown", "event"} and not trigger.service.name:
            if ai_decide:
                actions = [
                    ActionSpec(
                        verb="extract", object="webhook body",
                        service=ServiceRef(mode="not_needed"), kind="local",
                    ),
                    ActionSpec(
                        verb="respond", object="webhook",
                        service=ServiceRef(mode="not_needed"), kind="respond",
                        details="status ok",
                    ),
                ]
                trigger.kind = "event"
            else:
                return PlannerClarification(
                    question="What should this workflow do, and what should start it (an event, a schedule, or a webhook)?",
                    affects="the trigger and every action node", missing="trigger")
        sync = next((a for a in actions if a.verb == "sync"), None)
        if sync and sync.service.mode == "undecided":
            if ai_decide:
                sync.verb = "upsert"
                sync.service = ServiceRef(mode="delegated")
            else:
                return PlannerClarification(
                    question="Which system is the source of the orders, and which system should receive them?",
                    affects="the trigger node and the destination API calls", missing="service")
        notify = next((a for a in actions if a.verb == "notify"), None)
        if notify and notify.service.mode in {"undecided", "delegated"} and not notify.destination:
            if ai_decide:
                notify.service = ServiceRef(mode="delegated")
                notify.destination = "PLACEHOLDER_CHANNEL_ID"
            else:
                return PlannerClarification(
                    question="Where should the notification go — an email address or a Slack channel?",
                    affects="the destination node, its credential, and the message format", missing="destination")
        for a in actions:
            if ai_decide and a.service.mode == "undecided" and a.verb not in {"extract", "validate", "classify", "respond", "check", "summarize", "fail"}:
                a.service = ServiceRef(mode="delegated")
        return IntentSpec(goal=_goal(state.original_request), trigger=trigger, actions=actions, checks=checks,
                          constraints=constraints_from(text) + (["delegated"] if delegated or ai_decide else []))


def _notify_action(clause: str, text: str, registry: Registry, delegated: bool, svc) -> ActionSpec:
    email = EMAIL_RE.search(text)
    slack = SLACK_RE.search(text)
    dest = email.group(0) if email else (f"#{slack.group(1)}" if slack else "")
    # A service is the channel only when named as one ("through/via/using X"), not when it is the data source.
    channel = re.search(r"\b(?:through|via|using|with|in)\s+((?:[A-Z][\w.]*\s?){1,3})", clause)
    named = [n for n in services_mentioned(registry, channel.group(1))] if channel else []
    named = [n for n in named if "notification" not in registry.integrations[n].get("categories", [])]
    if named:
        ref = ServiceRef(mode="named", name=registry.integrations[named[-1]]["display_name"])
    elif email or re.search(r"\b(e-?mail)\b", text, re.I):
        ref = ServiceRef(mode="named", name="email")
    elif slack or "slack" in text.lower():
        ref = ServiceRef(mode="named", name="Slack")
    elif delegated:
        ref = ServiceRef(mode="delegated")
    else:
        ref = ServiceRef(mode="undecided")
    # Prefer a business description ("mismatch alert") over articles ("a") or channel names.
    cl = clause.lower()
    if "report" in cl:
        obj = "report"
    else:
        m = re.search(
            r"\bnotify\s+(?:an?\s+|the\s+)?(?:slack\s+|email\s+)?(.+?)(?:\s+to\s+#|\s+to\s+\S+@|\s+via\s+|\s+through\s+|$)",
            clause,
            re.I,
        )
        obj = (m.group(1).strip(" .,;:") if m else "") or "notification"
        obj = re.sub(r"^(an?|the)\s+", "", obj, flags=re.I).strip() or "notification"
    return ActionSpec(verb="notify", object=obj, service=ref, destination=dest)


def _goal(text: str) -> str:
    """Keep the full first sentence — sticky note / plan summary must not mid-word clip."""
    first = re.split(r"(?<=[.!?])\s", text.strip())[0]
    return first.rstrip(".").strip()


def _analyze_webhook_local(
    state: ConversationState, registry: Registry, text: str, low: str
) -> IntentSpec | PlannerClarification | None:
    """Authenticated webhook that already carries the payload — local validate/branch/respond."""
    req = state.original_request.lower()
    # Human phrasing varies: webhook / authenticated POST body / receives / incoming / …
    inbound = bool(
        re.search(
            r"\bwebhook\b|"
            r"\breceives?\b|\bincoming\b|\bdelivers?\b|\bthrough an authenticated webhook\b|"
            r"\bthrough (?:a |an )?(?:authenticated )?(?:post )?webhook\b|"
            r"\bon an (?:authenticated )?webhook\b|\bvia (?:an )?(?:authenticated )?webhook\b|"
            r"\btakes?\b.{0,60}\bwebhook\b|\bwebhook\s*\(|"
            r"\bwebhook\b.{0,30}\b(?:gets?|receives?|accepts?|sends?)\b|"
            r"\bto an? (?:authenticated )?(?:post )?webhook\b|\bsends?\b.{0,80}\bwebhook\b|"
            r"\b(?:an?\s+)?authenticated\s+post(?:\s+webhook)?\b|\bpreview\s+webhook\b|"
            r"\bpost\s+(?:body|webhook)\b",
            req,
        )
    )
    if not inbound:
        return None
    # Hybrid Medusa previews stay on the webhook compiler; other external fetches do not.
    medusa_hybrid = _medusa_webhook_hybrid(req)
    if not medusa_hybrid and re.search(
        r"\bfetch (the )?product\b|\bshopify\b.*\bproduct\b|\bget /products\b|"
        r"\bpublish[- ]request\b|\bcustom rest\b|"
        r"\bin acme\b|\bacme loyalty\b|\badd points\b|\bfluent\b",
        req,
    ):
        return None
    if not medusa_hybrid and re.search(r"\bmedusa\b|\blook up\b|\blookup\b|\bproduct → get\b|\border → get\b", req):
        # Medusa/lookup without a recognised hybrid shape → normal path.
        return None
    # Private/unknown create targets need a contract question — do not collapse to local-only.
    unknown = _unknown_named_service(state.original_request, registry)
    asks_for_contract = bool(
        re.search(
            r"\bask me\b|\bhaven'?t (?:provided|supplied)\b|\bapi documentation\b|"
            r"\bwithout guessing\b|\bmissing (?:api )?contract\b",
            req,
        )
    )
    writes_unknown = bool(
        unknown
        and re.search(
            r"\bcreate\b|\bclaim\b|\beligibility\b|\bsend (?:it|them|the)\b|"
            r"\bpost\b(?!\s+webhook)",
            req,
        )
    )
    if asks_for_contract or writes_unknown:
        label = unknown or "your internal service"
        return PlannerClarification(
            question=(
                f"{label} isn't in the verified registry, so I can't confirm its endpoints or auth. "
                f"Can you provide its API contract (OpenAPI JSON or contract YAML) for the create-claim step?"
            ),
            affects=f"the create/write step targeting {label}",
            missing=f"contract:{label}",
        )

    profile = _webhook_profile(req)
    profile_fields = {
        "gift_message": ["orderRef", "giftMessage"],
        "photo_request": ["requestId", "sku", "requestedView"],
        "clearance": ["sku", "discountPercent"],
        "restock": ["sku", "previousQuantity", "currentQuantity"],
        "duplicate_skus": ["batchId", "items"],
        "refund_estimate": ["orderId", "unitPriceCents", "quantity"],
        "coupon_redemption": ["redemptionId", "promotionCode", "discountPercent"],
        "discount_review": ["sku", "discountPercent"],
        "stock_compare": ["sku", "requestedQuantity", "availableQuantity"],
        "support_switch": ["eventType", "orderId"],
        "ops_event_router": ["requestId", "eventType"],
        "checkout_echo": ["checkoutId", "cartId", "paymentStatus"],
        "medusa_order_preview": ["orderId"],
        "medusa_sku_preview": ["checkoutId", "medusaProductId", "sku"],
    }
    if medusa_hybrid:
        profile = medusa_hybrid
    fields = profile_fields.get(profile, _payload_fields(state.original_request))
    if profile == "medusa_sku_preview":
        # Accept catalogProductId alias in the prompt; compiler still uses medusaProductId.
        if "catalogproductid" in req and "medusaproductid" not in req:
            fields = ["checkoutId", "medusaProductId", "sku"]
    trigger = TriggerSpec(
        kind="event",
        event="authenticated webhook",
        object=fields[0] if fields else "payload",
        service=ServiceRef(mode="undecided"),
    )
    actions: list[ActionSpec] = [
        ActionSpec(
            verb="extract",
            object="webhook body",
            service=ServiceRef(mode="not_needed"),
            kind="local",
            label="Read webhook body",
            details=",".join(fields),
            step_id="extract_body",
        ),
        ActionSpec(
            verb="validate",
            object="payload",
            service=ServiceRef(mode="not_needed"),
            kind="local",
            label="Validate payload",
            details=";".join(filter(None, [f"profile:{profile}" if profile else "", _validation_rule(state.original_request)])),
            required_fields=list(fields),
            step_id="validate_payload",
        ),
    ]
    if profile == "medusa_order_preview":
        actions.append(
            ActionSpec(
                verb="read",
                object="order",
                service=ServiceRef(mode="named", name="Medusa"),
                kind="external",
                label="Medusa Order Get",
                operation_hint="Order → Get",
                step_id="get_order",
            )
        )
    elif profile == "medusa_sku_preview":
        actions.append(
            ActionSpec(
                verb="read",
                object="product",
                service=ServiceRef(mode="named", name="Medusa"),
                kind="external",
                label="Medusa Product Get",
                operation_hint="Product → Get",
                step_id="get_product",
            )
        )
        actions.append(
            ActionSpec(
                verb="classify",
                object="sku match",
                service=ServiceRef(mode="not_needed"),
                kind="branch",
                label="Compare submitted SKU",
                details="profile:medusa_sku_preview",
                step_id="compare_sku",
            )
        )
    if profile in {
        "gift_message",
        "duplicate_skus",
        "refund_estimate",
        "stock_compare",
        "support_switch",
        "ops_event_router",
    }:
        actions.append(
            ActionSpec(
                verb="transform",
                object="result",
                service=ServiceRef(mode="not_needed"),
                kind="local",
                label={
                    "gift_message": "Trim gift message",
                    "duplicate_skus": "Find duplicate SKUs",
                    "refund_estimate": "Calculate refund estimate",
                    "stock_compare": "Compare stock",
                    "support_switch": "Route support event",
                    "ops_event_router": "Route ops event",
                }[profile],
                details=f"profile:{profile}",
                step_id=f"transform_{profile}",
            )
        )
    # Do not invent classify/flagged branches for plain echo / Medusa preview replies.
    if profile not in {"checkout_echo", "medusa_order_preview", "medusa_sku_preview"} and (
        profile == "restock" or re.search(r"greater than|more than|>\s*\d+|flagged|normal", low)
    ):
        actions.append(
            ActionSpec(
                verb="classify",
                object="result",
                service=ServiceRef(mode="not_needed"),
                kind="branch",
                label="Classify result",
                details=f"profile:{profile}" if profile == "restock" else _classify_rule(state.original_request + " " + text),
                step_id="classify_result",
            )
        )
    # Slack / notify from request or follow-ups.
    forbids_slack = bool(
        re.search(
            r"\b(?:no|without|do not use|don't use)\s+slack\b|"
            r"\bdo not notify(?:\s+via)?\s+slack\b|"
            r"\bdon'?t notify(?:\s+via)?\s+slack\b|"
            r"\bno\s+slack\b|"
            r"\bwithout\s+(?:any\s+)?(?:slack|notification|notify)",
            low,
        )
    )
    if (
        profile not in {"clearance", "checkout_echo", "medusa_order_preview", "medusa_sku_preview"}
        and not forbids_slack
        and re.search(r"\bslack\b|\bnotify\b|\balert\b", low)
    ):
        dest = ""
        ph = re.search(r"\b([A-Z][A-Z0-9_]*(?:CHANNEL|DEST|ID)[A-Z0-9_]*)\b", text)
        ch = re.search(r"#([a-z0-9][\w-]*)", text)
        if ph:
            dest = ph.group(1)
        elif ch:
            dest = f"#{ch.group(1)}"
        actions.append(
            ActionSpec(
                verb="notify",
                object="flagged alert",
                service=ServiceRef(mode="named", name="Slack")
                if "slack" in low
                else ServiceRef(mode="undecided"),
                kind="notify",
                label="Notify flagged",
                destination=dest,
                operation_hint="slack.post_message" if "slack" in low else "",
                details="only when flagged" if re.search(r"only when|greater than|flagged", low) else "",
                step_id="notify_flagged",
            )
        )
    if re.search(
        r"\breturn\b|\brespond\b|\breply\b|\bto the caller\b|\bhttp\s*200\b|\bhttp\s*400\b|\bhttp\s*502\b|"
        r"\becho(?:ing)?\b|\boutcome\b",
        low,
    ) or profile in {"checkout_echo", "medusa_order_preview", "medusa_sku_preview"}:
        actions.append(
            ActionSpec(
                verb="respond",
                object="caller",
                service=ServiceRef(mode="not_needed"),
                kind="respond",
                label="Respond to webhook",
                details=",".join(fields) or "payload",
                step_id="respond_caller",
            )
        )

    # Apply forbid constraints from answers (e.g. remove Custom REST).
    constraints = constraints_from(text)
    if re.search(r"\bremove\b.{0,40}\bcustom rest\b|\bno custom rest\b|\buse no custom rest\b", low):
        constraints.append("forbid:custom_rest")
        constraints.append("forbid:publish request")
    if re.search(r"\bchoose\b|\bpick\b|\bany service\b", low):
        constraints.append("delegated")

    if not actions:
        return None
    # If notify needs a destination and none given, ask — but only that.
    notify = next((a for a in actions if a.verb == "notify"), None)
    if notify and notify.service.mode == "undecided" and not notify.destination:
        return PlannerClarification(
            question="Which Slack channel or message should receive the flagged promotion redemption?",
            affects="the Slack Message → Send destination (use a placeholder channel id if it is configured after import)",
            missing="destination",
        )
    if notify and notify.service.mode == "named" and not notify.destination and "slack" in (notify.service.name or "").lower():
        # Placeholder is acceptable after import — use a documented default rather than looping.
        notify.destination = notify.destination or "SLACK_ALERT_CHANNEL_ID"

    return IntentSpec(
        goal=_goal(state.original_request),
        trigger=trigger,
        actions=actions,
        checks=fields,
        constraints=constraints,
        revision=state.revision,
    )


def _medusa_webhook_hybrid(request: str) -> str:
    """Recognised webhook + Medusa lookup shapes handled by the local compiler (not recipes)."""
    inbound = "webhook" in request or bool(
        re.search(r"\bauthenticated\s+post\b|\bpost\s+body\b|\bpost\s+webhook\b", request)
    )
    if not inbound or not re.search(r"\bmedusa\b", request):
        return ""
    sku_preview = (
        re.search(r"\bsku\b", request)
        and re.search(r"\b(?:product|medusaproductid|catalogproductid)\b", request)
        and re.search(r"\b(?:match|mismatch|variant)\b", request)
    )
    if sku_preview:
        return "medusa_sku_preview"
    if (
        "orderid" in request
        and re.search(r"\border\b", request)
        and re.search(r"\b(?:get|lookup|look up)\b", request)
        and not re.search(r"\bsku\b", request)
    ):
        return "medusa_order_preview"
    return ""


def _webhook_profile(request: str) -> str:
    """Identify the small, deterministic payload workflows supported by the local compiler."""
    hybrid = _medusa_webhook_hybrid(request)
    if hybrid:
        return hybrid
    if "checkoutid" in request and "cartid" in request and "paymentstatus" in request:
        return "checkout_echo"
    if "giftmessage" in request:
        return "gift_message"
    if "requestedview" in request and "requestid" in request:
        return "photo_request"
    if "previousquantity" in request and "currentquantity" in request:
        return "restock"
    if "batchid" in request and re.search(r"\bduplicate|repeat", request):
        return "duplicate_skus"
    if "unitpricecents" in request and ("estimatedrefundcents" in request or "refund preview" in request):
        return "refund_estimate"
    if "redemptionid" in request and "promotioncode" in request:
        return "coupon_redemption"
    if "requestedquantity" in request and "availablequantity" in request:
        return "stock_compare"
    # Multi-lane ops router before the simpler support_switch profile.
    if (
        "order_check" in request
        and "stock_check" in request
        and "return_check" in request
        and "eventtype" in request
        and re.search(r"\bswitch\b", request)
    ):
        return "ops_event_router"
    if "eventtype" in request and re.search(r"\bswitch\b|\bqueue\b", request):
        return "support_switch"
    if "discountpercent" in request and "sku" in request and (
        "clearance" in request or re.search(r"\b(?:no|without|do not use|don't use)\s+slack\b", request)
    ):
        return "clearance"
    if "discountpercent" in request and "sku" in request:
        return "discount_review"
    return ""


def _payload_fields(text: str) -> list[str]:
    camel = list(dict.fromkeys(re.findall(r"\b([a-z]+[A-Z][A-Za-z0-9]+)\b", text)))[:8]
    m = re.search(
        r"(?:includes?|contains?|with fields|payload[: ]+)\s*([^.]+)",
        text,
        re.I,
    )
    if not m:
        # "sends requestId, companyName, and buyerEmail in/to a webhook"
        m = re.search(
            r"\b(?:sends?|receives?|gets?|takes?)\s+"
            r"(.+?)\s+(?:in|to|through|via)\s+(?:an?\s+)?(?:authenticated\s+)?(?:post\s+)?webhook\b",
            text,
            re.I,
        )
    if not m:
        # Parenthetical field lists: webhook (redemptionId, promotionCode, discountPercent)
        m = re.search(r"webhook[^\n(]{0,40}\(([^)]+)\)", text, re.I)
    if not m:
        return camel
    chunk = m.group(1)
    parts = re.split(r",|\band\b", chunk)
    fields = []
    skip = {
        "the", "a", "an", "request", "fields", "field", "http", "http200", "http400",
        "post", "webhook", "authenticated",
    }
    for p in parts:
        tok = re.sub(r"[^A-Za-z0-9_]", "", p.strip())
        if tok and tok.lower() not in skip and not tok.lower().startswith("http"):
            fields.append(tok)
    # Prefer explicit camelCase payload names when the list parse looks wrong.
    if camel and (not fields or any(f.lower().startswith("http") for f in fields)):
        return camel
    return fields[:12] or camel


def _validation_rule(text: str) -> str:
    bits = []
    if re.search(r"missing fields|reject missing|bad or missing|missing data", text, re.I):
        bits.append("reject_missing")
    if re.search(r"outside 0\s*[–-]\s*100|0-100|0–100", text, re.I):
        bits.append("discount_0_100")
    if re.search(r"HTTP 400|status 400|bounce with HTTP 400", text, re.I):
        bits.append("http_400")
    return ",".join(bits) or "reject_invalid"


def _classify_rule(text: str) -> str:
    m = re.search(
        r"greater than\s*(\d+)|more than\s*(\d+)|>\s*(\d+)|over\s*(\d+)\s*%?",
        text,
        re.I,
    )
    thr = next((g for g in (m.groups() if m else ()) if g), "25")
    return f"flagged_if_gt:{thr};else:normal"


_NON_SERVICE_TOKENS = {
    "amazon sqs",
    "sqs",
    "our",
    "my",
    "the",
    "usd",
    "eur",
    "gbp",
    "inr",
    "cad",
    "aud",
    "jpy",
    # n8n / prompt vocabulary mistaken for product names ("using Respond to Webhook").
    "respond",
    "switch",
    "webhook",
    "code",
    "set",
    "if",
    "http",
    "json",
    "post",
    "get",
    "put",
    "patch",
    "delete",
    "slack",
    "email",
}


def _unknown_named_service(text: str, registry: Registry) -> str | None:
    for m in re.finditer(r"\b(?:to|into|in|from|using|via)\s+((?:[A-Z][\w.]*)(?:\s+[A-Z][\w.]*){0,2})", text):
        name = re.split(r"\.\s+", m.group(1).strip(), maxsplit=1)[0].rstrip(".,;:!?")
        low_name = name.lower()
        if (
            low_name in _NON_SERVICE_TOKENS
            or low_name.startswith("respond to")
            or (name.isupper() and len(name) <= 3)
            or find_integration(registry, name)
        ):
            continue
        return name
    # "our internal service, Northstar Warranty" / "private service: Acme Claims"
    m = re.search(
        r"(?:internal service|private service|service named)\s*[,:]?\s*"
        r"((?:[A-Z][\w.]*)(?:\s+[A-Z][\w.]*){0,2})",
        text,
    )
    if m:
        name = re.split(r"\.\s+", m.group(1).strip(), maxsplit=1)[0].rstrip(".,;:!?")
        if name and not find_integration(registry, name):
            return name
    return None


def _parse_trigger(original: str, low: str, registry: Registry) -> TriggerSpec:
    sched = re.search(r"\bevery (morning|day|night|week|hour|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|\b(daily|weekly|hourly|nightly)\b", low)
    if sched:
        word = (sched.group(1) or sched.group(2) or "").lower()
        freq = "weekly" if word in {"week", "weekly"} or WEEKDAY_RE.fullmatch(word or "") else ("hourly" if word in {"hour", "hourly"} else "daily")
        wd = WEEKDAY_RE.search(low)
        hour_m = re.search(r"\bat (\d{1,2})(?::\d\d)?\s*(am|pm)?", low)
        hour = int(hour_m.group(1)) % 12 + (12 if hour_m and hour_m.group(2) == "pm" else 0) if hour_m else 8
        return TriggerSpec(kind="schedule", event=word, schedule=ScheduleSpec(
            frequency=freq, weekday=wd.group(1).lower() if wd else ("monday" if freq == "weekly" else None), hour=hour))
    m = re.search(r"\bwhen(?:ever)?\s+(.+?)(?:,|\bthen\b|\.|$)", original, re.I)
    if m:
        phrase = m.group(1).strip()
        obj = next((o for o in OBJECTS if o in phrase.lower()), "")
        names = services_mentioned(registry, phrase)
        ref = ServiceRef(mode="named", name=registry.integrations[names[0]]["display_name"]) if names else ServiceRef(mode="undecided")
        return TriggerSpec(kind="event", event=phrase, object="product" if obj == "catalog" else obj, service=ref)
    named = services_mentioned(registry, original)
    commerce = [n for n in named if "commerce_platform" in registry.integrations[n].get("categories", [])]
    if commerce and "product" in low:
        return TriggerSpec(kind="unknown", event="product updated", object="product",
                           service=ServiceRef(mode="named", name=registry.integrations[commerce[0]]["display_name"]))
    return TriggerSpec(kind="unknown")


# --------------------------------------------------------------------------- live
SYSTEM_PROMPT = """You are the request analyst for Agent Composer, which builds n8n workflows.
Read the user's request (plus any earlier questions and answers) and return ONE JSON object.
Keep every string SHORT (labels ≤12 words, details ≤20 words). Never dump prose, file lists, or thinking into JSON fields.

Either result_type="intent":
  goal: one sentence.
  trigger: {kind: event|schedule|manual|unknown, event: short phrase, object: noun,
            service: {mode, name}, schedule: {frequency: hourly|daily|weekly, weekday, hour}}
  actions: in execution order. verb is one of:
           read (fetch records from an EXTERNAL service API — not "read the webhook body"),
           check/validate (local: evaluate fields already on the item),
           classify (local: branch / flag based on a rule),
           summarize (aggregate many records into a report or digest),
           update, upsert (create-or-update, e.g. a search index), create,
           notify (requested outbound message), fail (surface an execution error locally),
           extract (local field mapping), transform (local compute / trim / derive fields),
           respond (reply to webhook), delete.
           A requested HTTP response to the webhook caller is a local respond action. Preserve
           the requested reply fields and conditions. A Slack message is a separate notify action.
           A request to surface a failure needs a local fail step, with no recipient.
           Use the event payload directly unless the user needs additional data or a fresh lookup.
           A webhook that ALREADY includes the payload fields needs extract/validate/classify/respond —
           do NOT invent a Custom REST or product lookup unless the user asked to fetch from a catalog.
           Local webhook patterns (put the tag in action.details):
           - giftMessage trim → extract, validate, transform details="profile:gift_message", respond
           - previousQuantity/currentQuantity restock → extract, validate, classify details="profile:restock", respond
           - unitPriceCents*quantity refund → extract, validate, transform details="profile:refund_estimate", respond
           A report about records needs read, then summarize, then notify.
           object: plain noun. service: {mode, name}. kind: local|external|branch|respond|notify when clear.
           required_fields: array of exact input field names for a local presence check.
           A missing-field rule is local validate, even if the next action uses an external service.
           Put that validate action before the write. Use the upstream event's actual field names.
           operation_hint: only exact API operation names the user wrote, else "".
           destination: email / #channel / PLACEHOLDER_CHANNEL_ID if the user gave one, else "".
           label: short business label for the step.
  checks: field names a check step must verify. constraints: e.g. free_tier, self_hosted, easy_setup, forbid:custom_rest.
Or result_type="clarification" with question, affects (which part of the workflow the answer changes),
missing (trigger|destination|service|contract|operation), and the same trigger and action fields
for any draft you can already identify. Put the business label, operation ID and destination in separate fields.

service.mode rules:
- "named": the user named the service (write its name exactly as the user did, e.g. "Shopify Plus").
- "delegated": the user lets you choose ("choose any service", "pick the best option", "a service with a free tier").
- "undecided": a service is needed but the user neither named it nor delegated the choice.
- "not_needed": internal steps such as check, summarize, extract, validate, classify, respond.

Ask a clarification ONLY when the answer materially changes the workflow and there is no safe default:
- a notification with no destination (no email/channel/placeholder and no service named) -> ask where it should go;
- syncing between systems that are not named -> ask which systems.
Never ask the user to pick a platform when they delegated the choice. An unnamed event source is NOT a reason
to ask: use trigger.kind="event" with service.mode="undecided" and the system will use a webhook.
When the user says to remove a service or step, drop it from actions and add constraints forbid:<service>.
Use earlier answers; never repeat a question that was already answered.
Available verified services (use their names when the user refers to them):
"""


def catalog_summary(registry: Registry) -> str:
    rows = []
    for iid, meta in sorted(registry.integrations.items()):
        if iid.startswith("demo_"):
            continue
        ops = [c for c in registry.capabilities.values() if c.integration == iid]
        if not ops:
            continue
        cats = ",".join(meta.get("categories", [])) or "general"
        traits = meta.get("traits", {})
        flags = [k for k in ("free_tier", "self_hosted") if traits.get(k)]
        op_text = "; ".join(f"{c.id}: {c.trigger_or_operation}" for c in ops[:6])
        rows.append(f"- {meta.get('display_name', iid)} [{cats}{(' ' + ' '.join(flags)) if flags else ''}] {op_text}")
    return "\n".join(rows)


class OllamaAnalyzer:
    name = "ollama"

    def __init__(
        self,
        host: str,
        model: str,
        timeout_s: float | None = None,
        generation_mode: str = "ai_decide",
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s or float(os.environ.get("AGENT_COMPOSER_OLLAMA_TIMEOUT", "600"))
        self.generation_mode = generation_mode if generation_mode in {"detailed", "ai_decide"} else "ai_decide"
        self.last_call: ModelCall | None = None
        self.calls: list[ModelCall] = []

    def analyze(self, state: ConversationState, registry: Registry, feedback: list[str] | None = None):
        try:
            import ollama
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("ollama Python package is not installed") from exc
        client = ollama.Client(host=self.host, timeout=self.timeout_s)
        try:
            client.show(self.model)
        except Exception as exc:
            raise RuntimeError(
                f"Ollama model '{self.model}' is unavailable at {self.host}: {exc}. "
                f"Start Ollama and run: ollama pull {self.model}"
            ) from exc

        parts = [f"Original request:\n{state.original_request}"]
        if state.turns:
            parts.append("Earlier questions and answers:\n" + "\n".join(
                f"Q: {t.question}\nTarget: {t.target_role or 'unspecified'} / {t.field or 'unspecified'}\nA: {t.answer}"
                for t in state.turns))
        if state.decisions:
            parts.append("Already resolved decisions (keep them):\n" + "\n".join(
                f"- {d.role}: {d.integration} ({d.reason})" for d in state.decisions.values()))
        if feedback:
            parts.append("The system could not build the workflow from your last answer because:\n- "
                         + "\n- ".join(feedback)
                         + "\nFix the intent if the request already contains the information, otherwise return one clarification.")
        parts.append("Return JSON only.")
        mode_extra = ""
        if self.generation_mode == "ai_decide":
            mode_extra = (
                "\nMODE=ai_decide: ALWAYS return result_type=intent. NEVER result_type=clarification. "
                "Make reasonable assumptions. Use service.mode=delegated when no platform is named. "
                "Unnamed events → webhook trigger. If a named platform (e.g. Fluent) has no inbound "
                "event in the catalog, still use a generic webhook (they forward into it). "
                "Keep action labels under ~12 words. Do NOT invent Slack/email unless asked. "
                "Do NOT invent empty read actions with no object.\n"
            )
        else:
            mode_extra = (
                "\nMODE=detailed: If commerce platform, destination, or operation is ambiguous and "
                "would change the graph, return one clarification. Do not invent Slack unless asked.\n"
            )
        base_user = "\n\n".join(parts)
        schema = IntentResponse.model_json_schema()
        system = SYSTEM_PROMPT + mode_extra + catalog_summary(registry)
        # Cap generation so long layman prompts cannot burn the full client timeout.
        num_predict = int(os.environ.get("AGENT_COMPOSER_OLLAMA_NUM_PREDICT", "2048"))
        max_attempts = max(1, int(os.environ.get("AGENT_COMPOSER_OLLAMA_JSON_RETRIES", "2")))
        last_error: Exception | None = None
        for attempt in range(max_attempts):
            user_content = base_user
            if attempt > 0:
                user_content += (
                    "\n\nRETRY: Your previous reply was invalid or truncated JSON. "
                    "Emit ONE compact IntentResponse only. Short labels/details. "
                    "No prose, file lists, or thinking text inside string fields."
                )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ]
            chars = sum(len(m["content"]) for m in messages) + len(json.dumps(schema))
            num_ctx = int(os.environ.get("AGENT_COMPOSER_OLLAMA_NUM_CTX") or 0) or _ctx_for(chars)
            t0 = time.perf_counter()
            kwargs: dict[str, Any] = dict(
                model=self.model,
                messages=messages,
                format=schema,
                options={"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict},
            )
            try:
                try:
                    response = client.chat(**kwargs, think=False)
                except TypeError:
                    response = client.chat(**kwargs)
            except Exception as exc:
                if "think" in str(exc).lower():
                    response = client.chat(**kwargs)
                else:
                    raise RuntimeError(
                        f"Ollama request failed at {self.host} using model '{self.model}': {exc}"
                    ) from exc
            elapsed = round((time.perf_counter() - t0) * 1000)
            content = _field(_field(response, "message"), "content") or ""
            prompt_tokens = _field(response, "prompt_eval_count")
            call = ModelCall(
                analyzer="ollama", model=self.model, prompt_tokens=prompt_tokens,
                generated_tokens=_field(response, "eval_count"), num_ctx=num_ctx, duration_ms=elapsed,
                response_sha=hashlib.sha256(content.encode()).hexdigest()[:16],
            )
            self.last_call = call
            self.calls.append(call)
            prompt_chars = sum(len(m["content"]) for m in messages)
            if prompt_tokens and (prompt_tokens >= num_ctx - 512 or prompt_tokens < prompt_chars / 6):
                raise RuntimeError(
                    f"Ollama prompt was truncated ({prompt_tokens} tokens evaluated, num_ctx={num_ctx})"
                )
            if not content.strip():
                call.result_type = "invalid"
                last_error = ValueError("model returned an empty response")
                continue
            try:
                result = IntentResponse.model_validate_json(content).to_result()
            except Exception as exc:
                call.result_type = "invalid"
                last_error = ValueError(f"model returned invalid structured output: {exc}")
                continue
            call.result_type = result.result_type
            return result
        assert last_error is not None
        raise last_error


def _ctx_for(chars: int) -> int:
    need = int(chars / 3.0) + 2048
    size = 4096
    while size < need and size < 32768:
        size *= 2
    return size


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)
