"""Deterministic service + capability resolution against the verified registry."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agent_composer.intent.local_actions import local_action_verb
from agent_composer.intent.schema import ActionSpec, Decision, ServiceRef, TriggerSpec
from agent_composer.registry.loader import Registry
from agent_composer.registry.models import Capability

VERB_SYNONYMS: dict[str, set[str]] = {
    "read": {"read", "get", "fetch", "load", "look", "lookup", "retrieve", "check", "query", "list"},
    "create": {"create", "add", "place", "insert", "post", "send", "new"},
    "update": {"update", "save", "set", "write", "store", "patch", "mark", "flag", "record"},
    "upsert": {"upsert", "index", "sync", "push", "update", "add"},
    "notify": {"notify", "notification", "alert", "email", "message", "post", "send", "report", "tell"},
    "delete": {"delete", "remove", "unpublish"},
    "extract": {"extract", "parse", "map", "pull"},
}
METHOD_VERBS = {"GET": "read", "POST": "create", "PUT": "update", "PATCH": "update", "DELETE": "delete"}
SERVICE_TAKING_VERBS = {"read", "create", "update", "upsert", "notify", "delete"}
# Noun cues → registry category for delegated (unnamed) picks.
_OMS_WORDS = {
    "order", "orders", "oms", "warehouse", "fulfillment", "fulfilment", "rma", "refund",
    "shipment", "shipping", "inventory", "stock", "purchase",
}
_COMMERCE_WORDS = {
    "product", "products", "catalog", "sku", "customer", "customers", "cart", "checkout",
    "member", "loyalty", "points", "metafield", "publish", "storefront",
}
_SEARCH_WORDS = {"search", "index", "algolia", "meilisearch"}
CATEGORY_FOR = {
    ("upsert", "search"): "search_index",
    ("upsert", "index"): "search_index",
    ("notify", ""): "notification",
}
GENERIC_EVENT_TRIGGER = "core.webhook"
_EVENT_FORMS = {
    form: root
    for root in (
        "capture", "change", "create", "deliver", "delete", "edit",
        "place", "receive", "refund", "ship", "update",
    )
    for form in {root, root + "s", root + ("d" if root.endswith("e") else "ed")}
}
_EVENT_FORMS.update({"cancelled": "cancel", "canceled": "cancel", "shipped": "ship"})


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if len(t) > 1}


def _object_words(value: str) -> list[str]:
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value)
    return re.findall(r"[a-z0-9]+", words.lower())


def _singular(word: str) -> str:
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def _event_tokens(value: str) -> set[str]:
    return {_EVENT_FORMS.get(word, _singular(word)) for word in _tokens(value)}


def canonical_verb(verb: str) -> str:
    v = (verb or "").lower().strip()
    for canon, syns in VERB_SYNONYMS.items():
        if v == canon:
            return canon
    for canon, syns in VERB_SYNONYMS.items():
        if v in syns:
            return canon
    return v


@dataclass
class Missing:
    role: str
    kind: str  # unknown_service | no_operation | no_trigger | needs_destination | undecided_service | missing_package
    service: str | None
    detail: str
    hint: str = ""


@dataclass
class ResolvedStep:
    role: str
    capability: Capability | None
    decision: Decision | None
    action: ActionSpec | None = None
    params: dict[str, Any] = field(default_factory=dict)


def find_integration(registry: Registry, name: str) -> str | None:
    """Alias → canonical integration id (e.g. 'Shopify Plus' / 'Shopify Admin GraphQL' → shopify_plus)."""
    if not name:
        return None
    text = name.lower().strip()
    if text in registry.integrations:
        return text
    best: tuple[int, str] | None = None
    for iid, meta in registry.integrations.items():
        names = {iid.replace("_", " "), str(meta.get("display_name", "")).lower(), *meta.get("aliases", [])}
        for alias in names:
            if not alias:
                continue
            if alias == text or re.search(rf"\b{re.escape(alias)}\b", text) or re.search(rf"\b{re.escape(text)}\b", alias):
                score = len(alias) + (5 if alias == text else 0)
                if best is None or score > best[0]:
                    best = (score, iid)
    return best[1] if best else None


def services_mentioned(registry: Registry, text: str) -> list[str]:
    """Integrations whose alias appears verbatim in free text (longest alias wins per span)."""
    low = text.lower()
    hits: list[tuple[int, str]] = []
    for iid, meta in registry.integrations.items():
        if iid in {"core"} or iid.startswith("demo_"):
            continue
        names = {str(meta.get("display_name", "")).lower(), *meta.get("aliases", [])}
        for alias in names:
            if alias and len(alias) > 2:
                m = re.search(rf"\b{re.escape(alias)}\b", low)
                if m:
                    hits.append((m.start(), iid))
                    break
    return [iid for _, iid in sorted(hits)]


def _cap_verb_object(cap: Capability) -> tuple[set[str], set[str]]:
    verbs: set[str] = set()
    objects: set[str] = set()
    for phrase in cap.extras.get("intents") or []:
        words = str(phrase).lower().split()
        if words:
            verbs.add(canonical_verb(words[0]))
            objects |= {_singular(w) for w in words[1:] if w not in {"by", "a", "an", "the", "up"}}
    if cap.is_graphql_query:
        verbs.add("read")
    elif cap.method:
        verbs.add(METHOD_VERBS.get(cap.method.upper(), ""))
        if cap.method.upper() == "PUT":
            verbs.add("upsert")
    op_name = (cap.operation or "").lower()
    if op_name in {"get", "getall", "list"}:
        verbs.add("read")
    elif op_name:
        verbs.add(canonical_verb(op_name))
    if cap.resource:
        objects.add(_singular(str(cap.resource).lower()))
    op_words = [w for w in re.split(r"[^a-z0-9]+", cap.id.split(".", 1)[-1].lower()) if w]
    if op_words and canonical_verb(op_words[0]) in VERB_SYNONYMS:
        verbs.add(canonical_verb(op_words[0]))
    # Path parameters like {email} are inputs, not verbs or objects.
    literal = re.sub(r"\{[^}]*\}", " ", cap.trigger_or_operation)
    for w in [*op_words[1:], *_tokens(literal)]:
        if canonical_verb(w) not in VERB_SYNONYMS and w not in {"by", "a", "an", "the", "admin", "api"}:
            objects.add(_singular(w))
    return verbs, objects


def score_capability(cap: Capability, action: ActionSpec) -> int:
    if cap.n8n_node and cap.n8n_node.lower().endswith(("trigger", "webhook")) and not cap.method and not cap.operation:
        # Event triggers are matched via match_event, not as action operations.
        if cap.extras.get("events") and not cap.method:
            return 0
    hint = (action.operation_hint or "").lower()
    score = 0
    if hint:
        for kw in cap.extras.get("keywords") or []:
            if str(kw).lower() in hint or hint in str(kw).lower():
                score += 20
        if cap.id.split(".", 1)[-1].replace("_", "") in hint.replace(" ", "").replace("_", ""):
            score += 20
        if cap.operation and cap.operation.lower() in hint:
            score += 8
        if cap.resource and cap.resource.lower() in hint:
            score += 8
    verbs, objects = _cap_verb_object(cap)
    verb = canonical_verb(action.verb)
    if verb == "notify" and (
        (cap.method or "").upper() == "GET" or cap.is_graphql_query
        or (cap.operation or "").lower() in {"get", "getall", "list", "query"}
    ):
        return 0
    words = _object_words(action.object or "")
    raw_obj = words[-1] if words else ""
    obj = _singular(raw_obj)
    if verb in verbs:
        score += 6
        if verb == "notify":
            # A notification can be about anything; the channel operation matches on the verb alone.
            score += 6
    elif verb in {"update", "upsert"} and verbs & {"update", "upsert"}:
        score += 4
    # Resource must agree when both sides name one — Product Get ≠ Order Get.
    # Resource agreement alone must not promote a read op for an update verb (or vice versa).
    verb_ok = verb in verbs or (verb in {"update", "upsert"} and bool(verbs & {"update", "upsert"}))
    if obj and cap.resource:
        res = _singular(str(cap.resource).lower())
        res_words = {_singular(t) for t in _tokens(str(cap.resource).replace("_", " "))}
        if obj == res or obj in res_words:
            score += 12 if verb_ok else 1
        else:
            score -= 20
    elif obj and obj in objects:
        score += 6 if verb_ok or not verbs else 2
    if obj and any(obj in str(p).lower() for p in cap.extras.get("intents") or []):
        score += 2
    if raw_obj.endswith("s") and raw_obj != obj:
        # Plural object ("orders") prefers list/getAll operations over single-record gets.
        plural = any(raw_obj in str(p).lower().split() for p in cap.extras.get("intents") or [])
        op = (cap.operation or "").lower()
        if op in {"getall", "list"} or plural:
            score += 3
        else:
            score -= 2
    return score


def match_operation(registry: Registry, integration: str, action: ActionSpec) -> Capability | None:
    if local_action_verb(action) is not None:
        return None
    caps = [c for c in registry.capabilities.values() if c.integration == integration]
    hint = (action.operation_hint or "").strip()
    if hint:
        # Exact capability id or method/path from a clarification answer binds first.
        hint_compact = re.sub(r"[\s_]+", "", hint.lower())
        for cap in caps:
            if cap.id.lower() in hint.lower() or cap.id.split(".", 1)[-1].lower().replace("_", "") in hint_compact:
                return cap
            if cap.method and cap.path:
                method_path = f"{cap.method.upper()} {cap.path}".lower()
                if method_path in hint.lower() or cap.path.lower() in hint.lower():
                    return cap
            # chat.postMessage ↔ Slack Message send
            for kw in cap.extras.get("keywords") or []:
                if str(kw).lower() in hint.lower() and len(str(kw)) > 3:
                    return cap
            version = (cap.version or "").lower()
            if "chat.postmessage" in hint.lower() and "chat.postmessage" in version.replace(" ", ""):
                return cap
            if "postmessage" in hint_compact and "postmessage" in version.replace(" ", "").replace(".", ""):
                return cap
    scored = sorted(((score_capability(c, action), c.id, c) for c in caps), key=lambda t: (-t[0], t[1]))
    if scored and scored[0][0] >= 10:
        return scored[0][2]
    return None


def match_event(registry: Registry, integration: str, trigger: TriggerSpec) -> Capability | None:
    """Match an event trigger. Prefer exact topic/phrase; never let order-created stand in for order-paid."""
    text = f"{trigger.event or ''} {trigger.object or ''}".strip().lower()
    want = _event_tokens(text)
    best: tuple[int, Capability] | None = None
    for cap in registry.capabilities.values():
        if cap.integration != integration or not cap.extras.get("events"):
            continue
        event = (cap.event or "").lower()
        phrases = [str(p).lower() for p in cap.extras["events"]]
        score = 0
        if event and (event == text or event in text or text in event):
            score += 20
        for phrase in phrases:
            if phrase == text or phrase in text or text in phrase:
                score += 15
                break
            toks = _event_tokens(phrase)
            overlap = len(toks & want)
            # Require discriminating tokens beyond the shared object ("order").
            disc = toks - {"order", "product", "event", "message"}
            disc_hit = len(disc & want)
            if overlap >= 2 and disc_hit >= 1:
                score += 5 + disc_hit * 3
            elif overlap and not disc:
                score += 1
        # Paid vs created must not cross-match.
        if "paid" in text and any(x in " ".join(phrases) + event for x in ("create", "created", "placed")) and "paid" not in " ".join(phrases) + event:
            score -= 25
        if any(x in text for x in ("create", "created", "placed")) and "paid" in " ".join(phrases) + event and "paid" not in text:
            score -= 25
        if score and (best is None or score > best[0]):
            best = (score, cap)
    if best and best[0] >= 5:
        return best[1]
    return None


def package_missing(cap: Capability, installed_packages: set[str] | None) -> str | None:
    """Return the missing package name when a service-specific node cannot be used."""
    pkg = cap.package
    if not pkg:
        return None
    if installed_packages is None:
        return None  # unknown environment — allow export; audit marks requires_package
    if pkg in installed_packages or pkg.lstrip("@").split("/")[-1] in installed_packages:
        return None
    return pkg


def category_for(action: ActionSpec) -> str | None:
    """Best-effort category for delegated picks. Used when the user did not name a platform."""
    try:
        verb = canonical_verb(action.verb)
    except Exception:
        verb = (action.verb or "").lower().strip()
    words = set(_object_words(action.object or ""))
    blob = f"{action.object or ''} {action.details or ''} {action.label or ''}".lower()
    if words & _SEARCH_WORDS or (verb == "upsert" and "search" in blob):
        return "search_index"
    if verb == "notify":
        return "notification"
    if words & _OMS_WORDS or any(w in blob for w in _OMS_WORDS):
        # OpenOMS / OMS-shaped writes and inventory; fall back to commerce if no OMS op matches.
        if verb in {"create", "update", "upsert", "read", "delete"}:
            return "order_management"
    if words & _COMMERCE_WORDS or any(w in blob for w in _COMMERCE_WORDS):
        return "commerce_platform"
    if verb in SERVICE_TAKING_VERBS and verb != "notify":
        # Layman unnamed external step — prefer commerce catalog over failing with undecided.
        return "commerce_platform"
    return None


def choose_service(
    registry: Registry, category: str, action: ActionSpec, constraints: list[str]
) -> tuple[str, Capability, str] | None:
    """Pick a verified service for a delegated choice. Returns (integration, capability, reason)."""
    cons = {c.lower().replace("-", "_").replace(" ", "_") for c in constraints}
    categories = [category] if category else []
    # Soft fallbacks when the preferred category has no matching verified op.
    if category == "order_management":
        categories.append("commerce_platform")
    elif category == "commerce_platform":
        categories.append("order_management")

    for cat in categories:
        rows = []
        for iid, meta in registry.integrations.items():
            if cat not in meta.get("categories", []):
                continue
            cap = match_operation(registry, iid, action)
            if cap is None:
                continue
            traits = meta.get("traits", {})
            if "free_tier" in cons and not traits.get("free_tier"):
                continue
            if "free_tier" in cons and "self_hosted" not in cons and traits.get("hosted_free_tier") is False:
                continue
            if "self_hosted" in cons and not traits.get("self_hosted"):
                continue
            setup = {"easy": 0, "moderate": 1, "hard": 2}.get(str(traits.get("setup", "moderate")), 1)
            hosted_bonus = 0 if traits.get("hosted") and "self_hosted" not in cons else 1
            rows.append((setup, hosted_bonus, iid, cap, traits))
        if not rows:
            continue
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        setup, _, iid, cap, traits = rows[0]
        others = [r[2] for r in rows[1:]]
        why = [f"verified operation {cap.id}", f"category {cat}"]
        if cat != category and category:
            why.append(f"fell back from {category}")
        if "free_tier" in cons:
            why.append("free tier: " + str(traits.get("free_tier_evidence", "yes")))
        if "self_hosted" in cons:
            why.append("self-hostable")
        why.append(f"setup effort {traits.get('setup', 'moderate')}")
        if others:
            why.append("alternatives considered: " + ", ".join(others))
        return iid, cap, "; ".join(why)
    return None


def resolve_service(
    registry: Registry,
    ref: ServiceRef,
    role: str,
    decisions: dict[str, Decision],
) -> tuple[str | None, Decision | None, Missing | None]:
    prior = decisions.get(role)
    named_now = find_integration(registry, ref.name) if ref.mode == "named" and ref.name else None
    if prior and prior.source != "default" and (named_now is None or named_now == prior.integration):
        return prior.integration, prior, None
    if ref.mode == "named" and ref.name:
        iid = named_now
        if iid is None:
            return None, None, Missing(
                role, "unknown_service", ref.name,
                f"'{ref.name}' is not in the verified registry",
                "Provide its API contract (OpenAPI JSON or contract YAML) or name a supported service.",
            )
        name = registry.integrations[iid].get("display_name", iid)
        return iid, Decision(role=role, integration=iid, source="named",
                             reason=f"user named '{ref.name}' → {name}"), None
    return None, None, None
