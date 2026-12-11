"""Semantics for processing workflow data without calling a service."""

from __future__ import annotations

import re

from agent_composer.intent.schema import ActionSpec
from agent_composer.registry.models import Capability


_ALIASES = {
    "validate": ("check", "validate", "verify", "assert", "require", "ensure"),
    "evaluate": ("evaluate", "decide", "assess"),
    "extract": ("extract", "parse"),
    "transform": ("transform", "map", "normalize", "normalise", "format", "reshape"),
    "summarize": ("summarize", "summarise", "aggregate"),
    "classify": ("classify", "branch", "route", "flag"),
    "respond": ("respond", "reply", "return"),
    "fail": ("fail", "stop", "reject", "abort", "raise", "surface"),
    "compare": ("compare",),
    "filter": ("filter",),
    "deduplicate": ("deduplicate", "dedupe"),
    "sort": ("sort",),
    "merge": ("merge",),
    "calculate": ("calculate",),
    "split": ("split",),
}
_VERBS = {word: verb for verb, words in _ALIASES.items() for word in words}
SUPPORTED_LOCAL_ACTIONS = frozenset({"validate", "evaluate", "extract", "transform", "summarize", "classify", "respond", "fail"})
_FIELD = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*")
_FIELD_GROUP_SEPARATOR = re.compile(r"\s*(?:,|\band\b|\bor\b|\|)\s*", re.I)
_NON_FIELDS = {"event", "fields", "input", "inputs", "item", "payload", "product", "record", "request", "value"}
_HTTP_REPLY = re.compile(
    r"\b(?:return|respond|reply)\b[^.\n]{0,100}\b(?:caller|json response|http \d{3})\b"
    r"|\b(?:respond to (?:the )?webhook|to the webhook caller|respond to webhook node)\b",
    re.I,
)
_REPLY_CODE = re.compile(
    r"\b(?:return\s+http|respond(?:\s+with)?(?:\s+http)?|reply(?:\s+with)?(?:\s+http)?)\s+([2-5]\d\d)\b",
    re.I,
)


def webhook_response_codes(request: str) -> set[int]:
    codes = {int(code) for code in _REPLY_CODE.findall(request)}
    codes.update(
        int(code)
        for code in re.findall(r"\b(?:and|or|with)\s+HTTP\s+([2-5]\d\d)\b", request, re.I)
    )
    # Common preview phrasing: "-> HTTP 400" / "Else HTTP 200 echoing…"
    codes.update(int(code) for code in re.findall(r"\bHTTP\s+([2-5]\d\d)\b", request, re.I))
    return codes


def requests_webhook_response(request: str) -> bool:
    return "webhook" in request.lower() and bool(_HTTP_REPLY.search(request) or webhook_response_codes(request))


def requests_local_error(request: str) -> bool:
    """Recognize visible execution errors without an outbound alert or recipient."""
    return bool(
        re.search(
            r"\b(?:surface|show|raise|return|report|display)\b[^.\n]{0,35}\b(?:failures?|errors?|rejections?)\b"
            r"|\bmake\b[^.\n]{0,30}\b(?:reason|failure|error)\b[^.\n]{0,20}\bvisible\b",
            request,
            re.I,
        )
        and not re.search(
            r"\b(?:notify|notification|alert|email|slack|sms|message|recipient|pager|webhook\s+notification)\b",
            request,
            re.I,
        )
    )


def local_action_verb(action: ActionSpec) -> str | None:
    """Classify the operation itself before considering the service proposed by the model."""
    raw = action.verb.strip().lower()
    # Explicit respond/fail verbs win over label heuristics (models often write
    # "Return 400 if validation failed, else 200…" on a respond action).
    if action.kind == "respond" or raw == "respond":
        return "respond"
    if action.kind == "fail" or raw == "fail":
        return "fail"
    description = f"{action.label} {action.details}".strip()
    if (
        not action.destination
        and re.match(r"(?:surface|show|raise|return|report)\b", description, re.I)
        and re.search(r"\b(?:errors?|fail(?:ed|ure|s)?|reject(?:ed|ion|s)?)\b", description, re.I)
    ):
        return "fail"
    parts = [part.strip() for part in re.split(r"\s*(?:/|&|\+|\band\b|\bor\b)\s*", raw)]
    verbs = {_VERBS.get(part) for part in parts}
    if None not in verbs:
        # Mixed local instructions are still local, even when the model needs to split them.
        return verbs.pop() if len(verbs) == 1 else raw
    if len(parts) == 1 and (verb := _VERBS.get(raw.split(" ", 1)[0])):
        return verb
    if action.kind in {"local", "branch"}:
        return "extract" if raw in {"read", "get"} else (_VERBS.get(raw) or raw or "local")
    return None


def field_names(values: list[str]) -> list[str]:
    names: list[str] = []
    for value in values:
        for part in _FIELD_GROUP_SEPARATOR.split(value):
            name = re.sub(r"^(?:the|a|an)\s+", "", part.strip(" `'\"."), flags=re.I)
            name = re.sub(r"\s+", "_", name)
            if _FIELD.fullmatch(name) and name.lower() not in _NON_FIELDS:
                names.append(name)
    return list(dict.fromkeys(names))


def requested_presence_fields(request: str) -> list[str]:
    """Recognize explicit missing-field guards, independently of the chosen connector."""
    fields: list[str] = []
    for line in re.split(r"(?<=[.!?])\s+|\n+", request):
        guard = re.search(
            r"\b(?:if|when)\b[^,.;\n]{0,70}?\b(?:missing|lacks?)\s+([^,.;\n]+(?:,\s*(?!stop\b|reject\b|abort\b|skip\b)[^,.;\n]+)*)"
            r"(?:,|\bthen\b)\s*(?:stop|reject|abort|skip)\b",
            line,
            re.I,
        )
        if guard:
            fields.extend(field_names([guard.group(1)]))
    return list(dict.fromkeys(fields))


def field_bindings(fields: list[str], source: Capability | None, prefix: str = "") -> dict[str, list[str]]:
    """Map logical names to concrete fields declared by the upstream operation."""
    available = [path for path in (source.output_fields if source else []) if _FIELD.fullmatch(path)]
    resource = source.resource if source else ""

    def signature(value: str) -> str:
        return re.sub(r"[^a-z0-9]", "", value.lower())

    bindings: dict[str, list[str]] = {}
    for field in fields:
        matches = [
            path for path in available
            if signature(field) == signature(path)
            or ((resource or "") and signature(field) == signature(f"{resource}_{path}"))
        ]
        paths = [field]
        if len(matches) == 1:
            source_path = matches[0]
            paths = [f"{prefix}.{source_path}" if prefix else source_path]
        bindings[field] = list(dict.fromkeys(paths))
    return bindings
