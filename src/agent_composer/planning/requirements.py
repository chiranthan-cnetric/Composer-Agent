"""Semantic checks: does the plan graph actually contain what the request asked for?

Structural validation only proves a plan is well-formed. These checks catch a plan that
is well-formed but answers a different request (e.g. a generic GET → IF → write skeleton).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agent_composer.intent.local_actions import requests_webhook_response, webhook_response_codes
from agent_composer.registry.loader import Registry
from agent_composer.schemas import PlanStep, WorkflowPlan

WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
ORDER_WRITE_HINTS = ("order", "reservation", "fulfillment", "fulfilment", "customer")
_SLACK_TARGET = r"(?:slack\b|(?:notify\s+)?mismatch\s+(?:notification|alert)\b)"
_SLACK_DIRECTIVE = re.compile(
    rf"(?P<omit>\b(?:remove|drop|delete|omit|skip|without|no)\s+(?:the\s+)?{_SLACK_TARGET}"
    rf"|\b(?:send|post)\s+(?:no|zero)\s+{_SLACK_TARGET}"
    rf"|\b(?:don't|do not|never)\s+(?:send|post|use|do|notify)\s+(?:(?:a|any|the|via)\s+)?{_SLACK_TARGET})"
    # Positive Slack intent — but not after an explicit negation ("do not notify Slack").
    r"|(?P<include>(?<!\bdo not )(?<!\bdon't )(?<!\bnever )"
    r"\b(?:send|post|notify|want|add|use)\b[^.\n;]{0,55}\bslack\b)"
)
_NOTIFICATION_CONDITION = re.compile(
    r"\b(?:if|when|whenever|unless|otherwise|except)\b"
    r"|\bon\s+(?:(?:a|the|lookup|any)\s+)*(?:match(?:es)?|failure|errors?|success|timeout)\b"
)


def slack_preference(request: str) -> bool | None:
    """Apply workflow-wide changes while preserving per-branch notification rules."""
    preference = None
    for clause in re.split(r"(?<=[.!?])\s+|[;\n]+", request.lower().replace("’", "'")):
        conditional = bool(_NOTIFICATION_CONDITION.search(clause))
        for directive in _SLACK_DIRECTIVE.finditer(clause):
            if directive.group("include"):
                preference = True
            elif not conditional:
                preference = False
    return preference


@dataclass
class Requirements:
    schedule: bool = False
    event_trigger: bool = False
    duplicate_terminal: bool = False
    customer_decision: bool = False
    create_order: bool = False
    streams: list[str] = field(default_factory=list)
    unknown_stream: bool = False
    threshold: int | None = None
    missing_mapping: bool = False
    no_order_writes: bool = False
    publish_readiness: bool = False
    webhook_response: bool = False
    slack_message: bool | None = None


def derive_requirements(request: str) -> Requirements:
    text = request.lower()
    req = Requirements()
    req.schedule = bool(
        re.search(r"\b(every (morning|day|night|evening|hour)|each (morning|day)|daily|nightly|hourly|on a schedule)\b", text)
    )
    req.event_trigger = not req.schedule and bool(
        re.search(r"\b(webhook|when an? \w+ is \w+|whenever)\b", text)
    )
    req.publish_readiness = bool(
        re.search(r"publish[- ]request", text)
        and re.search(r"readiness|ready for review|needs fixes|/products/", text)
    )
    req.webhook_response = requests_webhook_response(request)
    req.slack_message = slack_preference(request)
    req.duplicate_terminal = bool(
        re.search(
            r"already exists|if it exists|duplicate (?:webhook |event |order |delivery)|"
            r"duplicate deliveries|end without writes|already processed|check duplicates before writes",
            text,
        )
    )
    req.customer_decision = "customer" in text and bool(
        re.search(r"resolve the customer|existing customer|create (the )?customer|find (the )?customer", text)
    )
    req.create_order = bool(re.search(r"create (the |an? )?order", text))

    m = re.search(r"fork by stream into (.+?)(?:\.|$)", request, flags=re.IGNORECASE | re.DOTALL)
    if m:
        segment = re.split(r",?\s+plus\s+", m.group(1), maxsplit=1)
        names = re.split(r",\s*(?:and\s+)?|\s+and\s+", segment[0])
        req.streams = [n.strip() for n in names if n.strip()]
        req.unknown_stream = len(segment) > 1 and "unknown" in segment[1].lower()

    t = re.search(r"(?:greater than|more than|over|exceeds?|above|>)\s*(\d+)", text)
    if t:
        req.threshold = int(t.group(1))
    req.missing_mapping = "missing" in text and "mapping" in text
    req.no_order_writes = (
        "compare" in text
        and not req.create_order
        and not re.search(r"\b(reserve|fulfil|create|update) ", text)
    )
    return req


def _edges(plan: WorkflowPlan) -> list[tuple[str, int, str]]:
    from agent_composer.render.workflow import plan_edges

    return plan_edges(plan)


def _method(step: PlanStep, registry: Registry) -> str:
    cap = registry.get_capability(step.operation_ref) if step.operation_ref else None
    if cap and cap.method:
        return cap.method.upper()
    return str((step.parameters or {}).get("method") or "").upper()


def _is_write(step: PlanStep, registry: Registry) -> bool:
    if step.kind not in {"http", "graphql"}:
        return False
    ref = (step.operation_ref or "").lower()
    if step.kind == "graphql" or ref.startswith("fluent."):
        return any(w in ref for w in ("create", "update", "put", "cancel"))
    return _method(step, registry) in WRITE_METHODS


def check_requirements(request: str, plan: WorkflowPlan, registry: Registry) -> list[str]:
    req = derive_requirements(request)
    steps = {s.id: s for s in [plan.trigger, *plan.steps]}
    edges = _edges(plan)
    children: dict[str, list[tuple[int, str]]] = {}
    for src, idx, dst in edges:
        children.setdefault(src, []).append((idx, dst))
    missing: list[str] = []
    trigger_type = (plan.trigger.node_type or "").lower()

    if req.schedule and not trigger_type.endswith("scheduletrigger"):
        missing.append("schedule trigger (request runs on a schedule)")
    if req.event_trigger and trigger_type.endswith("scheduletrigger"):
        missing.append("event trigger (request reacts to an event, not a schedule)")
    has_slack = any((s.operation_ref or "").startswith("slack.") for s in plan.steps)
    if req.slack_message is True and not has_slack:
        missing.append("requested Slack notification")
    if req.slack_message is False and has_slack:
        missing.append("removal of the Slack notification")

    def paths_from(start: str) -> list[list[str]]:
        out: list[list[str]] = []
        stack = [(start, [start])]
        while stack:
            node, path = stack.pop()
            kids = children.get(node, [])
            if not kids:
                out.append(path)
                continue
            for _, dst in kids:
                if dst in path:
                    out.append(path)
                    continue
                stack.append((dst, [*path, dst]))
            if len(out) > 5000:
                break
        return out

    paths = paths_from(plan.trigger.id)
    if req.webhook_response:
        responses = [[steps[sid] for sid in path if steps[sid].kind == "respond"] for path in paths]
        if trigger_type != "n8n-nodes-base.webhook" or plan.trigger.parameters.get("responseMode") != "responseNode":
            missing.append("inbound webhook configured to use response nodes")
        if any(len(nodes) != 1 for nodes in responses):
            missing.append("exactly one reachable webhook response on each path")
        configured_codes = {
            str(node.parameters.get("options", {}).get("responseCode", 200))
            for nodes in responses for node in nodes
        }
        for code in sorted(webhook_response_codes(request)):
            if str(code) not in configured_codes:
                missing.append(f"reachable HTTP {code} webhook response")
        statuses = re.findall(
            r"\b(?:return|respond|reply)\b[^.\n]{0,100}\bstatus\s+[`'\"]?([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b",
            request, re.I,
        )
        if statuses:
            response_expressions = " ".join(
                str(step.parameters.get(key, ""))
                for step in plan.steps if any(step.id in path for path in paths)
                for key in ("responseBody", "jsCode")
            )
            for status in dict.fromkeys(statuses):
                if not re.search(rf"(?<!\w){re.escape(status)}(?!\w)", response_expressions):
                    missing.append(f"webhook response outcome {status}")
        response_blob = " ".join(
            str(step.parameters.get(key, ""))
            for step in plan.steps
            for key in ("responseBody", "jsCode", "condition")
        )
        low_req = request.lower()
        if "estimatedrefundcents" in low_req.replace("_", "") or (
            "unitpricecents" in low_req.replace("_", "") and "refund" in low_req
        ):
            if "estimatedrefundcents" not in response_blob.lower().replace("_", ""):
                missing.append("refund transform producing estimatedRefundCents")
        if "previousquantity" in low_req.replace("_", "") and "currentquantity" in low_req.replace("_", ""):
            if "previousquantity" not in response_blob.lower() or "currentquantity" not in response_blob.lower():
                missing.append("restock classify using previousQuantity and currentQuantity")
        if "giftmessage" in low_req.replace("_", "") and "trim" in low_req:
            if "giftmessage" not in response_blob.lower() or ".trim(" not in response_blob.lower():
                missing.append("giftMessage trim transform")
    writes = {sid for sid, s in steps.items() if _is_write(s, registry)}

    if req.duplicate_terminal:
        ok = False
        for path in paths:
            lookups = [
                i for i, sid in enumerate(path)
                if steps[sid].kind in {"http", "graphql"} and sid not in writes
            ]
            if not lookups or any(sid in writes for sid in path):
                continue
            after = path[lookups[0] + 1 :]
            if any(steps[sid].kind in {"if", "switch"} for sid in after) and len(after) >= 2:
                ok = True
                break
        if not ok:
            missing.append("duplicate/exists branch that ends without writes after a lookup")

    if req.customer_decision:
        cust_lookup = [
            sid for sid in steps
            if "customer" in (steps[sid].operation_ref or "").lower() and sid not in writes
        ]
        cust_write = [
            sid for sid in writes if "customer" in (steps[sid].operation_ref or "").lower()
        ]
        decided = False
        for path in paths:
            if not cust_lookup or not any(c in path for c in cust_lookup):
                continue
            i = min(path.index(c) for c in cust_lookup if c in path)
            if any(steps[sid].kind in {"if", "switch"} for sid in path[i + 1 :]):
                decided = True
                break
        if not (cust_lookup and cust_write and decided):
            missing.append("customer decision (lookup customer, then reuse or create)")

    if req.create_order and not any(
        "order" in (steps[w].operation_ref or "").lower()
        and "customer" not in (steps[w].operation_ref or "").lower()
        for w in writes
    ):
        missing.append("order create write")

    if req.streams:
        switches = [s for s in plan.steps if s.kind == "switch"]
        lane_switch = None
        for sw in switches:
            values = {
                str(r.get("rightValue") or r.get("key") or "").lower()
                for r in (sw.parameters or {}).get("rules") or []
            }
            if all(name.lower() in values for name in req.streams):
                lane_switch = sw
                break
        if lane_switch is None:
            missing.append("stream Switch with outputs for: " + ", ".join(req.streams))
        else:
            depth = next(
                (len(p) for p in paths if lane_switch.id in p), 99
            )
            if depth and min(p.index(lane_switch.id) for p in paths if lane_switch.id in p) > 4:
                missing.append("stream Switch must come immediately after envelope validation")
            rules = (lane_switch.parameters or {}).get("rules") or []
            outs = dict(children.get(lane_switch.id, []))
            for idx, rule in enumerate(rules):
                target = outs.get(idx)
                name = rule.get("rightValue") or rule.get("key")
                if not target or steps[target].kind != "switch":
                    missing.append(f"{name} lane needs its own event-type Switch")
                    continue
                lane_paths = paths_from(target)
                has_exception = any(
                    any(steps[sid].kind == "if" and "exception" in steps[sid].title.lower() for sid in p)
                    for p in lane_paths
                )
                if not has_exception:
                    missing.append(f"{name} lane needs success and exception branches")
            if req.unknown_stream and len(rules) not in outs:
                missing.append("unknown-stream output on the stream Switch")

    if req.threshold is not None:
        n = str(req.threshold)
        found = False
        for s in plan.steps:
            blob = " ".join(
                [
                    s.title,
                    str((s.parameters or {}).get("condition") or ""),
                    str((s.parameters or {}).get("jsCode") or ""),
                ]
            )
            if s.kind == "if":
                cond = str((s.parameters or {}).get("condition") or "")
                if ">" in cond and (n in cond or "threshold" in cond.lower() or n in s.title):
                    found = True
                if "flagged" in cond.lower() or "result === 'flagged'" in cond.replace('"', "'"):
                    found = True
            if s.kind == "code" and (
                f">{n}" in blob
                or f"flagged_if_gt:{n}" in blob
                or ("> " + n) in blob
                or (">" + n) in blob
            ):
                found = True
        if not found:
            missing.append(f"threshold branch (difference > {n})")

    if req.missing_mapping:
        mapping_lookups = {
            sid for sid in steps if "mapping" in (steps[sid].operation_ref or "").lower()
        }
        ok = any(
            any(m in p for m in mapping_lookups)
            and steps[p[-1]].kind == "review"
            and "missing" in steps[p[-1]].title.lower()
            for p in paths
        )
        if not ok:
            missing.append("missing SKU mapping → review branch")

    if req.no_order_writes:
        bad = [
            steps[w].operation_ref
            for w in writes
            if any(h in (steps[w].operation_ref or "").lower() for h in ORDER_WRITE_HINTS)
        ]
        if bad:
            missing.append("no order writes (plan writes: " + ", ".join(sorted(set(bad))) + ")")

    if req.publish_readiness:
        put_ops = [
            steps[w].operation_ref
            for w in writes
            if (steps[w].operation_ref or "").endswith("put_publish_request")
            or "/publish-requests" in (steps[w].operation_ref or "").lower()
        ]
        if not put_ops:
            # Also accept path-based match via registry capability
            put_ops = [
                steps[w].operation_ref
                for w in writes
                if "publish" in (steps[w].operation_ref or "").lower()
                and _method(steps[w], registry) == "PUT"
            ]
        if not put_ops:
            missing.append("required API write PUT /publish-requests/{requestId} is missing")
        unrelated = [
            steps[w].operation_ref
            for w in writes
            if steps[w].operation_ref not in put_ops
            and (
                "slack" in (steps[w].operation_ref or "").lower()
                or "email" in (steps[w].operation_ref or "").lower()
                or "notify" in (steps[w].operation_ref or "").lower()
                or (steps[w].node_type or "").endswith("slack")
            )
        ]
        if unrelated:
            missing.append(
                "required API write was replaced by unrelated operation: "
                + ", ".join(sorted(set(unrelated)))
            )
        titles = " ".join(s.title.lower() for s in plan.steps)
        for label in ("already live", "needs fixes", "ready for review", "lookup failure"):
            if label not in titles and label.replace(" ", "_") not in " ".join(
                s.id for s in plan.steps
            ):
                missing.append(f"visible branch for {label}")

    return missing
