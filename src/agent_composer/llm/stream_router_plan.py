from __future__ import annotations

import re

from agent_composer.llm.plan_builder import PlanBuilder
from agent_composer.schemas import PlanStep, WorkflowPlan


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def build_stream_router_plan(streams: dict[str, list[str]]) -> WorkflowPlan:
    b = PlanBuilder()
    b.code("validate", "Validate Envelope", "validate_stream_envelope", "envelope_ok")
    b.if_(
        "envelope_ok",
        "Envelope Valid?",
        "={{ $json.envelopeStatus === 'valid' }}",
        "stream_switch",
        "reject",
    )
    b.end("reject", "Reject Invalid Envelope", review=True)

    lane_entries = []
    for stream, event_types in streams.items():
        s = _slug(stream)
        lane_entries.append((stream, f"{s}_type_switch"))
        cases = []
        for event_type in event_types:
            t = _slug(event_type)
            exc_if = f"{s}_{t}_exception"
            cases.append((event_type, exc_if))
            b.if_(
                exc_if,
                f"{stream}: {event_type} Exception?",
                "={{ $json.outcome === 'exception' }}",
                f"{s}_{t}_alert",
                f"{s}_{t}_record",
            )
            b.http(
                f"{s}_{t}_record",
                f"{stream}: Record {event_type}",
                "streams.record_event",
                on_error="retry",
                body="={{({ eventId: $json.eventId, stream: $json.stream, eventType: $json.eventType, payload: $json.payload || null })}}",
            )
            b.http(
                f"{s}_{t}_alert",
                f"{stream}: Alert {event_type} Exception",
                "ops.put_alert",
                on_error="retry",
                alertReason=f"{s}_{t}_exception",
                alertBody="stream",
            )
        b.switch(
            f"{s}_type_switch",
            f"{stream}: Switch Event Type",
            "={{ $json.eventType }}",
            cases,
            f"{s}_unknown_type",
        )
        b.end(f"{s}_unknown_type", f"{stream}: Review Unknown Event Type", review=True)

    b.switch("stream_switch", "Switch Stream", "={{ $json.stream }}", lane_entries, "unknown_stream")
    b.end("unknown_stream", "Review Unknown Stream", review=True)

    # Stream switch must sit right after envelope validation on the canvas.
    order = {"validate": 0, "envelope_ok": 1, "reject": 2, "stream_switch": 3, "unknown_stream": 4}
    b.steps.sort(key=lambda st: order.get(st.id, 10))

    lane_notes = [f"{k}: {', '.join(v)}" for k, v in streams.items()]
    return WorkflowPlan(
        name="Multi-Stream Event Router",
        summary=(
            "One authenticated webhook → envelope validation → Switch Stream ("
            + ", ".join(streams)
            + ", unknown) → per-stream event-type Switch → success record or exception alert."
        ),
        trigger=PlanStep(
            id="trigger",
            kind="trigger",
            title="Event Stream Webhook",
            operation_ref="streams.envelope_webhook",
            node_type="n8n-nodes-base.webhook",
            parameters={"httpMethod": "POST", "path": "event-streams", "authentication": "headerAuth"},
            on_error="stop",
            next="validate",
        ),
        steps=b.steps,
        branches=b.branches,
        operation_refs=["streams.envelope_webhook", "streams.record_event", "ops.put_alert"],
        placeholders=[
            "STREAMS_BASE_URL",
            "OPS_BASE_URL",
            "PLACEHOLDER_WEBHOOK_HEADER_AUTH",
            "PLACEHOLDER_STREAMS_HEADER_AUTH",
            "PLACEHOLDER_OPS_HEADER_AUTH",
        ],
        setup_notes=[
            "Leave inactive on import; bind webhook, streams and ops httpHeaderAuth.",
            "Env: STREAMS_BASE_URL, OPS_BASE_URL.",
            "Envelope requires eventId, stream, eventType; orderId is optional (Inventory events have none).",
            "Event types per stream come from data/contracts/demo_streams.yaml: " + "; ".join(lane_notes),
            "outcome=exception → ops alert (alertRef stream:eventId); otherwise record to the stream ledger.",
            "Writes retry up to 3 times (replay-safe per eventId) and then fail the execution visibly.",
            "Synthetic tests: one success and one exception per lane; unknown stream; unknown event type.",
        ],
        idempotency="Stream ledger PUT is idempotent per eventId; alerts upsert per stream:eventId.",
        guarantees=[
            "every stream has its own lane with an event-type Switch",
            "invalid envelope and unknown stream never write",
        ],
    )
