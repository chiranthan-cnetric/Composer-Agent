from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from agent_composer.runtime.commerce_mock import CommerceMock


@dataclass
class PaidFulfillmentResult:
    outcome: str
    terminal_node: str
    success: bool
    external_ref: str | None = None
    reservation_writes: int = 0
    fulfillment_writes: int = 0
    alert_writes: int = 0
    path: list[str] = field(default_factory=list)


def simulate_paid_fulfillment(
    event: dict[str, Any],
    *,
    commerce: CommerceMock,
    drop_fulfillment_response: bool = False,
) -> PaidFulfillmentResult:
    """Python control-flow twin of the paid → inventory → fulfillment recipe."""
    path: list[str] = []
    baseline_res = len([w for w in commerce.writes if w.kind == "put_reservation"])
    baseline_ful = len([w for w in commerce.writes if w.kind == "put_order"])
    baseline_alert = len([w for w in commerce.writes if w.kind == "put_alert"])

    def finish(outcome: str, terminal: str, success: bool, external_ref: str | None) -> PaidFulfillmentResult:
        return PaidFulfillmentResult(
            outcome=outcome,
            terminal_node=terminal,
            success=success,
            external_ref=external_ref,
            reservation_writes=len([w for w in commerce.writes if w.kind == "put_reservation"])
            - baseline_res,
            fulfillment_writes=len([w for w in commerce.writes if w.kind == "put_order"]) - baseline_ful,
            alert_writes=len([w for w in commerce.writes if w.kind == "put_alert"]) - baseline_alert,
            path=path,
        )

    path.append("Validate Paid Order Event")
    required = [
        "eventId",
        "storefrontId",
        "orderId",
        "eventType",
        "paymentStatus",
        "currency",
        "paidAt",
        "shippingAddress",
        "lineItems",
    ]
    missing = [k for k in required if event.get(k) in (None, "")]
    lines = event.get("lineItems")
    if missing or not isinstance(lines, list) or not lines:
        path.append("Reject Malformed Or Non-Paid Event")
        return finish("rejected_malformed", "Reject Malformed Or Non-Paid Event", False, None)
    if str(event.get("paymentStatus", "")).lower() != "paid":
        path.append("Reject Malformed Or Non-Paid Event")
        return finish("ignored_non_paid", "Reject Malformed Or Non-Paid Event", True, None)
    if str(event.get("eventType", "")).lower() in {"cancelled", "canceled"}:
        path.append("Reject Malformed Or Non-Paid Event")
        return finish("ignored_cancelled", "Reject Malformed Or Non-Paid Event", True, None)
    bad = any(
        not l or not l.get("lineId") or not l.get("sku") or not (int(l.get("quantity") or 0) > 0)
        for l in lines
    )
    if bad:
        path.append("Reject Malformed Or Non-Paid Event")
        return finish("rejected_malformed", "Reject Malformed Or Non-Paid Event", False, None)

    external_ref = f"{event['storefrontId']}:{event['orderId']}"
    canonical = sorted(
        [
            {
                "lineId": str(l["lineId"]),
                "sku": str(l["sku"]),
                "quantity": int(l["quantity"]),
            }
            for l in lines
        ],
        key=lambda x: x["lineId"],
    )

    path.append("Lookup Fulfillment Order")
    status, body = commerce.get_order(external_ref)
    if status == 404:
        lookup = "absent"
        existing = None
    else:
        existing = body.get("order") or body
        existing_lines = sorted(
            [
                {
                    "lineId": str(l.get("lineId") or ""),
                    "sku": str(l["sku"]),
                    "quantity": int(l["quantity"]),
                }
                for l in (existing.get("lineItems") or existing.get("lines") or [])
            ],
            key=lambda x: x["lineId"],
        )
        lookup = "exists_match" if existing_lines == canonical else "exists_conflict"

    if lookup == "exists_match":
        path.append("Duplicate Paid Event Already Fulfilled")
        return finish("duplicate_success", "Duplicate Paid Event Already Fulfilled", True, external_ref)
    if lookup == "exists_conflict":
        path.append("Alert Conflicting Order Details")
        commerce.put_alert(
            f"{external_ref}:fulfillment_conflict",
            {
                "storefrontId": event["storefrontId"],
                "orderId": event["orderId"],
                "reason": "fulfillment_conflict",
                "affectedSkus": [l["sku"] for l in canonical],
                "externalRef": external_ref,
            },
        )
        return finish("conflict_review", "Alert Conflicting Order Details", False, external_ref)

    path.append("Lookup Existing Reservation")
    status, body = commerce.get_reservation(external_ref)
    reservation_id = None
    if status == 200:
        reservation = body.get("reservation") or body
        reservation_id = reservation.get("reservationId") or reservation.get("id")
        path.append("Create Fulfillment Order")
        return _create_fulfillment(
            commerce,
            event,
            external_ref,
            canonical,
            reservation_id,
            path,
            finish,
            drop_fulfillment_response=drop_fulfillment_response,
            baseline_res=baseline_res,
            baseline_ful=baseline_ful,
            baseline_alert=baseline_alert,
        )

    path.append("Reserve Basket Primary Warehouse")
    status, body = commerce.put_reservation(
        external_ref, commerce.primary_warehouse, canonical
    )
    if status < 400 and (body.get("reservation") or {}).get("reservationId"):
        reservation_id = body["reservation"]["reservationId"]
        path.append("Create Fulfillment Order")
        return _create_fulfillment(
            commerce,
            event,
            external_ref,
            canonical,
            reservation_id,
            path,
            finish,
            drop_fulfillment_response=drop_fulfillment_response,
            baseline_res=baseline_res,
            baseline_ful=baseline_ful,
            baseline_alert=baseline_alert,
        )

    path.append("Reconcile Reservation After Primary Attempt")
    status, body = commerce.get_reservation(external_ref)
    if status == 200:
        reservation_id = (body.get("reservation") or body).get("reservationId")
        path.append("Create Fulfillment Order")
        return _create_fulfillment(
            commerce,
            event,
            external_ref,
            canonical,
            reservation_id,
            path,
            finish,
            drop_fulfillment_response=drop_fulfillment_response,
            baseline_res=baseline_res,
            baseline_ful=baseline_ful,
            baseline_alert=baseline_alert,
        )

    path.append("Reserve Basket Backup Warehouse")
    status, body = commerce.put_reservation(
        external_ref, commerce.backup_warehouse, canonical
    )
    if status < 400 and (body.get("reservation") or {}).get("reservationId"):
        reservation_id = body["reservation"]["reservationId"]
        path.append("Create Fulfillment Order")
        return _create_fulfillment(
            commerce,
            event,
            external_ref,
            canonical,
            reservation_id,
            path,
            finish,
            drop_fulfillment_response=drop_fulfillment_response,
            baseline_res=baseline_res,
            baseline_ful=baseline_ful,
            baseline_alert=baseline_alert,
        )

    path.append("Reconcile Reservation After Backup Attempt")
    status, body = commerce.get_reservation(external_ref)
    if status == 200:
        reservation_id = (body.get("reservation") or body).get("reservationId")
        path.append("Create Fulfillment Order")
        return _create_fulfillment(
            commerce,
            event,
            external_ref,
            canonical,
            reservation_id,
            path,
            finish,
            drop_fulfillment_response=drop_fulfillment_response,
            baseline_res=baseline_res,
            baseline_ful=baseline_ful,
            baseline_alert=baseline_alert,
        )

    path.append("Alert Inventory Shortage Hold")
    commerce.put_alert(
        f"{external_ref}:inventory_shortage",
        {
            "storefrontId": event["storefrontId"],
            "orderId": event["orderId"],
            "reason": "inventory_shortage",
            "affectedSkus": [l["sku"] for l in canonical],
            "externalRef": external_ref,
        },
    )
    return finish("shortage_hold", "Alert Inventory Shortage Hold", False, external_ref)


def _create_fulfillment(
    commerce: CommerceMock,
    event: dict[str, Any],
    external_ref: str,
    canonical: list[dict[str, Any]],
    reservation_id: str,
    path: list[str],
    finish,
    *,
    drop_fulfillment_response: bool,
    baseline_res: int,
    baseline_ful: int,
    baseline_alert: int,
) -> PaidFulfillmentResult:
    status, body = commerce.put_order(
        external_ref,
        reservation_id=reservation_id,
        shipping_address=event.get("shippingAddress"),
        currency=event["currency"],
        line_items=canonical,
    )
    if drop_fulfillment_response:
        # Simulate client timeout after server commit
        path.append("Reconcile Fulfillment After Unknown Status")
        status2, body2 = commerce.get_order(external_ref)
        if status2 == 200:
            path.append("Reconcile Found Existing Fulfillment")
            return finish(
                "reconciled_after_timeout",
                "Reconcile Found Existing Fulfillment",
                True,
                external_ref,
            )
        path.append("Alert Fulfillment Permanent Or Unknown Failure")
        commerce.put_alert(
            f"{external_ref}:fulfillment_failure",
            {
                "storefrontId": event["storefrontId"],
                "orderId": event["orderId"],
                "reason": "fulfillment_failure",
                "affectedSkus": [l["sku"] for l in canonical],
                "externalRef": external_ref,
            },
        )
        return finish(
            "fulfillment_failure",
            "Alert Fulfillment Permanent Or Unknown Failure",
            False,
            external_ref,
        )

    if status == 409:
        path.append("Reconcile Fulfillment After Unknown Status")
        path.append("Alert Fulfillment Permanent Or Unknown Failure")
        commerce.put_alert(
            f"{external_ref}:fulfillment_failure",
            {
                "storefrontId": event["storefrontId"],
                "orderId": event["orderId"],
                "reason": "fulfillment_failure",
                "affectedSkus": [l["sku"] for l in canonical],
                "externalRef": external_ref,
            },
        )
        return finish(
            "fulfillment_conflict",
            "Alert Fulfillment Permanent Or Unknown Failure",
            False,
            external_ref,
        )

    if status < 400 and (body.get("order") or {}).get("fulfillmentOrderId"):
        path.append("Fulfillment Complete")
        return finish("fulfilled", "Fulfillment Complete", True, external_ref)

    path.append("Reconcile Fulfillment After Unknown Status")
    status2, _ = commerce.get_order(external_ref)
    if status2 == 200:
        path.append("Reconcile Found Existing Fulfillment")
        return finish(
            "reconciled_after_timeout",
            "Reconcile Found Existing Fulfillment",
            True,
            external_ref,
        )
    path.append("Alert Fulfillment Permanent Or Unknown Failure")
    return finish(
        "fulfillment_failure",
        "Alert Fulfillment Permanent Or Unknown Failure",
        False,
        external_ref,
    )


def simulate_concurrent_paid_events(
    event: dict[str, Any],
    *,
    commerce: CommerceMock,
    workers: int = 2,
) -> list[PaidFulfillmentResult]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(simulate_paid_fulfillment, event, commerce=commerce)
            for _ in range(workers)
        ]
        return [f.result() for f in futures]
