from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CommerceWrite:
    kind: str
    external_ref: str
    payload: dict[str, Any]


@dataclass
class CommerceMock:
    """In-memory inventory / fulfillment / ops APIs with unique-ref gates."""

    primary_warehouse: str = "WH-PRIMARY"
    backup_warehouse: str = "WH-BACKUP"
    stock: dict[str, dict[str, int]] = field(default_factory=dict)
    reservations: dict[str, dict[str, Any]] = field(default_factory=dict)
    orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    alerts: dict[str, dict[str, Any]] = field(default_factory=dict)
    writes: list[CommerceWrite] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def seed_stock(self, warehouse_id: str, sku: str, quantity: int) -> None:
        with self._lock:
            self.stock.setdefault(warehouse_id, {})[sku] = quantity

    def reset_writes(self) -> None:
        with self._lock:
            self.writes.clear()

    def get_reservation(self, external_ref: str) -> tuple[int, dict[str, Any]]:
        with self._lock:
            res = self.reservations.get(external_ref)
            if not res:
                return 404, {"error": "NOT_FOUND"}
            return 200, {"reservation": dict(res)}

    def put_reservation(
        self,
        external_ref: str,
        warehouse_id: str,
        lines: list[dict[str, Any]],
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            existing = self.reservations.get(external_ref)
            if existing:
                # Identical replay returns existing; different warehouse/lines keep the active one.
                return 200, {"reservation": dict(existing), "replayed": True}

            missing: list[str] = []
            wh_stock = self.stock.get(warehouse_id, {})
            for line in lines:
                sku = str(line["sku"])
                qty = int(line["quantity"])
                if wh_stock.get(sku, 0) < qty:
                    missing.append(sku)
            if missing:
                return 409, {
                    "code": "INSUFFICIENT_STOCK",
                    "error": "INSUFFICIENT_STOCK",
                    "affectedSkus": missing,
                }

            for line in lines:
                sku = str(line["sku"])
                qty = int(line["quantity"])
                wh_stock[sku] = wh_stock.get(sku, 0) - qty
            self.stock[warehouse_id] = wh_stock

            reservation = {
                "reservationId": f"res-{uuid.uuid4().hex[:10]}",
                "externalRef": external_ref,
                "warehouseId": warehouse_id,
                "lines": [
                    {"sku": str(l["sku"]), "quantity": int(l["quantity"])} for l in lines
                ],
                "status": "active",
            }
            self.reservations[external_ref] = reservation
            self.writes.append(
                CommerceWrite(kind="put_reservation", external_ref=external_ref, payload=reservation)
            )
            return 200, {"reservation": dict(reservation)}

    def get_order(self, external_ref: str) -> tuple[int, dict[str, Any]]:
        with self._lock:
            order = self.orders.get(external_ref)
            if not order:
                return 404, {"error": "NOT_FOUND"}
            return 200, {"order": dict(order)}

    def put_order(
        self,
        external_ref: str,
        *,
        reservation_id: str,
        shipping_address: Any,
        currency: str,
        line_items: list[dict[str, Any]],
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            existing = self.orders.get(external_ref)
            if existing:
                if _lines_equal(existing.get("lineItems") or [], line_items):
                    return 200, {"order": dict(existing), "replayed": True}
                return 409, {"error": "CONFLICT", "code": "CONFLICT"}

            order = {
                "fulfillmentOrderId": f"ful-{uuid.uuid4().hex[:10]}",
                "externalRef": external_ref,
                "reservationId": reservation_id,
                "shippingAddress": shipping_address,
                "currency": currency,
                "lineItems": [
                    {
                        "lineId": str(l.get("lineId") or ""),
                        "sku": str(l["sku"]),
                        "quantity": int(l["quantity"]),
                    }
                    for l in line_items
                ],
                "status": "created",
            }
            self.orders[external_ref] = order
            self.writes.append(
                CommerceWrite(kind="put_order", external_ref=external_ref, payload=order)
            )
            return 200, {"order": dict(order)}

    def put_alert(self, alert_ref: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self._lock:
            alert = {
                "alertRef": alert_ref,
                "status": "open",
                **{k: body.get(k) for k in ("storefrontId", "orderId", "reason", "affectedSkus", "externalRef")},
            }
            created = alert_ref not in self.alerts
            self.alerts[alert_ref] = alert
            if created:
                self.writes.append(
                    CommerceWrite(kind="put_alert", external_ref=alert_ref, payload=alert)
                )
            return 200, {"alert": dict(alert), "replayed": not created}


def _lines_equal(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    def norm(lines: list[dict[str, Any]]) -> list[tuple[str, str, int]]:
        out = [
            (str(l.get("lineId") or ""), str(l["sku"]), int(l["quantity"]))
            for l in lines
        ]
        return sorted(out)

    return norm(a) == norm(b)
