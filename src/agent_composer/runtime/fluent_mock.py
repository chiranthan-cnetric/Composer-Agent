from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class WriteEvent:
    kind: str
    payload: dict[str, Any]


@dataclass
class FluentMock:
    """In-memory Fluent stand-in with retailer-scoped unique order refs.

    Exercises a mock of the deployment uniqueness/gate mechanism (not live Fluent).
    """

    retailer_id: str = "retailer-1"
    customers: dict[str, dict[str, Any]] = field(default_factory=dict)
    customers_by_ref: dict[str, list[str]] = field(default_factory=dict)
    orders_by_ref: dict[str, dict[str, Any]] = field(default_factory=dict)
    writes: list[WriteEvent] = field(default_factory=list)
    _ids: itertools.count = field(default_factory=lambda: itertools.count(1))
    _lock: threading.Lock = field(default_factory=threading.Lock)
    fail_order_create_times: int = 0
    timeout_after_commit: bool = False
    force_graphql_errors_on: set[str] = field(default_factory=set)

    def reset_writes(self) -> None:
        self.writes.clear()

    def seed_customer(self, *, ref: str, email: str | None = None) -> dict[str, Any]:
        cid = f"cust-{next(self._ids)}"
        row = {"id": cid, "ref": ref, "username": ref, "primaryEmail": email or ""}
        self.customers[cid] = row
        self.customers_by_ref.setdefault(ref, []).append(cid)
        return row

    def seed_order(self, *, ref: str, customer_id: str) -> dict[str, Any]:
        oid = f"ord-{next(self._ids)}"
        row = {"id": oid, "ref": ref, "status": "CREATED", "customer": {"id": customer_id}}
        self.orders_by_ref[ref] = row
        return row

    def execute(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        variables = variables or {}
        q = " ".join(query.split())

        if "createOrder" in q:
            return self._create_order(variables)
        if "createCustomer" in q:
            return self._create_customer(variables)
        if "customers(" in q or "customer(ref" in q:
            return self._lookup_customer(variables, include_list="customers(" in q)
        if "order(ref" in q:
            return self._lookup_order(variables)
        return {"errors": [{"message": f"Unsupported mock query: {q[:80]}"}]}

    def _lookup_order(self, variables: dict[str, Any]) -> dict[str, Any]:
        if self.force_graphql_errors_on & {"order", "order_lookup", "reconcile"}:
            return {"errors": [{"message": "synthetic order lookup error"}]}
        ref = str(variables.get("ref") or "")
        order = self.orders_by_ref.get(ref)
        return {"data": {"order": order}}

    def _lookup_customer(self, variables: dict[str, Any], *, include_list: bool) -> dict[str, Any]:
        if "customer" in self.force_graphql_errors_on:
            return {"errors": [{"message": "synthetic customer lookup error"}]}
        ref = str(variables.get("customerRef") or variables.get("ref") or "")
        ids = list(self.customers_by_ref.get(ref, []))
        edges = [{"node": self.customers[i]} for i in ids if i in self.customers]
        single = edges[0]["node"] if len(edges) == 1 else None
        data: dict[str, Any] = {"customer": single}
        if include_list:
            data["customers"] = {"edges": edges}
        return {"data": data}

    def _create_customer(self, variables: dict[str, Any]) -> dict[str, Any]:
        if "create_customer" in self.force_graphql_errors_on:
            return {"errors": [{"message": "synthetic createCustomer error"}]}
        inp = variables.get("input") or {}
        ref = str(inp.get("username") or inp.get("ref") or "")
        with self._lock:
            # Idempotent-ish: if exact ref already has one customer, return it
            existing = self.customers_by_ref.get(ref) or []
            if len(existing) == 1:
                row = self.customers[existing[0]]
                self.writes.append(WriteEvent("create_customer_reuse", {"id": row["id"], "ref": ref}))
                return {"data": {"createCustomer": row}}
            row = {
                "id": f"cust-{next(self._ids)}",
                "ref": ref,
                "username": ref,
                "primaryEmail": inp.get("primaryEmail") or "",
            }
            self.customers[row["id"]] = row
            self.customers_by_ref.setdefault(ref, []).append(row["id"])
            self.writes.append(WriteEvent("create_customer", {"id": row["id"], "ref": ref}))
            return {"data": {"createCustomer": row}}

    def _create_order(self, variables: dict[str, Any]) -> dict[str, Any]:
        if "create_order" in self.force_graphql_errors_on:
            return {"errors": [{"message": "synthetic createOrder error"}]}
        inp = variables.get("input") or {}
        ref = str(inp.get("ref") or "")
        customer = inp.get("customer") or {}
        customer_id = str(customer.get("id") or "")
        with self._lock:
            if ref in self.orders_by_ref:
                # Unique constraint / gate: reject duplicate create
                existing = self.orders_by_ref[ref]
                self.writes.append(
                    WriteEvent("create_order_rejected_duplicate", {"id": existing["id"], "ref": ref})
                )
                return {
                    "errors": [{"message": f"Order ref already exists: {ref}"}],
                    "data": {"createOrder": None},
                }
            if self.fail_order_create_times > 0:
                self.fail_order_create_times -= 1
                self.writes.append(WriteEvent("create_order_failed", {"ref": ref}))
                return {"errors": [{"message": "synthetic pre-commit createOrder failure"}]}

            row = {
                "id": f"ord-{next(self._ids)}",
                "ref": ref,
                "status": "CREATED",
                "customer": {"id": customer_id},
            }
            self.orders_by_ref[ref] = row
            self.writes.append(
                WriteEvent("create_order", {"id": row["id"], "ref": ref, "customer_id": customer_id})
            )
            if self.timeout_after_commit:
                self.timeout_after_commit = False
                # Committed, but client sees transport timeout / unknown status
                return {"__transport_timeout__": True, "data": {"createOrder": row}}
            return {"data": {"createOrder": row}}
