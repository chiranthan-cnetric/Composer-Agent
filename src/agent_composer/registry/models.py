from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Capability:
    id: str
    integration: str
    source: str
    version: str
    trigger_or_operation: str
    input_fields: list[str]
    output_fields: list[str]
    auth: str
    deployment_prerequisites: list[str]
    coverage: str
    restrictions: list[str] = field(default_factory=list)
    n8n_node: str | None = None
    method: str | None = None
    path: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def resource(self) -> str | None:
        # Business resource only (product/order/…). Do NOT fall back to n8n_parameters.resource —
        # that is the node API selector (e.g. Slack "message") and must not veto notify scoring.
        return self.extras.get("resource")

    @property
    def operation(self) -> str | None:
        # Prefer explicit business/API operation on the contract; else the built-in node operation.
        if "operation" in self.extras and self.extras.get("operation") is not None:
            return self.extras.get("operation")
        params = self.extras.get("n8n_parameters") or {}
        return params.get("operation")

    @property
    def n8n_resource(self) -> str | None:
        params = self.extras.get("n8n_parameters") or {}
        return params.get("resource")

    @property
    def event(self) -> str | None:
        return self.extras.get("event") or (self.extras.get("n8n_parameters") or {}).get("topic")

    @property
    def package(self) -> str | None:
        return self.extras.get("package")

    @property
    def availability(self) -> str:
        return str(self.extras.get("availability") or "available")

    @property
    def node_version(self) -> float | int | None:
        return self.extras.get("node_version")

    @property
    def output_shape(self) -> str | None:
        return self.extras.get("output_shape")

    @property
    def is_graphql_query(self) -> bool:
        op = (self.trigger_or_operation or "").lower()
        return op.startswith("query") or bool(self.extras.get("graphql"))

    @classmethod
    def from_dict(cls, integration: str, data: dict[str, Any]) -> "Capability":
        reserved = {
            "id",
            "source",
            "version",
            "trigger_or_operation",
            "input_fields",
            "output_fields",
            "auth",
            "deployment_prerequisites",
            "coverage",
            "restrictions",
            "n8n_node",
            "method",
            "path",
        }
        extras = {k: v for k, v in data.items() if k not in reserved}
        # Keep `operation` in extras when it is the resource action (get/create), not the legacy alias.
        if "trigger_or_operation" not in data and "operation" in data:
            extras.pop("operation", None)
        return cls(
            id=data["id"],
            integration=integration,
            source=data.get("source", ""),
            version=data.get("version", ""),
            trigger_or_operation=data.get("trigger_or_operation", data.get("operation", "")),
            input_fields=list(data.get("input_fields", [])),
            output_fields=list(data.get("output_fields", [])),
            auth=data.get("auth", ""),
            deployment_prerequisites=list(data.get("deployment_prerequisites", [])),
            coverage=data.get("coverage", "partial"),
            restrictions=list(data.get("restrictions", [])),
            n8n_node=data.get("n8n_node"),
            method=data.get("method"),
            path=data.get("path"),
            extras=extras,
        )


@dataclass
class NodeDefinition:
    type: str
    type_version: float | int
    ports: dict[str, Any]
    parameter_shape: dict[str, Any]
    credential_types: list[str] = field(default_factory=list)
    notes: str = ""
    package: str | None = None
