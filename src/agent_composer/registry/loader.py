from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent_composer.registry.models import Capability, NodeDefinition
from agent_composer.registry.openapi_import import import_openapi_operations


@dataclass
class Registry:
    baseline: dict[str, Any]
    capabilities: dict[str, Capability] = field(default_factory=dict)
    nodes: dict[str, NodeDefinition] = field(default_factory=dict)
    integrations: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get_capability(self, cap_id: str) -> Capability | None:
        return self.capabilities.get(cap_id)

    def known_operation_ids(self) -> set[str]:
        return set(self.capabilities.keys())

    def select_relevant(self, request: str) -> list[Capability]:
        text = request.lower()
        scored: list[tuple[int, Capability]] = []
        for cap in self.capabilities.values():
            score = 0
            tokens = [
                cap.integration.lower().replace("_", " "),
                cap.id.lower(),
                cap.trigger_or_operation.lower(),
                *cap.integration.lower().split("_"),
            ]
            for token in tokens:
                if token and token in text:
                    score += 2
            aliases = {
                "shopify_plus": ["shopify"],
                "fluent_commerce": ["fluent"],
                "ibm_sterling_oms": ["sterling", "ibm sterling"],
                "hcl_commerce": ["hcl"],
                "commercetools": ["commercetools", "commerce tools"],
                "openoms": ["openoms", "open oms"],
                "private_oms": ["private", "openapi", "local contract"],
                "demo_commerce": [
                    "fulfillment",
                    "warehouse",
                    "reservation",
                    "inventory",
                    "storefront",
                    "paid order",
                    "operations",
                    "webhook",
                ],
                "demo_order_service": [
                    "order lifecycle",
                    "cancellation",
                    "cancelled",
                    "shipment",
                    "return request",
                    "backorder",
                    "allowSplit",
                    "order service",
                    "event decision",
                ],
            }
            for alias in aliases.get(cap.integration, []):
                if alias in text:
                    score += 2
            if score:
                scored.append((score, cap))
        scored.sort(key=lambda x: (-x[0], x[1].id))
        if not scored:
            return [c for c in self.capabilities.values() if c.integration == "core"]
        selected = [c for _, c in scored]
        for c in self.capabilities.values():
            if c.integration == "core" and c not in selected:
                selected.append(c)
        return selected

    def merge_capabilities(self, caps: list[Capability]) -> None:
        for cap in caps:
            self.capabilities[cap.id] = cap
            self.integrations.setdefault(cap.integration, {"id": cap.integration, "capabilities": []})


def load_registry(
    data_dir: Path,
    *,
    extra_contract_paths: list[Path] | None = None,
    openapi_paths: list[Path] | None = None,
) -> Registry:
    baseline_path = data_dir / "baseline.yaml"
    baseline = yaml.safe_load(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    nodes: dict[str, NodeDefinition] = {}
    nodes_dir = data_dir / "nodes"
    if nodes_dir.exists():
        for path in sorted(nodes_dir.glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            node = NodeDefinition(
                type=raw["type"],
                type_version=raw["type_version"],
                ports=raw.get("ports", {"main": {"in": 1, "out": 1}}),
                parameter_shape=raw.get("parameter_shape", {}),
                credential_types=list(raw.get("credential_types", [])),
                notes=raw.get("notes", ""),
                package=raw.get("package"),
            )
            nodes[node.type] = node

    for node_type, version in (baseline.get("node_versions") or {}).items():
        if node_type in nodes:
            nodes[node_type].type_version = version
        else:
            nodes[node_type] = NodeDefinition(
                type=node_type,
                type_version=version,
                ports={"main": {"in": 0, "out": 1}},
                parameter_shape={},
            )

    capabilities: dict[str, Capability] = {}
    integrations: dict[str, dict[str, Any]] = {}
    contracts_dir = data_dir / "contracts"
    contract_files = sorted(contracts_dir.glob("*.yaml")) if contracts_dir.exists() else []
    for path in contract_files:
        if path.name.startswith("_"):
            continue
        _load_contract_file(path, capabilities, integrations)

    for path in extra_contract_paths or []:
        iid = _load_contract_file(path, capabilities, integrations)
        integrations[iid]["user_supplied"] = True

    registry = Registry(
        baseline=baseline,
        capabilities=capabilities,
        nodes=nodes,
        integrations=integrations,
    )

    for path in openapi_paths or []:
        caps = import_openapi_operations(path)
        registry.merge_capabilities(caps)
        for cap in caps:
            meta = registry.integrations[cap.integration]
            meta.setdefault("display_name", cap.integration)
            meta.setdefault("aliases", [])
            meta.setdefault("categories", [])
            meta.setdefault("traits", {})
            meta["user_supplied"] = True

    return registry


def _load_contract_file(
    path: Path,
    capabilities: dict[str, Capability],
    integrations: dict[str, dict[str, Any]],
) -> str:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or not isinstance(raw.get("capabilities", []), list):
        raise ValueError(f"Contract {path.name} must be a mapping with a 'capabilities' list")
    integration_id = raw.get("id") or path.stem
    integrations[integration_id] = {
        "id": integration_id,
        "display_name": raw.get("display_name", integration_id),
        "notes": raw.get("notes", ""),
        "coverage": raw.get("coverage", "partial"),
        "distinct_from": raw.get("distinct_from"),
        "streams": raw.get("streams") or {},
        "aliases": [str(a).lower() for a in raw.get("aliases") or []],
        "categories": list(raw.get("categories") or []),
        "traits": dict(raw.get("traits") or {}),
        "source_file": str(path),
    }
    for item in raw.get("capabilities", []):
        cap = Capability.from_dict(integration_id, item)
        capabilities[cap.id] = cap
    return integration_id
