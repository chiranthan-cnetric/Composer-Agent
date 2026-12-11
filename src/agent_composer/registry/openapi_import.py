from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_composer.registry.models import Capability


def import_openapi_operations(path: Path, integration_id: str | None = None) -> list[Capability]:
    """Import REST operations from a local OpenAPI JSON file.

    Does not create webhook/event capabilities — OpenAPI alone never implies events.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    name = integration_id or _slug(data.get("info", {}).get("title") or path.stem)
    version = str(data.get("info", {}).get("version") or "openapi")
    caps: list[Capability] = []
    paths = data.get("paths") or {}
    for route, methods in paths.items():
        if not isinstance(methods, dict):
            continue
        for method, op in methods.items():
            if method.lower() not in {"get", "post", "put", "patch", "delete"}:
                continue
            if not isinstance(op, dict):
                continue
            op_id = op.get("operationId") or f"{name}.{method.lower()}_{_slug(route)}"
            if not op_id.startswith(f"{name}."):
                op_id = f"{name}.{op_id}"
            inputs = []
            for param in op.get("parameters") or []:
                if isinstance(param, dict) and param.get("name"):
                    inputs.append(param["name"])
            req = op.get("requestBody") or {}
            if req:
                inputs.append("requestBody")
            caps.append(
                Capability(
                    id=op_id,
                    integration=name,
                    source=f"local OpenAPI: {path.name}",
                    version=version,
                    trigger_or_operation=f"{method.upper()} {route}",
                    input_fields=inputs,
                    output_fields=["responseBody"],
                    auth=_infer_auth(data),
                    deployment_prerequisites=[
                        "OpenAPI documents REST/GraphQL HTTP operations only",
                        "Webhook/event contracts must be supplied separately",
                    ],
                    coverage="partial",
                    restrictions=["No event/webhook inferred from OpenAPI"],
                    n8n_node="n8n-nodes-base.httpRequest",
                    method=method.upper(),
                    path=route,
                )
            )
    return caps


def _slug(value: str) -> str:
    out = []
    for ch in value.lower():
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    text = "".join(out).strip("_")
    while "__" in text:
        text = text.replace("__", "_")
    return text or "service"


def _infer_auth(spec: dict[str, Any]) -> str:
    schemes = ((spec.get("components") or {}).get("securitySchemes")) or {}
    if not schemes:
        return "unspecified (configure after import)"
    names = ", ".join(schemes.keys())
    return f"OpenAPI securitySchemes: {names}"
