from __future__ import annotations

import json

from agent_composer.registry.loader import Registry


def build_model_context(registry: Registry, request: str) -> str:
    caps = registry.select_relevant(request)
    payload = {
        "n8n_baseline": registry.baseline,
        "capabilities": [
            {
                "id": c.id,
                "integration": c.integration,
                "source": c.source,
                "version": c.version,
                "trigger_or_operation": c.trigger_or_operation,
                "input_fields": c.input_fields,
                "output_fields": c.output_fields,
                "auth": c.auth,
                "deployment_prerequisites": c.deployment_prerequisites,
                "coverage": c.coverage,
                "restrictions": c.restrictions,
                "n8n_node": c.n8n_node,
                "method": c.method,
                "path": c.path,
            }
            for c in caps
        ],
        "nodes": [
            {
                "type": n.type,
                "type_version": n.type_version,
                "ports": n.ports,
                "parameter_shape": n.parameter_shape,
                "credential_types": n.credential_types,
                "notes": n.notes,
            }
            for n in registry.nodes.values()
        ],
        "rules": [
            "Never invent operations not listed in capabilities",
            "Preserve Shopify orders/paid vs orders/create distinction",
            "Medusa has no native n8n trigger",
            "Vendura.js is distinct from Vendure",
            "OpenAPI does not establish webhook events",
            "Leave credentials unbound with id null",
        ],
    }
    return json.dumps(payload, indent=2)
