from __future__ import annotations

import os
from typing import Any


def maybe_import_check(workflow: dict[str, Any], n8n_base_url: str) -> str:
    """Best-effort inactive import probe. Never fails generation."""
    try:
        import httpx
    except ImportError:
        return "skipped_no_httpx"

    base = n8n_base_url.rstrip("/")
    api_key = os.environ.get("N8N_API_KEY") or os.environ.get("AGENT_COMPOSER_N8N_API_KEY")
    try:
        with httpx.Client(timeout=3.0) as client:
            health = client.get(f"{base}/healthz")
            if health.status_code >= 500:
                root = client.get(base)
                if root.status_code >= 500:
                    return "skipped_unreachable"
            if not api_key:
                return "skipped_no_api_key"
            payload = {
                "name": workflow.get("name") or "Agent Composer Import",
                "nodes": workflow.get("nodes") or [],
                "connections": workflow.get("connections") or {},
                "settings": workflow.get("settings") or {"executionOrder": "v1"},
                "staticData": None,
            }
            resp = client.post(
                f"{base}/api/v1/workflows",
                headers={"X-N8N-API-KEY": api_key},
                json=payload,
            )
            if resp.status_code in {200, 201}:
                return "pass_imported_inactive"
            return f"fail_import_http_{resp.status_code}"
    except Exception:
        return "skipped_unreachable"
