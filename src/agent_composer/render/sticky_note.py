from __future__ import annotations

from agent_composer.registry.loader import Registry
from agent_composer.schemas import WorkflowPlan


def build_sticky_content(plan: WorkflowPlan, registry: Registry) -> str:
    lines = [
        "## Agent Composer setup",
        "",
        f"**Workflow:** {plan.name}",
        f"**Summary:** {plan.summary}",
        "",
        "### Credentials to bind (unbound on import)",
    ]
    for p in plan.placeholders:
        lines.append(f"- `{p}`")
    lines.extend(["", "### Placeholders to replace"])
    for p in plan.placeholders:
        if p.startswith("PLACEHOLDER") or p.isupper():
            lines.append(f"- `{p}`")
    lines.extend(["", "### Provider-side registration / forwarding"])
    for note in plan.setup_notes:
        lines.append(f"- {note}")
    if plan.idempotency:
        lines.extend(["", "### Idempotency", f"- {plan.idempotency}"])
    if plan.guarantees:
        lines.extend(["", "### Guarantees"])
        for g in plan.guarantees:
            lines.append(f"- {g}")
    lines.extend(
        [
            "",
            "### Version assumptions",
            f"- n8n baseline: {registry.baseline.get('n8n_version', 'documented node typeVersions')}",
            f"- Node versions: {registry.baseline.get('node_versions', {})}",
            "",
            "### What was checked",
            "- Operation refs exist in the local verified registry",
            "- Graph connections and node typeVersions validated statically",
            "- No live commerce APIs called during generation",
            "- Workflow exported inactive with credential id null",
        ]
    )
    # Capability sources for referenced ops
    lines.extend(["", "### Contract sources"])
    for ref in plan.operation_refs:
        cap = registry.get_capability(ref)
        if cap:
            lines.append(
                f"- `{ref}` — {cap.source} (v{cap.version}, coverage={cap.coverage})"
            )
    return "\n".join(lines)


def sticky_note_size(content: str) -> tuple[int, int]:
    """Grow the sticky note so long summaries / setup notes are not clipped in n8n."""
    lines = content.splitlines() or [""]
    # Approximate wrap width for ~12px markdown in the sticky.
    col_chars = 56
    wrapped = 0
    for line in lines:
        wrapped += max(1, (len(line) + col_chars - 1) // col_chars)
    height = max(860, min(2400, 48 + wrapped * 22))
    width = 520 if len(content) > 900 else 460
    if any(len(line) > 90 for line in lines):
        width = max(width, 560)
    return height, width
