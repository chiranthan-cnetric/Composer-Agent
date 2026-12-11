from __future__ import annotations

from agent_composer.registry.loader import Registry
from agent_composer.schemas import WorkflowPlan


def validate_plan(plan: WorkflowPlan, registry: Registry) -> list[str]:
    errors: list[str] = []
    known = registry.known_operation_ids()
    core_ok = {"core.webhook", "core.schedule"}

    refs = set(plan.operation_refs)
    if plan.trigger.operation_ref:
        refs.add(plan.trigger.operation_ref)
    for step in plan.steps:
        if step.operation_ref:
            refs.add(step.operation_ref)

    for ref in sorted(refs):
        if ref in core_ok:
            continue
        if ref not in known:
            errors.append(f"Unknown operation_ref '{ref}' is not in the verified registry")

    for step in [plan.trigger, *plan.steps]:
        cap = registry.get_capability(step.operation_ref) if step.operation_ref else None
        expected_node = cap.n8n_node if cap else None
        # Display names are not evidence — compare the concrete node type from the capability.
        if expected_node and step.node_type and step.node_type != expected_node:
            # Renderer will correct httpRequest defaults; flag only hard mismatches.
            if not (
                step.node_type == "n8n-nodes-base.httpRequest"
                and expected_node != "n8n-nodes-base.httpRequest"
            ):
                if step.node_type not in {expected_node, "n8n-nodes-base.httpRequest"}:
                    errors.append(
                        f"Step '{step.id}' node_type '{step.node_type}' does not match "
                        f"capability {step.operation_ref} node '{expected_node}'"
                    )
        check_type = expected_node or step.node_type
        if check_type and check_type not in registry.nodes:
            if check_type != "n8n-nodes-base.noOp":
                errors.append(f"Unknown n8n node type '{check_type}' on step '{step.id}'")
        elif step.node_type and step.node_type not in registry.nodes:
            if step.node_type != "n8n-nodes-base.noOp":
                errors.append(f"Unknown n8n node type '{step.node_type}' on step '{step.id}'")

    trigger_topic = (plan.trigger.parameters or {}).get("topic")
    if plan.trigger.operation_ref == "shopify.orders_paid":
        if trigger_topic != "orders/paid":
            errors.append("shopify.orders_paid requires trigger topic orders/paid")
    if "fluent.create_order" in refs and plan.trigger.operation_ref == "shopify.orders_create":
        errors.append("Fluent create-order acceptance workflow must not use Shopify orders/create trigger")

    if "fluent.create_order" in refs and plan.trigger.operation_ref == "shopify.orders_paid":
        step_ids = {s.id for s in plan.steps}
        required = {
            "classify_order_lookup",
            "duplicate_noop",
            "get_customer",
            "classify_customer_lookup",
            "create_customer",
            "reuse_customer",
            "reconcile_before_create",
            "create_order",
            "classify_order_create",
            "review_order_lookup",
        }
        missing = sorted(required - step_ids)
        if missing:
            errors.append(
                "Shopify→Fluent plan missing required control-flow steps: " + ", ".join(missing)
            )
        if not any(b.true_next == "duplicate_noop" for b in plan.branches):
            errors.append("Duplicate paid path must terminate at duplicate_noop")
        if not plan.idempotency or "gate" not in plan.idempotency.lower() and "unique" not in plan.idempotency.lower():
            # require honest concurrency language
            if not plan.idempotency or "concurrent" not in (plan.idempotency or "").lower():
                errors.append(
                    "Shopify→Fluent idempotency must disclose concurrent uniqueness/gate requirements"
                )
        create_step = next((s for s in plan.steps if s.id == "create_order"), None)
        if create_step and create_step.on_error == "retry":
            errors.append("fluent.create_order must not blind-retry on timeout; use reconcile/review")

    step_ids = {plan.trigger.id, *[s.id for s in plan.steps]}
    if len(step_ids) != 1 + len(plan.steps):
        errors.append("Plan step ids must be unique")

    for branch in plan.branches:
        for nxt in (branch.true_next, branch.false_next):
            if nxt and nxt not in step_ids:
                errors.append(f"Branch '{branch.name}' references unknown step '{nxt}'")
        if branch.step_id and branch.step_id not in step_ids:
            errors.append(f"Branch '{branch.name}' step_id '{branch.step_id}' is unknown")

    errors.extend(_structural_errors(plan))
    return errors


def _is_trigger_type(node_type: str | None) -> bool:
    t = (node_type or "").lower()
    return t == "n8n-nodes-base.webhook" or t.endswith("trigger")


def _structural_errors(plan: WorkflowPlan) -> list[str]:
    from agent_composer.render.workflow import plan_edges

    errors: list[str] = []
    # A trigger without node_type renders as a webhook.
    if plan.trigger.node_type and not _is_trigger_type(plan.trigger.node_type):
        errors.append(
            f"Trigger '{plan.trigger.id}' uses '{plan.trigger.node_type}', which is not a trigger node"
        )
    for step in plan.steps:
        if _is_trigger_type(step.node_type):
            errors.append(f"Step '{step.id}' is a second trigger; use one trigger per workflow")

    edges = plan_edges(plan)
    children: dict[str, set[str]] = {}
    sources_by_index: dict[str, set[int]] = {}
    for src, idx, dst in edges:
        children.setdefault(src, set()).add(dst)
        sources_by_index.setdefault(src, set()).add(idx)

    seen: set[str] = set()
    stack = [plan.trigger.id]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(children.get(node, ()))
    unreachable = [s.id for s in plan.steps if s.id not in seen]
    if unreachable:
        errors.append("Steps not reachable from the trigger: " + ", ".join(unreachable))

    for step in plan.steps:
        outs = sources_by_index.get(step.id, set())
        if step.kind == "if" and not {0, 1} <= outs:
            errors.append(f"IF step '{step.id}' needs both true and false branches")
        if step.kind == "switch" and len(outs) < 2:
            errors.append(f"Switch step '{step.id}' needs at least two connected outputs")
    return errors
