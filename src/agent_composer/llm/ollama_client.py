from __future__ import annotations

import json
import os
from typing import Any

from agent_composer.schemas import ClarificationResult, PlannerResponse, WorkflowPlan


SYSTEM_PROMPT = """You are Agent Composer. Produce ONE JSON object matching the provided schema.
Use ONLY the integration contracts and n8n node definitions supplied in context.
Never invent platform operations, events, fields, or native triggers.
Do not require the user to name vendors. Match intent to the best verified contracts:
- paid + cancel + shipment + return lifecycle → demo_order_service (order.get, event.get, event.put_decision)
- paid multi-storefront order → inventory → fulfillment → demo_commerce
If a required contract is missing, return result_type=clarification with a non-empty question field.
Prefer verified built-in n8n nodes when they support the exact operation.
For write workflows include idempotency using verified destination mechanisms when available.
Credentials and deployment URLs must remain placeholders.
When result_type=workflow_plan you MUST include non-null name, trigger, and steps.
When result_type=clarification you MUST include a non-empty question.
"""


class OllamaPlanner:
    def __init__(self, host: str, model: str, timeout_s: float | None = None) -> None:
        self.host = host.rstrip("/")
        self.model = model
        # Without a bound, a stalled runner blocks the CLI/web request forever.
        self.timeout_s = timeout_s or float(os.environ.get("AGENT_COMPOSER_OLLAMA_TIMEOUT", "240"))

    def plan(
        self,
        request: str,
        context: str,
        *,
        correction_errors: list[str] | None = None,
    ) -> WorkflowPlan | ClarificationResult:
        try:
            import ollama
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("ollama Python package is not installed") from exc

        client = ollama.Client(host=self.host, timeout=self.timeout_s)
        try:
            client.show(self.model)
        except Exception as exc:
            raise RuntimeError(
                f"Ollama model '{self.model}' is unavailable at {self.host}. "
                f"Run: ollama pull {self.model}. Underlying error: {exc}"
            ) from exc

        user_parts = [
            f"Commerce request:\n{request}",
            f"Verified contracts and nodes:\n{context}",
        ]
        if correction_errors:
            user_parts.append(
                "Previous plan failed validation. Fix these errors:\n- "
                + "\n- ".join(correction_errors)
            )
        # Restate the request last: if anything is cut, it must not be the request.
        user_parts.append(f"Plan exactly this request (restated):\n{request}")
        user_parts.append("Return JSON only.")

        schema = PlannerResponse.model_json_schema()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]
        num_ctx = context_window_for(messages, schema)
        try:
            response = client.chat(
                model=self.model,
                messages=messages,
                format=schema,
                options={"temperature": 0, "num_ctx": num_ctx},
            )
        except Exception as exc:
            raise RuntimeError(
                f"Ollama request failed at {self.host} using model '{self.model}': {exc}"
            ) from exc

        # Ollama silently drops prompt tokens beyond num_ctx; a plan built from a
        # truncated prompt answers a different request, so never accept it.
        prompt_tokens = _field(response, "prompt_eval_count")
        prompt_chars = sum(len(m["content"]) for m in messages)
        # Ollama keeps roughly half the window on overflow, so also check against a floor:
        # no tokenizer packs more than ~6 chars/token on this JSON/YAML-heavy text.
        if prompt_tokens and (
            prompt_tokens >= num_ctx - OUTPUT_RESERVE // 4 or prompt_tokens < prompt_chars / 6
        ):
            raise RuntimeError(
                f"Ollama prompt was truncated ({prompt_tokens} tokens evaluated, num_ctx={num_ctx}). "
                "Raise AGENT_COMPOSER_OLLAMA_NUM_CTX or narrow the contract context."
            )
        self.last_stats = {"prompt_tokens": prompt_tokens, "num_ctx": num_ctx}

        content = _extract_content(response)
        try:
            parsed = PlannerResponse.model_validate_json(content)
            return parsed.to_result()
        except Exception as exc:
            # Incomplete / invalid structured output — ask in the UI, never crash.
            return ClarificationResult(
                question=(
                    "I could not complete a valid workflow plan from the model output. "
                    "Describe the events (paid/cancel/shipment/return) and which verified "
                    "order-service or demo APIs to use, or name the source and destination platforms."
                ),
                missing_contract="incomplete_plan",
                reason=str(exc),
            )


OUTPUT_RESERVE = 3072
CHARS_PER_TOKEN = 3.0  # conservative for JSON/YAML-heavy prompts


def context_window_for(messages: list[dict[str, str]], schema: dict[str, Any]) -> int:
    override = os.environ.get("AGENT_COMPOSER_OLLAMA_NUM_CTX")
    if override:
        return int(override)
    chars = sum(len(m["content"]) for m in messages) + len(json.dumps(schema))
    needed = int(chars / CHARS_PER_TOKEN) + OUTPUT_RESERVE
    size = 4096
    while size < needed and size < 32768:
        size *= 2
    return size


def _field(response: Any, name: str) -> Any:
    if isinstance(response, dict):
        return response.get(name)
    return getattr(response, name, None)


def _extract_content(response: Any) -> str:
    if isinstance(response, dict):
        message = response.get("message") or {}
        content = message.get("content")
        if content:
            return content
    message = getattr(response, "message", None)
    if message is not None:
        content = getattr(message, "content", None)
        if content:
            return content
    raise RuntimeError("Ollama returned an empty response")
