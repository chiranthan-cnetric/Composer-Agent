"""Hugging Face Inference Providers analyzer (OpenAI-compatible chat + JSON schema)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

from agent_composer.intent.analyzer import SYSTEM_PROMPT, catalog_summary, _field
from agent_composer.intent.schema import ConversationState, IntentResponse, ModelCall
from agent_composer.registry.loader import Registry

MODE_PROMPTS = {
    "ai_decide": (
        "\nMODE=ai_decide: ALWAYS return result_type=intent. NEVER result_type=clarification. "
        "Make reasonable commerce assumptions. Use service.mode=delegated when unnamed. "
        "Unnamed events → webhook. Do NOT invent Slack/email/SaaS unless the user asked for alerts.\n"
    ),
    "detailed": (
        "\nMODE=detailed: If a commerce platform, destination, or operation is ambiguous and would "
        "materially change the graph, return result_type=clarification with one focused question. "
        "Do not invent Slack or notification steps unless requested.\n"
    ),
}


class HuggingFaceAnalyzer:
    """Calls openai/gpt-oss-* (or any HF router chat model) with structured IntentResponse JSON."""

    name = "huggingface"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None,
        base_url: str = "https://router.huggingface.co/v1",
        generation_mode: str = "ai_decide",
        timeout_s: float | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("HF_TOKEN") or os.environ.get("AGENT_COMPOSER_HF_TOKEN")
        self.base_url = base_url.rstrip("/")
        self.generation_mode = generation_mode if generation_mode in MODE_PROMPTS else "ai_decide"
        self.timeout_s = timeout_s or float(os.environ.get("AGENT_COMPOSER_HF_TIMEOUT", "180"))
        self.last_call: ModelCall | None = None
        self.calls: list[ModelCall] = []

    def analyze(self, state: ConversationState, registry: Registry, feedback: list[str] | None = None):
        if not self.api_key:
            raise RuntimeError(
                "Hugging Face token missing. Set HF_TOKEN (or AGENT_COMPOSER_HF_TOKEN) from "
                "https://huggingface.co/settings/tokens with Inference Providers permission."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install the openai package: pip install openai") from exc

        client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s)
        parts = [f"Original request:\n{state.original_request}"]
        if state.turns:
            parts.append(
                "Earlier questions and answers:\n"
                + "\n".join(f"Q: {t.question}\nA: {t.answer}" for t in state.turns)
            )
        if state.decisions:
            parts.append(
                "Already resolved decisions (keep them):\n"
                + "\n".join(f"- {d.role}: {d.integration} ({d.reason})" for d in state.decisions.values())
            )
        if feedback:
            parts.append(
                "The system could not build the workflow because:\n- "
                + "\n- ".join(feedback)
                + "\nFix the intent or ask one clarification."
            )
        parts.append("Return JSON only matching the schema.")
        system = SYSTEM_PROMPT + MODE_PROMPTS[self.generation_mode] + catalog_summary(registry)
        schema = IntentResponse.model_json_schema()
        t0 = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": "\n\n".join(parts)},
                ],
                temperature=0,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "intent_response", "schema": schema, "strict": False},
                },
            )
        except Exception:
            # Some providers reject json_schema; fall back to plain JSON instruction.
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system + "\nRespond with a single JSON object only."},
                    {"role": "user", "content": "\n\n".join(parts)},
                ],
                temperature=0,
            )
        elapsed = round((time.perf_counter() - t0) * 1000)
        content = ""
        choice0 = response.choices[0] if response.choices else None
        if choice0 and choice0.message:
            content = choice0.message.content or ""
        usage = getattr(response, "usage", None)
        call = ModelCall(
            analyzer="huggingface",
            model=self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            generated_tokens=getattr(usage, "completion_tokens", None),
            duration_ms=elapsed,
            response_sha=hashlib.sha256(content.encode()).hexdigest()[:16] if content else None,
        )
        self.last_call = call
        self.calls.append(call)
        if not content.strip():
            raise RuntimeError(f"Hugging Face model '{self.model}' returned an empty response")
        # Strip markdown fences if a provider ignores response_format.
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        try:
            result = IntentResponse.model_validate_json(text).to_result()
        except Exception as exc:
            call.result_type = "invalid"
            raise ValueError(f"model returned invalid structured output: {exc}") from exc
        call.result_type = result.result_type
        return result
