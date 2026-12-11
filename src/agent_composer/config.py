from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
DATA_DIR = Path(os.environ.get("AGENT_COMPOSER_DATA_DIR", REPO_ROOT / "data"))

GenerationMode = Literal["detailed", "ai_decide"]

# Order: default preference when detecting, then alternatives the UI offers.
PREFERRED_MODELS = ("qwen3.5:9b", "qwen2.5:7b", "qwen3.5:4b", "qwen3.5:7b", "qwen2.5:latest")
# Models the UI exposes as a switcher (quality vs speed on a 16 GB / RTX 4050 machine).
UI_MODELS = (
    {"id": "qwen2.5:7b", "label": "qwen2.5:7b — solid JSON (default)"},
    {"id": "qwen3.5:9b", "label": "qwen3.5:9b — best free local"},
    {"id": "qwen3.5:4b", "label": "qwen3.5:4b — faster (~2–3×)"},
    {"id": "openai/gpt-oss-120b:cerebras", "label": "gpt-oss-120b (Hugging Face API)"},
)


@dataclass(frozen=True)
class Config:
    ollama_host: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:7b"
    llm_backend: str = "ollama"
    n8n_base_url: str = "http://127.0.0.1:5678"
    data_dir: Path = DATA_DIR
    max_correction_attempts: int = 1
    # Verified compilers for recognised intents; off = every request goes through the planner.
    use_recipes: bool = True
    # detailed = ask when commerce choices matter; ai_decide = assume and always try to export.
    # Dataclass default stays detailed so unit tests that construct Config() keep clarification
    # semantics; the live UI/CLI use from_env() which defaults AGENT_COMPOSER_MODE to ai_decide.
    generation_mode: GenerationMode = "detailed"
    # Optional second AI pass over the rendered workflow JSON (UI checkbox / env).
    ai_review: bool = False
    # Hugging Face Inference Providers (OpenAI-compatible router).
    hf_token: str | None = None
    hf_base_url: str = "https://router.huggingface.co/v1"
    # None = do not gate on packages (export may still advertise requires_package).
    # Empty set = treat all community packages as missing (no silent HTTP substitution).
    installed_n8n_packages: frozenset[str] | None = None

    @classmethod
    def from_env(cls) -> "Config":
        host = os.environ.get("AGENT_COMPOSER_OLLAMA_HOST", "http://127.0.0.1:11434")
        explicit = os.environ.get("AGENT_COMPOSER_MODEL")
        backend = os.environ.get("AGENT_COMPOSER_LLM", "ollama").lower()
        model = explicit or (
            "openai/gpt-oss-120b:cerebras" if backend in {"hf", "huggingface"} else (_detect_ollama_model(host) or "qwen2.5:7b")
        )
        mode_raw = os.environ.get("AGENT_COMPOSER_MODE", "ai_decide").lower().strip()
        generation_mode: GenerationMode = "detailed" if mode_raw in {"detailed", "ask", "clarify"} else "ai_decide"
        pkgs = os.environ.get("AGENT_COMPOSER_N8N_PACKAGES")
        installed = frozenset(p.strip() for p in pkgs.split(",") if p.strip()) if pkgs is not None else None
        return cls(
            use_recipes=os.environ.get("AGENT_COMPOSER_RECIPES", "1").lower() not in {"0", "false", "off"},
            ollama_host=host,
            model=model,
            llm_backend=backend,
            n8n_base_url=os.environ.get("AGENT_COMPOSER_N8N_URL", "http://127.0.0.1:5678"),
            data_dir=Path(os.environ.get("AGENT_COMPOSER_DATA_DIR", str(DATA_DIR))),
            generation_mode=generation_mode,
            ai_review=os.environ.get("AGENT_COMPOSER_AI_REVIEW", "0").lower() in {"1", "true", "on", "yes"},
            hf_token=os.environ.get("HF_TOKEN") or os.environ.get("AGENT_COMPOSER_HF_TOKEN"),
            hf_base_url=os.environ.get("AGENT_COMPOSER_HF_BASE_URL", "https://router.huggingface.co/v1"),
            installed_n8n_packages=installed,
        )


def _detect_ollama_model(host: str) -> str | None:
    try:
        import ollama

        client = ollama.Client(host=host)
        names = [m.model for m in client.list().models]
    except Exception:
        return None
    for preferred in PREFERRED_MODELS:
        if preferred in names:
            return preferred
    return names[0] if names else None
