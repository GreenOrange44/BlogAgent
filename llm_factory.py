"""
llm_factory.py
--------------
Returns a LangChain chat model based on provider + api_key + model.

Provider      | Package            | Env var fallback   | Notes
--------------|--------------------|--------------------|-----------------------------
openai        | langchain-openai   | OPENAI_API_KEY     |
groq          | langchain-groq     | GROQ_API_KEY       |
gemini        | langchain-google-genai | GOOGLE_API_KEY |
ollama        | langchain-openai   | —                  | No key needed. Runs locally.
                                                          Base URL: OLLAMA_BASE_URL
                                                          (default http://localhost:11434/v1)

Ollama uses ChatOpenAI pointed at the local server — no extra package needed.
"""

from __future__ import annotations

import os
from typing import Literal

from langchain_core.language_models import BaseChatModel

Provider = Literal["openai", "groq", "gemini", "ollama"]

PROVIDER_LABELS = {
    "openai":  "OpenAI",
    "groq":    "Groq",
    "gemini":  "Google Gemini",
    "ollama":  "Ollama (local)",
}

# Models shown in the UI dropdown per provider.
# Ollama list is the suggested default — user can type any model they have pulled.
PROVIDER_MODELS: dict[str, list[str]] = {
    "openai": [
        "gpt-4o-mini",
        "gpt-4o",
        "gpt-4-turbo",
        "gpt-3.5-turbo",
    ],
    "groq": [
        "llama-3.1-8b-instant",
        "llama-3.1-70b-versatile",
        "llama3-8b-8192",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ],
    "gemini": [
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-1.0-pro",
    ],
    "ollama": [
        "gemma4:e4b",        # lightweight, fast on CPU
        "gemma3:12b",
        "llama3.2:3b",
        "llama3.1:8b",
        "mistral:7b",
        "qwen2.5:7b",
    ],
}

# Providers that require an API key — Ollama is intentionally absent.
_ENV_KEY_MAP: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "groq":   "GROQ_API_KEY",
    "gemini": "GOOGLE_API_KEY",
}

# Whether the provider requires an API key at all.
PROVIDER_NEEDS_KEY: dict[str, bool] = {
    "openai": True,
    "groq":   True,
    "gemini": True,
    "ollama": False,
}

_OLLAMA_BASE_URL_DEFAULT = "http://localhost:11434/v1"


def get_llm(
    provider: Provider | None = None,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.7,
    ollama_base_url: str | None = None,
) -> BaseChatModel:
    """
    Build and return a chat model.

    Resolution order:
      provider  : argument → LLM_PROVIDER env var → "openai"
      api_key   : argument → corresponding env var  (ignored for ollama)
      model     : argument → LLM_MODEL env var → provider default
    """
    resolved_provider: str = (
        provider or os.getenv("LLM_PROVIDER", "openai")
    ).lower()

    if resolved_provider not in PROVIDER_MODELS:
        raise ValueError(
            f"Unknown provider '{resolved_provider}'. "
            f"Choose from: {', '.join(PROVIDER_MODELS)}"
        )

    resolved_model: str = (
        model
        or os.getenv("LLM_MODEL", "")
        or PROVIDER_MODELS[resolved_provider][0]
    )

    # ── Ollama — no API key, local base URL ───────────────────────────────────
    if resolved_provider == "ollama":
        from langchain_openai import ChatOpenAI
        base_url = (
            ollama_base_url
            or os.getenv("OLLAMA_BASE_URL", _OLLAMA_BASE_URL_DEFAULT)
        ).rstrip("/")
        return ChatOpenAI(
            model=resolved_model,
            temperature=temperature,
            base_url=base_url,
            api_key="ollama",       # ChatOpenAI requires a non-empty string; value ignored by Ollama
        )

    # ── Cloud providers — API key required ────────────────────────────────────
    resolved_key: str = (
        api_key
        or os.getenv(_ENV_KEY_MAP[resolved_provider], "")
    ).strip()

    if not resolved_key:
        raise EnvironmentError(
            f"No API key found for '{resolved_provider}'. "
            f"Provide it in the app sidebar or set "
            f"{_ENV_KEY_MAP[resolved_provider]} in your environment."
        )

    if resolved_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=resolved_model,
            temperature=temperature,
            api_key=resolved_key,
        )

    if resolved_provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=resolved_model,
            temperature=temperature,
            api_key=resolved_key,
        )

    if resolved_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=resolved_model,
            temperature=temperature,
            google_api_key=resolved_key,
        )

    raise ValueError(f"Unhandled provider: {resolved_provider}")  # unreachable