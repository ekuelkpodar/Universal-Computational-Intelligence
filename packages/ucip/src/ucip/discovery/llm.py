"""Provider-independent LLM abstraction for research agents.

UCIP never requires an LLM. The default provider is ``none``: research runs deterministic,
rule-based planning. Optional adapters:

* ``anthropic``  — official ``anthropic`` Python SDK (``pip install anthropic``); credentials are
  resolved by the SDK (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile). Model defaults to
  ``claude-opus-5-5`` (override with ``UCIP_LLM_MODEL``). Server-side refusal fallbacks are enabled.
* ``openai_compatible`` — any local or hosted server speaking the OpenAI-compatible chat API
  (Ollama, vLLM, llama.cpp server) at ``UCIP_LLM_BASE_URL``; intended for local models.

Select with ``UCIP_LLM_PROVIDER``. Calling an external provider sends research text to a third
party, so the research orchestrator requires explicit approval (``allow_external_llm``) before
any call. All LLM output is labeled ``origin="llm"`` and treated as conjecture, never as evidence.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMReply:
    text: str
    provider: str
    model: str
    refused: bool = False


class LLMProvider(Protocol):
    name: str
    external: bool

    def complete(self, system: str, prompt: str, max_tokens: int = 4000) -> LLMReply: ...


class NoLLM:
    name = "none"
    external = False

    def complete(self, system: str, prompt: str, max_tokens: int = 4000) -> LLMReply:
        raise RuntimeError("no LLM provider configured (deterministic mode)")


class AnthropicProvider:
    name = "anthropic"
    external = True

    def __init__(self, model: str | None = None) -> None:
        import anthropic  # optional dependency

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("UCIP_LLM_MODEL", "claude-opus-5-5")

    def complete(self, system: str, prompt: str, max_tokens: int = 4000) -> LLMReply:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            return LLMReply(text="", provider=self.name, model=response.model, refused=True)
        text = "".join(b.text for b in response.content if b.type == "text")
        return LLMReply(text=text, provider=self.name, model=response.model)


class OpenAICompatibleProvider:
    """Local model servers (Ollama, vLLM, llama.cpp) via their OpenAI-compatible HTTP endpoint."""

    name = "openai_compatible"

    def __init__(self) -> None:
        import httpx

        self.base = os.environ.get("UCIP_LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
        self.model = os.environ.get("UCIP_LLM_MODEL", "llama3.1")
        self.external = not self.base.startswith(("http://127.0.0.1", "http://localhost"))
        self.http = httpx.Client(timeout=300)

    def complete(self, system: str, prompt: str, max_tokens: int = 4000) -> LLMReply:
        r = self.http.post(f"{self.base}/chat/completions", json={
            "model": self.model, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]})
        r.raise_for_status()
        return LLMReply(text=r.json()["choices"][0]["message"]["content"], provider=self.name, model=self.model)


def get_provider(name: str | None = None) -> LLMProvider:
    name = (name or os.environ.get("UCIP_LLM_PROVIDER", "none")).lower()
    if name == "anthropic":
        return AnthropicProvider()
    if name in ("openai_compatible", "local"):
        return OpenAICompatibleProvider()
    return NoLLM()
