"""Provedor Local-First via Ollama HTTP API (/api/chat e /api/tags)."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import httpx

from jarda.providers.base import LLMProvider, ProviderResult


class OllamaProvider(LLMProvider):
    def __init__(self, base_url: str, model: str, timeout_sec: float = 45.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec

    async def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.65,
    ) -> ProviderResult:
        t0 = time.perf_counter()
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": float(temperature)},
            "messages": [{"role": "system", "content": system_prompt}, *messages],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = str(data.get("message", {}).get("content", "")).strip()
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ProviderResult(
                text=text or "(Resposta vazia do Ollama)",
                model=self.model,
                provider="ollama_local",
                latency_ms=round(elapsed, 2),
                ok=True,
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ProviderResult(
                text="",
                model=self.model,
                provider="ollama_local",
                latency_ms=round(elapsed, 2),
                ok=False,
                error=str(exc),
            )

    async def health(self) -> Dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                models = [m.get("name") for m in resp.json().get("models", [])]
            return {
                "available": True,
                "base_url": self.base_url,
                "configured_model": self.model,
                "installed_models": models,
                "configured_model_ready": any(self.model in (m or "") for m in models),
            }
        except Exception as exc:
            return {
                "available": False,
                "base_url": self.base_url,
                "configured_model": self.model,
                "installed_models": [],
                "configured_model_ready": False,
                "error": str(exc),
            }
