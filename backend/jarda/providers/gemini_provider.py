"""Provedor externo Google Gemini API para escalonamento por complexidade C(t) >= Theta_api."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List

from jarda.providers.base import LLMProvider, ProviderResult

try:
    from google import genai
    from google.genai import types as genai_types

    HAS_GOOGLE_GENAI = True
except ImportError:  # pragma: no cover
    genai = None
    genai_types = None
    HAS_GOOGLE_GENAI = False


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gemini-2.5-pro") -> None:
        self.api_key = api_key.strip()
        self.model = model

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) and HAS_GOOGLE_GENAI

    async def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.65,
    ) -> ProviderResult:
        t0 = time.perf_counter()
        if not self.is_configured:
            return ProviderResult(
                text="",
                model=self.model,
                provider="gemini_api",
                latency_ms=0.0,
                ok=False,
                error="GEMINI_API_KEY não configurada ou pacote google-genai indisponível.",
            )

        contents = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)

        def _call() -> str:
            client = genai.Client(api_key=self.api_key)
            cfg = genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=float(temperature),
            )
            resp = client.models.generate_content(
                model=self.model,
                contents=contents,
                config=cfg,
            )
            return getattr(resp, "text", "") or ""

        try:
            text = await asyncio.to_thread(_call)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ProviderResult(
                text=text.strip(),
                model=self.model,
                provider="gemini_api",
                latency_ms=round(elapsed, 2),
                ok=True,
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ProviderResult(
                text="",
                model=self.model,
                provider="gemini_api",
                latency_ms=round(elapsed, 2),
                ok=False,
                error=str(exc),
            )

    async def health(self) -> Dict[str, Any]:
        return {
            "available": self.is_configured,
            "model": self.model,
            "sdk_installed": HAS_GOOGLE_GENAI,
            "key_present": bool(self.api_key),
        }
