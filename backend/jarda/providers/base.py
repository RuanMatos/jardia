"""Interface abstrata para provedores de LLM."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class ProviderResult:
    text: str
    model: str
    provider: str
    latency_ms: float
    ok: bool = True
    error: str | None = None


class LLMProvider(ABC):
    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.65,
    ) -> ProviderResult:
        raise NotImplementedError

    @abstractmethod
    async def health(self) -> Dict[str, Any]:
        raise NotImplementedError
