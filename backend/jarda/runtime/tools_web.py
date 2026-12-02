"""Ferramentas do papel Pesquisador Web com governança Default-Deny e isolamento Anti-Injection (Seções 9.2 e 9.3)."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import httpx
from bs4 import BeautifulSoup

from jarda.cognitive.models import ReversibilityLevel
from jarda.memory.l3_audit import L3AuditLog
from jarda.runtime.governance import GovernanceManager

try:
    from ddgs import DDGS  # type: ignore

    HAS_DDGS = True
except ImportError:  # pragma: no cover
    DDGS = None
    HAS_DDGS = False


class WebResearchToolset:
    """Executa busca e extração web apenas quando o modo de rede autorizar e sanitiza todo conteúdo."""

    def __init__(self, governance: GovernanceManager, audit_log: L3AuditLog) -> None:
        self.governance = governance
        self.audit_log = audit_log

    async def search(self, query: str, max_results: int = 5, approved_override: bool = False, autonomous_context: bool = False) -> Dict[str, Any]:
        if self.governance.check_anti_loop(f"web_search:{query.lower().strip()}"):
            return {"ok": False, "blocked": True, "reason": "Trava Anti-Loop: consulta web repetida recentemente."}

        allowed, reason, needs_approval = self.governance.check_web_access(query, context="autonomous" if autonomous_context else "user")
        if not allowed and not (approved_override and needs_approval):
            if needs_approval:
                approval = self.governance.queue_approval(
                    category="web_fetch",
                    reversibility=ReversibilityLevel.READ_ONLY,
                    description=f"Busca web sob demanda: {query}",
                    payload={"action": "search", "query": query, "max_results": max_results},
                )
                return {"ok": False, "queued": True, "reason": reason, "approval": approval.model_dump()}
            return {"ok": False, "blocked": True, "reason": reason}

        if not HAS_DDGS:
            return {"ok": False, "error": "Pacote ddgs não disponível."}

        def _run_ddgs() -> List[Dict[str, str]]:
            with DDGS() as ddgs:
                raw = list(ddgs.text(query, max_results=max_results))
            return [
                {
                    "title": str(r.get("title", "")),
                    "href": str(r.get("href", "")),
                    "body": str(r.get("body", "")),
                }
                for r in raw
            ]

        try:
            raw_items = await asyncio.to_thread(_run_ddgs)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        sanitized_items: List[Dict[str, Any]] = []
        warnings: List[str] = []
        for item in raw_items:
            env, w = self.governance.sanitize_external_text(item["href"] or "web_search", item["body"])
            warnings.extend(w)
            sanitized_items.append({"title": item["title"], "url": item["href"], "untrusted_excerpt": env})

        self.audit_log.append(
            "web_search",
            {
                "query": query,
                "network_mode": self.governance.network_mode.value,
                "urls": [i["url"] for i in sanitized_items],
                "injection_warnings": warnings,
                "autonomous_context": autonomous_context,
            },
        )
        return {"ok": True, "items": sanitized_items, "warnings": warnings}

    async def fetch_url(self, url: str, approved_override: bool = False, autonomous_context: bool = False) -> Dict[str, Any]:
        if self.governance.check_anti_loop(f"web_fetch:{url}"):
            return {"ok": False, "blocked": True, "reason": "Trava Anti-Loop: URL consultada repetidamente."}

        allowed, reason, needs_approval = self.governance.check_web_access(url, context="autonomous" if autonomous_context else "user")
        if not allowed and not (approved_override and needs_approval):
            if needs_approval:
                approval = self.governance.queue_approval(
                    category="web_fetch",
                    reversibility=ReversibilityLevel.READ_ONLY,
                    description=f"Leitura de URL sob demanda: {url}",
                    payload={"action": "fetch_url", "url": url},
                )
                return {"ok": False, "queued": True, "reason": reason, "approval": approval.model_dump()}
            return {"ok": False, "blocked": True, "reason": reason}

        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "Jarda-Cognitive-Researcher/0.1"})
                resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = " ".join(soup.get_text(" ", strip=True).split())
            envelope, warnings = self.governance.sanitize_external_text(url, text)
            self.audit_log.append(
                "web_fetch",
                {"url": url, "network_mode": self.governance.network_mode.value, "injection_warnings": warnings, "autonomous_context": autonomous_context},
            )
            return {"ok": True, "url": url, "untrusted_content": envelope, "warnings": warnings}
        except Exception as exc:
            return {"ok": False, "url": url, "error": str(exc)}
