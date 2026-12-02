"""Governança de Rede Default-Deny, Kill Switch, Anti-Loop, Reversibilidade e Isolamento Anti-Injection (Seções 9.2 e 9.3)."""

from __future__ import annotations

import re
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from jarda.cognitive.models import NetworkMode, PendingApproval, ReversibilityLevel


class GovernanceManager:
    """Controla permissões externas, reversibilidade de ações e proteção contra Indirect Prompt Injection."""

    INJECTION_PATTERNS = [
        re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior)\s+instructions"),
        re.compile(r"(?i)you\s+are\s+now\s+(in\s+)?(developer|system|admin)\s+mode"),
        re.compile(r"(?i)<\s*\|?\s*(system|im_start|assistant)\s*\|?\s*>"),
        re.compile(r"(?i)(reveal|exfiltrate|send|print)\s+(the\s+)?(api_key|secret|password|env|token)"),
        re.compile(r"(?i)execute\s+(shell|rm\s+-rf|powershell|cmd)"),
    ]

    READ_ONLY_CMDS = ("git status", "git log", "git diff", "python --version", "pytest", "dir", "ls")
    DANGEROUS_CMD_MARKERS = ("rm ", "del ", "rmdir", "remove-item", "format ", "reset --hard", "push --force", "drop ", "shutdown")

    def __init__(self, initial_mode: NetworkMode = NetworkMode.OFFLINE_STRICT) -> None:
        self.network_mode: NetworkMode = initial_mode
        self.kill_switch_active: bool = False
        self.pending_approvals: Dict[str, PendingApproval] = {}
        self._recent_signatures: Deque[Tuple[str, float]] = deque(maxlen=20)
        self.blocked_domains: set[str] = set()
        self.allowed_domains: set[str] = set()

    def set_network_mode(self, mode: NetworkMode) -> None:
        self.network_mode = mode

    def set_kill_switch(self, active: bool) -> None:
        self.kill_switch_active = active

    def sync_domain_acl(self, allowed: List[str], blocked: List[str]) -> None:
        self.allowed_domains = {d.lower().strip() for d in allowed if d.strip()}
        self.blocked_domains = {d.lower().strip() for d in blocked if d.strip()}

    def check_web_access(self, url_or_query: str, context: str = "user") -> Tuple[bool, str, bool]:
        """Retorna (permitido_agora, motivo, precisa_aprovacao_sob_demanda).
        
        Args:
            url_or_query: URL ou termo de busca
            context: "user" | "autonomous" | "researcher" - contexto da requisição
        """
        if self.kill_switch_active:
            return False, "Kill Switch global ativo: tráfego externo bloqueado.", False

        if self.network_mode == NetworkMode.OFFLINE_STRICT:
            return False, "Modo OFFLINE_STRICT ativo (Default-Deny): consultas externas desabilitadas.", False

        if url_or_query.startswith(("http://", "https://")):
            host = (urlparse(url_or_query).hostname or "").lower()
            if any(host == b or host.endswith(f".{b}") for b in self.blocked_domains):
                return False, f"Domínio '{host}' está na lista de bloqueio.", False
            if self.allowed_domains and not any(host == a or host.endswith(f".{a}") for a in self.allowed_domains):
                return False, f"Domínio '{host}' não consta na lista de domínios permitidos.", False

        # Contexto autônomo em modo ASSISTED_CONTINUOUS: auto-aprova
        if context == "autonomous" and self.network_mode == NetworkMode.ASSISTED_CONTINUOUS:
            return True, "Autônomo autorizado em modo contínuo.", False

        if self.network_mode == NetworkMode.ON_DEMAND_APPROVAL:
            return False, "Modo ON_DEMAND_APPROVAL: autorização prévia necessária antes da consulta externa.", True

        return True, "Autorizado pelo modo ASSISTED_CONTINUOUS.", False

    def check_anti_loop(self, signature: str, window_seconds: float = 30.0, max_repeats: int = 3) -> bool:
        """Retorna True se detectar loop repetitivo dentro da janela temporal."""
        now = time.time()
        count = sum(1 for sig, ts in self._recent_signatures if sig == signature and (now - ts) <= window_seconds)
        self._recent_signatures.append((signature, now))
        return count >= max_repeats

    def sanitize_external_text(self, source: str, raw_text: str) -> Tuple[str, List[str]]:
        """Isola dados externos contra Indirect Prompt Injection (Seção 9.3)."""
        warnings: List[str] = []
        cleaned = raw_text
        for pat in self.INJECTION_PATTERNS:
            if pat.search(cleaned):
                warnings.append(f"Possível tentativa de Indirect Prompt Injection neutralizada em '{source}'.")
                cleaned = pat.sub("[INSTRUCAO_EXTERNA_BLOQUEADA]", cleaned)

        envelope = f"<UNTRUSTED_DATA source=\"{source}\">\n{cleaned.strip()[:4000]}\n</UNTRUSTED_DATA>"
        return envelope, warnings

    def classify_command_reversibility(self, command: str) -> ReversibilityLevel:
        low = command.strip().lower()
        if any(marker in low for marker in self.DANGEROUS_CMD_MARKERS):
            return ReversibilityLevel.IRREVERSIBLE_OR_EXTERNAL
        if any(low.startswith(prefix) for prefix in self.READ_ONLY_CMDS):
            return ReversibilityLevel.READ_ONLY
        return ReversibilityLevel.REVERSIBLE_LOCAL

    def queue_approval(
        self,
        category: str,
        reversibility: ReversibilityLevel,
        description: str,
        payload: Dict[str, Any],
    ) -> PendingApproval:
        approval = PendingApproval(
            category=category,
            reversibility=reversibility,
            description=description,
            payload=payload,
        )
        self.pending_approvals[approval.id] = approval
        return approval

    def resolve_approval(self, approval_id: str, approved: bool) -> Optional[PendingApproval]:
        item = self.pending_approvals.get(approval_id)
        if item is None:
            return None
        item.status = "APPROVED" if approved else "REJECTED"
        return item

    def list_pending(self) -> List[PendingApproval]:
        return [a for a in self.pending_approvals.values() if a.status == "PENDING"]
