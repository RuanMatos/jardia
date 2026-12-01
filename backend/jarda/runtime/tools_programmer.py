"""Ferramentas do papel Programador confinadas ao workspace permitido com gate de reversibilidade."""

from __future__ import annotations

import difflib
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from jarda.cognitive.models import ReversibilityLevel
from jarda.runtime.governance import GovernanceManager


class ProgrammerToolset:
    """Leitura segura, diff reversível e execução controlada de comandos no workspace autorizado."""

    def __init__(self, allowed_roots: List[Path], governance: GovernanceManager) -> None:
        self.allowed_roots = [p.resolve() for p in allowed_roots]
        self.governance = governance

    def _resolve_safe_path(self, rel_or_abs: str) -> Path:
        candidate = Path(rel_or_abs)
        if not candidate.is_absolute():
            candidate = self.allowed_roots[0] / candidate
        resolved = candidate.resolve()
        for root in self.allowed_roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        raise PermissionError(f"Caminho fora do workspace autorizado: {resolved}")

    def list_files(self, rel_path: str = ".", max_entries: int = 80) -> List[str]:
        target = self._resolve_safe_path(rel_path)
        if not target.exists():
            return []
        entries: List[str] = []
        for p in sorted(target.rglob("*")):
            if any(part in (".venv", "node_modules", ".git", "__pycache__", "data") for part in p.parts):
                continue
            rel = p.relative_to(self.allowed_roots[0]).as_posix()
            entries.append(f"{rel}/" if p.is_dir() else rel)
            if len(entries) >= max_entries:
                break
        return entries

    def read_file_range(self, path: str, start_line: int = 1, end_line: int = 120) -> Dict[str, Any]:
        target = self._resolve_safe_path(path)
        if not target.is_file():
            return {"ok": False, "error": f"Arquivo não encontrado: {path}"}
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line)
        e = min(len(lines), end_line)
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
        return {
            "ok": True,
            "path": target.as_posix(),
            "total_lines": len(lines),
            "content": "\n".join(numbered),
        }

    def propose_file_write(self, path: str, new_content: str) -> Dict[str, Any]:
        """Gera diff unificado e coloca escrita em fila de aprovação reversível (ou bloqueia se Kill Switch)."""
        if self.governance.kill_switch_active:
            return {"ok": False, "blocked": True, "reason": "Kill Switch ativo."}

        target = self._resolve_safe_path(path)
        old_lines = target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if target.exists() else []
        new_lines = new_content.splitlines(keepends=True)
        diff = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{target.name}",
                tofile=f"b/{target.name}",
            )
        )
        approval = self.governance.queue_approval(
            category="file_edit",
            reversibility=ReversibilityLevel.REVERSIBLE_LOCAL,
            description=f"Escrita reversível em {target.name}",
            payload={"path": target.as_posix(), "new_content": new_content, "diff": diff},
        )
        return {"ok": True, "queued": True, "approval": approval.model_dump()}

    def apply_approved_file_write(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.governance.kill_switch_active:
            return {"ok": False, "reason": "Kill Switch ativo."}
        target = self._resolve_safe_path(str(payload["path"]))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(payload["new_content"]), encoding="utf-8")
        return {"ok": True, "path": target.as_posix()}

    def run_command(self, command: str, approved_override: bool = False) -> Dict[str, Any]:
        if self.governance.kill_switch_active:
            return {"ok": False, "blocked": True, "reason": "Kill Switch ativo."}

        rev = self.governance.classify_command_reversibility(command)
        if rev != ReversibilityLevel.READ_ONLY and not approved_override:
            approval = self.governance.queue_approval(
                category="command",
                reversibility=rev,
                description=f"Executar comando ({rev.value}): {command}",
                payload={"command": command},
            )
            return {"ok": True, "queued": True, "approval": approval.model_dump()}

        proc = subprocess.run(
            command,
            shell=True,
            cwd=self.allowed_roots[0].as_posix(),
            capture_output=True,
            text=True,
            timeout=25,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[:4000],
            "stderr": proc.stderr[:2000],
        }
