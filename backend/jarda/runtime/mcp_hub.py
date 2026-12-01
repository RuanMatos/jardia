"""Cliente MCP Hub extensível para plugar conectores externos no Jarda com governança e anti-injection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from jarda.cognitive.models import ReversibilityLevel
from jarda.memory.l3_audit import L3AuditLog
from jarda.runtime.governance import GovernanceManager

try:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    HAS_MCP_CLIENT = True
except ImportError:  # pragma: no cover
    ClientSession = None
    StdioServerParameters = None
    stdio_client = None
    HAS_MCP_CLIENT = False


class MCPClientHub:
    """Gerencia conectores externos declarados em jarda_mcp_config.json."""

    def __init__(self, config_path: Path, governance: GovernanceManager, audit_log: L3AuditLog) -> None:
        self.config_path = Path(config_path)
        self.governance = governance
        self.audit_log = audit_log
        self.servers: Dict[str, Dict[str, Any]] = {}
        self.load_config()

    def load_config(self) -> Dict[str, Dict[str, Any]]:
        if not self.config_path.exists():
            default_cfg = {
                "mcpServers": {
                    "jarda-self-demo": {
                        "description": "Exemplo desabilitado de conector MCP externo (habilite com enabled: true)",
                        "enabled": False,
                        "command": "python",
                        "args": ["-m", "jarda.mcp_server.server"],
                    }
                }
            }
            self.config_path.write_text(json.dumps(default_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            self.servers = default_cfg["mcpServers"]
            return self.servers

        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.servers = dict(raw.get("mcpServers", {}))
        return self.servers

    def upsert_server(self, name: str, spec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        self.servers[name] = spec
        self.config_path.write_text(
            json.dumps({"mcpServers": self.servers}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.audit_log.append("mcp_hub_config_updated", {"server": name, "enabled": spec.get("enabled", True)})
        return self.servers

    def list_servers(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for name, spec in self.servers.items():
            out.append(
                {
                    "name": name,
                    "enabled": bool(spec.get("enabled", True)),
                    "transport": "http" if "url" in spec else "stdio",
                    "description": spec.get("description", ""),
                    "command": spec.get("command"),
                    "url": spec.get("url"),
                }
            )
        return out

    async def discover_tools(self, server_name: str) -> Dict[str, Any]:
        spec = self.servers.get(server_name)
        if spec is None:
            return {"ok": False, "error": f"Servidor MCP '{server_name}' não encontrado."}
        if not spec.get("enabled", True):
            return {"ok": False, "error": f"Servidor MCP '{server_name}' está desabilitado."}
        if self.governance.kill_switch_active:
            return {"ok": False, "error": "Kill Switch ativo."}
        if not HAS_MCP_CLIENT:
            return {"ok": False, "error": "SDK mcp.client não disponível."}
        if "command" not in spec:
            return {"ok": False, "error": "Descoberta dinâmica implementada inicialmente para conectores Stdio locais."}

        params = StdioServerParameters(
            command=str(spec["command"]),
            args=[str(a) for a in spec.get("args", [])],
            env=spec.get("env"),
        )
        try:
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    tools = [
                        {"name": t.name, "description": t.description or ""}
                        for t in getattr(res, "tools", [])
                    ]
            return {"ok": True, "server": server_name, "tools": tools}
        except Exception as exc:
            return {"ok": False, "server": server_name, "error": str(exc)}

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Dict[str, Any],
        approved_override: bool = False,
    ) -> Dict[str, Any]:
        if self.governance.kill_switch_active:
            return {"ok": False, "blocked": True, "reason": "Kill Switch ativo."}

        # Ferramentas externas de MCP passam pelo gate de reversibilidade por padrão
        if not approved_override:
            approval = self.governance.queue_approval(
                category="mcp_tool",
                reversibility=ReversibilityLevel.IRREVERSIBLE_OR_EXTERNAL,
                description=f"Chamar MCP {server_name}.{tool_name}",
                payload={"server_name": server_name, "tool_name": tool_name, "arguments": arguments},
            )
            return {"ok": False, "queued": True, "approval": approval.model_dump()}

        spec = self.servers.get(server_name)
        if not spec or "command" not in spec:
            return {"ok": False, "error": "Servidor MCP inválido ou não Stdio."}

        params = StdioServerParameters(
            command=str(spec["command"]),
            args=[str(a) for a in spec.get("args", [])],
            env=spec.get("env"),
        )
        try:
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments)
            raw_text = str(getattr(result, "content", result))
            sanitized, warnings = self.governance.sanitize_external_text(f"mcp:{server_name}.{tool_name}", raw_text)
            self.audit_log.append(
                "mcp_tool_call",
                {"server": server_name, "tool": tool_name, "warnings": warnings},
            )
            return {"ok": True, "untrusted_result": sanitized, "warnings": warnings}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
