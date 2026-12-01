---
name: jarda-mcp-connector
description: >-
  Use when adding, configuring, or validating external MCP servers inside Jarda's
  MCP Client Hub (jarda_mcp_config.json) with reversibility and prompt-injection guards.
---

# Jarda MCP Connector

Guia para registrar novos conectores MCP externos no Hub do Jarda sem violar a política Default-Deny.

## Passos
1. Registrar o servidor em `jarda_mcp_config.json` no formato padrão `mcpServers` (`command`/`args` para Stdio ou `url` para Streamable HTTP).
2. Classificar cada ferramenta exposta quanto à reversibilidade (`READ_ONLY`, `REVERSIBLE_LOCAL`, `IRREVERSIBLE_OR_EXTERNAL`).
3. Validar a descoberta e o isolamento de entrada via:
   `curl -s http://127.0.0.1:8000/api/mcp/connectors`
