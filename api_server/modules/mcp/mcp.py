"""Model Context Protocol integration contracts."""

from typing import Any, Protocol

from shared.schemas.models import TenantContext


class MCPServerConnection(Protocol):
    """Tenant-authorized interface to an approved MCP server."""

    async def list_tools(self, context: TenantContext) -> tuple[dict[str, Any], ...]: ...

    async def call_tool(
        self,
        context: TenantContext,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Any: ...
