"""Validated agent tool interfaces."""

from typing import Any, Protocol

from shared.schemas.models import TenantContext


class AgentTool(Protocol):
    """One allowlisted, permission-scoped tool."""

    name: str
    description: str
    input_schema: type[Any]
    permission: str
    timeout_seconds: float

    async def execute(
        self,
        context: TenantContext,
        arguments: dict[str, Any],
    ) -> Any: ...


class ToolRegistry(Protocol):
    """Register and resolve approved agent tools."""

    def get_tool(self, name: str) -> AgentTool: ...

    def list_tools(self, context: TenantContext) -> tuple[AgentTool, ...]: ...
