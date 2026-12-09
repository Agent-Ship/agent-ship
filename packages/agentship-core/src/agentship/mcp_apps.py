"""MCP Apps (SEP-1865) ``ui://`` resource models and per-turn output channel.

MCP servers implementing the ``io.modelcontextprotocol/ui`` extension link tools to interactive
HTML views via ``_meta.ui.resourceUri`` (a ``ui://`` URI whose resource returns MIME type
``text/html;profile=mcp-app``). AgentShip fetches those resources out-of-band and delivers them
on ``Result.mcp_apps`` / ``Event(type="mcp_app")`` so Studio and host apps render them inside
sandboxed iframes without polluting the model's prose reply.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .context import get_run_context

MCP_APP_EXTENSION = "io.modelcontextprotocol/ui"
MCP_APP_MIME_TYPE = "text/html;profile=mcp-app"


class MCPAppResource(BaseModel):
    """One validated MCP App ``ui://`` HTML resource ready for sandboxed iframe rendering."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    uri: str
    mime_type: str = Field(default=MCP_APP_MIME_TYPE, alias="mimeType")
    html: str
    server: str | None = None
    tool: str | None = None
    csp: dict[str, Any] | None = None
    permissions: dict[str, Any] | None = None

    @field_validator("uri")
    @classmethod
    def _require_ui_scheme(cls, value: str) -> str:
        if not value.startswith("ui://"):
            raise ValueError(f"MCP App resource URI must use ui:// scheme, got {value!r}")
        return value

    @field_validator("mime_type")
    @classmethod
    def _require_mcp_app_mime(cls, value: str) -> str:
        if not value.lower().startswith(MCP_APP_MIME_TYPE):
            raise ValueError(f"MCP App resource must use {MCP_APP_MIME_TYPE!r}, got {value!r}")
        return value

    def to_wire(self) -> dict[str, Any]:
        """Serialize to the canonical camelCase wire dict."""
        return self.model_dump(by_alias=True, exclude_none=True)


def extract_ui_resource_uri(metadata: dict[str, Any] | None) -> str | None:
    """Return the ``ui://`` resource URI from MCP tool metadata, or ``None`` if absent."""
    if not isinstance(metadata, dict):
        return None
    meta = metadata.get("_meta") if isinstance(metadata.get("_meta"), dict) else metadata
    ui = meta.get("ui") if isinstance(meta, dict) else None
    if not isinstance(ui, dict):
        return None
    uri = ui.get("resourceUri") or ui.get("resource_uri")
    if isinstance(uri, str) and uri.startswith("ui://"):
        return uri
    return None


def emit_mcp_app(resource: MCPAppResource | dict[str, Any]) -> dict[str, Any]:
    """Validate an MCP App resource and append it to the current turn's output channel."""
    validated = (
        resource
        if isinstance(resource, MCPAppResource)
        else MCPAppResource.model_validate(resource)
    )
    wire = validated.to_wire()
    ctx = get_run_context()
    if ctx is not None:
        ctx.mcp_apps.append(wire)
    return wire
