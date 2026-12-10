"""A2UI 1.0 message models and per-turn output channel.

A2UI 1.0 (https://a2ui.org/specification/v1.0-a2ui/) lets an agent emit structured UI
surfaces (forms, charts, plans) out-of-band from its prose reply, so UI-capable clients
render interactive surfaces while plain-text channels still receive readable text.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .context import get_run_context
from .tools.tool import Tool

A2UI_VERSION = "1.0"
A2UI_MIME_TYPE = "application/a2ui+json"
A2UI_A2A_EXTENSION_URI = "https://a2ui.org/a2a-extension/a2ui/v1.0"

A2UI_SYSTEM_PROMPT = (
    "You may render rich UI (forms, tables, cards, plans) by calling the `emit_a2ui` tool "
    "with valid A2UI 1.0 JSON envelopes (`createSurface`, `updateComponents`, `updateDataModel`, "
    "`deleteSurface`). Never embed raw A2UI JSON in your text answer; keep your text reply "
    "concise and human-readable for text-only channels."
)

_ENVELOPE_FIELDS = (
    "create_surface",
    "update_components",
    "update_data_model",
    "delete_surface",
    "call_renderer_function",
    "agent_function_response",
)


class _A2UIModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")


class CreateSurface(_A2UIModel):
    """Initialize a new A2UI 1.0 surface (optionally with inline components and dataModel)."""

    surface_id: str = Field(alias="surfaceId", min_length=1)
    catalog_id: str | None = Field(default=None, alias="catalogId")
    send_data_model: bool | None = Field(default=None, alias="sendDataModel")
    components: list[dict[str, Any]] | None = None
    data_model: dict[str, Any] | None = Field(default=None, alias="dataModel")
    metadata: dict[str, Any] | None = None


class UpdateComponents(_A2UIModel):
    """Add or update component definitions in an existing surface."""

    surface_id: str = Field(alias="surfaceId", min_length=1)
    components: list[dict[str, Any]] = Field(min_length=1)


class UpdateDataModel(_A2UIModel):
    """Update (or delete when value is None) data at a JSON Pointer path in a surface."""

    surface_id: str = Field(alias="surfaceId", min_length=1)
    path: str | None = None
    value: Any = None


class DeleteSurface(_A2UIModel):
    """Remove an existing surface from the renderer."""

    surface_id: str = Field(alias="surfaceId", min_length=1)


class A2UIMessage(_A2UIModel):
    """A validated A2UI 1.0 agent-to-renderer envelope carrying exactly one message key."""

    version: Literal["1.0"] = A2UI_VERSION
    create_surface: CreateSurface | None = Field(default=None, alias="createSurface")
    update_components: UpdateComponents | None = Field(default=None, alias="updateComponents")
    update_data_model: UpdateDataModel | None = Field(default=None, alias="updateDataModel")
    delete_surface: DeleteSurface | None = Field(default=None, alias="deleteSurface")
    call_renderer_function: dict[str, Any] | None = Field(
        default=None, alias="callRendererFunction"
    )
    agent_function_response: dict[str, Any] | None = Field(
        default=None, alias="agentFunctionResponse"
    )

    @model_validator(mode="after")
    def _exactly_one_payload(self) -> A2UIMessage:
        present = [name for name in _ENVELOPE_FIELDS if getattr(self, name) is not None]
        if len(present) != 1:
            raise ValueError(
                "A2UIMessage must set exactly one payload key "
                "(createSurface, updateComponents, updateDataModel, deleteSurface, "
                f"callRendererFunction, or agentFunctionResponse); got {len(present)}"
            )
        return self

    def to_wire(self) -> dict[str, Any]:
        """Serialize to canonical A2UI 1.0 camelCase wire JSON."""
        data = self.model_dump(by_alias=True, exclude_none=True)
        # Preserve explicit `value: null` in updateDataModel (RFC 6901 key deletion).
        if self.update_data_model is not None and "value" not in data["updateDataModel"]:
            data["updateDataModel"]["value"] = None
        return data


def emit_a2ui(message: A2UIMessage | dict[str, Any]) -> dict[str, Any]:
    """Validate an A2UI 1.0 message and append it to the current turn's output channel."""
    validated = message if isinstance(message, A2UIMessage) else A2UIMessage.model_validate(message)
    wire = validated.to_wire()
    ctx = get_run_context()
    if ctx is not None:
        ctx.a2ui_messages.append(wire)
    return wire


class _EmitA2UIArgs(BaseModel):
    message: dict[str, Any] = Field(
        description=(
            "A2UI 1.0 message envelope with `version: '1.0'` and one of: "
            "`createSurface`, `updateComponents`, `updateDataModel`, `deleteSurface`."
        )
    )


def _run_emit_a2ui(message: dict[str, Any]) -> str:
    try:
        wire = emit_a2ui(message)
    except ValidationError as exc:
        return f"invalid A2UI 1.0 message: {exc}"
    kind = next((k for k in wire if k != "version"), "message")
    return f"emitted A2UI {kind}"


def build_emit_a2ui_tool() -> Tool:
    """Build the vendor-neutral ``emit_a2ui`` tool bound when ``AgentSpec.a2ui`` is true."""
    return Tool(
        name="emit_a2ui",
        description=(
            "Emit an A2UI 1.0 UI surface message (createSurface, updateComponents, "
            "updateDataModel, deleteSurface) out-of-band from the text reply."
        ),
        func=_run_emit_a2ui,
        args_schema=_EmitA2UIArgs,
    )
