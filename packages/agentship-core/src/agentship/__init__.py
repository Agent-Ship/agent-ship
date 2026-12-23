"""AgentShip — an open, recipe-first harness for agentic systems.

Author an agent (or a team) in YAML or Python and get the plumbing wired behind
small, stable seams. This module re-exports the kernel's public surface: the spec,
the identity backbone, the runtime, and the error taxonomy.
"""

from __future__ import annotations

from .a2ui import A2UIMessage, emit_a2ui
from .context import Caller, RunContext, RunMode, get_run_context
from .engines.base import Engine, EngineCapabilities, Event, Result, ResumeToken
from .errors import (
    AgentShipError,
    CapabilityError,
    EngineNotFoundError,
    SpecError,
)
from .mcp_apps import MCPAppResource, emit_mcp_app
from .media.assets import AssetRef, AssetSink
from .memory import MEMORY_STORES, resolve_memory_store
from .middleware import Middleware
from .parts import ContentPart, ImagePart, TextPart
from .primitives.model_router import (
    DefaultModelRouter,
    ModelRouter,
    resolve_model_router,
)
from .runtime import RunnableAgent, build_agent
from .spec import (
    AgentSpec,
    LongTermMemorySpec,
    MemberSpec,
    MemorySpec,
    ModelParams,
    ObservabilitySpec,
    ShortTermMemorySpec,
    load_spec,
    resolve_code,
)

__all__ = [
    "AgentSpec",
    "A2UIMessage",
    "MCPAppResource",
    "emit_a2ui",
    "emit_mcp_app",
    "LongTermMemorySpec",
    "MemberSpec",
    "MemorySpec",
    "ModelParams",
    "ObservabilitySpec",
    "ShortTermMemorySpec",
    "MEMORY_STORES",
    "resolve_memory_store",
    "load_spec",
    "resolve_code",
    "Caller",
    "RunContext",
    "RunMode",
    "get_run_context",
    "RunnableAgent",
    "build_agent",
    "Middleware",
    "ModelRouter",
    "DefaultModelRouter",
    "resolve_model_router",
    "Engine",
    "EngineCapabilities",
    "Event",
    "ResumeToken",
    "Result",
    "AgentShipError",
    "SpecError",
    "CapabilityError",
    "EngineNotFoundError",
    "AssetRef",
    "AssetSink",
    "ContentPart",
    "ImagePart",
    "TextPart",
]
