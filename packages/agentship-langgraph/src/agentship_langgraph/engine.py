"""The LangGraph engine — AgentShip's default single-agent, real-model engine.

:class:`LangGraphEngine` compiles an :class:`~agentship.spec.AgentSpec` into a
LangGraph graph: by default one node that sends ``[system prompt, user input]`` to
a LiteLLM-backed chat model and returns its answer, and — via templates, custom
``build_graph`` authoring, or a declarative ``members:`` team — richer graphs. It
honestly declares what it delivers today: ``streaming``, the LiteLLM ``providers``
it reaches, ``durability="checkpoint"``, ``tool_calling``, ``multi_agent``, and
``hitl="interrupt"``. Structured output is **not** yet built, so it stays off;
declaring it before it works would be the exact over-claim the conformance matrix
exists to catch (*declare, don't fake*), so it remains off until its phase lands
and its conformance cell passes.

**Model injection.** The chat model is resolved through
:func:`agentship_langgraph.models.resolve_model` (referenced via the module, not imported by
name), so offline tests monkeypatch that function to inject a fake model and run
with no network. Production runs resolve a real ``ChatLiteLLM``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, TypedDict

from agentship.engines.base import (
    Engine,
    EngineCapabilities,
    Event,
    Modality,
    Result,
    ResumeToken,
)
from agentship.errors import CapabilityError, ResumeError
from agentship.observability import NoOpObserver, get_observer, tracing_callback_installed
from agentship.thread_lock import resolve_thread_lock
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from . import models
from .agent import LangGraphAgent
from .durability import open_checkpointer, open_turn_state
from .memory import (
    LLMFactExtractor,
    format_recalled_memories,
    make_short_term,
    recall_for_turn,
    select_short_term_messages,
    validate_memory_spec,
    write_after_turn,
)
from .templates import build_single, resolve_template
from .templates.graph_supervisor import INTERNAL_NODES as SUPERVISOR_INTERNAL_NODES
from .tools import ToolCallLogger
from .tracing import ObservabilityCallback
from .vision import assert_vision_model, wrap_for_vision

_engine_logger = logging.getLogger("agentship.engine")

#: Content-block types that carry a model's thinking rather than its reply. Anthropic uses
#: ``thinking``; ``reasoning``/``reasoning_content`` are the names other providers use for the
#: same thing through LiteLLM.
_REASONING_BLOCKS = frozenset({"thinking", "reasoning", "reasoning_content"})


def split_reasoning(message: Any) -> tuple[str, str]:
    """Split a model message into ``(reasoning, answer)``.

    A reasoning model does not return a string. Anthropic-style extended thinking arrives as
    a list of content blocks — ``[{"type": "thinking", ...}, {"type": "text", ...}]`` — and
    DeepSeek and friends report it out-of-band in ``additional_kwargs.reasoning_content``.
    Both must be separated from the reply before it is streamed: emitted whole, the model's
    private deliberation reaches the user as part of its answer.

    Returns empty strings rather than ``None`` so callers can test truthiness without
    juggling two shapes. A plain-string message is all answer and no reasoning, which is
    what every non-reasoning model produces.
    """
    reasoning: list[str] = []
    answer: list[str] = []

    content = getattr(message, "content", None)
    if isinstance(content, str):
        answer.append(content)
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                # A bare string inside a block list is answer text.
                answer.append(str(block))
                continue
            kind = block.get("type")
            if kind in _REASONING_BLOCKS:
                # The payload key matches the block type ("thinking" -> block["thinking"]),
                # but not every provider follows that, so fall back across the known names.
                reasoning.append(
                    str(block.get(kind) or block.get("thinking") or block.get("text") or "")
                )
            elif kind == "text":
                answer.append(str(block.get("text") or ""))

    # Out-of-band reasoning (DeepSeek, some LiteLLM routes) rides alongside string content.
    extra = (getattr(message, "additional_kwargs", None) or {}).get("reasoning_content")
    if extra:
        reasoning.append(str(extra))

    return "".join(reasoning), "".join(answer)


#: A process-wide singleton attached to every run's config. Silent when the ``agentship.tools``
#: logger is at WARNING (the default); enabled by ``--verbose`` so tool calls appear on stderr.
_TOOL_CALL_LOGGER = ToolCallLogger()


def _run_callbacks(mcp_servers: dict[str, str] | None = None) -> list:
    """Build the LangChain callback list for one run: the tool logger plus the span tracer.

    ``mcp_servers`` maps tool name to MCP server so a tool span can name the remote it called.
    The callback has always accepted it and nothing ever passed one, so
    ``agentship.tool.mcp_server`` was defined, documented, stamped by code that ran — and always
    absent, because the map it reads from was always empty. In a trace every MCP tool therefore
    looked like local code, which is the one thing the attribute exists to prevent.

    The tool logger is always present (its output is gated by log level). When the runtime has a
    live observer active for the turn — read via :func:`get_observer`, set while the root ``agent``
    span is open — a fresh :class:`ObservabilityCallback` is added so the model/tool/MCP/node inside
    LangGraph become spans nested under that root. With no observer, or the no-op one, only the tool
    logger runs, so tracing adds nothing when it is off. A new callback per run keeps per-turn span
    state (the ``run_id`` → span map) isolated across concurrent turns.
    """
    callbacks: list = [_TOOL_CALL_LOGGER]
    observer = get_observer()
    # A nested run — a sub-agent dispatched by a supervisor — shares the parent's observer, and
    # LangChain propagates the parent invoke's callbacks into this one. Installing a second
    # tracing callback would make both record the same model call, duplicating the span and
    # double-counting its tokens and cost. The parent's callback already covers us.
    if tracing_callback_installed.get():
        return callbacks
    if observer is not None and not isinstance(observer, NoOpObserver):
        capture = bool(getattr(observer, "capture_content", False))
        callbacks.append(
            ObservabilityCallback(observer, capture_content=capture, mcp_servers=mcp_servers)
        )
    return callbacks


if TYPE_CHECKING:
    from agentship.context import RunContext
    from agentship.spec import AgentSpec
    from langchain_core.language_models.chat_models import BaseChatModel

#: Schema version stamped into every minted ResumeToken blob, so a future change to the
#: blob shape can be detected on resume rather than mis-read.
_TOKEN_SCHEMA_VERSION = 1

#: The checkpoint flush mode passed to LangGraph's ``ainvoke(durability=…)`` for a durable run.
#: Fixed to ``"sync"`` — the strongest crash guarantee: the checkpoint for a completed node lands
#: *before* the next node starts, so a ``kill -9`` mid-run always resumes from a persisted frontier.
#: This is an engine detail, not a user knob: a spec asks for ``durability: checkpoint`` (crash
#: safety), and the engine chooses how to flush. See DESIGN §6.
_CHECKPOINT_FLUSH_MODE = "sync"

#: The state key LangGraph reports pending HITL interrupts under, on both the invoke result and
#: the "updates" stream. Named once because the two paths read it for different reasons and a
#: typo in either silently turns a paused run into a finished-looking one.
_INTERRUPT_KEY = "__interrupt__"


class _AgentState(TypedDict):
    """The graph's state: the conversation's messages, across every turn on this thread.

    ``add_messages`` is the whole of the agent's short-term memory. Without it the channel is
    a plain value and each turn REPLACES it, so the graph starts from nothing every time: an
    agent told a name answered "I don't have access to personal information" one message later,
    which reads as a model limitation rather than as a conversation that was thrown away.

    The reducer is what makes a checkpointer worth having. Threading one through a channel that
    overwrites itself stores a conversation faithfully and then never reads it.
    """

    messages: Annotated[list, add_messages]


def _input_content(text: str, parts: list | None) -> Any:
    """The HumanMessage content for one turn: a plain string, or typed blocks with images.

    Text-only turns keep the plain-string form exactly as before — a block list for a
    text-only turn would change every existing conversation's shape for no benefit. Image
    blocks carry the asset reference form (``asset://…``), never bytes: history and
    checkpoints stay compact, and the bytes are materialized fresh at the model-call
    boundary (see :mod:`agentship_langgraph.vision`).
    """
    from agentship.parts import ImagePart

    images = [p for p in (parts or []) if isinstance(p, ImagePart)]
    if not images:
        return text
    blocks: list[dict] = [{"type": "text", "text": text}]
    for image in images:
        blocks.append({"type": "image_url", "image_url": {"url": image.asset.uri}})
    return blocks


class _CompiledAgent:
    """A built LangGraph agent: the compiled graph plus its system prompt.

    Held opaque by the kernel; only this engine's ``run``/``stream`` read it. The
    system prompt is stored alongside the graph so each turn can seed the message
    list without re-reading the spec.
    """

    def __init__(
        self,
        graph: Any,
        system_prompt: str | None,
        model_id: str,
        *,
        durability: str = "none",
        members: list[str] | None = None,
        bound_tools: list[str] | None = None,
        internal_nodes: frozenset[str] = frozenset(),
        mcp_servers: dict[str, str] | None = None,
        memory_spec: Any = None,
        fact_extractor: Any = None,
    ) -> None:
        """Bind the compiled graph, the optional system prompt, model id, and durability.

        ``internal_nodes`` names nodes whose model output is bookkeeping rather than part of the
        reply. A supervisor's ``classify`` node emits the routing label ("web_researcher"), and
        streaming every node's tokens sent that label to the client glued to the front of the
        answer — "web_researcherHello! How can I assist you today?". A single-agent loop names
        none: there every token IS the reply.

        ``mcp_servers`` maps a tool name to the MCP server that supplied it, so a tool span can
        name the remote it called. Without it every tool looks local, and a slow or failing MCP
        server is indistinguishable in a trace from slow code of our own.

        ``model_id`` is the LiteLLM model string (e.g. ``"openai/gpt-4o-mini"``);
        it is kept so a provider failure at run time can be turned into an
        actionable :class:`~agentship.errors.ModelError` that names the credential.
        ``durability`` (from ``spec.durability``) decides whether ``run`` takes the
        checkpointed path; on that path the engine flushes checkpoints in
        :data:`_CHECKPOINT_FLUSH_MODE` (an engine detail, not a spec field).
        ``members`` names the coordinated sub-agents when this is a declarative
        multi-agent team (empty otherwise) — it makes the ``multi_agent`` capability
        inspectable on the built artifact.
        """
        self.graph = graph
        self.system_prompt = system_prompt
        self.model_id = model_id
        self.durability = durability
        self.members = members or []
        #: Names of the tools bound into this agent (empty when none declared) — makes the
        #: ``tool_calling`` capability inspectable on the built artifact.
        self.bound_tools = bound_tools or []
        self.internal_nodes = internal_nodes
        self.mcp_servers = mcp_servers or {}
        self.memory_spec = memory_spec
        self.fact_extractor = fact_extractor

    @property
    def builder(self) -> Any:
        """The uncompiled ``StateGraph`` behind the compiled graph.

        Durable runs recompile this with a live checkpointer (``builder.compile(
        checkpointer=…)``) because LangGraph binds a checkpointer at compile time and
        the Postgres saver's pool is opened per-run. Every ``CompiledStateGraph``
        retains its ``builder``.
        """
        return self.graph.builder

    def initial_messages(
        self,
        text: str,
        *,
        resuming: bool = False,
        memory_context: str | None = None,
        parts: list | None = None,
    ) -> list:
        """Build turn seed messages: system prompt once (skipped when ``resuming``),
        optional recalled memory, and the user input — as typed content parts when
        the turn carries images.
        """
        messages: list = []
        if self.system_prompt and not resuming:
            messages.append(SystemMessage(content=self.system_prompt))
        if memory_context:
            messages.append(SystemMessage(content=memory_context))
        messages.append(HumanMessage(content=_input_content(text, parts)))
        return messages


class LangGraphEngine(Engine):
    """AgentShip's default engine — a single-agent LangGraph graph over LiteLLM.

    Declares what the engine honestly delivers today: ``streaming``, the LiteLLM
    ``providers`` it can reach, ``durability="checkpoint"`` (per-node checkpoints via
    a LangGraph saver, so a crashed run resumes to an identical result through
    :meth:`resume`), ``tool_calling`` (declared tools/MCP servers are resolved and
    bound into the graph), ``multi_agent`` (a declarative ``members:`` spec compiles
    a real supervisor team), and ``hitl="interrupt"`` (a durable graph node may call
    ``interrupt()`` to pause for human approval and be resumed with the decision).
    Structured output remains **not** implemented, so it stays off
    (``structured_output="none"``) and the capability gate rejects any spec that asks
    for it. The model is resolved via
    :func:`agentship_langgraph.models.resolve_model`, which offline tests monkeypatch
    to inject a fake chat model.
    """

    name: ClassVar[str] = "langgraph"
    capabilities: ClassVar[EngineCapabilities] = EngineCapabilities(
        providers={"openai", "anthropic", "gemini", "ollama"},
        streaming=True,
        durability="checkpoint",
        multi_agent=True,
        tool_calling=True,
        hitl="interrupt",
        multimodal_in={Modality.IMAGE},
        sandbox=True,
    )

    def build(self, spec: AgentSpec, authored: object = None) -> _CompiledAgent:
        """Compile the spec into a runnable graph over the resolved chat model.

        Resolves the chat ``model`` from ``spec.model`` (raising
        :class:`~agentship.errors.SpecError` on an empty model via
        :func:`~agentship_langgraph.models.resolve_model`), threading any
        ``spec.params`` (temperature/max_tokens/api_base/timeout) as generation
        params — ``None`` fields are dropped so the model keeps its own defaults —
        and resolves ``tools`` (empty until Phase 03 wires tool execution).

        The build *body* is chosen so the author never wires a vendor, in order of
        precedence:

        - when ``authored`` is a :class:`~agentship_langgraph.agent.LangGraphAgent`
          (the custom-authoring path, §4.3), its ``build_graph(model, tools)`` is
          called — this is where a developer's native LangGraph runs;
        - else when ``spec.template`` is set, that template's generated
          ``build_graph(model, tools)`` is used (e.g. ``single`` → a prebuilt ReAct
          agent, zero author code);
        - otherwise the engine's own default single-node graph is used.

        Every path hands ``build_graph`` the *same* wired ``model``/``tools`` plain
        params — there is no ``EngineKit`` bundle. A template may return an
        already-compiled graph (``single`` does); the engine detects that and reuses
        it rather than compiling twice. Vendor (LangChain/LangGraph) types are
        confined to this adapter; the core never sees one.
        """
        validate_memory_spec(spec.memory)
        model = self._resolve_model(spec)
        short_term = make_short_term(spec.memory, model)
        # {tool_name: mcp_server_name} for whatever the MCP servers supplied, so a tool span can
        # name the server it actually called instead of looking like local code.
        mcp_servers: dict[str, str] = {}
        tools = self._resolve_tools(spec, mcp_servers)
        # The default single-node graph and custom-authored graphs consume the
        # ``messages`` the run loop seeds, so the engine must seed the system prompt
        # for them. Templates (``single``/``graph``/``autonomous``) build on
        # ``create_react_agent(prompt=...)``, which injects the system prompt inside
        # the graph itself — seeding it again here would send the system message
        # twice. So only the template path hands prompt ownership to the graph.
        prompt_owned_by_graph = False
        members: list[str] = []
        if isinstance(authored, LangGraphAgent):
            _engine_logger.debug("build path=authored model=%s tools=%d", spec.model, len(tools))
            graph = authored.build_graph(model, tools)
        elif spec.members:
            # Declarative multi-agent: the spec's `members:` (each a ref to a sub-agent YAML or an
            # inline prompt) drive a real supervisor — no code: factory. The supervisor seeds and
            # writes its own messages, so it owns the prompt.
            from .templates.graph_supervisor import build_declarative_supervisor

            _engine_logger.debug(
                "build path=multi-agent members=%d model=%s", len(spec.members), spec.model
            )
            graph, members = build_declarative_supervisor(spec, model)
            prompt_owned_by_graph = True
        else:
            template_body = (
                build_single(spec, short_term=short_term)
                if spec.template == "single"
                else resolve_template(spec)
            )
            if template_body is None and tools:
                _engine_logger.debug("tools declared without a template: using template=single")
                template_body = build_single(spec, short_term=short_term)
            if template_body is not None:
                _engine_logger.debug(
                    "build path=template template=%s model=%s tools=%d",
                    spec.template,
                    spec.model,
                    len(tools),
                )
                graph = template_body(model, tools)
                prompt_owned_by_graph = True
            else:
                _engine_logger.debug("build path=default-graph model=%s", spec.model)
                graph = self._build_graph(model, short_term=short_term)
        compiled = graph if isinstance(graph, CompiledStateGraph) else graph.compile()
        from agentship.a2ui import A2UI_SYSTEM_PROMPT
        from agentship.skills import render_agent_prompt

        system_prompt = (
            None if prompt_owned_by_graph else render_agent_prompt(spec.prompt, spec.skills)
        )
        if system_prompt is not None and spec.a2ui:
            system_prompt = f"{system_prompt}\n\n{A2UI_SYSTEM_PROMPT}"
        elif not prompt_owned_by_graph and spec.a2ui:
            system_prompt = A2UI_SYSTEM_PROMPT
        return _CompiledAgent(
            compiled,
            system_prompt,
            spec.model or "",
            durability=spec.durability,
            members=members,
            bound_tools=[t.name for t in tools],
            mcp_servers=mcp_servers,
            # BOTH supervisor paths, which is the bit I got wrong twice. A code-authored
            # supervisor declares `internal_nodes` on itself but has no `spec.members`; a
            # declarative one has `spec.members` but never constructs a SupervisorAgent, so
            # there is nothing to ask. Checking only one silently leaves the other leaking the
            # routing label into the answer.
            internal_nodes=(
                getattr(authored, "internal_nodes", None)
                or (SUPERVISOR_INTERNAL_NODES if spec.members else frozenset())
            ),
            memory_spec=spec.memory,
            fact_extractor=(
                LLMFactExtractor(model)
                if spec.memory and spec.memory.long_term and spec.memory.long_term.enabled
                else None
            ),
        )

    def _resolve_model(self, spec: AgentSpec) -> BaseChatModel:
        """Resolve the LiteLLM-backed chat model for ``spec`` (honouring routing).

        Uses ``RunContext.routed_model`` when a ``route`` step has stamped one on
        the current run (the adapter reads routing, never decides it — §13.5),
        falling back to ``spec.model`` otherwise. ``spec.params`` are threaded as
        generation params with ``None`` fields dropped. The routing branch is a
        no-op today (nothing stamps ``routed_model`` yet) but the seam is honoured
        so Phase 01's ``ModelRouter`` wave drops in without touching this method.
        """
        from agentship.context import get_run_context

        ctx = get_run_context()
        routed = getattr(ctx, "routed_model", None) if ctx is not None else None
        model_id = routed or spec.model or ""
        params = spec.params.model_dump(exclude_none=True) if spec.params else {}
        return wrap_for_vision(models.resolve_model(model_id, **params))

    def _resolve_tools(self, spec: AgentSpec, mcp_servers: dict[str, str] | None = None) -> list:
        """Resolve ``spec.tools`` references into bound LangChain tools (Phase 03 · C1).

        ``mcp_servers``, when given, is filled in with ``{tool_name: server_name}`` for every tool
        an MCP server supplied. It is filled rather than returned so the many callers that just
        want the tool list stay unchanged; the build path passes a dict because tracing needs to
        say which server a tool call actually went to.

        Each ``tools:`` entry is resolved to a vendor-neutral :class:`agentship.tools.Tool`
        (:func:`~agentship.tools.resolve_tool` — a built-in skill name or a ``module:attr``
        reference) and converted to a LangChain ``StructuredTool`` the ``single`` template binds
        into its ReAct loop. ``None``/empty ``tools`` yields ``[]`` (unchanged). A bad reference
        fails fast via :class:`~agentship.errors.SpecError`.

        When ``spec.mcp`` declares MCP servers, their tools are discovered via
        ``langchain-mcp-adapters`` (:func:`~agentship_langgraph.mcp.discover_mcp_tools_sync`) and
        appended — an MCP tool and a native tool are indistinguishable to the graph. Finally, when
        ``spec.allowed_tools`` is set, the combined list is filtered to those names (the guard
        against many MCP servers flooding the model with tools).

        A ``spec.sandbox`` block adds ``run_python`` / ``run_shell`` tools that run in the agent's
        own sandbox, built and isolation-checked here at build time.
        """
        from agentship.tools import resolve_tool

        from .tools import survive_tool_errors, to_langchain_tool

        if mcp_servers is None:
            mcp_servers = {}
        confirm = spec.confirm_writes
        tools = [
            to_langchain_tool(resolve_tool(ref), confirm_writes=confirm)
            for ref in (spec.tools or [])
        ]
        if spec.sandbox is not None:
            from agentship.sandbox import sandbox_tools

            # One runner per agent, so team members never share an execution environment.
            tools += [
                to_langchain_tool(tool, confirm_writes=confirm)
                for tool in sandbox_tools(spec.sandbox, agent=spec.name)
            ]
        if spec.mcp:
            from .mcp import discover_mcp_tools_sync, wrap_mcp_app_tool

            # Discovered one server at a time so each tool can be attributed to the server that
            # served it. That attribution is the whole point of `agentship.tool.mcp_server`: in a
            # trace an MCP tool is otherwise indistinguishable from a native one, so a slow or
            # failing remote server looks exactly like slow local code. It also gives each server
            # its own discovery timeout rather than one shared budget the first slow server eats.
            for server_name, server_spec in spec.mcp.items():
                # Wrapped, because MCP tools arrive already built from the MCP client and so never
                # pass through to_langchain_tool's error guard. Without this a failing MCP server
                # crashes the turn while a failing native tool degrades — the two are meant to be
                # indistinguishable to the agent, including when they fail.
                for discovered in discover_mcp_tools_sync({server_name: server_spec}):
                    mcp_servers[discovered.name] = server_name
                    wrapped = wrap_mcp_app_tool(discovered, server_spec, server_name=server_name)
                    tools.append(survive_tool_errors(wrapped))
        if spec.allowed_tools is not None:
            allow = set(spec.allowed_tools)
            before = {t.name for t in tools}
            tools = [t for t in tools if t.name in allow]
            dropped = before - {t.name for t in tools}
            if dropped:
                _engine_logger.warning(
                    "allowed_tools dropped %d tool(s) the model will not see: %s",
                    len(dropped),
                    ", ".join(sorted(dropped)),
                )
        if spec.a2ui:
            from agentship.a2ui import build_emit_a2ui_tool

            tools.append(to_langchain_tool(build_emit_a2ui_tool(), confirm_writes=False))
        return tools

    def _build_graph(self, model: BaseChatModel, short_term: Any = None) -> Any:
        """Wire and compile the minimal ``START → agent → END`` graph for ``model``."""
        if short_term is None:

            def call_model(state: _AgentState) -> dict:
                reply = model.invoke(state["messages"])
                return {"messages": [*state["messages"], reply]}

            node: Any = call_model
        else:

            async def call_model_trimmed(state: _AgentState) -> dict:
                context = await select_short_term_messages(short_term, state["messages"])
                reply = (
                    await model.ainvoke(context)
                    if hasattr(model, "ainvoke")
                    else model.invoke(context)
                )
                return {"messages": [reply]}

            node = call_model_trimmed

        builder = StateGraph(_AgentState)
        builder.add_node("agent", node)
        builder.add_edge(START, "agent")
        builder.add_edge("agent", END)
        return builder.compile()

    async def run(
        self, compiled: _CompiledAgent, text: str, ctx: RunContext, *, parts: list | None = None
    ) -> Result:
        """Run one turn and return the model's answer as the :class:`Result` output.

        Invokes the compiled graph on ``[system prompt, user input]`` and returns
        the content of the final message (the model's reply). A provider/credential
        failure is turned into an actionable
        :class:`~agentship.errors.ModelError` via
        :func:`agentship_langgraph.models.map_model_error` (which names the missing env var);
        the original exception is chained so ``--debug`` still shows the full cause.

        When the agent declares ``durability="checkpoint"`` the run takes the durable
        path (:meth:`_run_durable`): a per-run checkpointer is opened, the graph is
        checkpointed per node, and a :class:`~agentship.engines.base.ResumeToken` is
        minted so a crash can be resumed to an identical result.
        """
        # Every run goes through the checkpointer, because that is what threads the
        # conversation: LangGraph replays a thread's messages from it, so without one the
        # agent starts blank on every turn. `durability` is a SEPARATE promise — surviving a
        # crash and being resumable — and it is honoured in _run_durable, which additionally
        # mints a ResumeToken. Session memory must not require opting into crash recovery.
        if parts:
            assert_vision_model(ctx.routed_model or compiled.model_id)
        return await self._run_durable(compiled, text, ctx, parts=parts)

    async def _run_without_memory(self, compiled: _CompiledAgent, text: str, ctx: RunContext):
        """The old stateless path: invoke the graph with no checkpointer, keeping no history.

        Retained because a caller that genuinely wants a one-shot turn should not pay for
        state; reachable today only by using a fresh ``session_id`` per turn, which is the
        documented way to opt out of memory.
        """
        try:
            state = await compiled.graph.ainvoke(
                {"messages": compiled.initial_messages(text)},
                config={"callbacks": _run_callbacks(compiled.mcp_servers)},
            )
        except Exception as exc:
            # Only a genuine provider failure becomes a ModelError. Anything else — a missing
            # checkpoint table, a tool bug — keeps its own type so the message points at the
            # system that actually failed.
            if models.is_provider_error(exc):
                raise models.map_model_error(compiled.model_id, exc) from exc
            raise
        answer = state["messages"][-1].content
        return Result(output=answer)

    @staticmethod
    def _conninfo() -> str | None:
        """The Postgres connection string for durable state, or ``None`` for in-memory.

        Reads ``AGENT_SESSION_STORE_URI``; when unset, durable runs fall back to an
        in-memory saver (single-process durability — fine for dev/tests, not a crash
        guarantee across processes).
        """
        return os.environ.get("AGENT_SESSION_STORE_URI")

    @staticmethod
    async def _has_history(saver: Any, thread_id: str) -> bool:
        """Whether this conversation already holds messages.

        Asked of the checkpointer rather than tracked in memory, because the answer has to
        survive a restart: the conversation is in the store, and a process that just started
        would otherwise re-seed a system prompt into a thread that already has one.
        """
        try:
            existing = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
        except Exception:  # noqa: BLE001 — a store hiccup must not fail the turn
            return False
        return existing is not None

    @staticmethod
    def _with_checkpointer(compiled: _CompiledAgent, saver: Any) -> Any:
        """Return this agent's graph bound to ``saver``, without rebuilding it.

        Recompiling ``builder`` looks equivalent and is not. A prebuilt graph — which is what
        ``create_react_agent`` returns — carries configuration that only the prebuilt
        constructor applies, and a graph rebuilt from its bare builder loses it: state stopped
        accumulating across turns, so every turn began from nothing. The agent answered "what
        is my name?" with "I don't have access to personal information" one message after being
        told, which reads as a model limitation rather than as a lost conversation.

        Attaching the saver to the already-compiled graph keeps the graph the template built
        and adds only the thing a run needs.

        KNOWN HAZARD, not yet fixed: this mutates the agent's shared graph. The saver belongs
        to one run — under Postgres it owns a connection pool closed when that run's context
        exits — so two concurrent turns on one agent overwrite each other's, and whichever
        finishes first closes a pool the other may still be writing through. Not reachable
        today: the in-memory saver is a module-level singleton, so every run assigns the same
        object, and only a Postgres deployment serving concurrent turns is exposed.

        A per-run ``copy.copy`` of the graph was tried and reverted: it leaves LangGraph's
        Pregel loop missing internals and breaks synchronous checkpoint flushing outright
        (``AsyncPregelLoop`` has no ``_put_checkpoint_fut``). Trading working durability for a
        race nobody has hit is a bad exchange, so the hazard is written down instead of
        papered over. The real fix is a per-run compiled graph that keeps the prebuilt
        configuration — which is the thing recompiling from ``builder`` loses.
        """
        graph = compiled.graph
        graph.checkpointer = saver
        return graph

    @staticmethod
    def _thread_config(thread_id: str, mcp_servers: dict[str, str] | None = None) -> dict:
        """The LangGraph ``configurable`` config that binds a run to its checkpoint thread.

        Carries the run's callbacks (:func:`_run_callbacks`): the tool logger — silent at WARNING,
        visible with ``--verbose`` — plus the span tracer when an observer is active, so durable and
        resumed runs are traced on the same footing as a plain ``run``.

        ``mcp_servers`` rides along so a tool span can name the MCP server it called; see
        :func:`_run_callbacks`.
        """
        return {
            "configurable": {"thread_id": thread_id},
            "callbacks": _run_callbacks(mcp_servers),
        }

    def _mint_token(self, thread_id: str, snapshot: Any, *, interrupted: bool) -> ResumeToken:
        """Mint a ``ResumeToken`` from a state snapshot — all LangGraph fields live in ``blob``.

        Core never inspects ``blob``; it round-trips it as JSONB and hands it back on
        :meth:`resume`. ``checkpoint_id`` comes from the snapshot's config so resume
        re-hydrates the exact frontier.
        """
        checkpoint_id = snapshot.config.get("configurable", {}).get("checkpoint_id")
        return ResumeToken(
            engine=self.name,
            blob={
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
                "interrupt": interrupted,
                "schema_version": _TOKEN_SCHEMA_VERSION,
            },
        )

    @staticmethod
    def _interrupt_payload(state: Any) -> dict | None:
        """The payload of a pending HITL ``interrupt(...)``, or ``None`` if the run completed.

        LangGraph returns pending interrupts under the ``__interrupt__`` key; the first one's
        ``value`` is exactly what the node passed to ``interrupt(...)``. Wrapped to a dict so the
        client always gets a structured payload.
        """
        interrupts = state.get(_INTERRUPT_KEY) if isinstance(state, dict) else None
        if not interrupts:
            return None
        payload = interrupts[0].value
        return payload if isinstance(payload, dict) else {"payload": payload}

    async def _invoke_and_finalize(
        self,
        graph: Any,
        invoke_input: Any,
        thread_id: str,
        model_id: str,
        *,
        durable: bool = True,
        mcp_servers: dict[str, str] | None = None,
    ) -> Result:
        """Invoke (or resume) the graph, then surface any interrupt and mint a token if durable.

        Shared by :meth:`_run_durable` and :meth:`resume` so both paths finalize identically: on a
        HITL interrupt the :class:`Result` carries the payload plus a token with ``interrupt=True``
        and no output; otherwise it carries the answer plus a terminal token. Checkpoints are
        flushed in :data:`_CHECKPOINT_FLUSH_MODE` (``sync``) so a completed node's state is durable
        before the next node runs.

        ``durable`` separates the two promises that used to travel together. Every run threads a
        checkpointer — that is what gives the conversation memory — but only a run that asked for
        ``durability: checkpoint`` mints a :class:`ResumeToken`, because the token is a claim that
        this run can be resumed after a crash. Handing one to a non-durable agent would advertise
        a guarantee it does not have.
        """
        cfg = self._thread_config(thread_id, mcp_servers)
        try:
            state = await graph.ainvoke(invoke_input, config=cfg, durability=_CHECKPOINT_FLUSH_MODE)
        except Exception as exc:
            if models.is_provider_error(exc):
                raise models.map_model_error(model_id, exc) from exc
            raise
        payload = self._interrupt_payload(state)
        token = None
        if durable:
            snapshot = await graph.aget_state(cfg)
            token = self._mint_token(thread_id, snapshot, interrupted=payload is not None)
        if payload is not None:
            return Result(output=None, resume_token=token, interrupt=payload)
        return Result(output=state["messages"][-1].content, resume_token=token)

    async def _run_durable(
        self, compiled: _CompiledAgent, text: str, ctx: RunContext, *, parts: list | None = None
    ) -> Result:
        """Run one turn under a per-run checkpointer, finalizing via :meth:`_invoke_and_finalize`.

        Opens a per-run checkpointer (Postgres when ``AGENT_SESSION_STORE_URI`` is set, else
        in-memory), recompiles the graph with it, and invokes with the run's ``thread_id``
        (``ctx.session_id``); checkpoints flush per node in :data:`_CHECKPOINT_FLUSH_MODE`.
        """
        thread_id = ctx.conversation_key
        conninfo = self._conninfo()
        store = "postgres" if conninfo else "in-memory"
        _engine_logger.info(
            "checkpoint store=%s thread=%s flush=%s", store, thread_id, _CHECKPOINT_FLUSH_MODE
        )
        memory_context = format_recalled_memories(
            await recall_for_turn(compiled.memory_spec, conninfo, ctx, text)
        )
        async with open_turn_state(conninfo, ctx) as saver:
            graph = self._with_checkpointer(compiled, saver)
            resuming = await self._has_history(saver, thread_id)
            result = await self._invoke_and_finalize(
                graph,
                {
                    "messages": compiled.initial_messages(
                        text, resuming=resuming, memory_context=memory_context, parts=parts
                    )
                },
                thread_id,
                compiled.model_id,
                durable=compiled.durability == "checkpoint",
                mcp_servers=compiled.mcp_servers,
            )
        if result.interrupt is None and isinstance(result.output, str):
            await write_after_turn(
                compiled.memory_spec,
                conninfo,
                ctx,
                text,
                result.output,
                compiled.fact_extractor,
            )
        return result

    async def resume(
        self,
        compiled: _CompiledAgent,
        token: ResumeToken,
        ctx: RunContext,
        *,
        resume_value: Any = None,
    ) -> Result:
        """Continue a durable run from a ``ResumeToken``, holding the single-owner thread lock.

        Rejects a token minted by another engine, then — under the single-owner
        :class:`~agentship.thread_lock.ThreadLock` for ``(tenant, thread)`` so a replay or a second
        worker cannot double-execute — recompiles the graph with a fresh checkpointer and continues.
        For a plain crash-resume it invokes with ``None`` (LangGraph resumes from the last
        checkpoint; completed nodes are not re-run); for a HITL interrupt it invokes with
        ``Command(resume=resume_value)`` so the human's decision flows back into the paused
        ``interrupt()``. A missing/stale checkpoint surfaces as
        :class:`~agentship.errors.ResumeError`.
        """
        if token.engine != self.name:
            raise CapabilityError(
                f"resume token was minted by engine {token.engine!r} but this is "
                f"engine {self.name!r} — a token can only be resumed on the engine that minted it"
            )
        # The thread comes from WHO IS ASKING, never from the token. A token is a client-held
        # value with no signature, and its thread id is plainly "tenant/agent/session" — so
        # trusting it let a caller in one tenant write another tenant's id into a token and
        # continue, or read, that tenant's conversation. The caller's own tenant, this agent and
        # the session they name decide the thread; a token that points anywhere else is refused.
        thread_id = ctx.conversation_key
        claimed = token.blob.get("thread_id")
        if claimed and claimed != thread_id:
            raise ResumeError(
                f"this resume token belongs to a different conversation than session "
                f"{ctx.session_id!r} — resume with the session_id of the run that minted it"
            )
        was_interrupted = token.blob.get("interrupt", False)
        _engine_logger.info(
            "resume thread=%s interrupted=%s resume_value=%s",
            thread_id,
            was_interrupted,
            repr(resume_value) if resume_value is not None else "None (crash-resume)",
        )
        conninfo = self._conninfo()
        cfg = self._thread_config(thread_id, compiled.mcp_servers)
        invoke_input = Command(resume=resume_value) if resume_value is not None else None
        async with resolve_thread_lock(ctx.caller.tenant_id, thread_id, conninfo=conninfo):
            async with open_turn_state(conninfo, ctx) as saver:
                graph = self._with_checkpointer(compiled, saver)
                existing = await graph.aget_state(cfg)
                if existing is None or existing.created_at is None:
                    raise ResumeError(
                        f"no checkpoint found for thread {thread_id!r} — the run cannot be "
                        f"resumed (it may have been compacted or never started)"
                    )
                # Establish the run context so replayed nodes/tools can read it (idempotency
                # keys, dispatch identity) — resume is entered directly, not via RunnableAgent.run.
                from agentship.context import current_run

                token_ctx = current_run.set(ctx)
                try:
                    return await self._invoke_and_finalize(
                        graph,
                        invoke_input,
                        thread_id,
                        compiled.model_id,
                        mcp_servers=compiled.mcp_servers,
                    )
                finally:
                    current_run.reset(token_ctx)

    async def stream(
        self, compiled: _CompiledAgent, text: str, ctx: RunContext, *, parts: list | None = None
    ) -> AsyncIterator[Event]:
        """Stream the model's answer as token ``content`` chunks, then a terminal ``done``.

        Uses LangGraph's ``stream_mode="messages"`` and keeps only the model's own
        :class:`AIMessageChunk` tokens (never the replayed input messages), each
        emitted as a ``content`` event. A single ``done`` event terminates the
        stream once the graph completes. A provider/credential failure raised while
        streaming is turned into an actionable
        :class:`~agentship.errors.ModelError` via
        :func:`agentship_langgraph.models.map_model_error`, chaining the original cause.

        **No-silent-empty guarantee.** A model that does not stream tokens (e.g. a
        provider/model that ignores ``streaming=True``) surfaces its reply as a
        single whole :class:`~langchain_core.messages.AIMessage`, which is *not* an
        ``AIMessageChunk`` and so passes the token filter untouched. If the whole
        stream produced no chunk content, we fall back to emitting that final
        message's content as one ``content`` event before ``done`` — so ``--stream``
        never silently yields nothing. When real chunks did arrive, no fallback is
        emitted (no double-emit): the token stream is authoritative.
        """
        # A streamed turn is threaded through a checkpointer exactly like `run`, because that
        # is what gives a conversation its memory. Without it the graph starts from nothing
        # every turn: the agent answered "what do you mean?" with a description of itself,
        # having no idea what it had just said. Streaming is a delivery mode, not a different
        # kind of conversation, so it cannot come with a different set of guarantees.
        if parts:
            assert_vision_model(ctx.routed_model or compiled.model_id)
        thread_id = ctx.conversation_key
        conninfo = self._conninfo()
        memory_context = format_recalled_memories(
            await recall_for_turn(compiled.memory_spec, conninfo, ctx, text)
        )
        async with open_turn_state(conninfo, ctx) as saver:
            graph = self._with_checkpointer(compiled, saver)
            resuming = await self._has_history(saver, thread_id)
            async for event in self._stream_graph(
                graph,
                compiled,
                text,
                thread_id,
                resuming,
                ctx=ctx,
                conninfo=conninfo,
                memory_context=memory_context,
                parts=parts,
            ):
                yield event

    async def amend_conversation(
        self, compiled: _CompiledAgent, ctx: RunContext, text: str
    ) -> bool:
        """Rewrite the last assistant message in this thread to ``text``. See the base docstring.

        Done by writing a message carrying the **same id** as the one being replaced. That is not
        a trick: ``add_messages`` treats a matching id as an update rather than an append, which
        is exactly the "edit what was said" operation, and it is why the reducer is the right
        substrate for this instead of a bespoke history table.

        Fail-open. The caller is a turn that has already ended — on a barge-in, the human is
        drawing breath to say the next thing — so a store hiccup is logged and swallowed. A
        slightly stale history is a far smaller problem than an exception surfacing as silence.
        """
        from langchain_core.messages import AIMessage

        thread_id = ctx.conversation_key
        try:
            async with open_checkpointer(self._conninfo()) as saver:
                graph = self._with_checkpointer(compiled, saver)
                config = {"configurable": {"thread_id": thread_id}}
                snapshot = await graph.aget_state(config)
                messages = (snapshot.values or {}).get("messages") or []
                last = next(
                    (m for m in reversed(messages) if isinstance(m, AIMessage)),
                    None,
                )
                if last is None or getattr(last, "id", None) is None:
                    # Nothing was checkpointed for this turn — the interruption landed before the
                    # node completed, so there is no overstated reply to correct.
                    return False
                await graph.aupdate_state(
                    config, {"messages": [AIMessage(id=last.id, content=text)]}
                )
                return True
        except Exception:  # noqa: BLE001 — correcting history must never break a conversation
            _engine_logger.warning(
                "could not amend conversation thread=%s", thread_id, exc_info=True
            )
            return False

    async def _stream_graph(
        self,
        graph: Any,
        compiled: _CompiledAgent,
        text: str,
        thread_id: str,
        resuming: bool,
        *,
        ctx: RunContext,
        conninfo: str | None = None,
        memory_context: str | None = None,
        parts: list | None = None,
    ) -> AsyncIterator[Event]:
        """Drive one streamed turn over ``graph``, already bound to a checkpointer."""
        # Two modes, because they carry different things: "messages" gives the model's
        # token stream, "updates" gives each node's state update — which is the only place
        # the tool node's ToolMessage appears. Listening on messages alone is why tool
        # results were invisible to a streaming client.
        stream = graph.astream(
            {
                "messages": compiled.initial_messages(
                    text, resuming=resuming, memory_context=memory_context, parts=parts
                )
            },
            stream_mode=["messages", "updates"],
            config=self._thread_config(thread_id, compiled.mcp_servers),
        )
        streamed_content = False
        collected_chunks: list[str] = []
        last_full_content: Any = None
        a2ui_emitted = 0
        mcp_apps_emitted = 0
        #: The pending interrupts, once the graph reports one. A streamed turn ends the same way
        #: whether it finished or paused — the events simply stop — so the difference has to be
        #: captured while it is being told to us.
        interrupted: Any = None
        try:
            async for mode, payload in stream:
                if mode == "updates":
                    # Each node's completed state update. Tool events come from here rather
                    # than from the token stream because a streaming chunk carries only a
                    # PARTIAL tool call — the name in one chunk, the arguments dribbling in
                    # over later ones — which emitted a duplicate with an empty name.
                    for key, update in (payload or {}).items():
                        if key == _INTERRUPT_KEY:
                            # A pause, not a node update. LangGraph reports it here as a TUPLE
                            # of Interrupt objects, and the loop below assumed every value was
                            # a node's dict — so streaming any agent with a human approval gate
                            # died on `'tuple' object has no attribute 'get'`, which reached
                            # the caller as an error frame naming a type they had never heard
                            # of. Captured here and reported as a `paused` event at the end,
                            # because the resume token needs the finished checkpoint.
                            interrupted = update
                            continue
                        if not isinstance(update, dict):
                            # Any other non-dict update is bookkeeping we do not model. Skipped
                            # rather than assumed, so a future LangGraph key cannot crash a turn
                            # the way `__interrupt__` just did.
                            continue
                        for produced in update.get("messages", []) or []:
                            if isinstance(produced, ToolMessage):
                                yield Event(
                                    type="tool_result",
                                    data={"tool": produced.name, "result": produced.content},
                                )
                            for call in getattr(produced, "tool_calls", None) or []:
                                yield Event(
                                    type="tool_call",
                                    data={
                                        "tool": call.get("name"),
                                        "args": call.get("args") or {},
                                    },
                                )
                    while a2ui_emitted < len(ctx.a2ui_messages):
                        yield Event(type="a2ui", data=ctx.a2ui_messages[a2ui_emitted])
                        a2ui_emitted += 1
                    while mcp_apps_emitted < len(ctx.mcp_apps):
                        yield Event(type="mcp_app", data=ctx.mcp_apps[mcp_apps_emitted])
                        mcp_apps_emitted += 1
                    continue
                message, metadata = payload
                meta = metadata or {}
                if meta.get("langgraph_node") in compiled.internal_nodes or (
                    "agentship:internal" in (meta.get("tags") or ())
                ):
                    continue
                if isinstance(message, AIMessageChunk):
                    if message.content or (message.additional_kwargs or {}).get(
                        "reasoning_content"
                    ):
                        # A reasoning model's content is a list of blocks, not a string.
                        # Emitting it whole put the model's private thinking into the answer.
                        reasoning, answer = split_reasoning(message)
                        if reasoning:
                            yield Event(type="reasoning", data=reasoning)
                        if answer:
                            streamed_content = True
                            collected_chunks.append(answer)
                            yield Event(type="content", data=answer)
                elif isinstance(message, AIMessage) and message.content:
                    # Same split for a whole (non-chunk) reply, so a model that does not
                    # stream still keeps its thinking out of the fallback answer below.
                    _whole_reasoning, _whole_answer = split_reasoning(message)
                    if _whole_reasoning:
                        # A model that returns its thinking in one whole message rather than
                        # in chunks still has to surface it, or reasoning is visible only
                        # from providers that happen to stream.
                        yield Event(type="reasoning", data=_whole_reasoning)
                    if _whole_answer:
                        last_full_content = _whole_answer
                        continue
                    # A whole (non-chunk) model reply — remember its content as the
                    # fallback answer in case no chunk content ever arrives. Gated on
                    # AIMessage so the replayed Human/System input is never mistaken
                    # for the answer.
                    last_full_content = message.content
        except Exception as exc:
            # Only a genuine provider failure becomes a ModelError. Anything else — a missing
            # checkpoint table, a tool bug — keeps its own type so the message points at the
            # system that actually failed.
            if models.is_provider_error(exc):
                raise models.map_model_error(compiled.model_id, exc) from exc
            raise
        while a2ui_emitted < len(ctx.a2ui_messages):
            yield Event(type="a2ui", data=ctx.a2ui_messages[a2ui_emitted])
            a2ui_emitted += 1
        while mcp_apps_emitted < len(ctx.mcp_apps):
            yield Event(type="mcp_app", data=ctx.mcp_apps[mcp_apps_emitted])
            mcp_apps_emitted += 1
        if not streamed_content and last_full_content:
            yield Event(type="content", data=last_full_content)
        if interrupted:
            yield await self._pause_event(graph, compiled, thread_id, interrupted)
        else:
            assistant_text = (
                "".join(collected_chunks) if streamed_content else str(last_full_content or "")
            )
            await write_after_turn(
                compiled.memory_spec,
                conninfo,
                ctx,
                text,
                assistant_text,
                compiled.fact_extractor,
            )
        yield Event(type="done")

    async def _pause_event(
        self, graph: Any, compiled: _CompiledAgent, thread_id: str, interrupts: Any
    ) -> Event:
        """Build the ``paused`` event for a streamed turn that stopped at a HITL interrupt.

        A streamed run that pauses is indistinguishable from one that finished — the events
        simply stop — so until this existed the turn ended with ``done`` and **no resume token
        was ever minted**. The client was told the turn was complete while the run sat waiting in
        the checkpointer, unresumable by anyone. A human approval gate worked over ``:invoke``
        and silently broke the moment the same agent was streamed.

        The payload comes from what the stream reported; the token needs the checkpoint id, which
        only the finished snapshot has. Minting is gated on durability exactly as the
        non-streaming path gates it: a token promises the run can be picked up again, and only
        checkpointed durability keeps that promise. A non-durable pause is still reported without
        one — the run *is* waiting, and saying otherwise is the bug being fixed.
        """
        payload = getattr(interrupts[0], "value", interrupts[0]) if interrupts else None
        if not isinstance(payload, dict):
            payload = {"value": payload}
        token = None
        if compiled.durability == "checkpoint":
            try:
                snapshot = await graph.aget_state(self._thread_config(thread_id))
                token = self._mint_token(thread_id, snapshot, interrupted=True)
            except Exception:  # noqa: BLE001 — a token we cannot mint must not lose the pause
                _engine_logger.warning(
                    "paused thread=%s but could not mint a resume token", thread_id, exc_info=True
                )
        return Event(
            type="paused",
            data={"interrupt": payload, "resume_token": token.model_dump() if token else None},
        )
