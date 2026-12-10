"""The frozen tracing contract: stable span names and attribute keys (Phase 07 DoD).

Every span name and attribute key AgentShip emits is a **public, versioned contract** — P12 (evals)
and P13 (audit) read a trace by these exact strings, so they cannot drift silently. The constants
live in ``agentship-core`` (not the exporter package) so an engine hook can import them even when
``agentship-observability`` is not installed (design §4.6). The human-readable golden copy of this
contract is ``SEMCONV.md``; these constants and that file must stay in lock-step.

Grouping:

- ``SPAN_*`` — the canonical span-tree names (§4.1). ``NODE_PREFIX``/``TOOL_PREFIX`` are prefixes; a
  concrete span is ``node.<node_name>`` / ``tool.<tool_name>``.
- ``GEN_AI_*`` — OpenTelemetry GenAI semantic-convention attribute keys (§4.2). We **adopt**
  these standard keys, we do not invent them; they are restated here as plain strings only
  because the vendor-free kernel cannot import ``opentelemetry.semconv``.
- ``OI_*`` — the OpenInference mirror keys Phoenix's cost panel reads (adopted, not invented).
- ``AS_*`` — AgentShip-owned attribute keys (cost, latency, tenant, replay hash, …).

The ``GEN_AI_*`` / ``OI_*`` values are held to their upstream standards by a drift guard,
``agentship-observability/tests/test_semconv_upstream.py``: it imports the real OpenTelemetry
GenAI and OpenInference constants and fails CI if any value here diverges. Upstream is the
single source of truth; this file only restates it where OTel is not on the import path.
"""

from __future__ import annotations

#: The frozen contract version. Bump only with a documented change to SEMCONV.md; P12/P13 pin it.
#:
#: 0.2.0 — added the voice span and its attributes (§4.11). Additive only: every 0.1.0 name and
#: key is unchanged, so a reader pinned to 0.1.0 keeps working and simply sees a span it does not
#: recognise.
SEMCONV_VERSION = "0.2.0"

# --- Span names (§4.1) -------------------------------------------------------------------------
#: OTel GenAI agent span prefix; see :func:`agent_span` for the emitted name.
SPAN_AGENT = "invoke_agent"
#: Legacy pre-0.3.0 root span prefix accepted by :func:`is_agent_span` during transition.
LEGACY_SPAN_AGENT = "agent"


def agent_span(agent_name: str) -> str:
    """The root span's name: ``invoke_agent <name>``, e.g. ``invoke_agent research-team``.

    Follows OpenTelemetry's GenAI semantic convention ``invoke_agent {gen_ai.agent.name}`` so
    Jaeger, Phoenix, and Langfuse recognise agent spans natively without losing the agent's
    identity in the span list. Falls back to bare ``invoke_agent`` when the name is empty.
    """
    return f"{SPAN_AGENT} {agent_name}" if agent_name else SPAN_AGENT


def is_agent_span(name: str) -> bool:
    """Whether ``name`` is an agent span, matching both GenAI and legacy transition names."""
    return (
        name == SPAN_AGENT
        or name.startswith(f"{SPAN_AGENT} ")
        or name == LEGACY_SPAN_AGENT
        or name.startswith(f"{LEGACY_SPAN_AGENT} ")
    )


SPAN_MODEL = "model"  # the model span's PREFIX; see model_span() for the name actually emitted


#: What a model span's name starts with once it carries the model id.
MODEL_SPAN_PREFIX = "chat "


def is_model_span(name: str) -> bool:
    """Whether ``name`` is a model span, under either form it can take.

    A model span is normally ``chat <model>``, but falls back to the bare ``model`` when the
    model id is unknown — which a fake or offline model produces. Both are model spans, so
    every place that looks for them goes through here rather than repeating the two-way check
    and getting it half right.
    """
    return name == SPAN_MODEL or name.startswith(MODEL_SPAN_PREFIX)


def model_span(model_id: str | None) -> str:
    """A model span's name: ``chat <model>``, e.g. ``chat openai/gpt-4o-mini``.

    Every LLM call used to produce a span called just "model", so a supervisor's trace showed
    several identical rows with no way to see which ran on the cheap classifier and which on
    the expensive specialist without opening each one. OTel's GenAI convention names a model
    span ``{operation} {model}`` for exactly this. Falls back to the bare name when the model
    is unknown, rather than emitting a dangling "chat ".
    """
    return f"{MODEL_SPAN_PREFIX}{model_id}" if model_id else SPAN_MODEL


SPAN_GUARDRAIL_INPUT = "guardrail.input"
SPAN_GUARDRAIL_OUTPUT = "guardrail.output"
SPAN_MEMORY_RECALL = "memory.recall"
SPAN_MEMORY_WRITE = "memory.write"
SPAN_OUTPUT_VALIDATE = "output.validate"

#: One spoken turn: the human stopped talking, and the agent finished answering. The root of a
#: voice trace, with the ordinary ``agent <name>`` span as its child — so a voice turn and a REST
#: turn share the whole inner tree and differ only in what wraps it.
#:
#: A voice turn genuinely costs more than the agent inside it. Recognition and synthesis are
#: network calls to other vendors, and on a slow turn they are usually the reason. A trace that
#: showed only the agent span would put the blame on the model for time the model never spent.
SPAN_VOICE_TURN = "voice.turn"
#: ``node.<name>`` — a LangGraph node / ADK step (repeats per node).
NODE_PREFIX = "node."
#: ``execute_tool <name>`` — one span per tool invocation (OTel GenAI convention).
TOOL_PREFIX = "execute_tool "
#: Legacy pre-0.3.0 tool span prefix accepted by :func:`is_tool_span` during transition.
LEGACY_TOOL_PREFIX = "tool."


def node_span(name: str) -> str:
    """Return the canonical span name for a graph node, e.g. ``node.classify``."""
    return f"{NODE_PREFIX}{name}"


def tool_span(name: str) -> str:
    """Return the OTel GenAI span name for a tool invocation, e.g. ``execute_tool search``."""
    return f"{TOOL_PREFIX}{name}"


def is_tool_span(name: str) -> bool:
    """Whether ``name`` is a tool span, matching both GenAI and legacy transition names."""
    return name.startswith(TOOL_PREFIX) or name.startswith(LEGACY_TOOL_PREFIX)


# --- GenAI semantic-convention attribute keys (§4.2) ------------------------------------------
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"  # "invoke_agent" | "chat" | "execute_tool"
GEN_AI_OPERATION_INVOKE_AGENT = "invoke_agent"
GEN_AI_OPERATION_CHAT = "chat"
GEN_AI_OPERATION_EXECUTE_TOOL = "execute_tool"
#: OTel GenAI provider attribute (supersedes ``gen_ai.system``, which stays emitted in transition).
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_SYSTEM = "gen_ai.system"  # legacy mirror of gen_ai.provider.name during transition
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
#: Of the output tokens, how many the model spent thinking. A subset of the output count,
#: NOT an addition to it — providers bill reasoning as output, and adding it again would
#: double-count the spend. Recorded whether or not content capture is on: it is a number,
#: it leaks nothing, and it is the only thing that explains why a reasoning model cost
#: several times a normal one for the same visible answer.
GEN_AI_USAGE_REASONING_TOKENS = "gen_ai.usage.reasoning_tokens"
#: The model's thinking text. Ours (``agentship.``) rather than a ``gen_ai.`` key because
#: OTel's GenAI conventions have not settled on one; when they do, this moves and the drift
#: guard will say so. Chain-of-thought is content, so it is gated by ``capture_content``.
AS_REASONING = "agentship.reasoning"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"
#: Tool arguments/result — emitted **only** when ``capture_content`` is true (PHI gate, §4.6).
GEN_AI_TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"
GEN_AI_TOOL_CALL_RESULT = "gen_ai.tool.call.result"
#: Prompt/response content — emitted **only** when ``capture_content`` is true (PHI gate, §4.6).
GEN_AI_INPUT_MESSAGES = "gen_ai.input.messages"
GEN_AI_OUTPUT_MESSAGES = "gen_ai.output.messages"

# --- OpenInference mirror keys (Phoenix cost panel) -------------------------------------------
#: The OpenInference content pair. Opik and Phoenix render a span's input/output panels from
#: these, not from ``gen_ai.*.messages`` — so content captured only under the GenAI keys left
#: those panels blank. Mirrored for the same reason the token counts below are: adopted from
#: upstream, not invented. Both are gated by ``capture_content`` (the PHI gate).
OI_INPUT_VALUE = "input.value"
OI_OUTPUT_VALUE = "output.value"

OI_TOKEN_COUNT_PROMPT = "llm.token_count.prompt"
OI_TOKEN_COUNT_COMPLETION = "llm.token_count.completion"
OI_TOKEN_COUNT_TOTAL = "llm.token_count.total"

# --- AgentShip-owned attribute keys -----------------------------------------------------------
AS_COST_USD = "agentship.cost.usd"
AS_LATENCY_MS = "agentship.latency.ms"
AS_STATUS = "agentship.status"  # "ok" | "error" on the root agent span
AS_RUN_MODE = "agentship.run.mode"  # "invoke" | "stream" on the root agent span
AS_TENANT_ID = "agentship.tenant.id"
AS_SESSION_ID = "agentship.session.id"

#: The conversation this turn belongs to, under the bare key backends read. Opik groups traces
#: into threads by an attribute named exactly ``thread_id``; without it a ten-turn conversation
#: shows up as ten unrelated traces. Deliberately un-namespaced for that reason — our own
#: ``agentship.session.id`` carries the same value for anything querying our namespace.
THREAD_ID = "thread_id"
AS_RUN_ID = "agentship.run.id"
AS_AGENT_NAME = "agentship.agent.name"
#: Caller id on the root span — always the salted hash, never the raw id (PHI gate, §4.6).
AS_USER_ID = "agentship.user.id"
AS_TOOL_IDEMPOTENT = "agentship.tool.idempotent"
AS_TOOL_MCP_SERVER = "agentship.tool.mcp_server"
#: Record/replay cassette key: sha256 of the canonicalized request (§4.10). P12 keys replays here.
AS_REPLAY_REQUEST_HASH = "agentship.replay.request_hash"

# --- Voice (§4.11) ----------------------------------------------------------------------------
#: All on the ``voice.turn`` span. Ours rather than ``gen_ai.*`` because OTel's GenAI conventions
#: describe model calls and have nothing to say about recognition, synthesis or turn-taking.
#:
#: The providers are named because a voice stack is four vendors deep and the one that failed is
#: never obvious from the outside: a wrong answer to a misheard question looks exactly like a
#: wrong answer until the trace shows which recogniser produced the words the model was given.
AS_VOICE_FRAMEWORK = "agentship.voice.framework"  # "pipecat" | "livekit"
AS_VOICE_STT = "agentship.voice.stt"  # provider name, e.g. "deepgram"
AS_VOICE_STT_MODEL = "agentship.voice.stt.model"
AS_VOICE_TTS = "agentship.voice.tts"  # provider name, e.g. "cartesia"
AS_VOICE_TTS_MODEL = "agentship.voice.tts.model"
AS_VOICE_VOICE_ID = "agentship.voice.voice_id"
AS_VOICE_LANGUAGE = "agentship.voice.language"

#: Whether the human cut the agent off mid-reply. **Not** an error status: barge-in is the system
#: working, and marking it errored would bury real faults under normal conversation.
AS_VOICE_CANCELLED = "agentship.voice.cancelled"

#: The per-stage latency trace (:class:`agentship_voice.trace.LatencyTrace`), stage by stage.
#: ``ttft`` is time-to-first-token and ``ttfa`` time-to-first-audio; the second is what a human
#: actually waits through, and the gap between them is what synthesis cost.
AS_VOICE_ASR_MS = "agentship.voice.asr.ms"
AS_VOICE_LLM_TTFT_MS = "agentship.voice.llm.ttft.ms"
AS_VOICE_LLM_TOTAL_MS = "agentship.voice.llm.total.ms"
AS_VOICE_TTS_MS = "agentship.voice.tts.ms"
AS_VOICE_TTFA_MS = "agentship.voice.ttfa.ms"
#: The stage that took the largest share of this turn — the answer to "what do I optimise next",
#: computed once here rather than re-derived by every trace reader.
AS_VOICE_SLOWEST_STAGE = "agentship.voice.slowest_stage"
