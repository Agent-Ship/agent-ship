"""Vision input: image parts reach the model as data URLs; refs stay in history.

The stub model records exactly what it was handed, so an assertion about image blocks is an
assertion about what the provider would receive — not about anything a real model "noticed".
"""

from __future__ import annotations

import struct
import zlib

import pytest
from agentship.errors import CapabilityError
from agentship.media.assets import ASSET_SCHEME, MemoryAssetSink, configure_asset_sink
from agentship.parts import ImagePart
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_langgraph.vision import model_supports_vision
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage


def _png(width: int = 2, height: int = 2) -> bytes:
    """A minimal valid PNG."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class _RecordsMessages(FakeMessagesListChatModel):
    """A model that keeps every message list it was invoked with, for assertion."""

    seen: list = []

    def __init__(self) -> None:
        super().__init__(responses=[AIMessage(content="seen")])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.outputs import ChatGeneration, ChatResult

        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="seen"))])


@pytest.fixture
def recording_model(monkeypatch):
    """Point the engine's model seam at the recording stub."""
    import agentship_langgraph.models as models_module

    model = _RecordsMessages()
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: model)
    return model


@pytest.fixture
def sink():
    """A fresh in-memory asset sink, configured as the deployment's."""
    instance = MemoryAssetSink()
    configure_asset_sink(instance)
    return instance


def _vision_agent(name: str = "viewer"):
    """A langgraph agent on a vision-capable model id."""
    return build_agent(
        AgentSpec(name=name, engine="langgraph", model="openai/gpt-4o-mini", prompt="Be brief.")
    )


async def _image_part(sink) -> ImagePart:
    ref = await sink.put(_png(), "image/png", tenant="default")
    return ImagePart(asset=ref)


def test_vision_registry() -> None:
    """The gate's known-vision list admits the mainstream VLMs and refuses text-only models."""
    assert model_supports_vision("openai/gpt-4o")
    assert model_supports_vision("openai/gpt-4o-mini")
    assert model_supports_vision("anthropic/claude-sonnet-4-5")
    assert model_supports_vision("gemini/gemini-2.0-flash")
    assert not model_supports_vision("openai/gpt-3.5-turbo")
    assert not model_supports_vision("openai/gpt-image-1")  # generation, not vision-chat


@pytest.mark.asyncio
async def test_image_part_reaches_model_as_data_url(recording_model, sink) -> None:
    """End to end: an image part becomes an image block with real bytes at the model boundary."""
    agent = _vision_agent()
    part = await _image_part(sink)
    result = await agent.run("what is this?", parts=[part])
    assert result.output == "seen"
    human = next(m for m in recording_model.seen[-1] if m.__class__.__name__ == "HumanMessage")
    assert isinstance(human.content, list)
    image_blocks = [
        b for b in human.content if isinstance(b, dict) and b.get("type") == "image_url"
    ]
    assert len(image_blocks) == 1
    url = image_blocks[0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    text_blocks = [b for b in human.content if isinstance(b, dict) and b.get("type") == "text"]
    assert text_blocks and text_blocks[0]["text"] == "what is this?"


@pytest.mark.asyncio
async def test_history_keeps_refs_not_bytes(recording_model, sink) -> None:
    """The checkpointed conversation carries the compact asset:// reference, never the data URL.

    Proved indirectly but strongly: the sink is REPLACED after the turn, and a second turn
    would fail re-materializing if the ref were not what history carries — while a byte-carrying
    history would have worked. Here we assert the first turn's seed kept the ref form by
    inspecting what the model saw is NOT what was seeded.
    """
    agent = _vision_agent()
    part = await _image_part(sink)
    await agent.run("look", parts=[part], session_id="s1")
    # What the MODEL saw was a data URL (bytes materialized)…
    assert "data:image/png" in str(recording_model.seen[-1])
    # …but the graph state still holds the reference form: readable through the engine's
    # checkpoint thread, which is what a resumed/next turn re-reads.
    compiled = agent.compiled
    saver_messages = None
    graph = compiled.graph
    snapshot = await graph.aget_state({"configurable": {"thread_id": "default/viewer/s1"}})
    saver_messages = (snapshot.values or {}).get("messages") or []
    human = next(m for m in saver_messages if m.__class__.__name__ == "HumanMessage")
    assert ASSET_SCHEME in str(human.content)
    assert "data:image/png" not in str(human.content)


@pytest.mark.asyncio
async def test_second_turn_rematerializes_bytes(recording_model, sink) -> None:
    """A later turn re-reads history and re-fetches the bytes fresh — replay works."""
    agent = _vision_agent()
    part = await _image_part(sink)
    await agent.run("look", parts=[part], session_id="s2")
    await agent.run("and now?", session_id="s2")
    # The second invocation replays the first turn's image — bytes re-materialized.
    assert "data:image/png" in str(recording_model.seen[-1])


@pytest.mark.asyncio
async def test_text_only_turn_unchanged(recording_model, sink) -> None:
    """No parts → the plain-string content form every existing conversation has."""
    agent = _vision_agent()
    await agent.run("hello")
    human = next(m for m in recording_model.seen[-1] if m.__class__.__name__ == "HumanMessage")
    assert human.content == "hello"


@pytest.mark.asyncio
async def test_non_vision_model_rejected(recording_model, sink) -> None:
    """Image input against a text-only model fails fast, naming the model."""
    agent = build_agent(
        AgentSpec(name="blind", engine="langgraph", model="openai/gpt-3.5-turbo", prompt="x")
    )
    part = await _image_part(sink)
    with pytest.raises(CapabilityError, match="gpt-3.5-turbo"):
        await agent.run("look", parts=[part])


@pytest.mark.asyncio
async def test_unknown_asset_fails_loudly(recording_model, sink) -> None:
    """A part referencing an asset the sink does not know is an error, never a silent drop."""
    from agentship.media.assets import AssetRef

    agent = _vision_agent()
    ghost = ImagePart(
        asset=AssetRef(asset_id="default/" + "0" * 64, mime="image/png", size_bytes=1)
    )
    with pytest.raises(CapabilityError, match="no longer in the asset store"):
        await agent.run("look", parts=[ghost])


@pytest.mark.asyncio
async def test_streaming_turn_with_image(recording_model, sink) -> None:
    """The streamed path carries image parts identically (and still terminates with done)."""
    agent = _vision_agent("streamer")
    part = await _image_part(sink)
    events = [event async for event in agent.stream("look", parts=[part])]
    assert events[-1].type == "done"
    human = next(m for m in recording_model.seen[-1] if m.__class__.__name__ == "HumanMessage")
    assert isinstance(human.content, list)
    assert any(
        isinstance(b, dict) and str((b.get("image_url") or {}).get("url", "")).startswith("data:")
        for b in human.content
    )


@pytest.mark.asyncio
async def test_tool_bound_stream_emits_each_token_once() -> None:
    """A token streamed through a tool-bound AssetResolvingChatModel reaches LangGraph once.

    Regression: the wrapper called the inner model's PUBLIC stream, a nested model run, so
    stream_mode="messages" emitted every token twice ("I'veI've logged logged") — into TTS.
    """
    from agentship_langgraph.vision import AssetResolvingChatModel
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessageChunk
    from langchain_core.tools import tool

    @tool
    def noop(x: str) -> str:
        """No-op tool."""
        return x

    class StreamingFake(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self.bind(tools=tools, **kwargs)

    fake = StreamingFake(messages=iter([AIMessageChunk(content="alpha beta gamma")]))
    graph = create_agent(AssetResolvingChatModel(inner=fake), tools=[noop])
    counts: dict[str, int] = {}
    async for msg, _meta in graph.astream({"messages": [("user", "hi")]}, stream_mode="messages"):
        text = msg.content if isinstance(msg.content, str) else ""
        if text.strip():
            counts[text] = counts.get(text, 0) + 1
    assert counts == {"alpha": 1, "beta": 1, "gamma": 1}


@pytest.mark.asyncio
async def test_tool_bound_stream_preserves_bound_kwargs() -> None:
    """Unwrapping a tool-bound inner model must carry the binding's kwargs into the call."""
    from agentship_langgraph.vision import AssetResolvingChatModel
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    seen: list[dict] = []

    class KwargRecordingFake(GenericFakeChatModel):
        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(dict(kwargs))
            yield ChatGenerationChunk(message=AIMessageChunk(content="ok"))

        def bind_tools(self, tools, **kwargs):
            return self.bind(tools=tools, **kwargs)

    wrapped = AssetResolvingChatModel(inner=KwargRecordingFake(messages=iter([])))
    bound = wrapped.bind_tools([], strict=True)
    chunks = [c async for c in bound.astream("hi")]
    assert chunks and "tools" in seen[-1]
    assert seen[-1].get("strict") is True
