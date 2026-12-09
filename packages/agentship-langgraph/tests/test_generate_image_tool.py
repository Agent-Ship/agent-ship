"""``generate_image`` through a real LangGraph turn: the tool runs, the bytes stay out of the loop.

The model is scripted (no key) and the image model is ``fake/``, but the spec, tool resolution,
LangChain wrapping, idempotency guard and tracing are the production path.
"""

from __future__ import annotations

import base64
import json

import agentship_langgraph.models as models_module
import pytest
from agentship.media import GeneratedImage, StoredImage, set_default_image_sink
from agentship.observability import RecordingObserver, semconv
from agentship.runtime import RunnableAgent
from agentship.spec import AgentSpec
from agentship_langgraph.engine import LangGraphEngine
from langchain_core.messages import AIMessage, ToolMessage
from test_tool_execution import ScriptedModel


class _Sink:
    def __init__(self) -> None:
        self.images: list[GeneratedImage] = []
        self.runs: list = []

    async def store(self, image: GeneratedImage, run) -> StoredImage:
        self.images.append(image)
        self.runs.append(run)
        return StoredImage(asset_id="asset-1", uri="mem://asset-1", mime=image.mime, width=64)


@pytest.fixture
def sink():
    sink = _Sink()
    set_default_image_sink(sink)
    yield sink
    set_default_image_sink(None)


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


async def test_generate_image_in_a_turn_returns_a_reference(monkeypatch, sink) -> None:
    monkeypatch.setenv("AGENTSHIP_IMAGE_MODEL", "fake/image")
    spec = AgentSpec(
        name="illustrator",
        engine="langgraph",
        template="single",
        model="x",
        tools=["generate_image"],
    )
    call = AIMessage(
        content="",
        tool_calls=[{"name": "generate_image", "args": {"prompt": "a squat"}, "id": "g1"}],
    )
    model = ScriptedModel(script=[call, AIMessage(content="Here is your squat.")])
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: model)

    engine = LangGraphEngine()
    observer = RecordingObserver()
    result = await RunnableAgent(spec, engine, engine.build(spec), observer=observer).run(
        "draw a squat", session_id="img-1"
    )

    assert "squat" in str(result)
    [image] = sink.images
    assert sink.runs[0].session_id == "img-1"

    [tool_message] = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    payload = json.loads(tool_message.content)
    assert payload["images"][0]["asset_id"] == "asset-1"
    assert base64.b64encode(image.data).decode()[:40] not in tool_message.content

    spans = list(_walk(observer.roots[0]))
    assert [s.name for s in spans].count("tool.generate_image") == 1
    # Node and tool spans are opened by the LangChain callback and never become the current span,
    # so a span the tool body opens lands in the same trace directly under the agent span.
    [image_span] = [s for s in spans if s.name == semconv.SPAN_IMAGE_GENERATE]
    assert image_span.attrs[semconv.GEN_AI_REQUEST_MODEL] == "fake/image"
    assert image_span.attrs[semconv.AS_IMAGE_ASSET_IDS] == ["asset-1"]
