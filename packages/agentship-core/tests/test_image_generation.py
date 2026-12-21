"""Image generation: the model port, the registry, sinks, the traced helper, and the tool."""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from agentship.context import Caller, RunContext, current_run
from agentship.errors import SpecError
from agentship.media import (
    IMAGE_MODELS,
    FakeImageModel,
    FileImageSink,
    GeneratedImage,
    HttpUploadSink,
    ImageModel,
    ImageSinkError,
    StoredImage,
    generate_images,
    get_default_image_sink,
    resolve_image_model,
    set_default_image_sink,
)
from agentship.media.image import parse_size, sniff_image, solid_png
from agentship.observability import RecordingObserver, SpanKind, current_observer
from agentship.observability import semconv as sc
from agentship.tools import TOOLS, resolve_tool
from agentship.tools.builtins.generate_image import make_generate_image_tool


class MemorySink:
    """Keeps every image and the run context it was stored under."""

    def __init__(self) -> None:
        self.stored: list[tuple[GeneratedImage, RunContext | None]] = []

    async def store(self, image: GeneratedImage, run: RunContext | None) -> StoredImage:
        self.stored.append((image, run))
        return StoredImage(
            asset_id=f"asset-{len(self.stored)}",
            uri=f"mem://{len(self.stored)}",
            mime=image.mime,
            width=image.width,
            height=image.height,
        )


class RevisingModel(ImageModel):
    """Returns one image whose prompt the 'provider' rewrote, at a known cost."""

    model_id = "test/revising"

    async def generate(
        self, prompt, *, size=None, n=1, negative_prompt=None, style=None, seed=None
    ):
        return [
            GeneratedImage(
                data=solid_png(4, 4, (1, 2, 3)),
                mime="image/png",
                model=self.model_id,
                prompt=prompt,
                width=4,
                height=4,
                revised_prompt="a clearer prompt",
                cost_usd=0.04,
            )
        ]


class FailingModel(ImageModel):
    model_id = "test/failing"

    async def generate(self, prompt, **_):
        raise RuntimeError("provider down")


@pytest.fixture(autouse=True)
def _reset_default_sink():
    yield
    set_default_image_sink(None)


# --- value helpers -----------------------------------------------------------------------------


def test_solid_png_round_trips_through_sniff() -> None:
    assert sniff_image(solid_png(7, 3, (0, 0, 0))) == ("image/png", 7, 3)


def test_sniff_reads_jpeg_dimensions() -> None:
    sof = (
        b"\xff\xc0\x00\x11\x08"
        + (48).to_bytes(2, "big")
        + (32).to_bytes(2, "big")
        + b"\x03"
        + b"\x00" * 9
    )
    assert sniff_image(b"\xff\xd8" + sof) == ("image/jpeg", 32, 48)


def test_sniff_unknown_bytes() -> None:
    assert sniff_image(b"not an image") == (None, None, None)


def test_parse_size() -> None:
    assert parse_size("1536x1024") == (1536, 1024)
    assert parse_size("auto") == (None, None)
    assert parse_size(None) == (None, None)


# --- registry ----------------------------------------------------------------------------------


def test_fake_provider_is_registered_and_resolves() -> None:
    assert "fake" in IMAGE_MODELS
    model = resolve_image_model("fake/anything")
    assert isinstance(model, FakeImageModel) and model.model_id == "fake/anything"
    assert model.provider == "fake"


def test_unregistered_provider_falls_back_to_litellm() -> None:
    from agentship.media.litellm_image import LiteLLMImageModel

    model = resolve_image_model("openai/gpt-image-1")
    assert isinstance(model, LiteLLMImageModel) and model.provider == "openai"


def test_instance_passes_through_and_bare_name_is_rejected() -> None:
    model = FakeImageModel()
    assert resolve_image_model(model) is model
    with pytest.raises(SpecError, match="provider prefix"):
        resolve_image_model("gpt-image-1")


def test_registering_a_provider_wins_over_litellm() -> None:
    IMAGE_MODELS.register("acme", lambda ref: FakeImageModel(ref))
    try:
        assert isinstance(resolve_image_model("acme/v1"), FakeImageModel)
    finally:
        IMAGE_MODELS._providers.pop("acme", None)


# --- fake model --------------------------------------------------------------------------------


async def test_fake_model_is_deterministic_and_sized() -> None:
    model = FakeImageModel()
    first = await model.generate("squat", size="32x16", n=2, seed=1)
    again = await model.generate("squat", size="32x16", n=2, seed=1)
    assert [i.data for i in first] == [i.data for i in again]
    assert first[0].data != first[1].data
    assert (first[0].width, first[0].height) == (32, 16)
    assert sniff_image(first[0].data) == ("image/png", 32, 16)


# --- sinks -------------------------------------------------------------------------------------


async def test_file_sink_writes_content_addressed_file(tmp_path) -> None:
    [image] = await FakeImageModel().generate("lunge", size="8x8")
    stored = await FileImageSink(tmp_path / "media").store(image, None)
    path = tmp_path / "media" / f"{stored.asset_id}.png"
    assert path.read_bytes() == image.data
    assert stored.uri == path.resolve().as_uri()
    assert (stored.mime, stored.width, stored.height) == ("image/png", 8, 8)


def test_default_sink_is_files_under_env_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTSHIP_MEDIA_DIR", str(tmp_path))
    sink = get_default_image_sink()
    assert isinstance(sink, FileImageSink) and sink.directory == tmp_path
    custom = MemorySink()
    set_default_image_sink(custom)
    assert get_default_image_sink() is custom


class _UploadHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []
    reply: bytes = b'{"asset_id": "a-1", "url": "https://cdn/a-1.png"}'

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        body = self.rfile.read(int(self.headers["Content-Length"]))
        headers = {k.lower(): v for k, v in self.headers.items()}
        type(self).requests.append({"headers": headers, "body": body, "path": self.path})
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(type(self).reply)

    def log_message(self, *_) -> None:
        pass


@pytest.fixture
def upload_server():
    _UploadHandler.requests = []
    _UploadHandler.reply = b'{"asset_id": "a-1", "url": "https://cdn/a-1.png"}'
    server = HTTPServer(("127.0.0.1", 0), _UploadHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", _UploadHandler
    server.shutdown()


async def test_http_sink_posts_bytes_with_headers(upload_server) -> None:
    url, handler = upload_server
    [image] = await FakeImageModel().generate("plank", size="4x4")
    sink = HttpUploadSink(f"{url}/internal/media", headers={"X-AI-Service-Key": "k"})
    stored = await sink.store(image, None)
    [request] = handler.requests
    assert request["path"] == "/internal/media"
    assert request["body"] == image.data
    assert request["headers"]["content-type"] == "image/png"
    assert request["headers"]["x-ai-service-key"] == "k"
    assert stored.asset_id == "a-1" and stored.uri == "https://cdn/a-1.png"


async def test_http_sink_rejects_reply_without_id(upload_server) -> None:
    url, handler = upload_server
    handler.reply = b'{"ok": true}'
    [image] = await FakeImageModel().generate("plank")
    with pytest.raises(ImageSinkError, match="no asset_id"):
        await HttpUploadSink(url).store(image, None)


async def test_http_sink_wraps_connection_errors() -> None:
    [image] = await FakeImageModel().generate("plank")
    with pytest.raises(ImageSinkError, match="failed"):
        await HttpUploadSink("http://127.0.0.1:9/nowhere", timeout=2).store(image, None)


# --- generate_images: tracing and run context ----------------------------------------------------


def _image_span(observer: RecordingObserver):
    [span] = [s for s in observer.trace_view().spans() if s.name == sc.SPAN_IMAGE_GENERATE]
    return span


async def test_generate_images_traces_without_content_by_default() -> None:
    observer = RecordingObserver()
    token = current_observer.set(observer)
    try:
        stored = await generate_images(
            "a secret prompt", model=RevisingModel(), sink=MemorySink(), size="4x4"
        )
    finally:
        current_observer.reset(token)
    span = _image_span(observer)
    assert span.kind == SpanKind.LLM
    assert span.attrs[sc.GEN_AI_REQUEST_MODEL] == "test/revising"
    assert span.attrs[sc.GEN_AI_SYSTEM] == "test"
    assert span.attrs[sc.AS_IMAGE_SIZE] == "4x4"
    assert span.attrs[sc.AS_IMAGE_COUNT] == 1
    assert span.attrs[sc.AS_COST_USD] == pytest.approx(0.04)
    assert span.attrs[sc.AS_LATENCY_MS] >= 0
    assert span.attrs[sc.AS_IMAGE_ASSET_IDS] == ["asset-1"]
    assert "a secret prompt" not in json.dumps(span.attrs, default=str)
    assert stored[0].revised_prompt == "a clearer prompt"


async def test_generate_images_records_prompt_only_with_capture_content() -> None:
    observer = RecordingObserver(capture_content=True)
    token = current_observer.set(observer)
    try:
        await generate_images("a visible prompt", model="fake/x", sink=MemorySink())
    finally:
        current_observer.reset(token)
    span = _image_span(observer)
    assert span.attrs[sc.OI_INPUT_VALUE] == "a visible prompt"
    image_b64 = base64.b64encode(solid_png(64, 64, (0, 0, 0))).decode()[:40]
    assert image_b64 not in json.dumps(span.attrs, default=str)


async def test_generate_images_hands_the_run_context_to_the_sink() -> None:
    sink = MemorySink()
    run = RunContext(
        caller=Caller(user_id="u-1", tenant_id="t-1"),
        session_id="s-1",
        run_id="r-1",
        agent_name="a",
    )
    token = current_run.set(run)
    try:
        await generate_images("x", model="fake/x", sink=sink)
    finally:
        current_run.reset(token)
    [(_, seen)] = sink.stored
    assert seen is run and seen.user_id == "u-1"


async def test_generate_images_marks_span_error_on_provider_failure() -> None:
    observer = RecordingObserver()
    token = current_observer.set(observer)
    try:
        with pytest.raises(RuntimeError):
            await generate_images("x", model=FailingModel(), sink=MemorySink())
    finally:
        current_observer.reset(token)
    assert _image_span(observer).status == "error"


# --- the tool ----------------------------------------------------------------------------------


def test_generate_image_is_a_registered_builtin() -> None:
    tool = resolve_tool("generate_image")
    assert tool is TOOLS.get("generate_image")
    assert tool.side_effecting is True
    assert set(tool.args_schema.model_fields) == {
        "prompt",
        "size",
        "n",
        "negative_prompt",
        "style",
        "seed",
    }


async def test_tool_returns_references_never_bytes() -> None:
    sink = MemorySink()
    tool = make_generate_image_tool(model="fake/x", sink=sink, default_size="16x16")
    payload = json.loads(await tool.run(prompt=" a push-up ", n=2))
    assert payload["model"] == "fake/x" and payload["prompt"] == "a push-up"
    assert [i["asset_id"] for i in payload["images"]] == ["asset-1", "asset-2"]
    assert payload["images"][0] == {
        "asset_id": "asset-1",
        "uri": "mem://1",
        "mime": "image/png",
        "width": 16,
        "height": 16,
        "revised_prompt": None,
    }
    raw = await tool.run(prompt="a push-up")
    assert len(raw) < 1000
    assert base64.b64encode(sink.stored[0][0].data).decode()[:40] not in raw


async def test_builtin_reads_model_from_env_and_uses_default_sink(monkeypatch) -> None:
    monkeypatch.setenv("AGENTSHIP_IMAGE_MODEL", "fake/env")
    sink = MemorySink()
    set_default_image_sink(sink)
    payload = json.loads(await resolve_tool("generate_image").run(prompt="a bridge pose"))
    assert payload["model"] == "fake/env" and len(sink.stored) == 1


async def test_tool_caps_n_and_rejects_empty_prompt() -> None:
    tool = make_generate_image_tool(model="fake/x", sink=MemorySink(), max_images=2)
    with pytest.raises(ValueError):
        await tool.run(prompt="x", n=3)
    assert json.loads(await tool.run(prompt="   ")) == {"error": "no image prompt provided"}


async def test_tool_reports_provider_and_sink_failures_as_errors() -> None:
    failing = make_generate_image_tool(model=FailingModel(), sink=MemorySink())
    assert "provider down" in json.loads(await failing.run(prompt="x"))["error"]

    class BrokenSink:
        async def store(self, image, run):
            raise ImageSinkError("disk full")

    broken = make_generate_image_tool(model="fake/x", sink=BrokenSink())
    assert json.loads(await broken.run(prompt="x")) == {"error": "disk full"}
    bad_model = make_generate_image_tool(model="no-provider", sink=MemorySink())
    assert "provider prefix" in json.loads(await bad_model.run(prompt="x"))["error"]


# --- LiteLLM provider mapping (no network) --------------------------------------------------------


async def test_litellm_model_maps_request_and_decodes_response(monkeypatch) -> None:
    import litellm
    from agentship.media.litellm_image import LiteLLMImageModel

    png = solid_png(24, 12, (9, 9, 9))
    seen: dict = {}

    async def fake_aimage_generation(**kwargs):
        seen.update(kwargs)
        response = SimpleNamespace(
            data=[
                SimpleNamespace(
                    b64_json=base64.b64encode(png).decode(), url=None, revised_prompt="r"
                )
            ],
            output_format="png",
            _hidden_params={"response_cost": 0.08},
        )
        return response

    monkeypatch.setattr(litellm, "aimage_generation", fake_aimage_generation)
    model = LiteLLMImageModel("openai/gpt-image-1", quality="low")
    [image] = await model.generate("deadlift", size="1024x1024", negative_prompt="text", seed=7)
    assert seen["model"] == "openai/gpt-image-1"
    assert seen["prompt"] == "deadlift\n\nAvoid: text"
    assert seen["size"] == "1024x1024" and seen["quality"] == "low"
    assert "seed" not in seen  # the OpenAI images endpoint rejects it
    assert seen["drop_params"] is True and "style" not in seen
    assert image.data == png and image.mime == "image/png"
    assert (image.width, image.height) == (24, 12)
    assert image.prompt == "deadlift" and image.revised_prompt == "r"
    assert image.cost_usd == pytest.approx(0.08)

    await LiteLLMImageModel("vertex_ai/imagen-4").generate("deadlift", seed=7)
    assert seen["seed"] == 7
