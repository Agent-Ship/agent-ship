"""Image generation: the model port, the registry, and sinks."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from agentship.context import RunContext
from agentship.errors import SpecError
from agentship.media import (
    IMAGE_MODELS,
    FakeImageModel,
    FileImageSink,
    GeneratedImage,
    HttpUploadSink,
    ImageSinkError,
    StoredImage,
    get_default_image_sink,
    resolve_image_model,
    set_default_image_sink,
)
from agentship.media.image import parse_size, sniff_image, solid_png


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


def test_unregistered_provider_is_a_spec_error() -> None:
    with pytest.raises(SpecError, match="no image model provider registered for 'acme'"):
        resolve_image_model("acme/v1")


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
