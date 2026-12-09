"""Image generation: the vendor-free ``ImageModel`` port, its value types, and the model registry.

An :class:`ImageModel` turns a prompt into :class:`GeneratedImage` values (raw bytes plus what is
known about them). The bytes are never meant for the model's context: an :class:`ImageSink`
(:mod:`agentship.media.sinks`) stores them and hands back a small :class:`StoredImage` reference,
which is all a tool returns to the agent.

Models are selected by the same ``provider/model`` string an agent's ``model:`` uses. The
:data:`IMAGE_MODELS` registry maps a provider prefix to a factory; anything without a registered
prefix goes to LiteLLM (:mod:`agentship.media.litellm_image`), which already speaks OpenAI, Azure,
Vertex/Gemini, Bedrock, and more. ``fake/<anything>`` is a deterministic offline model for tests.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from ..errors import SpecError
from ..registry import Registry

#: The model ``generate_image`` uses when neither the tool nor ``AGENTSHIP_IMAGE_MODEL`` names one.
DEFAULT_IMAGE_MODEL = "openai/gpt-image-1"


@dataclass(frozen=True)
class GeneratedImage:
    """One image an :class:`ImageModel` produced: the bytes and what is known about them.

    ``width``/``height`` are ``None`` when neither the provider nor the bytes say. ``cost_usd`` is
    this image's share of the call's cost, ``None`` when the provider reported no price.
    """

    data: bytes
    mime: str
    model: str
    prompt: str
    width: int | None = None
    height: int | None = None
    revised_prompt: str | None = None
    cost_usd: float | None = None


class StoredImage(BaseModel):
    """Where a sink put an image: the reference a tool returns instead of the bytes."""

    asset_id: str
    uri: str | None = None
    mime: str
    width: int | None = None
    height: int | None = None
    #: The prompt the provider actually used, when it rewrote ours (filled in from the image).
    revised_prompt: str | None = None


class ImageModel(ABC):
    """The image-generation port. A provider implements :meth:`generate`; nothing else."""

    #: The ``provider/model`` string this instance serves, e.g. ``openai/gpt-image-1``.
    model_id: str

    @property
    def provider(self) -> str:
        """The provider prefix of :attr:`model_id` (``openai`` for ``openai/gpt-image-1``)."""
        return self.model_id.split("/", 1)[0] if "/" in self.model_id else self.model_id

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        size: str | None = None,
        n: int = 1,
        negative_prompt: str | None = None,
        style: str | None = None,
        seed: int | None = None,
    ) -> list[GeneratedImage]:
        """Generate ``n`` images for ``prompt``.

        ``size`` is ``"<width>x<height>"`` (``None`` lets the provider choose). ``style``, ``seed``
        and ``negative_prompt`` are hints: a provider that cannot honour one ignores it rather
        than failing the call.
        """


#: Provider prefix -> factory taking the full model string. Third parties register under the
#: ``agentship.image_models`` entry-point group.
IMAGE_MODELS: Registry[Callable[[str], ImageModel]] = Registry(
    "agentship.image_models", label="image model"
)


def resolve_image_model(ref: str | ImageModel) -> ImageModel:
    """Turn a ``provider/model`` string (or an instance) into an :class:`ImageModel`.

    A registered provider prefix wins; any other prefix is served by LiteLLM, imported only now so
    the kernel stays vendor-free. A bare name with no provider is a :class:`SpecError`.
    """
    if isinstance(ref, ImageModel):
        return ref
    if "/" not in ref:
        raise SpecError(
            f"image model {ref!r} needs a provider prefix, e.g. {DEFAULT_IMAGE_MODEL!r}"
        )
    factory = IMAGE_MODELS.get(ref.split("/", 1)[0])
    if factory is not None:
        return factory(ref)
    from .litellm_image import LiteLLMImageModel

    return LiteLLMImageModel(ref)


def parse_size(size: str | None) -> tuple[int | None, int | None]:
    """``"1024x768"`` -> ``(1024, 768)``; anything else (``auto``, ``None``) -> ``(None, None)``."""
    if not size or "x" not in size:
        return None, None
    width, _, height = size.lower().partition("x")
    try:
        return int(width), int(height)
    except ValueError:
        return None, None


def sniff_image(data: bytes) -> tuple[str | None, int | None, int | None]:
    """Read ``(mime, width, height)`` from the header of a PNG, JPEG or WebP; unknowns are None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return "image/png", width, height
    if data.startswith(b"\xff\xd8"):
        return ("image/jpeg", *_jpeg_size(data))
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", None, None
    return None, None, None


def _jpeg_size(data: bytes) -> tuple[int | None, int | None]:
    """Walk JPEG segments to the first start-of-frame marker and read its dimensions."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            return None, None
        marker = data[i + 1]
        length = struct.unpack(">H", data[i + 2 : i + 4])[0]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return width, height
        i += 2 + length
    return None, None


def solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Encode a ``width`` x ``height`` single-colour PNG with only the standard library."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    row = b"\x00" + bytes(rgb) * width
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


class FakeImageModel(ImageModel):
    """A deterministic offline model: a solid-colour PNG whose colour is a hash of the request.

    Selected as ``fake/<anything>``. The same prompt, seed and index always give the same bytes,
    so tests and offline demos can assert on output without a key or the network.
    """

    def __init__(self, model_id: str = "fake/image") -> None:
        """Serve ``model_id`` (any ``fake/...`` string)."""
        self.model_id = model_id
        #: Every call's keyword arguments, newest last — for tests asserting what was requested.
        self.calls: list[dict] = []

    async def generate(
        self,
        prompt: str,
        *,
        size: str | None = None,
        n: int = 1,
        negative_prompt: str | None = None,
        style: str | None = None,
        seed: int | None = None,
    ) -> list[GeneratedImage]:
        """Return ``n`` solid-colour PNGs of ``size`` (64x64 when unset)."""
        self.calls.append(
            {
                "prompt": prompt,
                "size": size,
                "n": n,
                "negative_prompt": negative_prompt,
                "style": style,
                "seed": seed,
            }
        )
        width, height = parse_size(size)
        width, height = width or 64, height or 64
        images = []
        for index in range(n):
            digest = hashlib.sha256(f"{prompt}|{seed}|{index}".encode()).digest()
            images.append(
                GeneratedImage(
                    data=solid_png(width, height, (digest[0], digest[1], digest[2])),
                    mime="image/png",
                    model=self.model_id,
                    prompt=prompt,
                    width=width,
                    height=height,
                    cost_usd=0.0,
                )
            )
        return images


IMAGE_MODELS.register("fake", FakeImageModel)
