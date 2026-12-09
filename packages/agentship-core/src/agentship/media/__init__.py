"""Media generation: image models behind one port, sinks for the bytes, and a traced helper.

Public surface: :class:`ImageModel` (the provider port) with :data:`IMAGE_MODELS` and
:func:`resolve_image_model`; the :class:`GeneratedImage` / :class:`StoredImage` value types; the
:class:`ImageSink` protocol with :class:`FileImageSink` and :class:`HttpUploadSink`; and
:func:`generate_images`, which the ``generate_image`` tool runs. Nothing here imports a vendor;
the LiteLLM provider is loaded only when a model string needs it.
"""

from __future__ import annotations

from .generate import generate_images
from .image import (
    DEFAULT_IMAGE_MODEL,
    IMAGE_MODELS,
    FakeImageModel,
    GeneratedImage,
    ImageModel,
    StoredImage,
    resolve_image_model,
)
from .sinks import (
    FileImageSink,
    HttpUploadSink,
    ImageSink,
    ImageSinkError,
    get_default_image_sink,
    set_default_image_sink,
)

__all__ = [
    "DEFAULT_IMAGE_MODEL",
    "IMAGE_MODELS",
    "FakeImageModel",
    "FileImageSink",
    "GeneratedImage",
    "HttpUploadSink",
    "ImageModel",
    "ImageSink",
    "ImageSinkError",
    "StoredImage",
    "generate_images",
    "get_default_image_sink",
    "resolve_image_model",
    "set_default_image_sink",
]
