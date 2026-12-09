"""Media generation: image models behind one port, and sinks for the bytes.

Public surface: :class:`ImageModel` (the provider port) with :data:`IMAGE_MODELS` and
:func:`resolve_image_model`; the :class:`GeneratedImage` / :class:`StoredImage` value types; and
the :class:`ImageSink` protocol with :class:`FileImageSink` and :class:`HttpUploadSink`. Nothing
here imports a vendor.
"""

from __future__ import annotations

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
    "get_default_image_sink",
    "resolve_image_model",
    "set_default_image_sink",
]
