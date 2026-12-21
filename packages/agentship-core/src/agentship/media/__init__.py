"""Image generation: the ``ImageModel`` port, sinks that store the bytes, and ``generate_images``.

No vendor is imported here; LiteLLM loads only when a model string needs it.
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
