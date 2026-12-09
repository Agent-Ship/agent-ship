"""Media generation: image models behind one port.

Public surface: :class:`ImageModel` (the provider port) with :data:`IMAGE_MODELS` and
:func:`resolve_image_model`, and the :class:`GeneratedImage` / :class:`StoredImage` value types.
Nothing here imports a vendor.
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

__all__ = [
    "DEFAULT_IMAGE_MODEL",
    "IMAGE_MODELS",
    "FakeImageModel",
    "GeneratedImage",
    "ImageModel",
    "StoredImage",
    "resolve_image_model",
]
