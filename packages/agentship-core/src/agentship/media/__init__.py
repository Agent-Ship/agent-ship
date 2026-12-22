"""Media generation: image models behind one port.

Public surface: :class:`ImageModel` (the provider port) with :data:`IMAGE_MODELS` and
:func:`resolve_image_model`, and the :class:`GeneratedImage` / :class:`StoredImage` value types.
Nothing here imports a vendor.
"""

from __future__ import annotations

from .assets import (
    ALLOWED_IMAGE_MIMES,
    ASSET_SCHEME,
    AssetRef,
    AssetSink,
    LocalAssetSink,
    MemoryAssetSink,
    configure_asset_sink,
    get_asset_sink,
)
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
    "ASSET_SCHEME",
    "ALLOWED_IMAGE_MIMES",
    "AssetRef",
    "AssetSink",
    "LocalAssetSink",
    "MemoryAssetSink",
    "configure_asset_sink",
    "get_asset_sink",
    "DEFAULT_IMAGE_MODEL",
    "IMAGE_MODELS",
    "FakeImageModel",
    "GeneratedImage",
    "ImageModel",
    "StoredImage",
    "resolve_image_model",
]
