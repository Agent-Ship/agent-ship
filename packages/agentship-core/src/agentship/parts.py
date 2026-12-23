"""Typed content parts: what a turn carries beyond plain text.

The run contract is still ``text: str`` — unchanged for every agent that exists. ``parts``
is an optional, keyword-only extension for turns that carry more than text: today an
:class:`ImagePart` referencing an uploaded asset; audio/pdf/file are reserved shapes for
later phases. An image part carries an :class:`~agentship.media.assets.AssetRef`, never
bytes — the sink owns the bytes and only the model-call boundary materializes them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from .media.assets import AssetRef


class TextPart(BaseModel):
    """A text fragment of a turn's input."""

    type: Literal["text"] = "text"
    text: str


class ImagePart(BaseModel):
    """An image input, by reference. The asset's bytes live in the deployment's sink."""

    type: Literal["image"] = "image"
    asset: AssetRef


#: The parts a turn may carry. New shapes (audio, pdf, file) join this union when their
#: phase lands — a union, not a grab-bag dict, so a part is always a known type.
ContentPart = TextPart | ImagePart


def image_parts(parts: list[ContentPart] | None) -> list[ImagePart]:
    """The image parts of a turn's input (empty when the turn is text-only)."""
    return [p for p in (parts or []) if isinstance(p, ImagePart)]
