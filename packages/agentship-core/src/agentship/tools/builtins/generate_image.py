"""The ``generate_image`` built-in tool — prompt in, a small JSON reference out.

The image bytes go to an :class:`~agentship.media.ImageSink`, never into the model's context or
the transcript. The tool returns ``{model, prompt, images: [{asset_id, uri, mime, width, height,
revised_prompt}]}``, or ``{"error": ...}`` when generation or storage fails.

The registered ``generate_image`` uses ``AGENTSHIP_IMAGE_MODEL`` (default ``openai/gpt-image-1``)
and the process default sink, both read at call time. :func:`make_generate_image_tool` builds a
variant with its own model, sink, name, or limits, which a spec lists as ``module:attr``.
"""

from __future__ import annotations

import json
import os

from pydantic import BaseModel, Field

from ...errors import SpecError
from ...media import DEFAULT_IMAGE_MODEL, ImageModel, ImageSink, ImageSinkError, generate_images
from ..tool import Tool

_DESCRIPTION = (
    "Generate an image from a text description. Returns a reference to the stored image "
    "(asset_id, uri, size), not the image itself. Use it only when the user needs a picture."
)


def make_generate_image_tool(
    *,
    model: str | ImageModel | None = None,
    sink: ImageSink | None = None,
    name: str = "generate_image",
    description: str = _DESCRIPTION,
    default_size: str | None = None,
    max_images: int = 4,
) -> Tool:
    """Build an image-generation :class:`Tool`.

    ``model`` is a ``provider/model`` string or an :class:`ImageModel`; ``None`` reads
    ``AGENTSHIP_IMAGE_MODEL`` on each call. ``sink`` ``None`` uses the process default sink.
    ``default_size`` applies when the model omits ``size``; ``max_images`` caps ``n``.
    """

    class GenerateImageArgs(BaseModel):
        """Arguments the model fills in for one image request."""

        prompt: str = Field(description="What the image should show, in detail")
        size: str | None = Field(
            default=None, description="Image size as WIDTHxHEIGHT, e.g. 1024x1024"
        )
        n: int = Field(default=1, ge=1, le=max_images, description="How many images")
        negative_prompt: str | None = Field(default=None, description="What to leave out")
        style: str | None = Field(default=None, description="Style hint, e.g. 'illustration'")
        seed: int | None = Field(default=None, description="Seed, for providers that use one")

    async def run(
        prompt: str,
        size: str | None = None,
        n: int = 1,
        negative_prompt: str | None = None,
        style: str | None = None,
        seed: int | None = None,
    ) -> str:
        prompt = prompt.strip()
        if not prompt:
            return json.dumps({"error": "no image prompt provided"})
        chosen = model or os.environ.get("AGENTSHIP_IMAGE_MODEL") or DEFAULT_IMAGE_MODEL
        try:
            stored = await generate_images(
                prompt,
                model=chosen,
                sink=sink,
                size=size or default_size,
                n=n,
                negative_prompt=negative_prompt,
                style=style,
                seed=seed,
            )
        except (SpecError, ImageSinkError) as exc:
            return json.dumps({"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - a provider failure is a tool result, not a crash
            return json.dumps({"error": f"image generation failed: {type(exc).__name__}: {exc}"})
        model_id = chosen.model_id if isinstance(chosen, ImageModel) else chosen
        return json.dumps(
            {
                "model": model_id,
                "prompt": prompt,
                "images": [item.model_dump() for item in stored],
            }
        )

    return Tool(name, description, run, args_schema=GenerateImageArgs, side_effecting=True)


#: The registered built-in: env-selected model, process default sink.
generate_image = make_generate_image_tool()
