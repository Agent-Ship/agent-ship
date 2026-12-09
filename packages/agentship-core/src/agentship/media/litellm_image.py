"""The default :class:`~agentship.media.image.ImageModel`: LiteLLM's ``aimage_generation``.

LiteLLM routes one ``provider/model`` string to OpenAI, Azure, Vertex/Gemini, Bedrock and others,
the same way it serves an agent's chat ``model:``. We wrap it rather than call each provider's SDK
(ADR 0008). ``litellm`` is imported on first use and ships in the ``agentship-core[images]`` extra,
so the kernel stays vendor-free.
"""

from __future__ import annotations

import asyncio
import base64
import urllib.request
from typing import Any

from ..errors import SpecError
from .image import GeneratedImage, ImageModel, parse_size, sniff_image

#: Providers whose image API rejects an unknown ``seed`` field. LiteLLM's ``drop_params`` drops
#: unsupported *OpenAI* params such as ``style``, but passes ``seed`` through as provider-specific,
#: which the OpenAI endpoint answers with a 400. We drop it for them instead.
_NO_SEED = frozenset({"openai", "azure"})

_FORMAT_MIME = {"png": "image/png", "jpeg": "image/jpeg", "jpg": "image/jpeg", "webp": "image/webp"}


class LiteLLMImageModel(ImageModel):
    """Generate images through LiteLLM for any provider it supports."""

    def __init__(self, model_id: str, **params: Any) -> None:
        """Serve ``model_id``; ``params`` (e.g. ``quality="high"``) are passed to every call."""
        self.model_id = model_id
        self.params = params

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
        """Call ``litellm.aimage_generation`` and decode each returned image to bytes.

        A negative prompt is folded into the prompt text, because most providers (OpenAI
        included) have no separate field for it. ``style`` is sent when set and ``drop_params``
        lets LiteLLM drop it where unsupported; ``seed`` is not sent to OpenAI or Azure.
        """
        try:
            import litellm
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise SpecError(
                "image generation needs LiteLLM: pip install 'agentship-core[images]'"
            ) from exc

        text = f"{prompt}\n\nAvoid: {negative_prompt}" if negative_prompt else prompt
        kwargs: dict[str, Any] = {"model": self.model_id, "prompt": text, "n": n, **self.params}
        if size:
            kwargs["size"] = size
        if style:
            kwargs["style"] = style
        if seed is not None and self.provider not in _NO_SEED:
            kwargs["seed"] = seed
        response = await litellm.aimage_generation(drop_params=True, **kwargs)

        items = list(getattr(response, "data", None) or [])
        cost = _response_cost(litellm, response)
        share = cost / len(items) if cost is not None and items else None
        declared_mime = _FORMAT_MIME.get(str(getattr(response, "output_format", "") or "").lower())
        size_w, size_h = parse_size(size)

        images = []
        for item in items:
            data = await _image_bytes(item)
            mime, width, height = sniff_image(data)
            images.append(
                GeneratedImage(
                    data=data,
                    mime=mime or declared_mime or "application/octet-stream",
                    model=self.model_id,
                    prompt=prompt,
                    width=width or size_w,
                    height=height or size_h,
                    revised_prompt=getattr(item, "revised_prompt", None),
                    cost_usd=share,
                )
            )
        return images


async def _image_bytes(item: Any) -> bytes:
    """Decode an image entry's base64 payload, or download it when the provider sent a URL."""
    b64 = getattr(item, "b64_json", None)
    if b64:
        return base64.b64decode(b64)
    url = getattr(item, "url", None)
    if not url:
        raise ValueError("the image provider returned neither image data nor a URL")
    return await asyncio.to_thread(_download, url)


def _download(url: str) -> bytes:
    """Fetch a provider-hosted image (short-lived signed URLs, so no retry)."""
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - provider-issued URL
        return resp.read()


def _response_cost(litellm: Any, response: Any) -> float | None:
    """The call's USD cost as LiteLLM priced it, or ``None`` when it has no price for the model."""
    hidden = getattr(response, "_hidden_params", None) or {}
    cost = hidden.get("response_cost")
    if cost is None:
        try:
            cost = litellm.completion_cost(completion_response=response)
        except Exception:  # noqa: BLE001 - an unpriced model is not an error
            return None
    return float(cost) if cost is not None else None
