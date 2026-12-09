"""``generate_images`` — one traced call from prompt to stored references.

This is what the ``generate_image`` tool runs, and what application code calls directly when it
wraps generation in its own tool (a library lookup first, generation as the fallback). It opens an
``image.generate`` span carrying the model, size, count, cost and latency. The prompt goes on the
span only when the turn's observer has ``capture_content`` on; image bytes never do.
"""

from __future__ import annotations

import inspect
import json
import time

from ..context import get_run_context
from ..observability import NoOpObserver, SpanKind, get_observer
from ..observability import semconv as sc
from .image import ImageModel, StoredImage, resolve_image_model
from .sinks import ImageSink, get_default_image_sink


async def generate_images(
    prompt: str,
    *,
    model: str | ImageModel,
    sink: ImageSink | None = None,
    size: str | None = None,
    n: int = 1,
    negative_prompt: str | None = None,
    style: str | None = None,
    seed: int | None = None,
) -> list[StoredImage]:
    """Generate ``n`` images with ``model`` and store each through ``sink``.

    ``sink`` defaults to :func:`~agentship.media.sinks.get_default_image_sink`. Returns one
    :class:`StoredImage` per image, in the order the provider returned them.
    """
    image_model = resolve_image_model(model)
    target = sink if sink is not None else get_default_image_sink()
    observer = get_observer() or NoOpObserver()
    attrs: dict = {
        sc.GEN_AI_SYSTEM: image_model.provider,
        sc.GEN_AI_REQUEST_MODEL: image_model.model_id,
        sc.AS_IMAGE_COUNT: n,
    }
    if size:
        attrs[sc.AS_IMAGE_SIZE] = size
    if getattr(observer, "capture_content", False):
        attrs[sc.OI_INPUT_VALUE] = prompt
        attrs[sc.GEN_AI_INPUT_MESSAGES] = json.dumps([{"role": "user", "content": prompt}])

    with observer.span(sc.SPAN_IMAGE_GENERATE, SpanKind.LLM, attrs) as span:
        started = time.perf_counter()
        images = await image_model.generate(
            prompt, size=size, n=n, negative_prompt=negative_prompt, style=style, seed=seed
        )
        span.set_attribute(sc.AS_LATENCY_MS, (time.perf_counter() - started) * 1000)
        costs = [image.cost_usd for image in images if image.cost_usd is not None]
        if costs:
            span.set_attribute(sc.AS_COST_USD, sum(costs))
        span.set_attribute(sc.AS_IMAGE_COUNT, len(images))

        run = get_run_context()
        stored = []
        for image in images:
            result = target.store(image, run)
            item = await result if inspect.isawaitable(result) else result
            if item.revised_prompt is None and image.revised_prompt:
                item = item.model_copy(update={"revised_prompt": image.revised_prompt})
            stored.append(item)
        span.set_attribute(sc.AS_IMAGE_ASSET_IDS, [item.asset_id for item in stored])
    return stored
