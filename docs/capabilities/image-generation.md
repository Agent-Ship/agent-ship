# Image generation

An agent can draw. List `generate_image` in its `tools:`, and the model can ask for a picture; the
image goes to storage and the model gets back a small reference, never the bytes.

## What it is

- **One port, any provider.** `ImageModel.generate(prompt, *, size, n, negative_prompt, style,
  seed)` returns `GeneratedImage` values (bytes, MIME type, width, height, model, revised prompt,
  cost). Models are picked by the same `provider/model` string as an agent's `model:`;
  `openai/gpt-image-1` is the default. Anything LiteLLM supports works through
  `LiteLLMImageModel`; another provider registers a factory in `IMAGE_MODELS` under its prefix.
  `fake/<anything>` is a deterministic offline model for tests.
- **A sink for the bytes.** An `ImageSink` stores each image and returns a `StoredImage`
  (`asset_id`, `uri`, `mime`, `width`, `height`). It receives the turn's `RunContext`, so it can
  file images under the caller or tenant. `FileImageSink` writes to `AGENTSHIP_MEDIA_DIR`
  (default `.agentship/media`) and is the default. `HttpUploadSink` POSTs the raw bytes to a URL
  and reads `asset_id`/`uri` from the JSON reply.
- **A tool that returns references.** `generate_image` answers the model with:

  ```json
  {"model": "openai/gpt-image-1", "prompt": "a person doing a bodyweight squat, side view",
   "images": [{"asset_id": "a1b2…", "uri": "https://…", "mime": "image/png",
               "width": 1024, "height": 1024, "revised_prompt": null}]}
  ```

  or `{"error": "..."}` when the provider or sink fails.
- **Traced.** Each call is an `image.generate` span with `gen_ai.request.model`,
  `agentship.image.size`, `agentship.image.count`, `agentship.latency.ms`, `agentship.cost.usd`
  and `agentship.image.asset_ids`. The prompt is recorded only with `capture_content: true`; image
  bytes never are.

## Using it

```yaml
# agent.yaml
model: openai/gpt-4o-mini
tools: [generate_image]
```

```bash
pip install "agentship-sdk[images]"   # or agentship-core[images]
export OPENAI_API_KEY=...
export AGENTSHIP_IMAGE_MODEL=openai/gpt-image-1   # optional; this is the default
```

Send images to your own store once at startup:

```python
from agentship.media import HttpUploadSink, set_default_image_sink

set_default_image_sink(
    HttpUploadSink("https://api.example.com/internal/media", headers={"X-API-Key": key})
)
```

Or build a configured tool and list it as `module:attr`:

```python
from agentship.tools.builtins.generate_image import make_generate_image_tool

exercise_image = make_generate_image_tool(
    name="generate_exercise_image",
    model="openai/gpt-image-1",
    sink=my_sink,
    default_size="1024x1024",
    max_images=1,
)
```

Your own tool can call the traced helper directly, e.g. to look in a library first:

```python
from agentship.media import generate_images

stored = await generate_images(prompt, model="openai/gpt-image-1", sink=my_sink, size="1024x1024")
```

A custom sink is any object with `async def store(self, image, run) -> StoredImage`; `run.caller`
carries the user and tenant.

## Where it lives

- `agentship.media.image` — `ImageModel`, `GeneratedImage`, `StoredImage`, `IMAGE_MODELS`,
  `resolve_image_model`, `FakeImageModel`
- `agentship.media.litellm_image` — `LiteLLMImageModel` (needs the `images` extra)
- `agentship.media.sinks` — `ImageSink`, `FileImageSink`, `HttpUploadSink`,
  `set_default_image_sink`
- `agentship.media.generate` — `generate_images`
- `agentship.tools.builtins.generate_image` — the tool and `make_generate_image_tool`
- Decision: [ADR 0008](../decisions/0008-image-generation-behind-a-port-and-a-sink.md)

## Status & limits

- Generation only: no editing, variations, or streamed partial images.
- OpenAI's images endpoint has no `seed`, so it is not sent to `openai/` or `azure/` models;
  `style` is dropped by LiteLLM where unsupported; a negative prompt is appended to the prompt as
  "Avoid: …".
- Showing the image to a user (a chat block, Studio rendering) is up to the channel, which reads
  the reference.
- The `image.generate` span lands in the turn's trace directly under the `agent` span, beside
  `tool.generate_image` rather than inside it: tool spans are opened by the LangChain callback
  and never become the current span, so nothing a tool body opens can nest under them.
