# 0008 — Image generation behind a model port and a sink

**Status:** proposed · **Scope:** `agentship.media`, the `generate_image` built-in tool

## Context

Agents need to produce images (HealthLogue wants an exercise illustration when its own library has
none). Three constraints shape the design:

- **Bytes must stay out of the model's context.** A 1024x1024 PNG is about 1–3 MB, or roughly a
  million tokens as base64. Putting it in a tool result would blow the context window, end up in
  checkpoints and transcripts, and cost money on every following turn.
- **The kernel is vendor-free.** `agentship-core` may not import LiteLLM, LangChain or a provider
  SDK (the packaging-isolation test enforces it).
- **Providers differ and change.** OpenAI `gpt-image-1`, Gemini Imagen, Replicate and fal each have
  their own request fields and return either base64 or a short-lived URL.

Writing one client per provider would be reinventing what LiteLLM's `image_generation` already does
for the providers it supports (ADR 0001).

## Decision

- **`ImageModel` port, one method.** `generate(prompt, *, size, n, negative_prompt, style, seed) ->
  list[GeneratedImage]`. `GeneratedImage` carries the bytes, MIME type, dimensions, model, prompt,
  revised prompt and per-image cost.
- **Selected by the same `provider/model` string as `model:`.** `IMAGE_MODELS` maps a provider
  prefix to a factory (entry-point group `agentship.image_models`). Any prefix not registered goes
  to `LiteLLMImageModel`, which LiteLLM routes; `fake/...` is a deterministic offline model.
  LiteLLM is imported only when that fallback is used and ships in the `images` extra.
- **`ImageSink` protocol for the bytes.** `store(image, run) -> StoredImage`, where `run` is the
  turn's `RunContext` so a sink can file under the caller or tenant. `FileImageSink` (the default)
  and `HttpUploadSink` ship; an application plugs in its own media store with
  `set_default_image_sink` or per tool with `make_generate_image_tool(sink=...)`.
- **The tool returns references only.** `generate_image` returns
  `{model, prompt, images: [{asset_id, uri, mime, width, height, revised_prompt}]}`.
- **Traced as an `image.generate` span** (LLM kind, so the LiteLLM usage callback stamps onto it)
  with model, size, count, latency, cost and asset ids. The prompt is recorded only under
  `capture_content`; bytes never are.

## Consequence

- A new provider is a factory registered under a prefix, not a change to the tool.
- Applications own storage: AgentShip never needs credentials for an app's media store.
- Provider quirks that LiteLLM does not smooth over live in `LiteLLMImageModel` (today: OpenAI's
  images endpoint rejects `seed`, so it is not sent there; negative prompts are folded into the
  prompt text because most providers have no field for one).
- Not covered yet: image editing/variations, streaming partial images, and returning an image to
  the *user* as a chat block. Those belong to the channel (REST/SSE, Studio, the app), which reads
  the reference, not the bytes.
