### Added
- **Generated images have somewhere to go that is not the conversation.** An `ImageSink` stores
  each image and returns a `StoredImage` reference, and is handed the turn's `RunContext`.
  `FileImageSink` (the default, under `AGENTSHIP_MEDIA_DIR`) and `HttpUploadSink` (POSTs the raw
  bytes with configured headers and reads back an asset id) ship.
- **`generate_images` runs a model and a sink as one traced call.** Any `provider/model` prefix not
  in `IMAGE_MODELS` now goes to `LiteLLMImageModel` (OpenAI, Azure, Vertex/Gemini, Bedrock and
  more; install `agentship-core[images]`). Each call is an `image.generate` span with model, size,
  count, latency, cost and asset ids; the prompt only under `capture_content`, the bytes never
  (semconv 0.3.0).
- **Agents can generate images without the image entering the conversation.** The new
  `generate_image` built-in tool (model from `AGENTSHIP_IMAGE_MODEL`, default
  `openai/gpt-image-1`) runs `generate_images` and returns only `{model, prompt, images:
  [{asset_id, uri, mime, width, height, revised_prompt}]}`, or `{"error": ...}`.
  `make_generate_image_tool` builds a variant with its own model, sink or limits. Install with
  `agentship-sdk[images]`. See [Image generation](capabilities/image-generation.md).
