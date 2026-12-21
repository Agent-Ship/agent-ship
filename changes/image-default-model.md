### Fixed
- **The default image model is now `openai/gpt-image-2`.** OpenAI retired `gpt-image-1` (and
  dall-e-3) from the images API, so the previous default failed every out-of-the-box
  `generate_image` call with "The model 'gpt-image-1' does not exist". Override with
  `AGENTSHIP_IMAGE_MODEL` as before.
