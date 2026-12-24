### Added
- **A `modal` sandbox runner (`agentship-sandbox[modal]`).** Runs each call in a fresh Modal
  sandbox: `runner: modal` in the `sandbox:` block. Network is blocked (`block_network=True`)
  unless the spec sets `network: bridge`; credentials never enter the sandbox. Declares
  `gvisor` isolation — the floor of Modal's gVisor-or-microVM isolation. `options` takes
  `image`, `app_name`, `python`, `gpu` (e.g. for evals/RL workloads) and `region`. Passes the
  `verify_runner` conformance kit live. Meant for development, evals and GPU workloads;
  production user data belongs on self-hosted runners. The workspace image builder must be
  2025.06 (the runner sets `MODAL_IMAGE_BUILDER_VERSION` if unset).
