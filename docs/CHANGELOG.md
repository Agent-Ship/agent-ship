# Changelog

All notable, user-facing changes to AgentShip, grouped by delivery phase. This file is a
**Definition-of-Done gate**: a phase is not "done" until its capability page, this entry, and an ADR
(when a non-obvious decision was made) all land. See `.spec-dev/operating-model.md` (DOCS gate) and
`.spec-dev/STATUS.md` (the authoritative board).

The format is loosely based on [Keep a Changelog](https://keepachangelog.com).

**This file is the source of the GitHub release notes.** `scripts/changelog.py` extracts the
`## [<version>]` section for a tag and the release workflow publishes it verbatim, so the release
page and this file cannot drift. A tag whose version has no section here **fails the release
before anything is published** — see [Releasing](RELEASING.md#release-notes).

Work in progress accumulates under `## [Unreleased]`; cutting a release renames that heading to
the version and dates it. Entries within a release are grouped by delivery phase, which is how
they were written before the project cut tagged releases.

<!-- BACKFILLED 2026-08-23 from code+tests during the status-reconciliation pass, not written at
     ship time. Headings were migrated to the post-renumber phase numbers as each phase's docs were
     finished (P02/P03/P04/P11 done 2026-08-28). From here on, an entry lands WITH its phase as a
     DoD gate. See the phase-number note at the bottom. -->

## [0.0.6] — 2026-12-24

### Added
- **Agent sandboxes: run an agent's generated code outside its process.** `agentship-sandbox`
  ships the runner contract, the isolation check, the `run_python`/`run_shell` tools and a
  conformance kit, with `subprocess` (offline tests) and `docker` (gVisor or Kata isolation,
  read-only root, dropped capabilities) built in. The `modal` and `kubernetes` runners ride as
  extras — `pip install agentship-sandbox[modal]` / `[k8s]` — so one backend's SDK is never
  installed by a user of the other; further backends (E2B, OpenSandbox) register through the
  `agentship.sandbox_runners` entry point with no core edit.

### Fixed
- **A streamed reply no longer repeats every token twice.** `AssetResolvingChatModel` (the
  vision/image-asset wrapper added in 0.0.5) invoked the inner provider model's *public* stream,
  which starts a nested chat-model run — so LangGraph emitted each token once per run and a
  streamed answer read "I'veI've logged logged" end to end, voice replies included. The wrapper
  now streams through the provider's own implementation inside its single run — unwrapping
  tool-bindings while preserving their kwargs — so each token exists exactly once.

## [0.0.5] — 2026-12-23

### Fixed
- **Opik trace readers see the conversation again, not plumbing.** Opik's OTLP ingest files any
  attribute it has no rule for into the span's *input*, so every custom attribute (latency, cost,
  session ids, voice timings) landed in Input panels and thread rows read as attribute dumps
  instead of the conversation. Custom attributes are now exported namespaced so Opik files them
  under metadata — Input shows prompts and replies (redacted, when content capture is on) and is
  honestly empty when it is off. The boundary root span (`http.request`/`ws.session`) now carries
  the user's message and the agent's reply, so Opik thread previews read as the conversation they
  are.

### Added
- **Voice recognition/synthesis cost now reaches Opik's cost columns.** ASR and TTS stage spans
  stamp `gen_ai.usage.cost` (Opik's authoritative cost override) alongside the existing
  `agentship.voice.*` estimates, so a voice call's non-LLM two-thirds shows in per-span and
  per-trace cost instead of only in metadata. `opik.span_type: general` pins the stage type so
  the cost stamp cannot mislabel an ASR/TTS span as an LLM call.
- **Agents can now see images: upload a photo and ask about it (multimodal/VLM input).** Clients
  upload an image once (`POST /v1/assets`) and reference it in any turn (`assets` on
  `:invoke`/`:stream`); vision-capable models (gpt-4o, Claude, Gemini) receive the image and
  answer about it. Bytes never enter prompts, history, checkpoints or traces — the conversation
  carries a small content-addressed, tenant-namespaced reference (`asset://`) and the bytes are
  materialized fresh at each model call, so checkpoints stay small and a continued or resumed
  conversation never loses the image. Asking a text-only model to look at an image fails fast
  with an error naming the model, and a text-only engine rejects image input at the capability
  gate — nothing is ever silently dropped. The asset store is a deployment-configured port
  (`AssetSink`: `memory`/`local` today; Azure Blob/S3 implement the same ABC next). Studio gains
  an attach button with thumbnails, and sent images render in the user's own bubbles.


### Added
- **End-to-end Opik tracing for text and voice, with media.** A chat request now traces from
  `http.request` down through agent, node, model and tool spans with sub-agents nested under the
  tool that dispatched them, and a voice call from `ws.session` through `voice.session`,
  `voice.greeting` / `voice.vad` / `voice.asr` / `voice.turn` / `voice.tts` — one call, one trace,
  grouped under a named Opik Thread. `x-trace-id` and `InvokeResponse.trace_id` are now the OTel
  trace id Opik stores, so a response header joins straight to the trace. STT/TTS carry cost
  estimates; barge-in marks spans `cancelled` instead of erroring them. Media (audio in/out and
  other blobs) reaches the trace as a reference — URI, MIME type, bytes, duration, sha256 — at
  `capture_media: reference`, or additionally as a playable Opik attachment at
  `capture_media: attachment` via the post-hoc linker
  `agentship_observability.opik_link_attachments.link_attachments` (Opik's OTLP ingest mints
  server-side span ids, so attachments can only target spans after they land). Hosted Opik as an
  exporter now requires the explicit `AGENTSHIP_OTEL_ALLOW_SAAS` opt-in, since content capture is
  a PHI decision. Content capture redacts PHI on root spans, serializes `tool_calls` into model
  outputs, and truncates per message so captured JSON stays valid.

### Added
- **Image models have a vendor-free port.** `agentship.media.ImageModel` turns a prompt into
  `GeneratedImage` values (bytes, MIME type, size, model, revised prompt, cost), picked by a
  `provider/model` string through the `IMAGE_MODELS` registry. `fake/<anything>` draws
  deterministic PNGs for tests and offline runs. First of the image-generation stack (ADR 0008).

### Changed
- **The README's own picture advertised four things AgentShip cannot do.** `branding/hero/image.png`
  sat directly under "The problem" and showed Google ADK, OpenAI SDK and CrewAI as engines, plus
  Memory and Guardrails as components — against a README that states a few sections later that
  none of those are built. It also carried the pre-rebuild wordmark with a glow. It is deleted,
  along with the unreferenced `branding/Architecture.png`, which showed a third wordmark and an
  ADK sidecar, a vector-store memory layer, eval datasets and LLM-as-judge. The architecture
  picture is now only the Mermaid diagram, which is held to the same facts as the prose.
- **The badges were six identical violet pills, and the diagram was five pastel fills.** The
  accent spent on everything is the accent spent on nothing, so the stack badges now carry each
  tool's own colour over the shared Ink label, and the violet is kept for the two that are ours
  (version, licence). The architecture diagram rendered as a bright light-mode block in the
  middle of a dark-branded README; it is now Panel fills with Fog text, where only the border
  carries meaning — the accent on the kernel, the code teal on the adapters. A Mermaid `init`
  block sets the edge-label, cluster and line colours, which previously defaulted to light chips
  and near-invisible arrows on a dark canvas. Checked by rendering it on both GitHub canvas
  colours, which is also how the cluster titles were found to be colliding with their own nodes.
- **The project had two visual identities and no way to tell which was current.** `branding/`
  carried a logo set that nothing in the tree referenced by the same name the README used, the
  docs site was Material's stock teal with fonts fetched from Google, and Studio's tab icon was a
  placeholder blue circle with a triangle in it. The AgentShip brand kit is now vendored under
  `branding/` — logo, banner, fonts and tokens — and the superseded `logos/`, `icons/`,
  `favicons/` and `banners/` directories are gone, so there is no second identity left to pick up
  by mistake. The docs site serves the mark, the favicon, the brand palette and self-hosted
  Bricolage Grotesque / Instrument Sans / JetBrains Mono, with no request to Google. Studio's
  palette maps onto the kit's six greys and it draws the real mark. `branding/README.md` records
  which file belongs where and why.
- **`/docs` and `/redoc` were branded as FastAPI.** Both pages hard-code FastAPI's own favicon, so
  a tab of AgentShip API documentation carried somebody else's logo. They are now built with
  `get_swagger_ui_html` and `get_redoc_html` against a new public `GET /favicon.svg` — same URLs,
  same Swagger and ReDoc assets, only the icon differs.

### Fixed
- **A team answered every follow-up turn with its first answer.** The supervisor checkpoints its
  per-turn fields (`route`, `specialist_results`, `attempts`, `resolved`, `pending_write`,
  `approved`) with the thread, and nothing cleared them, so on turn two dispatch saw a result for
  every routed member, ran none, and the turn returned the previous answer again. `classify` now
  resets them at the start of each turn.
- **A spec with `tools:` and no `template:` ran without its tools, silently.** The default graph
  only calls the model, so the README's `calc.yaml` bound nothing and the model guessed at the
  arithmetic. A spec that declares tools or MCP servers without a template now builds `single`.
- **A team's `params` reached its specialists but not its classifier or inline members.** A team
  pointed at a local server (`api_base`) or told `reasoning_effort: none` routed and answered with
  provider defaults. Classify now uses the team's engine-wired model, and inline members inherit
  the team's params.
- **`reasoning_effort: none` was rejected.** It is the value that turns thinking off on GPT-5.1
  and on OpenAI-compatible servers hosting Qwen3-style hybrid models.
- **The README contradicted itself about voice, and named a two-release-old version as current.**
  One paragraph listed voice under "not built yet" while another listed it as shipped; voice has
  been released since `0.0.3`. The Status section told readers to pin `agentship-sdk==0.0.2` as
  "the latest on PyPI" and said the next release would be `0.0.3`. `docs/RELEASING.md` carried the
  same stale claim at the top of the versioning section. Anyone following either would have pinned
  two releases behind.
- **CI went red on `main` without anyone changing it.** Four exporter tests began failing with
  `AttributeError: 'OTLPSpanExporter' object has no attribute '_headers'`. Nothing in the tree
  moved: `opentelemetry-exporter-otlp-proto-http` is constrained `>=1.27` with no upper bound, so
  CI resolves whatever is newest, and 1.45 restructured the exporter — it grew an inner `_client`
  that owns the transport, and the headers went with it. The tests reach into that private
  attribute deliberately, to prove a builder's config maps to the right wire target without
  opening a socket. They now read the headers through a `_headers` helper that accepts either
  layout, exactly as the neighbouring `_exporter` helper already absorbs a processor attribute
  rename. The helper also lower-cases the names, because 1.45 normalises them and header names
  are case-insensitive anyway, so the casing a builder happens to pass was never the property
  worth asserting. Verified against both 1.44.0 and 1.45.1; no shipped code changed.

### Licensing
- The fonts vendored in `branding/fonts/` and `docs/assets/fonts/` are redistributed under the SIL
  Open Font License 1.1, with each licence file kept beside them as the OFL requires. The README's
  licence section and `branding/README.md` now state this, and note that Apache 2.0 grants no
  rights in the AgentShip name or logo (section 6).

## [0.0.4] — 2026-10-11

### Fixed
- **The agent heard itself, and interruption stopped working.** Its own voice came back through
  the speakers, the recogniser transcribed it faithfully, and the turn aggregator had no way to
  tell it from speech — a session's logs show a *sixteen word* transcript arriving mid-sentence,
  which passes any minimum-word floor, so the agent cut itself off with its own words. Browser
  echo cancellation was already requested and is not sufficient on speakers. A word floor cannot
  help either, because the echo is not short; what gives it away is that the words are the
  agent's, which we know exactly, because the witness records every word TTS speaks. An
  `EchoGuard` between the recogniser and the aggregator now drops a transcript made of the words
  the agent is currently saying, while letting a human talking over it through. Separately, the
  demo's `interrupt_min_words: 1` is back to 2: with a streaming recogniser emitting a partial
  every few hundred milliseconds, a one-word floor made nearly every partial start a fresh turn,
  each cancelling the last — interruption had not stopped being detected, it never stopped
  happening.
- **Voice replies worked but your own questions never appeared on screen.** A regression from
  the turn-taking rework: the agent node announced what it heard from the branch handling
  transcript frames, and the turn aggregator sits upstream of the node and *consumes* those
  frames — that is what turns them into the context the agent answers. So the branch never ran,
  the event never arrived, and the conversation showed only the agent's side. The whole voice
  suite passed throughout, because nothing asserted that the client is told what the human
  said; it does now, driven through the real pipeline.
- **Cutting in on the agent was noticed a beat too late.** Barge-in is believed once the human
  has produced real words, and `stt: openai` builds REST Whisper, which is segmented — it
  reports nothing until a whole chunk of audio has been transcribed, so that round trip was the
  floor on how fast an interruption could be seen. OpenAI's streaming transcription service is
  now selectable as `openai-realtime`, which reports partial words as they are spoken. The one
  knob that would have helped was also dead: `interrupt_min_words` was read off `VoiceSpec` with
  a `getattr` default against a field that never existed, so the floor was 2 for every agent and
  could not be lowered. It is a real field now.
- **Studio mangled most of what a model writes.** The reply renderer split on blank lines and
  matched whole blocks, so a numbered list of sources arrived as `1. 1. **[Deep Dive...]**` run
  together on one line — only `-`, `*` and `+` counted as list markers. A `## Heading` with no
  blank line before it was not a heading, nesting was flattened, and an unterminated code fence
  matched nothing, which is *every* fence while a reply streams, so readers watched
  ```` ```javascript ```` sit on screen as text. It is a line-based renderer now: numbered and
  bullet lists with valid nesting, headings anywhere, blockquotes, stream-safe fences, and bare
  URLs as links. Covered by tests that run the page's own JavaScript rather than asserting on
  its source, since the source was correct throughout.
- **The agent talked over itself, and could not be interrupted.** Turn-taking was ours: the
  agent answered the moment a final transcript arrived, so anything that produced words started
  a reply — including its own voice coming back through the speakers. Nothing decided whether
  the human had actually finished, and nothing raised an interruption, so talking over the agent
  silenced the speaker but left the agent generating and left history claiming it had delivered
  sentences the human never heard. Pipecat's own turn machinery now does this job: a
  `MinWordsUserTurnStartStrategy` needs real words before it believes you interrupted, the local
  smart-turn model decides whether a thought is finished rather than timing silence, and a
  greeting is muted against its own echo. The agent node now answers the aggregated turn instead
  of the raw transcript. Two settings that were read, logged and then dropped — `voice:` config
  never reached the pipeline at all, and `allow_interruptions` reached nothing — now take effect.
  The published first-audio figure changes with it: endpointing is a real wait, and the old
  measurement passed its budget comfortably only because the agent answered any transcript
  instantly — which was the defect, not speed. First audio is now ~300ms of pipeline time on
  top of the `endpoint_silence_ms` window, and the conformance cell counts the two separately.
- **Agents silently stopped using their tools against an endpoint that does not stream.**
  `streaming=True` was hardcoded when building the model. A streamed tool call arrives in
  fragments the client reassembles; an endpoint that buffers its whole reply into one piece
  gives it nothing to reassemble, so the call was dropped with no error and the agent answered
  as though it had no tools. Chat kept working, which is what made it hard to spot. `params`
  now carries a `streaming` flag — on by default, so hosted providers are unaffected — and a
  spec pointing at a buffering gateway can turn it off and get its tools back.

## [0.0.3] — 2026-10-05

**Voice, speech you can interrupt, and a long tail of things that were built but never
wired.** Adds a seventh distribution, `agentship-voice`, closes the observability and
service phases, and fixes several defects that held passing tests while being broken in
use. Upgrading from `0.0.2` — the latest on PyPI — gets all of it.

### Added

- **`agentship-voice`** — talk to an agent. A vendor-free seam (`VoiceTurn`: text in, spoken
  text out) with adapters for **Pipecat** and **LiveKit**, and 16 speech providers behind a
  registry (Deepgram, ElevenLabs, Cartesia, AssemblyAI, Gladia, Groq, Speechmatics, OpenAI and
  more). `pip install "agentship-sdk[voice]"`, then a framework extra.
- **`WS /v1/agents/{name}/voice`** — voice as a capability of the service you already run: same
  auth, same registry, same tenant scoping. A browser authenticates over the `bearer`
  subprotocol, because it cannot set headers on a WebSocket handshake.
- **`voice:` block on an agent spec** — framework, providers, models, language, endpointing and
  speech rate, beside `observability:` where the kernel owns the authoring surface.
- **Studio is a playground** — a microphone above the conversation, per-turn latency with a
  per-stage breakdown, the agent's declared spec, tool steps that expand to their arguments and
  results, and a per-turn model override that never touches the spec.
- **`agentship voice serve` and `agentship voice providers`** — the second answers a question a
  spec cannot: whether this machine can actually reach the provider you named.
- **Per-turn timings on every response**, `ttft_ms` kept apart from `total_ms`.
- **A spoken turn is traced like any other turn.** A `voice.turn` span wraps the ordinary
  `agent <name>` tree — same inner tree a REST call produces, one honest layer on top — carrying
  the providers in play, the per-stage timings, and the stage that took the largest share. A
  barge-in is marked `agentship.voice.cancelled` rather than errored, because being interrupted
  is the feature working. SEMCONV `0.2.0`, additive: every `0.1.0` name and key is unchanged.
- **Six voice conformance cells** (`CONF-VOICE-1..6`) — the 850 ms first-audio budget, the
  latency trace, the span tree, REST/voice parity, framework parity, and barge-in honesty. All
  keyless, driving a real pipeline with stand-ins that subclass Pipecat's own service classes.
- **`agent.amend_history()`** — rewrite what an agent is recorded as having said. On LangGraph
  this replaces the last reply by message id, so `add_messages` updates rather than appends.
- **`greeting`, `max_session_seconds`, `speak_field` and `fallback_text`** on `voice:`. A voice
  agent that waits in silence reads as broken; an abandoned browser tab otherwise holds its
  socket and provider connections forever; a schema'd agent would read its own JSON aloud.
- **Voice adapters register through `agentship.voice_frameworks` entry points**, the mechanism
  engines already use, so a third framework is a package rather than a patch here.
- **A local dev key.** `agentship serve` with no keys configured used to 401 everything,
  including Studio's own calls. On loopback it now mints one and prints it.

- **Crash-recovery tests that actually crash.** A child process running a durable turn against
  Postgres is `SIGKILL`ed inside a side-effecting tool and resumed by session in a new process;
  the refund must fire once. A control test removes the ledger rows and shows the same crash then
  fires twice. CI runs them against a Postgres service container.
- **A landing page that leads with proof.** The docs front door was a file index; it now opens
  with the `agentship verify` report, one architecture diagram, and an honest per-capability
  status table that says `seam only` and `unproven live` where those are the truth.
- **Studio badges describe the agent, not the engine.** They were drawn from engine
  capabilities, so all nine demo agents showed the identical six chips and `assistant`
  advertised `tools` and `team` while declaring neither. They now show the model, the tools by
  name, voice, durability and team size — what this agent actually asks for.
- **Studio suggests what to say.** An agent with no messages showed a blank rectangle; it now
  shows what the agent is for and three starters derived from the tools it declares, so the
  suggestions cannot drift into offering a search to an agent that cannot search.
- **Every tracing backend proves delivery in CI.** Each of Phoenix, Opik, LangSmith and Langfuse
  now exports a real span to a throwaway in-process collector, asserting it POSTs to that
  backend's documented path with its own credential. "Works across all four" had rested on
  read-back tests that are live-only and skip in CI — asserted, never verified.

### Fixed

- **An agent had no conversation memory — on any path.** The graph's message channel was a
  plain list with no reducer, so every turn replaced the conversation and the agent began from
  nothing. P03 had been marked done.
- **Two tenants could read each other's conversations.** The checkpoint thread was the
  client-supplied `session_id` alone; it is now keyed by tenant and agent as well. Reachable
  only once memory worked, and found by adversarially reviewing the fix above.
- **`[cancelled by user]` never reached the conversation.** The marker was built, tested, and
  read by nothing, so history kept the full intended reply — the model then believed it had
  said a sentence the human heard three words of, and opened the next turn with "as I
  mentioned…". An interrupted turn now rewrites history to what was actually spoken.
- **Only the first utterance of a session was timed.** A session holds one `VoiceTurn`, and the
  per-utterance state was never cleared: `llm_ttft_ms` is stamped only while unset, so the
  latency panel showed one real measurement and then froze, while the transcript accumulated
  the whole conversation and the barge-in clip point drifted with every exchange.
- **Recognition and synthesis went unmeasured.** The trace carried the model's two numbers and
  nothing else, so a turn that felt slow because the recogniser was slow appeared as a fast
  model and an unexplained wait. Both stages are now attributed, and `total_ms` measures the
  only thing a human feels: silence to first audio.
- **Streamed turns were never checkpointed** — `astream` ran with no thread config, so a voice
  caller had no memory while a text caller did.
- **The system prompt was stored once per turn**, twelve copies after twelve turns.
- **A Python MCP server now runs under the interpreter that spawned it**, instead of whatever
  `python3` PATH resolves to — which outside a virtualenv is a system Python with no `mcp`.
- **A malformed `resume_token` is a 422, not a 500**, and an unexpected 500 keeps its security
  headers and trace id.

- **A crash could fire a side-effecting tool twice.** The tool-idempotency ledger lived in a
  process-wide dict even when checkpoints were in Postgres. A run resumed in a new process
  faithfully re-ran the tool step it died in, found an empty ledger, and fired the write again —
  the double refund the ledger exists to prevent. With `AGENT_SESSION_STORE_URI` set the ledger is
  now the `tool_idempotency_keys` table beside the checkpoints (migration
  `0002_tool_idempotency_keys`; run `agentship db upgrade --allow-migrations`), its `pending`
  write-ahead is committed before the effect fires, and a missing table fails the call closed.
- **One tenant could be served another tenant's tool result.** The ledger key used the
  client-chosen `session_id`, so two tenants both on `"chat-1"` shared entries and the second
  tenant's write was answered from the first one's receipt without running. It now uses the
  `tenant/agent/session` conversation key.
- **Asking for the same write in a later turn was silently skipped.** The key had no notion of
  *which* call it was, so a second "refund order 42" looked like a replay. It now includes the
  graph step, node path and tool-call id: the same on a resume, different on a new turn.
- **A resume token could be pointed at someone else's conversation.** `:resume` took the
  checkpoint thread from the client-held token, whose thread id is plain
  `tenant/agent/session`. The thread now comes from the caller's own tenant and session; a token
  naming any other thread is refused with 409.
- **A crashed run could not be resumed at all.** A token is minted when a turn returns, so a
  process that died mid-turn never handed one out. `resume_token` is now optional on `:resume`
  and `RunnableAgent.resume`: the session identifies the run.
- **`durability: checkpoint` fell back to memory without a word.** With no
  `AGENT_SESSION_STORE_URI`, a durable agent ran on in-memory state and lost everything on
  restart. `doctor` and `serve` now refuse it before the port binds;
  `--allow-in-memory-durability` accepts it for local development.
- **Streaming an agent with a human approval gate crashed.** LangGraph reports a pending
  interrupt on its update stream under `__interrupt__`, whose value is a *tuple* where every
  other update is a node's dict — so the loop reading node updates died on `'tuple' object has
  no attribute 'get'` and the caller got an error frame naming a type they had never heard of.
- **A streamed run that paused could never be resumed.** Even without the crash, the turn ended
  with a bare `done` and **no resume token was ever minted**: the client was told the turn had
  finished while the run sat waiting in the checkpointer, unresumable by anyone. `:stream` now
  emits a `paused` event carrying the question and a working token, and the terminal `done`
  says `paused: true` so a client written before this still terminates and still notices.
- **`agentship verify` failed a valid spec over this machine's setup.** It shares doctor's
  per-spec checks, and doctor rightly refuses to start an agent whose provider SDK is absent or
  whose key is unset — but `verify` asks whether a spec is valid and honest, not whether it can
  run *here*. A correct voice agent was reported as `invalid spec ... needs DEEPGRAM_API_KEY`,
  sending a reader to fix a file that was already right and turning the report red on any
  machine missing any provider extra, CI included. The split is now by what kind of wrong it
  is: an unknown provider or framework NAME is wrong in the file and is always reported; a
  missing SDK or unset key is wrong only here, and belongs to `doctor` and `serve`.
- **Every MCP tool looked like local code in every trace.** `agentship.tool.mcp_server` was in
  the frozen contract, documented, and stamped by code that genuinely ran — onto a map nothing
  ever populated, because the callback accepted `mcp_servers` and no caller passed one. A slow
  or failing remote server was indistinguishable from slow code of our own, which is the one
  thing the attribute exists to tell apart.

### Changed

- **Seven distributions in lockstep**, not six. `agentship-voice` was held back while the phase
  moved; holding it back also meant nobody could install a working voice agent from an index.

- **The next release is `0.0.3`, still on the pre-release `0.0.x` line.** `0.0.3` was prepared
  but never published, so the number is free and the packages already carry it. When it is cut,
  this section is folded into `[0.0.3]` below, so upgrading from `0.0.2` (the latest on PyPI)
  gets both. `RELEASING.md`, CI and the README no longer state a package count, which went stale
  each time a package was added.

## [0.0.2] — 2026-09-07

**The first release that can actually run an agent.** `0.0.1` claimed the six names on PyPI and
shipped a build whose quickstart failed on install; this replaces it. `0.0.1` has been yanked.

### Fixed
- **An agent runs without the observability adapter installed.** `provider` defaults to `otel`
  and every agent is traced, so `pip install "agentship-sdk[starter]"` — which does not include
  `agentship-observability` — could not run *any* agent, including the keyless echo example the
  README opens with. A provider that was explicitly asked for still fails loudly; a defaulted one
  now logs at debug and runs untraced.

### Release engineering (2026-09-07)
- **A tag now publishes.** `release.yml`'s tag trigger had been commented out, so `git push --tags`
  did nothing. Re-enabled as `push: tags: ["v*"]` on the live `on:` block, keeping the
  `packages`/`target`/`auth` inputs that the manual rehearsal path depends on.
- **Fixed the install-back-out gate**, which could not have passed: it installed
  `agentship[starter]` (the meta-package is `agentship-sdk`) pinned to `${GITHUB_REF_NAME#v}`
  (the string `main` on a manual run). The version now comes from the packages.
- **The gate now runs the README quickstart** — keyless, in a clean directory, with provider keys
  emptied — before PyPI is touched. `--help` plus an import passed against `0.0.1`, which could
  not run an agent at all; the check has to reproduce what a user does.
- **Documented the release strategy**: ADR 0005 (lockstep versioning, tag-triggered releases from
  `main`, no release branches, `0.0.x` while pre-release) and a rewritten `RELEASING.md` covering
  branching, cadence, and hotfix-from-a-tag.
- **Recorded the actual state of both indexes.** PyPI has all six projects and working trusted
  publishers; **TestPyPI has none of the six**, and no `testpypi-*` environments or pending
  publishers exist. A tag would therefore fail at the `testpypi` job before reaching PyPI —
  correctly, but it means TestPyPI must be set up before the first tag.
- **Note on `0.0.1`:** it is live on PyPI and cannot run an agent. PyPI versions are immutable, so
  it will be superseded by `0.0.2` and yanked, never replaced.

## [0.0.1] — 2026-09-06 — YANKED

The name-claiming upload: the six distributions were published to reserve their names on PyPI.
The build itself was unusable — `agentship run` failed on the README's own quickstart — so this
version has been **yanked** and is skipped by every resolver. Use `0.0.2` or later. The number
cannot be reused; PyPI versions are immutable.

Everything below shipped in this release. Entries are grouped by delivery phase rather than by
version, because the project had not cut a tagged release when they were written.

### Testing & verification tooling (2026-08-25)
- Promoted the conformance capability catalogue into the shipped, vendor-free `agentship.conformance`
  module (importable from `agentship-core`, no longer test-only): `CAPABILITIES`, `Capability`,
  `run_capability_grid`, `CellResult`, and `DEFERRED_CAPABILITIES`. Imports only `agentship.*` /
  `pydantic` / stdlib — never langchain/langgraph/litellm.
- Moved the LangGraph offline harness into `agentship_langgraph.testing` (the `offline` model-seam
  provider + `build_hitl_agent` factory), passed *into* the grid so the catalogue stays engine-neutral.
- Added the `hitl` conformance cell; `langgraph` now declares `hitl="interrupt"` and proves it by
  surfacing a real interrupt pause rather than running straight through.
- Added the `agentship verify [--agents-dir DIR] [--live/--offline]` CLI — the user-facing "verifiable
  agents" honesty report over the same grid, plus spec-validation, observability, service-contract, and
  A2A-interop sections that report SKIPPED (with a reason) when their optional dependency or target is
  absent. Runs fully offline; no provider keys.
- Fixed stale phase numbers in the conformance surface.
- Offline baseline: **687 passed / 14 skipped / 2 xfailed**.

### P05 — Observability (delivered 2026-08-18, `feat/phase-07-observability`)
- OpenTelemetry-based tracing behind a vendor-free `Observer` seam; the kernel never imports OTel.
- Full trace tree: AGENT root span with model / tool / MCP / graph-node child spans (in-flight — see
  STATUS.md for the remaining real-MCP-server full-trace-tree test).
- OTLP/HTTP export (Phoenix-compatible) with no vendor SDK lock-in; `RecordingObserver` for offline
  trace assertions, proven at parity with the real OTel path (`test_observer_parity.py`).
- Vendor-free semantic-convention keys guarded against OTel-GenAI / OpenInference upstream
  (`test_semconv_upstream.py`).

### P18–P19 — Agent gateway / A2A (in-flight, 15/24 reconciled)
- Agent-to-Agent (A2A) wire models and AgentCard emission, conformance-guarded against `a2a-sdk`
  (`test_a2a_conformance.py`). Core A2A path done (39 tests). Task-bridge + push blocked on P12's
  `on_state_change` hook — see STATUS.md.

### P06–P09 — Service & security (in-flight, 40/44 aggregate)
- FastAPI service exposing agents over REST + SSE streaming (`sse-starlette`) + WebSocket.
- `AuthProvider` seam with ForwardedHeader / ApiKey / JWT (PyJWT `PyJWKClient`) adapters; scope-based
  `authorize()`. Per-tenant isolation with `TenantViolation` on cross-tenant access.
- HTTP security posture: CORS, security headers, optional rate-limit (off by default, no Redis
  required). Open: `agentship deploy` CLI, Postman collection verify, dev-ingress lockdown cell.

### P04 — Tools & MCP (in-flight, 26/28 reconciled)
- Vendor-free `Tool` type (name + description + Pydantic `args_schema` + callable) in the kernel,
  plus four built-ins: `calculator`, `http_request`, `web_search`, `scrape_url`. A `tools:` entry
  is a registered name or a `module:function`.
- MCP via `langchain-mcp-adapters`' `MultiServerMCPClient` — local `stdio` and remote
  `streamable_http` servers in one `mcp:` block. **Not hand-rolled**: protocol, transports, and
  OAuth come from the library on the official `mcp` SDK
  ([ADR 0004](decisions/0004-consume-langchain-mcp-adapters.md)). Pinned `mcp>=1.28,<2`, guarded
  by `agentship doctor`; optional and lazily imported, so a bare install carries no MCP dependency.
- MCP tools are bound as the same `Tool` type as native ones — the model cannot tell them apart.
- `skills:` (a `SKILL.md` folder teaching the model *how* to use a tool) and `allowed_tools:`
  (an allow-list over native + MCP tools, the guard against many servers flooding the model).
- deepagents-backed `template: autonomous` for planner-executor tool loops with zero author code.
- Capability page: [tools-and-mcp.md](capabilities/tools-and-mcp.md).
- Open (both proof gaps, not missing features): a graceful tool-error test — a raising tool should
  degrade into an error the model can recover from, not a crashed run; and a demo of one agent
  using a native tool **and** an MCP tool in the same turn.

### P02 — Multi-agent supervisors (in-flight, 18/19 reconciled)
- Supervisor orchestration over plain LangGraph `StateGraph`:
  `classify → lookup_route → dispatch → resolve → confirm_write? → safety_gate`. Routing is a pure
  lookup, not an LLM handoff, so the same input always takes the same path — the property P11's
  identical-resume guarantee depends on. `langgraph-supervisor` deliberately not adopted:
  [ADR 0002](decisions/0002-plain-stategraph-supervisor.md).
- Three member shapes the supervisor treats identically: **inline**, **`ref:`** (another agent's
  YAML), and **`a2a:`** (an agent on another host). Local → networked is a one-line change.
- Fully declarative supervisors — `members:` with `ref:` and `description:`, **zero Python**.
  A `code:` factory remains available when custom routing is wanted.
- `ConflictResolver` merges competing specialist answers by priority list with an explicit
  tie-break (`first_by_priority` / `highest_confidence`); pure — no model call, no I/O.
- Capability page: [multi-agent.md](capabilities/multi-agent.md).
- Open: `classify` does not yet stamp `TaskHint(model=…)`, so an easy branch cannot be routed to a
  cheaper model.

> **Durability moved out of P02.** Checkpointing/HITL is now P03 and crash-resume is P11 — see the
> renumber note at the bottom of this file.

### P03 — Checkpointing & HITL (in-flight, 8/9 reconciled)
- `durability: none | checkpoint | workflow` on `AgentSpec`, enforced by the capability gate: an
  engine declaring `durability="none"` fails at **build time** rather than silently downgrading a
  crash-recovery promise to nothing.
- Backend chosen from the environment, not the spec — `InMemorySaver` with no database,
  `AsyncPostgresSaver` when `AGENT_SESSION_STORE_URI` is set. The same YAML runs both ways.
  Schema DDL is opt-in (`agentship doctor` / first boot), never on process start.
- LangGraph's checkpoint **flush mode** deliberately kept OUT of the spec: `durability: checkpoint`
  means "I want crash safety", not a flush-timing knob, so the engine picks `sync` internally and
  the vendor's vocabulary never reaches portable YAML.
- `confirm_writes: true` — side-effecting tools pause via LangGraph `interrupt()` before running;
  the turn returns a resume token with nothing written, and the write fires only on
  `{"approved": true}`. Rejected at build time without `durability: checkpoint`, so a pause is
  never non-durable by accident.
- Capability page: [checkpointing-and-hitl.md](capabilities/checkpointing-and-hitl.md) ·
  [ADR 0003](decisions/0003-langgraph-checkpointer-as-the-durability-substrate.md).
- Open: the `reclaim_mid_flight` conformance cell (a worker dies holding a thread; a second worker
  picks it up).

### P11 — Durable resume (in-flight, 11/13 reconciled)
- `ResumeToken` + `engine.resume` seam; idempotency ledger (`call_once` / `idem_key`) with a
  write-ahead `pending` entry; `ThreadLock` for single ownership of `(tenant, thread)`.
- Capability page: [durable-resume.md](capabilities/durable-resume.md).
- **Open, and the project's most important missing proof:** no integrated test of supervisor +
  checkpoint + mid-run failure + resume yielding identical output; `durable_resume_after_kill` is
  xfail; exactly-once is proven for a single tool call, not across a supervisor dispatch.

### P01 — Engine & LangGraph agent (delivered)
- `LangGraphAgent` behind the `Engine.build` seam (`build_agent(spec)` → `RunnableAgent`) with `run` / `stream` / `resume`.

### P00 — Foundation & contracts (delivered 2026-08-07, panel-scored 9.7/10)
- Vendor-free kernel: core base classes (`RunContext`, `Tool`, the `Engine` ABC), the agent/spec model,
  and the registry. Everything above the kernel is a thin adapter behind these seams.

---

## Note on phase numbers (renumbered 2026-08-23)

Phases were renumbered so that **one number = one feature**. Entries above are being migrated to the
new numbering as each phase's docs are finished; a heading not yet migrated still carries its old
number. The mapping for the headings in this file:

| Old | Was | New |
|---|---|---|
| P02 | Multi-agent & durability | **02** Multi-Agent Supervisors · **03** Checkpointing & HITL · **11** Durable Resume |
| P03 | Tools & MCP | **04** Tools & MCP |
| P04 | Service & security | **06** Service Endpoints · **07** Auth · **08** Tenant Isolation · **09** HTTP Posture & Deploy |
| P05 | Agent gateway | **18** A2A Core · **19** A2A Push |
| P07 | Observability | **05** Observability |

Full crosswalk and the authoritative board: `.spec-dev/STATUS.md`.
