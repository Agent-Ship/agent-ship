### Added
- **Prometheus task metrics (`GET /metrics`) and KEDA worker `ScaledObject`.** `agentship-service`
  now serves an unauthenticated Prometheus text-format `GET /metrics` endpoint exposing
  `agentship_tasks_pending`, `agentship_tasks_running`, and `agentship_agents_loaded` (supporting
  both sync and async task stores). The Helm chart adds an opt-in `keda.sh/v1alpha1` `ScaledObject`
  (`worker.enabled=true`, `keda.enabled=true`) to scale background workers from zero on queued tasks.
- **Kubernetes deployment capability page and `kind` CI smoke test.** Added
  `docs/capabilities/kubernetes-deployment.md` and `.github/workflows/helm-smoke.yml`, which lints
  and renders every chart profile and installs `deploy/charts/agentship` into a live `kind` cluster
  to verify `/healthz`, `/readyz`, A2A discovery, `/v1` invoke, and OTLP trace delivery to the
  in-cluster OpenTelemetry Collector.
- **Public `GET /readyz` probe and kagent BYO agent contract.** `agentship-service` now serves
  an unauthenticated `GET /readyz` readiness probe verifying the loaded agent registry and
  `AGENTSHIP_DATA_DIR` writability (returning `503` when unwritable). The Helm chart points
  readiness probes at `/readyz` by default and adds an opt-in `kagent.dev/v1alpha1` BYO `Agent`
  template (`kagent.enabled=true`).
- **Generic `otlp` exporter, in-cluster OpenTelemetry Collector, and Prometheus `ServiceMonitor`.**
  `agentship-observability` now registers an `"otlp"` exporter reading standard
  `OTEL_EXPORTER_OTLP_ENDPOINT` / `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` / `OTEL_EXPORTER_OTLP_HEADERS`
  env vars. The Helm chart adds an opt-in in-cluster OTel Collector (`otelCollector.enabled=true`)
  that wires `AGENTSHIP_OTEL_EXPORTERS=otlp` automatically, plus an opt-in Prometheus Operator
  `ServiceMonitor` (`metrics.serviceMonitor.enabled=true`).
- **CloudNativePG `Cluster` and migrations Job in the Helm chart.** Setting `cnpg.enabled=true`
  provisions a CNCF CloudNativePG Postgres cluster and wires its generated `<release>-pg-app`
  secret into `AGENT_SESSION_STORE_URI`. A Helm hook Job (`migrations.enabled=true`) runs
  `agentship db upgrade --allow-migrations` automatically whenever CNPG or an external Postgres
  secret is configured.
- **Core Helm chart for self-hosted Kubernetes (`deploy/charts/agentship`).** Deploys the
  AgentShip API Deployment, optional background-task worker Deployment (`AGENTSHIP_RUN_TASKS`),
  Service, liveness/readiness probes, inline agent ConfigMap, Secret/existingSecret wiring, and
  optional `/data` PVC under non-root read-only-rootfs security contexts — with zero cloud vendor
  dependencies.
- **Multi-arch container image publishing to GHCR on `v*` tags.** `.github/workflows/container.yml`
  builds and pushes `ghcr.io/agent-ship/agent-ship` for `linux/amd64` and `linux/arm64` on release
  tags (and dry-run builds `linux/amd64` on PRs touching `Dockerfile` or `packages/`). `Dockerfile`
  now runs under numeric non-root UID/GID `10001` (for Kubernetes `runAsNonRoot: true`), pre-creates
  a writable `/data` volume (`AGENTSHIP_DATA_DIR=/data`), and carries OCI metadata labels.
