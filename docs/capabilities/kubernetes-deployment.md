# Kubernetes deployment

Run AgentShip on any self-hosted Kubernetes cluster — k3s on a VPS, bare metal, `kind`, or a
managed cluster — with zero dependency on AWS, GCP, or Azure managed services.

## What it is

- **Multi-arch container image.** Release tags (`v*`) publish `ghcr.io/agent-ship/agent-ship` for
  `linux/amd64` and `linux/arm64`. The image runs as fixed numeric non-root UID/GID `10001` and
  pre-creates a writable `/data` state volume (`AGENTSHIP_DATA_DIR=/data`).
- **Zero-CRD default Helm chart (`deploy/charts/agentship`).** Installs the API Deployment,
  Service (`:8000`), `/healthz` liveness and `/readyz` readiness probes, inline agent ConfigMap,
  and Secret/existingSecret wiring on any fresh cluster without requiring any operators.
- **Opt-in CNCF integrations.** Enable each layer with a single flag in `values.yaml`:
  - **CloudNativePG (`cnpg.enabled=true`):** provisions a `postgresql.cnpg.io/v1` `Cluster`,
    wires `<release>-pg-app` (`uri`) into `AGENT_SESSION_STORE_URI`, and runs a Helm hook Job
    executing `agentship db upgrade --allow-migrations`.
  - **OpenTelemetry Collector & Prometheus (`otelCollector.enabled=true`,
    `metrics.serviceMonitor.enabled=true`):** deploys an in-cluster OTel Collector (`:4318` HTTP /
    `:4317` gRPC / `:8889` Prometheus), automatically sets `AGENTSHIP_OTEL_EXPORTERS=otlp` and
    `OTEL_EXPORTER_OTLP_ENDPOINT` on every AgentShip pod, and renders an optional `ServiceMonitor`.
  - **kagent BYO contract (`kagent.enabled=true`):** satisfies kagent's bring-your-own-agent
    contract (public A2A discovery + JSON-RPC, unauthenticated `/readyz`, writable `/data`) and
    renders an optional `kagent.dev/v1alpha1` BYO `Agent` resource.

```mermaid
flowchart LR
    Client["Client / agentgateway / kagent"] -->|HTTP :8000| SVC["Service: agentship"]
    SVC --> API["Deployment: agentship\n(/v1, /a2a, /readyz)"]
    API -->|checkpoints| PG[("CloudNativePG\nor external Postgres")]
    MIG["Hook Job: migrate\nagentship db upgrade"] -->|DDL| PG
    API -->|OTLP/HTTP :4318| OTEL["OTel Collector"]
    API -.->|AGENTSHIP_DATA_DIR| DATA[("/data PVC or emptyDir")]
```

## How to use it

### 1. Quickstart on k3s or kind (zero external dependencies)

```bash
helm install agentship deploy/charts/agentship \
  --set-string 'auth.apiKeys=[{"key":"dev","user":"dev","tenant":"default","scopes":["*"]}]' \
  --set otelCollector.enabled=true
```

Verify readiness and invoke an agent:

```bash
kubectl port-forward svc/agentship 8000:8000
curl http://127.0.0.1:8000/readyz
curl -X POST http://127.0.0.1:8000/v1/agents/hello:invoke \
  -H "Authorization: Bearer dev" \
  -H "Content-Type: application/json" \
  -d '{"input":"hello"}'
```

### 2. Production durability with CloudNativePG

With the [CloudNativePG](https://cloudnative-pg.io/) operator installed in your cluster:

```bash
helm install agentship deploy/charts/agentship \
  --set auth.existingSecret=agentship-api-keys \
  --set agents.allowInMemoryDurability=false \
  --set cnpg.enabled=true \
  --set cnpg.instances=3 \
  --set otelCollector.enabled=true \
  --set persistence.enabled=true
```

The chart creates the Postgres `Cluster`, injects its generated `<release>-pg-app` secret into
`AGENT_SESSION_STORE_URI`, and runs `agentship db upgrade --allow-migrations` via a Helm hook Job
before upgrades roll out.

### 3. Fronting with agentgateway

The chart exposes port `8000` on `Service/<release>-agentship`, matching the backend target in
`deploy/agentgateway/config.yaml`. Set `auth.provider=forwarded` and `auth.trustForwardedFrom`
when placing agentgateway in front of AgentShip (full gateway chart wiring is tracked in #110 and
#111).

## Status & limits

- **Verified in CI:** `.github/workflows/helm-smoke.yml` lints the chart, renders all option
  profiles, installs into a live `kind` cluster, invokes `/v1/agents/hello:invoke`, checks
  `/readyz` and `/.well-known/agents.json`, and verifies spans reach the in-cluster OTel Collector.
- **Background worker autoscaling (KEDA):** Enable `worker.enabled=true` and `keda.enabled=true`
  with `metrics.serviceMonitor.enabled=true` to render a `keda.sh/v1alpha1` `ScaledObject` that
  scales the worker Deployment from `0` to `keda.maxReplicaCount` on `agentship_tasks_pending`
  scraped from `GET /metrics`. Multi-pod Postgres task draining activates once the `/v1/tasks`
  background worker stack (#102) merges.
