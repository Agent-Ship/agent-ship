# 0010 — Self-hosted, CNCF-first: integrate the platform, build the runtime, memory and evals

**Status:** accepted · **Scope:** releases 0.1.0 – 0.4.0

## Context

By late 2026 the agent stack had standardised around AgentShip. MCP, A2A, agentgateway and Agent
Skills sit in the Linux Foundation's Agentic AI Foundation. kagent hosts any container that speaks
A2A on Kubernetes, with gVisor or microVM sandboxes. AWS AgentCore sells long and short sessions,
memory and sandboxes as a managed service.

AgentShip already speaks the protocols (MCP, A2A, Agent Cards, Skills, OpenTelemetry), but ships
one Dockerfile and a Railway guide, runs every turn inside an HTTP request, and has no evals,
experiments, sandbox, long-term memory or agent-generated UI. HealthLogue is its production user
and was paused waiting for direction.

Two constraints decide the shape of the answer:

- **Full control of infrastructure.** AgentCore is too expensive, and managed cloud agent services
  tie the runtime to one vendor. Everything must run on any Kubernetes, from k3s on a VPS to bare
  metal, with nothing billed per session.
- **Integrate, don't reinvent** ([0001](0001-integrate-not-invent.md)). Gateways, sandboxes,
  scaling, Postgres operations and identity are maintained elsewhere, mostly by CNCF projects.

## Decision

AgentShip is the agent runtime you host yourself. It **builds** the parts that are about agents:
durable runs, memory that stays correct over months, evals and experiments, and controlled
learning from traces. It **integrates** CNCF and Linux Foundation projects for everything else, and
takes no dependency on AWS, GCP or Azure services.

| Area | Build in AgentShip | Integrate | Release |
|---|---|---|---|
| Long-running agents | Background `/v1/tasks`: start, status, stop at a step boundary, resume from the last checkpoint, crash recovery | LangGraph checkpoints, KEDA to scale workers | 0.1.0 |
| Hosting on Kubernetes | Container image and Helm chart; kagent "bring your own agent" contract (A2A endpoint, readiness, state on `/data`) | Helm, CloudNativePG, OpenTelemetry Collector, Prometheus, kagent | 0.1.0 |
| A2A gateway | Chart wiring, auth and routing between agents | agentgateway (A2A), Keycloak (OIDC), cert-manager (mTLS) | 0.2.0 |
| MCP gateway | All MCP traffic through one endpoint, per-tenant tool permissions | agentgateway (MCP mode) | 0.2.0 |
| Sandboxing | One `sandbox:` seam, one sandbox per member | kubernetes-sigs/agent-sandbox, gVisor or Kata, Kyverno, Cilium | 0.2.0 |
| Agent-generated UI | Agents emit A2UI; Studio and channels render A2UI and MCP Apps results | A2UI renderer and SDKs, MCP Apps | 0.2.0 |
| Traces and evals | OpenTelemetry GenAI conventions; `agentship eval`; experiments that score team variants against a baseline | Kitaru (trace analysis, replay), Argo Workflows (batch runs), Jaeger | 0.3.0 |
| Long-term memory | A memory port: store, recall and fact extraction across sessions, scoped per user and tenant | Postgres with pgvector | 0.3.0 |
| Longitudinal memory | Bitemporal records (valid time and recorded time), corrections, stopped treatments, superseded values, and a memory eval for stale answers | — (from the HL-LongMem research) | 0.4.0 |
| Continual learning | Traces to datasets, an eval gate, human approval, promotion and rollback | Kitaru, DSPy/GEPA, Argo Workflows, OPA, Argo CD | 0.4.0 |
| Later | — | SPIFFE/SPIRE, KServe with vLLM, kagent registration, Dapr only if the Postgres queue is outgrown | — |

Outside the CNCF but still open source: LiteLLM for model access and spend caps, gVisor, Kata
Containers, A2UI and pgvector.

Each release ships with what HealthLogue needs next: background runs replace its own
background-thread workaround, A2UI replaces UI-block JSON inside text answers, and longitudinal
memory is the product edge for medication and condition histories. Evals land before learning,
because a change cannot be promoted safely until something can score it.

The GitHub milestones `0.1.0` – `0.4.0` and one issue per row track this plan.

## Consequence

- AgentShip stops competing with kagent, agentgateway and AgentCore on hosting, gateways and
  sandbox isolation. It runs inside them, and the Helm chart is the reference deployment.
- Every row that integrates must stay behind an AgentShip seam, so a project can be swapped (for
  example agentgateway for another gateway, or gVisor for Kata) without changing agent specs.
- Studio and voice polish leave 0.1.0 for a later milestone.
- A row is done when its capability page, changelog entry and, where an engine claims it, a
  conformance cell land. A roadmap row is not a capability claim.
