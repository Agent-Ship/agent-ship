# 0007 — Long-running agents: background tasks on Postgres, stop by draining, resume from the checkpoint

**Status:** proposed · **Scope:** P11 (durable resume) → the `/v1/tasks` executor; issue #34

## Context

Every agent turn today lives inside one HTTP request. A turn that takes twenty minutes holds a
connection for twenty minutes, dies with any proxy timeout or process restart, and cannot be stopped
except by killing the process. Issue #34 asks for the opposite: *let a long run keep going, keep
storing its state as it goes, let a user stop it, and resume it from where it got to* — including
after a crash or a restart, and with its status visible over the API.

Half of this already exists. ADR-0003 made LangGraph's checkpointer the durability substrate: a
`durability: checkpoint` agent saves its state after every step to Postgres, and
`agent.resume(session_id=...)` continues from the last checkpoint after a crash (proven across a
real `SIGKILL` in `test_crash_recovery_postgres.py`). What is missing is everything *around* the
turn: something that runs it without a request attached, records who owns it and where it is,
asks it to stop at a safe point, and notices when the process running it has died.

The same need is recognised outside the project. The *Always-On Agents* survey
([arXiv:2606.30306](https://arxiv.org/abs/2606.30306)) treats long-lived agents as persistent-state
systems and finds the literature strong on accumulating state and weak on *recovering and
governing* it — task ledgers, ownership, rollback. LangGraph's own
[persistence](https://docs.langchain.com/oss/python/langgraph/persistence) and
[fault-tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance#graceful-shutdown)
docs describe the two primitives we need — per-step checkpoints, and (since `langgraph 1.2`)
cooperative *drain* via `RunControl`, which stops a run after its current superstep and leaves a
resumable checkpoint — but leave the run lifecycle to the application or to their hosted Agent
Server. Google ADK's long-running-agent guidance (linked from #34) frames the same goal: pause, resume,
and never lose context.


### Options considered

| Option | What it is | Why not / why |
|---|---|---|
| **Temporal** (or Restate, DBOS) as the workflow engine | A durable-execution engine that owns retries, timers, and history. | The strongest semantics, and the right tool for `durability: workflow` (reserved in the spec since ADR-0003). But it is a second state store beside the checkpointer, a service to operate, and every agent step would have to become an activity — a rewrite of the engine boundary for a guarantee LangGraph's checkpoints already give per step. Deferred, not rejected: see follow-up issues. |
| **Celery / Arq / RQ** on Redis | A job queue. | Adds a broker for one table's worth of state, and knows nothing about checkpoints: "resume" would still be ours to build. |
| **LangGraph Agent Server** (LangSmith Deployment) | LangChain's hosted runs/threads/cancel API. | Exactly the API shape we want, but self-hosting it in production is a licensed product, it ties the run lifecycle to one engine, and the ADK engine (P27) could never sit behind it. Its *API shape* is borrowed (`runs` with status, cancel, resume on a thread). |
| **Postgres task table + in-process worker, LangGraph drain for stop** (chosen) | A small `agent_tasks` table next to the checkpoints, claimed with `FOR UPDATE SKIP LOCKED`; a worker runs the turn under a renewable lease; stop is LangGraph's drain. | No new infrastructure — the database is already the durability substrate. Every hard part is consumed: checkpoints and drain from LangGraph, the queue discipline from Postgres. What we build is the lifecycle, which no library knows. |

## Decision

**Run long turns as background tasks on the existing `/v1/tasks` surface, stored in Postgres,
stopped by LangGraph's cooperative drain, resumed from the checkpoint.**

What we **consume**:

- **LangGraph checkpointer** (ADR-0003) — the agent's progress. The task row never copies state.
- **LangGraph `RunControl` / `GraphDrained`** (`langgraph>=1.2`) — the stop. A drained run
  finishes the step it is in, checkpoints it, and stops before the next one; nothing is torn.
- **Postgres `FOR UPDATE SKIP LOCKED`** — the queue. Several workers poll one table and never
  claim the same row, the pattern `procrastinate` and `pgqueuer` are built on.

What we **build**, deliberately small:

1. **`agentship.stop.StopSignal`** — the vendor-free stop request, carried in a context variable
   so neither `RunnableAgent.run` nor the `Engine` interface changes shape. The LangGraph engine
   bridges it to `RunControl` and turns `GraphDrained` into `agentship.errors.RunStopped`, so no
   LangGraph type crosses the seam. An engine that cannot stop between steps simply ignores it.
2. **`agent_tasks` table + `TaskStore`** (in-memory for dev, Postgres for deployments, chosen by
   the same `AGENT_SESSION_STORE_URI` as the checkpointer and the tool ledger, so a task and the
   checkpoints it resumes from can never live in different places). Migration `0003_agent_tasks`,
   gated behind `agentship db upgrade --allow-migrations` like every other DDL.
3. **`TaskWorker`** — claims a task, runs the turn as the caller who created it, renews a **lease**
   while it runs, and writes the outcome. A lapsed lease means the worker died: any worker
   re-claims the task in `resume` mode. On shutdown (SIGTERM) it drains its runs and puts them back
   to `pending`, so a restart hands runs over rather than losing or restarting them.
4. **The HTTP verbs** — `POST /v1/tasks` (202), `GET /v1/tasks/{id}`, `:stop`, `:resume`,
   `:cancel`, all tenant-guarded exactly as the P04 skeleton they replace.

And hold three lines:

- **Stop is never a kill.** `:stop` waits for the step boundary. A hard cancel would leave a tool
  half-run; the idempotency ledger makes that survivable, but it should be the exception (lost
  worker), not the user-facing verb.
- **A lost non-durable run fails, it is not re-run.** Without checkpoints there is no "where it
  got to"; running it again from the top could repeat side effects.
- **No new spec field.** Being runnable in the background is a property of the service, not of an
  agent; resumability already has its field (`durability: checkpoint`).

## Consequence

**Bought:** a long run is decoupled from the request that started it, stoppable at a safe point,
resumable after a stop, a crash, or a restart, and visible over the API — on infrastructure the
project already requires, with roughly one table and one worker class of new code. The headline is
proven against real Postgres: a worker process is `SIGKILL`ed mid-step, a new process re-claims the
task when the lease lapses, and the checkpointed step does not run again.

**Cost:** the worker is in-process by default, so the API and the runs share a process unless an
operator splits them with `AGENTSHIP_RUN_TASKS`. Stop is only as fine-grained as a LangGraph
superstep: a single long model call or tool call is not interrupted. A step interrupted by a lost
worker is re-run (at-least-once per step); side-effecting tools are protected by the existing
ledger, plain tools are not. Polling, not push, is the status channel for now.

**Do not break:** the task row must not carry agent state — the checkpoint thread is the single
source of truth, and a second copy would drift. Transitions must stay conditional updates in the
database, so two replicas cannot both win a race. And `RunStopped` must stay the only thing the
engine raises for a drain: letting `GraphDrained` cross the seam puts a LangGraph type into the
contract the ADK engine has to honour.
