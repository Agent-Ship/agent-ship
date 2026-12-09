# Long-running agents

Start a run that keeps going without holding an HTTP request open, watch where it is, stop it,
and resume it from its last checkpoint — after a stop, a crash, or a restart.

> **Prerequisite:** [durable-resume.md](durable-resume.md). That page makes one turn survive a
> crash; this one gives the turn a lifecycle of its own. Design: [ADR-0011](../decisions/0011-background-runs-on-postgres-with-drain-to-stop.md).

## What you get

- **Background runs.** `POST /v1/tasks` returns `202` with a `pending` handle at once. A worker
  runs the turn; nobody waits on a connection.
- **State saved as it goes.** A `durability: checkpoint` agent checkpoints after every step, as
  it always has. The task row records only the lifecycle: owner, status, attempts, the worker
  holding it.
- **Stop at a safe point.** `:stop` moves a running task to `stopping`; it becomes `stopped` after
  the step in flight finishes and is checkpointed. Nothing is torn in half.
- **Resume from the last checkpoint.** `:resume` continues a `stopped`, `paused` (HITL) or `failed`
  task from where it got to. Finished steps are not run again.
- **Survives a dead worker.** A worker holds each task under a lease it renews. If the worker dies
  (`kill -9`, a crash), the lease lapses and another worker resumes the task.
- **Survives a restart.** On shutdown a worker drains its runs at the next step and puts them back
  to `pending`, so the next worker carries on with them.
- **Tenant-scoped.** Another tenant's task is a 404 on read and a 403 on write.

## How to use it

```bash
# Start
curl -X POST http://127.0.0.1:8000/v1/tasks -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"agent": "researcher", "input": "Survey the literature on X"}'
# → 202 {"id": "9f…", "status": "pending", "session_id": "…", "attempts": 0, …}

# Watch
curl http://127.0.0.1:8000/v1/tasks/9f… -H "X-API-Key: $KEY"
# → {"status": "running", …}  …later  {"status": "completed", "result": "…"}

# Stop after the current step, then pick it up again later
curl -X POST http://127.0.0.1:8000/v1/tasks/9f…:stop   -H "X-API-Key: $KEY"   # → stopping → stopped
curl -X POST "http://127.0.0.1:8000/v1/tasks/9f…:stop?grace=30" -H "X-API-Key: $KEY"  # force after 30 s
curl -X POST http://127.0.0.1:8000/v1/tasks/9f…:resume -H "X-API-Key: $KEY"   # → 202 pending → running

# Watch it: one `status` event per change, until it settles
curl -N http://127.0.0.1:8000/v1/tasks/9f…:events -H "X-API-Key: $KEY"

# Answer a HITL pause
curl -X POST http://127.0.0.1:8000/v1/tasks/9f…:resume -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" -d '{"resume_value": {"approved": true}}'

# End it for good
curl -X POST http://127.0.0.1:8000/v1/tasks/9f…:cancel -H "X-API-Key: $KEY"
```

| Status | Meaning | Next |
|---|---|---|
| `pending` | Waiting for a worker. | `running`; `:stop` → `stopped`; `:cancel` → `cancelled` |
| `running` | A worker holds it under a lease. | `completed`, `failed`, `paused`; `:stop` → `stopping` |
| `stopping` | Stop asked for; finishing the current step. | `stopped` (or `cancelled` after `:cancel`) |
| `stopped` | Stopped at a step boundary. | `:resume` → `pending` |
| `paused` | Waiting on a human (`interrupt`). `interrupt` carries the question. | `:resume` with `resume_value` |
| `failed` | The turn raised. `error` says why. | `:resume` retries from the failed step |
| `completed` / `cancelled` | Final. | — |

`attempts` counts how often a worker picked the task up; more than one means it was resumed.

From Python, the same stop works on any LangGraph turn:

```python
from agentship.errors import RunStopped
from agentship.stop import StopSignal, current_stop

stop = StopSignal()
token = current_stop.set(stop)  # stop.request("stop") from anywhere ends the run
try:  # at its next step boundary
    await agent.run("…", caller=caller, session_id="s1")
except RunStopped:
    ...  # later: await agent.resume(caller=caller, session_id="s1")
finally:
    current_stop.reset(token)
```

## Keeping tasks across restarts

Set `AGENT_SESSION_STORE_URI` and create the table once:

```bash
agentship db upgrade --allow-migrations   # 0003_agent_tasks, beside checkpoints and the ledger
```

Without it, tasks live in memory: fine for development, gone on restart.

`agentship serve` runs a worker inside the API process by default. Set `AGENTSHIP_RUN_TASKS=0`
to keep a process from running tasks, for example when separate worker processes share the same
Postgres table.

## Being told when a task settles

Set `AGENTSHIP_TASK_WEBHOOK_URL` and every task that settles (`stopped`, `paused`, `failed`,
`completed`, `cancelled`) is POSTed there as `{"event": "task.settled", "task": <TaskRef>}`. With
`AGENTSHIP_TASK_WEBHOOK_SECRET` set, each delivery carries `X-AgentShip-Signature: sha256=<hex>`,
the HMAC-SHA256 of the body. The URL is deployment config, never a request field.

## Cleaning up finished tasks

Nothing expires on its own. `agentship db prune` deletes, in one transaction, `completed` and
`cancelled` tasks that ended more than `--older-than` days ago, their sessions' checkpoints
(unless a kept task shares the session) and `done` ledger rows as old. `stopped`, `paused` and
`failed` tasks stay resumable and are never pruned; nor are `pending` ledger rows, which mark a
side effect a crash left unconfirmed. Without `--allow-delete` it only counts:

```bash
agentship db prune --older-than 30                  # would delete … — counts only
agentship db prune --older-than 30 --allow-delete   # run it from cron
```

## What we consume vs. what we build

| Concern | Who does it | Why |
|---|---|---|
| Saving progress per step | **LangGraph checkpointer** (consumed) | ADR-0003. The task row never copies state. |
| Stopping between steps | **LangGraph `RunControl` drain** (consumed) | Finishes the running superstep, checkpoints, stops. |
| A queue several workers share | **Postgres `FOR UPDATE SKIP LOCKED`** (consumed) | No broker to operate. |
| `StopSignal` / `RunStopped` | **We build it** — vendor-free | So no LangGraph type crosses the engine seam. |
| Task lifecycle, leases, recovery | **We build it** — `agentship_service.background` | App logic: ownership, tenancy, who resumes what. |

## Status & limits

🟨 first slice. Proven by `packages/agentship-service/tests/`: `test_v1_tasks_background.py`
(stop mid-run then resume without re-running finished steps, over HTTP), `test_task_worker.py`
(drain on shutdown and hand-over to a new worker; recovery when a lease lapses; and, against real
Postgres, a worker process `SIGKILL`ed mid-step whose task a new process finishes with the
checkpointed step not run again), `test_task_store.py` (the store contract, in memory and on
Postgres), and `agentship-langgraph/tests/test_drain_to_stop.py` (the step-boundary stop).

- **A plain stop waits for the step in flight.** A single long model or tool call is not
  interrupted; the stop lands after it. `:stop?grace=N` cuts the step off after `N` seconds
  instead, and that step runs again on resume. A stop sent through another replica reaches the
  worker on its next heartbeat (every lease/3), so the force can land up to that much late.
- **At-least-once per step after a crash.** The step a dead worker was in is re-run. Side-effecting
  tools are covered by the [idempotency ledger](durable-resume.md); plain tools are not.
- **Webhooks are best-effort.** A delivery is retried, then dropped and logged; a receiver that
  must not miss one reconciles with `GET /v1/tasks`. `:events` is polled from the store, so a
  state shorter than one read (usually `stopping`) can be skipped.
- **LangGraph only.** The echo engine finishes instantly and ignores the signal; ADK (P27) will
  need its own bridge to `StopSignal`.
