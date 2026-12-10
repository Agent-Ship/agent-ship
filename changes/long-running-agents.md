### Added
- **A run can be asked to stop at its next safe boundary.** `agentship.stop.StopSignal`, carried
  in the `current_stop` context variable, is how a caller outside a turn (a task worker, a
  shutdown handler, an HTTP `:stop`) asks it to stop. Nothing is cancelled: an engine that
  supports it finishes the step in flight, checkpoints it, and raises the new
  `agentship.errors.RunStopped`, and `agent.resume(session_id=...)` continues from there. An engine
  that cannot stop between steps ignores the signal. Neither `RunnableAgent.run` nor `Engine`
  changes shape. First layer of long-running agents (#34).

- **A LangGraph turn stops at a step boundary when asked.** The engine bridges
  `agentship.stop.current_stop` to LangGraph's `RunControl.request_drain()`: the superstep in
  flight finishes and is checkpointed, then the graph's `GraphDrained` is raised as
  `RunStopped`, and `agent.resume(session_id=...)` runs only the steps that are left. A turn with
  no signal set runs exactly as before. `agentship-langgraph` now needs `langgraph>=1.2` (for
  `RunControl`).
- **A task's lifecycle has a store of its own.** `agentship_service.background` adds
  `TaskRecord` (owner, status, mode, lease holder, outcome) and the `TaskStore` contract that
  every lifecycle transition goes through — claim, heartbeat, finish, stop, resume, cancel — each
  one conditional so two racing writers cannot both win, plus `InMemoryTaskStore`. A claim of a
  task whose lease lapsed hands it out in `resume` mode, so a dead worker's run continues from
  its checkpoint. Statuses gain `stopping`, `stopped` and `paused`. Not yet wired to `/v1/tasks`.
- **Task rows survive a restart and are shared by every worker.** `PostgresTaskStore` keeps tasks
  in a new `agent_tasks` table beside the checkpoints, created by the gated migration
  `0003_agent_tasks` (`agentship db upgrade --allow-migrations`), never on boot. A claim is one
  `UPDATE … WHERE id = (SELECT … FOR UPDATE SKIP LOCKED)`, so several workers poll one table and
  no row is claimed twice. `open_task_store(AGENT_SESSION_STORE_URI)` picks it whenever the
  checkpointer is Postgres, so a task and the checkpoints it resumes from live in one place.
- **A worker runs background tasks, and a lost worker's task is resumed, not restarted.**
  `TaskWorker` claims tasks from a `TaskStore`, runs each turn under a `StopSignal`, renews its
  lease while the turn runs, and writes the outcome: `completed`, `paused` (a HITL interrupt),
  `stopped`, `cancelled` or `failed`. A task whose worker is `SIGKILL`ed is picked up by another
  once the lease lapses and continues from its last checkpoint; a worker shutting down drains its
  runs at the next step and requeues them. A lost run of an agent without checkpoints fails
  rather than running again from the top.
- **Long-running agents over HTTP: start a run in the background, stop it, resume it.**
  `/v1/tasks` — until now a skeleton that stored tasks and never ran them — is an executor.
  `POST /v1/tasks` returns `202` at once and a `TaskWorker` started in the app lifespan runs the
  turn; `GET /v1/tasks/{id}` shows its status; `:stop` stops it after the step in flight; `:resume`
  continues a stopped, paused or failed task from its last checkpoint; `:cancel` ends it for good.
  Tasks live in Postgres when `AGENT_SESSION_STORE_URI` is set, in memory otherwise.
  `AGENTSHIP_RUN_TASKS=0` keeps an API process from running tasks itself.

- **Long-running agents are documented.** [Long-running agents](capabilities/long-running-agents.md)
  covers the task lifecycle, the `/v1/tasks` verbs, what a stop and a crash guarantee, and the
  limits of this first slice; [ADR-0011](decisions/0011-background-runs-on-postgres-with-drain-to-stop.md)
  records why tasks live in Postgres beside the checkpoints and stop by draining rather than
  adopting Temporal, Celery or LangGraph's Agent Server.
- **Follow a background task without polling.** `GET /v1/tasks/{id}:events` streams the task as
  Server-Sent `status` events, one per visible change, each carrying its `TaskRef`, and ends once
  the task settles (`stopped`, `paused`, `failed`, `completed`, `cancelled`). It reads the shared
  task store, so it follows a task whichever replica runs it. Webhooks are next (#96).
- **Be told when a background task settles.** With `AGENTSHIP_TASK_WEBHOOK_URL` set, every task
  that settles — by its worker or by a `:stop`/`:cancel` request — is POSTed there as
  `{"event": "task.settled", "task": <TaskRef>}`, signed `X-AgentShip-Signature: sha256=<hex>`
  (HMAC-SHA256) when `AGENTSHIP_TASK_WEBHOOK_SECRET` is set. A failed delivery is retried with
  backoff, then dropped and logged; it never delays or fails the task (#96).
- **Force-stop a background task that will not reach a step boundary.** `:stop?grace=N` drains
  like a plain `:stop`, but a step still running `N` seconds later is cancelled: the task ends
  `stopped` (or `cancelled`) with an `error` saying so, and `:resume` runs the interrupted step
  again from the last checkpoint. The deadline is kept on the task row, so a stop sent through any
  replica is enforced by whichever one runs the task. Postgres deployments need migration
  `0004_agent_tasks_stop_deadline` (`agentship db upgrade --allow-migrations`) (#95).
- **`agentship db prune --older-than DAYS`** deletes what finished background tasks leave behind:
  `completed`/`cancelled` task rows older than the cutoff, their sessions' checkpoints (unless a
  kept task shares the session) and settled (`done`) ledger rows as old, in one transaction.
  Resumable tasks and `pending` ledger rows are never deleted. It only counts unless
  `--allow-delete` is passed (#99).

### Changed
- `TaskRef` gained `interrupt`, `error`, `attempts`, `created_at` and `updated_at`, and
  `TaskStatus` gained `stopping`, `stopped` and `paused`. `:cancel` of a task that already
  completed is now a 409 instead of overwriting its outcome.
