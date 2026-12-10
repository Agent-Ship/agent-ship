"""Background tasks: start a long run, watch it, stop it, resume it — tenant-scoped.

``POST /v1/tasks`` returns ``202`` with a ``pending`` handle and never waits for the turn; a
:class:`~agentship_service.background.TaskWorker` runs it. ``GET /v1/tasks/{id}`` shows where it
is, and ``GET /v1/tasks/{id}:events`` streams it as Server-Sent Events. ``:stop`` asks the run to
stop after the step it is in (its progress is already checkpointed); ``:resume`` continues it from
there; ``:cancel`` ends it for good.

Tenant isolation is unchanged from the skeleton this replaces: every task is stamped with the
creating caller's tenant and every read or write runs ``guard_tenant``, so another tenant's task is
hidden as 404 on a read and refused as 403 on a write.
"""

from __future__ import annotations

import asyncio

from agentship.auth import authorize
from agentship.context import Caller
from agentship.errors import CapabilityError
from agentship.tenancy import current_tenant_id, guard_tenant
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sse_starlette.sse import EventSourceResponse

from ..background import RESUMABLE, TERMINAL, TaskRecord, TaskStore, TaskWorker
from ..middleware import get_caller
from ..models.v1 import TaskCreateRequest, TaskRef, TaskResumeRequest
from ._common import get_agents, resolve_agent

router = APIRouter(prefix="/v1/tasks", tags=["tasks"])

#: Where a task rests until someone acts on it; an event stream ends once one is reached.
SETTLED = TERMINAL | RESUMABLE


def get_tasks(request: Request) -> TaskStore:
    """FastAPI dependency: the :class:`TaskStore` mounted on the app."""
    return request.app.state.tasks


def _worker(request: Request) -> TaskWorker | None:
    """The in-process worker, when the app runs one (its lifespan started it)."""
    return getattr(request.app.state, "task_worker", None)


def task_ref(record: TaskRecord) -> TaskRef:
    """The wire view of a task row — never its owner's identity or scopes."""
    return TaskRef(
        id=record.id,
        status=record.status,
        agent=record.agent,
        session_id=record.session_id,
        resume_token=record.resume_token,
        result=record.result,
        interrupt=record.interrupt,
        error=record.error,
        attempts=record.attempts,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


async def _guarded(store: TaskStore, task_id: str) -> TaskRecord:
    """Return a task only if the current tenant owns it (404 if unknown, tenant rules otherwise)."""
    record = await store.get(task_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"no task {task_id!r}")
    guard_tenant(record.tenant_id)
    return record


def _settled(request: Request, record: TaskRecord) -> None:
    """Hand a task this request settled (a pending stop or cancel) to the app's webhook, if any."""
    webhook = getattr(request.app.state, "task_webhook", None)
    if webhook is not None and record.status in SETTLED:
        webhook.notify(record)


def _conflict(record: TaskRecord, verb: str) -> HTTPException:
    return HTTPException(
        status_code=409, detail=f"task {record.id!r} is {record.status}; it cannot be {verb}"
    )


@router.post("", response_model=TaskRef, status_code=status.HTTP_202_ACCEPTED)
async def create_task(
    body: TaskCreateRequest,
    request: Request,
    caller: Caller = Depends(get_caller),
    store: TaskStore = Depends(get_tasks),
) -> TaskRef:
    """Enqueue a background run for the caller's tenant and return its handle (202 Accepted).

    Requires ``agent:{agent}:invoke`` — enqueuing a run is an invocation. The task runs as the
    caller who created it; no client-supplied identity can widen that.
    """
    authorize(caller, agent=body.agent, verb="invoke")
    record = TaskRecord.new(caller, body.agent, body.input, body.session_id)
    record.tenant_id = current_tenant_id()
    await store.create(record)
    if (worker := _worker(request)) is not None:
        worker.wake()
    return task_ref(record)


@router.get("", response_model=list[TaskRef])
async def list_tasks(
    _caller: Caller = Depends(get_caller),
    store: TaskStore = Depends(get_tasks),
) -> list[TaskRef]:
    """List the tasks owned by the caller's tenant (never another tenant's)."""
    return [task_ref(r) for r in await store.for_tenant(current_tenant_id())]


@router.get("/{task_id}:events")
async def task_events(
    task_id: str,
    request: Request,
    _caller: Caller = Depends(get_caller),
    store: TaskStore = Depends(get_tasks),
) -> EventSourceResponse:
    """Stream a task as Server-Sent ``status`` events until it settles, instead of polling.

    Each event's data is the task's :class:`TaskRef`. The first is sent at once; another follows
    whenever anything a client can see changes (a lease renewal alone is not a change); a state
    shorter than one read of the store may be skipped, never a settled one. The stream
    ends after the event for a settled status — ``stopped``, ``paused``, ``failed``, ``completed``
    or ``cancelled``; after a ``:resume``, open it again. It reads the shared store, so it follows
    a task whichever replica runs it. Declared before ``/{task_id}``, which would otherwise match.
    """
    record = await _guarded(store, task_id)
    interval: float = getattr(request.app.state, "task_event_interval", 0.5)

    async def frames():
        """Yield one ``status`` event per visible change; stop once the task settles."""
        current: TaskRecord | None = record
        last: dict | None = None
        while current is not None:
            ref = task_ref(current)
            seen = ref.model_dump(exclude={"updated_at"})
            if seen != last:
                last = seen
                yield {"event": "status", "data": ref.model_dump_json()}
            if current.status in SETTLED:
                return
            await asyncio.sleep(interval)
            current = await store.get(task_id)

    return EventSourceResponse(frames())


@router.get("/{task_id}", response_model=TaskRef)
async def get_task(
    task_id: str,
    _caller: Caller = Depends(get_caller),
    store: TaskStore = Depends(get_tasks),
) -> TaskRef:
    """Return one task the caller's tenant owns (404 if unknown or owned by another tenant)."""
    return task_ref(await _guarded(store, task_id))


@router.post("/{task_id}:stop", response_model=TaskRef)
async def stop_task(
    task_id: str,
    request: Request,
    grace: float | None = Query(
        default=None,
        ge=0,
        description="Seconds to wait for a step boundary before force-stopping mid-step.",
    ),
    caller: Caller = Depends(get_caller),
    store: TaskStore = Depends(get_tasks),
) -> TaskRef:
    """Stop a task after the step it is running; ``:resume`` continues it from there.

    A pending task stops at once. A running one moves to ``stopping`` and becomes ``stopped`` when
    its worker reaches the next step boundary — the step in flight is finished and checkpointed,
    never torn in half. With ``?grace=N``, a step still running ``N`` seconds later is cut off
    instead: the task ends ``stopped`` with an ``error`` saying so, and ``:resume`` runs that step
    again from the last checkpoint. 409 for a task that has already ended.
    """
    record = await _guarded(store, task_id)
    authorize(caller, agent=record.agent, verb="invoke")
    updated = await store.request_stop(task_id, grace=grace)
    if updated is None:
        raise _conflict(record, "stopped")
    if (worker := _worker(request)) is not None:
        worker.notify_stop(task_id, grace=grace)
    _settled(request, updated)
    return task_ref(updated)


@router.post("/{task_id}:resume", response_model=TaskRef, status_code=status.HTTP_202_ACCEPTED)
async def resume_task(
    task_id: str,
    request: Request,
    body: TaskResumeRequest | None = None,
    caller: Caller = Depends(get_caller),
    store: TaskStore = Depends(get_tasks),
) -> TaskRef:
    """Queue a stopped, paused or failed task to continue from its last checkpoint (202).

    Only a ``durability: checkpoint`` agent has a checkpoint to continue from; any other is a 400,
    never a silent restart from the top.
    """
    record = await _guarded(store, task_id)
    authorize(caller, agent=record.agent, verb="invoke")
    agent = resolve_agent(get_agents(request), record.agent)
    if agent.spec.durability == "none":
        raise CapabilityError(
            f"agent {record.agent!r} does not declare `durability: checkpoint`, so its tasks "
            f"cannot be resumed"
        )
    updated = await store.request_resume(task_id, body.resume_value if body else None)
    if updated is None:
        raise _conflict(record, "resumed")
    if (worker := _worker(request)) is not None:
        worker.wake()
    return task_ref(updated)


@router.post("/{task_id}:cancel", response_model=TaskRef)
async def cancel_task(
    task_id: str,
    request: Request,
    _caller: Caller = Depends(get_caller),
    store: TaskStore = Depends(get_tasks),
) -> TaskRef:
    """Cancel a task for good (403 if it belongs to another tenant, 409 if it already ended).

    A running task is stopped at its next step boundary, like ``:stop``, but ends ``cancelled``
    and cannot be resumed.
    """
    record = await _guarded(store, task_id)
    if record.status in TERMINAL:
        raise _conflict(record, "cancelled")
    updated = await store.request_stop(task_id, cancel=True) or await store.cancel_idle(task_id)
    if updated is None:
        raise _conflict(record, "cancelled")
    if updated.status == "stopping" and (worker := _worker(request)) is not None:
        worker.notify_stop(task_id)
    _settled(request, updated)
    return task_ref(updated)
