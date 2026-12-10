"""The task worker: claims tasks, runs their turns under a renewed lease, and writes outcomes."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from agentship.errors import ResumeError, RunStopped
from agentship.stop import StopSignal, current_stop

from .store import RESUMABLE, TERMINAL, TaskRecord, TaskStore, to_jsonable

if TYPE_CHECKING:
    from ..registry import AgentRegistry

_log = logging.getLogger("agentship.service.tasks")


class TaskWorker:
    """Claims tasks from a :class:`TaskStore` and runs up to ``max_concurrency`` turns at once.

    Renews each task's lease while it runs; another worker resumes a task whose lease lapsed.
    """

    def __init__(
        self,
        store: TaskStore,
        agents: AgentRegistry,
        *,
        worker_id: str | None = None,
        lease_seconds: float = 30.0,
        poll_interval: float = 1.0,
        max_concurrency: int = 4,
        shutdown_grace: float = 25.0,
        on_settled: Callable[[TaskRecord], None] | None = None,
    ) -> None:
        """Bind the store and agents; nothing starts until :meth:`start`.

        ``on_settled`` (non-blocking) gets every task this worker settles.
        """
        self.store = store
        self.agents = agents
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:12]}"
        self.lease_seconds = lease_seconds
        self.poll_interval = poll_interval
        self.shutdown_grace = shutdown_grace
        self.on_settled = on_settled
        self._slots = asyncio.Semaphore(max_concurrency)
        self._wake = asyncio.Event()
        self._loop_task: asyncio.Task | None = None
        self._running: dict[str, tuple[asyncio.Task, StopSignal]] = {}
        self._closing = False
        #: Force-stop timers of running tasks, and the tasks whose timer fired.
        self._force_timers: dict[str, asyncio.TimerHandle] = {}
        self._forced: set[str] = set()

    async def start(self) -> None:
        """Start the claim loop."""
        self._loop_task = asyncio.create_task(self._loop(), name=f"{self.worker_id}-claim")

    def wake(self) -> None:
        """Look for work now rather than at the next poll (called when a task is enqueued)."""
        self._wake.set()

    def notify_stop(self, task_id: str, grace: float | None = None) -> None:
        """Stop a task this worker runs; with ``grace``, force it if still mid-step after that."""
        entry = self._running.get(task_id)
        if entry is not None:
            entry[1].request("stop")
            if grace is not None:
                self._arm_force(task_id, time.time() + grace)

    def _arm_force(self, task_id: str, deadline: float) -> None:
        """Cancel ``task_id``'s turn at ``deadline`` (epoch seconds) unless it ends first."""
        if task_id not in self._running or task_id in self._force_timers:
            return
        delay = max(0.0, deadline - time.time())
        loop = asyncio.get_running_loop()
        self._force_timers[task_id] = loop.call_later(delay, self._force, task_id)

    def _force(self, task_id: str) -> None:
        entry = self._running.get(task_id)
        if entry is not None:
            _log.warning("task %s reached no step boundary in its grace period; forcing", task_id)
            self._forced.add(task_id)
            entry[0].cancel()

    async def aclose(self) -> None:
        """Shut down: drain each turn at its next step and requeue it as ``pending``.

        A turn still mid-step after ``shutdown_grace`` is cancelled; another worker resumes it.
        """
        self._closing = True
        if self._loop_task is not None:
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
        for _task, signal in self._running.values():
            signal.request("shutdown")
        tasks = [task for task, _ in self._running.values()]
        if tasks:
            _done, pending = await asyncio.wait(tasks, timeout=self.shutdown_grace)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.wait(pending)

    async def run_once(self) -> bool:
        """Claim and start one task if a slot and a task are free; return whether one started."""
        if self._closing or self._slots.locked():
            return False
        record = await self.store.claim(self.worker_id, self.lease_seconds)
        if record is None:
            return False
        await self._slots.acquire()
        signal = StopSignal()
        task = asyncio.create_task(self._execute(record, signal), name=f"task-{record.id}")
        self._running[record.id] = (task, signal)
        return True

    async def _loop(self) -> None:
        while True:
            try:
                while await self.run_once():
                    pass
            except Exception:  # noqa: BLE001 - a store hiccup must not kill the worker
                _log.exception("task claim failed; retrying")
            self._wake.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=self.poll_interval)

    async def _heartbeat(self, record: TaskRecord, signal: StopSignal) -> None:
        """Renew the lease and pick up a stop requested through another replica."""
        while True:
            await asyncio.sleep(self.lease_seconds / 3)
            try:
                stop = await self.store.heartbeat(record.id, self.worker_id, self.lease_seconds)
            except Exception:  # noqa: BLE001 - keep trying; the lease has slack for this
                _log.warning("heartbeat failed for task %s", record.id, exc_info=True)
                continue
            if stop is None:
                # Someone else holds it now (our lease lapsed). Stop rather than run it twice.
                signal.request("lease lost")
                return
            if stop:
                signal.request("stop")
                if record.id not in self._force_timers:
                    fresh = await self.store.get(record.id)
                    if fresh is not None and fresh.stop_deadline is not None:
                        self._arm_force(record.id, fresh.stop_deadline)

    async def _execute(self, record: TaskRecord, signal: StopSignal) -> None:
        beat = asyncio.create_task(self._heartbeat(record, signal))
        try:
            outcome = await self._outcome(record, signal)
            finished = await self.store.finish(record.id, self.worker_id, **outcome)
            _log.info("task %s agent=%s → %s", record.id, record.agent, outcome["status"])
            if finished is not None and finished.status in RESUMABLE | TERMINAL and self.on_settled:
                self.on_settled(finished)
        except asyncio.CancelledError:
            if record.id in self._forced:
                await self._settle_forced(record)
            else:
                # Shutdown grace ran out. Leave the row as it is: the lease lapses and another
                # worker resumes from the last checkpoint.
                _log.warning(
                    "task %s cancelled mid-step at shutdown; it will be recovered", record.id
                )
        except Exception:  # noqa: BLE001 - never lose the outcome write silently
            _log.exception("task %s: could not record its outcome", record.id)
        finally:
            beat.cancel()
            if (timer := self._force_timers.pop(record.id, None)) is not None:
                timer.cancel()
            self._forced.discard(record.id)
            self._running.pop(record.id, None)
            self._slots.release()
            self.wake()

    async def _settle_forced(self, record: TaskRecord) -> None:
        """Record a force-stopped turn as stopped or cancelled; resume re-runs the cut-off step."""
        fresh = await self.store.get(record.id)
        cancelled = bool(fresh and fresh.cancel_requested)
        finished = await self.store.finish(
            record.id,
            self.worker_id,
            status="cancelled" if cancelled else "stopped",
            mode="resume",
            resume_value=None,
            stop_requested=False,
            stop_deadline=None,
            error="force-stopped: no step boundary was reached within the grace period; "
            "the interrupted step runs again on resume",
        )
        if finished is not None and self.on_settled:
            self.on_settled(finished)

    async def _outcome(self, record: TaskRecord, signal: StopSignal) -> dict[str, Any]:
        """Run or resume the turn and translate how it ended into the row's new fields."""
        try:
            agent = self.agents.get(record.agent)
        except KeyError:
            return {"status": "failed", "error": f"no agent named {record.agent!r} is served"}
        recovered = record.mode == "resume" and record.resume_value is None and record.attempts > 1
        if record.mode == "resume" and agent.spec.durability == "none":
            # Its worker died mid-turn and nothing was checkpointed for it to resume from.
            # Running it again from the top could repeat side effects, so it fails loudly.
            return {
                "status": "failed",
                "error": f"agent {record.agent!r} is not durable (`durability: checkpoint`), "
                "so a run interrupted by a lost worker cannot be resumed",
            }
        stop_token = current_stop.set(signal)
        try:
            if record.mode == "resume":
                try:
                    result = await agent.resume(
                        resume_value=record.resume_value,
                        caller=record.caller(),
                        session_id=record.session_id,
                    )
                except ResumeError:
                    if not recovered:
                        raise
                    # The worker died before the first checkpoint: nothing ran, so start it.
                    result = await agent.run(
                        record.input, caller=record.caller(), session_id=record.session_id
                    )
            else:
                result = await agent.run(
                    record.input, caller=record.caller(), session_id=record.session_id
                )
        except RunStopped as exc:
            if exc.reason in ("shutdown", "lease lost"):
                return {"status": "pending", "mode": "resume", "resume_value": None}
            fresh = await self.store.get(record.id)
            cancelled = bool(fresh and fresh.cancel_requested)
            return {"status": "cancelled" if cancelled else "stopped", "stop_requested": False}
        except Exception as exc:  # noqa: BLE001 - a failed turn is a task outcome, not a crash
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            current_stop.reset(stop_token)
        token = result.resume_token.model_dump() if result.resume_token else None
        if result.interrupt is not None:
            return {"status": "paused", "interrupt": result.interrupt, "resume_token": token}
        return {
            "status": "completed",
            "result": to_jsonable(result.output),
            "resume_token": token,
            "stop_requested": False,
        }
