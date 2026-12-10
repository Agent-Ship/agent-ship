"""Task webhooks: tell an operator's endpoint when a background task settles.

A task that settles — ``stopped``, ``paused``, ``failed``, ``completed`` or ``cancelled`` — is
POSTed as ``{"event": "task.settled", "task": <TaskRef>}`` to one URL the operator configures
(``AGENTSHIP_TASK_WEBHOOK_URL``). The URL is deployment config, never a client field, so a caller
cannot point the service at an internal address. With ``AGENTSHIP_TASK_WEBHOOK_SECRET`` set, each
delivery carries ``X-AgentShip-Signature: sha256=<hex>``, an HMAC-SHA256 of the body, so the
receiver can tell it came from this service.

Delivery is at-least-once from the process that settled the task: a failed POST is retried with
backoff, then logged and dropped. It never delays or fails the task itself. A receiver that must
not miss one reconciles with ``GET /v1/tasks``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import os
import urllib.request

from .background import TaskRecord

_log = logging.getLogger("agentship.service.webhooks")

ENV_WEBHOOK_URL = "AGENTSHIP_TASK_WEBHOOK_URL"
ENV_WEBHOOK_SECRET = "AGENTSHIP_TASK_WEBHOOK_SECRET"


def sign(secret: str, body: bytes) -> str:
    """The ``X-AgentShip-Signature`` value for ``body``: ``sha256=`` and the hex HMAC."""
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


class TaskWebhook:
    """POSTs settled tasks to one URL in the background, retrying a failed delivery."""

    def __init__(
        self,
        url: str,
        *,
        secret: str | None = None,
        attempts: int = 3,
        backoff: float = 1.0,
        timeout: float = 10.0,
    ) -> None:
        """Deliver to ``url``; sign with ``secret`` when given; try ``attempts`` times in all."""
        self.url = url
        self.secret = secret
        self.attempts = attempts
        self.backoff = backoff
        self.timeout = timeout
        self._pending: set[asyncio.Task] = set()

    @classmethod
    def from_env(cls) -> TaskWebhook | None:
        """The webhook ``AGENTSHIP_TASK_WEBHOOK_URL`` configures, or ``None`` when it is unset."""
        url = os.environ.get(ENV_WEBHOOK_URL, "").strip()
        return cls(url, secret=os.environ.get(ENV_WEBHOOK_SECRET) or None) if url else None

    def notify(self, record: TaskRecord) -> None:
        """Schedule delivery of ``record``; returns at once."""
        from .routers.tasks import task_ref

        body = json.dumps(
            {"event": "task.settled", "task": task_ref(record).model_dump(mode="json")}
        ).encode()
        task = asyncio.get_running_loop().create_task(self._deliver(record.id, body))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def aclose(self, timeout: float = 10.0) -> None:
        """Give deliveries still in flight up to ``timeout`` seconds, then drop them."""
        if not self._pending:
            return
        _done, late = await asyncio.wait(set(self._pending), timeout=timeout)
        for task in late:
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(*late, return_exceptions=True)

    async def _deliver(self, task_id: str, body: bytes) -> None:
        for attempt in range(1, self.attempts + 1):
            try:
                status = await asyncio.to_thread(self._post, body)
            except OSError as exc:  # URLError and HTTPError are OSErrors
                status, error = None, exc
            else:
                if 200 <= status < 300:
                    return
                error = f"HTTP {status}"
            if attempt < self.attempts:
                await asyncio.sleep(self.backoff * 2 ** (attempt - 1))
        _log.warning("webhook for task %s dropped after %d attempt(s): %s", task_id, attempt, error)

    def _post(self, body: bytes) -> int:
        headers = {"Content-Type": "application/json", "X-AgentShip-Event": "task.settled"}
        if self.secret:
            headers["X-AgentShip-Signature"] = sign(self.secret, body)
        request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
            return response.status
