"""``modal``: a fresh Modal sandbox per call, network blocked unless the spec opens it.

Credentials stay in the runner process; nothing but the command and its stdin crosses in.
"""

from __future__ import annotations

import asyncio
import os

from agentship.spec import IsolationLevel
from agentship_sandbox import ExecResult, Runner, SandboxUnavailable
from agentship_sandbox.contract import SandboxSession
from pydantic import BaseModel, ConfigDict

#: Workspaces pinned to the retired 2024.10 builder reject image creation otherwise.
_BUILDER_VERSION = "2025.06"


class ModalOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str = "python:3.13-slim"
    app_name: str = "agentship-sandbox"
    python: str = "python"
    #: Optional GPU (e.g. "T4") for evals/RL workloads.
    gpu: str | None = None
    region: str | None = None


async def _aio(fn, *args, **kwargs):
    """Modal's synchronizer exposes ``.aio`` on some methods only; call either shape."""
    method = getattr(fn, "aio", fn)
    return await method(*args, **kwargs)


class ModalRunner(Runner):
    """Declares ``gvisor``: the floor of Modal's gVisor-or-microVM isolation."""

    Options = ModalOptions
    supports_sessions = True

    @property
    def isolation(self) -> IsolationLevel:
        return "gvisor"

    @property
    def python(self) -> str:
        return self.options.python

    def _modal(self):
        try:
            import modal
        except ImportError as exc:
            raise SandboxUnavailable("runner 'modal' needs the modal package installed") from exc
        os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", _BUILDER_VERSION)
        return modal

    async def _create_sandbox(self):
        modal = self._modal()
        opts = self.options
        try:
            app = await _aio(modal.App.lookup, opts.app_name, create_if_missing=True)
        except Exception as exc:
            raise SandboxUnavailable(f"runner 'modal' cannot reach Modal: {exc}") from exc
        kwargs = {
            "app": app,
            "image": modal.Image.from_registry(opts.image),
            "timeout": int(self.spec.timeout_s) + 60,
            "block_network": self.spec.network == "none",
            "env": {"HOME": "/tmp"},
        }
        if opts.gpu:
            kwargs["gpu"] = opts.gpu
        if opts.region:
            kwargs["region"] = opts.region
        try:
            return await _aio(modal.Sandbox.create, "sleep", "infinity", **kwargs)
        except Exception as exc:
            raise SandboxUnavailable(f"runner 'modal' cannot create a sandbox: {exc}") from exc

    async def open_session(self) -> ModalSession:
        """A session is the sandbox itself, kept alive; calls are execs into it."""
        sandbox = await self._create_sandbox()
        session = ModalSession(self, sandbox)
        # Raw exec, not session.exec: the session's own ``cd`` needs the workdir to exist first.
        code, _, err = await self._exec_on(sandbox, ["mkdir", "-p", session.workdir], "")
        if code != 0:
            await session.close()
            raise SandboxUnavailable(
                f"runner 'modal' cannot set up session workdir: {err.decode()}"
            )
        return session

    async def exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        sandbox = await self._create_sandbox()
        try:
            proc = await _aio(sandbox.exec, *argv)
            if stdin:
                proc.stdin.write(stdin.encode())
            # The command reads its whole stdin; without EOF it never starts.
            proc.stdin.write_eof()
            drain = getattr(proc.stdin, "drain", None)
            if drain is not None:
                await _aio(drain)
            try:
                await asyncio.wait_for(_aio(proc.wait), timeout=self.spec.timeout_s)
                timed_out = False
            except TimeoutError:
                timed_out = True
                # Kill first: a stream read on a live process would block until its EOF.
                await self._terminate(sandbox)

            async def output(stream) -> bytes:
                try:
                    return (await _aio(stream.read)).encode()
                except Exception:  # noqa: BLE001 — a dead sandbox's stream raises NotFound; partial output is best-effort
                    return b""

            out, err = await output(proc.stdout), await output(proc.stderr)
            code = None if timed_out else proc.returncode
        except SandboxUnavailable:
            raise
        except Exception as exc:
            raise SandboxUnavailable(f"runner 'modal' exec failed: {exc}") from exc
        finally:
            await self._terminate(sandbox)
        return self.result(code, out, err)

    async def _terminate(self, sandbox) -> None:
        try:
            await _aio(sandbox.terminate)
        except Exception:  # noqa: BLE001 — termination is best-effort cleanup; the sandbox's own timeout is the backstop
            pass

    async def _exec_on(
        self, sandbox, argv: list[str], stdin: str
    ) -> tuple[int | None, bytes, bytes]:
        """One exec into an existing sandbox; timeout terminates nothing (the caller decides)."""
        proc = await _aio(sandbox.exec, *argv)
        if stdin:
            proc.stdin.write(stdin.encode())
        proc.stdin.write_eof()
        drain = getattr(proc.stdin, "drain", None)
        if drain is not None:
            await _aio(drain)
        timed_out = False
        try:
            await asyncio.wait_for(_aio(proc.wait), timeout=self.spec.timeout_s)
        except TimeoutError:
            timed_out = True

        async def output(stream) -> bytes:
            try:
                return (await _aio(stream.read)).encode()
            except Exception:  # noqa: BLE001 — dead stream, best-effort partial output
                return b""

        out, err = await output(proc.stdout), await output(proc.stderr)
        return (None if timed_out else proc.returncode), out, err


class ModalSession(SandboxSession):
    """A live Modal sandbox plus per-call execs; ``close`` terminates it."""

    def __init__(self, runner: ModalRunner, sandbox) -> None:
        super().__init__(runner.spec)
        self.runner = runner
        self.sandbox = sandbox

    async def _exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        # ``timeout`` inside the sandbox: killing the client side would strand the process.
        # ``cd`` makes relative file writes land in the writable workdir.
        inner = ["timeout", "-k", "5", str(int(self.spec.timeout_s) + 1), *argv]
        wrapped = ["sh", "-c", f'cd {self.workdir} && exec "$@"', "sh", *inner]
        code, out, err = await self.runner._exec_on(self.sandbox, wrapped, stdin)
        if code == 124:
            code = None
        return self.runner.result(code, out, err)

    async def _destroy(self) -> None:
        await self.runner._terminate(self.sandbox)
