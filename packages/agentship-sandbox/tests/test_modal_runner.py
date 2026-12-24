"""The ``modal`` runner: offline unit tests against a fake Modal SDK, live kit when credentialed."""

from __future__ import annotations

import asyncio
import os

import pytest
from agentship.spec import SandboxSpec
from agentship_sandbox import build_runner
from agentship_sandbox.conformance import verify_runner
from agentship_sandbox.runners.modal import ModalRunner


class _Stream:
    def __init__(self, text: str = "") -> None:
        self._text = text

    async def read(self) -> str:
        return self._text


class _Stdin:
    def __init__(self) -> None:
        self.data = b""
        self.eof = False

    def write(self, data: bytes) -> None:
        self.data += data

    def write_eof(self) -> None:
        self.eof = True


class _Proc:
    def __init__(self, argv) -> None:
        self.argv = argv
        self.stdin = _Stdin()
        self.stdout = _Stream("42\n")
        self.stderr = _Stream("")
        self.returncode = 0

    async def wait(self) -> int:
        return self.returncode


class _Sandbox:
    created: list[dict] = []

    def __init__(self, kwargs) -> None:
        self.kwargs = kwargs
        self.terminated = False

    async def exec(self, *argv):
        return _Proc(argv)

    async def terminate(self) -> None:
        self.terminated = True


class _App:
    @staticmethod
    async def lookup(name, create_if_missing=False):
        return object()


class _Image:
    @staticmethod
    def from_registry(image):
        return image


def _fake_modal():
    class _Modal:
        App = _App
        Image = _Image

        class Sandbox:
            @staticmethod
            async def create(*argv, **kwargs):
                _Sandbox.created.append(kwargs)
                return _Sandbox(kwargs)

    return _Modal()


SPEC = SandboxSpec(runner="modal", isolation="gvisor", timeout_s=5)


def test_the_entry_point_resolves() -> None:
    runner = build_runner(SPEC)
    assert isinstance(runner, ModalRunner) and runner.isolation == "gvisor"


def test_create_blocks_network_and_carries_no_host_env(monkeypatch) -> None:
    monkeypatch.setattr(
        "agentship_sandbox.runners.modal.ModalRunner._modal", lambda self: _fake_modal()
    )
    _Sandbox.created.clear()
    result = asyncio.run(build_runner(SPEC).run_python("print(6*7)"))
    kwargs = _Sandbox.created[-1]
    assert result.exit_code == 0 and result.stdout.strip() == "42"
    assert kwargs["block_network"] is True and kwargs["env"] == {"HOME": "/tmp"}
    assert kwargs["timeout"] == 65


def test_bridge_network_stays_open_and_gpu_passes_through(monkeypatch) -> None:
    monkeypatch.setattr(
        "agentship_sandbox.runners.modal.ModalRunner._modal", lambda self: _fake_modal()
    )
    _Sandbox.created.clear()
    spec = SPEC.model_copy(update={"network": "bridge", "options": {"gpu": "T4", "region": "eu"}})
    asyncio.run(build_runner(spec).run_shell("echo hi"))
    kwargs = _Sandbox.created[-1]
    assert kwargs["block_network"] is False and kwargs["gpu"] == "T4" and kwargs["region"] == "eu"


def test_stdin_eof_closes_even_for_empty_input(monkeypatch) -> None:
    monkeypatch.setattr(
        "agentship_sandbox.runners.modal.ModalRunner._modal", lambda self: _fake_modal()
    )
    proc_kwargs: list = []
    original_exec = _Sandbox.exec

    async def spy(self, *argv):
        proc = await original_exec(self, *argv)
        proc_kwargs.append(proc)
        return proc

    monkeypatch.setattr(_Sandbox, "exec", spy)
    asyncio.run(build_runner(SPEC).run_python("print(1)"))
    assert proc_kwargs[0].stdin.eof is True


LIVE = pytest.mark.skipif(
    not os.environ.get("MODAL_TOKEN_ID"), reason="no Modal credentials on this host"
)


@LIVE
def test_modal_passes_the_conformance_kit() -> None:
    asyncio.run(verify_runner(SPEC))
