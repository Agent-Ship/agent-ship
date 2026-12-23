"""The runner contract: plugin lookup, the isolation and network checks, and the tools."""

from __future__ import annotations

import asyncio

import pytest
from agentship.errors import CapabilityError, SpecError
from agentship.spec import SandboxSpec
from agentship_sandbox import RUNNERS, ExecResult, Runner, build_runner, sandbox_tools

LOCAL = SandboxSpec(runner="subprocess", isolation="process", network="bridge", timeout_s=5)


class EchoRunner(Runner):
    """A third-party runner, registered in code the way an entry point would register it."""

    @property
    def isolation(self):
        return "microvm"

    async def exec(self, argv, *, stdin=""):
        return ExecResult(0, " ".join(argv), "")


def test_shipped_runners_are_found_through_the_entry_point_group() -> None:
    assert {"docker", "subprocess"} <= set(RUNNERS.names())


def test_a_new_runner_plugs_in_without_a_core_edit() -> None:
    RUNNERS.register("echo-test", EchoRunner)
    runner = build_runner(SandboxSpec(runner="echo-test", isolation="microvm"))
    assert asyncio.run(runner.run_shell("ls")).stdout == "sh -c ls"


def test_unknown_runner_and_bad_options_are_spec_errors() -> None:
    with pytest.raises(SpecError, match="no sandbox runner registered as 'firecracker'"):
        build_runner(SandboxSpec(runner="firecracker"))
    with pytest.raises(SpecError, match="rejects its options"):
        build_runner(LOCAL.model_copy(update={"options": {"image": "x"}}))


def test_a_weaker_runner_is_refused_never_downgraded() -> None:
    with pytest.raises(CapabilityError, match="provides only 'process'"):
        build_runner(LOCAL.model_copy(update={"isolation": "container"}))


def test_a_runner_that_cannot_cut_network_refuses_network_none() -> None:
    with pytest.raises(CapabilityError, match="cannot cut network access"):
        build_runner(LOCAL.model_copy(update={"network": "none"}))


def test_render_reports_exit_timeout_and_truncation() -> None:
    assert ExecResult(0, "42\n", "").render() == "exit code 0\nstdout:\n42\n"
    text = ExecResult(None, "", "", timed_out=True, truncated=True).render()
    assert text == "timed out (killed)\n(output truncated)"


def test_tools_bind_to_the_runner_and_networked_calls_are_writes() -> None:
    spec = LOCAL.model_copy(update={"tools": ["run_python", "run_shell"]})
    tools = {tool.name: tool for tool in sandbox_tools(build_runner(spec))}
    assert set(tools) == {"run_python", "run_shell"}
    assert tools["run_shell"].side_effecting and "network access" in tools["run_shell"].description
    assert "exit code 0" in asyncio.run(tools["run_shell"].run(command="echo hi"))
    offline = sandbox_tools(build_runner(SandboxSpec(runner="echo-test", isolation="microvm")))
    assert not offline[0].side_effecting and "no network access" in offline[0].description
