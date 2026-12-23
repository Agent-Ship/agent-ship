"""The ``subprocess`` runner, including the conformance kit every runner must pass."""

from __future__ import annotations

import asyncio
import os

from agentship.spec import SandboxSpec
from agentship_sandbox import build_runner
from agentship_sandbox.conformance import verify_runner

LOCAL = SandboxSpec(runner="subprocess", isolation="process", network="bridge", timeout_s=2)


def test_subprocess_runner_passes_the_conformance_kit() -> None:
    asyncio.run(verify_runner(LOCAL))


def test_code_runs_out_of_process_and_failures_are_results() -> None:
    runner = build_runner(LOCAL)
    result = asyncio.run(runner.run_python("import os; print(os.getpid(), 6 * 7)"))
    pid, answer = result.stdout.split()
    assert result.exit_code == 0 and answer == "42" and int(pid) != os.getpid()
    assert asyncio.run(runner.run_python("raise SystemExit(3)")).exit_code == 3


def test_output_is_capped() -> None:
    runner = build_runner(LOCAL.model_copy(update={"max_output_bytes": 10}))
    result = asyncio.run(runner.run_python("print('x' * 1000)"))
    assert result.truncated and len(result.stdout) == 10
