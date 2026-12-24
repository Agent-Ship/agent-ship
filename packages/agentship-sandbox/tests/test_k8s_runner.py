"""The ``kubernetes`` runner: unit tests against a fake API, live kit against a real cluster."""

from __future__ import annotations

import asyncio
import os

import pytest
from agentship.spec import SandboxSpec
from agentship_sandbox import build_runner
from agentship_sandbox.conformance import verify_runner
from agentship_sandbox.runners.kubernetes import _isolation_of, _k8s_memory

SPEC = SandboxSpec(runner="kubernetes", isolation="gvisor", timeout_s=10)


def test_isolation_follows_the_runtime_class() -> None:
    assert _isolation_of("runsc") == "gvisor"
    assert _isolation_of("kata-qemu") == "microvm"
    assert _isolation_of(None) == "container"
    assert _isolation_of("runc") == "container"


def test_docker_memory_units_become_kubernetes_units() -> None:
    assert _k8s_memory("256m") == "256Mi"
    assert _k8s_memory("1g") == "1Gi"
    assert _k8s_memory("512k") == "512Ki"
    assert _k8s_memory("268435456") == "268435456"


def test_spec_requires_a_registered_runner() -> None:
    runner = build_runner(SPEC)
    assert runner.isolation == "gvisor"


def test_bridge_spec_carries_network_labels() -> None:
    spec = SPEC.model_copy(update={"network": "bridge"})
    runner = build_runner(spec)
    body = runner._sandbox_body("sbx-test")
    labels = body["spec"]["podTemplate"]["metadata"]["labels"]
    assert labels["agentship.dev/network"] == "bridge"
    assert labels["agentship.dev/sandbox"] == "true"
    pod = body["spec"]["podTemplate"]["spec"]
    assert pod["runtimeClassName"] == "runsc"
    container = pod["containers"][0]
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]


LIVE = pytest.mark.skipif(
    os.environ.get("AGENTSHIP_K8S_LIVE") != "1",
    reason="live cluster test: set AGENTSHIP_K8S_LIVE=1 with a test cluster in kubeconfig",
)


@LIVE
def test_kubernetes_passes_the_conformance_kit() -> None:
    asyncio.run(verify_runner(SPEC))
