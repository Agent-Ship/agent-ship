"""``kubernetes``: a fresh agent-sandbox ``Sandbox`` (one pod) per call on your own cluster.

Isolation comes from the pod's RuntimeClass; egress is cut by namespace NetworkPolicies the
runner ensures. Nothing but the command and its stdin crosses into the pod.
"""

from __future__ import annotations

import asyncio
import uuid

from agentship.spec import IsolationLevel
from agentship_sandbox import ExecResult, Runner, SandboxUnavailable
from agentship_sandbox.contract import SandboxSession
from pydantic import BaseModel, ConfigDict

GROUP = "agents.x-k8s.io"
VERSION = "v1beta1"
LABEL = "agentship.dev/sandbox"
NAME_LABEL = "agentship.dev/sandbox-name"
NETWORK_LABEL = "agentship.dev/network"

_RUNTIME_ISOLATION: dict[str, IsolationLevel] = {
    "runsc": "gvisor",
    "runsc-sandbox": "gvisor",
    "kata": "microvm",
    "kata-qemu": "microvm",
}


def _isolation_of(runtime_class: str | None) -> IsolationLevel:
    if runtime_class is None or not runtime_class:
        return "container"
    return _RUNTIME_ISOLATION.get(runtime_class, "container")


class KubernetesOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    namespace: str = "agentship-sandboxes"
    image: str = "python:3.13-slim"
    python: str = "python"
    runtime_class: str | None = "runsc"
    #: Seconds to wait for the sandbox pod to become ready.
    ready_timeout_s: float = 120.0
    kubeconfig: str | None = None
    context: str | None = None


def _name() -> str:
    return "sbx-" + uuid.uuid4().hex[:20]


def _k8s_memory(docker_memory: str) -> str:
    """Docker suffixes mean mega/giga; in Kubernetes a lowercase ``m`` is milli (0.256 bytes!)."""
    value = docker_memory.strip().lower()
    for suffix, replacement in (
        ("kb", "Ki"),
        ("mb", "Mi"),
        ("gb", "Gi"),
        ("k", "Ki"),
        ("m", "Mi"),
        ("g", "Gi"),
    ):
        if value.endswith(suffix):
            return value[: -len(suffix)] + replacement
    return value


class KubernetesRunner(Runner):
    """Declares isolation from the configured RuntimeClass: ``runsc`` → ``gvisor``."""

    Options = KubernetesOptions
    supports_sessions = True

    @property
    def isolation(self) -> IsolationLevel:
        return _isolation_of(self.options.runtime_class)

    @property
    def python(self) -> str:
        return self.options.python

    def _load(self):
        try:
            import kubernetes.config
            from kubernetes import client
        except ImportError as exc:
            raise SandboxUnavailable("runner 'kubernetes' needs the kubernetes package") from exc
        try:
            if self.options.kubeconfig:
                kubernetes.config.load_kube_config(
                    config_file=self.options.kubeconfig, context=self.options.context
                )
            else:
                try:
                    kubernetes.config.load_incluster_config()
                except kubernetes.config.ConfigException:
                    kubernetes.config.load_kube_config(context=self.options.context)
        except Exception as exc:
            raise SandboxUnavailable(f"runner 'kubernetes' cannot load credentials: {exc}") from exc
        return client

    def _sandbox_body(self, name: str) -> dict:
        opts = self.options
        pod_spec = {
            "runtimeClassName": opts.runtime_class,
            "restartPolicy": "Never",
            "securityContext": {"runAsNonRoot": True, "runAsUser": 65534},
            "containers": [
                {
                    "name": "sandbox",
                    "image": opts.image,
                    "imagePullPolicy": "IfNotPresent",
                    "command": ["sleep", "infinity"],
                    "resources": {
                        "requests": {"memory": _k8s_memory(self.spec.memory), "cpu": "250m"},
                        "limits": {"memory": _k8s_memory(self.spec.memory), "cpu": "1"},
                    },
                    "securityContext": {
                        "allowPrivilegeEscalation": False,
                        "capabilities": {"drop": ["ALL"]},
                        "readOnlyRootFilesystem": True,
                    },
                    "volumeMounts": [
                        {"name": "tmp", "mountPath": "/tmp"},
                        {"name": "work", "mountPath": "/work"},
                    ],
                }
            ],
            "volumes": [{"name": "tmp", "emptyDir": {}}, {"name": "work", "emptyDir": {}}],
        }
        if opts.runtime_class is None:
            pod_spec.pop("runtimeClassName")
        return {
            "apiVersion": f"{GROUP}/{VERSION}",
            "kind": "Sandbox",
            "metadata": {"name": name, "namespace": opts.namespace},
            "spec": {
                "podTemplate": {
                    "metadata": {
                        "labels": {
                            LABEL: "true",
                            NAME_LABEL: name,
                            NETWORK_LABEL: self.spec.network,
                        },
                    },
                    "spec": pod_spec,
                },
            },
        }

    _POLICIES = [
        {
            "metadata": {"name": "agentship-sandbox-deny-egress"},
            "spec": {
                "podSelector": {"matchLabels": {LABEL: "true"}},
                "policyTypes": ["Egress"],
            },
        },
        {
            "metadata": {"name": "agentship-sandbox-allow-bridge-egress"},
            "spec": {
                "podSelector": {"matchLabels": {NETWORK_LABEL: "bridge"}},
                "policyTypes": ["Egress"],
                "egress": [{}],
            },
        },
    ]

    async def _ensure_policies(self, client) -> None:
        net = client.NetworkingV1Api()
        ns = self.options.namespace
        for policy in self._POLICIES:
            body = {"apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy", **policy}
            try:
                await asyncio.to_thread(
                    net.read_namespaced_network_policy, policy["metadata"]["name"], ns
                )
            except client.exceptions.ApiException as exc:
                if exc.status != 404:
                    raise SandboxUnavailable(
                        f"runner 'kubernetes' cannot read NetworkPolicies: {exc}"
                    ) from exc
                try:
                    await asyncio.to_thread(net.create_namespaced_network_policy, ns, body)
                except client.exceptions.ApiException as exc2:
                    if exc2.status != 409:
                        raise SandboxUnavailable(
                            f"runner 'kubernetes' cannot create NetworkPolicies: {exc2}"
                        ) from exc2

    def _pod_name(self, client, core, sandbox_name: str) -> str:
        pods = core.list_namespaced_pod(
            self.options.namespace, label_selector=f"{NAME_LABEL}={sandbox_name}"
        )
        if not pods.items:
            raise LookupError("no pod yet")
        return pods.items[0].metadata.name

    async def _create_and_wait(self, client) -> tuple[str, str]:
        custom = client.CustomObjectsApi()
        core = client.CoreV1Api()
        ns = self.options.namespace
        name = _name()
        try:
            await asyncio.to_thread(
                custom.create_namespaced_custom_object,
                GROUP,
                VERSION,
                ns,
                "sandboxes",
                self._sandbox_body(name),
            )
        except client.exceptions.ApiException as exc:
            raise SandboxUnavailable(f"runner 'kubernetes' cannot create a Sandbox: {exc}") from exc
        deadline = asyncio.get_running_loop().time() + self.options.ready_timeout_s
        while asyncio.get_running_loop().time() < deadline:
            try:
                pod_name = await asyncio.to_thread(self._pod_name, client, core, name)
                pod = await asyncio.to_thread(core.read_namespaced_pod, pod_name, ns)
                if pod.status.phase == "Running" and all(
                    c.ready for c in (pod.status.container_statuses or [])
                ):
                    return name, pod_name
            except (LookupError, client.exceptions.ApiException):
                pass
            await asyncio.sleep(1.0)
        raise SandboxUnavailable(
            f"runner 'kubernetes' sandbox pod not ready in {self.options.ready_timeout_s}s"
        )

    async def _delete(self, client, name: str) -> None:
        custom = client.CustomObjectsApi()
        try:
            await asyncio.to_thread(
                custom.delete_namespaced_custom_object,
                GROUP,
                VERSION,
                self.options.namespace,
                "sandboxes",
                name,
            )
        except Exception:  # noqa: BLE001 — cleanup is best-effort; the sandbox TTL is the backstop
            pass

    def _exec_sync(
        self, client, pod_name: str, argv: list[str], stdin: str
    ) -> tuple[int | None, bytes, bytes]:
        from kubernetes.stream import stream

        core = client.CoreV1Api()
        resp = stream(
            core.connect_get_namespaced_pod_exec,
            pod_name,
            self.options.namespace,
            command=argv,
            stdin=True,
            stdout=True,
            stderr=True,
            tty=False,
            _preload_content=False,
        )
        out, err = b"", b""
        try:
            if stdin:
                resp.write_stdin(stdin.encode())
            # Channel 0 is stdin; closing it sends EOF while output stays open.
            resp.close_channel(0)
            while resp.is_open():
                resp.update(timeout=1)
                if resp.peek_stdout():
                    out += resp.read_stdout().encode()
                if resp.peek_stderr():
                    err += resp.read_stderr().encode()
            while resp.peek_stdout():
                out += resp.read_stdout().encode()
            while resp.peek_stderr():
                err += resp.read_stderr().encode()
            code = resp.returncode
        finally:
            resp.close()
        return code, out, err

    async def exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        client = self._load()
        await self._ensure_policies(client)
        name, pod_name = await self._create_and_wait(client)
        try:
            try:
                code, out, err = await asyncio.wait_for(
                    asyncio.to_thread(self._exec_sync, client, pod_name, argv, stdin),
                    timeout=self.spec.timeout_s,
                )
            except TimeoutError:
                code, out, err = None, b"", b""
        except SandboxUnavailable:
            raise
        except Exception as exc:
            raise SandboxUnavailable(f"runner 'kubernetes' exec failed: {exc}") from exc
        finally:
            await self._delete(client, name)
        return self.result(code, out, err)

    async def open_session(self) -> KubernetesSession:
        """A session is the Sandbox CR's pod kept alive; calls are execs into it."""
        client = self._load()
        await self._ensure_policies(client)
        name, pod_name = await self._create_and_wait(client)
        return KubernetesSession(self, client, name, pod_name)


class KubernetesSession(SandboxSession):
    """A live agent-sandbox pod; ``close`` deletes its Sandbox CR."""

    def __init__(self, runner: KubernetesRunner, client, name: str, pod_name: str) -> None:
        super().__init__(runner.spec)
        self.runner = runner
        self.client = client
        self.name = name
        self.pod_name = pod_name

    async def _exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        # ``timeout`` inside the pod: cutting the exec stream would strand the process.
        # The pod's root is read-only, so calls run from the writable workdir.
        inner = ["timeout", "-k", "5", str(int(self.spec.timeout_s) + 1), *argv]
        wrapped = ["sh", "-c", f'cd {self.workdir} && exec "$@"', "sh", *inner]
        try:
            code, out, err = await asyncio.wait_for(
                asyncio.to_thread(
                    self.runner._exec_sync, self.client, self.pod_name, wrapped, stdin
                ),
                timeout=self.spec.timeout_s + 10,
            )
        except TimeoutError:
            code, out, err = None, b"", b""
        if code == 124:
            code = None
        return self.runner.result(code, out, err)

    async def _destroy(self) -> None:
        await self.runner._delete(self.client, self.name)
