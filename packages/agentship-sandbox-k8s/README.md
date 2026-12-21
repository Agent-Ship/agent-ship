# agentship-sandbox-k8s

Runs an AgentShip agent's generated code on your own Kubernetes cluster — the self-hosted
production path. Each call is a fresh [`kubernetes-sigs/agent-sandbox`](https://github.com/kubernetes-sigs/agent-sandbox)
`Sandbox` (a single pod): isolation comes from the pod's `RuntimeClass` (gVisor `runsc` by
default), and egress is cut by NetworkPolicies the runner ensures in the namespace.

```yaml
sandbox:
  runner: kubernetes
  isolation: gvisor       # requires runtime_class: runsc on the cluster
  network: none           # enforced by a deny-egress NetworkPolicy
  timeout_s: 30
  options:
    namespace: agentship-sandboxes
    image: python:3.13-slim
    runtime_class: runsc  # or kata-* for microvm, "" for plain containers
```

Prerequisites on the cluster: the agent-sandbox controller (`helm install agent-sandbox` with
`controller.extensions=false` — core CRDs suffice), a `RuntimeClass` matching
`runtime_class`, and a CNI that enforces NetworkPolicy (e.g. Cilium). Auth: in-cluster or the
local kubeconfig.
