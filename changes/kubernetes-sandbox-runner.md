### Added
- **A `kubernetes` sandbox runner (`agentship-sandbox[k8s]`).** Each call is a fresh
  [`kubernetes-sigs/agent-sandbox`](https://github.com/kubernetes-sigs/agent-sandbox) `Sandbox`
  pod on your own cluster — the self-hosted production path. Isolation comes from the pod's
  `RuntimeClass` (`runsc` → gVisor by default, `kata-*` → microVM, unset → plain container);
  egress is cut by NetworkPolicies the runner ensures in the namespace (`network: none` denies
  all egress, `network: bridge` allows it). Pods run as non-root, read-only root filesystem,
  all capabilities dropped, `/tmp` on an emptyDir, memory/CPU limits from the spec. `options`
  takes `namespace`, `image`, `python`, `runtime_class`, `ready_timeout_s`, `kubeconfig` and
  `context`. Passes the `verify_runner` conformance kit live against a kind cluster with Cilium
  and gVisor. Note: spec memory uses Docker suffixes; the runner converts them to Kubernetes
  units (`256m` → `256Mi` — in Kubernetes a lowercase `m` is a milli-unit, not megabytes).
