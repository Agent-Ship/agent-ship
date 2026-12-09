"""Continual learning: traces become a dataset, candidates are gated, promotion is approved.

The loop (ADR 0007): read the traces AgentShip already emits (OTLP/JSON, the format an OTel
Collector ``file`` exporter writes), join human feedback onto them, freeze the result as a
content-addressed :class:`Dataset`, propose a candidate spec revision (prompt / model / params),
replay the dataset against baseline and candidate, and let a :class:`GatePolicy` decide whether the
candidate may be promoted. Promotion additionally needs a named human approval, and every step lands
in an append-only ledger in an :class:`EvolutionStore`, so an agent's history is auditable and a
rollback is one command.

Vendor-free like the rest of the kernel: no OTel, no Kitaru, no optimiser import. Those integrate
behind the seams here (a trace source, a candidate generator, an evaluation runner).
"""

from __future__ import annotations

from .traces import RecordedTrace, read_otlp_json

__all__ = [
    "RecordedTrace",
    "read_otlp_json",
]
