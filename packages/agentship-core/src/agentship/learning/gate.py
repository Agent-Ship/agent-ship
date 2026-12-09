"""The promotion gate: a paired comparison of candidate against baseline on one dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from .evaluate import EvalReport


class GatePolicy(BaseModel):
    """What a candidate must show before a human is even asked to approve it.

    Defaults are strict: at least one scored example, no example that passed under the baseline
    may fail under the candidate, the pass rate may not drop, and cost is unconstrained unless
    ``max_cost_ratio`` is set.
    """

    model_config = ConfigDict(extra="forbid")

    min_scored: int = Field(default=1, ge=1)
    max_regressions: int = Field(default=0, ge=0)
    min_pass_rate_delta: float = 0.0
    max_cost_ratio: float | None = Field(default=None, gt=0)


@dataclass(frozen=True)
class GateDecision:
    """The verdict plus the numbers behind it, as recorded in the ledger."""

    passed: bool
    reasons: tuple[str, ...]
    baseline_pass_rate: float
    candidate_pass_rate: float
    regressions: tuple[str, ...]
    improvements: tuple[str, ...]
    baseline_cost_usd: float
    candidate_cost_usd: float
    scored: int
    dataset_version: str
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "baseline_pass_rate": round(self.baseline_pass_rate, 4),
            "candidate_pass_rate": round(self.candidate_pass_rate, 4),
            "regressions": list(self.regressions),
            "improvements": list(self.improvements),
            "baseline_cost_usd": round(self.baseline_cost_usd, 6),
            "candidate_cost_usd": round(self.candidate_cost_usd, 6),
            "scored": self.scored,
            "dataset_version": self.dataset_version,
        }


def compare(baseline: EvalReport, candidate: EvalReport, policy: GatePolicy) -> GateDecision:
    """Decide whether ``candidate`` may be offered for promotion over ``baseline``.

    Both reports must come from the same dataset version; a regression is an example the baseline
    passed and the candidate did not, an improvement the reverse.
    """
    if baseline.dataset_version != candidate.dataset_version:
        raise ValueError(
            f"reports are on different datasets ({baseline.dataset_version} vs "
            f"{candidate.dataset_version}); a paired comparison needs one"
        )
    base, cand = baseline.by_id(), candidate.by_id()
    paired = [i for i, r in base.items() if r.passed is not None and i in cand]
    regressions = tuple(i for i in paired if base[i].passed and not cand[i].passed)
    improvements = tuple(i for i in paired if not base[i].passed and cand[i].passed)
    reasons: list[str] = []
    if len(paired) < policy.min_scored:
        reasons.append(f"only {len(paired)} scored example(s); policy needs {policy.min_scored}")
    if len(regressions) > policy.max_regressions:
        reasons.append(
            f"{len(regressions)} regression(s), policy allows {policy.max_regressions}: "
            + ", ".join(regressions[:5])
        )
    b_rate = sum(1 for i in paired if base[i].passed) / len(paired) if paired else 0.0
    c_rate = sum(1 for i in paired if cand[i].passed) / len(paired) if paired else 0.0
    if c_rate - b_rate < policy.min_pass_rate_delta:
        reasons.append(
            f"pass rate {c_rate:.1%} vs baseline {b_rate:.1%}; policy needs a delta of at least "
            f"{policy.min_pass_rate_delta:+.1%}"
        )
    b_cost, c_cost = baseline.total_cost_usd, candidate.total_cost_usd
    if policy.max_cost_ratio is not None and b_cost > 0 and c_cost / b_cost > policy.max_cost_ratio:
        reasons.append(
            f"cost ${c_cost:.4f} is {c_cost / b_cost:.2f}x the baseline's ${b_cost:.4f}; policy "
            f"allows {policy.max_cost_ratio:.2f}x"
        )
    return GateDecision(
        passed=not reasons,
        reasons=tuple(reasons),
        baseline_pass_rate=b_rate,
        candidate_pass_rate=c_rate,
        regressions=regressions,
        improvements=improvements,
        baseline_cost_usd=b_cost,
        candidate_cost_usd=c_cost,
        scored=len(paired),
        dataset_version=candidate.dataset_version,
    )
