"""Trust Card data structures (FR-5.4).

v1 dimensions (FR-5.4):

- convergence            (R-hat, effective sample size)
- holdout_accuracy
- refresh_stability      (only when there's a previous run)
- prior_sensitivity
- saturation_identifiability  (per channel)
- lift_test_consistency  (only when calibration data was provided)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TrustStatus(StrEnum):
    """Discrete credibility status for one Trust Card dimension."""

    PASS = "pass"
    MODERATE = "moderate"
    WEAK = "weak"


@dataclass(frozen=True)
class TrustDimension:
    """One named Trust Card dimension and its plain-English explanation."""

    name: str
    status: TrustStatus
    explanation: str
    incomplete_check: str | None = None
    """Why part of this dimension's check gave no answer, or ``None`` if it ran
    in full: ``"not_run"`` (the run predates it) or ``"inconclusive"``. Reports
    that show a fixed sentence per status use it so they don't describe a
    check that never finished as a clean result."""


@dataclass(frozen=True)
class TrustCard:
    """Collection of Trust Card dimensions for a completed model run."""

    dimensions: list[TrustDimension]

    def dimension(self, name: str) -> TrustDimension | None:
        """Return one dimension by name, or ``None`` when absent."""
        return next((dimension for dimension in self.dimensions if dimension.name == name), None)

    @property
    def has_weak_dimension(self) -> bool:
        """Whether any dimension should trigger hedged report language."""
        return any(dimension.status == TrustStatus.WEAK for dimension in self.dimensions)

    @property
    def weak_dimension_names(self) -> list[str]:
        """Names of dimensions with ``weak`` status, for report templates."""
        return [
            dimension.name for dimension in self.dimensions if dimension.status == TrustStatus.WEAK
        ]
