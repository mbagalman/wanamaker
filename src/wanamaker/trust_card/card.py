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

NOT_EVALUATED = "not_evaluated"
"""``TrustDimension.incomplete_check`` value for a check that did not run at all.

The dimension still reads ``moderate`` so ramp sizing stays conservative, but
reports must say the check was not run rather than present it as a finding.
"""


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
    in full: ``"not_run"`` (the run predates it), ``"inconclusive"``, or
    ``"not_evaluated"`` (:data:`NOT_EVALUATED`: the check did not run at all,
    and the status is a precautionary ``moderate``, not a finding). Reports
    use it so they don't describe a check that never finished as a result."""

    @property
    def not_evaluated(self) -> bool:
        """Whether this dimension's status is a placeholder for a check that did not run."""
        return self.incomplete_check == NOT_EVALUATED

    @property
    def status_label(self) -> str:
        """Status as reports should print it: ``"not evaluated"`` for an unrun check."""
        return "not evaluated" if self.not_evaluated else self.status.value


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
    def not_evaluated_dimension_names(self) -> list[str]:
        """Names of dimensions whose check did not run (status is a placeholder)."""
        return [dimension.name for dimension in self.dimensions if dimension.not_evaluated]

    @property
    def only_unevaluated_caveats(self) -> bool:
        """Whether every non-pass dimension is a check that did not run.

        True when the checks that ran all passed and the card reads
        ``moderate`` only because some checks were not run. Reports use it to
        avoid calling that card "mixed evidence".
        """
        caveats = [d for d in self.dimensions if d.status != TrustStatus.PASS]
        return bool(caveats) and all(d.not_evaluated for d in caveats)

    @property
    def weak_dimension_names(self) -> list[str]:
        """Names of dimensions with ``weak`` status, for report templates."""
        return [
            dimension.name for dimension in self.dimensions if dimension.status == TrustStatus.WEAK
        ]
