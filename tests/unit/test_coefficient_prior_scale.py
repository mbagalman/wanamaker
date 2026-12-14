"""The default coefficient prior implies a break-even ROI for revenue targets (FR-3.1)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wanamaker.engine.pymc import _coefficient_prior_sigma
from wanamaker.model.priors import default_priors_for_category, roi_scaled_coefficient_sigma

_HALF_NORMAL_MEAN = math.sqrt(2.0 / math.pi)


def _sigma(spend: np.ndarray, **overrides: object) -> float:
    arguments: dict[str, object] = {
        "target_type": "revenue",
        "spend": spend,
        "observed_positions": np.arange(len(spend)),
        "priors": default_priors_for_category("paid_search"),
        "adstock_family": "geometric",
        "ec50": 100.0,
        "target_std": 7.0,
    }
    arguments.update(overrides)
    return _coefficient_prior_sigma(**arguments)  # type: ignore[arg-type]


def test_worked_example() -> None:
    # Paid search: half-life 1 week (decay 0.5), slope 1.5. Spend of 100 twice
    # gives adstock 100 and 150, so responses 1/2 and 1.5^1.5 / (1.5^1.5 + 1).
    second = 1.5**1.5 / (1.5**1.5 + 1.0)
    expected = 200.0 / (_HALF_NORMAL_MEAN * (0.5 + second))
    assert _sigma(np.array([100.0, 100.0])) == pytest.approx(expected, rel=1e-12)


def test_same_expected_roi_whatever_the_channel_spends() -> None:
    # Scaling spend (and EC50 with it) scales sigma equally, so ROI is unchanged.
    spend = np.array([80.0, 120.0, 0.0, 100.0])
    assert _sigma(spend * 50.0, ec50=5000.0) == pytest.approx(50.0 * _sigma(spend), rel=1e-12)


def test_holdout_rows_carry_over_but_do_not_count() -> None:
    # Row 0 is held out. Its spend still carries into row 1: adstock 150.
    response = 1.5**1.5 / (1.5**1.5 + 1.0)
    sigma = _sigma(np.array([100.0, 100.0]), observed_positions=np.array([1]))
    assert sigma == pytest.approx(100.0 / (_HALF_NORMAL_MEAN * response), rel=1e-12)


def test_weibull_channel_uses_weibull_carryover() -> None:
    spend = np.array([100.0, 100.0, 100.0])
    assert _sigma(spend, adstock_family="weibull") != pytest.approx(_sigma(spend), rel=1e-3)


@pytest.mark.parametrize(
    ("spend", "overrides"),
    [
        (np.array([100.0, 100.0]), {"target_type": "other"}),
        (np.zeros(3), {}),
    ],
)
def test_falls_back_to_the_target_scale(spend: np.ndarray, overrides: dict[str, object]) -> None:
    assert _sigma(spend, **overrides) == 7.0


def test_implied_roi_averages_the_expected_roi() -> None:
    spend = np.array([50.0, 150.0, 90.0])
    saturated = np.array([0.2, 0.7, 0.5])
    sigma = roi_scaled_coefficient_sigma(spend, saturated, expected_roi=2.0)
    assert sigma is not None
    implied = sigma * _HALF_NORMAL_MEAN * saturated.sum() / spend.sum()
    assert implied == pytest.approx(2.0, rel=1e-12)
