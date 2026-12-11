"""Unit tests for anchoring weight resolution and the FR-4.4 mixture prior (issue #18)."""

from __future__ import annotations

import math

import pytest

from wanamaker.engine.pymc import _lognormal_params_from_moments, _lognormal_prior
from wanamaker.model.spec import AnchoredPrior
from wanamaker.refresh.anchor import (
    ANCHOR_PRESETS,
    DEFAULT_ANCHOR_STRENGTH,
    resolve_anchor_weight,
)


@pytest.mark.parametrize("preset,expected", list(ANCHOR_PRESETS.items()))
def test_named_presets_resolve(preset: str, expected: float) -> None:
    assert resolve_anchor_weight(preset) == expected


def test_default_preset_is_medium() -> None:
    assert DEFAULT_ANCHOR_STRENGTH == "medium"
    assert resolve_anchor_weight(DEFAULT_ANCHOR_STRENGTH) == 0.3


def test_numeric_override_passes_through() -> None:
    assert resolve_anchor_weight(0.42) == 0.42
    assert resolve_anchor_weight(0.0) == 0.0
    assert resolve_anchor_weight(1.0) == 1.0


def test_unknown_preset_rejected() -> None:
    with pytest.raises(ValueError, match="unknown anchor strength preset"):
        resolve_anchor_weight("aggressive")


@pytest.mark.parametrize("bad", [-0.01, 1.01, 5.0])
def test_out_of_range_numeric_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        resolve_anchor_weight(bad)


# ---------------------------------------------------------------------------
# _lognormal_prior — FR-4.4 mixture for positive channel parameters
# ---------------------------------------------------------------------------


class _FakeDist:
    def __init__(self, kind: str) -> None:
        self.kind = kind

    def __call__(self, name: str, **kwargs: object) -> tuple[str, str, dict[str, object]]:
        return (self.kind, name, kwargs)

    def dist(self, **kwargs: object) -> tuple[str, dict[str, object]]:
        return (f"{self.kind}.dist", kwargs)


class _FakePyMC:
    def __init__(self) -> None:
        self.LogNormal = _FakeDist("LogNormal")
        self.Mixture = _FakeDist("Mixture")


class TestLognormalParamsFromMoments:
    def test_worked_example_matches_moment_equations(self) -> None:
        """mean=4, sd=0.4 (cv=0.1) → mu = log 4 - 0.5 log 1.01, sigma = sqrt(log 1.01)."""
        mu, sigma = _lognormal_params_from_moments(4.0, 0.4)
        assert math.isclose(mu, math.log(4.0) - 0.5 * math.log(1.01), rel_tol=1e-12)
        assert math.isclose(sigma, math.sqrt(math.log(1.01)), rel_tol=1e-12)

    def test_round_trip_recovers_mean_and_sd(self) -> None:
        mu, sigma = _lognormal_params_from_moments(2.5, 1.5)
        mean = math.exp(mu + sigma**2 / 2)
        sd = math.sqrt((math.exp(sigma**2) - 1) * math.exp(2 * mu + sigma**2))
        assert math.isclose(mean, 2.5, rel_tol=1e-9)
        assert math.isclose(sd, 1.5, rel_tol=1e-9)

    @pytest.mark.parametrize("mean,sd", [(1e-12, 1e-13), (1.0, 5.0), (2.0, 0.0)])
    def test_degenerate_inputs_stay_finite(self, mean: float, sd: float) -> None:
        mu, sigma = _lognormal_params_from_moments(mean, sd)
        assert math.isfinite(mu)
        assert math.isfinite(sigma)
        assert sigma > 0


class TestLognormalPrior:
    def test_no_anchor_uses_default(self) -> None:
        res = _lognormal_prior(_FakePyMC(), "hl", 1.0, 0.4, None)
        assert res == ("LogNormal", "hl", {"mu": 1.0, "sigma": 0.4})

    def test_weight_zero_uses_default(self) -> None:
        ap = AnchoredPrior(mean=5.0, sd=0.5, weight=0.0)
        res = _lognormal_prior(_FakePyMC(), "hl", 1.0, 0.4, ap)
        assert res == ("LogNormal", "hl", {"mu": 1.0, "sigma": 0.4})

    def test_weight_one_uses_previous_posterior(self) -> None:
        ap = AnchoredPrior(mean=4.0, sd=0.4, weight=1.0)
        kind, name, kwargs = _lognormal_prior(_FakePyMC(), "hl", 0.0, 0.5, ap)
        mu, sigma = _lognormal_params_from_moments(4.0, 0.4)
        assert (kind, name) == ("LogNormal", "hl")
        assert kwargs == {"mu": mu, "sigma": sigma}

    def test_intermediate_weight_is_exact_two_component_mixture(self) -> None:
        """w=0.3 → 0.7·LogNormal(default) + 0.3·LogNormal(previous), not averaged params."""
        ap = AnchoredPrior(mean=math.exp(1.5), sd=0.3, weight=0.3)
        kind, name, kwargs = _lognormal_prior(_FakePyMC(), "ec50", 1.0, 0.4, ap)
        mu_prev, sigma_prev = _lognormal_params_from_moments(math.exp(1.5), 0.3)
        assert (kind, name) == ("Mixture", "ec50")
        assert kwargs["w"] == pytest.approx([0.7, 0.3])
        assert kwargs["comp_dists"] == [
            ("LogNormal.dist", {"mu": 1.0, "sigma": 0.4}),
            ("LogNormal.dist", {"mu": mu_prev, "sigma": sigma_prev}),
        ]
