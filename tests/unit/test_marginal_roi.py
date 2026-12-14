"""Marginal ROI and the scaled-spend response curve (#108).

Covers the maths (``wanamaker.model.marginal``) against the closed-form Hill
derivative, the summaries the engine builds from posterior draws, the
``summary.json`` round trip and the report text.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from wanamaker.artifacts import deserialize_summary, serialize_summary
from wanamaker.engine.pymc import (
    _SCALED_SPEND_MULTIPLIERS,
    _SCALED_TOTAL_PREFIX,
    _channel_contribution_summaries,
    _overall_roi_summary,
)
from wanamaker.engine.summary import (
    ChannelContributionSummary,
    ConvergenceSummary,
    OverallRoiSummary,
    PosteriorSummary,
    PredictiveSummary,
    ResponseCurvePoint,
)
from wanamaker.model.marginal import (
    RESPONSE_CURVE_MULTIPLIERS,
    SPEND_STEP,
    marginal_roi,
    step_returns,
)
from wanamaker.model.spec import ChannelSpec, ModelSpec
from wanamaker.reports import (
    build_executive_summary_context,
    build_showcase_context,
    render_executive_summary,
    render_showcase,
)
from wanamaker.transforms.saturation import hill_saturation
from wanamaker.trust_card.card import TrustCard, TrustDimension, TrustStatus


class _MinMaxIntervals:
    """Stands in for ArviZ, which the fast suite must not import.

    The summaries only call ``hdi``; with two draws the range is as good an
    interval as any, and these tests check means and ordering, not widths.
    """

    @staticmethod
    def hdi(values: np.ndarray, hdi_prob: float) -> np.ndarray:
        return np.array([np.min(values), np.max(values)])


az = _MinMaxIntervals()

# ---------------------------------------------------------------------------
# The maths
# ---------------------------------------------------------------------------


def _hill_total(spend: np.ndarray, coefficient: float, ec50: float, slope: float) -> float:
    return float(coefficient * np.sum(hill_saturation(spend, ec50=ec50, slope=slope)))


@pytest.mark.parametrize(
    ("spend_per_period", "ec50", "slope"),
    [(100.0, 150.0, 1.3), (400.0, 150.0, 1.0), (50.0, 300.0, 2.0)],
)
def test_marginal_roi_matches_the_hill_derivative(
    spend_per_period: float, ec50: float, slope: float
) -> None:
    """No carryover, same spend every period: mROI is the Hill curve's slope.

    d/dx [b x^s / (x^s + k^s)] = b s k^s x^(s-1) / (x^s + k^s)^2
    """
    coefficient = 1000.0
    spend = np.full(4, spend_per_period)
    base = _hill_total(spend, coefficient, ec50, slope)
    stepped = _hill_total(spend * (1.0 + SPEND_STEP), coefficient, ec50, slope)

    [mroi] = marginal_roi(np.array([base]), np.array([stepped]), float(spend.sum()))

    x, k, s = spend_per_period, ec50, slope
    derivative = coefficient * s * k**s * x ** (s - 1) / (x**s + k**s) ** 2
    # A 1 % step is a secant, not a tangent: it agrees to about 1 %.
    assert mroi == pytest.approx(derivative, rel=0.01)


def test_marginal_roi_is_below_average_roi_under_diminishing_returns() -> None:
    """Slope 1 is concave everywhere, so the next dollar returns less."""
    spend = np.array([100.0, 300.0, 200.0])
    base = _hill_total(spend, 500.0, 200.0, 1.0)
    stepped = _hill_total(spend * 1.01, 500.0, 200.0, 1.0)

    [mroi] = marginal_roi(np.array([base]), np.array([stepped]), float(spend.sum()))

    assert 0.0 < mroi < base / spend.sum()


def test_marginal_roi_rejects_zero_spend() -> None:
    with pytest.raises(ValueError, match="total_spend must be positive"):
        marginal_roi(np.array([0.0]), np.array([0.0]), 0.0)


def test_step_returns_worked_example() -> None:
    """Spend 200. Contribution 200, 260, 300 at half, three-quarter, full spend.

    First 100 of spend returned 200 (2.0 per unit); the next 50 returned 60
    (1.2); the next 50 returned 40 (0.8).
    """
    totals = np.array([[200.0], [260.0], [300.0]])
    returns = step_returns(totals, (0.5, 0.75, 1.0), 200.0)
    np.testing.assert_allclose(returns[:, 0], [2.0, 1.2, 0.8])


def test_step_returns_rejects_unordered_multipliers() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        step_returns(np.zeros((2, 1)), (1.0, 0.5), 100.0)


# ---------------------------------------------------------------------------
# Summaries from posterior draws
# ---------------------------------------------------------------------------

# Two draws. tv spends 50 then 150 (total 200); search 25 then 75 (total 100).
#
#                     draw 0   draw 1
#   tv total            300      200     average ROI 1.5, 1.0
#   tv at 1.01x         301.6    201.0   mROI (1.6, 1.0) / 2 = 0.8, 0.5
#   search total        200      300     average ROI 2.0, 3.0
#   search at 1.01x     201.5    302.0   mROI (1.5, 2.0) / 1 = 1.5, 2.0
#
#   all media ROI   = 500 / 300 in both draws
#   all media mROI  = (1.6 + 1.5) / 3, (1.0 + 2.0) / 3
_TV_SCALED = {0.5: [200.0, 120.0], 0.75: [260.0, 165.0], 1.25: [330.0, 225.0], 1.5: [350.0, 240.0]}
_TV_STEPPED = [301.6, 201.0]
_SEARCH_SCALED = {0.5: [120.0, 180.0], 0.75: [165.0, 245.0], 1.25: [230.0, 345.0]}
_SEARCH_STEPPED = [201.5, 302.0]


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "revenue": [1000.0, 1100.0],
            "tv": [50.0, 150.0],
            "search": [25.0, 75.0],
            "radio": [10.0, 10.0],
        }
    )


def _spec(*names: str) -> ModelSpec:
    return ModelSpec(
        channels=[ChannelSpec(name=name, category="linear_tv") for name in names],
        target_column="revenue",
        date_column=None,
    )


def _scaled_vars(channel: str, scaled: dict[float, list[float]], stepped: list[float]) -> dict:
    out = {}
    for index, multiplier in enumerate(_SCALED_SPEND_MULTIPLIERS):
        draws = stepped if multiplier == 1.0 + SPEND_STEP else scaled.get(multiplier, [1.0, 1.0])
        out[f"{_SCALED_TOTAL_PREFIX}{channel}__{index}"] = (("chain", "draw"), [draws])
    return out


def _posterior() -> xr.Dataset:
    return xr.Dataset(
        {
            "contribution__tv": (("chain", "draw", "time"), [[[100.0, 200.0], [80.0, 120.0]]]),
            "contribution__search": (
                ("chain", "draw", "time"),
                [[[50.0, 150.0], [100.0, 200.0]]],
            ),
            "contribution__radio": (("chain", "draw", "time"), [[[5.0, 5.0], [15.0, 15.0]]]),
            **_scaled_vars("tv", _TV_SCALED, _TV_STEPPED),
            **_scaled_vars("search", _SEARCH_SCALED, _SEARCH_STEPPED),
        }
    )


def test_channel_summary_reports_marginal_roi_and_response_curve() -> None:
    [tv] = _channel_contribution_summaries(_posterior(), _spec("tv"), _frame(), az)

    assert tv.roi_mean == pytest.approx(1.25)
    assert tv.mroi_mean == pytest.approx(0.65)
    assert tv.mroi_hdi_low <= tv.mroi_mean <= tv.mroi_hdi_high
    assert tv.mroi_evaluation_spend == pytest.approx(200.0)

    curve = tv.response_curve
    assert [p.spend_multiplier for p in curve] == list(RESPONSE_CURVE_MULTIPLIERS)
    assert [p.total_spend for p in curve] == pytest.approx([100.0, 150.0, 200.0, 250.0, 300.0])
    assert [p.contribution_mean for p in curve] == pytest.approx(
        [160.0, 212.5, 250.0, 277.5, 295.0]
    )
    # draw 0: 2.0, 1.2, 0.8, 0.6, 0.4; draw 1: 1.2, 0.9, 0.7, 0.5, 0.3
    assert [p.step_roi_mean for p in curve] == pytest.approx([1.6, 1.05, 0.75, 0.55, 0.35])


def test_spend_invariant_channel_reports_no_marginal_roi() -> None:
    """Constant spend: the curve's shape is prior-only, so none is reported."""
    [radio] = _channel_contribution_summaries(_posterior(), _spec("radio"), _frame(), az)

    assert radio.spend_invariant
    assert radio.mroi_mean is None
    assert radio.response_curve is None


def test_posterior_without_scaled_totals_reports_no_marginal_roi() -> None:
    """A posterior saved before scaled totals were recorded still summarises."""
    posterior = _posterior()[["contribution__tv"]]
    [tv] = _channel_contribution_summaries(posterior, _spec("tv"), _frame(), az)

    assert tv.roi_mean == pytest.approx(1.25)
    assert tv.mroi_mean is None


def test_overall_roi_spreads_the_step_across_the_mix() -> None:
    spec = _spec("tv", "search", "radio")
    channels = _channel_contribution_summaries(_posterior(), spec, _frame(), az)

    overall = _overall_roi_summary(_posterior(), spec, _frame(), channels, az)

    # Average ROI covers radio too: (300+200+10)/320 and (200+300+30)/320.
    assert overall.total_spend == pytest.approx(320.0)
    assert overall.roi_mean == pytest.approx((510.0 / 320.0 + 530.0 / 320.0) / 2)
    # Marginal ROI leaves radio out: it has none.
    assert overall.mroi_channels == ["tv", "search"]
    assert overall.mroi_evaluation_spend == pytest.approx(300.0)
    assert overall.mroi_mean == pytest.approx((3.1 / 3.0 + 3.0 / 3.0) / 2)


def test_overall_roi_is_none_without_spend() -> None:
    frame = _frame().assign(tv=0.0)
    channels = _channel_contribution_summaries(_posterior(), _spec("tv"), frame, az)
    assert _overall_roi_summary(_posterior(), _spec("tv"), frame, channels, az) is None


# ---------------------------------------------------------------------------
# summary.json and reports
# ---------------------------------------------------------------------------


def _reported_summary() -> PosteriorSummary:
    spec = _spec("tv", "search", "radio")
    channels = _channel_contribution_summaries(_posterior(), spec, _frame(), az)
    periods = ["2024-01-01", "2024-01-08"]
    return PosteriorSummary(
        channel_contributions=channels,
        convergence=ConvergenceSummary(
            max_r_hat=1.0, min_ess_bulk=500.0, n_divergences=0, n_chains=4, n_draws=1000
        ),
        in_sample_predictive=PredictiveSummary(
            periods=periods, mean=[1000.0, 1100.0], hdi_low=[900.0, 1000.0], hdi_high=[1100, 1200]
        ),
        periods=periods,
        overall_roi=_overall_roi_summary(_posterior(), spec, _frame(), channels, az),
    )


def _card() -> TrustCard:
    return TrustCard(
        dimensions=[TrustDimension(name="convergence", status=TrustStatus.PASS, explanation="ok")]
    )


def test_summary_round_trips_marginal_roi() -> None:
    summary = _reported_summary()

    restored = deserialize_summary(serialize_summary(summary))

    assert restored == summary
    assert isinstance(restored.overall_roi, OverallRoiSummary)
    assert isinstance(restored.channel_contributions[0].response_curve[0], ResponseCurvePoint)


def test_summary_without_marginal_roi_still_loads() -> None:
    """Summaries written before these fields existed have none of them."""
    old = PosteriorSummary(
        channel_contributions=[
            ChannelContributionSummary(channel="tv", mean_contribution=1.0, hdi_low=0, hdi_high=2)
        ]
    )
    restored = deserialize_summary(serialize_summary(old))
    assert restored.overall_roi is None
    assert restored.channel_contributions[0].mroi_mean is None


def test_executive_summary_shows_average_and_marginal_roi() -> None:
    context = build_executive_summary_context(_reported_summary(), _card())
    text = render_executive_summary(context)

    assert "| Channel | Average ROI | 95% credible interval | Marginal ROI |" in text
    assert "| `tv` | 1.25 |" in text
    assert "| 0.65 |" in text
    assert "| `radio` | n/a | n/a | n/a | n/a | weak (spend invariant) |" in text
    assert "| **All paid media** |" in text
    assert "can have a low marginal ROI" in text


def _squash(text: str) -> str:
    return " ".join(text.split())


def test_executive_summary_says_what_the_combined_marginal_roi_leaves_out() -> None:
    """Radio never varied: the marginal figure covers 300 of 320 in spend."""
    context = build_executive_summary_context(_reported_summary(), _card())
    text = _squash(render_executive_summary(context))

    assert context["marginal_coverage"] == {"left_out": ["radio"], "share": 300.0 / 320.0}
    assert "(94% of spend)" in text
    assert "together account for 94% of spend. It leaves out `radio`:" in text
    assert "every channel at once" not in text


def test_executive_summary_with_full_coverage_describes_every_channel() -> None:
    spec = _spec("tv", "search")
    channels = _channel_contribution_summaries(_posterior(), spec, _frame(), az)
    summary = dataclasses.replace(
        _reported_summary(),
        channel_contributions=channels,
        overall_roi=_overall_roi_summary(_posterior(), spec, _frame(), channels, az),
    )
    context = build_executive_summary_context(summary, _card())
    text = _squash(render_executive_summary(context))

    assert context["marginal_coverage"] is None
    assert "return on 1% more spend on every channel at once" in text
    assert "of spend)" not in text


def test_executive_summary_without_marginal_roi_keeps_the_average_table() -> None:
    summary = PosteriorSummary(
        channel_contributions=[
            ChannelContributionSummary(
                channel="tv",
                mean_contribution=100.0,
                hdi_low=90.0,
                hdi_high=110.0,
                roi_mean=2.0,
                roi_hdi_low=1.9,
                roi_hdi_high=2.1,
            )
        ],
        periods=["2024-01-01"],
    )
    text = render_executive_summary(build_executive_summary_context(summary, _card()))

    assert "| Channel | ROI (mean) | 95% credible interval | Confidence |" in text
    assert "Marginal ROI" not in text


def test_showcase_shows_marginal_roi_and_step_returns() -> None:
    context = build_showcase_context(
        _reported_summary(),
        _card(),
        title="Test",
        run_id="abc123de_20260101T000000Z",
        generated_at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
        runtime_mode="quick",
        package_version="0.1.0",
        data_hash="deadbeef",
        run_fingerprint="abc123",
        engine_label="pymc",
    )
    html = render_showcase(context)

    assert "Average and marginal ROI" in html
    assert "All paid media" in html
    assert ", 94% of spend" in html
    assert "It leaves out radio:" in _squash(html)
    assert "Return on each further step of spend" in html
    assert "<th>150%</th>" in html
