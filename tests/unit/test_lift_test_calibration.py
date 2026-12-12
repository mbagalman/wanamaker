"""Unit tests for lift-test calibration wiring (issue #16)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from wanamaker.cli import _load_lift_priors_if_any
from wanamaker.config import (
    CalibrationConfig,
    ChannelConfig,
    DataConfig,
    LiftTestCalibrationConfig,
    WanamakerConfig,
)
from wanamaker.data.io import load_lift_test_csv
from wanamaker.engine.pymc import _add_lift_test_calibration, _coefficient_prior
from wanamaker.model.builder import build_model_spec, pool_lift_priors
from wanamaker.model.spec import LiftPrior, LiftTestWindow


def _write_lift_csv(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "lift_tests.csv"
    path.write_text(content, encoding="utf-8")
    return path


def _config(tmp_path: Path, lift_test_csv: Path | None = None) -> WanamakerConfig:
    data_csv = tmp_path / "data.csv"
    data_csv.write_text(
        "week,revenue,search,tv\n2024-01-01,100,10,20\n2024-01-08,110,12,22\n",
        encoding="utf-8",
    )
    return WanamakerConfig(
        data=DataConfig(
            csv_path=data_csv,
            date_column="week",
            target_column="revenue",
            spend_columns=["search", "tv"],
            lift_test_csv=lift_test_csv,
        ),
        channels=[
            ChannelConfig(name="search", category="paid_search"),
            ChannelConfig(name="tv", category="linear_tv"),
        ],
    )


def test_load_lift_test_csv_parses_dates_and_numeric_fields(tmp_path: Path) -> None:
    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.2,2.8\n",
    )

    df = load_lift_test_csv(path)

    assert list(df.columns) == [
        "channel",
        "test_start",
        "test_end",
        "roi_estimate",
        "roi_ci_lower",
        "roi_ci_upper",
    ]
    assert df.loc[0, "channel"] == "search"
    assert pd.api.types.is_datetime64_any_dtype(df["test_start"])
    assert df.loc[0, "roi_estimate"] == pytest.approx(2.0)


def test_load_lift_test_csv_requires_all_columns(tmp_path: Path) -> None:
    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower\n"
        "search,2024-01-01,2024-01-14,2.0,1.2\n",
    )

    with pytest.raises(ValueError, match="does not match any supported schema"):
        load_lift_test_csv(path)


def test_load_lift_test_csv_allows_multiple_rows_per_channel(tmp_path: Path) -> None:
    """Multiple rows for the same channel are now allowed (#78). They're
    pooled in ``model.builder._load_lift_test_priors``; the loader just
    preserves them."""
    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.2,2.8\n"
        "search,2024-02-01,2024-02-14,2.2,1.4,3.0\n",
    )

    df = load_lift_test_csv(path)
    assert len(df) == 2
    assert (df["channel"] == "search").all()


def test_load_lift_test_csv_warns_on_overlapping_test_windows(tmp_path: Path) -> None:
    """Two tests for the same channel with overlapping date windows
    violate the independence assumption the pooling formula relies on
    (#78). The loader still returns the rows; it just warns."""
    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-31,2.0,1.2,2.8\n"
        # Overlaps with the first row (2024-01-01..31).
        "search,2024-01-15,2024-02-14,2.2,1.4,3.0\n",
    )

    with pytest.warns(UserWarning, match="overlapping test windows"):
        df = load_lift_test_csv(path)

    assert len(df) == 2


def test_load_lift_test_csv_does_not_warn_on_disjoint_windows(tmp_path: Path) -> None:
    """Two tests for the same channel with disjoint date windows are the
    intended use case for pooling and should not warn."""
    import warnings as _warnings

    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.2,2.8\n"
        "search,2024-02-01,2024-02-14,2.2,1.4,3.0\n",
    )

    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        df = load_lift_test_csv(path)

    assert len(df) == 2


def test_load_lift_test_csv_rejects_invalid_interval(tmp_path: Path) -> None:
    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,2.8,1.2\n",
    )

    with pytest.raises(ValueError, match="roi_ci_upper <= roi_ci_lower"):
        load_lift_test_csv(path)


def test_load_lift_test_csv_warns_on_legacy_schema(tmp_path: Path) -> None:
    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,lift_estimate,ci_lower,ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.2,2.8\n",
    )

    with pytest.warns(FutureWarning, match="uses legacy columns"):
        df = load_lift_test_csv(path)

    assert "roi_estimate" in df.columns
    assert df.loc[0, "roi_estimate"] == pytest.approx(2.0)


def test_load_lift_test_csv_handles_outcome_schema(tmp_path: Path) -> None:
    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,incremental_outcome,incremental_spend,ci_lower_outcome,ci_upper_outcome\n"
        "search,2024-01-01,2024-01-14,100,50,60,140\n",
    )

    df = load_lift_test_csv(path)

    assert "roi_estimate" in df.columns
    assert df.loc[0, "roi_estimate"] == pytest.approx(2.0)
    assert df.loc[0, "roi_ci_lower"] == pytest.approx(1.2)
    assert df.loc[0, "roi_ci_upper"] == pytest.approx(2.8)


def test_load_lift_test_csv_rejects_mixed_schemas(tmp_path: Path) -> None:
    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper,lift_estimate,ci_lower,ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.2,2.8,2.0,1.2,2.8\n",
    )

    with pytest.raises(ValueError, match="mixes multiple schemas"):
        load_lift_test_csv(path)


def test_load_lift_test_csv_outcome_schema_rejects_non_numeric(tmp_path: Path) -> None:
    path = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,incremental_outcome,incremental_spend,ci_lower_outcome,ci_upper_outcome\n"
        "search,2024-01-01,2024-01-14,abc,50,60,140\n",
    )

    # pd.to_numeric(errors="raise") drops down to a base ValueError
    with pytest.raises(ValueError, match="Unable to parse string"):
        load_lift_test_csv(path)


def test_build_model_spec_converts_lift_tests_to_priors(tmp_path: Path) -> None:
    lift_csv = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.216014,2.783986\n",
    )

    spec = build_model_spec(_config(tmp_path, lift_csv))

    assert set(spec.lift_test_priors) == {"search"}
    prior = spec.lift_test_priors["search"]
    assert prior.mean_roi == pytest.approx(2.0)
    assert prior.sd_roi == pytest.approx(0.4, rel=1e-6)
    assert prior.confidence == pytest.approx(0.95)


def test_build_model_spec_uses_calibration_config_priors(tmp_path: Path) -> None:
    data_csv = tmp_path / "data.csv"
    data_csv.write_text("week,revenue,search\n2024-01-01,100,10\n", encoding="utf-8")
    lift_csv = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.216014,2.783986\n",
    )

    cfg = WanamakerConfig(
        data=DataConfig(
            csv_path=data_csv,
            date_column="week",
            target_column="revenue",
            spend_columns=["search"],
        ),
        channels=[ChannelConfig(name="search", category="paid_search")],
        calibration=CalibrationConfig(lift_tests=LiftTestCalibrationConfig(path=lift_csv)),
    )

    spec = build_model_spec(cfg)
    assert set(spec.lift_test_priors) == {"search"}
    prior = spec.lift_test_priors["search"]
    assert prior.mean_roi == pytest.approx(2.0)


def test_cli_lift_prior_helper_uses_calibration_config(tmp_path: Path) -> None:
    data_csv = tmp_path / "data.csv"
    data_csv.write_text("week,revenue,search\n2024-01-01,100,10\n", encoding="utf-8")
    lift_csv = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.216014,2.783986\n",
    )

    cfg = WanamakerConfig(
        data=DataConfig(
            csv_path=data_csv,
            date_column="week",
            target_column="revenue",
            spend_columns=["search"],
        ),
        channels=[ChannelConfig(name="search", category="paid_search")],
        calibration=CalibrationConfig(lift_tests=LiftTestCalibrationConfig(path=lift_csv)),
    )

    priors = _load_lift_priors_if_any(cfg)

    assert priors is not None
    assert set(priors) == {"search"}
    assert priors["search"].mean_roi == pytest.approx(2.0)


def test_config_rejects_conflicting_lift_test_paths(tmp_path: Path) -> None:
    data_csv = tmp_path / "data.csv"
    data_csv.write_text("week,revenue,search\n2024-01-01,100,10\n", encoding="utf-8")
    lift_csv = tmp_path / "lift_tests.csv"
    lift_csv.write_text(
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.2,2.8\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Cannot specify both"):
        WanamakerConfig(
            data=DataConfig(
                csv_path=data_csv,
                date_column="week",
                target_column="revenue",
                spend_columns=["search"],
                lift_test_csv=lift_csv,
            ),
            channels=[ChannelConfig(name="search", category="paid_search")],
            calibration=CalibrationConfig(lift_tests=LiftTestCalibrationConfig(path=lift_csv)),
        )


def test_build_model_spec_rejects_lift_test_for_unknown_channel(tmp_path: Path) -> None:
    lift_csv = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "social,2024-01-01,2024-01-14,2.0,1.2,2.8\n",
    )

    with pytest.raises(ValueError, match="not configured"):
        build_model_spec(_config(tmp_path, lift_csv))


def test_lift_tests_do_not_modify_adstock_or_saturation_priors(tmp_path: Path) -> None:
    base = build_model_spec(_config(tmp_path))
    lift_csv = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.2,2.8\n",
    )
    calibrated = build_model_spec(_config(tmp_path, lift_csv))

    assert calibrated.channel_priors == base.channel_priors
    assert calibrated.lift_test_priors["search"].mean_roi == pytest.approx(2.0)


class _FakePM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, object]]] = []

    def HalfNormal(self, name: str, **kwargs: object) -> str:  # noqa: N802
        self.calls.append(("HalfNormal", name, kwargs))
        return "half-normal"

    def TruncatedNormal(self, name: str, **kwargs: object) -> str:  # noqa: N802
        self.calls.append(("TruncatedNormal", name, kwargs))
        return "truncated-normal"

    def Normal(self, name: str, **kwargs: object) -> str:  # noqa: N802
        self.calls.append(("Normal", name, kwargs))
        return "normal"


def test_pymc_lift_test_calibration_observes_implied_roi(tmp_path: Path) -> None:
    """Lift-test calibration attaches a Normal likelihood on implied ROI, not on coefficient."""
    lift_csv = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.216014,2.783986\n",
    )
    spec = build_model_spec(_config(tmp_path, lift_csv))
    fake_pm = _FakePM()

    result = _add_lift_test_calibration(
        pm=fake_pm,
        name="lift_test__search",
        implied_roi="implied_roi_tensor",
        lift_prior=spec.lift_test_priors["search"],
    )

    assert result == "normal"
    assert fake_pm.calls == [
        (
            "Normal",
            "lift_test__search",
            {
                "mu": "implied_roi_tensor",
                "sigma": pytest.approx(0.4),
                "observed": pytest.approx(2.0),
            },
        )
    ]


def test_pymc_coefficient_prior_uses_default_without_anchor() -> None:
    fake_pm = _FakePM()

    result = _coefficient_prior(
        pm=fake_pm,
        name="channel__tv__coefficient",
        anchor_prior=None,
        default_sigma=10.0,
    )

    assert result == "half-normal"
    assert fake_pm.calls == [("HalfNormal", "channel__tv__coefficient", {"sigma": 10.0})]


# ---------------------------------------------------------------------------
# Multi-test-per-channel pooling (#78)
# ---------------------------------------------------------------------------


class TestPoolLiftPriors:
    """Worked-example tests for the precision-weighted pooling formula."""

    def test_single_prior_passes_through_with_n_tests_one(self) -> None:
        """A single-element pool should be the input itself, with
        ``n_tests=1`` made explicit even if the input had a default."""
        original = LiftPrior(mean_roi=2.0, sd_roi=0.5)
        pooled = pool_lift_priors([original])
        assert pooled.mean_roi == pytest.approx(2.0)
        assert pooled.sd_roi == pytest.approx(0.5)
        assert pooled.n_tests == 1

    def test_two_equal_precision_priors_average_means_and_shrink_sd(self) -> None:
        """Equal precisions → average mean; pooled sd = σ / √2."""
        priors = [
            LiftPrior(mean_roi=1.0, sd_roi=0.5),
            LiftPrior(mean_roi=3.0, sd_roi=0.5),
        ]
        pooled = pool_lift_priors(priors)
        assert pooled.mean_roi == pytest.approx(2.0)
        # σ_pooled = √(1 / (1/0.25 + 1/0.25)) = √(1/8) = 0.3536...
        assert pooled.sd_roi == pytest.approx(0.5 / math.sqrt(2))
        assert pooled.n_tests == 2

    def test_unequal_precision_pulls_toward_tighter_estimate(self) -> None:
        """A tight test should dominate a wide test in the pooled mean."""
        # σ1 = 0.1, σ2 = 1.0 → precisions 100, 1.
        # μ_pooled = (1.0*100 + 3.0*1) / 101 ≈ 1.0198
        priors = [
            LiftPrior(mean_roi=1.0, sd_roi=0.1),
            LiftPrior(mean_roi=3.0, sd_roi=1.0),
        ]
        pooled = pool_lift_priors(priors)
        assert pooled.mean_roi == pytest.approx(1.0198, abs=1e-3)
        # σ_pooled = √(1/101) ≈ 0.0995
        assert pooled.sd_roi == pytest.approx(math.sqrt(1.0 / 101.0), rel=1e-6)
        # And the pooled sd is below even the tighter input — that is the
        # whole point of pooling additional information.
        assert pooled.sd_roi < 0.1

    def test_pooled_n_tests_sums_inputs(self) -> None:
        """Pooling already-pooled priors keeps ``n_tests`` cumulative."""
        a = pool_lift_priors(
            [
                LiftPrior(mean_roi=2.0, sd_roi=0.5),
                LiftPrior(mean_roi=2.5, sd_roi=0.5),
            ]
        )
        b = LiftPrior(mean_roi=1.5, sd_roi=0.3)
        combined = pool_lift_priors([a, b])
        assert a.n_tests == 2
        assert combined.n_tests == 3

    def test_pool_with_empty_list_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            pool_lift_priors([])


class TestMultipleLiftTestsPerChannel:
    """End-to-end tests through ``build_model_spec``."""

    def test_pooled_prior_is_tighter_than_single_test_prior(self, tmp_path: Path) -> None:
        # Write two distinct CSVs side by side; helper overwrites a single
        # path so we use sub-directories to keep them apart.
        single_dir = tmp_path / "single"
        single_dir.mkdir()
        double_dir = tmp_path / "double"
        double_dir.mkdir()
        single = _write_lift_csv(
            single_dir,
            "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
            "search,2024-01-01,2024-01-14,2.0,1.6,2.4\n",
        )
        double = _write_lift_csv(
            double_dir,
            "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
            "search,2024-01-01,2024-01-14,2.0,1.6,2.4\n"
            "search,2024-02-01,2024-02-14,2.0,1.6,2.4\n",
        )

        single_spec = build_model_spec(_config(tmp_path, single))
        double_spec = build_model_spec(_config(tmp_path, double))

        single_prior = single_spec.lift_test_priors["search"]
        double_prior = double_spec.lift_test_priors["search"]

        # Same point estimate.
        assert single_prior.mean_roi == pytest.approx(double_prior.mean_roi)
        # Pooled sd is √2 times tighter (two equal-precision tests).
        assert double_prior.sd_roi == pytest.approx(
            single_prior.sd_roi / math.sqrt(2),
            rel=1e-6,
        )
        # n_tests reflects both rows.
        assert single_prior.n_tests == 1
        assert double_prior.n_tests == 2

    def test_unknown_channel_still_fails(self, tmp_path: Path) -> None:
        """Multi-row support doesn't relax the unknown-channel check."""
        path = _write_lift_csv(
            tmp_path,
            "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
            "ghost,2024-01-01,2024-01-14,2.0,1.6,2.4\n"
            "ghost,2024-02-01,2024-02-14,2.0,1.6,2.4\n",
        )
        with pytest.raises(ValueError, match="not configured"):
            build_model_spec(_config(tmp_path, path))


class TestTrustCardReportsPooledTestCount:
    """The Trust Card calibration message should report the total number
    of underlying lift-test rows, not the number of channels."""

    def test_message_counts_tests_not_channels(self) -> None:
        from wanamaker.engine.summary import ChannelContributionSummary
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        contributions = [
            ChannelContributionSummary(
                channel="search",
                mean_contribution=100.0,
                hdi_low=80.0,
                hdi_high=120.0,
                roi_mean=2.0,
                roi_hdi_low=1.6,
                roi_hdi_high=2.4,
                observed_spend_min=10.0,
                observed_spend_max=50.0,
            ),
        ]
        # One channel, but the underlying prior pooled three rows.
        priors = {
            "search": LiftPrior(mean_roi=2.0, sd_roi=0.2, n_tests=3),
        }

        result = lift_test_consistency_dimension(contributions, priors)
        # Must say "3 lift tests", not "1 lift test".
        assert "3 lift tests" in result.explanation


# ---------------------------------------------------------------------------
# Test windows (FR-1.3): each test is compared over the dates it ran
# ---------------------------------------------------------------------------


def test_build_model_spec_keeps_each_test_window(tmp_path: Path) -> None:
    lift_csv = _write_lift_csv(
        tmp_path,
        "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
        "search,2024-01-01,2024-01-14,2.0,1.216014,2.783986\n"
        "search,2024-03-04,2024-03-17,3.0,2.216014,3.783986\n",
    )

    prior = build_model_spec(_config(tmp_path, lift_csv)).lift_test_priors["search"]

    assert prior.n_tests == 2
    assert [(w.test_start, w.test_end, w.mean_roi) for w in prior.windows] == [
        ("2024-01-01", "2024-01-14", 2.0),
        ("2024-03-04", "2024-03-17", 3.0),
    ]
    assert all(w.sd_roi == pytest.approx(0.4, rel=1e-6) for w in prior.windows)


def test_lift_test_window_rejects_reversed_dates() -> None:
    with pytest.raises(ValueError, match="before test_start"):
        LiftTestWindow("2024-02-01", "2024-01-01", mean_roi=1.0, sd_roi=0.1)


def _search_contribution(roi_mean: float, low: float, high: float) -> object:
    from wanamaker.engine.summary import ChannelContributionSummary

    return ChannelContributionSummary(
        channel="search",
        mean_contribution=100.0,
        hdi_low=80.0,
        hdi_high=120.0,
        roi_mean=roi_mean,
        roi_hdi_low=low,
        roi_hdi_high=high,
    )


def _window_row(roi_mean: float, low: float, high: float) -> object:
    from wanamaker.engine.summary import LiftTestWindowSummary

    return LiftTestWindowSummary(
        channel="search",
        test_start="2024-01-01",
        test_end="2024-01-14",
        n_periods=2,
        spend=1000.0,
        roi_mean=roi_mean,
        roi_hdi_low=low,
        roi_hdi_high=high,
        lift_roi_mean=2.0,
        lift_roi_sd=0.2,
    )


_DATED_PRIOR = LiftPrior(
    mean_roi=2.0,
    sd_roi=0.2,
    windows=(LiftTestWindow("2024-01-01", "2024-01-14", mean_roi=2.0, sd_roi=0.2),),
)


class TestTrustCardComparesTestWindows:
    def test_window_roi_decides_not_full_history_roi(self) -> None:
        from wanamaker.trust_card.card import TrustStatus
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        # Full-history ROI agrees with the test; ROI over the test's own
        # weeks does not. The window is what was calibrated, so it decides.
        result = lift_test_consistency_dimension(
            [_search_contribution(2.0, 1.8, 2.2)],
            {"search": _DATED_PRIOR},
            lift_test_windows=[_window_row(0.8, 0.6, 1.0)],
        )
        assert result.status == TrustStatus.WEAK
        assert "search conflicts with test" in result.explanation

    def test_agreeing_window_passes_even_if_full_history_differs(self) -> None:
        from wanamaker.trust_card.card import TrustStatus
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        result = lift_test_consistency_dimension(
            [_search_contribution(0.8, 0.6, 1.0)],
            {"search": _DATED_PRIOR},
            lift_test_windows=[_window_row(2.0, 1.8, 2.2)],
        )
        assert result.status == TrustStatus.PASS

    def test_summary_without_window_rows_uses_full_history(self) -> None:
        # Runs fit before window calibration were calibrated over the full
        # window, so they are still compared there.
        from wanamaker.trust_card.card import TrustStatus
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        result = lift_test_consistency_dimension(
            [_search_contribution(0.8, 0.6, 1.0)],
            {"search": _DATED_PRIOR},
            lift_test_windows=None,
        )
        assert result.status == TrustStatus.WEAK

    def test_dated_prior_with_no_matching_row_is_missing(self) -> None:
        from wanamaker.trust_card.card import TrustStatus
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        result = lift_test_consistency_dimension(
            [_search_contribution(2.0, 1.8, 2.2)],
            {"search": _DATED_PRIOR},
            lift_test_windows=[],
        )
        assert result.status == TrustStatus.MODERATE
        assert "missing posterior summary" in result.explanation

    def test_explains_what_the_comparison_can_and_cannot_show(self) -> None:
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        result = lift_test_consistency_dimension(
            [_search_contribution(2.0, 1.8, 2.2)],
            {"search": _DATED_PRIOR},
            lift_test_windows=[_window_row(2.0, 1.8, 2.2)],
        )
        assert "is not independent confirmation" in result.explanation
        assert "not the return on the extra spend alone" in result.explanation
        assert "overlapping dates" not in result.explanation

    @pytest.mark.parametrize(
        ("second_start", "overlaps"), [("2024-01-14", True), ("2024-01-15", False)]
    )
    def test_overlapping_tests_are_flagged(self, second_start: str, overlaps: bool) -> None:
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        prior = LiftPrior(
            mean_roi=2.0,
            sd_roi=0.2,
            n_tests=2,
            windows=(
                *_DATED_PRIOR.windows,
                LiftTestWindow(second_start, "2024-01-31", mean_roi=2.0, sd_roi=0.2),
            ),
        )
        result = lift_test_consistency_dimension(
            [_search_contribution(2.0, 1.8, 2.2)],
            {"search": prior},
            lift_test_windows=[_window_row(2.0, 1.8, 2.2)] * 2,
        )
        assert ("search has tests with overlapping dates" in result.explanation) is overlaps

    def test_tests_pulling_in_different_directions_are_both_reported(self) -> None:
        from wanamaker.trust_card.card import TrustStatus
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        result = lift_test_consistency_dimension(
            [_search_contribution(2.0, 1.8, 2.2)],
            {"search": _DATED_PRIOR},
            lift_test_windows=[_window_row(1.4, 1.2, 1.8), _window_row(2.6, 2.2, 2.8)],
        )
        assert result.status == TrustStatus.MODERATE
        assert "search sits below one test and above another" in result.explanation


def test_summary_round_trips_lift_test_windows() -> None:
    from wanamaker.artifacts import deserialize_summary, serialize_summary
    from wanamaker.engine.summary import PosteriorSummary

    summary = PosteriorSummary(lift_test_windows=[_window_row(1.9, 1.5, 2.3)])
    assert deserialize_summary(serialize_summary(summary)) == summary
    assert deserialize_summary(serialize_summary(PosteriorSummary())).lift_test_windows is None


def _comparison_fit(
    roi: tuple[float, float, float],
    *,
    r_hat: float | None = 1.0,
    ess: float | None = 900.0,
    divergences: int = 0,
):
    from wanamaker.engine.summary import ConvergenceSummary, FitWithoutLiftTests

    return FitWithoutLiftTests(
        channel_contributions=[_search_contribution(*roi)],
        lift_test_windows=[_window_row(*roi)],
        convergence=ConvergenceSummary(
            max_r_hat=r_hat, min_ess_bulk=ess, n_divergences=divergences, n_chains=4, n_draws=1000
        ),
    )


class TestTrustCardChecksTestsAgainstFitWithoutThem:
    """The calibrated ROI below always matches the test (2.0 ± 0.2, so a 95%
    interval of 1.61 to 2.39); only the fit without tests varies."""

    @staticmethod
    def _check(comparison, prior=None):
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        return lift_test_consistency_dimension(
            [_search_contribution(2.0, 1.8, 2.2)],
            {"search": prior or _DATED_PRIOR},
            lift_test_windows=[_window_row(2.0, 1.8, 2.2)],
            without_lift_tests=comparison,
        )

    @pytest.mark.parametrize("prior", [None, LiftPrior(mean_roi=2.0, sd_roi=0.2)])
    @pytest.mark.parametrize(
        ("roi", "status"),
        [
            ((0.8, 0.1, 1.60), "weak"),
            ((0.8, 0.1, 1.62), "pass"),
            ((3.0, 2.38, 3.6), "pass"),
            ((3.0, 2.40, 3.6), "weak"),
        ],
    )
    def test_weak_exactly_when_intervals_do_not_overlap(self, roi, status, prior) -> None:
        assert self._check(_comparison_fit(roi), prior).status.value == status

    def test_conflict_is_explained_and_not_also_called_agreement(self) -> None:
        result = self._check(_comparison_fit((0.8, 0.1, 1.5)))
        assert (
            "search conflicts with what the model finds without the tests "
            "(ROI 0.10 to 1.50 against the test's 1.61 to 2.39)" in result.explanation
        )
        assert "default assumptions" in result.explanation
        assert "agrees with experiment evidence" not in result.explanation

    @pytest.mark.parametrize(
        ("r_hat", "ess"), [(1.06, 900.0), (1.0, 99.0), (None, 900.0), (1.0, None)]
    )
    def test_unconverged_comparison_cannot_pass(self, r_hat, ess) -> None:
        result = self._check(_comparison_fit((2.0, 1.5, 2.5), r_hat=r_hat, ess=ess))
        assert result.status.value == "moderate"
        assert "not reliable enough to check for a conflict" in result.explanation

    @pytest.mark.parametrize(
        ("divergences", "conflict", "clear"), [(80, "weak", "pass"), (81, "moderate", "moderate")]
    )
    def test_too_many_divergences_make_the_comparison_inconclusive(
        self, divergences, conflict, clear
    ) -> None:
        # 2% of 4 chains x 1000 draws is 80.
        conflicting = _comparison_fit((0.8, 0.1, 1.5), divergences=divergences)
        overlapping = _comparison_fit((2.0, 1.5, 2.5), divergences=divergences)
        assert self._check(conflicting).status.value == conflict
        assert self._check(overlapping).status.value == clear

    def test_unconverged_comparison_cannot_declare_a_conflict(self) -> None:
        result = self._check(_comparison_fit((0.8, 0.1, 1.5), r_hat=1.2))
        assert result.status.value == "moderate"
        assert "conflicts with" not in result.explanation
        assert "not reliable enough to check for a conflict" in result.explanation

    def test_conflict_with_the_calibrated_fit_stays_weak_without_a_comparison(self) -> None:
        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        result = lift_test_consistency_dimension(
            [_search_contribution(0.8, 0.6, 1.0)],
            {"search": _DATED_PRIOR},
            lift_test_windows=[_window_row(0.8, 0.6, 1.0)],
            without_lift_tests=_comparison_fit((0.8, 0.1, 1.5), r_hat=1.2),
        )
        assert result.status.value == "weak"
        assert "search conflicts with test" in result.explanation

    def test_clear_result_is_not_claimed_for_a_contradicted_channel(self) -> None:
        import dataclasses

        from wanamaker.trust_card.compute import lift_test_consistency_dimension

        def tv(row):
            return dataclasses.replace(row, channel="tv")

        comparison = _comparison_fit((0.8, 0.1, 1.5))
        comparison = dataclasses.replace(
            comparison,
            lift_test_windows=[*comparison.lift_test_windows, tv(_window_row(2.0, 1.5, 2.5))],
        )
        result = lift_test_consistency_dimension(
            [],
            {"search": _DATED_PRIOR, "tv": _DATED_PRIOR},
            lift_test_windows=[_window_row(2.0, 1.8, 2.2), tv(_window_row(2.0, 1.8, 2.2))],
            without_lift_tests=comparison,
        )
        assert result.status.value == "weak"
        assert "search conflicts with what the model finds without" in result.explanation
        assert "no clear conflict with the test for tv." in result.explanation
        assert "no clear conflict with them" not in result.explanation

    def test_comparison_without_the_channel_cannot_pass(self) -> None:
        from wanamaker.engine.summary import FitWithoutLiftTests

        comparison = _comparison_fit((2.0, 1.5, 2.5))
        result = self._check(FitWithoutLiftTests(convergence=comparison.convergence))
        assert result.status.value == "moderate"

    def test_one_contradicted_test_among_several_is_weak(self) -> None:
        import dataclasses

        comparison = dataclasses.replace(
            _comparison_fit((2.0, 1.5, 2.5)),
            lift_test_windows=[_window_row(2.0, 1.5, 2.5), _window_row(0.8, 0.1, 1.5)],
        )
        assert self._check(comparison).status.value == "weak"

    def test_older_run_says_it_was_not_checked(self) -> None:
        result = self._check(None)
        assert result.status.value == "pass"
        assert "Refit to run that check" in result.explanation

    def test_build_trust_card_passes_the_comparison_fit_on(self) -> None:
        from wanamaker.engine.summary import PosteriorSummary
        from wanamaker.trust_card.compute import build_trust_card

        summary = PosteriorSummary(
            channel_contributions=[_search_contribution(2.0, 1.8, 2.2)],
            lift_test_windows=[_window_row(2.0, 1.8, 2.2)],
            without_lift_tests=_comparison_fit((0.8, 0.1, 1.5)),
        )
        card = build_trust_card(summary, lift_test_priors={"search": _DATED_PRIOR})
        result = next(d for d in card.dimensions if d.name == "lift_test_consistency")
        assert result.status.value == "weak"


def test_summary_round_trips_the_fit_without_lift_tests() -> None:
    from wanamaker.artifacts import deserialize_summary, serialize_summary
    from wanamaker.engine.summary import FitWithoutLiftTests, PosteriorSummary

    for comparison in (_comparison_fit((0.8, 0.1, 1.5)), FitWithoutLiftTests(), None):
        summary = PosteriorSummary(without_lift_tests=comparison)
        assert deserialize_summary(serialize_summary(summary)) == summary


@pytest.mark.parametrize(
    ("comparison", "state", "shown", "hidden"),
    [
        (_comparison_fit((2.0, 1.5, 2.5)), None, "No clear conflict detected", "Refit"),
        (None, "not_run", "did not check whether they conflict", "No clear conflict"),
        (
            _comparison_fit((2.0, 1.5, 2.5), r_hat=1.2),
            "inconclusive",
            "could not tell whether the field experiments conflict",
            "No clear conflict",
        ),
        (_comparison_fit((0.8, 0.1, 1.5)), None, "disagrees with one or more", "No clear conflict"),
    ],
)
def test_one_pager_says_whether_the_conflict_check_ran(comparison, state, shown, hidden) -> None:
    from datetime import UTC, datetime

    from wanamaker.artifacts import deserialize_trust_card, serialize_trust_card
    from wanamaker.engine.summary import PosteriorSummary
    from wanamaker.reports.trust_card_one_pager import build_trust_card_one_pager_context
    from wanamaker.trust_card.compute import build_trust_card

    summary = PosteriorSummary(
        channel_contributions=[_search_contribution(2.0, 1.8, 2.2)],
        lift_test_windows=[_window_row(2.0, 1.8, 2.2)],
        without_lift_tests=comparison,
    )
    card = build_trust_card(summary, lift_test_priors={"search": _DATED_PRIOR})
    card = deserialize_trust_card(serialize_trust_card(card))
    dimension = card.dimension("lift_test_consistency")
    assert dimension is not None
    assert dimension.incomplete_check == state

    context = build_trust_card_one_pager_context(
        summary,
        card,
        title="T",
        run_id="r",
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
        package_version="0",
        run_fingerprint="f",
    )
    [sentence] = [
        d["sentence"]
        for d in context["dimensions"]
        if d["name_label"] == "Agreement with experiments"
    ]
    assert shown in sentence
    assert hidden not in sentence


def test_trust_card_saved_without_incomplete_check_still_loads() -> None:
    import json

    from wanamaker.artifacts import deserialize_trust_card, serialize_trust_card
    from wanamaker.trust_card.card import TrustCard, TrustDimension, TrustStatus

    card = TrustCard([TrustDimension("convergence", TrustStatus.PASS, "ok")])
    saved = json.loads(serialize_trust_card(card))
    del saved["payload"]["dimensions"][0]["incomplete_check"]
    assert deserialize_trust_card(json.dumps(saved)) == card
