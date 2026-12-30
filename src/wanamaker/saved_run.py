"""Load a saved run from Python and forecast from it (FR-6.4).

``load_run`` is the Python counterpart of ``wanamaker forecast`` and
``wanamaker compare-scenarios``: it opens a run directory written by
``wanamaker fit``, rebuilds the model around the saved posterior draws, and
returns a ``SavedRun`` whose ``forecast`` and ``compare`` methods accept
budget plans. Another tool can use it to get predictions from a fitted model
without going through the command line::

    import wanamaker

    run = wanamaker.load_run("1a2b3c4d_20260101T000000Z")
    result = run.forecast("plans/q3.csv")
    result.mean          # one value per plan period
    result.draws         # per-draw outcomes, shape (n_draws, n_periods)

A run is not self-contained. Rebuilding the model needs the CSV the run was
fit on, because control scaling and the spend medians behind each response
curve are computed from it, and a calibrated run also needs its lift-test CSV.
``load_run`` checks those files against the hashes recorded at fit time and
refuses to load a run whose data has changed.

``read_run`` is the lighter counterpart for showing a run without forecasting
from it: summary, configuration, manifest and Trust Card, read from the saved
files without importing PyMC or compiling anything.

Everything here runs locally; nothing is sent anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

    from wanamaker.artifacts import RunPaths, RunState
    from wanamaker.config import WanamakerConfig
    from wanamaker.engine.summary import PosteriorSummary
    from wanamaker.forecast.inspection import PlanInspection
    from wanamaker.forecast.posterior_predictive import ForecastResult
    from wanamaker.forecast.ramp import RampRecommendation, RiskTolerance
    from wanamaker.forecast.scenarios import ScenarioComparisonResult
    from wanamaker.trust_card.card import TrustCard

DEFAULT_ARTIFACT_DIR = Path(".wanamaker")


class SavedRunError(Exception):
    """A saved run could not be loaded.

    The message says what is missing or changed and what to do about it.
    """


class PosteriorBoundEngine:
    """Bind a loaded ``Posterior`` to an engine for the forecast layer.

    ``wanamaker.forecast`` calls ``engine.posterior_predictive(summary, ...)``
    with a ``PosteriorSummary``; the engine itself needs the ``Posterior``.
    This adapter holds the posterior and passes it through. It also fills
    any control column a plan leaves out with that control's training mean,
    so a spend-only plan forecasts at average control conditions.
    """

    def __init__(self, engine: Any, posterior: Any) -> None:
        self._engine = engine
        self._posterior = posterior

    def posterior_predictive(
        self,
        posterior_summary: Any,  # noqa: ARG002 — Protocol contract
        new_data: Any,
        seed: int,
    ) -> Any:
        """Draw posterior predictive samples for ``new_data``."""
        return self._engine.posterior_predictive(
            self._posterior, self._with_controls(new_data), seed
        )

    def channel_response(
        self,
        posterior_summary: Any,  # noqa: ARG002 — Protocol contract
        new_data: Any,
        multipliers: Any,
        seed: int,
    ) -> Any:
        """Each channel's contribution over the plan at scaled spend."""
        return self._engine.channel_response(
            self._posterior, self._with_controls(new_data), multipliers, seed
        )

    def forecast_layout(self, new_data: Any) -> Any:
        """Where the forecast would place ``new_data`` (see ``wanamaker.forecast.inspection``)."""
        return self._engine.forecast_layout(self._posterior, self._with_controls(new_data))

    def control_assumptions(self, new_data: Any) -> Any:
        """The control values the forecast would use for ``new_data``, with their sources."""
        _, assumptions = self._fill_controls(new_data)
        return assumptions

    def _with_controls(self, new_data: Any) -> Any:
        """Fill control columns the plan leaves out with their fitted means."""
        data_for_engine, _ = self._fill_controls(new_data)
        return data_for_engine

    def _fill_controls(self, new_data: Any) -> tuple[Any, list[Any]]:
        from wanamaker.forecast.inspection import control_assumptions_for

        raw = getattr(self._posterior, "raw", None)
        model_spec = getattr(raw, "model_spec", None)
        control_columns = list(getattr(model_spec, "control_columns", []) or [])
        if not control_columns or not hasattr(new_data, "columns"):
            return new_data, []
        control_means = dict(getattr(raw, "control_means", {}) or {})
        return control_assumptions_for(new_data, control_columns, control_means)


@dataclass(frozen=True)
class SavedRun:
    """A fitted run loaded from disk, ready to forecast.

    Build one with ``load_run``; the constructor is not meant to be called
    directly.
    """

    run_id: str
    paths: RunPaths
    """Locations of the run's files (``paths.root`` is the run directory)."""
    config: WanamakerConfig
    """The configuration snapshot the run was fit with."""
    summary: PosteriorSummary
    """Posterior summary from ``summary.json``: ROI, contributions, convergence."""
    seed: int
    """The run's configured seed, used when a call does not pass its own."""
    posterior: Any
    """The engine's ``Posterior`` handle (saved draws plus the rebuilt model)."""
    engine: PosteriorBoundEngine
    """Engine adapter accepted by every function in ``wanamaker.forecast``."""

    def forecast(
        self,
        plan: str | Path | pd.DataFrame,
        seed: int | None = None,
    ) -> ForecastResult:
        """Forecast the target metric under one budget plan.

        Same computation as ``wanamaker forecast --run-id ... --plan ...``.

        Args:
            plan: A plan CSV path or ``DataFrame`` in any layout
                ``wanamaker.forecast.forecast`` accepts (wide
                ``period,<channel>,...``, transposed, or long
                ``period,channel,spend``).
            seed: Posterior-predictive seed. Defaults to the run's seed, so
                repeated calls return the same numbers.

        Returns:
            A ``ForecastResult`` with per-period ``mean``, ``hdi_low``,
            ``hdi_high`` (95%), per-draw ``draws``, and warnings for spend
            outside the range the model saw.

        Raises:
            ValueError: If the plan is malformed or names unknown channels.
        """
        from wanamaker.forecast.posterior_predictive import forecast as run_forecast

        return run_forecast(self.summary, plan, self._seed(seed), self.engine)

    def compare(
        self,
        plans: list[str | Path | pd.DataFrame],
        seed: int | None = None,
    ) -> list[ScenarioComparisonResult]:
        """Rank several budget plans with uncertainty.

        Same computation as ``wanamaker compare-scenarios``.

        Args:
            plans: Plan CSV paths or ``DataFrame`` objects.
            seed: Posterior-predictive seed. Defaults to the run's seed.

        Returns:
            One ``ScenarioComparisonResult`` per plan, ranked.

        Raises:
            ValueError: If a plan is malformed or names unknown channels.
        """
        from wanamaker.forecast.scenarios import compare_scenarios

        return compare_scenarios(self.summary, list(plans), self._seed(seed), self.engine)

    def inspect_plan(self, plan: str | Path | pd.DataFrame) -> PlanInspection:
        """Report what forecasting ``plan`` will assume, without sampling (#162).

        The preview comes from the same preparation code ``forecast`` runs:
        how the plan lines up with the fitted data, periods between the end
        of the fitted data and the plan that will be forecast with zero
        spend, fitted periods the plan replaces, and each control's values
        and source (supplied, fitted mean or zero fallback).

        Args:
            plan: A plan CSV path or ``DataFrame``, as for ``forecast``.

        Returns:
            A ``PlanInspection`` whose ``notes`` say each assumption in plain
            English.

        Raises:
            ValueError: If the plan is malformed, as ``forecast`` would.
        """
        from wanamaker.forecast.inspection import inspect_plan

        return inspect_plan(self.summary, plan, self.engine)

    def trust_card(self) -> TrustCard:
        """The run's Trust Card, built exactly as the CLI builds it.

        Same card as ``wanamaker trust-card`` and the one ``recommend-ramp``
        sizes moves with: holdout accuracy, spend variability and lift-test
        checks are rebuilt from the run's input files, the refresh diff is
        read for a refreshed run, and checks that were not run stay marked
        not evaluated. See ``build_run_trust_card``.

        Raises:
            SavedRunError: If the input or lift-test CSV has changed since
                the fit, or the refresh diff can't be read.
        """
        return build_run_trust_card(self.paths, self.summary, self.config)

    def recommend_ramp(
        self,
        baseline: str | Path | pd.DataFrame,
        target: str | Path | pd.DataFrame,
        seed: int | None = None,
        risk_tolerance: RiskTolerance | None = None,
    ) -> RampRecommendation:
        """Recommend how much of a move from ``baseline`` to ``target`` to make now.

        Same computation as ``wanamaker recommend-ramp``, sized with this
        run's Trust Card (``trust_card()``).

        Args:
            baseline: The current plan, as a CSV path or ``DataFrame``.
            target: The plan to move toward, with the same periods.
            seed: Posterior-predictive seed. Defaults to the run's seed.
            risk_tolerance: Risk settings. Defaults to the CLI's defaults.

        Returns:
            A ``RampRecommendation`` with the verdict, the recommended
            fraction and every candidate on the ladder.

        Raises:
            SavedRunError: If the Trust Card can't be built (see
                ``trust_card``).
            ValueError: If the plans are malformed or don't line up.
        """
        from wanamaker.forecast.ramp import RiskTolerance
        from wanamaker.forecast.ramp import recommend_ramp as run_recommend_ramp

        return run_recommend_ramp(
            self.summary,
            baseline,
            target,
            self._seed(seed),
            self.engine,
            trust_card=self.trust_card(),
            risk_tolerance=risk_tolerance if risk_tolerance is not None else RiskTolerance(),
        )

    def _seed(self, seed: int | None) -> int:
        return self.seed if seed is None else int(seed)


@dataclass(frozen=True)
class RunRecord:
    """A saved run's results, read without the Bayesian engine.

    Build one with ``read_run``. To forecast, use ``load_run``.
    """

    run_id: str
    paths: RunPaths
    """Locations of the run's files (``paths.root`` is the run directory)."""
    config: WanamakerConfig
    """The configuration snapshot the run was fit with."""
    summary: PosteriorSummary
    """Posterior summary: ROI, contributions, response curves, convergence."""
    manifest: dict[str, Any]
    """``manifest.json``: versions, seed, readiness level and, for a refreshed
    run, its parent. Empty if the run has none."""
    state: RunState
    """``complete`` or ``partial``. A partial run has no posterior, so
    ``load_run`` refuses it."""

    def trust_card(self) -> TrustCard:
        """The run's Trust Card, the same one ``SavedRun.trust_card`` returns.

        Needs the CSV the run was fit on (see ``read_run``'s ``data_csv``);
        the rest of the record doesn't.

        Raises:
            SavedRunError: If the input or lift-test CSV is missing or has
                changed since the fit, or the refresh diff can't be read.
        """
        return build_run_trust_card(self.paths, self.summary, self.config)


def build_run_trust_card(
    paths: RunPaths,
    summary: PosteriorSummary,
    cfg: WanamakerConfig,
) -> TrustCard:
    """Build a saved run's Trust Card from its artifacts (FR-5.4).

    This is the one place the card for a saved run is built; the CLI's
    ``report``, ``showcase``, ``trust-card``, ``export`` and
    ``recommend-ramp`` and ``SavedRun.trust_card`` all call it, so a Python
    caller gets the same card and the same ramp sizing as the CLI.

    The holdout accuracy, spend variability and lift-test checks are rebuilt
    from the run's input files, so both are verified against the hashes
    recorded at fit time first. A refreshed run's ``refresh_diff.json`` is
    read for the refresh-stability check; if it is missing, that check is
    kept as not evaluated rather than dropped. No missing artifact makes the
    card cleaner.

    Args:
        paths: The run's ``RunPaths``.
        summary: The run's posterior summary.
        cfg: The run's configuration, with its CSV paths as they are now.

    Returns:
        The run's ``TrustCard``.

    Raises:
        SavedRunError: If the input or lift-test CSV is missing or has
            changed since the fit, or the refresh diff can't be read.
    """
    card, _ = run_trust_card_and_spend(paths, summary, cfg)
    return card


def run_trust_card_and_spend(
    paths: RunPaths,
    summary: PosteriorSummary,
    cfg: WanamakerConfig,
) -> tuple[TrustCard, dict[str, float] | None]:
    """``build_run_trust_card`` plus total spend per channel over the training data.

    The CLI uses the spend totals for the Experiment Advisor's wording.
    """
    from wanamaker.artifacts import deserialize_refresh_diff
    from wanamaker.trust_card.compute import build_trust_card

    run_id = paths.root.name
    check_input_data_unchanged(paths, Path(cfg.data.csv_path), run_id)
    check_lift_tests_unchanged(paths, cfg, run_id)
    refresh_diff = None
    if paths.refresh_diff.exists():
        try:
            refresh_diff = deserialize_refresh_diff(paths.refresh_diff.read_text())
        except (ValueError, KeyError, TypeError) as exc:
            raise SavedRunError(
                f"the refresh diff for run {run_id!r} ({paths.refresh_diff}) can't be read: "
                f"{exc}. Restore the file or re-run 'wanamaker refresh'."
            ) from exc
    manifest = _read_manifest(paths)
    anchoring = manifest.get("anchoring") or {}
    refreshed_from = anchoring.get("previous_run_id") if isinstance(anchoring, dict) else None
    spend_by_channel, spend_cv_by_channel, holdout_actuals = training_data_diagnostics(cfg, summary)
    card = build_trust_card(
        summary,
        holdout_actuals=holdout_actuals,
        refresh_diff=refresh_diff,
        spend_cv_by_channel=spend_cv_by_channel,
        lift_test_priors=lift_priors_if_any(cfg),
        spend_by_channel=spend_by_channel,
        validation_skipped=bool(manifest.get("skip_validation", False)),
        refreshed_from=str(refreshed_from) if refreshed_from is not None else None,
    )
    return card, spend_by_channel


def _read_manifest(paths: RunPaths) -> dict[str, Any]:
    """The run's manifest, or ``{}`` if the run has none.

    An unreadable manifest is an error, not an empty one: it records whether
    validation was skipped and which run a refresh came from, and dropping
    those would make the Trust Card cleaner than the run deserves.

    Raises:
        SavedRunError: If the manifest exists but can't be read.
    """
    from wanamaker.artifacts import load_manifest

    if not paths.manifest.exists():
        return {}
    try:
        return dict(load_manifest(paths.manifest.read_text()))
    except ValueError as exc:
        raise SavedRunError(
            f"the manifest for run {paths.root.name!r} ({paths.manifest}) can't be read: {exc}"
        ) from exc


def lift_priors_if_any(cfg: WanamakerConfig) -> Any:
    """Lift-test priors keyed by channel if the config supplies them, else ``None``.

    The Trust Card's lift-test-consistency dimension is included only when
    calibration data is part of the run.
    """
    from wanamaker.model.builder import build_model_spec

    calibration = getattr(cfg, "calibration", None)
    lift_tests = getattr(calibration, "lift_tests", None)
    legacy_path = getattr(cfg.data, "lift_test_csv", None)
    if lift_tests is None and legacy_path is None:
        return None
    spec = build_model_spec(cfg)
    return spec.lift_test_priors or None


def training_data_diagnostics(
    cfg: WanamakerConfig,
    summary: PosteriorSummary | None,
) -> tuple[dict[str, float] | None, dict[str, float] | None, list[float] | None]:
    """Spend totals, spend CVs and aligned holdout actuals from the training CSV.

    Returns ``(spend_by_channel, spend_cv_by_channel, holdout_actuals)``. Any
    entry is ``None`` when the columns or periods it needs are not available;
    the Trust Card then marks the dependent check not evaluated.
    """
    from wanamaker.data.io import load_input_csv

    csv_path = getattr(cfg.data, "csv_path", None)
    if csv_path is None or not Path(csv_path).exists():
        return None, None, None

    data = load_input_csv(cfg.data)
    spend_columns = list(cfg.data.spend_columns or [])
    spend_by_channel: dict[str, float] | None = None
    spend_cv_by_channel: dict[str, float] | None = None
    if spend_columns and all(col in data.columns for col in spend_columns):
        spend_by_channel = {col: float(data[col].sum()) for col in spend_columns}
        cvs: dict[str, float] = {}
        for col in spend_columns:
            series = data[col].dropna().astype(float)
            if series.empty:
                cvs[col] = 0.0
            else:
                mean_abs = abs(float(series.mean()))
                std = float(series.std(ddof=0))
                cvs[col] = 0.0 if mean_abs == 0.0 else std / mean_abs
        spend_cv_by_channel = cvs

    holdout_actuals: list[float] | None = None
    predictive = getattr(summary, "holdout_predictive", None)
    if (
        predictive is not None
        and predictive.periods
        and cfg.data.date_column in data.columns
        and cfg.data.target_column in data.columns
    ):
        # Match predictive period strings against training CSV dates.
        date_keys = data[cfg.data.date_column].astype(str)
        target_by_date: dict[str, float] = {}
        for key, val in zip(date_keys, data[cfg.data.target_column].astype(float), strict=True):
            target_by_date[key] = float(val)
        pred_keys = [str(p) for p in predictive.periods]
        if all(key in target_by_date for key in pred_keys):
            holdout_actuals = [target_by_date[key] for key in pred_keys]

    return spend_by_channel, spend_cv_by_channel, holdout_actuals


def check_input_data_unchanged(paths: RunPaths, csv_path: Path, run_id: str) -> None:
    """Raise unless ``csv_path`` still matches the data hash recorded for the run.

    Rebuilding a saved run's model from edited data would pair the saved
    posterior draws with new control scaling, spend medians, and fixed
    response curves. The graph check in ``load_posterior`` can't see that
    when the column names and row count are unchanged, so the file itself
    is checked before anything is rebuilt.

    Args:
        paths: The run's ``RunPaths``.
        csv_path: The CSV about to be used as the run's training data.
        run_id: Run identifier, for the error message.

    Raises:
        SavedRunError: If the run has no recorded hash, the CSV is missing,
            or its contents differ from what the run was fit on.
    """
    from wanamaker.artifacts import hash_file

    if not paths.data_hash.exists():
        raise SavedRunError(
            f"run {run_id!r} has no recorded data hash ({paths.data_hash}), so Wanamaker "
            "can't confirm the input CSV is the one the run was fit on. Re-run 'wanamaker fit'."
        )
    if not Path(csv_path).exists():
        raise SavedRunError(
            f"the input CSV for run {run_id!r} is missing: {csv_path}. Restore the file the "
            "run was fit on, or fit a new run."
        )
    recorded = paths.data_hash.read_text().strip()
    if hash_file(Path(csv_path)) != recorded:
        raise SavedRunError(
            f"the input CSV {csv_path} has changed since run {run_id!r} was fit. "
            "Forecasts and diagnostics from this run would mix its saved estimates with "
            "the edited data. "
            "Restore the original file, or run 'wanamaker refresh' (or 'wanamaker fit') "
            "on the new data and use that run instead."
        )


def lift_test_csv_path(cfg: WanamakerConfig) -> Path | None:
    """Return the configured lift-test CSV path, or ``None`` if there is none."""
    if cfg.calibration is not None and cfg.calibration.lift_tests is not None:
        return Path(cfg.calibration.lift_tests.path)
    return Path(cfg.data.lift_test_csv) if cfg.data.lift_test_csv is not None else None


def check_lift_tests_unchanged(paths: RunPaths, cfg: WanamakerConfig, run_id: str) -> None:
    """Raise unless the run's lift-test CSV still matches its recorded hash.

    The lift-test priors are rebuilt from this CSV. If it has been edited
    since the fit, the rebuilt model, the Trust Card's lift-test check and the
    calibration comparison would pair the saved estimates with experiments
    the run never saw. Runs without lift tests always pass.

    Args:
        paths: The run's ``RunPaths``.
        cfg: The run's configuration, with the lift-test CSV's current path.
        run_id: Run identifier, for the error message.

    Raises:
        SavedRunError: If the run has no recorded lift-test hash, the CSV is
            missing, or its contents differ from what the run was fit with.
    """
    from wanamaker.artifacts import hash_file

    lift_csv = lift_test_csv_path(cfg)
    if lift_csv is None:
        return
    if not paths.lift_test_hash.exists():
        raise SavedRunError(
            f"run {run_id!r} has no recorded lift-test hash ({paths.lift_test_hash}), so "
            "Wanamaker can't confirm the lift-test CSV is the one the run was fit with. "
            "Re-run 'wanamaker fit'."
        )
    if not lift_csv.exists():
        raise SavedRunError(
            f"the lift-test CSV for run {run_id!r} is missing: {lift_csv}. Restore the "
            "file the run was fit with, or fit a new run."
        )
    if hash_file(lift_csv) != paths.lift_test_hash.read_text().strip():
        raise SavedRunError(
            f"the lift-test CSV {lift_csv} has changed since run {run_id!r} was fit. "
            "This run would be rebuilt with, and checked against, experiments it never "
            "saw. Restore the original file, or fit a new run with the updated lift tests."
        )


def _with_moved_files(
    cfg: WanamakerConfig,
    run_id: str,
    data_csv: str | Path | None,
    lift_test_csv: str | Path | None,
) -> WanamakerConfig:
    """The run's config with its CSV paths replaced by the ones given."""
    data: dict[str, Any] = {}
    calibration = cfg.calibration
    if data_csv is not None:
        data["csv_path"] = Path(data_csv)
    if lift_test_csv is not None:
        if lift_test_csv_path(cfg) is None:
            raise SavedRunError(
                f"run {run_id!r} was fit without lift tests, so lift_test_csv does not "
                "apply to it. To calibrate, add the lift tests to the config and fit a new run."
            )
        if calibration is not None and calibration.lift_tests is not None:
            lift_tests = calibration.lift_tests.model_copy(update={"path": Path(lift_test_csv)})
            calibration = calibration.model_copy(update={"lift_tests": lift_tests})
        else:
            data["lift_test_csv"] = Path(lift_test_csv)
    return cfg.model_copy(
        update={"data": cfg.data.model_copy(update=data), "calibration": calibration}
    )


def read_run(
    run_id: str,
    artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
    *,
    data_csv: str | Path | None = None,
    lift_test_csv: str | Path | None = None,
) -> RunRecord:
    """Read a saved run's results without loading the Bayesian engine.

    Nothing is imported from PyMC, compiled, sampled or written. The original
    CSVs are not needed to read the record, only for its ``trust_card()``.

    Args:
        run_id: The run identifier printed by ``wanamaker fit``.
        artifact_dir: Root of the runs directory, as for ``load_run``.
        data_csv: Where the CSV the run was fit on lives now, if it moved.
        lift_test_csv: The same, for the lift-test CSV of a calibrated run.

    Returns:
        A ``RunRecord``. Check ``state`` before offering forecasts.

    Raises:
        SavedRunError: If the run is missing, did not finish, or one of its
            files can't be read.

    Examples:
        ```python
        record = wanamaker.read_run("1a2b3c4d_20260101T000000Z")
        for channel in record.summary.channel_contributions:
            print(channel.channel, channel.roi_mean)
        print(record.trust_card().weak_dimension_names)
        ```
    """
    from wanamaker.artifacts import RunState, deserialize_summary, read_run_status, run_paths
    from wanamaker.config import load_config

    artifact_dir = Path(artifact_dir)
    paths = run_paths(artifact_dir, run_id)
    try:
        status = read_run_status(paths)
    except ValueError as exc:
        raise SavedRunError(
            f"the status of run {run_id!r} ({paths.status}) can't be read: {exc}"
        ) from exc
    if status is not None and status.state in (RunState.RUNNING, RunState.FAILED):
        detail = f" ({status.message})" if status.message else ""
        raise SavedRunError(
            f"run {run_id!r} is not finished: its status is {status.state.value!r}{detail}. "
            "If it is not still fitting, it was interrupted; fit again."
        )
    if not paths.config.exists():
        raise SavedRunError(
            f"run {run_id!r} not found in {artifact_dir / 'runs'}. "
            "Run 'wanamaker fit' first or check the artifact directory."
        )
    if not paths.summary.exists():
        raise SavedRunError(f"summary.json missing for run {run_id!r} at {paths.summary}.")
    try:
        summary = deserialize_summary(paths.summary.read_text())
    except (ValueError, KeyError, TypeError) as exc:
        raise SavedRunError(
            f"the summary for run {run_id!r} ({paths.summary}) can't be read: {exc}"
        ) from exc
    recorded_partial = status is not None and status.state is RunState.PARTIAL
    return RunRecord(
        run_id=run_id,
        paths=paths,
        config=_with_moved_files(load_config(paths.config), run_id, data_csv, lift_test_csv),
        summary=summary,
        manifest=_read_manifest(paths),
        state=RunState.PARTIAL
        if recorded_partial or not paths.posterior.exists()
        else RunState.COMPLETE,
    )


def load_run(
    run_id: str,
    artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
    *,
    data_csv: str | Path | None = None,
    lift_test_csv: str | Path | None = None,
) -> SavedRun:
    """Load a fitted run so it can forecast from Python.

    Args:
        run_id: The run identifier printed by ``wanamaker fit`` (the name of
            the directory under ``<artifact_dir>/runs/``).
        artifact_dir: Root of the runs directory. Defaults to ``.wanamaker``
            in the current working directory.
        data_csv: Where the CSV the run was fit on lives now. Only needed
            when the path in the run's config no longer resolves, for
            example a relative path used from a different working
            directory. The file must be the same one: its hash is checked.
        lift_test_csv: The same, for the lift-test CSV of a calibrated run.

    Returns:
        A ``SavedRun`` ready for ``forecast`` and ``compare``.

    Raises:
        SavedRunError: If the run or one of its files is missing, the
            training or lift-test CSV is missing or has changed since the
            fit, ``lift_test_csv`` is given for an uncalibrated run, or the
            saved posterior does not match the model rebuilt from the
            run's config.

    Examples:
        Load a run and forecast a plan held in a ``DataFrame``:

        ```python
        import pandas as pd
        import wanamaker

        run = wanamaker.load_run("1a2b3c4d_20260101T000000Z")
        plan = pd.DataFrame(
            {
                "period": ["2026-07-06", "2026-07-13"],
                "paid_search": [12_000.0, 12_000.0],
                "linear_tv": [40_000.0, 35_000.0],
            }
        )
        result = run.forecast(plan)
        print(sum(result.mean))
        ```
    """
    from wanamaker.artifacts import RunState
    from wanamaker.data.io import load_input_csv
    from wanamaker.engine.pymc import IncompatiblePosteriorError, PyMCEngine
    from wanamaker.model.builder import build_model_spec

    record = read_run(run_id, artifact_dir, data_csv=data_csv, lift_test_csv=lift_test_csv)
    paths, cfg, summary = record.paths, record.config, record.summary
    if record.state is not RunState.COMPLETE:
        raise SavedRunError(
            f"posterior.nc missing for run {run_id!r} at {paths.posterior}, so it can't "
            "forecast. Its summary can still be read with 'read_run'; to forecast, re-run "
            "'wanamaker fit'."
        )
    check_input_data_unchanged(paths, cfg.data.csv_path, run_id)
    check_lift_tests_unchanged(paths, cfg, run_id)
    data = load_input_csv(cfg.data)
    model_spec = build_model_spec(cfg)

    engine = PyMCEngine()
    try:
        posterior = engine.load_posterior(paths.root, model_spec, data)
    except IncompatiblePosteriorError as exc:
        raise SavedRunError(str(exc)) from exc
    except OSError as exc:
        raise SavedRunError(
            f"the posterior for run {run_id!r} ({paths.posterior}) can't be read: {exc}"
        ) from exc
    return SavedRun(
        run_id=run_id,
        paths=paths,
        config=cfg,
        summary=summary,
        seed=int(cfg.run.seed),
        posterior=posterior,
        engine=PosteriorBoundEngine(engine, posterior),
    )
