"""``wanamaker`` CLI entry point.

Core commands per FR-6.3 plus the HTML showcase:

    wanamaker diagnose <data.csv>
    wanamaker fit --config <config.yaml>
    wanamaker report --run-id <run_id>
    wanamaker showcase --run-id <run_id>
    wanamaker trust-card --run-id <run_id>
    wanamaker export --run-id <run_id> --format excel
    wanamaker forecast --run-id <run_id> --plan <plan.csv>
    wanamaker compare-scenarios --run-id <run_id> --plans <p1.csv> --plans <p2.csv>
    wanamaker compare-calibration --uncalibrated-run <id> --calibrated-run <id>
    wanamaker suggest-scenarios --run-id <run_id> --baseline <base.csv>
    wanamaker recommend-ramp --run-id <run_id> --baseline <base.csv> --target <alt.csv>
    wanamaker refresh --config <config.yaml>

Per AGENTS.md Hard Rule 1, none of these commands may make outbound
network calls. The CI gate ``tests/test_no_network_in_core.py`` enforces
this architecturally.

The CLI itself is intentionally thin — each command resolves config, then
delegates to the relevant subpackage.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import typer

if TYPE_CHECKING:
    from wanamaker.model.spec import AnchoredPrior

app = typer.Typer(
    name="wanamaker",
    help="Open-source Bayesian marketing mix model. Knowing which half.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    """Print ``wanamaker <version>`` and exit when ``--version`` is set.

    Eager so it short-circuits before the rest of the CLI runs.
    """
    if value:
        from wanamaker import __version__

        typer.echo(f"wanamaker {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        None,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the installed wanamaker version and exit.",
    ),
) -> None:
    """Top-level options shared by every ``wanamaker`` subcommand."""


@app.command()
def diagnose(
    data: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        exists=True,
        help=(
            "Optional YAML config. When provided, column names and spend/control "
            "columns are read from the config and all checks run."
        ),
    ),
    date_column: str | None = typer.Option(
        None,
        "--date-column",
        "-d",
        help=("Name of the date column. Auto-detected when omitted and --config is not provided."),
    ),
    target_column: str | None = typer.Option(
        None,
        "--target-column",
        "-t",
        help=(
            "Name of the numeric target column (e.g. revenue). "
            "Auto-detected when omitted and --config is not provided."
        ),
    ),
) -> None:
    """Run the pre-flight data readiness diagnostic (FR-2.1)."""
    import pandas as pd

    from wanamaker.diagnose.readiness import CheckSeverity, ReadinessLevel

    # ------------------------------------------------------------------
    # 1. Load CSV (needed before column inference)
    # ------------------------------------------------------------------
    typer.echo(f"Loading data: {data}")
    df = pd.read_csv(data)
    typer.echo(f"  {len(df)} rows × {len(df.columns)} columns")

    # ------------------------------------------------------------------
    # 2. Resolve column names
    # ------------------------------------------------------------------
    resolved_date_col: str | None = None
    resolved_target_col: str | None = None
    resolved_spend_cols: list[str] = []
    resolved_control_cols: list[str] = []

    if config is not None:
        from wanamaker.config import load_config

        cfg = load_config(config)
        resolved_date_col = cfg.data.date_column
        resolved_target_col = cfg.data.target_column
        resolved_spend_cols = list(cfg.data.spend_columns or [])
        resolved_control_cols = list(cfg.data.control_columns or [])
    else:
        resolved_date_col = date_column
        resolved_target_col = target_column

        if resolved_date_col is None or resolved_target_col is None:
            inferred_date, inferred_target = _infer_columns(df)
            if resolved_date_col is None:
                resolved_date_col = inferred_date
            if resolved_target_col is None:
                resolved_target_col = inferred_target

        if resolved_date_col is not None or resolved_target_col is not None:
            # Show what was inferred so users can verify or override
            if date_column is None and resolved_date_col is not None:
                typer.echo(
                    typer.style(
                        f"  [INFO] Inferred date column: '{resolved_date_col}'. "
                        "Use --date-column to override.",
                        fg=typer.colors.CYAN,
                    )
                )
            if target_column is None and resolved_target_col is not None:
                typer.echo(
                    typer.style(
                        f"  [INFO] Inferred target column: '{resolved_target_col}'. "
                        "Use --target-column to override.",
                        fg=typer.colors.CYAN,
                    )
                )

        if resolved_date_col is None and resolved_target_col is None:
            typer.echo(
                typer.style(
                    f"Error: Could not infer date or target columns from "
                    f"{list(df.columns)}. "
                    "Use --date-column and --target-column to specify them.",
                    fg=typer.colors.RED,
                ),
                err=True,
            )
            raise typer.Exit(code=2)

    # ------------------------------------------------------------------
    # 3. Run checks, tolerating NotImplementedError for unfinished ones
    # ------------------------------------------------------------------
    results = _run_readiness_checks(
        df,
        target_column=resolved_target_col,
        date_column=resolved_date_col,
        spend_columns=resolved_spend_cols,
        control_columns=resolved_control_cols,
    )

    # ------------------------------------------------------------------
    # 4. Determine readiness level
    # ------------------------------------------------------------------
    level = _readiness_level_from_results(results)

    # ------------------------------------------------------------------
    # 5. Print report
    # ------------------------------------------------------------------
    for r in results:
        if r.severity == CheckSeverity.BLOCKER:
            colour = typer.colors.RED
            label = "BLOCKER"
        elif r.severity == CheckSeverity.WARNING:
            colour = typer.colors.YELLOW
            label = "WARNING"
        else:
            colour = typer.colors.GREEN
            label = "INFO"
        typer.echo(typer.style(f"  [{label}] {r.message}", fg=colour))

    if not results:
        typer.echo(typer.style("  No issues found.", fg=typer.colors.GREEN))

    level_colour = (
        typer.colors.GREEN
        if level == ReadinessLevel.READY
        else (
            typer.colors.YELLOW
            if level == ReadinessLevel.USABLE_WITH_WARNINGS
            else typer.colors.RED
        )
    )
    typer.echo(typer.style(f"\nReadiness: {level.value}", fg=level_colour, bold=True))

    # ------------------------------------------------------------------
    # 6. Exit code: non-zero when not recommended or diagnostic-only
    # ------------------------------------------------------------------
    if level in (ReadinessLevel.NOT_RECOMMENDED, ReadinessLevel.DIAGNOSTIC_ONLY):
        raise typer.Exit(code=1)


@app.command()
def fit(
    config: Path = typer.Option(..., "--config", "-c", exists=True),
    skip_validation: bool = typer.Option(
        False,
        "--skip-validation",
        help=(
            "Expert flag: bypass the data readiness diagnostic. "
            "Use only in automated pipelines or test harnesses. "
            "When set, the skip is recorded in the run manifest and "
            "flagged on the Trust Card. Not recommended for production analyses."
        ),
        hidden=True,
    ),
) -> None:
    """Fit the Bayesian model and persist a versioned run artifact (FR-3, FR-4.1)."""
    from wanamaker import __version__
    from wanamaker.artifacts import (
        hash_config,
        hash_file,
        make_run_fingerprint,
        run_paths,
        serialize_summary,
        write_manifest,
    )
    from wanamaker.config import load_config
    from wanamaker.data.io import load_input_csv
    from wanamaker.engine.pymc import PyMCEngine
    from wanamaker.model.builder import build_model_spec

    # ------------------------------------------------------------------
    # 1. Load and validate config
    # ------------------------------------------------------------------
    typer.echo(f"Loading config: {config}")
    cfg = load_config(config)

    # ------------------------------------------------------------------
    # 2. Load data
    # ------------------------------------------------------------------
    typer.echo(f"Loading data: {cfg.data.csv_path}")
    data = load_input_csv(cfg.data)
    typer.echo(f"  {len(data)} rows × {len(data.columns)} columns")

    # ------------------------------------------------------------------
    # 3. Data readiness diagnostic (or record skip)
    # ------------------------------------------------------------------
    readiness_level: str | None
    if skip_validation:
        typer.echo(
            typer.style(
                "WARNING: --skip-validation set. Diagnostic bypassed. "
                "This will be recorded in the run manifest.",
                fg=typer.colors.YELLOW,
            )
        )
        readiness_level = "skipped"
    else:
        readiness_level = _run_diagnostics(data, cfg)
        if readiness_level == "not_recommended":
            typer.echo(
                typer.style(
                    "Error: fit blocked because data readiness is 'not_recommended'. "
                    "Resolve the blocker(s) above before fitting, or pass "
                    "--skip-validation only for automated/test pipelines.",
                    fg=typer.colors.RED,
                ),
                err=True,
            )
            raise typer.Exit(code=1)

    # ------------------------------------------------------------------
    # 4. Build ModelSpec
    # ------------------------------------------------------------------
    model_spec = build_model_spec(cfg)
    typer.echo(
        f"Model: {len(model_spec.channels)} channel(s), "
        f"{len(model_spec.control_columns)} control(s), "
        f"runtime_mode={model_spec.runtime_mode}"
    )

    # ------------------------------------------------------------------
    # 5. Compute hashes and run fingerprint
    # ------------------------------------------------------------------
    data_hash = hash_file(cfg.data.csv_path)
    lift_csv = _lift_test_csv_path(cfg)
    lift_test_hash = hash_file(lift_csv) if lift_csv is not None else None
    config_hash = _analytical_config_hash(cfg, hash_config)
    engine = PyMCEngine()
    engine_version = _get_pymc_version()
    fingerprint = make_run_fingerprint(
        data_hash=data_hash,
        config_hash=config_hash,
        package_version=__version__,
        engine_name=engine.name,
        engine_version=engine_version,
        seed=cfg.run.seed,
        lift_test_hash=lift_test_hash,
    )

    # ------------------------------------------------------------------
    # 6. Create run_id and artifact directory
    # ------------------------------------------------------------------
    timestamp_utc = datetime.now(UTC)
    timestamp_str = timestamp_utc.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{fingerprint[:8]}_{timestamp_str}"
    paths = run_paths(cfg.run.artifact_dir, run_id)
    typer.echo(f"Run ID: {run_id}")
    typer.echo(f"Artifacts: {paths.root}")

    # ------------------------------------------------------------------
    # 7. Fit the model
    # ------------------------------------------------------------------
    typer.echo("Fitting model…")
    _echo_second_fit(model_spec)
    result = engine.fit(
        model_spec=model_spec,
        data=data,
        seed=cfg.run.seed,
        runtime_mode=cfg.run.runtime_mode,
    )
    typer.echo("Fit complete.")

    # ------------------------------------------------------------------
    # 8. Persist artifacts
    # ------------------------------------------------------------------
    # manifest.json
    write_manifest(
        paths,
        run_id=run_id,
        run_fingerprint=fingerprint,
        timestamp=timestamp_utc.isoformat(),
        seed=cfg.run.seed,
        engine_name=engine.name,
        engine_version=engine_version,
        wanamaker_version=__version__,
        skip_validation=skip_validation,
        readiness_level=readiness_level,
    )

    # config.yaml — snapshot of the original file
    shutil.copy2(config, paths.config)

    # data_hash.txt
    paths.data_hash.write_text(data_hash)
    if lift_test_hash is not None:
        paths.lift_test_hash.write_text(lift_test_hash)

    # timestamp.txt
    paths.timestamp.write_text(timestamp_utc.isoformat())

    # engine.txt
    paths.engine.write_text(f"{engine.name}=={engine_version}")

    # summary.json
    paths.summary.write_text(serialize_summary(result.summary))

    # posterior.nc — written by the engine via the raw ArviZ InferenceData
    _write_posterior(result.posterior, paths.posterior)

    typer.echo(typer.style(f"\nDone. Run ID: {run_id}", fg=typer.colors.GREEN, bold=True))
    typer.echo(f"  {paths.root}")


@app.command()
def report(
    run_id: str = typer.Option(..., "--run-id"),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Path to save the report. Default: <run_dir>/report.md",
    ),
) -> None:
    """Render the executive summary and Trust Card for a completed run (FR-5)."""
    from wanamaker.artifacts import deserialize_refresh_diff, deserialize_summary, run_paths
    from wanamaker.config import load_config
    from wanamaker.reports import (
        build_executive_summary_context,
        build_trust_card_context,
        render_executive_summary,
        render_trust_card,
    )

    paths = run_paths(artifact_dir, run_id)
    if not paths.config.exists():
        typer.echo(
            typer.style(
                f"Error: run {run_id!r} not found in {artifact_dir / 'runs'}. "
                "Run 'wanamaker fit' first or check --artifact-dir.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)
    if not paths.summary.exists():
        typer.echo(
            typer.style(
                f"Error: summary.json missing for run {run_id!r} at {paths.summary}.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)

    summary = deserialize_summary(paths.summary.read_text())

    refresh_diff = None
    if paths.refresh_diff.exists():
        refresh_diff = deserialize_refresh_diff(paths.refresh_diff.read_text())

    cfg = load_config(paths.config)
    trust_card, spend_by_channel = _build_run_trust_card(
        paths, summary, cfg, refresh_diff=refresh_diff
    )

    # Anchor in the same Markdown file rather than a separate trust_card.md;
    # report.md is meant to be self-contained per the issue acceptance.
    exec_context = build_executive_summary_context(
        summary,
        trust_card,
        refresh_diff=refresh_diff,
        advisor_recommendations=_safe_advisor_recommendations(
            summary,
            spend_by_channel=spend_by_channel,
        ),
        trust_card_link="#model-trust-card",
    )
    trust_context = build_trust_card_context(summary, trust_card)

    body = render_executive_summary(exec_context) + "\n---\n\n" + render_trust_card(trust_context)

    output_path = output if output is not None else paths.root / "report.md"
    output_path.write_text(body, encoding="utf-8")
    typer.echo(typer.style(f"Report saved: {output_path}", fg=typer.colors.GREEN))


@app.command()
def showcase(
    run_id: str = typer.Option(..., "--run-id"),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Path to save the HTML showcase. Default: <run_dir>/showcase.html",
    ),
    title: str | None = typer.Option(
        None,
        "--title",
        help="Override the showcase title. Default: 'Wanamaker MMM — <run_id short>'.",
    ),
    scenario: list[Path] = typer.Option(
        [],
        "--scenario",
        exists=True,
        help=(
            "Optional plan CSV. Pass multiple times to compare plans "
            "side-by-side; the first plan is treated as the baseline for "
            "the delta column in the comparison table."
        ),
    ),
    open_browser: bool = typer.Option(
        False,
        "--open",
        help="Open the rendered showcase in the default browser when done.",
    ),
) -> None:
    """Render a single self-contained HTML showcase of a completed run.

    The showcase bundles the executive summary, channel contributions
    (with credible intervals), ROI table, the Trust Card, and an optional
    side-by-side forecast comparison (one or more ``--scenario`` plans)
    into one file with all CSS and SVG charts inlined.
    """
    import webbrowser
    from datetime import datetime

    from wanamaker import __version__
    from wanamaker.artifacts import (
        deserialize_refresh_diff,
        deserialize_summary,
        load_manifest,
        run_paths,
    )
    from wanamaker.config import load_config
    from wanamaker.reports import build_showcase_context, render_showcase

    paths = run_paths(artifact_dir, run_id)
    if not paths.config.exists():
        typer.echo(
            typer.style(
                f"Error: run {run_id!r} not found in {artifact_dir / 'runs'}. "
                "Run 'wanamaker fit' first or check --artifact-dir.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)
    if not paths.summary.exists():
        typer.echo(
            typer.style(
                f"Error: summary.json missing for run {run_id!r} at {paths.summary}.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)

    summary = deserialize_summary(paths.summary.read_text())

    refresh_diff = None
    if paths.refresh_diff.exists():
        refresh_diff = deserialize_refresh_diff(paths.refresh_diff.read_text())

    cfg = load_config(paths.config)
    trust_card, spend_by_channel = _build_run_trust_card(
        paths, summary, cfg, refresh_diff=refresh_diff
    )

    # Manifest gives us the engine label and fingerprint. The showcase
    # falls back gracefully when manifest is absent (e.g. older runs).
    runtime_mode = cfg.run.runtime_mode
    run_fingerprint = ""
    engine_label = ""
    if paths.manifest.exists():
        try:
            manifest = load_manifest(paths.manifest.read_text())
            run_fingerprint = str(manifest.get("run_fingerprint", ""))
            engine = manifest.get("engine", {}) or {}
            engine_label = f"{engine.get('name', '?')} {engine.get('version', '?')}"
        except ValueError:
            engine_label = ""
    data_hash = paths.data_hash.read_text().strip() if paths.data_hash.exists() else ""

    scenario_forecasts: list[Any] = []
    scenario_plan_names: list[str] = []
    if scenario:
        from wanamaker.forecast.posterior_predictive import forecast as run_forecast

        plan_engine, _, _, _, run_seed = _load_run_for_forecast(artifact_dir, run_id)
        for plan_path in scenario:
            typer.echo(f"Forecasting {plan_path} for showcase…")
            scenario_forecasts.append(run_forecast(summary, plan_path, run_seed, plan_engine))
            scenario_plan_names.append(Path(plan_path).stem)

    advisor_lines = _safe_advisor_recommendations(
        summary,
        spend_by_channel=spend_by_channel,
    )

    context = build_showcase_context(
        summary,
        trust_card,
        title=title or f"Wanamaker MMM — {run_id[:8]}",
        run_id=run_id,
        generated_at=datetime.now(UTC),
        runtime_mode=runtime_mode,
        package_version=__version__,
        data_hash=data_hash,
        run_fingerprint=run_fingerprint,
        engine_label=engine_label or "(unknown)",
        refresh_diff=refresh_diff,
        scenarios=scenario_forecasts,
        scenario_plan_names=scenario_plan_names,
        advisor_recommendations=advisor_lines,
    )

    html = render_showcase(context)

    output_path = output if output is not None else paths.root / "showcase.html"
    output_path.write_text(html, encoding="utf-8")
    typer.echo(typer.style(f"Showcase saved: {output_path}", fg=typer.colors.GREEN))

    if open_browser:
        webbrowser.open(output_path.resolve().as_uri())


@app.command(name="trust-card")
def trust_card(
    run_id: str = typer.Option(..., "--run-id"),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Path to save the one-pager HTML. Default: <run_dir>/trust_card.html",
    ),
    title: str | None = typer.Option(
        None,
        "--title",
        help=("Override the one-pager title. Default: 'Wanamaker MMM — <run_id short>'."),
    ),
    open_browser: bool = typer.Option(
        False,
        "--open",
        help="Open the rendered one-pager in the default browser when done.",
    ),
) -> None:
    """Render the executive-facing Trust Card one-pager for a completed run.

    The one-pager is a single self-contained HTML file designed for
    forwarding to non-technical executives. It prints to a single page
    on US Letter or A4 and uses plain-English translations of each
    Trust Card dimension instead of the analyst-facing technical text.
    """
    import webbrowser

    from wanamaker import __version__
    from wanamaker.artifacts import (
        deserialize_refresh_diff,
        deserialize_summary,
        load_manifest,
        run_paths,
    )
    from wanamaker.config import load_config
    from wanamaker.reports import (
        build_trust_card_one_pager_context,
        render_trust_card_one_pager,
    )

    paths = run_paths(artifact_dir, run_id)
    if not paths.config.exists():
        typer.echo(
            typer.style(
                f"Error: run {run_id!r} not found in {artifact_dir / 'runs'}. "
                "Run 'wanamaker fit' first or check --artifact-dir.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)
    if not paths.summary.exists():
        typer.echo(
            typer.style(
                f"Error: summary.json missing for run {run_id!r} at {paths.summary}.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)

    summary = deserialize_summary(paths.summary.read_text())

    refresh_diff = None
    if paths.refresh_diff.exists():
        refresh_diff = deserialize_refresh_diff(paths.refresh_diff.read_text())

    cfg = load_config(paths.config)
    card, _ = _build_run_trust_card(paths, summary, cfg, refresh_diff=refresh_diff)

    run_fingerprint = ""
    if paths.manifest.exists():
        try:
            manifest = load_manifest(paths.manifest.read_text())
            run_fingerprint = str(manifest.get("run_fingerprint", ""))
        except ValueError:
            run_fingerprint = ""

    context = build_trust_card_one_pager_context(
        summary,
        card,
        title=title or f"Wanamaker MMM — {run_id[:8]}",
        run_id=run_id,
        generated_at=datetime.now(UTC),
        package_version=__version__,
        run_fingerprint=run_fingerprint,
    )

    html = render_trust_card_one_pager(context)

    output_path = output if output is not None else paths.root / "trust_card.html"
    output_path.write_text(html, encoding="utf-8")
    typer.echo(typer.style(f"Trust Card one-pager saved: {output_path}", fg=typer.colors.GREEN))

    if open_browser:
        webbrowser.open(output_path.resolve().as_uri())


@app.command()
def export(
    run_id: str = typer.Option(..., "--run-id"),
    format: str = typer.Option(  # noqa: A002 — CLI flag name is "format"
        "excel",
        "--format",
        help=(
            "Export format. Currently 'excel' (.xlsx). PDF and PowerPoint "
            "are not supported in this release; use the browser print path "
            "from the showcase HTML for PDF."
        ),
    ),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Path to save the export. Default: <run_dir>/summary.xlsx.",
    ),
    scenario: list[Path] = typer.Option(
        [],
        "--scenario",
        exists=True,
        help=(
            "Optional plan CSV to forecast and include as a row in the "
            "Scenarios sheet. Pass multiple times to compare plans."
        ),
    ),
) -> None:
    """Export a run's structured tables to an analyst-friendly Excel workbook.

    Sheets produced: Summary, Channels, Trust Card, Parameters, optional
    Refresh diff, optional Scenarios. Values are stored as numbers (not
    formatted strings) so analysts can pivot and compute on them
    directly.
    """
    from datetime import UTC, datetime

    from wanamaker import __version__
    from wanamaker.artifacts import (
        deserialize_refresh_diff,
        deserialize_summary,
        load_manifest,
        run_paths,
    )
    from wanamaker.config import load_config
    from wanamaker.reports import WorkbookMetadata, write_excel_workbook
    from wanamaker.reports.render import summary_periods

    if format != "excel":
        typer.echo(
            typer.style(
                f"Error: --format {format!r} is not supported in this release. "
                "Currently only 'excel' is implemented.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=2)

    paths = run_paths(artifact_dir, run_id)
    if not paths.config.exists():
        typer.echo(
            typer.style(
                f"Error: run {run_id!r} not found in {artifact_dir / 'runs'}. "
                "Run 'wanamaker fit' first or check --artifact-dir.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)
    if not paths.summary.exists():
        typer.echo(
            typer.style(
                f"Error: summary.json missing for run {run_id!r} at {paths.summary}.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)

    summary = deserialize_summary(paths.summary.read_text())

    refresh_diff = None
    if paths.refresh_diff.exists():
        refresh_diff = deserialize_refresh_diff(paths.refresh_diff.read_text())

    cfg = load_config(paths.config)
    card, _ = _build_run_trust_card(paths, summary, cfg, refresh_diff=refresh_diff)

    runtime_mode = cfg.run.runtime_mode
    run_fingerprint = ""
    engine_label = "(unknown)"
    if paths.manifest.exists():
        try:
            manifest = load_manifest(paths.manifest.read_text())
            run_fingerprint = str(manifest.get("run_fingerprint", ""))
            engine = manifest.get("engine", {}) or {}
            engine_label = f"{engine.get('name', '?')} {engine.get('version', '?')}"
        except ValueError:
            engine_label = "(unknown)"

    periods = summary_periods(summary)
    if periods:
        period_start, period_end = periods[0], periods[-1]
        n_periods = len(periods)
    else:
        period_start, period_end, n_periods = "unknown", "unknown", 0

    metadata = WorkbookMetadata(
        run_id=run_id,
        period_start=period_start,
        period_end=period_end,
        n_periods=n_periods,
        generated_at=datetime.now(UTC),
        package_version=__version__,
        runtime_mode=runtime_mode,
        engine_label=engine_label,
        run_fingerprint=run_fingerprint,
    )

    scenario_forecasts: list[Any] = []
    scenario_plan_names: list[str] = []
    if scenario:
        from wanamaker.forecast.posterior_predictive import forecast as run_forecast

        plan_engine, _, _, _, run_seed = _load_run_for_forecast(artifact_dir, run_id)
        for plan_path in scenario:
            typer.echo(f"Forecasting {plan_path} for export…")
            scenario_forecasts.append(run_forecast(summary, plan_path, run_seed, plan_engine))
            scenario_plan_names.append(Path(plan_path).stem)

    output_path = output if output is not None else paths.root / "summary.xlsx"
    write_excel_workbook(
        summary,
        card,
        output=output_path,
        metadata=metadata,
        refresh_diff=refresh_diff,
        scenarios=scenario_forecasts or None,
        scenario_plan_names=scenario_plan_names or None,
    )
    typer.echo(typer.style(f"Workbook saved: {output_path}", fg=typer.colors.GREEN))


_RUN_EXAMPLES: tuple[str, ...] = ("public_benchmark",)


@app.command()
def run(
    example: str = typer.Option(
        ...,
        "--example",
        help=(f"Bundled example to run end-to-end. Choices: {', '.join(_RUN_EXAMPLES)}."),
    ),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
) -> None:
    """One-command end-to-end demo on a bundled example dataset (FR-7.1).

    Chains ``diagnose`` → ``fit`` → ``report`` against an example shipped
    inside the package itself, so a fresh ``pip install`` is enough to
    produce an executive summary without any user-supplied data. Quick
    runtime tier so the whole flow finishes in a few minutes on a
    laptop.
    """
    import importlib.resources

    import yaml as _yaml

    from wanamaker.config import load_config

    if example not in _RUN_EXAMPLES:
        typer.echo(
            typer.style(
                f"Unknown example {example!r}. Available: {', '.join(_RUN_EXAMPLES)}.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=2)

    # Materialise the bundled config to a stable path inside the
    # artifact dir, with csv_path and artifact_dir resolved against the
    # current run. The fit command will copy this file into the run
    # directory as part of its standard manifest.
    example_root = importlib.resources.files(f"wanamaker._examples.{example}")
    bundled_yaml = example_root.joinpath("public_example.yaml").read_text(encoding="utf-8")
    cfg_dict = _yaml.safe_load(bundled_yaml)
    cfg_dict["data"]["csv_path"] = str(example_root.joinpath(cfg_dict["data"]["csv_path"]))
    cfg_dict["run"]["artifact_dir"] = str(artifact_dir)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    materialised_config = artifact_dir / f"_example_{example}_config.yaml"
    materialised_config.write_text(_yaml.safe_dump(cfg_dict), encoding="utf-8")

    typer.echo(
        typer.style(
            f"\n=== wanamaker run --example {example} ===\n",
            fg=typer.colors.CYAN,
            bold=True,
        )
    )

    typer.echo(typer.style("Step 1/3 · readiness diagnostic", fg=typer.colors.CYAN, bold=True))
    cfg = load_config(materialised_config)
    from wanamaker.data.io import load_input_csv

    data_for_diagnostic = load_input_csv(cfg.data)
    _run_diagnostics(data_for_diagnostic, cfg)
    typer.echo("")

    typer.echo(
        typer.style("Step 2/3 · fitting model (quick mode)", fg=typer.colors.CYAN, bold=True)
    )
    runs_before = _existing_run_ids(artifact_dir)
    fit(config=materialised_config, skip_validation=False)
    runs_after = _existing_run_ids(artifact_dir)
    new_run_ids = sorted(runs_after - runs_before)
    if not new_run_ids:
        typer.echo(
            typer.style(
                "Error: fit did not produce a new run directory.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)
    run_id = new_run_ids[-1]
    typer.echo("")

    typer.echo(
        typer.style("Step 3/3 · executive summary + Trust Card", fg=typer.colors.CYAN, bold=True)
    )
    report(run_id=run_id, artifact_dir=artifact_dir, output=None)
    typer.echo("")

    # Bonus: produce the HTML showcase too. The example flow is the
    # canonical "show your CMO" demo moment; rendering it here means a
    # single ``wanamaker run --example`` produces both the analyst-facing
    # Markdown and the stakeholder-facing HTML in one go.
    showcase(
        run_id=run_id,
        artifact_dir=artifact_dir,
        output=None,
        title=None,
        scenario=[],
        open_browser=False,
    )
    trust_card(
        run_id=run_id,
        artifact_dir=artifact_dir,
        output=None,
        title=None,
        open_browser=False,
    )
    export(
        run_id=run_id,
        format="excel",
        artifact_dir=artifact_dir,
        output=None,
        scenario=[],
    )
    typer.echo("")

    report_path = artifact_dir / "runs" / run_id / "report.md"
    typer.echo(typer.style(f"--- {report_path} ---", fg=typer.colors.CYAN))
    typer.echo(report_path.read_text(encoding="utf-8"))


def _existing_run_ids(artifact_dir: Path) -> set[str]:
    """Return the set of run IDs currently under ``artifact_dir/runs/``."""
    runs_root = artifact_dir / "runs"
    if not runs_root.exists():
        return set()
    return {p.name for p in runs_root.iterdir() if p.is_dir()}


@app.command()
def forecast(
    run_id: str = typer.Option(..., "--run-id"),
    plan: Path = typer.Option(..., "--plan", exists=True),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Override the run's stored seed for posterior-predictive sampling.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Path to save the Markdown report. Default: <run_dir>/forecast_<plan>.md",
    ),
    target: float | None = typer.Option(
        None,
        "--target",
        help=(
            "A total outcome over the plan's periods. Reports the probability "
            "that the plan reaches it."
        ),
    ),
) -> None:
    """Forecast the target metric under a single budget plan (FR-5.1 mode 2)."""
    from wanamaker.forecast.posterior_predictive import forecast as run_forecast

    plan_engine, posterior, summary, paths, run_seed = _load_run_for_forecast(artifact_dir, run_id)
    seed_used = seed if seed is not None else run_seed

    typer.echo(f"Forecasting {plan} with run {run_id} (seed={seed_used})…")
    result = run_forecast(summary, plan, seed_used, plan_engine)

    _print_forecast_table(result)

    report = _format_forecast_markdown(result, run_id, plan)
    if target is not None:
        import numpy as np

        from wanamaker.forecast import probability_of_reaching

        totals = np.asarray(result.draws, dtype=float).sum(axis=1)
        lines = _target_probability_lines(
            target, [(Path(plan).stem, probability_of_reaching(totals, target))]
        )
        typer.echo("\n" + "\n".join(lines))
        report += "\n## Probability of reaching the target\n\n" + "\n".join(lines) + "\n"

    output_path = output if output is not None else (paths.root / f"forecast_{Path(plan).stem}.md")
    output_path.write_text(report)
    typer.echo(typer.style(f"\nReport saved: {output_path}", fg=typer.colors.GREEN))


@app.command(name="compare-scenarios")
def compare_scenarios(
    run_id: str = typer.Option(..., "--run-id"),
    plans: list[Path] = typer.Option(..., "--plans", exists=True),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Override the run's stored seed for posterior-predictive sampling.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help=("Path to save the Markdown report. Default: <run_dir>/scenario_comparison.md"),
    ),
    target: float | None = typer.Option(
        None,
        "--target",
        help=(
            "A total outcome over the plans' periods. Reports the probability "
            "that each plan reaches it."
        ),
    ),
) -> None:
    """Rank multiple budget plans with uncertainty (FR-5.2)."""
    from wanamaker.forecast.scenarios import compare_scenarios as run_compare

    plan_engine, _, summary, paths, run_seed = _load_run_for_forecast(artifact_dir, run_id)
    seed_used = seed if seed is not None else run_seed

    typer.echo(f"Comparing {len(plans)} plan(s) for run {run_id} (seed={seed_used})…")
    plan_paths: list[Any] = list(plans)
    results = run_compare(summary, plan_paths, seed_used, plan_engine, target=target)

    _print_scenario_comparison_table(results)

    report = _format_scenario_comparison_markdown(results, run_id)
    if target is not None:
        lines = _target_probability_lines(
            target, [(r.plan_name, r.probability_reaches_target) for r in results]
        )
        typer.echo("\n" + "\n".join(lines))
        report += "\n## Probability of reaching the target\n\n" + "\n".join(lines) + "\n"

    output_path = output if output is not None else paths.root / "scenario_comparison.md"
    output_path.write_text(report)
    typer.echo(typer.style(f"\nReport saved: {output_path}", fg=typer.colors.GREEN))


@app.command(name="suggest-scenarios")
def suggest_scenarios_cmd(
    run_id: str = typer.Option(..., "--run-id"),
    baseline: Path = typer.Option(..., "--baseline", exists=True),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    top_n: int | None = typer.Option(
        None,
        "--top-n",
        help="Override the run config's top_n (max candidate plans to return).",
    ),
    max_channel_change: float | None = typer.Option(
        None,
        "--max-channel-change",
        help=(
            "Override the run config's max_channel_change "
            "(maximum relative change for any channel)."
        ),
    ),
    budget_mode: str | None = typer.Option(
        None,
        "--budget-mode",
        help=(
            "Override the run config's budget_mode "
            "(hold_total | allow_increase | allow_decrease | allow_change)."
        ),
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help=("Directory to write candidate CSVs into. Default: <run_dir>/candidates/"),
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Override the run's stored seed for posterior-predictive sampling.",
    ),
) -> None:
    """Generate bounded candidate budget plans, ranked with uncertainty.

    The model evaluates the candidates it generated; it does not
    perform constrained optimization. Candidates respect the explicit
    ``scenario_generation`` constraint contract from the run config (or
    the CLI overrides) and are ranked against the supplied baseline.
    """
    from wanamaker.config import load_config
    from wanamaker.forecast import suggest_scenarios as run_suggest

    plan_engine, _, summary, paths, run_seed = _load_run_for_forecast(artifact_dir, run_id)
    seed_used = seed if seed is not None else run_seed
    cfg = load_config(paths.config)
    constraints = _resolved_scenario_constraints(
        cfg,
        top_n=top_n,
        max_channel_change=max_channel_change,
        budget_mode=budget_mode,
    )

    out_dir = output_dir if output_dir is not None else paths.root / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)

    typer.echo(
        f"Generating up to {constraints.top_n} candidate plan(s) for run "
        f"{run_id} (seed={seed_used})…"
    )
    result = run_suggest(
        summary,
        baseline,
        constraints,
        seed=seed_used,
        engine=plan_engine,
        baseline_label=baseline.stem,
    )

    written: list[Path] = []
    for candidate in result.candidates:
        csv_path = out_dir / f"{candidate.label}.csv"
        candidate.plan.to_csv(csv_path, index=False)
        written.append(csv_path)

    _print_suggest_scenarios(result, written)

    report_path = paths.root / "scenario_suggestions.md"
    report_path.write_text(
        _format_suggest_scenarios_markdown(result, run_id, written),
        encoding="utf-8",
    )
    typer.echo(typer.style(f"\nReport saved: {report_path}", fg=typer.colors.GREEN))

    if not result.candidates:
        raise typer.Exit(code=1)


def _target_probability_lines(target: float, rows: list[tuple[str, float | None]]) -> list[str]:
    """Plain-English lines for the probability that each plan reaches a target."""
    lines = [
        f"- `{name}`: {probability:.0%} of the model's simulations reach {target:,.0f}."
        for name, probability in rows
        if probability is not None
    ]
    lines.append("")
    lines.append(
        "This is the chance of reaching the full target, not the share of the target "
        "reached, and it assumes the model is right. Check the run's Trust Card."
    )
    return lines


@app.command(name="suggest-plan")
def suggest_plan_cmd(
    run_id: str = typer.Option(..., "--run-id"),
    baseline: Path = typer.Option(
        ...,
        "--baseline",
        exists=True,
        help="Plan CSV that sets the periods and each channel's timing.",
    ),
    budget: float | None = typer.Option(
        None,
        "--budget",
        help="Total spend over the plan's periods. Default: the baseline plan's total.",
    ),
    target: float | None = typer.Option(
        None,
        "--target",
        help=(
            "A total outcome over the plan's periods. Alone, finds the lowest "
            "spend that reaches it at 50%, 80% and 90% probability. With "
            "--budget, reports the probability that the suggested plan reaches it."
        ),
    ),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    max_channel_change: float | None = typer.Option(
        None,
        "--max-channel-change",
        help=(
            "Override the run config's max_channel_change "
            "(maximum relative change for any channel)."
        ),
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Directory to write suggested plan CSVs into. Default: <run_dir>/suggested_plans/",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Override the run's stored seed for posterior-predictive sampling.",
    ),
) -> None:
    """Suggest a plan for a budget, or the lowest-spend plans for a target.

    The suggestion is the plan the fitted model scores highest within the
    ``scenario_generation`` limits in the run config. It is reported with
    its uncertainty; it is the model's answer, not a promise.
    """
    from wanamaker.config import load_config
    from wanamaker.forecast import suggest_plan as run_suggest_plan
    from wanamaker.reports import build_plan_suggestion_context, render_plan_suggestion

    plan_engine, _, summary, paths, run_seed = _load_run_for_forecast(artifact_dir, run_id)
    seed_used = seed if seed is not None else run_seed
    cfg = load_config(paths.config)
    constraints = _resolved_scenario_constraints(
        cfg, top_n=None, max_channel_change=max_channel_change, budget_mode=None
    )

    typer.echo(f"Searching plans for run {run_id} (seed={seed_used})…")
    try:
        suggestion = run_suggest_plan(
            summary,
            baseline,
            constraints,
            seed=seed_used,
            engine=plan_engine,
            budget=budget,
            target=target,
            baseline_label=baseline.stem,
        )
    except ValueError as exc:
        typer.echo(typer.style(f"Error: {exc}", fg=typer.colors.RED), err=True)
        raise typer.Exit(code=1) from exc

    out_dir = output_dir if output_dir is not None else paths.root / "suggested_plans"
    out_dir.mkdir(parents=True, exist_ok=True)
    for plan in suggestion.plans:
        csv_path = out_dir / f"{plan.label}.csv"
        plan.plan.to_csv(csv_path, index=False)
        typer.echo(f"Plan saved: {csv_path}")

    report = render_plan_suggestion(
        build_plan_suggestion_context(
            suggestion,
            run_id=run_id,
            max_channel_change=constraints.max_channel_change,
            require_historical_support=constraints.require_historical_support,
        )
    )
    typer.echo("")
    typer.echo(report)
    report_path = paths.root / "plan_suggestion.md"
    report_path.write_text(report, encoding="utf-8")
    typer.echo(typer.style(f"Report saved: {report_path}", fg=typer.colors.GREEN))

    if not suggestion.plans:
        raise typer.Exit(code=1)


def _resolved_scenario_constraints(
    cfg: Any,
    *,
    top_n: int | None,
    max_channel_change: float | None,
    budget_mode: str | None,
) -> Any:
    """Resolve scenario constraints from config, applying any CLI overrides.

    CLI flags override individual fields without rewriting the YAML, so
    users can re-run ``suggest-scenarios`` with different bounds without
    re-fitting the model.
    """
    from pydantic import ValidationError

    from wanamaker.config import ScenarioGenerationConfig
    from wanamaker.forecast import resolve_scenario_generation_constraints

    base = cfg.scenario_generation or ScenarioGenerationConfig()
    overrides: dict[str, Any] = {}
    if top_n is not None:
        overrides["top_n"] = top_n
    if max_channel_change is not None:
        overrides["max_channel_change"] = max_channel_change
    if budget_mode is not None:
        overrides["budget_mode"] = budget_mode
    if overrides:
        # ``model_copy(update=...)`` skips validation, so bounds/literal
        # checks on the overridden fields would silently slip through.
        # Round-trip through ``model_validate`` to fail closed on invalid
        # CLI values (e.g. ``--top-n 0``, ``--budget-mode nonsense``).
        merged = {**base.model_dump(), **overrides}
        try:
            base = ScenarioGenerationConfig.model_validate(merged)
        except ValidationError as exc:
            typer.echo(
                typer.style(
                    f"Error: invalid scenario_generation override:\n{exc}",
                    fg=typer.colors.RED,
                ),
                err=True,
            )
            raise typer.Exit(code=1) from exc

    overridden_cfg = cfg.model_copy(update={"scenario_generation": base})
    try:
        return resolve_scenario_generation_constraints(overridden_cfg)
    except ValueError as exc:
        typer.echo(typer.style(f"Error: {exc}", fg=typer.colors.RED), err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="compare-calibration")
def compare_calibration_cmd(
    uncalibrated_run: str = typer.Option(..., "--uncalibrated-run"),
    calibrated_run: str = typer.Option(..., "--calibrated-run"),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help=(
            "Path to save the Markdown report. Default: <calibrated_run>/calibration_comparison.md"
        ),
    ),
) -> None:
    """Compare an uncalibrated run against a calibrated run on the same data.

    Validates that the two runs share the same training data
    (data_hash) and the same channel set, and that exactly one of them
    has lift-test priors. Produces a Markdown report flagging which
    channels' ROI moved materially after calibration and classifying
    each channel as experiment-dominant, history-dominant, directional
    shift, secondary shift, or no material change.
    """
    from wanamaker.artifacts import deserialize_summary, run_paths
    from wanamaker.config import load_config
    from wanamaker.reports import (
        CalibrationModeError,
        build_calibration_comparison_context,
        compare_calibration,
        render_calibration_comparison,
    )

    uncal_paths = run_paths(artifact_dir, uncalibrated_run)
    cal_paths = run_paths(artifact_dir, calibrated_run)

    for label, run_id, paths in (
        ("uncalibrated", uncalibrated_run, uncal_paths),
        ("calibrated", calibrated_run, cal_paths),
    ):
        if not paths.config.exists() or not paths.summary.exists():
            typer.echo(
                typer.style(
                    f"Error: {label} run {run_id!r} not found at {paths.root} "
                    "(missing config.yaml or summary.json).",
                    fg=typer.colors.RED,
                ),
                err=True,
            )
            raise typer.Exit(code=1)

    # data_hash must match exactly — that is the contract for "same data,
    # different calibration".
    uncal_hash = uncal_paths.data_hash.read_text().strip() if uncal_paths.data_hash.exists() else ""
    cal_hash = cal_paths.data_hash.read_text().strip() if cal_paths.data_hash.exists() else ""
    if not uncal_hash or not cal_hash or uncal_hash != cal_hash:
        typer.echo(
            typer.style(
                f"Error: runs were fit on different training data. "
                f"data_hash for {uncalibrated_run}: {uncal_hash or '(missing)'}; "
                f"for {calibrated_run}: {cal_hash or '(missing)'}. Both runs "
                "must use the same input CSV.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)

    uncal_summary = deserialize_summary(uncal_paths.summary.read_text())
    cal_summary = deserialize_summary(cal_paths.summary.read_text())

    uncal_cfg = load_config(uncal_paths.config)
    cal_cfg = load_config(cal_paths.config)
    _require_unchanged_lift_tests(uncal_paths, uncal_cfg, uncalibrated_run)
    _require_unchanged_lift_tests(cal_paths, cal_cfg, calibrated_run)
    uncal_priors = _load_lift_priors_if_any(uncal_cfg)
    cal_priors = _load_lift_priors_if_any(cal_cfg)
    uncal_calibrated = bool(uncal_priors)
    cal_calibrated = bool(cal_priors)

    # Exactly one must be calibrated. Both calibrated or neither
    # calibrated isn't the pairing this report exists to compare.
    if uncal_calibrated == cal_calibrated:
        if uncal_calibrated:
            msg = (
                "Both runs have lift-test priors. compare-calibration "
                "expects exactly one calibrated run and one uncalibrated "
                "run. Pass an uncalibrated run as --uncalibrated-run."
            )
        else:
            msg = (
                "Neither run has lift-test priors. compare-calibration "
                "needs exactly one calibrated run. Pass the calibrated "
                "run id as --calibrated-run."
            )
        typer.echo(typer.style(f"Error: {msg}", fg=typer.colors.RED), err=True)
        raise typer.Exit(code=1)

    # Make sure the user didn't swap the flags (calibrated run as
    # uncalibrated, etc.). We require the labels to match the priors.
    if uncal_calibrated and not cal_calibrated:
        typer.echo(
            typer.style(
                "Error: the run passed as --uncalibrated-run actually has "
                "lift-test priors, and vice versa. Swap the flag values.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        comparison = compare_calibration(
            uncal_summary,
            cal_summary,
            uncalibrated_run_id=uncalibrated_run,
            calibrated_run_id=calibrated_run,
            calibrated_channels=list(cal_priors.keys()) if cal_priors else [],
        )
    except CalibrationModeError:
        # Defensive — the mode check above should have caught both branches.
        raise
    except ValueError as exc:
        typer.echo(typer.style(f"Error: {exc}", fg=typer.colors.RED), err=True)
        raise typer.Exit(code=1) from exc

    context = build_calibration_comparison_context(comparison)
    body = render_calibration_comparison(context)

    output_path = output if output is not None else cal_paths.root / "calibration_comparison.md"
    output_path.write_text(body, encoding="utf-8")
    typer.echo(comparison.summary_sentence)
    typer.echo(typer.style(f"\nReport saved: {output_path}", fg=typer.colors.GREEN))


@app.command(name="recommend-ramp")
def recommend_ramp(
    run_id: str = typer.Option(..., "--run-id"),
    baseline: Path = typer.Option(..., "--baseline", exists=True),
    target: Path = typer.Option(..., "--target", exists=True),
    artifact_dir: Path = typer.Option(
        Path(".wanamaker"),
        "--artifact-dir",
        help="Root of the runs directory (default: .wanamaker).",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Override the run's stored seed for posterior-predictive sampling.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help=(
            "Path to save the Markdown report. Default: <run_dir>/ramp_<baseline>_to_<target>.md"
        ),
    ),
) -> None:
    """Recommend a risk-adjusted ramp from a baseline plan to a target plan."""
    from wanamaker.artifacts import deserialize_refresh_diff
    from wanamaker.config import load_config
    from wanamaker.forecast.ramp import recommend_ramp as run_recommend_ramp
    from wanamaker.reports import (
        build_ramp_recommendation_context,
        render_ramp_recommendation,
    )

    plan_engine, _, summary, paths, run_seed = _load_run_for_forecast(artifact_dir, run_id)
    seed_used = seed if seed is not None else run_seed

    refresh_diff = None
    if paths.refresh_diff.exists():
        refresh_diff = deserialize_refresh_diff(paths.refresh_diff.read_text())

    cfg = load_config(paths.config)
    trust_card, spend_by_channel = _build_run_trust_card(
        paths, summary, cfg, refresh_diff=refresh_diff
    )

    typer.echo(
        f"Recommending ramp from {baseline} to {target} with run {run_id} (seed={seed_used})..."
    )
    recommendation = run_recommend_ramp(
        summary,
        baseline,
        target,
        seed_used,
        plan_engine,
        trust_card=trust_card,
    )

    _print_ramp_recommendation(recommendation)
    advisor_handoff = _ramp_advisor_handoff(
        recommendation,
        summary,
        spend_by_channel=spend_by_channel,
    )

    output_path = (
        output if output is not None else (paths.root / f"ramp_{baseline.stem}_to_{target.stem}.md")
    )
    context = build_ramp_recommendation_context(
        recommendation,
        run_id=run_id,
        baseline_path=baseline,
        target_path=target,
        advisor_handoff=advisor_handoff,
    )
    output_path.write_text(render_ramp_recommendation(context), encoding="utf-8")
    typer.echo(typer.style(f"\nReport saved: {output_path}", fg=typer.colors.GREEN))


@app.command()
def refresh(
    config: Path = typer.Option(..., "--config", "-c", exists=True),
    anchor_strength: str | None = typer.Option(
        None,
        "--anchor-strength",
        help=(
            "Override the config's anchor strength. One of: none, light, "
            "medium, heavy, or a float in [0, 1]. See FR-4.4."
        ),
    ),
    previous_run_id: str | None = typer.Option(
        None,
        "--previous-run-id",
        help=(
            "Explicit prior run ID to anchor and diff against. Use this when "
            "the refreshed data lives at a new CSV path."
        ),
    ),
    skip_validation: bool = typer.Option(
        False,
        "--skip-validation",
        help=(
            "Expert flag: bypass the data readiness diagnostic. "
            "Recorded in the run manifest and flagged on the Trust Card."
        ),
        hidden=True,
    ),
) -> None:
    """Re-run the model with light posterior anchoring and emit a diff (FR-4)."""
    import dataclasses

    from wanamaker import __version__
    from wanamaker.artifacts import (
        hash_anchor_priors,
        hash_config,
        hash_file,
        make_run_fingerprint,
        run_paths,
        serialize_refresh_diff,
        serialize_summary,
        write_manifest,
    )
    from wanamaker.config import load_config
    from wanamaker.data.io import load_input_csv
    from wanamaker.engine.pymc import PyMCEngine
    from wanamaker.model.builder import build_model_spec
    from wanamaker.refresh.diff import compute_diff

    # ------------------------------------------------------------------
    # 1. Load config and resolve anchor strength (CLI overrides config)
    # ------------------------------------------------------------------
    typer.echo(f"Loading config: {config}")
    cfg = load_config(config)

    raw_anchor = anchor_strength if anchor_strength is not None else cfg.refresh.anchor_strength
    weight = _resolve_anchor_strength(raw_anchor)
    typer.echo(f"Anchor strength: {raw_anchor!r} (weight={weight:.3f})")

    # ------------------------------------------------------------------
    # 2. Load data
    # ------------------------------------------------------------------
    typer.echo(f"Loading data: {cfg.data.csv_path}")
    data = load_input_csv(cfg.data)
    typer.echo(f"  {len(data)} rows × {len(data.columns)} columns")

    # ------------------------------------------------------------------
    # 3. Resolve prior run (explicit --previous-run-id or latest matching CSV)
    # ------------------------------------------------------------------
    if previous_run_id is not None:
        prev_run_id, prev_summary, prev_cfg = _load_previous_run_by_id(
            cfg.run.artifact_dir, previous_run_id
        )
        if prev_run_id is None or prev_summary is None:
            typer.echo(
                typer.style(
                    f"Error: previous run {previous_run_id!r} not found or incomplete in "
                    f"{cfg.run.artifact_dir / 'runs'}.",
                    fg=typer.colors.RED,
                ),
                err=True,
            )
            raise typer.Exit(code=1)
    else:
        prev_run_id, prev_summary, prev_cfg = _find_previous_run(
            cfg.run.artifact_dir, cfg.data.csv_path
        )
        if prev_run_id is None or prev_summary is None:
            typer.echo(
                typer.style(
                    f"Error: no previous run found in {cfg.run.artifact_dir / 'runs'} for "
                    f"data file {cfg.data.csv_path}. Run 'wanamaker fit --config {config}' first, "
                    "or pass --previous-run-id if the refreshed CSV has a new filename.",
                    fg=typer.colors.RED,
                ),
                err=True,
            )
            raise typer.Exit(code=1)
    typer.echo(f"Previous run: {prev_run_id}")

    # ------------------------------------------------------------------
    # 4. Diagnostic (or record skip)
    # ------------------------------------------------------------------
    readiness_level: str | None
    if skip_validation:
        typer.echo(
            typer.style(
                "WARNING: --skip-validation set. Diagnostic bypassed. "
                "This will be recorded in the run manifest.",
                fg=typer.colors.YELLOW,
            )
        )
        readiness_level = "skipped"
    else:
        readiness_level = _run_diagnostics(data, cfg)
        if readiness_level == "not_recommended":
            typer.echo(
                typer.style(
                    "Error: refresh blocked because data readiness is 'not_recommended'. "
                    "Resolve the blocker(s) above before refreshing, or pass "
                    "--skip-validation only for automated/test pipelines.",
                    fg=typer.colors.RED,
                ),
                err=True,
            )
            raise typer.Exit(code=1)

    # ------------------------------------------------------------------
    # 5. Build ModelSpec with anchor priors derived from the previous run
    # ------------------------------------------------------------------
    base_spec = build_model_spec(cfg)
    anchor_priors = _build_anchor_priors(prev_summary, weight)
    model_spec = dataclasses.replace(base_spec, anchor_priors=anchor_priors)
    typer.echo(
        f"Model: {len(model_spec.channels)} channel(s), "
        f"{len(model_spec.control_columns)} control(s), "
        f"runtime_mode={model_spec.runtime_mode}, "
        f"anchored_params={len(anchor_priors)}"
    )

    # ------------------------------------------------------------------
    # 6. Hashes, fingerprint, run_id
    # ------------------------------------------------------------------
    data_hash = hash_file(cfg.data.csv_path)
    lift_csv = _lift_test_csv_path(cfg)
    lift_test_hash = hash_file(lift_csv) if lift_csv is not None else None
    config_hash = _analytical_config_hash(cfg, hash_config)
    engine = PyMCEngine()
    engine_version = _get_pymc_version()
    # The anchor priors carry the previous posterior and the effective weight
    # (which --anchor-strength can override), so they go into the fingerprint.
    anchor_digest = hash_anchor_priors(anchor_priors)
    fingerprint = make_run_fingerprint(
        data_hash=data_hash,
        config_hash=config_hash,
        package_version=__version__,
        engine_name=engine.name,
        engine_version=engine_version,
        seed=cfg.run.seed,
        anchor_digest=anchor_digest,
        lift_test_hash=lift_test_hash,
    )
    timestamp_utc = datetime.now(UTC)
    timestamp_str = timestamp_utc.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{fingerprint[:8]}_{timestamp_str}"
    paths = run_paths(cfg.run.artifact_dir, run_id)
    typer.echo(f"Run ID: {run_id}")
    typer.echo(f"Artifacts: {paths.root}")

    # ------------------------------------------------------------------
    # 7. Re-fit the model with anchored priors
    # ------------------------------------------------------------------
    typer.echo("Re-fitting model with anchored priors…")
    _echo_second_fit(model_spec)
    result = engine.fit(
        model_spec=model_spec,
        data=data,
        seed=cfg.run.seed,
        runtime_mode=cfg.run.runtime_mode,
    )
    typer.echo("Fit complete.")

    # ------------------------------------------------------------------
    # 8. Persist standard run artifacts
    # ------------------------------------------------------------------
    write_manifest(
        paths,
        run_id=run_id,
        run_fingerprint=fingerprint,
        timestamp=timestamp_utc.isoformat(),
        seed=cfg.run.seed,
        engine_name=engine.name,
        engine_version=engine_version,
        wanamaker_version=__version__,
        skip_validation=skip_validation,
        readiness_level=readiness_level,
        anchoring={
            "previous_run_id": prev_run_id,
            "weight": weight,
            "anchor_priors_digest": anchor_digest,
        },
    )
    shutil.copy2(config, paths.config)
    paths.data_hash.write_text(data_hash)
    if lift_test_hash is not None:
        paths.lift_test_hash.write_text(lift_test_hash)
    paths.timestamp.write_text(timestamp_utc.isoformat())
    paths.engine.write_text(f"{engine.name}=={engine_version}")
    paths.summary.write_text(serialize_summary(result.summary))
    _write_posterior(result.posterior, paths.posterior)

    # ------------------------------------------------------------------
    # 9. Compute and persist the refresh diff (FR-4.2 / FR-4.3)
    # ------------------------------------------------------------------
    config_changed = _refresh_config_changed(prev_cfg, cfg)
    windows = _refresh_contribution_windows(
        engine,
        run_paths(cfg.run.artifact_dir, prev_run_id).root,
        prev_summary,
        result,
    )
    diff = compute_diff(
        prev_summary,
        result.summary,
        prev_run_id,
        run_id,
        config_changed=config_changed,
        windows=windows,
    )
    paths.refresh_diff.write_text(serialize_refresh_diff(diff))
    _print_diff_summary(diff)

    typer.echo(typer.style(f"\nDone. Run ID: {run_id}", fg=typer.colors.GREEN, bold=True))
    typer.echo(f"  {paths.root}")


# ---------------------------------------------------------------------------
# Private helpers (not part of the public CLI surface)
# ---------------------------------------------------------------------------


def _infer_columns(df: object) -> tuple[str | None, str | None]:
    """Heuristically infer date and target columns from a DataFrame.

    Resolution order for **date column**:
    1. Any column whose lowercase name contains "date", "week", "day", "month",
       "period", "timestamp", or "time".
    2. The first non-numeric column whose first five non-null values all parse
       as datetimes via ``pd.to_datetime``.

    Resolution order for **target column**:
    1. Any numeric column whose lowercase name contains "revenue", "sales",
       "target", "kpi", or "metric".
    2. The first numeric column that is not the inferred date column.

    Returns a ``(date_col, target_col)`` tuple; either element may be ``None``
    when inference fails.
    """
    import pandas as pd

    assert isinstance(df, pd.DataFrame)

    date_hints = ("date", "week", "day", "month", "period", "timestamp", "time")
    target_hints = ("revenue", "sales", "target", "kpi", "metric")

    # --- Date column ---
    date_col: str | None = None
    for col in df.columns:
        if any(hint in col.lower() for hint in date_hints):
            date_col = col
            break
    if date_col is None:
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                continue
            try:
                pd.to_datetime(df[col].dropna().head(5))
                date_col = col
                break
            except (ValueError, TypeError):
                pass

    # --- Target column ---
    # Only infer from name hints; do not fall back to "first numeric column"
    # so that columns with opaque names like "col_a" are not silently mis-labelled.
    # Users with non-standard column names should use --target-column explicitly.
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != date_col]
    target_col: str | None = None
    for col in numeric_cols:
        if any(hint in col.lower() for hint in target_hints):
            target_col = col
            break

    return date_col, target_col


def _run_diagnostics(data: object, cfg: object) -> str:
    """Run the implemented readiness suite for ``fit`` / ``refresh``.

    Calls the same shared check-runner used by ``wanamaker diagnose`` so
    the gate that decides whether to write run artifacts sees every
    available signal — history length, date regularity, missing values,
    target stability, structural breaks, and (with config in hand)
    spend variation, collinearity, variable count, and target leakage.

    Returns the resulting ``ReadinessLevel`` as a string and prints any
    blockers / warnings to stdout. ``--skip-validation`` remains the
    explicit opt-out path (handled by the caller).
    """
    import pandas as pd

    from wanamaker.config import WanamakerConfig
    from wanamaker.diagnose.readiness import CheckSeverity

    assert isinstance(data, pd.DataFrame)
    assert isinstance(cfg, WanamakerConfig)

    results = _run_readiness_checks(
        data,
        target_column=cfg.data.target_column,
        date_column=cfg.data.date_column,
        spend_columns=list(cfg.data.spend_columns or []),
        control_columns=list(cfg.data.control_columns or []),
    )
    level = _readiness_level_from_results(results)

    for r in results:
        if r.severity in (CheckSeverity.BLOCKER, CheckSeverity.WARNING):
            colour = (
                typer.colors.RED if r.severity == CheckSeverity.BLOCKER else typer.colors.YELLOW
            )
            typer.echo(
                typer.style(
                    f"  [{r.severity.value.upper()}] {r.message}",
                    fg=colour,
                )
            )

    typer.echo(f"Readiness: {level.value}")
    return str(level.value)


def _run_readiness_checks(
    df: object,
    *,
    target_column: str | None,
    date_column: str | None,
    spend_columns: list[str] | None = None,
    control_columns: list[str] | None = None,
) -> list[Any]:
    """Run the full implemented readiness suite against ``df``.

    Spend-aware checks (variation, collinearity, variable count) only run
    when ``spend_columns`` is non-empty; target-leakage runs only when
    both ``control_columns`` and ``target_column`` are present. Checks
    that raise ``NotImplementedError`` are silently skipped (so this
    helper degrades gracefully against future check rollouts).
    ``KeyError`` / ``ValueError`` from a single check become an inline
    WARNING — the user gets a clear "this check was skipped" line rather
    than a crash that masks every other check's results.
    """
    import pandas as pd

    from wanamaker.diagnose.checks import (
        check_collinearity,
        check_date_regularity,
        check_history_length,
        check_missing_values,
        check_spend_variation,
        check_structural_breaks,
        check_target_leakage,
        check_target_stability,
        check_variable_count,
    )
    from wanamaker.diagnose.readiness import CheckResult, CheckSeverity

    assert isinstance(df, pd.DataFrame)

    results: list[CheckResult] = []

    def _try(fn: Any, *args: Any, **kwargs: Any) -> None:
        try:
            out = fn(*args, **kwargs)
            if isinstance(out, list):
                results.extend(out)
            elif out is not None:
                results.append(out)
        except NotImplementedError:
            pass
        except (KeyError, ValueError) as exc:
            results.append(
                CheckResult(
                    name=fn.__name__.removeprefix("check_"),
                    severity=CheckSeverity.WARNING,
                    message=f"Check skipped — {exc}",
                )
            )

    _try(check_history_length, df, date_column)
    _try(check_date_regularity, df, date_column)
    _try(check_missing_values, df)
    _try(check_target_stability, df, target_column)
    _try(check_structural_breaks, df, target_column, date_column)

    if spend_columns:
        _try(check_spend_variation, df, spend_columns)
        _try(check_collinearity, df, spend_columns, control_columns or [])
        _try(check_variable_count, df, spend_columns, control_columns or [])
    if control_columns and target_column:
        _try(check_target_leakage, df, target_column, control_columns)

    return results


def _readiness_level_from_results(results: list[Any]) -> Any:
    """Map a list of ``CheckResult`` to a ``ReadinessLevel``.

    BLOCKER → NOT_RECOMMENDED · WARNING → USABLE_WITH_WARNINGS · else READY.
    """
    from wanamaker.diagnose.readiness import CheckSeverity, ReadinessLevel

    blockers = [r for r in results if r.severity == CheckSeverity.BLOCKER]
    warnings = [r for r in results if r.severity == CheckSeverity.WARNING]
    if blockers:
        return ReadinessLevel.NOT_RECOMMENDED
    if warnings:
        return ReadinessLevel.USABLE_WITH_WARNINGS
    return ReadinessLevel.READY


def _analytical_config_hash(
    cfg: object,
    hash_config_fn: Callable[[dict[str, Any]], str],
) -> str:
    """Hash only the analytical fields of the config (exclude storage paths)."""
    from wanamaker.config import WanamakerConfig

    assert isinstance(cfg, WanamakerConfig)

    # Include everything except artifact_dir (storage, not analytical).
    d = cfg.model_dump()
    d.get("run", {}).pop("artifact_dir", None)
    return hash_config_fn(d)


def _get_pymc_version() -> str:
    """Return the installed PyMC version string, or 'unknown' if not available.

    Uses ``importlib.metadata`` so the engine version can be read without
    actually importing PyMC (which would pull in arviz / pytensor and
    violate the lazy-import contract that ``test_pymc_engine`` relies on).
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("pymc")
    except PackageNotFoundError:
        return "unknown"


def _write_posterior(posterior: object, path: object) -> None:
    """Write the posterior draws to a NetCDF file via ArviZ InferenceData."""
    from pathlib import Path as _Path

    from wanamaker.engine.base import Posterior
    from wanamaker.engine.pymc import PyMCRawPosterior

    assert isinstance(posterior, Posterior)
    assert isinstance(path, _Path)

    raw = posterior.raw
    if isinstance(raw, PyMCRawPosterior):
        try:
            raw.idata.to_netcdf(str(path))
        except Exception as exc:  # pragma: no cover
            typer.echo(
                typer.style(
                    f"WARNING: could not write posterior.nc: {exc}",
                    fg=typer.colors.YELLOW,
                )
            )
    else:  # pragma: no cover
        typer.echo(
            typer.style(
                "WARNING: posterior type not recognised; posterior.nc not written.",
                fg=typer.colors.YELLOW,
            )
        )


def _resolve_anchor_strength(value: str | float) -> float:
    """Translate a raw CLI/YAML anchor-strength value to a numeric weight.

    Strings that parse as floats are treated as numeric weights;
    everything else is treated as a preset name and validated by
    ``resolve_anchor_weight``.
    """
    from wanamaker.refresh.anchor import resolve_anchor_weight

    if isinstance(value, str):
        try:
            parsed: str | float = float(value)
        except ValueError:
            parsed = value
    else:
        parsed = value
    return resolve_anchor_weight(parsed)


def _find_previous_run(
    artifact_dir: Path, csv_path: Path
) -> tuple[str | None, Any | None, Any | None]:
    """Find the most recent prior run whose snapshotted config used ``csv_path``.

    Run IDs encode an ISO timestamp, so the lexicographically newest entry
    in ``list_runs`` is the most recent. We iterate newest-first and return
    on the first match. Runs with missing or malformed artifacts are skipped
    silently so a corrupt run cannot block refresh.

    Args:
        artifact_dir: Directory containing the ``runs/`` subdirectory.
        csv_path: Data file path from the current config.

    Returns:
        A tuple ``(run_id, posterior_summary, prev_config)`` for the matching
        run, or ``(None, None, None)`` if no run matches.
    """
    from wanamaker.artifacts import deserialize_summary, list_runs, run_paths
    from wanamaker.config import load_config

    target = _normalize_path(csv_path)
    for run_id in reversed(list_runs(artifact_dir)):
        paths = run_paths(artifact_dir, run_id)
        if not paths.config.exists() or not paths.summary.exists():
            continue
        try:
            prev_cfg = load_config(paths.config)
        except Exception:  # noqa: BLE001 — corrupt snapshot, skip
            continue
        if _normalize_path(prev_cfg.data.csv_path) != target:
            continue
        try:
            summary = deserialize_summary(paths.summary.read_text())
        except (ValueError, KeyError):
            continue
        return run_id, summary, prev_cfg
    return None, None, None


def _load_previous_run_by_id(
    artifact_dir: Path, run_id: str
) -> tuple[str | None, Any | None, Any | None]:
    """Load an explicit prior run by ID for ``wanamaker refresh --previous-run-id``."""
    from wanamaker.artifacts import deserialize_summary, run_paths
    from wanamaker.config import load_config

    paths = run_paths(artifact_dir, run_id)
    if not paths.config.exists() or not paths.summary.exists():
        return None, None, None
    try:
        prev_cfg = load_config(paths.config)
        summary = deserialize_summary(paths.summary.read_text())
    except Exception:  # noqa: BLE001
        return None, None, None
    return run_id, summary, prev_cfg


def _refresh_config_changed(prev_cfg: Any | None, curr_cfg: Any) -> bool:
    """Return True when analytical model configuration changed between runs.

    Excludes storage paths (``artifact_dir``), ``csv_path`` (refreshes often
    point at a new dated CSV), and ``refresh.anchor_strength`` so routine
    refreshes are not marked ``USER_INDUCED``.
    """
    if prev_cfg is None:
        return False

    def _model_signature(cfg: Any) -> dict[str, Any]:
        d = cfg.model_dump()
        d.get("data", {}).pop("csv_path", None)
        d.get("run", {}).pop("artifact_dir", None)
        d.pop("refresh", None)
        d.pop("scenario_generation", None)
        return dict(d)

    return _model_signature(prev_cfg) != _model_signature(curr_cfg)


def _normalize_path(path: Path) -> str:
    """Best-effort canonical form for path comparison.

    Uses ``Path.resolve`` (which works on non-existent paths) and falls
    back to ``str(path)`` if resolution fails on the platform.
    """
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)


def _build_anchor_priors(prev_summary: object, weight: float) -> dict[str, AnchoredPrior]:
    """Build per-parameter mixture priors from a previous PosteriorSummary.

    Every scalar parameter from the previous run is given a corresponding
    ``AnchoredPrior`` keyed by the parameter's stable name. The PyMC engine
    only consumes the keys it recognises (e.g. ``channel.<n>.half_life``)
    and silently ignores the rest, so we don't filter here.

    Args:
        prev_summary: ``PosteriorSummary`` from the prior run.
        weight: Mixture weight in ``[0, 1]`` for the previous-posterior
            component. ``0.0`` produces priors that fully fall back to
            defaults; ``1.0`` produces full anchoring.

    Returns:
        A dict suitable for ``ModelSpec.anchor_priors``.
    """
    from wanamaker.engine.summary import PosteriorSummary
    from wanamaker.model.spec import AnchoredPrior

    assert isinstance(prev_summary, PosteriorSummary)
    return {
        p.name: AnchoredPrior(mean=p.mean, sd=p.sd, weight=weight) for p in prev_summary.parameters
    }


def _print_diff_summary(diff: object) -> None:
    """Print a short user-facing summary of a refresh diff.

    Lists the count of movements per ``MovementClass`` and the unexplained
    fraction (the headline refresh-stability metric, FR-4.5).
    """
    from collections import Counter

    from wanamaker.refresh.classify import unexplained_fraction
    from wanamaker.refresh.diff import RefreshDiff

    assert isinstance(diff, RefreshDiff)
    typer.echo("\nRefresh diff:")
    typer.echo(f"  {len(diff.movements)} parameter(s) compared")

    counts = Counter(
        m.movement_class.value if m.movement_class is not None else "unclassified"
        for m in diff.movements
    )
    for cls, n in sorted(counts.items()):
        typer.echo(f"    {cls}: {n}")

    fraction = unexplained_fraction(list(diff.movements))
    colour = (
        typer.colors.GREEN
        if fraction < 0.1
        else (typer.colors.YELLOW if fraction < 0.25 else typer.colors.RED)
    )
    typer.echo(typer.style(f"  Unexplained fraction: {fraction:.1%}", fg=colour))
    if diff.n_comparison_periods is not None:
        typer.echo(
            f"  Contributions compared over the {diff.n_comparison_periods} period(s) both "
            f"runs cover ({diff.comparison_start} – {diff.comparison_end})."
        )
    if not diff.contributions_compared:
        typer.echo(
            typer.style(
                "  Channel contributions were not compared: the previous run did not record "
                "which periods it covered (it was saved by an older Wanamaker version).",
                fg=typer.colors.YELLOW,
            )
        )
    if diff.new_periods:
        typer.echo(
            f"  New period(s) in this run: {len(diff.new_periods)} "
            f"({diff.new_periods[0]} – {diff.new_periods[-1]}). Their contribution is "
            "reported separately and not counted as movement."
        )


def _refresh_contribution_windows(
    engine: Any, previous_run_dir: Path, previous_summary: Any, result: Any
) -> Any:
    """Contributions of both runs over their shared periods, or ``None``.

    ``None`` when the previous run did not record its period labels (older
    runs) or its posterior can't be read; ``compute_diff`` then leaves
    contribution movements out rather than compare different windows.
    """
    from wanamaker.refresh.diff import contribution_windows

    previous_periods = getattr(previous_summary, "periods", None)
    current_periods = result.summary.periods
    if not previous_periods or not current_periods:
        return None
    try:
        previous_draws = engine.saved_contribution_draws(previous_run_dir)
    except FileNotFoundError:
        return None
    current_draws = engine.contribution_draws(result.posterior)
    try:
        return contribution_windows(
            previous_draws, previous_periods, current_draws, current_periods
        )
    except ValueError:
        return None


def _load_run_for_forecast(artifact_dir: Path, run_id: str) -> tuple[Any, Any, Any, Any, int]:
    """Load everything ``forecast`` and ``compare-scenarios`` need for a run.

    Returns ``(plan_engine, posterior, summary, paths, run_seed)``:

    - ``plan_engine`` conforms to ``PosteriorPredictiveEngine`` and routes
      calls to the underlying ``PyMCEngine`` with the loaded ``Posterior``
      bound. The Protocol takes a ``PosteriorSummary`` while the engine
      needs a ``Posterior``; the bound adapter bridges them.
    - ``posterior`` is the reconstructed PyMC posterior (also returned so
      the caller can use it for unrelated work such as report rendering).
    - ``summary`` is the ``PosteriorSummary`` from ``summary.json``.
    - ``paths`` is the resolved ``RunPaths`` for the run directory.
    - ``run_seed`` comes from the snapshotted config; the CLI applies it
      when ``--seed`` is not specified.
    """
    from wanamaker.artifacts import deserialize_summary, run_paths
    from wanamaker.config import load_config
    from wanamaker.data.io import load_input_csv
    from wanamaker.engine.pymc import IncompatiblePosteriorError, PyMCEngine
    from wanamaker.model.builder import build_model_spec

    paths = run_paths(artifact_dir, run_id)
    if not paths.config.exists():
        typer.echo(
            typer.style(
                f"Error: run {run_id!r} not found in {artifact_dir / 'runs'}. "
                "Run 'wanamaker fit' first or check --artifact-dir.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)
    if not paths.posterior.exists():
        typer.echo(
            typer.style(
                f"Error: posterior.nc missing for run {run_id!r} at {paths.posterior}. "
                "The fit may have been interrupted; re-run 'wanamaker fit'.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)
    if not paths.summary.exists():
        typer.echo(
            typer.style(
                f"Error: summary.json missing for run {run_id!r} at {paths.summary}.",
                fg=typer.colors.RED,
            ),
            err=True,
        )
        raise typer.Exit(code=1)

    cfg = load_config(paths.config)
    _require_unchanged_input_data(paths, cfg.data.csv_path, run_id)
    typer.echo(f"Loading data: {cfg.data.csv_path}")
    data = load_input_csv(cfg.data)
    model_spec = build_model_spec(cfg)
    summary = deserialize_summary(paths.summary.read_text())

    typer.echo("Reconstructing PyMC model from run artifact…")
    engine = PyMCEngine()
    try:
        posterior = engine.load_posterior(paths.root, model_spec, data)
    except IncompatiblePosteriorError as exc:
        typer.echo(typer.style(f"Error: {exc}", fg=typer.colors.RED), err=True)
        raise typer.Exit(code=1) from exc
    plan_engine = _PosteriorBoundEngine(engine, posterior)
    return plan_engine, posterior, summary, paths, int(cfg.run.seed)


def _lift_test_csv_path(cfg: Any) -> Path | None:
    """Return the configured lift-test CSV path, or ``None`` if there is none."""
    calibration = getattr(cfg, "calibration", None)
    lift_tests = getattr(calibration, "lift_tests", None)
    path = getattr(lift_tests, "path", None)
    if path is None:
        path = getattr(cfg.data, "lift_test_csv", None)
    return Path(path) if path is not None else None


def _require_unchanged_lift_tests(paths: Any, cfg: Any, run_id: str) -> None:
    """Exit unless the run's lift-test CSV still matches its recorded hash.

    Reports rebuild the lift-test priors from the configured CSV. If that
    file has been edited since the fit, the Trust Card's lift-test check and
    the calibration comparison would judge the saved estimates against
    experiments the run never saw.
    """
    from wanamaker.artifacts import hash_file

    lift_csv = _lift_test_csv_path(cfg)
    if lift_csv is None:
        return
    if not paths.lift_test_hash.exists():
        _exit_with_error(
            f"run {run_id!r} has no recorded lift-test hash ({paths.lift_test_hash}), so "
            "Wanamaker can't confirm the lift-test CSV is the one the run was fit with. "
            "Re-run 'wanamaker fit'."
        )
    if not lift_csv.exists():
        _exit_with_error(
            f"the lift-test CSV for run {run_id!r} is missing: {lift_csv}. Restore the "
            "file the run was fit with, or fit a new run."
        )
    if hash_file(lift_csv) != paths.lift_test_hash.read_text().strip():
        _exit_with_error(
            f"the lift-test CSV {lift_csv} has changed since run {run_id!r} was fit. "
            "This run's lift-test checks would compare its saved estimates with "
            "experiments it never saw. Restore the original file, or fit a new run "
            "with the updated lift tests."
        )


def _exit_with_error(message: str) -> NoReturn:
    """Print ``message`` as a red error and exit with code 1."""
    typer.echo(typer.style(f"Error: {message}", fg=typer.colors.RED), err=True)
    raise typer.Exit(code=1)


def _require_unchanged_input_data(paths: Any, csv_path: Path, run_id: str) -> None:
    """Exit unless ``csv_path`` still matches the data hash recorded for the run.

    Rebuilding a saved run's model from edited data would pair the saved
    posterior draws with new control scaling, spend medians, and fixed
    response curves. The graph check in ``load_posterior`` can't see that
    when the column names and row count are unchanged, so the file itself
    is checked here before anything is rebuilt.
    """
    from wanamaker.artifacts import hash_file

    def _fail(message: str) -> NoReturn:
        typer.echo(typer.style(f"Error: {message}", fg=typer.colors.RED), err=True)
        raise typer.Exit(code=1)

    if not paths.data_hash.exists():
        _fail(
            f"run {run_id!r} has no recorded data hash ({paths.data_hash}), so Wanamaker "
            "can't confirm the input CSV is the one the run was fit on. Re-run 'wanamaker fit'."
        )
    if not Path(csv_path).exists():
        _fail(
            f"the input CSV for run {run_id!r} is missing: {csv_path}. Restore the file the "
            "run was fit on, or fit a new run."
        )
    recorded = paths.data_hash.read_text().strip()
    if hash_file(Path(csv_path)) != recorded:
        _fail(
            f"the input CSV {csv_path} has changed since run {run_id!r} was fit. "
            "Forecasts and diagnostics from this run would mix its saved estimates with "
            "the edited data. "
            "Restore the original file, or run 'wanamaker refresh' (or 'wanamaker fit') "
            "on the new data and use that run instead."
        )


class _PosteriorBoundEngine:
    """Adapt ``PyMCEngine`` to the forecast layer's
    ``PosteriorPredictiveEngine`` protocol by binding a specific
    ``Posterior``.

    The protocol's signature takes a ``PosteriorSummary``; the engine call
    actually needs a ``Posterior``. Binding lets the CLI hand the engine
    object the forecast layer's ``forecast()`` and ``compare_scenarios()``
    expect without changing those public surfaces.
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
        return self._engine.channel_response(
            self._posterior, self._with_controls(new_data), multipliers, seed
        )

    def _with_controls(self, new_data: Any) -> Any:
        """Fill control columns the plan leaves out with their fitted means."""
        data_for_engine = new_data
        raw = getattr(self._posterior, "raw", None)
        model_spec = getattr(raw, "model_spec", None)
        control_columns = list(getattr(model_spec, "control_columns", []) or [])
        if control_columns and hasattr(new_data, "columns"):
            missing_controls = [c for c in control_columns if c not in new_data.columns]
            if missing_controls:
                control_means = dict(getattr(raw, "control_means", {}) or {})
                data_for_engine = new_data.copy()
                for col in missing_controls:
                    data_for_engine[col] = float(control_means.get(col, 0.0))
        return data_for_engine


def _print_forecast_table(result: Any) -> None:
    """Print the forecast result as a human-readable table."""
    typer.echo("\nPosterior predictive forecast")
    if result.spend_invariant_channels:
        typer.echo(
            typer.style(
                f"  Spend-invariant channels (no reallocation recommendation): "
                f"{', '.join(result.spend_invariant_channels)}",
                fg=typer.colors.YELLOW,
            )
        )
    if result.extrapolation_flags:
        typer.echo(
            typer.style(
                f"  Extrapolation warnings: {len(result.extrapolation_flags)} cell(s) "
                "outside the observed historical range:",
                fg=typer.colors.YELLOW,
            )
        )
        for flag in result.extrapolation_flags:
            typer.echo(
                typer.style(
                    f"    {flag.period} · {flag.channel}: planned {flag.planned_spend:,.0f} "
                    f"({flag.direction.replace('_', ' ')}; observed range "
                    f"{flag.observed_spend_min:,.0f}–{flag.observed_spend_max:,.0f})",
                    fg=typer.colors.YELLOW,
                )
            )
    typer.echo("")
    typer.echo(f"  {'Period':<12} {'Mean':>14} {'95% HDI low':>14} {'95% HDI high':>14}")
    for period, mean, low, high in zip(
        result.periods,
        result.mean,
        result.hdi_low,
        result.hdi_high,
        strict=True,
    ):
        typer.echo(f"  {period:<12} {mean:>14,.2f} {low:>14,.2f} {high:>14,.2f}")
    total_mean = sum(result.mean)
    typer.echo(f"  {'Total':<12} {total_mean:>14,.2f}")


def _format_forecast_markdown(result: Any, run_id: str, plan_path: Path) -> str:
    """Produce the saved Markdown report for a forecast."""
    lines: list[str] = []
    lines.append(f"# Forecast: {plan_path.name}")
    lines.append("")
    lines.append(f"- Run ID: `{run_id}`")
    lines.append(f"- Plan: `{plan_path}`")
    lines.append(f"- Credible interval: {result.interval_mass:.0%} HDI")
    lines.append("")

    if result.spend_invariant_channels:
        lines.append("## Spend-invariant channels")
        lines.append("")
        lines.append(
            "Saturation could not be estimated from training data. "
            "Reallocation recommendations are not produced for:"
        )
        lines.append("")
        for channel in result.spend_invariant_channels:
            lines.append(f"- `{channel}`")
        lines.append("")

    if result.extrapolation_flags:
        lines.append("## Extrapolation warnings")
        lines.append("")
        lines.append(
            f"{len(result.extrapolation_flags)} plan cell(s) fall outside the "
            "observed historical range. Predictions in these cells extrapolate "
            "the model beyond what data supports."
        )
        lines.append("")
        lines.append("| Period | Channel | Planned | Direction | Observed range |")
        lines.append("|---|---|---|---|---|")
        for flag in result.extrapolation_flags:
            lines.append(
                f"| {flag.period} | `{flag.channel}` | {flag.planned_spend:,.0f} | "
                f"{flag.direction.replace('_', ' ')} | "
                f"{flag.observed_spend_min:,.0f}–{flag.observed_spend_max:,.0f} |"
            )
        lines.append("")

    lines.append("## Predictive draws")
    lines.append("")
    lines.append("| Period | Mean | 95% HDI low | 95% HDI high |")
    lines.append("|---|---|---|---|")
    for period, mean, low, high in zip(
        result.periods,
        result.mean,
        result.hdi_low,
        result.hdi_high,
        strict=True,
    ):
        lines.append(f"| {period} | {mean:,.2f} | {low:,.2f} | {high:,.2f} |")
    total_mean = sum(result.mean)
    lines.append(f"| **Total** | **{total_mean:,.2f}** | | |")
    lines.append("")
    return "\n".join(lines) + "\n"


def _print_scenario_comparison_table(results: list[Any]) -> None:
    """Print the ranked scenario comparison as a human-readable table.

    Lead columns are decision-grade: rank, plan, expected outcome, delta
    vs baseline, P(beats baseline), P(material loss). The full 95% HDI
    is preserved in the saved Markdown report rather than the terminal
    summary so the line stays scannable.
    """
    typer.echo("\nScenario comparison (ranked by expected outcome)")
    typer.echo("")
    typer.echo(
        f"  {'Rank':<5} {'Plan':<24} {'Expected outcome':>18} "
        f"{'Delta vs baseline':>16} {'P(beats)':>10} {'P(loss)':>9}"
    )
    for rank, result in enumerate(results, start=1):
        if result.is_baseline:
            delta_label = "—"
            p_beats_label = "—"
            p_loss_label = "—"
        else:
            delta_label = f"{result.delta_vs_baseline_mean:+,.0f}"
            p_beats_label = f"{result.probability_beats_baseline:.0%}"
            p_loss_label = f"{result.probability_material_loss:.0%}"
        marker = " (baseline)" if result.is_baseline else ""
        plan_label = (result.plan_name + marker)[:24]
        typer.echo(
            f"  {rank:<5} {plan_label:<24} "
            f"{result.expected_outcome_mean:>18,.0f} "
            f"{delta_label:>16} {p_beats_label:>10} {p_loss_label:>9}"
        )

    typer.echo("")
    for result in results:
        typer.echo(f"  {result.plan_name}: {result.interpretation}")
    for result in results:
        if result.spend_invariant_channels:
            typer.echo(
                typer.style(
                    f"  {result.plan_name}: spend-invariant channels "
                    f"({', '.join(result.spend_invariant_channels)}) "
                    "are excluded from reallocation guidance.",
                    fg=typer.colors.YELLOW,
                )
            )
        if result.extrapolation_flags:
            typer.echo(
                typer.style(
                    f"  {result.plan_name}: {len(result.extrapolation_flags)} "
                    "extrapolation warning(s) — see saved report.",
                    fg=typer.colors.YELLOW,
                )
            )


def _format_scenario_comparison_markdown(results: list[Any], run_id: str) -> str:
    """Produce the saved Markdown report for a scenario comparison.

    Leads with a decision-grade ranking table (delta vs baseline,
    probability metrics) and a per-plan plain-English interpretation
    block. Raw outcome HDI columns and total-spend-by-channel are
    preserved as analyst detail below.
    """
    lines: list[str] = []
    lines.append("# Scenario comparison")
    lines.append("")
    lines.append(f"- Run ID: `{run_id}`")
    lines.append(f"- Plans compared: {len(results)}")
    baseline_row = next((r for r in results if r.is_baseline), None)
    if baseline_row is not None:
        lines.append(f"- Baseline plan: `{baseline_row.plan_name}`")
    lines.append("")

    lines.append("## Decision ranking")
    lines.append("")
    lines.append(
        "| Rank | Plan | Expected outcome | Delta vs baseline | "
        "P(beats baseline) | P(material loss) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    for rank, result in enumerate(results, start=1):
        if result.is_baseline:
            plan_cell = f"`{result.plan_name}` (baseline)"
            delta_cell = "—"
            p_beats_cell = "—"
            p_loss_cell = "—"
        else:
            plan_cell = f"`{result.plan_name}`"
            delta_cell = f"{result.delta_vs_baseline_mean:+,.0f}"
            p_beats_cell = f"{result.probability_beats_baseline:.0%}"
            p_loss_cell = f"{result.probability_material_loss:.0%}"
        lines.append(
            f"| {rank} | {plan_cell} | "
            f"{result.expected_outcome_mean:,.0f} | "
            f"{delta_cell} | {p_beats_cell} | {p_loss_cell} |"
        )
    lines.append("")

    lines.append("## How to read each scenario")
    lines.append("")
    for result in results:
        lines.append(f"- **`{result.plan_name}`** — {result.interpretation}")
    lines.append("")

    lines.append("## Outcome and delta detail")
    lines.append("")
    lines.append("| Plan | 95% HDI low | 95% HDI high | Delta HDI low | Delta HDI high |")
    lines.append("|---|---:|---:|---:|---:|")
    for result in results:
        if result.is_baseline:
            delta_low_cell = "—"
            delta_high_cell = "—"
        else:
            delta_low_cell = f"{result.delta_vs_baseline_hdi_low:+,.0f}"
            delta_high_cell = f"{result.delta_vs_baseline_hdi_high:+,.0f}"
        lines.append(
            f"| `{result.plan_name}` | "
            f"{result.expected_outcome_hdi_low:,.0f} | "
            f"{result.expected_outcome_hdi_high:,.0f} | "
            f"{delta_low_cell} | {delta_high_cell} |"
        )
    lines.append("")

    lines.append("## Total spend by channel")
    lines.append("")
    if results:
        all_channels = sorted({c for r in results for c in r.total_spend_by_channel})
        header = "| Plan | " + " | ".join(f"`{c}`" for c in all_channels) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (len(all_channels) + 1))
        for result in results:
            row = [f"`{result.plan_name}`"]
            for channel in all_channels:
                row.append(f"{result.total_spend_by_channel.get(channel, 0.0):,.0f}")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    flagged = [r for r in results if r.extrapolation_flags or r.spend_invariant_channels]
    if flagged:
        lines.append("## Caveats")
        lines.append("")
        for result in flagged:
            if result.spend_invariant_channels:
                lines.append(
                    f"- **`{result.plan_name}`** — saturation not estimable "
                    f"for `{', '.join(result.spend_invariant_channels)}`. "
                    "These channels are excluded from reallocation guidance "
                    "(FR-3.2)."
                )
            if result.extrapolation_flags:
                lines.append(
                    f"- **`{result.plan_name}`** — "
                    f"{len(result.extrapolation_flags)} plan cell(s) fall "
                    "outside the observed historical range:"
                )
                for flag in result.extrapolation_flags:
                    lines.append(
                        f"    - {flag.period} · `{flag.channel}`: "
                        f"planned {flag.planned_spend:,.0f} "
                        f"({flag.direction.replace('_', ' ')}; "
                        f"observed {flag.observed_spend_min:,.0f}–"
                        f"{flag.observed_spend_max:,.0f})"
                    )
        lines.append("")
    return "\n".join(lines) + "\n"


_BLOCKED_REASON_LABELS: dict[str, str] = {
    "locked": "locked by config",
    "excluded": "excluded by config",
    "spend_invariant": "spend-invariant; excluded from reallocation guidance (FR-3.2)",
    "zero_baseline": "zero baseline spend; percentage moves undefined from zero",
}


def _print_suggest_scenarios(result: Any, written: list[Path]) -> None:
    """Print a compact summary of generated candidate scenarios.

    Falls back to a clear "no candidates generated" message when the
    safety gate refused every attempt; the saved Markdown still records
    why so the user can audit.
    """
    typer.echo("")
    typer.echo("Candidate scenarios (bounded; not optimized)")
    typer.echo("")

    constraints = result.constraints
    typer.echo(
        f"  Constraints: budget_mode={constraints.budget_mode}, "
        f"top_n={constraints.top_n}, "
        f"max_channel_change={constraints.max_channel_change:.0%}, "
        f"max_total_moved_budget={constraints.max_total_moved_budget:.0%}"
    )
    if result.blocked_channels:
        joined = ", ".join(
            f"{channel} ({_BLOCKED_REASON_LABELS.get(reason, reason)})"
            for channel, reason in sorted(result.blocked_channels.items())
        )
        typer.echo(typer.style(f"  Blocked channels: {joined}", fg=typer.colors.YELLOW))

    if not result.candidates:
        typer.echo(
            typer.style(
                "  No candidate plans were produced. "
                "Either no eligible donor/recipient pair exists or every "
                "attempt failed the safety gate. See the saved report for details.",
                fg=typer.colors.YELLOW,
            )
        )
        return

    typer.echo("")
    typer.echo(
        f"  {'Rank':<5} {'Plan':<36} {'Expected outcome':>18} "
        f"{'Delta vs baseline':>16} {'P(beats)':>10} {'P(loss)':>9}"
    )
    for rank, ranked in enumerate(result.rankings, start=1):
        if ranked.is_baseline:
            delta_label = "—"
            p_beats_label = "—"
            p_loss_label = "—"
        else:
            delta_label = f"{ranked.delta_vs_baseline_mean:+,.0f}"
            p_beats_label = f"{ranked.probability_beats_baseline:.0%}"
            p_loss_label = f"{ranked.probability_material_loss:.0%}"
        marker = " (baseline)" if ranked.is_baseline else ""
        plan_label = (ranked.plan_name + marker)[:36]
        typer.echo(
            f"  {rank:<5} {plan_label:<36} "
            f"{ranked.expected_outcome_mean:>18,.0f} "
            f"{delta_label:>16} {p_beats_label:>10} {p_loss_label:>9}"
        )

    typer.echo("")
    for ranked in result.rankings:
        typer.echo(f"  {ranked.plan_name}: {ranked.interpretation}")

    if written:
        typer.echo("")
        typer.echo(f"  Wrote {len(written)} candidate CSV(s) to {written[0].parent}")


def _format_suggest_scenarios_markdown(
    result: Any,
    run_id: str,
    written: list[Path],
) -> str:
    """Saved Markdown report for ``suggest-scenarios``.

    Leads with "Constraints used" so the audit context is visible
    before any ranking, then per-candidate decision text, then the
    blocked-channel and rejection lists so users see *why* certain
    intuitive moves were not generated.
    """
    from wanamaker.forecast import format_constraints_markdown

    lines: list[str] = []
    lines.append("# Candidate scenarios")
    lines.append("")
    lines.append(
        "_The model ranks the candidate plans listed below; it does "
        "not perform constrained optimization. These are bounded "
        "candidate plans within the explicit constraints in the next "
        "section._"
    )
    lines.append("")
    lines.append(f"- Run ID: `{run_id}`")
    lines.append(f"- Baseline plan: `{result.baseline_label}`")
    lines.append(f"- Candidates produced: {len(result.candidates)}")
    lines.append("")
    lines.append(format_constraints_markdown(result.constraints))

    if result.blocked_channels:
        lines.append("## Channels excluded from reallocation")
        lines.append("")
        for channel, reason in sorted(result.blocked_channels.items()):
            label = _BLOCKED_REASON_LABELS.get(reason, reason)
            lines.append(f"- `{channel}` — {label}")
        lines.append("")

    if not result.candidates:
        lines.append("## No candidate plans produced")
        lines.append("")
        lines.append(
            "Either no eligible donor/recipient pair exists or every "
            "attempt failed the safety gate. The blocked-channel list "
            "above and the rejection trail below explain why."
        )
        lines.append("")
        if result.rejections:
            lines.append("### Rejected attempts")
            lines.append("")
            for rejection in result.rejections:
                lines.append(f"- `{rejection.candidate_label}` — {rejection.reason}")
            lines.append("")
        return "\n".join(lines) + "\n"

    lines.append("## Decision ranking")
    lines.append("")
    lines.append(
        "| Rank | Plan | Expected outcome | Delta vs baseline | "
        "P(beats baseline) | P(material loss) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    for rank, ranked in enumerate(result.rankings, start=1):
        if ranked.is_baseline:
            plan_cell = f"`{ranked.plan_name}` (baseline)"
            delta_cell = "—"
            p_beats_cell = "—"
            p_loss_cell = "—"
        else:
            plan_cell = f"`{ranked.plan_name}`"
            delta_cell = f"{ranked.delta_vs_baseline_mean:+,.0f}"
            p_beats_cell = f"{ranked.probability_beats_baseline:.0%}"
            p_loss_cell = f"{ranked.probability_material_loss:.0%}"
        lines.append(
            f"| {rank} | {plan_cell} | "
            f"{ranked.expected_outcome_mean:,.0f} | "
            f"{delta_cell} | {p_beats_cell} | {p_loss_cell} |"
        )
    lines.append("")

    lines.append("## How to read each candidate")
    lines.append("")
    for ranked in result.rankings:
        lines.append(f"- **`{ranked.plan_name}`** — {ranked.interpretation}")
    lines.append("")

    lines.append("## Generated reallocations")
    lines.append("")
    lines.append("| Candidate | Donor | Recipient | Moved amount | Moved share |")
    lines.append("|---|---|---|---:|---:|")
    for candidate in result.candidates:
        lines.append(
            f"| `{candidate.label}` | `{candidate.donor_channel}` | "
            f"`{candidate.recipient_channel}` | "
            f"{candidate.moved_amount:,.0f} | "
            f"{candidate.moved_share:.1%} |"
        )
    lines.append("")

    if written:
        lines.append("## Candidate CSVs")
        lines.append("")
        for path in written:
            lines.append(f"- `{path.name}`")
        lines.append(
            "\n_These CSVs are ready to pass into `wanamaker compare-scenarios` "
            "if you want to drill into a specific subset._"
        )
        lines.append("")

    if result.rejections:
        lines.append("## Rejected attempts")
        lines.append("")
        lines.append(
            "Attempts that failed the fail-closed safety gate. Each "
            "rejection includes the constraint that the candidate violated."
        )
        lines.append("")
        for rejection in result.rejections:
            lines.append(f"- `{rejection.candidate_label}` — {rejection.reason}")
        lines.append("")

    return "\n".join(lines) + "\n"


def _print_ramp_recommendation(recommendation: Any) -> None:
    """Print the ramp recommendation as a compact human-readable table."""
    typer.echo("\nRisk-adjusted ramp recommendation")
    typer.echo(f"  Verdict: {recommendation.status}")
    typer.echo(f"  Recommended ramp: {recommendation.recommended_fraction:.0%}")
    typer.echo(f"  {recommendation.explanation}")
    if recommendation.blocking_reason:
        typer.echo(f"  Blocking reason: {recommendation.blocking_reason}")

    if not recommendation.candidates:
        return

    typer.echo("")
    typer.echo(
        f"  {'Ramp':<8} {'Pass':<6} {'Expected inc.':>14} "
        f"{'P(improve)':>12} {'P(loss)':>10} {'Failed gates':<28}"
    )
    for candidate in recommendation.candidates:
        failed = ", ".join(candidate.failed_gates) if candidate.failed_gates else "none"
        typer.echo(
            f"  {candidate.fraction:<8.0%} {str(candidate.passes):<6} "
            f"{candidate.expected_increment:>14,.0f} "
            f"{candidate.probability_positive:>12.0%} "
            f"{candidate.probability_material_loss:>10.0%} "
            f"{failed:<28}"
        )


def _ramp_advisor_handoff(
    recommendation: Any,
    summary: Any,
    *,
    spend_by_channel: dict[str, float] | None = None,
) -> str | None:
    """Return an Experiment Advisor handoff for evidence-bound ramp outcomes."""
    if recommendation.status != "test_first" or recommendation.blocking_reason:
        return None

    from wanamaker.advisor import flag_channels

    try:
        flags = flag_channels(summary, spend_by_channel=spend_by_channel)
    except NotImplementedError:
        flags = []

    if flags:
        channel = flags[0].channel
    else:
        contributions = list(getattr(summary, "channel_contributions", []) or [])
        if not contributions:
            return "A controlled test would most reduce the binding gate for this recommendation."
        channel = max(contributions, key=lambda c: c.mean_contribution).channel
    return f"A test on `{channel}` would most reduce the binding gate."


def _echo_second_fit(model_spec: Any) -> None:
    """Tell the user why a run with lift tests samples twice."""
    if getattr(model_spec, "lift_test_priors", None):
        typer.echo(
            "  Lift tests supplied: the model is fitted twice, with and without them, to check "
            "for conflicts. This takes about twice as long."
        )


def _load_lift_priors_if_any(cfg: Any) -> Any:
    """Return lift-test priors keyed by channel if the config supplies them.

    Used by the report command so the Trust Card's lift-test-consistency
    dimension can be evaluated when calibration data is part of the run.
    Returns ``None`` when no lift-test CSV is configured, which omits the
    dimension cleanly.
    """
    from wanamaker.model.builder import build_model_spec

    calibration = getattr(cfg, "calibration", None)
    lift_tests = getattr(calibration, "lift_tests", None)
    legacy_path = getattr(cfg.data, "lift_test_csv", None)
    if lift_tests is None and legacy_path is None:
        return None
    spec = build_model_spec(cfg)
    return spec.lift_test_priors or None


def _safe_advisor_recommendations(
    summary: Any,
    *,
    spend_by_channel: dict[str, float] | None = None,
) -> list[str]:
    """Experiment Advisor bullets for the executive summary.

    Each ``ChannelFlag.rationale`` is already a complete sentence
    (per FR-5.5), so the report bullets are the rationales verbatim —
    no extra prefix here.

    ``NotImplementedError`` is caught in case a future engine swap or
    advisor refactor reverts to a stub; in that case the executive
    summary falls back to its own "consider an experiment for weak
    channel X" template logic.
    """
    from wanamaker.advisor import flag_channels

    try:
        flags = flag_channels(summary, spend_by_channel=spend_by_channel)
    except NotImplementedError:
        return []
    return [flag.rationale for flag in flags]


def _spend_by_channel_from_training_data(cfg: Any) -> dict[str, float] | None:
    """Total spend per channel over the training window, or ``None``.

    Used by the report command so the Experiment Advisor's rationale
    can quote actual dollar spend rather than a modelled-contribution
    proxy. Returns ``None`` when the config does not list spend
    columns; the advisor handles that fallback cleanly.
    """
    spend_by_channel, _, _ = _training_data_diagnostics(cfg, summary=None)
    return spend_by_channel


def _training_data_diagnostics(
    cfg: Any,
    summary: Any | None,
) -> tuple[dict[str, float] | None, dict[str, float] | None, list[float] | None]:
    """Compute spend totals, spend CVs, and aligned holdout actuals from training CSV.

    Returns ``(spend_by_channel, spend_cv_by_channel, holdout_actuals)``. Any
    entry falls back to ``None`` when the required columns or periods are not
    available so synthetic/stubbed test fixtures stay resilient.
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


def _manifest_skip_validation(paths: Any) -> bool:
    """Return ``True`` if ``manifest.json`` records ``skip_validation: true``."""
    from wanamaker.artifacts import load_manifest

    if not paths.manifest.exists():
        return False
    try:
        manifest = load_manifest(paths.manifest.read_text())
    except ValueError:
        return False
    return bool(manifest.get("skip_validation", False))


def _build_run_trust_card(
    paths: Any,
    summary: Any,
    cfg: Any,
    *,
    refresh_diff: Any | None = None,
) -> tuple[Any, dict[str, float] | None]:
    """Build a run's Trust Card with full available diagnostics from artifacts.

    The holdout accuracy, spend variability and lift-test checks are rebuilt
    from the run's input files, so both are verified against the hashes
    recorded at fit time first. Without that, editing a CSV would change an
    old run's Trust Card without a refit.
    """
    from wanamaker.trust_card.compute import build_trust_card

    run_id = paths.root.name
    _require_unchanged_input_data(paths, cfg.data.csv_path, run_id)
    _require_unchanged_lift_tests(paths, cfg, run_id)
    lift_test_priors = _load_lift_priors_if_any(cfg)
    spend_by_channel, spend_cv_by_channel, holdout_actuals = _training_data_diagnostics(
        cfg, summary
    )
    validation_skipped = _manifest_skip_validation(paths)
    card = build_trust_card(
        summary,
        holdout_actuals=holdout_actuals,
        refresh_diff=refresh_diff,
        spend_cv_by_channel=spend_cv_by_channel,
        lift_test_priors=lift_test_priors,
        spend_by_channel=spend_by_channel,
        validation_skipped=validation_skipped,
    )
    return card, spend_by_channel


if __name__ == "__main__":  # pragma: no cover
    app()
