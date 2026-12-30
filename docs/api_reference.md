# API Reference

This page documents the public command-line, YAML, and Python API surface.

On GitHub, use this page for commands and YAML settings. The documentation
site also renders the Python API from the package docstrings.

## CLI Reference

All commands run locally. The core commands do not make network calls.

### `wanamaker diagnose`

Run the pre-flight data readiness diagnostic.

```bash
wanamaker diagnose benchmark_data/public_example.csv --config benchmark_data/public_example.yaml
```

| Argument or option | Type | Default | Description |
|---|---|---|---|
| `data` | path | required | CSV file to inspect. |
| `--config`, `-c` | path | none | Optional YAML config. When supplied, spend and control column checks run. |
| `--date-column`, `-d` | string | inferred | Date column name when no config is supplied. |
| `--target-column`, `-t` | string | inferred | Numeric target column name when no config is supplied. |

Exit code is non-zero when the readiness level is `diagnostic_only` or
`not_recommended`.

`diagnostic_only` is reserved. No check produces it today: a blocker gives
`not_recommended`, a warning gives `usable_with_warnings`, and anything else
gives `ready`. `fit` and `refresh` block only on `not_recommended`.

### `wanamaker fit`

Fit the Bayesian model and write a versioned run directory.

```bash
wanamaker fit --config benchmark_data/public_example.yaml
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--config`, `-c` | path | required | YAML config file. |
| `--skip-validation` | flag | false | Hidden expert flag. Bypasses readiness checks and records the skip in artifacts. |

The command prints a run ID. Use that run ID with `report`, `forecast`, and
`compare-scenarios`.

If the fit succeeds but its posterior can't be saved, the command exits 1 and
records the run as `partial` in `status.json`: its summary and reports can be
read, but it can't forecast. An interrupted or failed fit is recorded as
`failed`. A run whose process was killed stays `running`. `refresh` behaves the
same way, and picks its previous run only from runs that finished.

### `wanamaker report`

Render the Markdown executive summary and Model Trust Card for a completed run.

```bash
wanamaker report --run-id <run_id>
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--run-id` | string | required | Existing run ID under the artifact directory. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--output` | path | `<run_dir>/report.md` | Markdown report path. |

### `wanamaker showcase`

Render a single self-contained HTML showcase suitable for forwarding to
stakeholders. Bundles channel charts, response curves, ROI, the contribution
waterfall, the Trust Card, and an optional side-by-side scenario comparison.

```bash
wanamaker showcase --run-id <run_id>
wanamaker showcase --run-id <run_id> --scenario base.csv --scenario alt.csv
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--run-id` | string | required | Existing run ID under the artifact directory. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--output` | path | `<run_dir>/showcase.html` | Output HTML path. |
| `--title` | string | `"Wanamaker MMM — <run_id short>"` | Override the showcase title. |
| `--scenario` | path, repeatable | none | Plan CSV to forecast and overlay. Pass multiple times for side-by-side comparison; the first plan is the baseline for the delta column. |
| `--open` | flag | false | Open the rendered showcase in the default browser. |

### `wanamaker trust-card`

Render the executive-facing Trust Card one-pager. Single self-contained HTML
file designed for forwarding to non-technical readers and printing to one
physical page.

```bash
wanamaker trust-card --run-id <run_id>
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--run-id` | string | required | Existing run ID under the artifact directory. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--output` | path | `<run_dir>/trust_card.html` | Output HTML path. |
| `--title` | string | `"Wanamaker MMM — <run_id short>"` | Override the title. |
| `--open` | flag | false | Open the rendered one-pager in the default browser. |

### `wanamaker export`

Export a run's structured tables to an analyst-friendly Excel workbook.
Sheets: Summary, Channels, Trust Card, Parameters, optional Refresh diff,
optional Scenarios. Numbers are stored as numbers (not formatted strings) so
formulas and pivots work directly.

```bash
wanamaker export --run-id <run_id> --format excel
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--run-id` | string | required | Existing run ID under the artifact directory. |
| `--format` | string | `excel` | Export format. Currently only `excel` (.xlsx) is implemented. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--output` | path | `<run_dir>/summary.xlsx` | Output workbook path. |
| `--scenario` | path, repeatable | none | Plan CSV to forecast and include as a row in the Scenarios sheet. |

### `wanamaker run`

Run `diagnose`, `fit` and `report` end to end on an example dataset bundled
with the package, so a fresh install can produce an executive summary without
any data of your own. Uses the quick runtime mode.

```bash
wanamaker run --example public_benchmark
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--example` | string | required | Bundled example to run. Currently only `public_benchmark`. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |

### `wanamaker forecast`

Forecast the target metric under one future spend plan.

```bash
wanamaker forecast --run-id <run_id> --plan path/to/plan.csv
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--run-id` | string | required | Existing fitted run ID. |
| `--plan` | path | required | CSV future spend plan. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--seed` | integer | run seed | Override posterior-predictive sampling seed. |
| `--output` | path | `<run_dir>/forecast_<plan>.md` | Markdown forecast report path. |
| `--target` | float | none | A total outcome over the plan's periods. Reports the share of the model's simulations in which the plan reaches it. |

### `wanamaker compare-scenarios`

Rank one or more future spend plans with uncertainty.

```bash
wanamaker compare-scenarios --run-id <run_id> --plans path/to/base.csv --plans path/to/test.csv
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--run-id` | string | required | Existing fitted run ID. |
| `--plans` | path, repeatable | required | Future spend plan CSV. Repeat once per scenario. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--seed` | integer | run seed | Override posterior-predictive sampling seed. |
| `--output` | path | `<run_dir>/scenario_comparison.md` | Markdown scenario report path. |
| `--target` | float | none | A total outcome over the plans' periods. Reports the probability that each plan reaches it. |

The ranking compares modelled outcome only. When a plan's total spend differs
from the baseline's (the first plan) by more than 0.1%, the report's Caveats
section and the terminal output say so: a plan that spends more and brings in
more has not been shown to cover the extra spend. There is no profitability
model.

### `wanamaker compare-calibration`

Compare a run fitted without lift tests against a run fitted with them, on the
same data. Reports which channels' ROI moved after calibration and whether the
experiment or the history dominates each estimate. The two runs must share the
same training data and channels, and exactly one must have lift-test priors.

```bash
wanamaker compare-calibration --uncalibrated-run <run_id> --calibrated-run <run_id>
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--uncalibrated-run` | string | required | Run ID of the fit without lift tests. |
| `--calibrated-run` | string | required | Run ID of the fit with lift tests. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--output` | path | `<calibrated_run_dir>/calibration_comparison.md` | Markdown report path. |

### `wanamaker suggest-scenarios`

Generate up to `top_n` bounded candidate budget plans from a baseline plan and rank them with uncertainty. The model evaluates the candidates it generated; it does not perform constrained optimization. Every candidate is gated through the explicit `scenario_generation` constraint contract before being forecast, and the surviving plans are ranked against the supplied baseline.

Candidate CSVs are written to `<run_dir>/candidates/` and can be passed directly into `compare-scenarios` for further drill-down. The Markdown summary at `<run_dir>/scenario_suggestions.md` always includes a "Constraints used" section so the audit context is visible alongside the ranking.

```bash
wanamaker suggest-scenarios --run-id <run_id> --baseline path/to/base.csv
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--run-id` | string | required | Existing fitted run ID. |
| `--baseline` | path | required | Baseline future spend plan CSV. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--top-n` | integer | config value | Override `scenario_generation.top_n`. |
| `--max-channel-change` | float | config value | Override `scenario_generation.max_channel_change`. |
| `--budget-mode` | `hold_total`, `allow_increase`, `allow_decrease`, `allow_change` | config value | Override `scenario_generation.budget_mode`. |
| `--output-dir` | path | `<run_dir>/candidates/` | Directory for candidate CSVs. |
| `--seed` | integer | run seed | Override posterior-predictive sampling seed. |

Each candidate moves money from one channel to another by scaling each channel's per-period spend, so it keeps the baseline's overall total and each channel's timing, but not each period's total: weekly totals can change. `top_n` limits the candidate set *before* ranking. Moves are tried in a fixed order (lowest-ROI channel to highest-ROI channel, largest move first) and the first `top_n` that pass every constraint are kept, so a caller who filters the candidates afterwards, for example on weekly totals, can be left with none. There is no weekly-total constraint today.

The command exits non-zero when no candidate plans could be produced — for example when every channel is locked, excluded, spend-invariant, or has a zero baseline. The saved Markdown still records why so the failure is auditable.

### `wanamaker suggest-plan`

Suggest a plan for a budget, or the lowest-spend plans for a target outcome.

```bash
# The split of the baseline's budget that the model scores highest
wanamaker suggest-plan --run-id <run_id> --baseline path/to/base.csv

# The same for a different budget
wanamaker suggest-plan --run-id <run_id> --baseline path/to/base.csv --budget 1200000

# The lowest spend that reaches a target at 50%, 80% and 90% probability
wanamaker suggest-plan --run-id <run_id> --baseline path/to/base.csv --target 5000000
```

The baseline plan sets the periods and each channel's timing; suggested plans change only each channel's level. Plans stay inside the per-channel limits in `scenario_generation`: `max_channel_change` (15% by default), locked and excluded channels, `min_spend`, `max_spend` and `require_historical_support`. Spend-invariant channels and channels with no baseline spend are held at the baseline, and no channel is taken above twice its baseline spend. `budget_mode`, `top_n` and `max_total_moved_budget` apply to `suggest-scenarios` only.

The result is the plan the fitted model scores highest within those limits. The model is an estimate, so each plan comes with its 95% credible interval, its change against the baseline, and the probability that it beats the baseline. With `--target`, it also shows the probability of reaching the target: 80% means four of the model's simulations in five reach the full target, not that the plan reaches 80% of it.

With the default 15% limit, a budget or target far from the baseline can't be met; the command says what total spend the limits allow. Raise `--max-channel-change` to look further, knowing that plans further from the baseline lean more on the model's response curves.

Like `suggest-scenarios`, a suggested plan keeps each channel's timing and changes its level, so the total in a given period can differ from the baseline's even when the overall budget is the same. With `--budget` or `--target`, suggested plans usually spend a different total from the baseline; their change against the baseline compares modelled outcome only, and the report says so.

Suggested plan CSVs are written to `<run_dir>/suggested_plans/` and can be passed to `forecast` or `compare-scenarios`, which report the same numbers for them. The report is saved to `<run_dir>/plan_suggestion.md`.

| Option | Type | Default | Description |
|---|---|---|---|
| `--run-id` | string | required | Existing fitted run ID. |
| `--baseline` | path | required | Baseline future spend plan CSV. |
| `--budget` | float | baseline total | Total spend over the plan's periods. |
| `--target` | float | none | Total outcome over the plan's periods to reach. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--max-channel-change` | float | config value | Override `scenario_generation.max_channel_change`. |
| `--output-dir` | path | `<run_dir>/suggested_plans/` | Directory for suggested plan CSVs. |
| `--seed` | integer | run seed | Override posterior-predictive sampling seed. |

The command exits non-zero when the budget is outside what the limits allow, or when no plan within the limits reaches the target at any of the three probabilities.

### `wanamaker recommend-ramp`

Recommend a risk-adjusted staged move from a baseline plan toward a target plan.

```bash
wanamaker recommend-ramp --run-id <run_id> --baseline path/to/base.csv --target path/to/alt.csv
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--run-id` | string | required | Existing fitted run ID. |
| `--baseline` | path | required | Current or status-quo future spend plan CSV. |
| `--target` | path | required | Candidate future spend plan CSV. |
| `--artifact-dir` | path | `.wanamaker` | Root artifact directory. |
| `--seed` | integer | run seed | Override posterior-predictive sampling seed. |
| `--output` | path | `<run_dir>/ramp_<baseline>_to_<target>.md` | Markdown ramp report path. |

The verdict concerns modelled outcome. When the target plan spends a different
total from the baseline (by more than 0.1%), the report and terminal output
say so: moving toward a bigger budget has not been shown to pay for the extra
spend.

### `wanamaker refresh`

Re-run the model with posterior anchoring against the previous compatible run.

```bash
wanamaker refresh --config benchmark_data/public_example.yaml --anchor-strength light
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--config`, `-c` | path | required | YAML config file. |
| `--anchor-strength` | `none`, `light`, `medium`, `heavy`, or float | config value | Override refresh anchoring strength for this run. |
| `--previous-run-id` | string | auto (latest matching CSV) | Explicit prior run ID to anchor and diff against when the refreshed CSV has a new path. |
| `--skip-validation` | flag | false | Hidden expert flag. Bypasses readiness checks and records the skip in artifacts. |

## YAML Config Reference

The YAML config is validated by `wanamaker.config.WanamakerConfig`.
Unknown fields are rejected.

### Top Level

| Field | Type | Default | Description |
|---|---|---|---|
| `data` | `DataConfig` | required | Input CSV and column mapping. |
| `channels` | list of `ChannelConfig` | `[]` | Per-channel category and adstock settings. |
| `seasonality` | `SeasonalityConfig` | `{fourier_order: 2, trend: true}` | Yearly cycle and trend in the baseline. |
| `refresh` | `RefreshConfig` | `{anchor_strength: medium}` | Refresh accountability settings. |
| `run` | `RunConfig` | `{seed: 0, runtime_mode: standard, artifact_dir: .wanamaker}` | Reproducibility and artifact settings. |
| `calibration` | `CalibrationConfig` | `null` | External evidence and priors. |
| `scenario_generation` | `ScenarioGenerationConfig` | `null` | Auditable constraints for generated candidate scenarios (`suggest-scenarios`, `suggest-plan`). |
| `holdout` | `HoldoutConfig` | `null` | Weeks kept out of the fit and used to score its accuracy. |

### `data`

| Field | Type | Default | Description |
|---|---|---|---|
| `csv_path` | path | required | Weekly aggregate input CSV. |
| `date_column` | string | required | Date column in the CSV. |
| `target_column` | string | required | Target metric column, such as revenue or conversions. |
| `target_type` | `revenue` or `other` | `revenue` | `revenue` means money in the same currency and units as spend (not thousands against dollars). The model then starts from the assumption that each channel roughly breaks even, and returns far above about 2.5 per unit spent are very unlikely under that starting point. Use `other` for conversions, units, leads, or any target not in spend's currency; channel effects are then scaled to the target's own variation. `diagnose` warns when a `revenue` target totals more than 100 times media spend, which usually means this setting is wrong. |
| `spend_columns` | list of strings | `[]` | Paid media spend columns. |
| `control_columns` | list of strings | `[]` | Non-media controls such as price, promotions, holidays, or macro indicators. |
| `lift_test_csv` | path or null | `null` | **Deprecated.** Optional lift-test calibration CSV. Use `calibration.lift_tests.path` instead. |

For `calibration.lift_tests.path` (or legacy `lift_test_csv`), Wanamaker supports three CSV schemas (all require `channel`, `test_start`, and `test_end` columns):
- **ROI Schema (Canonical):** Explicit ROI fields using `roi_estimate`, `roi_ci_lower`, and `roi_ci_upper`.
- **Outcome Schema:** `incremental_outcome`, `incremental_spend`, `ci_lower_outcome`, and `ci_upper_outcome`. Wanamaker calculates ROI internally as outcome / spend.
- **Legacy Schema:** Legacy lift fields `lift_estimate`, `ci_lower`, and `ci_upper`. Supported with a deprecation warning.

**Test dates matter.** Each row is compared with the return the model gives to the spend in the weeks the test ran (the rows whose periods overlap `[test_start, test_end]`), counted within those weeks: the modeled contribution there, minus what it would have been without that spend, divided by that spend. Carryover from spend before the test is left out, because the test didn't cause it. Each row's date is read as the first day of its period.

**Align test dates with your rows where you can.** A test window includes every row it overlaps, in full. With weekly rows dated Mondays, a 14-day test from Wednesday 3 January to Tuesday 16 January covers three weeks of spend (the weeks of 1, 8 and 15 January), 21 days in all, and the model's return is computed over all of it. When a test's dates and the row boundaries differ by more than two days at either end, `fit` warns and names the rows used. If you can, enter dates that match the rows, or read the warning as a sign that the comparison covers more spend than the test did.

**Enter the return measured between `test_start` and `test_end`.** If your readout also counts sales after the test ended (a cooldown or post-test period), don't use that number: compared with the in-test effect it is too high, and it would push the channel's ROI up. For a channel with long carryover, the in-test return is normally well below the channel's full ROI; a 4-week test on a channel with a 6-week half-life sees only about a quarter of it. The model accounts for that, so don't scale the number up yourself.

This is an average return on the channel's spend during the test, not the marginal return of the test's extra spend. When the channel is saturating, the marginal return is lower. A test that doesn't overlap the input data, or that covers weeks with zero spend for its channel, stops the fit with an error; a test that only partly overlaps is used over the overlap, with a warning. The Trust Card's lift-test check makes the same comparison.

**Multiple tests per channel.** A channel may appear on more than one row. Each row becomes its own calibration term over its own weeks. When rows share the same weeks, that is equivalent to precision-weighted (inverse-variance) pooling, which is also the summary Wanamaker reports for the channel:

- `precision_i = 1 / σ_i²` for each row's standard deviation `σ_i = (CI_upper − CI_lower) / (2 × 1.96)`.
- `μ_pooled = Σ(μ_i × precision_i) / Σ precision_i`
- `σ_pooled = √(1 / Σ precision_i)`

The pooled `σ` is always less than the smallest individual `σ`. The Trust Card calibration line ("Calibrated with N lift tests…") reports the total number of underlying rows, not the number of channels.

**Independence assumption.** The pooling formula assumes the rows are independent. When two rows for the same channel have overlapping `[test_start, test_end]` windows, Wanamaker emits a `UserWarning` because shared market/time/audience violates that assumption. Either combine the tests externally before supplying them, or widen one interval to absorb the correlation.

### `calibration`

| Field | Type | Default | Description |
|---|---|---|---|
| `lift_tests.path` | path | required if `lift_tests` set | CSV containing experiment/lift-test evidence. |
| `lift_tests.mode` | `roi_prior` | `roi_prior` | How to use the lift test data (currently only `roi_prior` is supported). |

### `scenario_generation`

This section defines constraints for future bounded candidate scenario generation. It does not
turn Wanamaker into an optimizer; it makes any mechanically generated candidates auditable.
Unknown fields are rejected and invalid constraints fail before candidates are generated.

```yaml
scenario_generation:
  budget_mode: hold_total
  top_n: 5
  max_channel_change: 0.15
  max_total_moved_budget: 0.20
  locked_channels:
    - brand_tv
  excluded_channels:
    - affiliate
  min_spend:
    paid_search: 5000
  max_spend:
    paid_search: 20000
  require_historical_support: true
```

| Field | Type | Default | Description |
|---|---|---|---|
| `budget_mode` | `hold_total`, `allow_increase`, `allow_decrease`, or `allow_change` | `hold_total` | Total budget behavior relative to the baseline plan. |
| `top_n` | integer in `[1, 20]` | `5` | Maximum number of candidate scenarios to report. |
| `max_channel_change` | float in `[0, 1]` | `0.15` | Maximum relative spend change for any one channel. |
| `max_total_moved_budget` | float in `[0, 1]` | `0.20` | Maximum shifted budget as a share of baseline total spend. |
| `locked_channels` | list of channel names | `[]` | Channels that generated candidates must leave unchanged. |
| `excluded_channels` | list of channel names | `[]` | Channels excluded from generated reallocations. |
| `min_spend` | map of channel name to spend | `{}` | Per-channel lower bounds for generated candidates. Like `max_spend`, it only tightens the `max_channel_change` limit. |
| `max_spend` | map of channel name to spend | `{}` | Per-channel upper bounds for generated candidates. Bounds only tighten: a channel's spend also stays within `max_channel_change` of its baseline, so a `max_spend` above `baseline × (1 + max_channel_change)` has no effect. The plan-suggestion report lists the limits each channel actually got. |
| `require_historical_support` | boolean | `true` | Whether generated candidates must stay inside historically observed spend ranges. |

Resolved constraints are immutable and should be written into generated reports under
`## Constraints used` so CMO and Finance readers can see what shaped the candidates.

### `channels`

Each entry describes one spend column.

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | string | required | Spend column name. |
| `category` | string | required | Channel category used to look up default priors. |
| `adstock_family` | `geometric` or `weibull` | `geometric` | Carryover transform family for the channel. |

### `refresh`

| Field | Type | Default | Description |
|---|---|---|---|
| `anchor_strength` | `none`, `light`, `medium`, `heavy`, or float | `medium` | Posterior anchoring preset or numeric weight in `[0, 1]`. |

### `seasonality`

On by default. If sales and spend both follow the calendar and the model has no term for it, media
gets credit for the season.

| Field | Type | Default | Description |
|---|---|---|---|
| `fourier_order` | integer, 0 to 10 | `2` | Sine/cosine pairs for the yearly cycle. `0` turns it off. |
| `trend` | boolean | `true` | Linear trend in the baseline. |

Models built in Python with `ModelSpec` have neither unless you pass a `SeasonalitySpec`.

### `holdout`

Keeps the revenue in a window of weeks out of the fit, then compares the model's predictions for
those weeks with what actually happened. This is the Trust Card's holdout-accuracy check; without a
holdout it reports "not evaluated". Spend in the window still counts toward later weeks' carryover.

| Field | Type | Default | Description |
|---|---|---|---|
| `start_date` | date | required | First held-out period, inclusive. Must be a date in the data. |
| `end_date` | date | required | Last held-out period, inclusive. |

```yaml
holdout:
  start_date: 2024-10-07
  end_date: 2024-12-23
```

A recent window tests the model on the conditions it will be asked to forecast from. Every held-out
week is one fewer week to fit, so keep the training window long enough to pass the readiness check.

### `run`

| Field | Type | Default | Description |
|---|---|---|---|
| `seed` | integer | `0` | Top-level seed passed down explicitly for reproducibility. |
| `runtime_mode` | `quick`, `standard`, or `full` | `standard` | Bayesian sampler effort tier. Model structure is unchanged. |
| `artifact_dir` | path | `.wanamaker` | Local artifact root. |

### Minimal Example

```yaml
data:
  csv_path: benchmark_data/public_example.csv
  date_column: week
  target_column: revenue
  spend_columns:
    - paid_search
    - paid_social
  control_columns:
    - promo_flag

channels:
  - name: paid_search
    category: paid_search
  - name: paid_social
    category: paid_social
    adstock_family: weibull

refresh:
  anchor_strength: medium

run:
  seed: 20260430
  runtime_mode: standard
  artifact_dir: .wanamaker
```

## Python API Reference

### Package Metadata

::: wanamaker

### CLI Module

::: wanamaker.cli

### Saved Runs

`wanamaker.load_run` opens a fitted run from Python and returns a `SavedRun`
that forecasts budget plans, builds the run's Trust Card and recommends
ramps. It is the supported way for another tool to get predictions from a
fitted model. `wanamaker.read_run` returns a `RunRecord` with the run's
results without loading PyMC. `build_run_trust_card` is the one builder behind both the CLI's
Trust Card and `SavedRun.trust_card`.

::: wanamaker.saved_run

### Configuration

::: wanamaker.config

### Data

::: wanamaker.data.io

::: wanamaker.data.taxonomy

### Diagnostics

::: wanamaker.diagnose.readiness

::: wanamaker.diagnose.checks

### Transforms

::: wanamaker.transforms.adstock

::: wanamaker.transforms.saturation

### Model

::: wanamaker.model.spec

::: wanamaker.model.priors

::: wanamaker.model.marginal

::: wanamaker.model.builder

### Engine

::: wanamaker.engine.base

::: wanamaker.engine.summary

::: wanamaker.engine.pymc

### Artifacts

::: wanamaker.artifacts

### Refresh

::: wanamaker.refresh.anchor

::: wanamaker.refresh.classify

::: wanamaker.refresh.diff

### Forecast

::: wanamaker.forecast.posterior_predictive

::: wanamaker.forecast.ramp

::: wanamaker.forecast.scenarios

### Trust Card

::: wanamaker.trust_card.card

::: wanamaker.trust_card.compute

### Reports

::: wanamaker.reports.render

### Experiment Advisor

::: wanamaker.advisor.channel_flagging

### Benchmarks

::: wanamaker.benchmarks.loaders

### Reproducibility

::: wanamaker.seeding
