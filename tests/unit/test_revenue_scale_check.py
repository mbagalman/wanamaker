"""``revenue_scale``: a revenue target far larger than media spend is questioned (#116).

With ``target_type: revenue`` the coefficient prior centres every channel's
ROI on 1.0. On the PyMC-Marketing ROAS data (outcome about 300x spend) that
held true ROAS of 93 and 171 near 1; ``target_type: other`` recovered both.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from wanamaker.cli import _run_readiness_checks, app
from wanamaker.diagnose.checks import REVENUE_TO_SPEND_WARNING_RATIO, check_revenue_scale
from wanamaker.diagnose.readiness import CheckSeverity

runner = CliRunner()


def _frame(target_scale: float, periods: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2022-01-03", periods=periods, freq="W-MON")
    tv = [100.0 + (i % 7) * 10 for i in range(periods)]
    search = [50.0 + (i % 5) * 8 for i in range(periods)]
    revenue = [target_scale * (t + s) for t, s in zip(tv, search, strict=True)]
    return pd.DataFrame(
        {"week": dates.strftime("%Y-%m-%d"), "revenue": revenue, "tv": tv, "search": search}
    )


class TestCheck:
    def test_ordinary_revenue_is_quiet(self) -> None:
        assert check_revenue_scale(_frame(10.0), "revenue", ["tv", "search"]) == []

    def test_ratio_at_the_threshold_is_quiet(self) -> None:
        df = _frame(REVENUE_TO_SPEND_WARNING_RATIO)
        assert check_revenue_scale(df, "revenue", ["tv", "search"]) == []

    def test_large_ratio_warns_and_names_the_fix(self) -> None:
        (result,) = check_revenue_scale(_frame(300.0), "revenue", ["tv", "search"])
        assert result.severity == CheckSeverity.WARNING
        assert result.name == "revenue_scale"
        assert "300 times total media spend" in result.message
        assert "target_type: other" in result.message

    def test_rows_without_a_target_are_left_out(self) -> None:
        df = _frame(90.0)
        # Doubling spend on rows with no target must not lower the ratio.
        df.loc[:9, "revenue"] = float("nan")
        df.loc[:9, ["tv", "search"]] *= 1000
        assert check_revenue_scale(df, "revenue", ["tv", "search"]) == []

    def test_no_spend_or_no_target_is_quiet(self) -> None:
        df = _frame(300.0).assign(tv=0.0, search=0.0)
        assert check_revenue_scale(df, "revenue", ["tv", "search"]) == []

    def test_missing_column_raises(self) -> None:
        with pytest.raises(KeyError):
            check_revenue_scale(_frame(10.0), "revenue", ["radio"])

    def test_bad_threshold_raises(self) -> None:
        with pytest.raises(ValueError):
            check_revenue_scale(_frame(10.0), "revenue", ["tv"], max_ratio=0.0)


class TestWhenItRuns:
    def _names(self, target_type: str | None) -> list[str]:
        results = _run_readiness_checks(
            _frame(300.0),
            target_column="revenue",
            date_column="week",
            spend_columns=["tv", "search"],
            target_type=target_type,
        )
        return [r.name for r in results]

    def test_runs_for_a_revenue_target(self) -> None:
        assert "revenue_scale" in self._names("revenue")

    def test_skipped_for_other_targets(self) -> None:
        assert "revenue_scale" not in self._names("other")

    def test_skipped_without_a_config(self) -> None:
        assert "revenue_scale" not in self._names(None)


def _write(tmp_path: Path, target_type: str | None) -> tuple[Path, Path]:
    csv = tmp_path / "data.csv"
    _frame(300.0).to_csv(csv, index=False)
    config = tmp_path / "config.yaml"
    type_line = f"  target_type: {target_type}\n" if target_type else ""
    config.write_text(
        "data:\n"
        f"  csv_path: {csv.as_posix()}\n"
        "  date_column: week\n"
        "  target_column: revenue\n"
        f"{type_line}"
        "  spend_columns: [tv, search]\n"
        "channels:\n"
        "  - {name: tv, category: linear_tv}\n"
        "  - {name: search, category: paid_search}\n",
        encoding="utf-8",
    )
    return csv, config


@pytest.mark.parametrize(("target_type", "warns"), [(None, True), ("other", False)])
def test_diagnose_command(tmp_path: Path, target_type: str | None, warns: bool) -> None:
    csv, config = _write(tmp_path, target_type)
    result = runner.invoke(app, ["diagnose", str(csv), "--config", str(config)])
    assert result.exit_code == 0
    assert ("times total media spend" in result.output) is warns
