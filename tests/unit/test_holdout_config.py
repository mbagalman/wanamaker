"""A holdout window set in YAML reaches the model and is checked before fitting (FR-5.4, #148)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import typer
from pydantic import ValidationError

from wanamaker.cli import _check_holdout_window
from wanamaker.config import WanamakerConfig, load_config
from wanamaker.model.builder import build_model_spec
from wanamaker.model.spec import HoldoutConfig

_BASE = """
data:
  csv_path: data.csv
  date_column: week
  target_column: revenue
  spend_columns: [search]
channels:
  - name: search
    category: paid_search
"""


def _config(tmp_path: Path, extra: str = "") -> WanamakerConfig:
    path = tmp_path / "config.yaml"
    path.write_text(_BASE + extra, encoding="utf-8")
    return load_config(path)


def _weeks(n: int = 6) -> pd.DataFrame:
    weeks = pd.date_range("2024-01-01", periods=n, freq="W-MON")
    return pd.DataFrame({"week": weeks.strftime("%Y-%m-%d"), "revenue": 1.0, "search": 1.0})


def test_no_holdout_by_default(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    assert cfg.holdout is None
    assert build_model_spec(cfg).holdout_config is None


def test_holdout_dates_reach_the_model_as_iso_strings(tmp_path: Path) -> None:
    # Unquoted YAML dates load as dates; quoted ones as strings. Both work.
    for start, end in (("2024-02-05", "2024-02-12"), ('"2024-02-05"', '"2024-02-12"')):
        spec = build_model_spec(
            _config(tmp_path, f"holdout:\n  start_date: {start}\n  end_date: {end}\n")
        )
        assert spec.holdout_config == HoldoutConfig(start_date="2024-02-05", end_date="2024-02-12")


@pytest.mark.parametrize(
    "holdout",
    [
        "{start_date: 2024-02-12, end_date: 2024-02-05}",
        "{start_date: 2024-02-05}",
        "{start_date: 2024-02-05, end_date: 2024-02-12, weeks: 2}",
        "{start_date: not-a-date, end_date: 2024-02-12}",
    ],
)
def test_invalid_holdout_is_rejected(tmp_path: Path, holdout: str) -> None:
    with pytest.raises(ValidationError):
        _config(tmp_path, f"holdout: {holdout}\n")


def test_window_inside_the_data_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _config(tmp_path, "holdout: {start_date: 2024-01-29, end_date: 2024-02-05}\n")
    _check_holdout_window(_weeks(), cfg)
    assert "Holdout: 2 period(s)" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("window", "message"),
    [
        ("{start_date: 2025-01-01, end_date: 2025-02-01}", "contains none of the dates"),
        ("{start_date: 2023-01-01, end_date: 2025-01-01}", "covers every row"),
    ],
)
def test_window_that_leaves_nothing_to_hold_out_or_fit_stops_early(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], window: str, message: str
) -> None:
    cfg = _config(tmp_path, f"holdout: {window}\n")
    with pytest.raises(typer.Exit):
        _check_holdout_window(_weeks(), cfg)
    assert message in capsys.readouterr().err


def test_check_does_nothing_without_a_holdout(tmp_path: Path) -> None:
    _check_holdout_window(_weeks(), _config(tmp_path))
