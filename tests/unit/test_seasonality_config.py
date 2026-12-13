"""The YAML config gives every model a yearly cycle and trend unless told not to (FR-3.1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from wanamaker.config import load_config
from wanamaker.model.builder import build_model_spec
from wanamaker.model.spec import SeasonalitySpec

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


def _seasonality(tmp_path: Path, extra: str = "") -> SeasonalitySpec | None:
    path = tmp_path / "config.yaml"
    path.write_text(_BASE + extra, encoding="utf-8")
    return build_model_spec(load_config(path)).seasonality


def test_yearly_cycle_and_trend_are_on_by_default(tmp_path: Path) -> None:
    assert _seasonality(tmp_path) == SeasonalitySpec(fourier_order=2, include_trend=True)


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ("{fourier_order: 4}", SeasonalitySpec(fourier_order=4, include_trend=True)),
        ("{trend: false}", SeasonalitySpec(fourier_order=2, include_trend=False)),
        ("{fourier_order: 0}", SeasonalitySpec(fourier_order=0, include_trend=True)),
        ("{fourier_order: 0, trend: false}", None),
    ],
)
def test_settings_reach_the_model(
    tmp_path: Path, settings: str, expected: SeasonalitySpec | None
) -> None:
    assert _seasonality(tmp_path, f"seasonality: {settings}") == expected


@pytest.mark.parametrize("settings", ["{fourier_order: -1}", "{fourier_order: 11}", "{order: 2}"])
def test_invalid_settings_are_rejected(tmp_path: Path, settings: str) -> None:
    with pytest.raises(ValidationError):
        _seasonality(tmp_path, f"seasonality: {settings}")
