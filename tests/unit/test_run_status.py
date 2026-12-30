"""Tests for run status, safe saving and ``read_run``.

The engine is stubbed, so nothing here samples or compiles.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.unit.test_cli_forecast import _write_run
from tests.unit.test_cli_refresh import (
    _previous_summary,
    _seed_prior_run,
    _write_config,
    _write_data_csv,
)
from wanamaker import SavedRunError, load_run, read_run
from wanamaker.artifacts import (
    RunState,
    create_run_dir,
    read_run_status,
    run_paths,
    write_run_status,
)
from wanamaker.cli import app
from wanamaker.engine.base import FitResult, IncompleteSamplingError, Posterior
from wanamaker.engine.pymc import PyMCRawPosterior, _require_all_draws

runner = CliRunner()
RUN_ID = "00000000_20260101T000000Z"


class _Idata:
    """Stands in for ArviZ ``InferenceData``; can fail partway through a write."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def to_netcdf(self, path: str) -> None:
        Path(path).write_bytes(b"draws")
        if self.error is not None:
            raise self.error


def _stub_fit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fit_error: BaseException | None = None,
    save_error: Exception | None = None,
) -> None:
    def _fit(self: Any, **_: Any) -> FitResult:
        if fit_error is not None:
            raise fit_error
        raw = PyMCRawPosterior(
            idata=_Idata(save_error),
            model=None,
            model_spec=None,
            date_column="week",
            target_column="revenue",
        )
        return FitResult(posterior=Posterior(raw=raw), summary=_previous_summary(), diagnostics={})

    monkeypatch.setattr("wanamaker.engine.pymc.PyMCEngine.fit", _fit)


def _project(tmp_path: Path) -> tuple[Path, Path, Path]:
    artifact_dir = tmp_path / ".wanamaker"
    csv = _write_data_csv(tmp_path)
    return artifact_dir, csv, _write_config(tmp_path, csv_path=csv, artifact_dir=artifact_dir)


def _only_run(artifact_dir: Path, *, besides: str | None = None) -> Path:
    (run_dir,) = [d for d in (artifact_dir / "runs").iterdir() if d.name != besides]
    return run_dir


# ---------------------------------------------------------------------------
# fit and refresh
# ---------------------------------------------------------------------------


def test_fit_ends_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_fit(monkeypatch)
    artifact_dir, _, config = _project(tmp_path)

    result = runner.invoke(app, ["fit", "--config", str(config)])

    assert result.exit_code == 0, result.output
    run_dir = _only_run(artifact_dir)
    assert (run_dir / "posterior.nc").read_bytes() == b"draws"
    assert not list(run_dir.glob("*.tmp"))
    assert read_run(run_dir.name, artifact_dir).state is RunState.COMPLETE


def test_status_is_running_while_the_model_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_dir, _, config = _project(tmp_path)
    seen: list[Any] = []

    def _fit(self: Any, **_: Any) -> FitResult:
        seen.append(read_run_status(run_paths(artifact_dir, _only_run(artifact_dir).name)))
        raise RuntimeError("stop here")

    monkeypatch.setattr("wanamaker.engine.pymc.PyMCEngine.fit", _fit)
    runner.invoke(app, ["fit", "--config", str(config)])

    assert [s.state for s in seen] == [RunState.RUNNING]


@pytest.mark.parametrize("command", ["fit", "refresh"])
def test_failed_posterior_save_is_partial_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    _stub_fit(monkeypatch, save_error=OSError("disk full"))
    artifact_dir, csv, config = _project(tmp_path)
    if command == "refresh":
        _seed_prior_run(artifact_dir, run_id=RUN_ID, csv_path=csv, summary=_previous_summary())

    result = runner.invoke(app, [command, "--config", str(config)])

    assert result.exit_code == 1
    assert "disk full" in result.output
    assert "Done." not in result.output
    run_dir = _only_run(artifact_dir, besides=RUN_ID)
    assert not (run_dir / "posterior.nc").exists()
    assert not list(run_dir.glob("*.tmp"))
    record = read_run(run_dir.name, artifact_dir)
    assert record.state is RunState.PARTIAL
    assert record.summary == _previous_summary()
    with pytest.raises(SavedRunError, match="can't forecast"):
        load_run(run_dir.name, artifact_dir)


@pytest.mark.parametrize(
    "error",
    [RuntimeError("bad geometry"), KeyboardInterrupt(), IncompleteSamplingError("stopped early")],
)
def test_stopped_fit_is_failed_and_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    _stub_fit(monkeypatch, fit_error=error)
    artifact_dir, _, config = _project(tmp_path)

    result = runner.invoke(app, ["fit", "--config", str(config)])

    assert result.exit_code != 0
    run_id = _only_run(artifact_dir).name
    status = read_run_status(run_paths(artifact_dir, run_id))
    assert status is not None and status.state is RunState.FAILED
    assert type(error).__name__ in (status.message or "")
    with pytest.raises(SavedRunError, match="'failed'"):
        read_run(run_id, artifact_dir)


@pytest.mark.parametrize("state", [RunState.RUNNING, RunState.FAILED, RunState.PARTIAL])
def test_refresh_does_not_pick_an_unfinished_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: RunState
) -> None:
    _stub_fit(monkeypatch)
    artifact_dir, csv, config = _project(tmp_path)
    newer = "11111111_20260201T000000Z"
    for run_id in (RUN_ID, newer):
        _seed_prior_run(artifact_dir, run_id=run_id, csv_path=csv, summary=_previous_summary())
    write_run_status(run_paths(artifact_dir, newer), state)

    result = runner.invoke(app, ["refresh", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert f"Previous run: {RUN_ID}" in result.output

    # A partial run has a usable summary, so it can still be asked for by name.
    named = runner.invoke(app, ["refresh", "--config", str(config), "--previous-run-id", newer])
    assert (f"Previous run: {newer}" in named.output) is (state is RunState.PARTIAL)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def test_a_run_directory_is_never_reused(tmp_path: Path) -> None:
    create_run_dir(tmp_path, "run")
    with pytest.raises(FileExistsError):
        create_run_dir(tmp_path, "run")


@pytest.mark.parametrize(("draws", "chains"), [(120, 2), (250, 1)])
def test_missing_draws_are_an_error(draws: int, chains: int) -> None:
    def idata(d: int, c: int) -> Any:
        return SimpleNamespace(posterior=SimpleNamespace(sizes={"draw": d, "chain": c}))

    _require_all_draws(idata(250, 2), draws=250, chains=2)
    with pytest.raises(IncompleteSamplingError, match="expected 2 of 250"):
        _require_all_draws(idata(draws, chains), draws=250, chains=2)


# ---------------------------------------------------------------------------
# read_run
# ---------------------------------------------------------------------------


def test_unknown_run_creates_nothing(tmp_path: Path) -> None:
    for reader in (read_run, load_run):
        with pytest.raises(SavedRunError, match="not found in"):
            reader("nope", tmp_path / ".wanamaker")
    assert not (tmp_path / ".wanamaker").exists()


def test_run_without_a_status_file_is_judged_on_its_files(tmp_path: Path) -> None:
    csv = _write_data_csv(tmp_path)
    artifact_dir = tmp_path / ".wanamaker"
    run_dir = _write_run(tmp_path, csv_path=csv, artifact_dir=artifact_dir)
    assert read_run(RUN_ID, artifact_dir).state is RunState.COMPLETE

    (run_dir / "posterior.nc").unlink()
    assert read_run(RUN_ID, artifact_dir).state is RunState.PARTIAL


def test_moved_csv_and_missing_csv(tmp_path: Path) -> None:
    csv = _write_data_csv(tmp_path)
    artifact_dir = tmp_path / ".wanamaker"
    _write_run(tmp_path, csv_path=csv, artifact_dir=artifact_dir)
    expected = read_run(RUN_ID, artifact_dir).trust_card()
    moved = csv.rename(tmp_path / "moved.csv")

    record = read_run(RUN_ID, artifact_dir)  # readable without the CSV
    with pytest.raises(SavedRunError, match="missing"):
        record.trust_card()
    assert read_run(RUN_ID, artifact_dir, data_csv=moved).trust_card() == expected


@pytest.mark.parametrize("name", ["status.json", "summary.json", "manifest.json"])
def test_unreadable_file_is_reported(tmp_path: Path, name: str) -> None:
    csv = _write_data_csv(tmp_path)
    artifact_dir = tmp_path / ".wanamaker"
    run_dir = _write_run(tmp_path, csv_path=csv, artifact_dir=artifact_dir)
    (run_dir / name).write_text("{not json")
    with pytest.raises(SavedRunError, match="can't be read"):
        read_run(RUN_ID, artifact_dir)


def test_unreadable_posterior_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv = _write_data_csv(tmp_path)
    artifact_dir = tmp_path / ".wanamaker"
    _write_run(tmp_path, csv_path=csv, artifact_dir=artifact_dir)

    def _truncated(self: Any, *_: Any) -> None:
        raise OSError("truncated file")

    monkeypatch.setattr("wanamaker.engine.pymc.PyMCEngine.load_posterior", _truncated)
    with pytest.raises(SavedRunError, match="truncated file"):
        load_run(RUN_ID, artifact_dir)


def test_read_run_and_its_trust_card_do_not_import_the_engine(tmp_path: Path) -> None:
    csv = _write_data_csv(tmp_path)
    artifact_dir = tmp_path / ".wanamaker"
    _write_run(tmp_path, csv_path=csv, artifact_dir=artifact_dir)
    before = sorted(p for p in tmp_path.rglob("*"))
    script = (
        "import sys, wanamaker\n"
        f"r = wanamaker.read_run({RUN_ID!r}, {str(artifact_dir)!r})\n"
        "assert r.trust_card().dimensions\n"
        "loaded = {'pymc', 'pytensor', 'arviz', 'numba'} & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert sorted(p for p in tmp_path.rglob("*")) == before


def test_records_are_immutable(tmp_path: Path) -> None:
    csv = _write_data_csv(tmp_path)
    _write_run(tmp_path, csv_path=csv, artifact_dir=tmp_path / ".wanamaker")
    record = read_run(RUN_ID, tmp_path / ".wanamaker")
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.run_id = "other"  # type: ignore[misc]
