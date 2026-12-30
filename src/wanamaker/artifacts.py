"""Local-only artifact storage (FR-Privacy.2, FR-4.1).

Every model fit produces a versioned artifact under the project-local
``.wanamaker/`` directory:

    .wanamaker/
    └── runs/
        └── <run_id>/
            ├── status.json          # running, complete, partial or failed
            ├── manifest.json        # run fingerprint, seed, engine, schema version
            ├── config.yaml          # snapshot of the run config
            ├── data_hash.txt        # sha256 of the input CSV
            ├── posterior.nc         # posterior draws (engine-native format)
            ├── summary.json         # PosteriorSummary (used by refresh diffs and reports)
            ├── trust_card.json      # computed TrustCard (persisted for auditability)
            ├── refresh_diff.json    # RefreshDiff vs. prior run (present only on refresh)
            ├── timestamp.txt        # ISO-8601 UTC fit timestamp
            └── engine.txt           # name + version of the Bayesian engine

Two identity concepts are kept separate:

- **run_fingerprint**: a deterministic hash of (data_hash, normalized config,
  package version, engine name/version, seed). Two runs with the same
  fingerprint produced identical analytical inputs and should produce
  identical results. Used by refresh/diff to detect "same analytical setup."

- **run_id**: the storage key, derived from run_fingerprint plus a UTC
  timestamp. Unique per execution. Repeated runs of the same (data, config,
  seed) produce separate run_ids pointing to the same run_fingerprint --
  they are distinct artifacts but analytically equivalent.

This module owns directory layout, file naming, and these two identities.
It does not own the contents of ``posterior.nc`` or ``summary.json``;
those live in the engine and refresh modules respectively.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Schema version constants
# ---------------------------------------------------------------------------

MANIFEST_SCHEMA_VERSION = 1
"""Bump when the manifest.json structure changes in a backward-incompatible way."""

SUMMARY_SCHEMA_VERSION = 1
"""Bump when the summary.json structure changes in a backward-incompatible way."""

TRUST_CARD_SCHEMA_VERSION = 1
"""Bump when the trust_card.json structure changes in a backward-incompatible way."""

REFRESH_DIFF_SCHEMA_VERSION = 1
"""Bump when the refresh_diff.json structure changes in a backward-incompatible way."""

RAMP_RECOMMENDATION_SCHEMA_VERSION = 1
"""Bump when the ramp_recommendation.json structure changes in a backward-incompatible way."""

RUN_STATUS_SCHEMA_VERSION = 1
"""Bump when the status.json structure changes in a backward-incompatible way."""


class RunState(StrEnum):
    """Where a run got to, as recorded in ``status.json``."""

    RUNNING = "running"
    """Started and not finished. If its process is gone, the run was interrupted."""
    COMPLETE = "complete"
    """Every artifact was saved."""
    PARTIAL = "partial"
    """The results are readable, but the posterior was not saved, so the run
    can't forecast."""
    FAILED = "failed"
    """The run stopped with an error and has no usable results."""


@dataclass(frozen=True)
class RunStatus:
    """Contents of a run's ``status.json``."""

    state: RunState
    updated_at: str
    """ISO-8601 UTC time of the last change."""
    pid: int
    """Process that wrote the status. Process IDs are reused, so a live process
    with this ID is not proof that the run is still going."""
    message: str | None = None
    """What went wrong, for ``partial`` and ``failed`` runs."""


def _wrap(payload: dict[str, Any], schema_version: int) -> str:
    """Wrap a serialized payload in a versioned envelope and return JSON.

    Every persisted artifact uses the same envelope so that any deserializer
    can detect and reject incompatible versions before attempting to parse
    the payload:

        { "schema_version": <int>, "payload": { ... } }

    Args:
        payload: The artifact dict produced by ``dataclasses.asdict``.
        schema_version: The current schema version constant for this artifact type.

    Returns:
        Pretty-printed JSON string.
    """
    return json.dumps({"schema_version": schema_version, "payload": payload}, indent=2)


def _unwrap(json_str: str, expected_version: int, artifact_name: str) -> dict[str, Any]:
    """Parse a versioned envelope, validating the schema version.

    Args:
        json_str: Raw JSON string from disk.
        expected_version: The current schema version constant for this type.
        artifact_name: Human-readable name used in the error message.

    Returns:
        The ``payload`` dict extracted from the envelope.

    Raises:
        ValueError: If ``schema_version`` is missing or does not match
            ``expected_version``.  The error message names the artifact, the
            found version, and the expected version so the user knows what to do.
        json.JSONDecodeError: If ``json_str`` is not valid JSON.
    """
    d: dict[str, Any] = json.loads(json_str)
    found = d.get("schema_version")
    if found != expected_version:
        raise ValueError(
            f"Incompatible {artifact_name} schema version {found!r}. "
            f"Expected {expected_version}. "
            "Re-run 'wanamaker fit' to regenerate this artifact."
        )
    return dict(d["payload"])


@dataclass(frozen=True)
class RunPaths:
    """Resolved filesystem paths for a single run's artifacts."""

    root: Path

    @property
    def manifest(self) -> Path:
        """Path to the run manifest JSON file."""
        return self.root / "manifest.json"

    @property
    def status(self) -> Path:
        """Path to the run status file; runs saved by older versions have none."""
        return self.root / "status.json"

    @property
    def config(self) -> Path:
        """Path to the copied YAML config used for the run."""
        return self.root / "config.yaml"

    @property
    def data_hash(self) -> Path:
        """Path to the text file containing the input data hash."""
        return self.root / "data_hash.txt"

    @property
    def posterior(self) -> Path:
        """Path to the engine-native posterior artifact."""
        return self.root / "posterior.nc"

    @property
    def summary(self) -> Path:
        """Path to the serialized posterior summary JSON file."""
        return self.root / "summary.json"

    @property
    def timestamp(self) -> Path:
        """Path to the text file containing the run timestamp."""
        return self.root / "timestamp.txt"

    @property
    def trust_card(self) -> Path:
        """Path to the serialized Model Trust Card JSON file."""
        return self.root / "trust_card.json"

    @property
    def refresh_diff(self) -> Path:
        """Path to the serialized refresh diff JSON file."""
        return self.root / "refresh_diff.json"

    @property
    def engine(self) -> Path:
        """Path to the text file containing the engine identifier."""
        return self.root / "engine.txt"

    @property
    def lift_test_hash(self) -> Path:
        """Path to the lift-test CSV hash; written only for calibrated runs."""
        return self.root / "lift_test_hash.txt"


def hash_file(path: Path, chunk_size: int = 1 << 16) -> str:
    """Return the lowercase hex sha256 of a file's contents."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def make_run_fingerprint(
    data_hash: str,
    config_hash: str,
    package_version: str,
    engine_name: str,
    engine_version: str,
    seed: int,
    anchor_digest: str | None = None,
    lift_test_hash: str | None = None,
) -> str:
    """Return a deterministic fingerprint for an analytical setup.

    Two runs with the same fingerprint used identical inputs and should
    produce identical results (NFR-2). This is used by the refresh diff
    to identify "same analytical setup" regardless of when it ran.

    Args:
        data_hash: SHA-256 of the input CSV.
        config_hash: SHA-256 of the normalized config YAML.
        package_version: ``wanamaker.__version__``.
        engine_name: Stable engine identifier (e.g. ``"pymc"``).
        engine_version: Engine library version string.
        seed: The top-level random seed from config.
        anchor_digest: For refresh runs, ``hash_anchor_priors`` of the
            anchor priors the fit used. It covers the previous run's
            posterior and the effective anchor weight, which the config
            hash does not (the weight can be overridden on the command
            line). ``None`` for plain fits, whose fingerprints are unchanged.
        lift_test_hash: SHA-256 of the lift-test CSV for calibrated runs.
            The config hash records only the file's path, not its contents.
            ``None`` for runs without lift tests, whose fingerprints are
            unchanged.

    Returns:
        Lowercase hex BLAKE2b fingerprint (16 bytes, 32 hex chars).
    """
    parts = [
        data_hash,
        config_hash,
        package_version,
        engine_name,
        engine_version,
        str(seed),
    ]
    if anchor_digest is not None:
        parts.append(f"anchor={anchor_digest}")
    if lift_test_hash is not None:
        parts.append(f"lift={lift_test_hash}")
    payload = "|".join(parts)
    return hashlib.blake2b(payload.encode(), digest_size=16).hexdigest()


def hash_anchor_priors(anchor_priors: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 digest of a refresh's anchor priors.

    Each value must have ``mean``, ``sd`` and ``weight`` attributes (an
    ``AnchoredPrior``). Keys are sorted and floats are serialised with
    ``repr`` precision, so the same priors always give the same digest.

    Args:
        anchor_priors: Anchor priors keyed by parameter name.

    Returns:
        Lowercase hex SHA-256 digest.
    """
    canonical = {
        name: [float(prior.mean), float(prior.sd), float(prior.weight)]
        for name, prior in anchor_priors.items()
    }
    payload = json.dumps(canonical, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def run_paths(artifact_dir: Path, run_id: str) -> RunPaths:
    """Return the ``RunPaths`` for a run. Creates nothing; see ``create_run_dir``."""
    return RunPaths(root=artifact_dir / "runs" / run_id)


def create_run_dir(artifact_dir: Path, run_id: str) -> RunPaths:
    """Create a new run's directory and mark the run as running.

    Raises:
        FileExistsError: If the run already exists. A run is never written
            into another run's directory, so an interrupted run can't be
            completed by a later one.
    """
    paths = run_paths(artifact_dir, run_id)
    paths.root.mkdir(parents=True, exist_ok=False)
    write_run_status(paths, RunState.RUNNING)
    return paths


def write_run_status(paths: RunPaths, state: RunState, message: str | None = None) -> None:
    """Record a run's state, replacing ``status.json`` in one step.

    ``complete`` and ``partial`` must be written only after every other
    artifact, so a run that is cut short never reads as finished.
    """
    status = RunStatus(
        state=state,
        updated_at=datetime.now(UTC).isoformat(),
        pid=os.getpid(),
        message=message,
    )
    temporary = paths.status.with_name("status.json.tmp")
    temporary.write_text(
        _wrap(dataclasses.asdict(status), RUN_STATUS_SCHEMA_VERSION), encoding="utf-8"
    )
    os.replace(temporary, paths.status)


def read_run_status(paths: RunPaths) -> RunStatus | None:
    """Return a run's recorded status, or ``None`` if it has no ``status.json``.

    Raises:
        ValueError: If the file can't be parsed or has another schema version.
    """
    if not paths.status.exists():
        return None
    payload = _unwrap(
        paths.status.read_text(encoding="utf-8"), RUN_STATUS_SCHEMA_VERSION, "status.json"
    )
    try:
        return RunStatus(**{**payload, "state": RunState(payload["state"])})
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed status.json: {exc}") from exc


def list_runs(artifact_dir: Path) -> list[str]:
    """List existing run IDs in ``artifact_dir``, oldest first."""
    runs_dir = artifact_dir / "runs"
    if not runs_dir.exists():
        return []
    return sorted(p.name for p in runs_dir.iterdir() if p.is_dir())


def hash_config(config_dict: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hash of a config dict.

    The dict is serialised to JSON with sorted keys so that field ordering
    differences do not produce different hashes.  Only analytical fields
    should be included (exclude ``artifact_dir`` and other storage paths).
    """
    canonical = json.dumps(config_dict, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def serialize_summary(summary: Any) -> str:
    """Serialize a ``PosteriorSummary`` frozen dataclass to a versioned JSON string.

    Wraps the payload in ``{ "schema_version": SUMMARY_SCHEMA_VERSION, "payload": ... }``
    so that ``deserialize_summary`` can detect and reject incompatible artifacts.
    Uses ``dataclasses.asdict`` recursively to convert all nested frozen dataclasses.
    """
    return _wrap(dataclasses.asdict(summary), SUMMARY_SCHEMA_VERSION)


def write_manifest(
    paths: RunPaths,
    *,
    run_id: str,
    run_fingerprint: str,
    timestamp: str,
    seed: int,
    engine_name: str,
    engine_version: str,
    wanamaker_version: str,
    skip_validation: bool,
    readiness_level: str | None,
    summary_schema_version: int = SUMMARY_SCHEMA_VERSION,
    anchoring: Mapping[str, Any] | None = None,
) -> None:
    """Write ``manifest.json`` to the run artifact directory.

    ``anchoring`` is recorded for refresh runs only: the previous run ID,
    the effective anchor weight and the anchor-prior digest.
    """
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "summary_schema_version": summary_schema_version,
        "run_id": run_id,
        "run_fingerprint": run_fingerprint,
        "timestamp": timestamp,
        "seed": seed,
        "engine": {"name": engine_name, "version": engine_version},
        "wanamaker_version": wanamaker_version,
        "skip_validation": skip_validation,
        "readiness_level": readiness_level,
    }
    if anchoring is not None:
        manifest["anchoring"] = dict(anchoring)
    paths.manifest.write_text(json.dumps(manifest, indent=2))


def load_manifest(json_str: str) -> dict[str, Any]:
    """Parse a ``manifest.json`` string, checking schema version compatibility.

    Args:
        json_str: Contents of a ``manifest.json`` file.

    Returns:
        Parsed manifest as a plain dict.

    Raises:
        ValueError: If ``schema_version`` is missing or incompatible with the
            current ``MANIFEST_SCHEMA_VERSION``. The error message includes the
            found version and the expected version so the user knows what to do.
    """
    d: dict[str, Any] = json.loads(json_str)
    found = d.get("schema_version")
    if found != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible manifest schema version {found!r}. "
            f"Expected {MANIFEST_SCHEMA_VERSION}. "
            "Re-run 'wanamaker fit' to generate a compatible artifact."
        )
    return d


def deserialize_summary(json_str: str) -> Any:
    """Reconstruct a ``PosteriorSummary`` from a ``summary.json`` string.

    This is the inverse of ``serialize_summary``. Validates the envelope
    schema version before parsing, raising ``ValueError`` for incompatible
    artifacts.  Reconstructs all nested frozen dataclasses from plain dicts.

    Args:
        json_str: Contents of a ``summary.json`` file.

    Returns:
        A fully populated ``PosteriorSummary`` instance.

    Raises:
        ValueError: If the schema version in the envelope does not match
            ``SUMMARY_SCHEMA_VERSION``.
        KeyError: If required fields are missing from the payload.
        json.JSONDecodeError: If ``json_str`` is not valid JSON.
    """
    from wanamaker.engine.summary import (
        ConvergenceSummary,
        FitWithoutLiftTests,
        LiftTestWindowSummary,
        OverallRoiSummary,
        ParameterSummary,
        PosteriorSummary,
        PredictiveSummary,
    )

    d: dict[str, Any] = _unwrap(json_str, SUMMARY_SCHEMA_VERSION, "summary.json")

    parameters = [ParameterSummary(**p) for p in d.get("parameters", [])]
    channel_contributions = [
        _channel_contribution_from_dict(c) for c in d.get("channel_contributions", [])
    ]
    convergence = (
        ConvergenceSummary(**d["convergence"]) if d.get("convergence") is not None else None
    )
    in_sample_predictive = (
        PredictiveSummary(**d["in_sample_predictive"])
        if d.get("in_sample_predictive") is not None
        else None
    )
    holdout_predictive = (
        PredictiveSummary(**d["holdout_predictive"])
        if d.get("holdout_predictive") is not None
        else None
    )
    comparison = d.get("without_lift_tests")
    without_lift_tests = (
        FitWithoutLiftTests(
            channel_contributions=[
                _channel_contribution_from_dict(c) for c in comparison["channel_contributions"]
            ],
            lift_test_windows=(
                [LiftTestWindowSummary(**w) for w in comparison["lift_test_windows"]]
                if comparison["lift_test_windows"] is not None
                else None
            ),
            convergence=(
                ConvergenceSummary(**comparison["convergence"])
                if comparison["convergence"] is not None
                else None
            ),
        )
        if comparison is not None
        else None
    )
    return PosteriorSummary(
        parameters=parameters,
        channel_contributions=channel_contributions,
        convergence=convergence,
        in_sample_predictive=in_sample_predictive,
        holdout_predictive=holdout_predictive,
        periods=list(d["periods"]) if d.get("periods") is not None else None,
        lift_test_windows=(
            [LiftTestWindowSummary(**w) for w in d["lift_test_windows"]]
            if d.get("lift_test_windows") is not None
            else None
        ),
        without_lift_tests=without_lift_tests,
        overall_roi=(
            OverallRoiSummary(**d["overall_roi"]) if d.get("overall_roi") is not None else None
        ),
    )


def _channel_contribution_from_dict(payload: dict[str, Any]) -> Any:
    """Rebuild a ``ChannelContributionSummary``, including its response curve."""
    from wanamaker.engine.summary import ChannelContributionSummary, ResponseCurvePoint

    fields = dict(payload)
    curve = fields.get("response_curve")
    if curve is not None:
        fields["response_curve"] = [ResponseCurvePoint(**point) for point in curve]
    return ChannelContributionSummary(**fields)


def serialize_trust_card(card: Any) -> str:
    """Serialize a ``TrustCard`` frozen dataclass to a versioned JSON string.

    Wraps the payload in a versioned envelope so that ``deserialize_trust_card``
    can detect and reject incompatible artifacts.

    Args:
        card: A ``TrustCard`` instance.

    Returns:
        Pretty-printed JSON string suitable for writing to ``trust_card.json``.
    """
    return _wrap(dataclasses.asdict(card), TRUST_CARD_SCHEMA_VERSION)


def deserialize_trust_card(json_str: str) -> Any:
    """Reconstruct a ``TrustCard`` from a ``trust_card.json`` string.

    Validates the envelope schema version before parsing.

    Args:
        json_str: Contents of a ``trust_card.json`` file.

    Returns:
        A fully populated ``TrustCard`` instance.

    Raises:
        ValueError: If the schema version does not match ``TRUST_CARD_SCHEMA_VERSION``
            or a ``TrustStatus`` value is not recognised.
        json.JSONDecodeError: If ``json_str`` is not valid JSON.
    """
    from wanamaker.trust_card.card import TrustCard, TrustDimension, TrustStatus

    d: dict[str, Any] = _unwrap(json_str, TRUST_CARD_SCHEMA_VERSION, "trust_card.json")
    dimensions = [
        TrustDimension(
            name=dim["name"],
            status=TrustStatus(dim["status"]),
            explanation=dim["explanation"],
            incomplete_check=dim.get("incomplete_check")
            or _LEGACY_INCOMPLETE_CHECKS.get((dim["name"], dim["explanation"])),
        )
        for dim in d.get("dimensions", [])
    ]
    return TrustCard(dimensions=dimensions)


# Runs saved before ``incomplete_check`` marked unrun checks stored only these
# sentences. Mapping them back keeps reports on older runs from presenting an
# unrun check as an evaluated ``moderate`` result.
_LEGACY_INCOMPLETE_CHECKS: dict[tuple[str, str], str] = {
    ("prior_sensitivity", "Prior sensitivity was not evaluated for this run."): "not_evaluated",
    ("holdout_accuracy", "Holdout accuracy was not evaluated for this run."): "not_evaluated",
    ("holdout_accuracy", "Holdout actuals sum to zero, so WAPE is undefined."): "inconclusive",
}


def serialize_refresh_diff(diff: Any) -> str:
    """Serialize a ``RefreshDiff`` frozen dataclass to a versioned JSON string.

    ``ParameterMovement.previous_ci`` and ``current_ci`` are tuples; they are
    serialised as JSON arrays and restored as tuples by ``deserialize_refresh_diff``.
    Wraps the payload in a versioned envelope.

    Args:
        diff: A ``RefreshDiff`` instance.

    Returns:
        Pretty-printed JSON string suitable for writing to ``refresh_diff.json``.
    """
    return _wrap(dataclasses.asdict(diff), REFRESH_DIFF_SCHEMA_VERSION)


def deserialize_refresh_diff(json_str: str) -> Any:
    """Reconstruct a ``RefreshDiff`` from a ``refresh_diff.json`` string.

    Validates the envelope schema version before parsing. JSON arrays for
    ``previous_ci`` and ``current_ci`` are converted back to ``tuple[float, float]``.

    Args:
        json_str: Contents of a ``refresh_diff.json`` file.

    Returns:
        A fully populated ``RefreshDiff`` instance.

    Raises:
        ValueError: If the schema version does not match ``REFRESH_DIFF_SCHEMA_VERSION``.
        json.JSONDecodeError: If ``json_str`` is not valid JSON.
    """
    from wanamaker.refresh.classify import MovementClass
    from wanamaker.refresh.diff import ContributionInterval, ParameterMovement, RefreshDiff

    d: dict[str, Any] = _unwrap(json_str, REFRESH_DIFF_SCHEMA_VERSION, "refresh_diff.json")
    movements = [
        ParameterMovement(
            name=m["name"],
            previous_mean=float(m["previous_mean"]),
            current_mean=float(m["current_mean"]),
            previous_ci=(float(m["previous_ci"][0]), float(m["previous_ci"][1])),
            current_ci=(float(m["current_ci"][0]), float(m["current_ci"][1])),
            movement_class=(
                MovementClass(m["movement_class"]) if m.get("movement_class") is not None else None
            ),
            # Absent from diffs saved before the flag existed (issue #155).
            weakly_identified=m.get("weakly_identified"),
        )
        for m in d.get("movements", [])
    ]
    new_period_contributions = [
        ContributionInterval(
            channel=c["channel"],
            mean=float(c["mean"]),
            hdi_low=float(c["hdi_low"]),
            hdi_high=float(c["hdi_high"]),
        )
        for c in d.get("new_period_contributions", [])
    ]
    n_comparison = d.get("n_comparison_periods")
    return RefreshDiff(
        previous_run_id=d["previous_run_id"],
        current_run_id=d["current_run_id"],
        movements=movements,
        comparison_start=d.get("comparison_start"),
        comparison_end=d.get("comparison_end"),
        n_comparison_periods=int(n_comparison) if n_comparison is not None else None,
        new_periods=list(d.get("new_periods", [])),
        new_period_contributions=new_period_contributions,
        contributions_compared=bool(d.get("contributions_compared", True)),
    )


def serialize_ramp_recommendation(recommendation: Any) -> str:
    """Serialize a ``RampRecommendation`` to a versioned JSON string.

    Wraps the payload in a versioned envelope so ``deserialize_ramp_recommendation``
    can detect and reject incompatible artifacts.
    """
    return _wrap(dataclasses.asdict(recommendation), RAMP_RECOMMENDATION_SCHEMA_VERSION)


def deserialize_ramp_recommendation(json_str: str) -> Any:
    """Reconstruct a ``RampRecommendation`` from its serialized form.

    Validates the envelope schema version before parsing.

    Args:
        json_str: Contents of a ``ramp_recommendation.json`` file.

    Returns:
        A fully populated ``RampRecommendation`` instance.

    Raises:
        ValueError: If the schema version does not match
            ``RAMP_RECOMMENDATION_SCHEMA_VERSION``.
        json.JSONDecodeError: If ``json_str`` is not valid JSON.
    """
    from wanamaker.forecast.posterior_predictive import ExtrapolationFlag
    from wanamaker.forecast.ramp import RampCandidate, RampRecommendation

    d: dict[str, Any] = _unwrap(
        json_str,
        RAMP_RECOMMENDATION_SCHEMA_VERSION,
        "ramp_recommendation.json",
    )
    candidates = [
        RampCandidate(
            fraction=float(c["fraction"]),
            total_spend_by_channel={k: float(v) for k, v in c["total_spend_by_channel"].items()},
            expected_increment=float(c["expected_increment"]),
            probability_positive=float(c["probability_positive"]),
            probability_material_loss=float(c["probability_material_loss"]),
            q05_increment=float(c["q05_increment"]),
            cvar_5=float(c["cvar_5"]),
            largest_move_share=float(c["largest_move_share"]),
            fractional_kelly=float(c["fractional_kelly"]),
            extrapolation_flags=[
                ExtrapolationFlag(**flag) for flag in c.get("extrapolation_flags", [])
            ],
            passes=bool(c["passes"]),
            failed_gates=list(c.get("failed_gates", [])),
        )
        for c in d.get("candidates", [])
    ]
    return RampRecommendation(
        baseline_plan_name=d["baseline_plan_name"],
        target_plan_name=d["target_plan_name"],
        recommended_fraction=float(d["recommended_fraction"]),
        status=d["status"],
        candidates=candidates,
        explanation=d["explanation"],
        blocking_reason=d.get("blocking_reason"),
        baseline_total_spend=_optional_float(d.get("baseline_total_spend")),
        target_total_spend=_optional_float(d.get("target_total_spend")),
    )


def _optional_float(value: Any) -> float | None:
    """``float(value)``, or ``None`` for a field absent from an older artifact."""
    return None if value is None else float(value)
