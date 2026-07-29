"""Calibrate the subject on the validated initial families.

Calibration is what turns a *validated* family into an *evaluated* one, which is
the only kind the archive accepts. It is deliberately separate from the discovery
loop: the initial archive must be measured once, and then handed identically to
every strategy.

A family the subject fails is kept, not discarded. That is a reproducible
vulnerability and the point of the exercise.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import Field

from autoprobe.adapters.base import BenchmarkAdapter
from autoprobe.analysis.metrics import summarise_family
from autoprobe.archive.initial_family_builder import assign_niche
from autoprobe.evaluation.model_client import ModelClient
from autoprobe.evaluation.subject_runner import SubjectRunner
from autoprobe.schemas.archive import FamilyEvaluationSummary, NicheCatalog
from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.experiment import RunLimits
from autoprobe.schemas.task import TaskFamily
from autoprobe.schemas.trajectory import RunRecord
from autoprobe.storage.jsonl import append_jsonl, read_jsonl, write_json_atomic

CALIBRATIONS_DIRNAME = "calibrations"


class CalibrationManifest(StrictModel):
    """What a calibration ran, and what it cost."""

    calibration_id: str = Field(min_length=1)
    subject_model: str = Field(min_length=1)
    adapter_name: str = Field(min_length=1)
    runs_per_instance: int
    families_evaluated: int
    total_runs: int
    total_cost_usd: float = 0.0
    infrastructure_errors: int = 0
    live: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def calibration_directory(calibration_id: str, root: str | Path = "outputs") -> Path:
    return Path(root) / CALIBRATIONS_DIRNAME / calibration_id


def calibrate_families(
    families: list[TaskFamily],
    adapter: BenchmarkAdapter,
    client: ModelClient,
    niches: NicheCatalog,
    *,
    calibration_id: str,
    runs_per_instance: int = 3,
    limits: RunLimits | None = None,
    root: str | Path = "outputs",
    live: bool = False,
) -> tuple[list[FamilyEvaluationSummary], list[RunRecord]]:
    """Evaluate each family and write its summary. Returns summaries and runs."""
    directory = calibration_directory(calibration_id, root)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("runs.jsonl", "summaries.jsonl"):
        (directory / name).unlink(missing_ok=True)

    runner = SubjectRunner(adapter, client, limits=limits)
    summaries: list[FamilyEvaluationSummary] = []
    all_runs: list[RunRecord] = []

    for family in families:
        niche_id = assign_niche(family, niches)
        if niche_id is None:
            # Refusing here keeps an unplaceable family out of the archive rather
            # than inventing a niche for it.
            continue

        runs = runner.evaluate_family(
            family,
            runs_per_instance=runs_per_instance,
            experiment_id=calibration_id,
            strategy="calibration",
        )
        for run in runs:
            append_jsonl(directory / "runs.jsonl", run)
        all_runs.extend(runs)

        summary = summarise_family(
            family, runs, niche_id=niche_id, runs_per_instance=runs_per_instance
        )
        append_jsonl(directory / "summaries.jsonl", summary)
        summaries.append(summary)

    write_json_atomic(
        directory / "manifest.json",
        CalibrationManifest(
            calibration_id=calibration_id,
            subject_model=client.model_name,
            adapter_name=adapter.name,
            runs_per_instance=runs_per_instance,
            families_evaluated=len(summaries),
            total_runs=len(all_runs),
            total_cost_usd=sum(run.estimated_cost_usd for run in all_runs),
            infrastructure_errors=sum(1 for run in all_runs if run.is_infrastructure_error),
            live=live,
        ),
    )
    return summaries, all_runs


def load_summaries(
    calibration_id: str, root: str | Path = "outputs"
) -> list[FamilyEvaluationSummary]:
    path = calibration_directory(calibration_id, root) / "summaries.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"no calibration summaries at {path}. Run `autoprobe calibrate` first."
        )
    return read_jsonl(path, FamilyEvaluationSummary, missing_ok=False)


def load_manifest(calibration_id: str, root: str | Path = "outputs") -> dict[str, Any]:
    from autoprobe.storage.jsonl import read_json

    path = calibration_directory(calibration_id, root) / "manifest.json"
    return read_json(path, missing_ok=True) or {}


def estimate(families: list[TaskFamily], runs_per_instance: int) -> dict[str, int]:
    """What a calibration would cost in work, before anything is sent."""
    instances = sum(len(family.instances) for family in families)
    return {
        "families": len(families),
        "instances": instances,
        "runs_per_instance": runs_per_instance,
        "planned_trajectories": instances * runs_per_instance,
    }
