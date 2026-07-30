"""Experiment identity and on-disk layout.

One experiment is one directory:

    outputs/experiments/<experiment_id>/
        config.yaml        the configuration it was launched with
        manifest.json      identity, versions, digest
        families.jsonl     every accepted family, append-only
        validations.jsonl  every verdict, accepted or not
        runs.jsonl         every scored run, append-only
        archive.json       serialised QD archive
        budget.json        spend ledger (Phase 7 owns the contents)
        checkpoint.json    resume point

``experiment_id`` is a hash of the configuration, never a timestamp: the same
configuration must land in the same directory so a resume finds its own work, and
a changed seed must land somewhere else so two experiments cannot silently merge.
"""

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from autoprobe import __version__
from autoprobe.schemas.archive import ArchiveState
from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.experiment import ExperimentConfig
from autoprobe.schemas.task import TaskFamily
from autoprobe.schemas.trajectory import RunRecord
from autoprobe.storage.checkpoint import Checkpoint
from autoprobe.storage.jsonl import (
    StorageError,
    append_jsonl,
    canonical_json,
    count_jsonl,
    read_json,
    read_jsonl,
    read_model,
    write_json_atomic,
)

T = TypeVar("T", bound=BaseModel)

EXPERIMENTS_DIRNAME = "experiments"

#: Marks a directory `--force` moved aside. Its contents are a real experiment
#: and are kept deliberately, but it has been superseded: anything enumerating
#: experiments to compare them must skip it, or a run is compared against the
#: run that replaced it.
REPLACED_MARKER = ".replaced-"

#: Fields that describe an experiment without changing its results. Excluded from
#: the identity hash so renaming a run or moving its output does not orphan it.
IDENTITY_EXCLUDED_FIELDS = frozenset({"description", "output_dir"})

_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


class ExperimentExistsError(StorageError):
    """The target experiment already has data and neither resume nor force was given."""


class ExperimentMismatchError(StorageError):
    """A resume was attempted against a directory written by a different configuration."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def slugify(text: str) -> str:
    """Filesystem-safe fragment of an identifier."""
    slug = _SLUG_PATTERN.sub("-", text.strip().lower()).strip("-")
    return slug or "unnamed"


def stable_digest(data: Any, *, length: int = 12) -> str:
    """SHA-256 of the canonical JSON form, truncated for readability."""
    digest = hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()
    return digest[:length]


def identity_payload(config: ExperimentConfig, strategy: str | None = None) -> dict[str, Any]:
    """The part of a configuration that determines the experiment's identity.

    When a single strategy is selected, only that strategy's settings are hashed.
    Otherwise adding a fourth strategy to a config would change the id of the three
    experiments already run from it, and their directories would be orphaned.
    """
    payload: dict[str, Any] = config.model_dump(mode="json")
    for field in IDENTITY_EXCLUDED_FIELDS:
        payload.pop(field, None)
    if strategy is not None:
        selected = config.get_strategy(strategy)  # raises KeyError if not configured
        payload["strategies"] = [selected.model_dump(mode="json")]
        payload["selected_strategy"] = strategy
    return payload


def compute_experiment_id(config: ExperimentConfig, strategy: str | None = None) -> str:
    """Stable identifier: ``<group>[-<strategy>]-<digest>``."""
    parts = [slugify(config.experiment_group)]
    if strategy is not None:
        parts.append(slugify(strategy))
    parts.append(stable_digest(identity_payload(config, strategy)))
    return "-".join(parts)


class ExperimentManifest(StrictModel):
    """Identity card of an experiment directory, written once at creation."""

    experiment_id: str = Field(min_length=1)
    experiment_group: str = Field(min_length=1)
    strategy: str | None = None
    config_digest: str = Field(min_length=1)
    autoprobe_version: str = Field(min_length=1)
    seed: int
    live: bool
    benchmark_name: str
    benchmark_version: str
    scientist_model: str
    subject_model: str
    created_at: datetime = Field(default_factory=_utcnow)
    schema_version: int = 1

    @classmethod
    def build(cls, config: ExperimentConfig, strategy: str | None = None) -> "ExperimentManifest":
        return cls(
            experiment_id=compute_experiment_id(config, strategy),
            experiment_group=config.experiment_group,
            strategy=strategy,
            config_digest=stable_digest(identity_payload(config, strategy), length=64),
            autoprobe_version=__version__,
            seed=config.seed,
            live=config.live,
            benchmark_name=config.benchmark.name,
            benchmark_version=config.benchmark.version,
            scientist_model=config.scientist.name,
            subject_model=config.subject.name,
        )


class ExperimentRepository:
    """Reads and writes one experiment directory. Never deletes anything."""

    def __init__(
        self,
        experiment_id: str,
        root: str | Path = "outputs",
        *,
        directory: str | Path | None = None,
    ) -> None:
        self.experiment_id = experiment_id
        self.root = Path(root)
        # A replicated group lays its runs out by meaning -- replicate_03/novelty --
        # rather than by content hash, because a human comparing five replicates
        # needs to find the third one without consulting a manifest. The hash
        # still identifies the run inside its manifest; only the path differs.
        default = self.root / EXPERIMENTS_DIRNAME / experiment_id
        self.directory = Path(directory) if directory else default

    # -- paths ------------------------------------------------------------- #

    @property
    def config_path(self) -> Path:
        return self.directory / "config.yaml"

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"

    @property
    def families_path(self) -> Path:
        return self.directory / "families.jsonl"

    @property
    def validations_path(self) -> Path:
        return self.directory / "validations.jsonl"

    @property
    def runs_path(self) -> Path:
        return self.directory / "runs.jsonl"

    @property
    def outcomes_path(self) -> Path:
        """One record per turn: what was aimed at, what happened, what it cost.

        The other ledgers each answer a narrower question -- families.jsonl holds
        what was kept, validations.jsonl holds verdicts on things that reached the
        validator. Neither can say how many turns a strategy spent to get there, or
        which niche it kept aiming at and failing to fill. That is the comparison.
        """
        return self.directory / "outcomes.jsonl"

    @property
    def archive_path(self) -> Path:
        return self.directory / "archive.json"

    @property
    def budget_path(self) -> Path:
        return self.directory / "budget.json"

    @property
    def checkpoint_path(self) -> Path:
        return self.directory / "checkpoint.json"

    # -- lifecycle --------------------------------------------------------- #

    def experiment_exists(self) -> bool:
        """True once the manifest is on disk, i.e. the directory is a real experiment."""
        return self.manifest_path.exists()

    @classmethod
    def open(
        cls,
        config: ExperimentConfig,
        *,
        strategy: str | None = None,
        root: str | Path | None = None,
        directory: str | Path | None = None,
        resume: bool = False,
        force: bool = False,
    ) -> "ExperimentRepository":
        """Create or reopen the directory for ``config``.

        Refuses to touch existing data unless ``resume`` (continue it) or ``force``
        (set it aside and start over) is given.
        """
        manifest = ExperimentManifest.build(config, strategy)
        repository = cls(
            manifest.experiment_id,
            root if root is not None else config.output_dir,
            directory=directory,
        )

        if repository.experiment_exists():
            if resume and force:
                raise ValueError("resume and force are mutually exclusive")
            if resume:
                repository._check_resumable(manifest)
                return repository
            if force:
                repository._set_aside()
            else:
                raise ExperimentExistsError(
                    f"experiment {manifest.experiment_id!r} already exists at "
                    f"{repository.directory}. Pass resume=True to continue it, or "
                    f"force=True to set it aside and start over."
                )

        repository.initialise(config, manifest)
        return repository

    def initialise(self, config: ExperimentConfig, manifest: ExperimentManifest) -> None:
        """Write the identity of a fresh experiment directory."""
        self.directory.mkdir(parents=True, exist_ok=True)
        config.to_yaml(self.config_path)
        write_json_atomic(self.manifest_path, manifest)

    def _check_resumable(self, manifest: ExperimentManifest) -> None:
        stored = self.load_manifest()
        if stored is None:  # pragma: no cover - guarded by experiment_exists
            raise ExperimentMismatchError(f"{self.manifest_path} is missing")
        if stored.config_digest != manifest.config_digest:
            raise ExperimentMismatchError(
                f"cannot resume {self.experiment_id!r}: the stored configuration digest "
                f"({stored.config_digest[:12]}) differs from the one supplied "
                f"({manifest.config_digest[:12]}). Resuming with a changed configuration "
                f"would mix results from two different experiments."
            )

    def _set_aside(self) -> None:
        """Move an existing directory out of the way. Forced, but never destructive."""
        stamp = _utcnow().strftime("%Y%m%dT%H%M%SZ")
        target = self.directory.with_name(f"{self.directory.name}{REPLACED_MARKER}{stamp}")
        counter = 1
        while target.exists():  # pragma: no cover - same-second collision
            target = self.directory.with_name(
                f"{self.directory.name}{REPLACED_MARKER}{stamp}-{counter}"
            )
            counter += 1
        self.directory.rename(target)

    def load_manifest(self) -> ExperimentManifest | None:
        return read_model(self.manifest_path, ExperimentManifest, missing_ok=True)

    def load_config(self) -> ExperimentConfig | None:
        if not self.config_path.exists():
            return None
        return ExperimentConfig.from_yaml(self.config_path)

    # -- ledgers ----------------------------------------------------------- #

    def save_family(self, family: TaskFamily) -> None:
        append_jsonl(self.families_path, family)

    def load_families(self) -> list[TaskFamily]:
        return read_jsonl(self.families_path, TaskFamily, tolerate_partial_tail=True)

    def family_ids(self) -> set[str]:
        """Families already accepted, so a resume does not regenerate them."""
        return {family.family_id for family in self.load_families()}

    def save_run(self, run: RunRecord) -> None:
        append_jsonl(self.runs_path, run)

    def save_runs(self, runs: list[RunRecord]) -> int:
        for run in runs:
            self.save_run(run)
        return len(runs)

    def load_runs(self) -> list[RunRecord]:
        return read_jsonl(self.runs_path, RunRecord, tolerate_partial_tail=True)

    def run_count(self) -> int:
        return count_jsonl(self.runs_path)

    def completed_run_keys(self) -> set[tuple[str, str, int]]:
        """``(family_id, instance_id, repetition)`` of every run already on disk.

        The ledger, not the checkpoint, decides what has been done: it is written
        one record at a time and cannot claim work it did not finish.
        """
        return {(run.family_id, run.instance_id, run.repetition) for run in self.load_runs()}

    def save_validation(self, report: BaseModel) -> None:
        """Record a verdict. Typed in Phase 10; any model is accepted until then."""
        append_jsonl(self.validations_path, report)

    def load_validations(self, model_type: type[T]) -> list[T]:
        return read_jsonl(self.validations_path, model_type, tolerate_partial_tail=True)

    # -- outcomes ----------------------------------------------------------- #

    def save_outcome(self, outcome: BaseModel) -> None:
        """Append one turn's record. Typed by the caller to avoid a cycle."""
        append_jsonl(self.outcomes_path, outcome)

    def load_outcomes(self, model_type: type[T]) -> list[T]:
        return read_jsonl(self.outcomes_path, model_type, tolerate_partial_tail=True)

    # -- state ------------------------------------------------------------- #

    def save_archive(self, archive: ArchiveState) -> None:
        write_json_atomic(self.archive_path, archive)

    def load_archive(self) -> ArchiveState | None:
        return read_model(self.archive_path, ArchiveState, missing_ok=True)

    def save_checkpoint(self, checkpoint: Checkpoint) -> None:
        write_json_atomic(self.checkpoint_path, checkpoint)

    def load_checkpoint(self) -> Checkpoint | None:
        return read_model(self.checkpoint_path, Checkpoint, missing_ok=True)

    def save_budget(self, budget: BaseModel | dict[str, Any]) -> None:
        write_json_atomic(self.budget_path, budget)

    def load_budget(self) -> dict[str, Any] | None:
        return read_json(self.budget_path, missing_ok=True)
