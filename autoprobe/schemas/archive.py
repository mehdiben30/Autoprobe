"""Archive schemas: niches, per-family analysis, cells and serialisable state.

Data model only. The insertion rules, coverage computation and cell curation live
in ``autoprobe.archive`` (Phase 6); keeping the state serialisable here is what
lets an interrupted experiment resume with an identical archive.

Niches are *declared before* an experiment (configs/niches.yaml) and are the
coverage denominator. Emergent clusters (Phase 18) are a different object,
discovered after the fact, and never feed back into this denominator.
"""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, NonNegativeInt, model_validator

from autoprobe.schemas.base import StrictModel, UnitInterval, YamlLoadable

#: Cap on the *index* of a cell, never on stored results: raw runs are kept forever.
MAX_FAMILIES_PER_CELL = 5

#: Whether a family's planned runs all completed. Only "complete" may be archived.
EvaluationStatus = Literal["pending", "complete", "incomplete"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class NicheSpec(StrictModel):
    """One explicitly allowed descriptor combination.

    Niches are enumerated by hand rather than taken as the 2^d power set: most
    combinations are not realisable by any adapter, and counting them would
    deflate coverage into meaninglessness.
    """

    niche_id: str = Field(min_length=1)
    required: dict[str, bool] = Field(min_length=1)
    description: str = ""
    #: Infeasible niches stay declared but are excluded from the denominator.
    feasible: bool = True

    @model_validator(mode="after")
    def _check_has_positive_requirement(self) -> "NicheSpec":
        if not any(self.required.values()):
            raise ValueError(
                f"niche {self.niche_id!r} requires no active descriptor; "
                f"a niche defined only by absences cannot be targeted"
            )
        return self

    def matches(self, semantic_descriptors: dict[str, bool]) -> bool:
        """True if a family's descriptors satisfy every requirement of this niche."""
        return all(
            bool(semantic_descriptors.get(name, False)) == bool(expected)
            for name, expected in self.required.items()
        )


class NicheCatalog(YamlLoadable):
    """The frozen set of niches for an experiment, loaded from configs/niches.yaml."""

    niches: list[NicheSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique_ids(self) -> "NicheCatalog":
        seen: set[str] = set()
        for niche in self.niches:
            if niche.niche_id in seen:
                raise ValueError(f"duplicate niche_id {niche.niche_id!r}")
            seen.add(niche.niche_id)
        return self

    @property
    def feasible_niche_ids(self) -> list[str]:
        """The coverage denominator. Order is stable for reproducible reports."""
        return [niche.niche_id for niche in self.niches if niche.feasible]

    def get(self, niche_id: str) -> NicheSpec:
        for niche in self.niches:
            if niche.niche_id == niche_id:
                return niche
        raise KeyError(f"unknown niche_id {niche_id!r}; declared niches: {self.feasible_niche_ids}")


class FamilyAnalysis(StrictModel):
    """Aggregated outcome of one family, computed from its runs."""

    family_id: str = Field(min_length=1)
    n_instances: NonNegativeInt
    n_runs: NonNegativeInt
    n_infrastructure_errors: NonNegativeInt = 0
    pass_rate: UnitInterval
    mean_score: UnitInterval
    instance_pass_rates: dict[str, float] = Field(default_factory=dict)
    #: Agreement across repetitions of the same instance.
    run_consistency: UnitInterval | None = None
    #: Agreement across instances of the same family.
    instance_consistency: UnitInterval | None = None
    #: A failure the family reproduces, not a one-off.
    is_reproducible_failure: bool = False
    dominant_error_type: str | None = None
    novelty_score: float | None = None
    uncertainty: float | None = None


class FamilyEvaluationSummary(StrictModel):
    """Proof that a family was actually run, and what happened when it was.

    The archive requires one of these alongside every family: a niche may only be
    counted as occupied by something that was measured, never by something that was
    merely proposed. ``evaluation_status`` is the gate -- "complete" means every
    planned run produced a record.

    A low ``pass_rate`` is not a reason to keep a family out. A family the subject
    reliably fails is a reproducible vulnerability, which is exactly what this
    project is looking for.
    """

    family_id: str = Field(min_length=1)
    niche_id: str = Field(min_length=1)

    planned_instances: NonNegativeInt
    evaluated_instances: NonNegativeInt
    runs_per_instance: NonNegativeInt
    planned_runs: NonNegativeInt
    completed_runs: NonNegativeInt
    successes: NonNegativeInt
    failures: NonNegativeInt

    pass_rate: UnitInterval
    run_consistency: UnitInterval | None = None
    instance_consistency: UnitInterval | None = None
    error_counts: dict[str, int] = Field(default_factory=dict)
    total_cost_usd: NonNegativeFloat = 0.0
    evaluation_status: EvaluationStatus = "pending"
    #: Runs excluded from the rates above: our outage is not the model's incapacity.
    infrastructure_errors: NonNegativeInt = 0

    @model_validator(mode="after")
    def _check_counts_agree(self) -> "FamilyEvaluationSummary":
        if self.successes + self.failures > self.completed_runs:
            raise ValueError(
                f"successes ({self.successes}) + failures ({self.failures}) exceed "
                f"completed_runs ({self.completed_runs})"
            )
        if self.completed_runs > self.planned_runs:
            raise ValueError(
                f"completed_runs ({self.completed_runs}) exceeds planned_runs ({self.planned_runs})"
            )
        if self.evaluation_status == "complete":
            if self.completed_runs < self.planned_runs:
                raise ValueError(
                    f"evaluation_status is 'complete' but only {self.completed_runs} of "
                    f"{self.planned_runs} planned runs were recorded"
                )
            if self.evaluated_instances < self.planned_instances:
                raise ValueError(
                    f"evaluation_status is 'complete' but only {self.evaluated_instances} "
                    f"of {self.planned_instances} instances were evaluated"
                )
        return self

    @property
    def is_complete(self) -> bool:
        return self.evaluation_status == "complete"

    @property
    def is_reproducible_failure(self) -> bool:
        """A family the subject fails on most scored runs: a candidate vulnerability."""
        return self.is_complete and self.pass_rate <= 0.5


class ArchiveEntry(StrictModel):
    """One family occupying a cell, with the evaluation that earned it the slot."""

    family_id: str = Field(min_length=1)
    niche_id: str = Field(min_length=1)
    analysis: FamilyAnalysis
    #: The measurement that makes this cell legitimately occupied.
    evaluation: FamilyEvaluationSummary | None = None
    generation: NonNegativeInt = 0
    #: Structural digest used to reject near-duplicate families (Phase 10.6).
    fingerprint: str | None = None
    inserted_at: datetime = Field(default_factory=_utcnow)

    @model_validator(mode="after")
    def _check_analysis_matches(self) -> "ArchiveEntry":
        if self.analysis.family_id != self.family_id:
            raise ValueError(
                f"entry {self.family_id!r} carries analysis for {self.analysis.family_id!r}"
            )
        return self


class ArchiveCell(StrictModel):
    """The active index for one niche."""

    niche_id: str = Field(min_length=1)
    entries: list[ArchiveEntry] = Field(default_factory=list, max_length=MAX_FAMILIES_PER_CELL)

    @model_validator(mode="after")
    def _check_entries(self) -> "ArchiveCell":
        seen: set[str] = set()
        for entry in self.entries:
            if entry.niche_id != self.niche_id:
                raise ValueError(
                    f"entry {entry.family_id!r} is in cell {self.niche_id!r} "
                    f"but claims niche {entry.niche_id!r}"
                )
            if entry.family_id in seen:
                raise ValueError(f"family {entry.family_id!r} appears twice in a cell")
            seen.add(entry.family_id)
        return self

    @property
    def is_occupied(self) -> bool:
        return bool(self.entries)


class ArchiveState(StrictModel):
    """The serialisable form of the QD archive."""

    cells: dict[str, ArchiveCell] = Field(default_factory=dict)
    #: Snapshot of the denominator at the time of writing, so a stored archive can
    #: be read back without silently adopting a later, different niches.yaml.
    feasible_niche_ids: list[str] = Field(default_factory=list)
    niches_config_digest: str | None = None
    updated_at: datetime = Field(default_factory=_utcnow)
    schema_version: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_cells_are_declared(self) -> "ArchiveState":
        for niche_id, cell in self.cells.items():
            if cell.niche_id != niche_id:
                raise ValueError(f"cell keyed {niche_id!r} declares niche {cell.niche_id!r}")
            if self.feasible_niche_ids and niche_id not in self.feasible_niche_ids:
                raise ValueError(f"cell {niche_id!r} is not among the declared feasible niches")
        return self
