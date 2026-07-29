"""The quality-diversity archive: validated, evaluated families, filed by niche.

The archive is the map of what has actually been measured, so its admission rules
are strict by design. It refuses:

* a bare `TaskInstance` -- the experimental unit is the family;
* a family still `pending`, or one that was `rejected`;
* a family that fits no declared feasible niche;
* a family whose evaluation is missing or incomplete;
* a family already archived.

It does **not** refuse a family the subject failed. A family that reliably fails is
a reproducible vulnerability, which is a finding rather than a defect.

Coverage counts only feasible niches, taken from configs/niches.yaml. A niche we
cannot yet realise stays visible and uncounted, so coverage never improves just
because we stopped looking.
"""

from typing import Any

from autoprobe.archive.selection import curate_cell, nearest_niches
from autoprobe.schemas.archive import (
    MAX_FAMILIES_PER_CELL,
    ArchiveCell,
    ArchiveEntry,
    ArchiveState,
    FamilyAnalysis,
    FamilyEvaluationSummary,
    NicheCatalog,
)
from autoprobe.schemas.task import TaskFamily


class ArchiveRejection(ValueError):
    """A family was refused admission. The reason is always explicit."""


class QDArchive:
    """Cells keyed by niche id, each holding a bounded index of families."""

    def __init__(self, niches: NicheCatalog, state: ArchiveState | None = None) -> None:
        self.niches = niches
        self.state = state or ArchiveState(feasible_niche_ids=niches.feasible_niche_ids)

    # -- admission ----------------------------------------------------------- #

    def _check_admissible(self, family: Any, evaluation: FamilyEvaluationSummary | None) -> str:
        if not isinstance(family, TaskFamily):
            raise ArchiveRejection(
                f"the archive holds families, not {type(family).__name__}; a single "
                f"instance is never archived on its own"
            )
        if family.validation_status != "accepted":
            raise ArchiveRejection(
                f"family {family.family_id!r} has validation_status "
                f"{family.validation_status!r}; only accepted families may be archived"
            )
        if evaluation is None:
            raise ArchiveRejection(
                f"family {family.family_id!r} has no evaluation summary; a niche may "
                f"only be occupied by something that was measured"
            )
        if evaluation.family_id != family.family_id:
            raise ArchiveRejection(
                f"evaluation is for {evaluation.family_id!r}, not {family.family_id!r}"
            )
        if not evaluation.is_complete:
            raise ArchiveRejection(
                f"family {family.family_id!r} has evaluation_status "
                f"{evaluation.evaluation_status!r}; only a complete evaluation may be archived"
            )

        niche_id = evaluation.niche_id
        if niche_id not in self.niches.feasible_niche_ids:
            raise ArchiveRejection(
                f"niche {niche_id!r} is not a declared feasible niche; "
                f"feasible niches are {self.niches.feasible_niche_ids}"
            )
        if not self.niches.get(niche_id).matches(family.semantic_descriptors):
            raise ArchiveRejection(
                f"family {family.family_id!r} does not satisfy niche {niche_id!r}"
            )
        if self.contains(family.family_id):
            raise ArchiveRejection(f"family {family.family_id!r} is already archived")
        return niche_id

    def insert_family(
        self,
        family: TaskFamily,
        evaluation: FamilyEvaluationSummary,
        *,
        analysis: FamilyAnalysis | None = None,
        fingerprint: str | None = None,
    ) -> ArchiveEntry:
        """Admit a validated, evaluated family into its niche."""
        niche_id = self._check_admissible(family, evaluation)

        entry = ArchiveEntry(
            family_id=family.family_id,
            niche_id=niche_id,
            analysis=analysis or _analysis_from(evaluation),
            evaluation=evaluation,
            generation=family.provenance.generation,
            fingerprint=fingerprint,
        )
        cell = self.state.cells.get(niche_id) or ArchiveCell(niche_id=niche_id)
        # The cap is on the active index only; the raw runs are never dropped.
        entries = curate_cell([*cell.entries, entry], MAX_FAMILIES_PER_CELL)
        self.state.cells[niche_id] = ArchiveCell(niche_id=niche_id, entries=entries)
        return entry

    def nearest_niches(self, niche_id: str, count: int = 3) -> list[str]:
        """Feasible niches closest to this one, by required descriptors."""
        return nearest_niches(self.niches, niche_id, count)

    # -- reading -------------------------------------------------------------- #

    def contains(self, family_id: str) -> bool:
        return any(
            entry.family_id == family_id
            for cell in self.state.cells.values()
            for entry in cell.entries
        )

    def get_cell(self, niche_id: str) -> ArchiveCell:
        return self.state.cells.get(niche_id) or ArchiveCell(niche_id=niche_id)

    def families_in_niche(self, niche_id: str) -> list[ArchiveEntry]:
        return list(self.get_cell(niche_id).entries)

    def occupied_niches(self) -> list[str]:
        return sorted(
            niche_id
            for niche_id, cell in self.state.cells.items()
            if cell.is_occupied and niche_id in self.niches.feasible_niche_ids
        )

    def empty_niches(self) -> list[str]:
        occupied = set(self.occupied_niches())
        return [n for n in self.niches.feasible_niche_ids if n not in occupied]

    def coverage(self) -> float:
        """Occupied feasible niches over feasible niches. Denominator from config."""
        total = len(self.niches.feasible_niche_ids)
        if total == 0:
            return 0.0
        return len(self.occupied_niches()) / total

    def niche_pass_rate(self, niche_id: str) -> float | None:
        """Mean of the family pass rates -- never a naive pool of all runs.

        Pooling runs would weight a five-instance family above a three-instance one
        and let a large family's result stand for the whole niche.
        """
        rates = [
            entry.evaluation.pass_rate
            for entry in self.families_in_niche(niche_id)
            if entry.evaluation is not None
        ]
        if not rates:
            return None
        return sum(rates) / len(rates)

    def family_pass_rates(self, niche_id: str) -> list[dict[str, Any]]:
        """Per-family detail, so a niche mean can never hide heterogeneity."""
        return [
            {
                "family_id": entry.family_id,
                "pass_rate": entry.evaluation.pass_rate if entry.evaluation else None,
                "adapter": entry.analysis.family_id,
                "runs": entry.evaluation.completed_runs if entry.evaluation else 0,
            }
            for entry in self.families_in_niche(niche_id)
        ]

    def total_families(self) -> int:
        return sum(len(cell.entries) for cell in self.state.cells.values())

    # -- persistence ---------------------------------------------------------- #

    def serialize(self) -> ArchiveState:
        self.state.feasible_niche_ids = self.niches.feasible_niche_ids
        return self.state

    @classmethod
    def deserialize(cls, state: ArchiveState, niches: NicheCatalog) -> "QDArchive":
        return cls(niches, state)


def _analysis_from(evaluation: FamilyEvaluationSummary) -> FamilyAnalysis:
    """Derive the archive's analysis view from the measured summary."""
    dominant = None
    if evaluation.error_counts:
        dominant = max(evaluation.error_counts.items(), key=lambda item: item[1])[0]
    return FamilyAnalysis(
        family_id=evaluation.family_id,
        n_instances=evaluation.evaluated_instances,
        n_runs=evaluation.completed_runs,
        n_infrastructure_errors=evaluation.infrastructure_errors,
        pass_rate=evaluation.pass_rate,
        mean_score=evaluation.pass_rate,
        run_consistency=evaluation.run_consistency,
        instance_consistency=evaluation.instance_consistency,
        is_reproducible_failure=evaluation.is_reproducible_failure,
        dominant_error_type=dominant,
    )
