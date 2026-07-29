"""Picking an experiment back up exactly where it stopped.

The rule that governs all of this: **the ledgers on disk are the truth**. What was
already done is read back from families.jsonl and runs.jsonl, never inferred from
a counter, because a counter can claim work that was never finished while an
append-only ledger cannot.

What genuinely cannot be recovered from the ledgers is the random state and the
spend. Both live in the checkpoint, which is why the checkpoint is written after
every turn rather than at the end.
"""

import random
from dataclasses import dataclass, field

from autoprobe.archive.qd_archive import QDArchive
from autoprobe.evaluation.budget import BudgetLedger
from autoprobe.schemas.archive import NicheCatalog
from autoprobe.schemas.experiment import PricingTable
from autoprobe.schemas.task import TaskFamily
from autoprobe.storage.checkpoint import Checkpoint
from autoprobe.storage.repository import ExperimentRepository


@dataclass
class ResumedState:
    """Everything the runner needs to continue as if it had never stopped."""

    archive: QDArchive
    families: dict[str, TaskFamily] = field(default_factory=dict)
    completed_runs: set[tuple[str, str, int]] = field(default_factory=set)
    checkpoint: Checkpoint | None = None
    rng: random.Random = field(default_factory=random.Random)
    ledger: BudgetLedger | None = None
    iterations_done: int = 0
    accepted_families: int = 0
    rejected_families: int = 0
    generator_attempts: int = 0

    @property
    def is_fresh(self) -> bool:
        return self.checkpoint is None


def restore(
    repository: ExperimentRepository,
    niches: NicheCatalog,
    *,
    strategy_name: str,
    seed: int,
    pricing: PricingTable | None = None,
    max_total_cost_usd: float = 0.0,
    initial_archive: QDArchive | None = None,
    initial_families: list[TaskFamily] | None = None,
) -> ResumedState:
    """Rebuild the running state of an experiment from what is on disk."""
    checkpoint = repository.load_checkpoint()

    stored = repository.load_archive()
    if stored is not None:
        archive = QDArchive.deserialize(stored, niches)
    elif initial_archive is not None:
        archive = initial_archive
    else:
        archive = QDArchive(niches)

    # The archive stores family *ids*. The families themselves must be supplied,
    # or the scientist is offered no parents, the novelty check compares against
    # nothing, and the Novelty strategy -- whose whole mechanism is choosing
    # parents by distance -- has nothing to choose between.
    generated = {family.family_id: family for family in repository.load_families()}
    families = {family.family_id: family for family in (initial_families or [])}
    families.update(generated)

    # Derived, never mirrored: the run ledger is written one record at a time and
    # cannot claim a run it did not finish.
    completed = repository.completed_run_keys()

    if checkpoint is not None:
        rng = checkpoint.rng()
    else:
        from autoprobe.exploration import seeded_rng

        rng = seeded_rng(seed, strategy_name)

    ledger = None
    if pricing is not None:
        ledger = BudgetLedger.load(
            repository.budget_path,
            pricing,
            max_total_cost_usd,
            experiment_id=repository.experiment_id,
        )

    return ResumedState(
        archive=archive,
        families=families,
        completed_runs=completed,
        checkpoint=checkpoint,
        rng=rng,
        ledger=ledger,
        iterations_done=checkpoint.iteration if checkpoint else 0,
        # Seed families are shared and belong to no strategy, so they never count
        # towards this strategy's target. Only what it generated does.
        accepted_families=checkpoint.accepted_families if checkpoint else len(generated),
        rejected_families=checkpoint.rejected_families if checkpoint else 0,
        generator_attempts=checkpoint.generator_attempts if checkpoint else 0,
    )


def build_checkpoint(
    experiment_id: str,
    strategy_name: str,
    state: ResumedState,
    rng: random.Random,
) -> Checkpoint:
    """The resume point after a turn. Carries what the ledgers cannot."""
    return Checkpoint(
        experiment_id=experiment_id,
        strategy=strategy_name,
        iteration=state.iterations_done,
        generator_attempts=state.generator_attempts,
        accepted_families=state.accepted_families,
        rejected_families=state.rejected_families,
        subject_trajectories=len(state.completed_runs),
        spent_usd=state.ledger.state.spent_usd if state.ledger else 0.0,
    ).with_rng(rng)
