"""The discovery loop.

    while budget allows and limits allow:
        target   = strategy.select_target(archive, rng)
        parents  = strategy.select_parents(archive, target, rng)
        candidate = scientist.generate(target, parents)
        validation = validator.validate(candidate, archive)
        save validation
        if rejected: record, checkpoint, continue
        runs = subject.evaluate_family(candidate)
        archive.insert(candidate, summarise(runs))
        save family, runs, archive
        checkpoint

A checkpoint is written after **every** turn, accepted or rejected. Checkpointing
only on success would make a crash during a rejection replay the whole rejected
stretch -- and rejections are the cheap-to-repeat part only until they involve a
paid generator call.

The loop stops on the first limit that binds, and says which one. "It finished"
and "it ran out of money" produce very different archives, and a comparison that
cannot tell them apart is not a comparison.
"""

import random
from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from autoprobe.adapters.base import BenchmarkAdapter
from autoprobe.archive.qd_archive import QDArchive
from autoprobe.evaluation.budget import BudgetLedger
from autoprobe.evaluation.subject_runner import SubjectRunner
from autoprobe.experiment.iteration import IterationContext, IterationOutcome, run_iteration
from autoprobe.experiment.resume import ResumedState, build_checkpoint, restore
from autoprobe.exploration.base import ExplorationStrategy
from autoprobe.generation.scientist import Scientist
from autoprobe.schemas.archive import NicheCatalog
from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.experiment import ExperimentConfig
from autoprobe.schemas.task import TaskFamily
from autoprobe.storage.repository import ExperimentRepository

#: Why the loop stopped. Reported, never inferred.
HALT_TARGET_REACHED = "target_accepted_families reached"
HALT_ATTEMPTS = "max_generator_attempts exhausted"
HALT_BUDGET = "budget exhausted"
HALT_TRAJECTORIES = "max_subject_trajectories reached"


class ExperimentSummary(StrictModel):
    """What a whole run produced."""

    experiment_id: str
    strategy: str
    iterations: int = 0
    accepted_families: int = 0
    rejected_families: int = 0
    generator_attempts: int = 0
    subject_trajectories: int = 0
    reproducible_failures: int = 0
    total_cost_usd: float = 0.0
    coverage: float = 0.0
    occupied_niches: list[str] = Field(default_factory=list)
    empty_niches: list[str] = Field(default_factory=list)
    halt_reason: str = ""
    outcomes: list[IterationOutcome] = Field(default_factory=list)

    @property
    def validity_rate(self) -> float | None:
        """Accepted families over families proposed."""
        proposed = self.accepted_families + self.rejected_families
        return self.accepted_families / proposed if proposed else None


@dataclass
class ExperimentRunner:
    """Drives one strategy to its limits, checkpointing after every turn."""

    config: ExperimentConfig
    strategy: ExplorationStrategy
    scientist: Scientist
    adapter: BenchmarkAdapter
    subject_runner: SubjectRunner
    niches: NicheCatalog
    repository: ExperimentRepository
    state: ResumedState
    available_tools: list[dict[str, Any]] = field(default_factory=list)
    adapter_constraints: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def resume(
        cls,
        config: ExperimentConfig,
        strategy: ExplorationStrategy,
        scientist: Scientist,
        adapter: BenchmarkAdapter,
        subject_runner: SubjectRunner,
        niches: NicheCatalog,
        repository: ExperimentRepository,
        *,
        initial_archive: QDArchive | None = None,
        initial_families: list[TaskFamily] | None = None,
        ledger: BudgetLedger | None = None,
        **extra: Any,
    ) -> "ExperimentRunner":
        """Build a runner continuing whatever is already on disk."""
        state = restore(
            repository,
            niches,
            strategy_name=strategy.name,
            seed=config.seed,
            initial_archive=initial_archive,
            initial_families=initial_families,
        )
        if ledger is not None:
            state.ledger = ledger
        return cls(
            config=config,
            strategy=strategy,
            scientist=scientist,
            adapter=adapter,
            subject_runner=subject_runner,
            niches=niches,
            repository=repository,
            state=state,
            **extra,
        )

    # -- limits ---------------------------------------------------------------- #

    def halt_reason(self) -> str | None:
        """The first binding limit, or None if the loop may continue."""
        if self.state.accepted_families >= self.config.target_accepted_families:
            return HALT_TARGET_REACHED
        if self.state.generator_attempts >= self.config.max_generator_attempts:
            return HALT_ATTEMPTS

        budget = self.config.budget
        if (
            budget.max_subject_trajectories is not None
            and len(self.state.completed_runs) >= budget.max_subject_trajectories
        ):
            return HALT_TRAJECTORIES
        if self.state.ledger is not None and self.state.ledger.exhausted:
            return HALT_BUDGET
        return None

    # -- the loop -------------------------------------------------------------- #

    def run(self, max_iterations: int | None = None) -> ExperimentSummary:
        outcomes: list[IterationOutcome] = []
        halt = self.halt_reason()
        turns = 0

        while halt is None:
            if max_iterations is not None and turns >= max_iterations:
                halt = "max_iterations reached"
                break

            outcome = run_iteration(self._context(), self.state.iterations_done + 1)
            outcomes.append(outcome)
            turns += 1

            self.state.iterations_done += 1
            self.state.generator_attempts += max(1, outcome.generator_attempts)
            if outcome.accepted:
                self.state.accepted_families += 1
            else:
                self.state.rejected_families += 1

            # The turn's own record, written before the checkpoint that summarises
            # it. A counter can say nine proposals were lost; only this says which
            # niche they were aimed at and why each one died.
            self.repository.save_outcome(outcome)

            # After every turn, accepted or not: a rejection that has to be replayed
            # costs a paid generator call to re-derive.
            self._checkpoint()

            if outcome.halt_reason:
                halt = outcome.halt_reason
                break
            halt = self.halt_reason()

        return self._summarise(outcomes, halt or "")

    # -- internals ------------------------------------------------------------- #

    def _context(self) -> IterationContext:
        return IterationContext(
            strategy=self.strategy,
            scientist=self.scientist,
            adapter=self.adapter,
            subject_runner=self.subject_runner,
            archive=self.state.archive,
            niches=self.niches,
            repository=self.repository,
            rng=self.state.rng,
            experiment_id=self.repository.experiment_id,
            runs_per_instance=self.config.runs_per_instance,
            instances_per_family=self.config.instances_per_family,
            ledger=self.state.ledger,
            families=self.state.families,
            completed_runs=self.state.completed_runs,
            available_tools=self.available_tools,
            adapter_constraints=self.adapter_constraints,
        )

    def _checkpoint(self) -> None:
        self.repository.save_checkpoint(
            build_checkpoint(
                self.repository.experiment_id, self.strategy.name, self.state, self.state.rng
            )
        )
        if self.state.ledger is not None:
            self.state.ledger.save(self.repository.budget_path)

    def _summarise(self, outcomes: list[IterationOutcome], halt: str) -> ExperimentSummary:
        archive = self.state.archive
        return ExperimentSummary(
            experiment_id=self.repository.experiment_id,
            strategy=self.strategy.name,
            iterations=self.state.iterations_done,
            accepted_families=self.state.accepted_families,
            rejected_families=self.state.rejected_families,
            generator_attempts=self.state.generator_attempts,
            subject_trajectories=len(self.state.completed_runs),
            reproducible_failures=sum(1 for outcome in outcomes if outcome.is_reproducible_failure),
            total_cost_usd=(self.state.ledger.state.spent_usd if self.state.ledger else 0.0),
            coverage=archive.coverage(),
            occupied_niches=archive.occupied_niches(),
            empty_niches=archive.empty_niches(),
            halt_reason=halt,
            outcomes=outcomes,
        )


def seeded_runner_rng(seed: int, strategy_name: str) -> random.Random:
    from autoprobe.exploration import seeded_rng

    return seeded_rng(seed, strategy_name)
