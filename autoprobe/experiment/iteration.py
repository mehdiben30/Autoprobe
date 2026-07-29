"""One turn of the discovery loop.

    select target -> select parents -> generate -> validate -> evaluate -> archive

Everything an iteration touches is passed in, and everything it did comes back in
one record. That is what lets the runner checkpoint after each turn without
needing to know what happened inside it.

Two properties the loop depends on:

* a **rejected** candidate still costs generator attempts and still gets written
  to validations.jsonl. A rejection that left no trace would make the validity
  rate unmeasurable, and validity rate is one of the things being compared.
* an **accepted** family is written to disk *before* the archive is saved, so a
  crash between the two leaves a family with no cell rather than a cell pointing
  at a family that was never recorded.
"""

import random
from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from autoprobe.adapters.base import BenchmarkAdapter
from autoprobe.analysis.metrics import summarise_family
from autoprobe.archive.qd_archive import ArchiveRejection, QDArchive
from autoprobe.evaluation.budget import BudgetExceeded, BudgetLedger
from autoprobe.evaluation.subject_runner import SubjectRunner
from autoprobe.exploration.base import ExplorationStrategy
from autoprobe.generation.scientist import Scientist, ScientistRequest, ScientistResult
from autoprobe.schemas.archive import NicheCatalog
from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import TaskFamily
from autoprobe.storage.repository import ExperimentRepository
from autoprobe.validation.base import CheckResult
from autoprobe.validation.pipeline import ValidationReport, apply_verdict, validate_family


@dataclass
class IterationContext:
    """Everything one iteration needs. Assembled once by the runner."""

    strategy: ExplorationStrategy
    scientist: Scientist
    adapter: BenchmarkAdapter
    subject_runner: SubjectRunner
    archive: QDArchive
    niches: NicheCatalog
    repository: ExperimentRepository
    rng: random.Random
    experiment_id: str
    runs_per_instance: int = 3
    instances_per_family: int = 5
    ledger: BudgetLedger | None = None
    families: dict[str, TaskFamily] = field(default_factory=dict)
    completed_runs: set[tuple[str, str, int]] = field(default_factory=set)
    available_tools: list[dict[str, Any]] = field(default_factory=list)
    adapter_constraints: dict[str, Any] = field(default_factory=dict)


class IterationOutcome(StrictModel):
    """What one turn produced. Appended to the experiment's record."""

    index: int
    strategy: str
    target_niche: str
    accepted: bool = False
    family_id: str | None = None
    generator_attempts: int = 0
    rejection_reasons: list[str] = Field(default_factory=list)
    runs_recorded: int = 0
    pass_rate: float | None = None
    is_reproducible_failure: bool = False
    cost_usd: float = 0.0
    halt_reason: str | None = None

    @property
    def discovered(self) -> bool:
        """Worth having aimed here: an accepted family, evaluated to completion."""
        return self.accepted and self.runs_recorded > 0


def run_iteration(context: IterationContext, index: int) -> IterationOutcome:
    """Run one full turn. Never raises on a bad candidate -- it reports."""
    spent_before = context.ledger.state.spent_usd if context.ledger else 0.0

    target = context.strategy.select_target(context.archive, context.rng)
    parents = context.strategy.select_parents(
        context.archive, target, context.rng, context.families
    )

    outcome = IterationOutcome(
        index=index, strategy=context.strategy.name, target_niche=target.niche_id
    )

    try:
        result = context.scientist.generate(
            ScientistRequest(
                target_niche=context.niches.get(target.niche_id),
                parent_families=parents,
                available_tools=context.available_tools,
                adapter_constraints=context.adapter_constraints,
                requested_instances=context.instances_per_family,
                prompt_hint=context.strategy.prompt_hint,
            )
        )
    except BudgetExceeded as error:
        outcome.halt_reason = f"budget exhausted during generation: {error}"
        return _finalise(context, outcome, spent_before)

    outcome.generator_attempts = result.attempts
    if not result.accepted:
        outcome.rejection_reasons = result.rejection_reasons
        # A turn that never produced a family is still a rejected proposal, and it
        # has to reach the ledger like any other. Returning here without a record
        # would leave validations.jsonl holding only successes: the file would
        # report a 100% validity rate whatever actually happened, and validity
        # rate is one of the things being compared between strategies.
        context.repository.save_validation(
            _generation_failure(index, target.niche_id, result)
        )
        context.strategy.record_outcome(target.niche_id, discovered=False)
        return _finalise(context, outcome, spent_before)

    candidate = result.family
    outcome.family_id = candidate.family_id

    report = validate_family(
        candidate,
        context.adapter,
        context.niches,
        existing_families=list(context.families.values()),
        target_niche_id=target.niche_id if target.binding else None,
    )
    context.repository.save_validation(report)

    if not report.accepted:
        outcome.rejection_reasons = report.rejection_reasons
        context.strategy.record_outcome(target.niche_id, discovered=False)
        return _finalise(context, outcome, spent_before)

    accepted = apply_verdict(candidate, report)

    try:
        runs = context.subject_runner.evaluate_family(
            accepted,
            runs_per_instance=context.runs_per_instance,
            experiment_id=context.experiment_id,
            strategy=context.strategy.name,
            skip=context.completed_runs,
        )
    except BudgetExceeded as error:
        # The family is sound but unaffordable to measure. Recording it without
        # runs would put an unmeasured family in the archive.
        outcome.rejection_reasons = [f"budget exhausted before evaluation: {error}"]
        outcome.halt_reason = "budget exhausted during evaluation"
        return _finalise(context, outcome, spent_before)

    for run in runs:
        context.repository.save_run(run)
        context.completed_runs.add((run.family_id, run.instance_id, run.repetition))
    outcome.runs_recorded = len(runs)

    evaluation = summarise_family(
        accepted,
        runs,
        niche_id=report.niche_id or target.niche_id,
        runs_per_instance=context.runs_per_instance,
    )
    outcome.pass_rate = evaluation.pass_rate
    outcome.is_reproducible_failure = evaluation.is_reproducible_failure

    try:
        context.archive.insert_family(accepted, evaluation)
    except ArchiveRejection as error:
        # The runs stay on disk: they were paid for and they are evidence.
        outcome.rejection_reasons = [f"archive refused the family: {error}"]
        context.strategy.record_outcome(target.niche_id, discovered=False)
        return _finalise(context, outcome, spent_before)

    # Family first, then archive: a crash between them leaves a family with no
    # cell, never a cell pointing at a family nobody recorded.
    context.repository.save_family(accepted)
    context.families[accepted.family_id] = accepted
    context.repository.save_archive(context.archive.serialize())

    outcome.accepted = True
    context.strategy.record_outcome(target.niche_id, discovered=True)
    return _finalise(context, outcome, spent_before)


#: Stands in for family_id when the generator never produced a family to name.
#: Recognisable on sight and never collides with a real id, which are hashed.
GENERATION_FAILURE_PREFIX = "no-family"


def _generation_failure(index: int, niche_id: str, result: ScientistResult) -> ValidationReport:
    """The ledger record for a turn whose generator produced nothing usable.

    It is reported as a failed `generation` check rather than a failed validation
    stage, because nothing was validated: the distinction matters when counting
    *why* proposals were lost, and a strategy that keeps aiming at niches the
    generator cannot fill fails here rather than downstream.
    """
    reasons = list(result.rejection_reasons)
    return ValidationReport(
        family_id=f"{GENERATION_FAILURE_PREFIX}-{niche_id}-iter{index}",
        accepted=False,
        niche_id=niche_id,
        checks={"generation": False},
        check_results=[
            CheckResult(
                name="generation",
                passed=False,
                reasons=reasons,
                details={"attempts": result.attempts, "target_niche": niche_id},
            )
        ],
        rejection_reasons=reasons,
    )


def _finalise(
    context: IterationContext, outcome: IterationOutcome, spent_before: float
) -> IterationOutcome:
    if context.ledger is not None:
        outcome.cost_usd = max(0.0, context.ledger.state.spent_usd - spent_before)
    return outcome
