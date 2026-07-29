"""10.7 The pipeline: run every stage, produce one verdict.

Stages run in order of cost. Schema and cohesion are free; the oracle stage
actually executes trajectories, so it runs after the cheap checks have had their
chance to reject.

Every stage runs regardless of earlier failures. A generator that gets one reason
per attempt needs one attempt per problem; giving it all of them at once is both
cheaper and more likely to converge.
"""

from pydantic import Field

from autoprobe.adapters.base import BenchmarkAdapter
from autoprobe.schemas.archive import NicheCatalog
from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import TaskFamily
from autoprobe.validation.base import CheckResult
from autoprobe.validation.cohesion import check_cohesion
from autoprobe.validation.environment import check_environment
from autoprobe.validation.niche import check_niche
from autoprobe.validation.novelty import check_novelty
from autoprobe.validation.oracle import check_oracles
from autoprobe.validation.schema import check_schema
from autoprobe.validation.scorability import check_scorability

#: How many reasons to put in front of the generator. All of them are recorded.
MAX_FEEDBACK_REASONS = 6


class ValidationReport(StrictModel):
    """The verdict on one family, and everything behind it."""

    family_id: str = Field(min_length=1)
    accepted: bool
    niche_id: str | None = None
    checks: dict[str, bool] = Field(default_factory=dict)
    check_results: list[CheckResult] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    feedback_for_scientist: str | None = None

    @property
    def failed_checks(self) -> list[str]:
        return sorted(name for name, passed in self.checks.items() if not passed)


def validate_family(
    family: TaskFamily,
    adapter: BenchmarkAdapter,
    niches: NicheCatalog,
    *,
    existing_families: list[TaskFamily] | None = None,
    target_niche_id: str | None = None,
) -> ValidationReport:
    """Run the whole pipeline. Never raises on a bad family -- it reports."""
    results = [
        check_schema(family),
        check_cohesion(family),
        check_environment(family, adapter),
        check_niche(family, niches, target_niche_id),
        # Before the oracle is executed: an oracle can accept its own reference
        # trajectory and still be unmeasurable, because "accepts one correct
        # answer" and "rejects every other correct answer" are both true of a
        # free-text argument. Cheap, and it saves the oracle stage the work.
        check_scorability(family),
        check_oracles(family, adapter),
        check_novelty(family, existing_families or []),
    ]

    niche_result = next(result for result in results if result.name == "niche")
    niche_id = niche_result.details.get("niche_id")
    reasons = [reason for result in results for reason in result.reasons]
    accepted = all(result.passed for result in results)

    return ValidationReport(
        family_id=family.family_id,
        accepted=accepted,
        # Recorded even on rejection: knowing where a refused family would have
        # landed is what makes the rejection diagnosable.
        niche_id=niche_id,
        checks={result.name: result.passed for result in results},
        check_results=results,
        rejection_reasons=reasons,
        feedback_for_scientist=(None if accepted else "; ".join(reasons[:MAX_FEEDBACK_REASONS])),
    )


def apply_verdict(family: TaskFamily, report: ValidationReport) -> TaskFamily:
    """Stamp the family with its verdict. Never mutates the input."""
    return family.model_copy(
        update={"validation_status": "accepted" if report.accepted else "rejected"}
    )
