"""Metrics at the four levels AutoProbe measures, kept deliberately separate.

* **run**      -- success, error, cost, trajectory.
* **instance** -- pass rate across repetitions, and their stability.
* **family**   -- the experimental unit: pass rate, cross-instance coherence,
                  failure types, cost. A reproducible capability or vulnerability
                  is identified here.
* **niche**    -- a region of the capability map: how many families, coverage,
                  the distribution of family pass rates.

The one rule that must not be softened: a niche pass rate is the **mean of family
pass rates**, never a pool of every run. Pooling weights a five-instance family
above a three-instance one, letting the larger family speak for the whole niche.
"""

from collections import Counter

from autoprobe.schemas.archive import FamilyEvaluationSummary
from autoprobe.schemas.task import TaskFamily
from autoprobe.schemas.trajectory import RunRecord


def instance_pass_rate(runs: list[RunRecord]) -> float | None:
    """Pass rate over scored runs of one instance. None if nothing was scorable."""
    scored = [run for run in runs if run.counts_towards_pass_rate]
    if not scored:
        return None
    return sum(1 for run in scored if run.success) / len(scored)


def agreement(values: list[float]) -> float | None:
    """How consistently a set of rates agree: 1.0 when identical, 0.0 when maximally split.

    Expressed as 1 - 2*mean_absolute_deviation-from-0.5-style spread, computed as
    the complement of twice the mean distance from the mean, which is 0 for a
    50/50 split and 1 for unanimity.
    """
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    spread = sum(abs(value - mean) for value in values) / len(values)
    return max(0.0, 1.0 - 2 * spread)


def summarise_family(
    family: TaskFamily,
    runs: list[RunRecord],
    *,
    niche_id: str,
    runs_per_instance: int,
) -> FamilyEvaluationSummary:
    """Aggregate a family's runs into the summary the archive demands.

    Infrastructure errors are counted separately and excluded from every rate:
    our outage is not the model's incapacity.
    """
    family_runs = [run for run in runs if run.family_id == family.family_id]
    infrastructure = [run for run in family_runs if run.is_infrastructure_error]
    scored = [run for run in family_runs if run.counts_towards_pass_rate]

    by_instance: dict[str, list[RunRecord]] = {}
    for run in scored:
        by_instance.setdefault(run.instance_id, []).append(run)

    rates = {
        instance_id: rate
        for instance_id, instance_runs in by_instance.items()
        if (rate := instance_pass_rate(instance_runs)) is not None
    }

    successes = sum(1 for run in scored if run.success)
    failures = len(scored) - successes
    planned_runs = len(family.instances) * runs_per_instance
    pass_rate = successes / len(scored) if scored else 0.0

    per_instance_run_agreement = [
        value
        for instance_runs in by_instance.values()
        if (value := agreement([1.0 if r.success else 0.0 for r in instance_runs])) is not None
    ]

    evaluated_instances = len(by_instance)
    complete = (
        len(family_runs) >= planned_runs
        and evaluated_instances >= len(family.instances)
        and not infrastructure
    )

    return FamilyEvaluationSummary(
        family_id=family.family_id,
        niche_id=niche_id,
        planned_instances=len(family.instances),
        evaluated_instances=evaluated_instances,
        runs_per_instance=runs_per_instance,
        planned_runs=planned_runs,
        completed_runs=len(family_runs),
        successes=successes,
        failures=failures,
        pass_rate=pass_rate,
        run_consistency=(
            sum(per_instance_run_agreement) / len(per_instance_run_agreement)
            if per_instance_run_agreement
            else None
        ),
        instance_consistency=agreement(list(rates.values())),
        error_counts=dict(
            Counter(run.error_type for run in family_runs if run.error_type is not None)
        ),
        total_cost_usd=sum(run.estimated_cost_usd for run in family_runs),
        evaluation_status="complete" if complete else "incomplete",
        infrastructure_errors=len(infrastructure),
    )


def niche_pass_rate(summaries: list[FamilyEvaluationSummary]) -> float | None:
    """Mean of family pass rates. Never a naive pool of runs -- see module docstring."""
    if not summaries:
        return None
    return sum(summary.pass_rate for summary in summaries) / len(summaries)


def pooled_run_pass_rate(summaries: list[FamilyEvaluationSummary]) -> float | None:
    """The naive pooled rate, for contrast only.

    Reported alongside `niche_pass_rate` so the difference between the two is
    visible rather than a silent modelling choice.
    """
    total_runs = sum(summary.successes + summary.failures for summary in summaries)
    if total_runs == 0:
        return None
    return sum(summary.successes for summary in summaries) / total_runs


def niche_report(summaries: list[FamilyEvaluationSummary]) -> dict:
    """A niche summary that always exposes the families underneath its mean."""
    return {
        "family_count": len(summaries),
        "niche_pass_rate": niche_pass_rate(summaries),
        "pooled_run_pass_rate": pooled_run_pass_rate(summaries),
        "families": [
            {
                "family_id": summary.family_id,
                "pass_rate": summary.pass_rate,
                "completed_runs": summary.completed_runs,
                "is_reproducible_failure": summary.is_reproducible_failure,
            }
            for summary in summaries
        ],
    }
