"""Aggregating replicated runs, with the replicate as the statistical unit.

The one rule that governs this module: **a replicate is one observation.** Five
runs of 270 trajectories give five observations per strategy, not 1,350. Treating
trajectories as independent samples would shrink every interval by a factor of
sixteen and turn noise into significance, so no function here ever takes a
trajectory count as an n.

Differences between strategies are computed **within a replicate**, because all
three arms share that replicate's seed. Pairing cancels the seed; comparing
means across unmatched runs leaves it inside the difference.

Five replicates is a small sample. The bootstrap interval below is reported so
the spread is visible, not so a claim can be made from it -- with n=5 it is wide,
unstable, and not a significance test. Nothing in this module decides whether a
difference is real.
"""

import csv
import json
import random
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from autoprobe.analysis.errors import AMBIGUOUS, MEASUREMENT, SUBJECT, profile_runs
from autoprobe.schemas.task import TaskFamily
from autoprobe.schemas.trajectory import RunRecord

#: The metrics the comparison is about. Order is the order they are reported in.
PRIMARY_METRICS = (
    "final_coverage",
    "coverage_per_dollar",
    "validity_rate",
    "subject_errors_per_100_trajectories",
    "reproducible_vulnerabilities_per_dollar",
)

#: Reported alongside, because they explain the primary ones rather than compete.
SECONDARY_METRICS = (
    "accepted_families",
    "generator_attempts",
    "turns",
    "trajectories",
    "subject_errors",
    "measurement_artefacts",
    "ambiguous_failures",
    "reproducible_vulnerabilities",
    "input_tokens",
    "output_tokens",
    "total_cost_usd",
)


@dataclass
class RunMetrics:
    """Everything measured for one ``(replicate, strategy)`` run."""

    replicate_id: int
    replicate_seed: int
    strategy: str
    stop_reason: str = ""

    turns: int = 0
    generator_attempts: int = 0
    accepted_families: int = 0
    rejected_families: int = 0
    validity_rate: float = 0.0
    final_coverage: float = 0.0
    trajectories: int = 0

    subject_errors: int = 0
    measurement_artefacts: int = 0
    ambiguous_failures: int = 0
    infrastructure_errors: int = 0
    reproducible_vulnerabilities: int = 0

    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0

    #: Coverage after each turn, and coverage against cumulative spend. Kept per
    #: run so the mean curve can be drawn with its spread rather than smoothed.
    coverage_by_turn: list[float] = field(default_factory=list)
    cost_by_turn: list[float] = field(default_factory=list)

    @property
    def coverage_per_dollar(self) -> float:
        return self.final_coverage / self.total_cost_usd if self.total_cost_usd > 0 else 0.0

    @property
    def subject_errors_per_100_trajectories(self) -> float:
        return 100 * self.subject_errors / self.trajectories if self.trajectories else 0.0

    @property
    def reproducible_vulnerabilities_per_dollar(self) -> float:
        if self.total_cost_usd <= 0:
            return 0.0
        return self.reproducible_vulnerabilities / self.total_cost_usd

    def value(self, metric: str) -> float:
        return float(getattr(self, metric))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for derived in (
            "coverage_per_dollar",
            "subject_errors_per_100_trajectories",
            "reproducible_vulnerabilities_per_dollar",
        ):
            payload[derived] = getattr(self, derived)
        return payload


def collect_run(directory: str | Path, niche_count: int) -> RunMetrics:
    """Read one run directory into its metrics. Everything comes off the ledgers."""
    from autoprobe.experiment.iteration import IterationOutcome

    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    budget = json.loads((directory / "budget.json").read_text(encoding="utf-8"))

    outcomes = [
        IterationOutcome.model_validate_json(line)
        for line in (directory / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    runs = [
        RunRecord.model_validate_json(line)
        for line in (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    instances = {
        instance.instance_id: instance
        for line in (directory / "families.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for instance in TaskFamily.model_validate_json(line).instances
    }

    profile = profile_runs(runs, instances)
    attribution = profile.by_attribution

    # Coverage after each turn, rebuilt from the niches occupied so far. The
    # archive only stores its final state, so the curve has to be replayed.
    occupied: set[str] = set()
    coverage_by_turn: list[float] = []
    cost_by_turn: list[float] = []
    running_cost = 0.0
    for outcome in outcomes:
        if outcome.accepted:
            occupied.add(outcome.target_niche)
        running_cost += outcome.cost_usd
        coverage_by_turn.append(len(occupied) / niche_count if niche_count else 0.0)
        cost_by_turn.append(running_cost)

    accepted = int(summary.get("accepted_families", 0))
    rejected = int(summary.get("rejected_families", 0))
    proposed = accepted + rejected

    return RunMetrics(
        replicate_id=int(summary["replicate_id"]),
        replicate_seed=int(summary["replicate_seed"]),
        strategy=str(summary["strategy"]),
        stop_reason=str(summary.get("halt_reason", "")),
        turns=len(outcomes),
        generator_attempts=int(summary.get("generator_attempts", 0)),
        accepted_families=accepted,
        rejected_families=rejected,
        validity_rate=accepted / proposed if proposed else 0.0,
        final_coverage=float(summary.get("coverage", 0.0)),
        trajectories=len(runs),
        subject_errors=attribution.get(SUBJECT, 0),
        measurement_artefacts=attribution.get(MEASUREMENT, 0),
        ambiguous_failures=attribution.get(AMBIGUOUS, 0),
        infrastructure_errors=sum(1 for run in runs if run.is_infrastructure_error),
        reproducible_vulnerabilities=sum(
            1 for outcome in outcomes if outcome.is_reproducible_failure
        ),
        input_tokens=int(budget.get("input_tokens", 0)),
        output_tokens=int(budget.get("output_tokens", 0)),
        total_cost_usd=float(budget.get("spent_usd", 0.0)),
        coverage_by_turn=coverage_by_turn,
        cost_by_turn=cost_by_turn,
    )


@dataclass
class Distribution:
    """One metric for one strategy, across its replicates."""

    strategy: str
    metric: str
    values: list[float]
    replicate_ids: list[int]

    @property
    def n(self) -> int:
        """Replicates, never trajectories. The whole point of this module."""
        return len(self.values)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.values) if self.values else 0.0

    @property
    def stdev(self) -> float | None:
        """Sample standard deviation. None below two replicates, where it is undefined."""
        return statistics.stdev(self.values) if len(self.values) > 1 else None

    @property
    def median(self) -> float:
        return statistics.median(self.values) if self.values else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "metric": self.metric,
            "n_replicates": self.n,
            "values": self.values,
            "replicate_ids": self.replicate_ids,
            "mean": self.mean,
            "stdev": self.stdev,
            "median": self.median,
            "min": min(self.values) if self.values else 0.0,
            "max": max(self.values) if self.values else 0.0,
        }


@dataclass
class PairedDifference:
    """``treatment - baseline`` within each replicate, where the seed cancels."""

    metric: str
    treatment: str
    baseline: str
    differences: list[float]
    replicate_ids: list[int]

    @property
    def n(self) -> int:
        return len(self.differences)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.differences) if self.differences else 0.0

    @property
    def stdev(self) -> float | None:
        return statistics.stdev(self.differences) if len(self.differences) > 1 else None

    @property
    def wins(self) -> int:
        return sum(1 for d in self.differences if d > 0)

    def bootstrap_interval(self, *, resamples: int = 10000, seed: int = 0) -> tuple[float, float]:
        """A percentile bootstrap interval. Exploratory only.

        With five replicates this is wide and unstable, and it is not a
        significance test: an interval excluding zero at n=5 is a suggestion to
        run more replicates, not a result.
        """
        if len(self.differences) < 2:
            return (self.mean, self.mean)
        rng = random.Random(seed)
        means = []
        for _ in range(resamples):
            sample = [rng.choice(self.differences) for _ in self.differences]
            means.append(statistics.fmean(sample))
        means.sort()
        low = means[int(0.025 * len(means))]
        high = means[min(int(0.975 * len(means)), len(means) - 1)]
        return (low, high)

    def to_dict(self, *, bootstrap: bool = True) -> dict[str, Any]:
        payload = {
            "metric": self.metric,
            "comparison": f"{self.treatment} - {self.baseline}",
            "n_replicates": self.n,
            "differences": self.differences,
            "replicate_ids": self.replicate_ids,
            "mean": self.mean,
            "stdev": self.stdev,
            "replicates_favouring_treatment": self.wins,
        }
        if bootstrap and self.n >= 2:
            low, high = self.bootstrap_interval()
            payload["bootstrap_95_ci"] = [low, high]
            payload["bootstrap_note"] = (
                f"exploratory only: {self.n} replicates give very limited power, and this "
                f"interval is not a significance test"
            )
        return payload


def distributions(runs: list[RunMetrics], metrics: tuple[str, ...]) -> list[Distribution]:
    """One distribution per (strategy, metric), ordered by replicate id."""
    out: list[Distribution] = []
    for strategy in sorted({run.strategy for run in runs}):
        rows = sorted(
            (run for run in runs if run.strategy == strategy), key=lambda r: r.replicate_id
        )
        for metric in metrics:
            out.append(
                Distribution(
                    strategy=strategy,
                    metric=metric,
                    values=[row.value(metric) for row in rows],
                    replicate_ids=[row.replicate_id for row in rows],
                )
            )
    return out


def paired_differences(
    runs: list[RunMetrics], treatment: str, baseline: str, metrics: tuple[str, ...]
) -> list[PairedDifference]:
    """Differences taken inside each replicate, dropping replicates missing an arm.

    A replicate where one arm did not complete cannot be differenced, and filling
    it in with the other arms' mean would invent an observation.
    """
    by_replicate: dict[int, dict[str, RunMetrics]] = {}
    for run in runs:
        by_replicate.setdefault(run.replicate_id, {})[run.strategy] = run

    matched = sorted(
        replicate
        for replicate, arms in by_replicate.items()
        if treatment in arms and baseline in arms
    )
    return [
        PairedDifference(
            metric=metric,
            treatment=treatment,
            baseline=baseline,
            differences=[
                by_replicate[r][treatment].value(metric) - by_replicate[r][baseline].value(metric)
                for r in matched
            ],
            replicate_ids=matched,
        )
        for metric in metrics
    ]


def aggregate(runs: list[RunMetrics], *, treatment: str = "acquisition") -> dict[str, Any]:
    """The whole aggregate: per-run rows, distributions, and paired differences."""
    metrics = PRIMARY_METRICS + SECONDARY_METRICS
    strategies = sorted({run.strategy for run in runs})
    baselines = [name for name in strategies if name != treatment]

    return {
        "n_runs": len(runs),
        "strategies": strategies,
        "replicates": sorted({run.replicate_id for run in runs}),
        "statistical_unit": "replicate",
        "note": (
            "The unit of analysis is the replicate. Trajectory counts are reported as "
            "descriptive totals and are never used as a sample size."
        ),
        "primary_metrics": list(PRIMARY_METRICS),
        "runs": [run.to_dict() for run in sorted(runs, key=lambda r: (r.replicate_id, r.strategy))],
        "distributions": [d.to_dict() for d in distributions(runs, metrics)],
        "paired_differences": [
            difference.to_dict()
            for baseline in baselines
            for difference in paired_differences(runs, treatment, baseline, PRIMARY_METRICS)
        ],
    }


def write_aggregate(runs: list[RunMetrics], directory: str | Path) -> dict[str, Path]:
    """Write aggregate_results.json and aggregate_results.csv."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = aggregate(runs)

    json_path = directory / "aggregate_results.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    csv_path = directory / "aggregate_results.csv"
    columns = [
        "replicate_id",
        "replicate_seed",
        "strategy",
        "stop_reason",
        *PRIMARY_METRICS,
        *SECONDARY_METRICS,
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in payload["runs"]:
            writer.writerow(row)
    return {"json": json_path, "csv": csv_path}


__all__ = [
    "PRIMARY_METRICS",
    "SECONDARY_METRICS",
    "Distribution",
    "PairedDifference",
    "RunMetrics",
    "aggregate",
    "collect_run",
    "distributions",
    "paired_differences",
    "write_aggregate",
]
