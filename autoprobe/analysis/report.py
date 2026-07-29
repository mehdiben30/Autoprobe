"""A first report over one strategy's experiment directory.

Phase 19 expands this. What is already fixed is the separation it enforces:
**observed numbers first, interpretation nowhere.** Everything below is read off
the ledgers; nothing is inferred, smoothed, or explained.

Two figures are reported side by side on purpose. The niche pass rate is the mean
of family pass rates; the pooled figure treats every run equally and so lets a
large family speak for a whole niche. Showing both makes the modelling choice
visible instead of silent.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from autoprobe.analysis.metrics import niche_pass_rate, pooled_run_pass_rate
from autoprobe.schemas.archive import ArchiveState, NicheCatalog
from autoprobe.schemas.task import TaskFamily
from autoprobe.schemas.trajectory import RunRecord
from autoprobe.storage.jsonl import read_json, read_jsonl, write_json_atomic, write_text_atomic
from autoprobe.storage.repository import ExperimentRepository


def collect(repository: ExperimentRepository, niches: NicheCatalog) -> dict[str, Any]:
    """Everything the report says, read straight off disk."""
    manifest = repository.load_manifest()
    families = {family.family_id: family for family in repository.load_families()}
    runs = repository.load_runs()
    archive_state = repository.load_archive() or ArchiveState()
    budget = repository.load_budget() or {}
    checkpoint = repository.load_checkpoint()

    per_niche: dict[str, list] = defaultdict(list)
    for cell in archive_state.cells.values():
        for entry in cell.entries:
            if entry.evaluation is not None:
                per_niche[cell.niche_id].append(entry.evaluation)

    occupied = sorted(per_niche)
    feasible = niches.feasible_niche_ids
    scorable = [run for run in runs if run.counts_towards_pass_rate]

    return {
        "experiment_id": repository.experiment_id,
        "strategy": manifest.strategy if manifest else None,
        "subject_model": manifest.subject_model if manifest else None,
        "scientist_model": manifest.scientist_model if manifest else None,
        "benchmark": f"{manifest.benchmark_name} {manifest.benchmark_version}"
        if manifest
        else None,
        "live": manifest.live if manifest else None,
        "seed": manifest.seed if manifest else None,
        "families_accepted": len(families),
        "families_rejected": checkpoint.rejected_families if checkpoint else 0,
        "generator_attempts": checkpoint.generator_attempts if checkpoint else 0,
        "runs_total": len(runs),
        "runs_scorable": len(scorable),
        "infrastructure_errors": len(runs) - len(scorable),
        "spend_usd": float(budget.get("spent_usd", 0.0)),
        "coverage": len(occupied) / len(feasible) if feasible else 0.0,
        "occupied_niches": occupied,
        "empty_niches": [niche for niche in feasible if niche not in occupied],
        "niches": {
            niche_id: {
                "families": len(summaries),
                "niche_pass_rate": niche_pass_rate(summaries),
                "pooled_run_pass_rate": pooled_run_pass_rate(summaries),
                "family_pass_rates": {s.family_id: s.pass_rate for s in summaries},
                "reproducible_failures": [
                    s.family_id for s in summaries if s.is_reproducible_failure
                ],
            }
            for niche_id, summaries in sorted(per_niche.items())
        },
        "families": {
            family_id: {
                "niche_targeted": family.structural_constraints.get("target_niche"),
                "generation": family.provenance.generation,
                "parents": family.provenance.parent_family_ids,
                "hypothesis": family.capability_hypothesis,
                "instances": len(family.instances),
            }
            for family_id, family in sorted(families.items())
        },
    }


def validity_rate(summary: dict[str, Any]) -> float | None:
    proposed = summary["families_accepted"] + summary["families_rejected"]
    return summary["families_accepted"] / proposed if proposed else None


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        # ASCII only: reports get opened in editors and consoles with every
        # encoding default under the sun.
        f"# AutoProbe report - {summary['experiment_id']}",
        "",
        "## Configuration",
        "",
        f"- strategy: `{summary['strategy']}`",
        f"- subject model: `{summary['subject_model']}`",
        f"- scientist model: `{summary['scientist_model']}`",
        f"- benchmark: `{summary['benchmark']}`",
        f"- seed: `{summary['seed']}`",
        f"- live: `{summary['live']}`",
        "",
        "## Budget",
        "",
        f"- spend: **${summary['spend_usd']:.4f}**",
        f"- subject trajectories: {summary['runs_total']}"
        f" ({summary['infrastructure_errors']} infrastructure errors, excluded from rates)",
        "",
        "## Validity",
        "",
        f"- families accepted: {summary['families_accepted']}",
        f"- families rejected: {summary['families_rejected']}",
        f"- validity rate: {_percent(validity_rate(summary))}",
        f"- generator attempts: {summary['generator_attempts']}",
        "",
        "## Coverage",
        "",
        f"- coverage: **{summary['coverage']:.2f}**",
        f"- occupied: {summary['occupied_niches'] or '(none)'}",
        f"- empty: {summary['empty_niches'] or '(none)'}",
        "",
        "## Per niche",
        "",
        "| niche | families | niche pass rate | pooled run pass rate |",
        "| --- | --- | --- | --- |",
    ]
    for niche_id, data in summary["niches"].items():
        lines.append(
            f"| `{niche_id}` | {data['families']} | "
            f"{_percent(data['niche_pass_rate'])} | {_percent(data['pooled_run_pass_rate'])} |"
        )

    lines += [
        "",
        "The niche pass rate is the **mean of family pass rates**. The pooled column "
        "weights every run equally, which lets a larger family speak for the whole "
        "niche; both are shown so the difference is visible rather than assumed.",
        "",
        "## Families",
        "",
        "| family | targeted niche | generation | instances | pass rates |",
        "| --- | --- | --- | --- | --- |",
    ]
    rates = {
        family_id: rate
        for data in summary["niches"].values()
        for family_id, rate in data["family_pass_rates"].items()
    }
    for family_id, data in summary["families"].items():
        rate = rates.get(family_id)
        lines.append(
            f"| `{family_id}` | `{data['niche_targeted']}` | {data['generation']} | "
            f"{data['instances']} | {_percent(rate)} |"
        )

    failures = sorted(
        {f for data in summary["niches"].values() for f in data["reproducible_failures"]}
    )
    lines += [
        "",
        "## Reproducible failures",
        "",
        ("\n".join(f"- `{family_id}`" for family_id in failures) if failures else "None."),
        "",
        "## Limits",
        "",
        "- Numbers above are observed; none of them is an interpretation.",
        "- No leaderboard score is produced. Any benchmark subset used here is "
        "partial and the generated tasks are derived, so nothing is comparable to "
        "a published benchmark result.",
        "- Thresholds and niche definitions were fixed before this run and are "
        "recorded in `configs/`.",
    ]
    if summary["scientist_model"] == "mock-scientist":
        lines.append(
            "- The scientist was the **synthetic offline generator**: its families are "
            "templates, not discoveries. This run measures the machinery only."
        )
    return "\n".join(lines) + "\n"


def write_report(
    repository: ExperimentRepository, niches: NicheCatalog, output_dir: str | Path
) -> dict[str, Path]:
    """Write report.md and summary.json for one experiment."""
    summary = collect(repository, niches)
    target = Path(output_dir) / repository.experiment_id
    target.mkdir(parents=True, exist_ok=True)

    markdown_path = target / "report.md"
    json_path = target / "summary.json"
    write_text_atomic(markdown_path, render_markdown(summary))
    write_json_atomic(json_path, summary)
    (target / "figures").mkdir(exist_ok=True)
    return {"markdown": markdown_path, "summary": json_path}


def compare(summaries: list[dict[str, Any]]) -> str:
    """A side-by-side table of several strategies. Observations only."""
    lines = [
        "# Strategy comparison",
        "",
        "| strategy | accepted | rejected | validity | coverage | trajectories | spend |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for summary in summaries:
        lines.append(
            f"| `{summary['strategy']}` | {summary['families_accepted']} | "
            f"{summary['families_rejected']} | {_percent(validity_rate(summary))} | "
            f"{summary['coverage']:.2f} | {summary['runs_total']} | "
            f"${summary['spend_usd']:.4f} |"
        )
    lines += [
        "",
        "Equal-budget comparison: the strategies share the seed bank, the initial "
        "archive, both models, the validator, the prompts and every limit. Only "
        "target and parent selection differ.",
    ]
    return "\n".join(lines) + "\n"


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def load_summary(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


__all__ = [
    "RunRecord",
    "TaskFamily",
    "collect",
    "compare",
    "load_summary",
    "read_json",
    "read_jsonl",
    "render_markdown",
    "validity_rate",
    "write_report",
]
