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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from autoprobe.analysis.metrics import niche_pass_rate, pooled_run_pass_rate
from autoprobe.schemas.archive import ArchiveState, NicheCatalog
from autoprobe.schemas.task import TaskFamily
from autoprobe.schemas.trajectory import RunRecord
from autoprobe.storage.jsonl import read_json, read_jsonl, write_json_atomic, write_text_atomic
from autoprobe.storage.repository import ExperimentRepository


def _exploration(repository: ExperimentRepository) -> dict[str, Any]:
    """What the strategy aimed at, and what came of it.

    Read from outcomes.jsonl, which is the only ledger that records a turn that
    produced nothing. Without it a strategy that spent ten turns failing to fill
    one niche is indistinguishable from one that never tried, because neither
    leaves a family behind.
    """
    from autoprobe.experiment.iteration import IterationOutcome

    outcomes = repository.load_outcomes(IterationOutcome)
    if not outcomes:
        return {"turns": 0, "aimed_at": {}, "hit": {}, "curve": [], "cost_per_family": None}

    aimed: Counter[str] = Counter(outcome.target_niche for outcome in outcomes)
    hit: Counter[str] = Counter(o.target_niche for o in outcomes if o.accepted)

    curve: list[int] = []
    running = 0
    for outcome in outcomes:
        running += 1 if outcome.accepted else 0
        curve.append(running)

    spent = sum(outcome.cost_usd for outcome in outcomes)
    return {
        "turns": len(outcomes),
        "aimed_at": dict(aimed.most_common()),
        "hit": {niche: hit.get(niche, 0) for niche in aimed},
        # Turns spent on a niche that never yielded a family. The clearest
        # separator between the strategies in the Phase 15 run.
        "wasted_turns": {
            niche: count for niche, count in aimed.items() if not hit.get(niche)
        },
        "curve": curve,
        "cost_per_family": (spent / running) if running else None,
    }


def _failures(repository: ExperimentRepository) -> dict[str, Any]:
    """Every failing run, classified and attributed.

    The distinction this exists to preserve: a failure our own scoring produced
    is not a capability failure, and counting the two together turns strictness
    into findings.
    """
    from autoprobe.analysis.errors import profile_runs

    instances = {
        instance.instance_id: instance
        for family in repository.load_families()
        for instance in family.instances
    }
    return profile_runs(repository.load_runs(), instances).to_dict()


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
        "exploration": _exploration(repository),
        "failures": _failures(repository),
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

    lines += _exploration_section(summary)
    lines += _failure_section(summary)

    failures = sorted(
        {f for data in summary["niches"].values() for f in data["reproducible_failures"]}
    )
    lines += [
        "",
        "## Reproducible failures",
        "",
        ("\n".join(f"- `{family_id}`" for family_id in failures) if failures else "None."),
        "",
        "A family here failed most of its runs. Read it against the attribution "
        "above before calling it a vulnerability: a family can fail every run "
        "because the subject cannot do the task, or because the oracle cannot be "
        "satisfied by any wording, and only the first is a finding.",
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


def _exploration_section(summary: dict[str, Any]) -> list[str]:
    """Where the strategy aimed, including where it aimed and got nothing."""
    exploration = summary.get("exploration") or {}
    if not exploration.get("turns"):
        return []

    aimed = exploration["aimed_at"]
    hit = exploration["hit"]
    lines = [
        "",
        "## Exploration",
        "",
        f"- turns: {exploration['turns']}",
        f"- cost per accepted family: {_dollars(exploration.get('cost_per_family'))}",
        "",
        "![families accepted per turn](figures/discovery_curve.svg)",
        "",
        "| targeted niche | turns aimed | families accepted |",
        "| --- | --- | --- |",
    ]
    for niche, count in aimed.items():
        lines.append(f"| `{niche}` | {count} | {hit.get(niche, 0)} |")

    wasted = exploration.get("wasted_turns") or {}
    if wasted:
        spent = sum(wasted.values())
        lines += [
            "",
            f"**{spent} of {exploration['turns']} turns produced nothing.** A niche "
            "aimed at repeatedly and never filled is not a strategy exploring; it is "
            "a strategy with no way to notice, or a niche the generator cannot reach:",
            "",
        ]
        lines += [f"- `{niche}`: {_turns(count)}, 0 families" for niche, count in wasted.items()]
    return lines


def _failure_section(summary: dict[str, Any]) -> list[str]:
    """Who each failure belongs to, before any of them is called a finding."""
    failures = summary.get("failures") or {}
    total = failures.get("failures", 0)
    if not total:
        return ["", "## Failure attribution", "", "No failing runs."]

    subject = failures["subject_failures"]
    lines = [
        "",
        "## Failure attribution",
        "",
        "![failure attribution](figures/attribution.svg)",
        "",
        f"- failing runs: **{total}**",
        f"- attributable to the subject: **{subject}**",
        f"- attributable to our measurement: {failures.get('measurement_artefact_rate', 0):.0%}",
        f"- not decidable from the record: {failures.get('ambiguous_failures', 0)}",
        "",
        "Only the subject row says anything about capability. A run our scorer "
        "failed for its own reasons is not a weakness in the model, and adding the "
        "two together turns strictness into findings.",
        "",
        "| error type | runs |",
        "| --- | --- |",
    ]
    for name, count in failures.get("by_type", {}).items():
        lines.append(f"| `{name}` | {count} |")

    examples = failures.get("examples") or []
    if examples:
        lines += ["", "One example of each:", ""]
        for example in examples:
            lines.append(
                f"- `{example['error_type']}` ({example['attributed_to']}): "
                f"{example['detail']}"
            )
    return lines


def build_figures(summary: dict[str, Any]) -> dict[str, str]:
    """The figures this summary supports. Named for the files they become."""
    from autoprobe.analysis.figures import attribution_bar, discovery_curve, niche_occupancy

    strategy = summary.get("strategy") or "strategy"
    curve = (summary.get("exploration") or {}).get("curve") or []
    niches = summary.get("niches") or {}
    families = {niche: data["families"] for niche, data in niches.items()}
    for empty in summary.get("empty_niches") or []:
        families.setdefault(empty, 0)

    return {
        "discovery_curve": discovery_curve({strategy: curve}),
        "attribution": attribution_bar((summary.get("failures") or {}).get("by_attribution", {})),
        "niche_occupancy": niche_occupancy(
            families,
            {niche: data["niche_pass_rate"] for niche, data in niches.items()},
        ),
    }


def write_report(
    repository: ExperimentRepository, niches: NicheCatalog, output_dir: str | Path
) -> dict[str, Path]:
    """Write report.md, summary.json and the figures for one experiment."""
    from autoprobe.analysis.figures import write_figures

    summary = collect(repository, niches)
    target = Path(output_dir) / repository.experiment_id
    target.mkdir(parents=True, exist_ok=True)

    markdown_path = target / "report.md"
    json_path = target / "summary.json"
    write_text_atomic(markdown_path, render_markdown(summary))
    write_json_atomic(json_path, summary)
    written = write_figures(target / "figures", build_figures(summary))
    return {"markdown": markdown_path, "summary": json_path, **written}


def _dollars(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _turns(count: int) -> str:
    return f"{count} turn" if count == 1 else f"{count} turns"


def compare(summaries: list[dict[str, Any]]) -> str:
    """A side-by-side table of several strategies. Observations only."""
    lines = [
        "# Strategy comparison",
        "",
        "Equal budget: the strategies share the seed bank, the initial archive, "
        "both models, the validator, the prompts and every limit. Only target and "
        "parent selection differ.",
        "",
        "![families accepted per turn](figures/discovery_curve.svg)",
        "",
        "## What each strategy produced",
        "",
        "| strategy | turns | accepted | rejected | validity | coverage | $/family | spend |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for summary in summaries:
        exploration = summary.get("exploration") or {}
        lines.append(
            f"| `{summary['strategy']}` | {exploration.get('turns', 0)} | "
            f"{summary['families_accepted']} | {summary['families_rejected']} | "
            f"{_percent(validity_rate(summary))} | {summary['coverage']:.2f} | "
            f"{_dollars(exploration.get('cost_per_family'))} | "
            f"${summary['spend_usd']:.4f} |"
        )

    lines += [
        "",
        "Coverage, not the family count, is what these strategies are being asked "
        "for. Counting families rewards refilling a cell that is already full, "
        "which is the opposite of open-ended discovery -- and a strategy aiming at "
        "empty cells is attempting the part that is hard by construction.",
        "",
        "## What each strategy wasted",
        "",
        "| strategy | turns | turns that produced nothing | worst niche |",
        "| --- | --- | --- | --- |",
    ]
    for summary in summaries:
        exploration = summary.get("exploration") or {}
        wasted = exploration.get("wasted_turns") or {}
        spent = sum(wasted.values())
        worst = max(wasted.items(), key=lambda item: item[1], default=None)
        worst_text = f"`{worst[0]}` ({_turns(worst[1])})" if worst else "-"
        lines.append(
            f"| `{summary['strategy']}` | {exploration.get('turns', 0)} | {spent} | {worst_text} |"
        )

    lines += [
        "",
        "## Failure attribution",
        "",
        "| strategy | failing runs | subject | measurement | ambiguous |",
        "| --- | --- | --- | --- | --- |",
    ]
    for summary in summaries:
        failures = summary.get("failures") or {}
        attribution = failures.get("by_attribution", {})
        lines.append(
            f"| `{summary['strategy']}` | {failures.get('failures', 0)} | "
            f"{attribution.get('subject', 0)} | {attribution.get('measurement', 0)} | "
            f"{attribution.get('ambiguous', 0)} |"
        )

    lines += [
        "",
        "Only the subject column counts as a discovered weakness. A high "
        "measurement column means the tasks were unscorable rather than hard, and "
        "any conclusion drawn from the raw pass rate is measuring the oracle.",
        "",
        "## Limits",
        "",
        "- One run per strategy. Nothing here has an error bar, and the "
        "generator is sampled at temperature, so a rerun will not reproduce "
        "these families.",
        "- No leaderboard score is produced. The benchmark subset is partial and "
        "the generated tasks are derived, so nothing is comparable to a "
        "published benchmark result.",
    ]
    return "\n".join(lines) + "\n"


def comparison_figures(summaries: list[dict[str, Any]]) -> dict[str, str]:
    """The figures a comparison supports: every strategy's curve on one pair of axes."""
    from autoprobe.analysis.figures import discovery_curve

    series = {
        summary["strategy"]: (summary.get("exploration") or {}).get("curve") or []
        for summary in summaries
        if summary.get("strategy")
    }
    targets = [summary.get("target_accepted_families") for summary in summaries]
    target = next((value for value in targets if value), None)
    return {"discovery_curve": discovery_curve(series, target=target)}


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def load_summary(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


__all__ = [
    "RunRecord",
    "TaskFamily",
    "build_figures",
    "collect",
    "compare",
    "comparison_figures",
    "load_summary",
    "read_json",
    "read_jsonl",
    "render_markdown",
    "validity_rate",
    "write_report",
]
