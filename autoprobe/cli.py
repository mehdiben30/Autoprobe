"""AutoProbe command line interface.

All commands of the final workflow exist from Phase 0 onward so that the surface
is stable. Commands whose implementation phase has not landed yet print an
explicit message and exit with ``EXIT_NOT_IMPLEMENTED`` -- never an unhandled
exception.

Safety invariants enforced here (they hold for every phase):

* the default mode is offline and free (``--live`` is opt-in, and off by default);
* ``--live`` is refused unless an explicit ``--budget-usd`` ceiling is given.
"""

import typer

from autoprobe import __version__
from autoprobe.storage.repository import ExperimentRepository

#: Usage error. Click already uses 2 for bad/missing arguments, so safety refusals
#: (e.g. --live with no budget) reuse it rather than inventing a second code.
EXIT_USAGE = 2
#: Returned by a command that exists but whose implementation phase has not landed.
EXIT_NOT_IMPLEMENTED = 3

app = typer.Typer(
    name="autoprobe",
    help=(
        "Open-ended discovery of LLM tool-use capabilities and vulnerabilities.\n\n"
        "Default mode is offline and free: no API call is issued without --live, "
        "and --live is refused without an explicit --budget-usd ceiling."
    ),
    no_args_is_help=True,
    add_completion=False,
)


def _not_implemented(command: str, phase: str, summary: str) -> None:
    """Report an unimplemented command explicitly instead of crashing."""
    typer.secho(f"autoprobe {command}: not implemented yet.", fg=typer.colors.YELLOW, err=True)
    typer.echo(f"  Planned in {phase}: {summary}", err=True)
    typer.echo(
        "  Nothing ran: no file was written, no API call was made, no cost incurred.", err=True
    )
    raise typer.Exit(code=EXIT_NOT_IMPLEMENTED)


def _require_budget_for_live(live: bool, budget_usd: float | None) -> None:
    """Refuse any live (paid) execution that has no explicit spending ceiling."""
    if live and budget_usd is None:
        typer.secho(
            "autoprobe: --live requires an explicit --budget-usd ceiling.",
            fg=typer.colors.RED,
            err=True,
        )
        typer.echo("  Example: --live --budget-usd 0.25", err=True)
        raise typer.Exit(code=EXIT_USAGE)


#: Rough per-trajectory token budget used only for a pre-flight estimate. Real
#: figures always come from the provider's usage report.
ESTIMATED_INPUT_TOKENS_PER_TRAJECTORY = 1500
ESTIMATED_OUTPUT_TOKENS_PER_TRAJECTORY = 300


def _report_cost_estimate(
    trajectories: int, budget_usd: float | None, model_name: str, pricing_file: str
) -> None:
    """Show what a live run could cost, and refuse an unpriced or unaffordable one."""
    from autoprobe.evaluation.budget import BudgetLedger, UnpricedModelError
    from autoprobe.schemas.experiment import PricingTable

    try:
        pricing = PricingTable.from_yaml(pricing_file)
    except FileNotFoundError as error:
        typer.secho(f"autoprobe: no pricing table at {pricing_file}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=EXIT_USAGE) from error

    ledger = BudgetLedger(pricing, budget_usd or 0.0)
    warning = ledger.pricing_warning()
    if warning:
        typer.secho(f"  WARNING: {warning}", fg=typer.colors.YELLOW)

    try:
        per_call = ledger.estimate(
            model_name,
            ESTIMATED_INPUT_TOKENS_PER_TRAJECTORY,
            ESTIMATED_OUTPUT_TOKENS_PER_TRAJECTORY,
        )
    except UnpricedModelError as error:
        typer.secho(f"autoprobe: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=EXIT_USAGE) from error

    worst_case = per_call.total_usd * trajectories
    typer.echo(f"  subject model         {model_name}")
    typer.echo(f"  est. cost/trajectory  ${per_call.total_usd:.6f}")
    typer.echo(f"  est. worst-case cost  ${worst_case:.4f}")

    if budget_usd is not None and worst_case > budget_usd:
        typer.secho(
            f"autoprobe: this plan could cost ${worst_case:.4f}, above the "
            f"${budget_usd:.2f} ceiling. Lower --runs, raise --budget-usd, or "
            f"reduce the family set.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=EXIT_USAGE)


#: A generation attempt is two structured calls: the proposal and its critique.
CALLS_PER_GENERATOR_ATTEMPT = 2
ESTIMATED_SCIENTIST_INPUT_TOKENS = 2500
ESTIMATED_SCIENTIST_OUTPUT_TOKENS = 1500


def _report_run_estimate(experiment, strategies: list[str], config_path: str) -> None:
    """What a live run could cost, before anything is sent."""
    from autoprobe.evaluation.budget import BudgetLedger
    from autoprobe.schemas.experiment import PricingTable

    pricing = PricingTable.from_yaml(experiment.budget.pricing_file)
    ledger = BudgetLedger(pricing, experiment.budget.max_total_cost_usd)
    warning = ledger.pricing_warning()
    if warning:
        typer.secho(f"WARNING: {warning}", fg=typer.colors.YELLOW)

    # Every accepted family is evaluated, so the run's trajectories are
    # families x instances x runs -- not one family's worth.
    per_family = experiment.instances_per_family * experiment.runs_per_instance
    trajectories = experiment.target_accepted_families * per_family
    generator_calls = experiment.max_generator_attempts * CALLS_PER_GENERATOR_ATTEMPT

    subject_cost = ledger.estimate(
        experiment.subject.name,
        ESTIMATED_INPUT_TOKENS_PER_TRAJECTORY,
        experiment.subject.max_output_tokens,
    ).total_usd
    scientist_cost = ledger.estimate(
        experiment.scientist.name,
        ESTIMATED_SCIENTIST_INPUT_TOKENS,
        experiment.scientist.max_output_tokens,
    ).total_usd

    per_strategy = subject_cost * trajectories + scientist_cost * generator_calls
    total = per_strategy * len(strategies)

    typer.secho(f"DRY RUN - nothing was sent.  ({config_path})", fg=typer.colors.YELLOW)
    typer.echo(f"  strategies              {strategies}")
    typer.echo(f"  scientist / subject     {experiment.scientist.name} / {experiment.subject.name}")
    typer.echo(f"  families per strategy   {experiment.target_accepted_families}")
    typer.echo(
        f"  instances x runs        {experiment.instances_per_family} x "
        f"{experiment.runs_per_instance} = {per_family} per family"
    )
    typer.echo(f"  subject trajectories    {trajectories} (all families)")
    typer.echo(f"  generator calls (max)   {generator_calls}")
    typer.echo("")
    typer.echo(f"  est. worst case / strategy   ${per_strategy:.4f}")
    typer.echo(f"  est. worst case total        ${total:.4f}")
    typer.echo(f"  ceiling per strategy         ${experiment.budget.max_total_cost_usd:.2f}")
    typer.echo(
        f"  ceiling total (enforced)     "
        f"${experiment.budget.max_total_cost_usd * len(strategies):.2f}"
    )
    typer.echo("")
    typer.secho("  To actually send, re-run with --live.", fg=typer.colors.CYAN)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"autoprobe {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the AutoProbe version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """AutoProbe root command."""


@app.command("download")
def download(
    benchmark: str = typer.Option(..., "--benchmark", help="Benchmark to download, e.g. bfcl."),
    data_dir: str = typer.Option("data/bfcl", "--data-dir", help="Where to place the data."),
) -> None:
    """Download a benchmark and record its version, date and licence."""
    if benchmark != "bfcl":
        _not_implemented("download", "Phase 20 (ToolSandbox)", f"fetch the {benchmark!r} benchmark")

    from autoprobe.adapters.bfcl import BfclUnavailableError, materialise_data

    try:
        manifest = materialise_data(data_dir)
    except BfclUnavailableError as error:
        typer.secho(f"autoprobe download: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=EXIT_USAGE) from error

    typer.echo(f"BFCL {manifest['version']} ({manifest['licence']}) -> {data_dir}")
    for name in sorted(manifest["files"]):
        typer.echo(f"  {name}")
    typer.echo(f"  manifest.json  ({len(manifest['files'])} files, digests recorded)")


@app.command("build-seeds")
def build_seeds(
    benchmark: str = typer.Option(..., "--benchmark", help="Benchmark to normalise, e.g. bfcl."),
    config: str = typer.Option("configs/bfcl_seeds.yaml", "--config", help="Seed selection."),
    output_dir: str = typer.Option("outputs/seed_bank", "--output-dir", help="Where to write."),
) -> None:
    """Normalise benchmark tasks into the seed bank of task families."""
    if benchmark != "bfcl":
        _not_implemented(
            "build-seeds", "Phase 20 (ToolSandbox)", f"normalise the {benchmark!r} benchmark"
        )

    from autoprobe.adapters.bfcl import BfclAdapter, BfclDataset, load_raw_instances
    from autoprobe.archive.seed_bank import SeedBank
    from autoprobe.schemas.experiment import BenchmarkConfig

    benchmark_config = BenchmarkConfig.from_yaml(config, key="bfcl")
    dataset = BfclDataset(benchmark_config.data_dir or "data/bfcl")
    instances = load_raw_instances(dataset, benchmark_config)

    bank = SeedBank.create(
        output_dir,
        instances,
        benchmark="bfcl",
        source_version=benchmark_config.version,
        licence=benchmark_config.licence,
        commit=benchmark_config.commit,
        overwrite=True,
    )

    adapter = BfclAdapter(benchmark_config, data_dir=dataset.data_dir)
    problems = {
        instance.instance_id: found
        for instance in instances
        if (found := adapter.validate_oracle(instance))
    }

    manifest = bank.manifest()
    typer.echo(f"Seed Bank: {manifest.instance_count} raw instances -> {bank.raw_instances_path}")
    for category, count in manifest.categories.items():
        typer.echo(f"  {category:16} {count} instances")
    typer.echo(f"  all unassigned (family_id=None); usage tracked in {bank.usage_index_path.name}")
    if problems:
        typer.secho(f"  {len(problems)} instances have oracle problems", fg=typer.colors.RED)
        raise typer.Exit(code=EXIT_USAGE)


@app.command("build-initial-families")
def build_initial_families(
    benchmark: str = typer.Option("bfcl", "--benchmark", help="Benchmark to group."),
    seeds_dir: str = typer.Option("outputs/seeds/bfcl", "--seeds-dir", help="Seed Bank."),
    niches_file: str = typer.Option("configs/niches.yaml", "--niches", help="Feasible niches."),
    instances_per_family: int = typer.Option(3, "--instances-per-family"),
) -> None:
    """Group compatible raw instances into validated candidate families."""
    if benchmark != "bfcl":
        _not_implemented(
            "build-initial-families", "Phase 20 (ToolSandbox)", f"group {benchmark!r} instances"
        )

    from pathlib import Path

    from autoprobe.adapters.bfcl import BfclAdapter
    from autoprobe.archive.initial_family_builder import build_initial_families as build
    from autoprobe.archive.seed_bank import SeedBank
    from autoprobe.schemas.archive import NicheCatalog
    from autoprobe.schemas.experiment import BenchmarkConfig
    from autoprobe.storage.jsonl import append_jsonl
    from autoprobe.validation import apply_verdict, validate_family

    bank = SeedBank(seeds_dir)
    if not bank.exists():
        typer.secho(
            f"autoprobe build-initial-families: no Seed Bank at {seeds_dir}. "
            f"Run: autoprobe build-seeds --benchmark bfcl",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=EXIT_USAGE)

    niches = NicheCatalog.from_yaml(niches_file)
    result = build(
        bank.load_instances(),
        benchmark=benchmark,
        source_version=bank.manifest().source_version,
        niches=niches,
        instances_per_family=instances_per_family,
    )

    adapter = BfclAdapter(BenchmarkConfig.from_yaml("configs/bfcl_seeds.yaml", key="bfcl"))
    directory = Path(seeds_dir)
    for name in (
        "initial_family_candidates.jsonl",
        "validated_initial_families.jsonl",
        "rejected_initial_families.jsonl",
        "initial_family_validations.jsonl",
    ):
        (directory / name).unlink(missing_ok=True)

    accepted = 0
    for family in result.families:
        append_jsonl(directory / "initial_family_candidates.jsonl", family)
        report = validate_family(family, adapter, niches)
        append_jsonl(directory / "initial_family_validations.jsonl", report)
        judged = apply_verdict(family, report)
        if report.accepted:
            accepted += 1
            append_jsonl(directory / "validated_initial_families.jsonl", judged)
            bank.mark_usage_in_separate_index(
                judged.instance_ids, family_id=judged.family_id, status="assigned"
            )
        else:
            append_jsonl(directory / "rejected_initial_families.jsonl", judged)

    typer.echo(f"Candidate families: {len(result.families)}, accepted: {accepted}")
    for family in result.families:
        typer.echo(f"  {family.family_id:32} {len(family.instances)} instances")
    for rejection in result.rejections:
        typer.secho(
            f"  not grouped: {rejection.proposed_family_id} ({'; '.join(rejection.reasons)})",
            fg=typer.colors.YELLOW,
        )
    unassigned = bank.unassigned_instances()
    typer.echo(f"  {len(unassigned)} instances left unassigned in the Seed Bank")
    typer.echo("  archive still empty: families enter only after calibration")


@app.command("initialize-archive")
def initialize_archive(
    from_calibration: str = typer.Option(
        ..., "--from-calibration", help="Calibration run id holding the family evaluations."
    ),
    seeds_dir: str = typer.Option("outputs/seeds/bfcl", "--seeds-dir"),
    niches_file: str = typer.Option("configs/niches.yaml", "--niches"),
    output_dir: str = typer.Option("outputs/archives", "--output-dir"),
) -> None:
    """Insert validated, evaluated families into the initial QD archive."""
    from autoprobe.experiment.initialize import initialize_archive_from_calibration

    try:
        report = initialize_archive_from_calibration(
            calibration_id=from_calibration,
            seeds_dir=seeds_dir,
            niches_file=niches_file,
            output_dir=output_dir,
        )
    except FileNotFoundError as error:
        typer.secho(f"autoprobe initialize-archive: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=EXIT_USAGE) from error

    for line in report["lines"]:
        typer.echo(line)


@app.command("audit-descriptors")
def audit_descriptors(
    sample_size: int = typer.Option(50, "--sample-size", help="Number of tasks to audit."),
    seeds_dir: str = typer.Option("outputs/seeds/bfcl", "--seeds-dir", help="Seed Bank."),
    output: str = typer.Option("outputs/descriptor_audit.csv", "--output"),
    freeze: bool = typer.Option(
        False, "--freeze", help="Write configs/descriptors.frozen.yaml from this audit."
    ),
    frozen_file: str = typer.Option("configs/descriptors.frozen.yaml", "--frozen-file"),
) -> None:
    """Audit candidate descriptors on the raw instances before freezing the taxonomy."""
    from pathlib import Path

    import yaml

    from autoprobe.archive.seed_bank import SeedBank
    from autoprobe.descriptors.audit import audit_instances, freeze_payload, write_audit_csv

    bank = SeedBank(seeds_dir)
    if not bank.exists():
        typer.secho(
            f"autoprobe audit-descriptors: no Seed Bank at {seeds_dir}. "
            f"Run: autoprobe build-seeds --benchmark bfcl",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=EXIT_USAGE)

    instances = bank.load_instances()[:sample_size]
    result = audit_instances(instances)
    path = write_audit_csv(result, output)

    typer.echo(f"Audited {len(result.rows)} instances -> {path}")
    typer.echo(f"  {'descriptor':36} {'tasks':>5}  distinct  verdict")
    for verdict in result.verdicts:
        marker = "" if verdict.distinct else f"  == {','.join(verdict.duplicates)}"
        typer.echo(
            f"  {verdict.name:36} {verdict.task_count:5}  "
            f"{verdict.distinct!s:8}  {verdict.recommendation}{marker}"
        )

    if not freeze:
        typer.echo("  review the CSV, then re-run with --freeze to fix the taxonomy.")
        return

    target = Path(frozen_file)
    if target.exists():
        typer.secho(
            f"autoprobe audit-descriptors: {target} already exists. A frozen taxonomy "
            f"must not change during an experiment; delete it deliberately to refreeze.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=EXIT_USAGE)

    payload = freeze_payload(result, source=str(Path(seeds_dir)))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    typer.echo(f"  frozen -> {target}")


@app.command("calibrate")
def calibrate(
    live: bool = typer.Option(False, "--live", help="Issue real, paid API calls."),
    budget_usd: float | None = typer.Option(
        None, "--budget-usd", help="Hard spending ceiling in USD. Required with --live."
    ),
    task_limit: int = typer.Option(1, "--task-limit", help="Max seed tasks to calibrate on."),
    runs: int = typer.Option(1, "--runs", help="Repetitions per task."),
    family_set: str = typer.Option(
        "validated-initial", "--family-set", help="Which families to calibrate."
    ),
    seeds_dir: str = typer.Option("outputs/seeds/bfcl", "--seeds-dir"),
    subject_model: str = typer.Option(
        "mock-subject", "--subject-model", help="Model to cost the plan against."
    ),
    pricing_file: str = typer.Option("configs/pricing.yaml", "--pricing-file"),
    calibration_id: str = typer.Option("calibration", "--calibration-id"),
    dry_run: bool | None = typer.Option(
        None,
        "--dry-run/--no-dry-run",
        help="Estimate only; send nothing. On by default, off when --live is given.",
    ),
) -> None:
    """Calibrate the subject model on the validated initial families."""
    _require_budget_for_live(live, budget_usd)
    # Tri-state on purpose: passing --live must not silently perform a dry run and
    # let the caller believe a smoke test ran. Asking for --live means asking to
    # send, unless --dry-run is also given explicitly.
    if dry_run is None:
        dry_run = not live

    from pathlib import Path

    from autoprobe.experiment.calibration import estimate
    from autoprobe.schemas.task import TaskFamily
    from autoprobe.storage.jsonl import read_jsonl

    validated = Path(seeds_dir) / "validated_initial_families.jsonl"
    if not validated.exists():
        typer.secho(
            f"autoprobe calibrate: no validated families at {validated}. "
            f"Run: autoprobe build-initial-families --benchmark bfcl",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=EXIT_USAGE)

    families = read_jsonl(validated, TaskFamily, missing_ok=False)
    if task_limit and live:
        families = families[:task_limit]
    plan = estimate(families, runs)

    typer.echo(f"Calibration plan ({family_set}):")
    typer.echo(f"  families              {plan['families']}")
    typer.echo(f"  instances             {plan['instances']}")
    typer.echo(f"  runs per instance     {plan['runs_per_instance']}")
    typer.echo(f"  planned trajectories  {plan['planned_trajectories']}")
    ceiling = f"${budget_usd:.2f}" if budget_usd else "none"
    typer.echo(f"  budget ceiling        {ceiling}")

    _report_cost_estimate(plan["planned_trajectories"], budget_usd, subject_model, pricing_file)

    if dry_run or not live:
        typer.echo("  dry run: nothing sent, no cost incurred.")
        return

    from autoprobe.adapters.bfcl import BfclAdapter
    from autoprobe.evaluation.budget import BudgetExceeded, BudgetLedger
    from autoprobe.evaluation.openai_client import (
        MissingCredentialsError,
        build_client,
        load_dotenv_if_present,
    )
    from autoprobe.experiment.calibration import calibrate_families
    from autoprobe.schemas.archive import NicheCatalog
    from autoprobe.schemas.experiment import BenchmarkConfig, ModelConfig, PricingTable

    load_dotenv_if_present()
    ledger = BudgetLedger(
        PricingTable.from_yaml(pricing_file),
        budget_usd or 0.0,
        experiment_id=calibration_id,
        path=Path("outputs/calibrations") / calibration_id / "budget.json",
    )

    try:
        client = build_client(
            # temperature omitted: the gpt-5 family accepts only its default and
            # rejects an explicit value with a 400.
            ModelConfig(name=subject_model, provider="openai", temperature=None),
            ledger=ledger,
        )
        summaries, runs = calibrate_families(
            families,
            BfclAdapter(BenchmarkConfig.from_yaml("configs/bfcl_seeds.yaml", key="bfcl")),
            client,
            NicheCatalog.from_yaml("configs/niches.yaml"),
            calibration_id=calibration_id,
            runs_per_instance=runs,
            live=True,
        )
    except MissingCredentialsError as error:
        typer.secho(f"autoprobe calibrate: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=EXIT_USAGE) from error
    except BudgetExceeded as error:
        typer.secho(f"autoprobe calibrate: {error}", fg=typer.colors.RED, err=True)
        typer.echo(f"  spent so far: ${ledger.state.spent_usd:.4f}", err=True)
        raise typer.Exit(code=EXIT_USAGE) from error

    typer.echo(f"\nCalibration {calibration_id}:")
    typer.echo(f"  families evaluated    {len(summaries)}")
    typer.echo(f"  trajectories          {len(runs)}")
    typer.echo(f"  actual spend          ${ledger.state.spent_usd:.4f}")
    typer.echo(f"  remaining             ${ledger.remaining():.4f}")
    for summary in summaries:
        typer.echo(
            f"  {summary.family_id:32} pass_rate={summary.pass_rate:.2f} "
            f"({summary.evaluation_status})"
        )
    typer.echo(f"\nNext: autoprobe initialize-archive --from-calibration {calibration_id}")


@app.command("run")
def run(
    config: str | None = typer.Option(None, "--config", help="Path to an experiment YAML config."),
    strategy: str | None = typer.Option(
        None, "--strategy", help="Exploration strategy: random | novelty | autoprobe."
    ),
    live: bool = typer.Option(False, "--live", help="Issue real, paid API calls."),
    budget_usd: float | None = typer.Option(
        None, "--budget-usd", help="Hard spending ceiling in USD. Required with --live."
    ),
    resume: bool = typer.Option(False, "--resume", help="Resume an existing experiment."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing experiment."),
    initial_archive: str | None = typer.Option(
        None, "--initial-archive", help="Archive every strategy starts from."
    ),
) -> None:
    """Run the discovery loop: select niche, generate, validate, evaluate, archive."""
    _require_budget_for_live(live, budget_usd)
    if config is None:
        typer.secho("autoprobe run: --config is required.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=EXIT_USAGE)

    from autoprobe.experiment.pilot import run_experiment
    from autoprobe.schemas.experiment import ExperimentConfig

    experiment = ExperimentConfig.from_yaml(config)
    if live and not experiment.live:
        typer.secho(
            f"autoprobe run: {config} declares live: false. Change the config "
            f"deliberately rather than overriding it on the command line.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=EXIT_USAGE)

    wanted = [strategy] if strategy else experiment.strategy_names

    if experiment.live and not live:
        # A config saying `live: true` is not enough to send anything. Show what it
        # would cost and stop; sending requires typing --live.
        _report_run_estimate(experiment, wanted, config)
        return

    if budget_usd is not None:
        # The number typed on the command line is the number enforced. Letting the
        # config silently win would make a deliberately tighter ceiling a no-op.
        experiment = experiment.model_copy(
            update={
                "budget": experiment.budget.model_copy(update={"max_total_cost_usd": budget_usd})
            }
        )
        typer.echo(f"ceiling: ${budget_usd:.2f} per strategy (from --budget-usd)")
    from autoprobe.evaluation.budget import BudgetExceeded, UnpricedModelError
    from autoprobe.evaluation.model_client import ModelClientError

    summaries = []
    for name in wanted:
        try:
            summary = run_experiment(
                experiment,
                name,
                resume=resume,
                force=force,
                initial_archive_path=initial_archive,
            )
        except (ModelClientError, BudgetExceeded, UnpricedModelError) as error:
            # Report the cause, not a traceback: these are operator problems
            # (no key, no headroom, unpriced model), not defects to debug.
            typer.secho(f"autoprobe run [{name}]: {error}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=EXIT_USAGE) from error
        summaries.append(summary)
        typer.echo(
            f"{name:10} accepted={summary.accepted_families} "
            f"rejected={summary.rejected_families} "
            f"coverage={summary.coverage:.2f} "
            f"trajectories={summary.subject_trajectories} "
            f"spend=${summary.total_cost_usd:.4f}  [{summary.halt_reason}]"
        )

    total = sum(summary.total_cost_usd for summary in summaries)
    typer.echo(f"\ntotal spend: ${total:.4f}")
    for summary in summaries:
        typer.echo(f"  {summary.strategy:10} -> {summary.experiment_id}")


@app.command("run-group")
def run_group(
    config: str = typer.Option(..., "--config", help="Replicated experiment YAML."),
    repetitions: int | None = typer.Option(
        None, "--repetitions", help="Override the configured repetition count."
    ),
    live: bool = typer.Option(False, "--live", help="Issue real, paid API calls."),
    max_total_budget_usd: float | None = typer.Option(
        None, "--max-total-budget-usd", help="Hard group ceiling in USD. Required with --live."
    ),
    max_runs: int | None = typer.Option(
        None, "--max-runs", help="Stop after this many NEW runs. Use 3 for a smoke replicate."
    ),
    parallel: int = typer.Option(
        1, "--parallel", min=1, help="Run this many at once. Runs are independent; 3-5 is sane."
    ),
    aggregate_only: bool = typer.Option(
        False, "--aggregate-only", help="Skip execution; aggregate what is already on disk."
    ),
) -> None:
    """Run every (replicate, strategy) pair, then aggregate across replicates."""

    from autoprobe.analysis.aggregate import collect_run, write_aggregate
    from autoprobe.analysis.replication_figures import write_replication_figures
    from autoprobe.experiment.replication import GroupBudgetExceeded, GroupRunner, load_group
    from autoprobe.schemas.archive import NicheCatalog

    _require_budget_for_live(live, max_total_budget_usd)

    replication, experiment = load_group(config)
    if repetitions is not None:
        replication = replication.model_copy(
            update={"repetitions": repetitions, "seeds": replication.seeds[:repetitions]}
        )
        replication = type(replication).model_validate(replication.model_dump())
    if max_total_budget_usd is not None:
        replication = replication.model_copy(update={"max_total_cost_usd": max_total_budget_usd})
        replication = type(replication).model_validate(replication.model_dump())
    if not live:
        # Offline by default, exactly as `run` is: a config saying live: true is
        # not enough to send anything.
        experiment = experiment.model_copy(update={"live": False, "dry_run": True})

    runner = GroupRunner(replication, experiment)
    niches = NicheCatalog.from_yaml(experiment.niches_file)
    niche_count = len(niches.feasible_niche_ids)

    typer.echo(f"group          {replication.name}")
    arms = len(replication.canonical_strategies)
    typer.echo(
        f"schedule       {replication.repetitions} replicates x {arms} strategies "
        f"= {replication.total_runs} runs"
    )
    typer.echo(f"seeds          {replication.seeds}")
    typer.echo(f"per-run cap    ${replication.max_cost_per_strategy_run_usd:.2f}")
    typer.echo(f"group cap      ${replication.max_total_cost_usd:.2f}")
    typer.echo(f"live           {live}")
    typer.echo(f"parallel       {parallel}")

    if not aggregate_only:
        import time

        started_at = {}

        def progress(stage: str, key, detail: str) -> None:
            """Print as the group goes. Fifteen runs take hours, and a silent
            terminal is indistinguishable from a hung one."""
            stamp = time.strftime("%H:%M:%S")
            if stage == "group":
                typer.echo(f"\n[{stamp}] {detail}\n")
                return
            if stage == "failed":
                typer.secho(f"[{stamp}] !! {key.slug:32} FAILED  {detail}", fg=typer.colors.RED)
                return
            if stage == "start":
                started_at[key.slug] = time.monotonic()
                typer.secho(f"[{stamp}] -> {key.slug:32} started   ({detail})",
                            fg=typer.colors.CYAN)
                return
            elapsed = time.monotonic() - started_at.get(key.slug, time.monotonic())
            took = f"{int(elapsed // 60)}m{int(elapsed % 60):02d}s"
            typer.secho(
                f"[{stamp}] OK {key.slug:32} {took:>7}  {detail}",
                fg=typer.colors.GREEN,
            )

        try:
            outcomes = runner.run(
                live=live, max_runs=max_runs, on_event=progress, parallel=parallel
            )
        except GroupBudgetExceeded as error:
            typer.secho(f"autoprobe run-group: {error}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=EXIT_USAGE) from error
        failed = [o for o in outcomes if o.status == "failed"]
        if failed:
            typer.secho(
                f"\n{len(failed)} run(s) failed and were left resumable:",
                fg=typer.colors.RED,
            )
            for outcome in failed:
                typer.echo(f"  {outcome.key.slug:34} {outcome.detail[:90]}")
            typer.echo("  Re-run the same command to continue them from their checkpoints.")
        done = [o for o in outcomes if o.status == "completed"]
        typer.echo(f"\nran {len(done)} new run(s), spend ${sum(o.spend_usd for o in done):.4f}")
        for outcome in done:
            typer.echo(f"  {outcome.key.slug:34} ${outcome.spend_usd:.4f}")

    complete = [key for key in runner.all_keys() if runner.is_complete(key)]
    typer.echo(f"\ncomplete: {len(complete)}/{replication.total_runs}")
    if not complete:
        return

    problems = runner.verify()
    for problem in problems:
        typer.secho(f"  WARNING: {problem}", fg=typer.colors.YELLOW)

    metrics = [collect_run(runner.directory_for(key), niche_count) for key in complete]
    written = write_aggregate(metrics, runner.aggregate_dir)
    figures = write_replication_figures(metrics, runner.aggregate_dir / "figures")
    typer.echo(f"aggregate -> {written['csv']}")
    typer.echo(f"             {written['json']}")
    typer.echo(f"figures   -> {len(figures)} SVG in {runner.aggregate_dir / 'figures'}")

    if len(complete) < replication.total_runs:
        typer.secho(
            f"\n{replication.total_runs - len(complete)} run(s) still pending; the aggregate "
            f"above is partial and its spread is not yet the experiment's.",
            fg=typer.colors.YELLOW,
        )


@app.command("cluster")
def cluster(
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Single experiment."),
    experiment_group: str | None = typer.Option(
        None, "--experiment-group", help="Group of experiments to cluster together."
    ),
) -> None:
    """Cluster observed failures into emergent groups (discovered, not pre-defined)."""
    _not_implemented(
        "cluster",
        "Phase 18",
        f"embed and cluster family summaries (experiment_id={experiment_id}, "
        f"group={experiment_group})",
    )


@app.command("report")
def report(
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Single experiment."),
    experiment_group: str | None = typer.Option(
        None, "--experiment-group", help="Group of experiments to compare."
    ),
) -> None:
    """Render the markdown report, summary.json and figures for an experiment."""
    from pathlib import Path

    from autoprobe.analysis.report import collect, compare, write_report
    from autoprobe.schemas.archive import NicheCatalog
    from autoprobe.storage.jsonl import write_text_atomic
    from autoprobe.storage.repository import EXPERIMENTS_DIRNAME, REPLACED_MARKER

    if not experiment_id and not experiment_group:
        typer.secho(
            "autoprobe report: give --experiment-id or --experiment-group.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=EXIT_USAGE)

    niches = NicheCatalog.from_yaml("configs/niches.yaml")
    root = Path("outputs") / EXPERIMENTS_DIRNAME
    if experiment_id:
        wanted = [experiment_id]
    else:
        # A directory `--force` set aside is a real experiment that has been
        # superseded. Including it would compare a run against the run that
        # replaced it and report both as members of the group.
        wanted = sorted(
            path.name
            for path in root.glob(f"{experiment_group}-*")
            if (path / "manifest.json").exists() and REPLACED_MARKER not in path.name
        )

    if not wanted:
        typer.secho(
            f"autoprobe report: no experiment found in {root}", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(code=EXIT_USAGE)

    summaries = []
    for identifier in wanted:
        repository = ExperimentRepository(identifier, root="outputs")
        if not repository.experiment_exists():
            typer.secho(f"  skipped {identifier}: no manifest", fg=typer.colors.YELLOW)
            continue
        written = write_report(repository, niches, "outputs/reports")
        summaries.append(collect(repository, niches))
        typer.echo(f"{identifier} -> {written['markdown']}")

    if len(summaries) > 1 and experiment_group:
        from autoprobe.analysis.figures import write_figures
        from autoprobe.analysis.report import comparison_figures

        directory = Path("outputs/reports") / f"{experiment_group}-comparison"
        directory.mkdir(parents=True, exist_ok=True)
        comparison = directory / "comparison.md"
        write_text_atomic(comparison, compare(summaries))
        # Beside the markdown, so the relative links in it resolve.
        write_figures(directory / "figures", comparison_figures(summaries))
        typer.echo(f"comparison -> {comparison}")


@app.command("dashboard")
def dashboard(
    experiment_group: str | None = typer.Option(
        None, "--experiment-group", help="Group of experiments to display."
    ),
) -> None:
    """Launch the read-only Streamlit dashboard over existing outputs."""
    _not_implemented(
        "dashboard",
        "Phase 21",
        f"serve dashboard/app.py read-only over outputs (group={experiment_group})",
    )


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
