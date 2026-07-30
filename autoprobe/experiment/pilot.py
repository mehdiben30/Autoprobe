"""Assembling and running one strategy from a configuration file.

The assembly is the fairness guarantee made concrete: every strategy is handed the
same adapter, the same scientist client, the same subject client, the same
validator, the same limits and the same initial archive. Only the strategy object
differs, and it only decides target and parents.

The archive is *copied* per strategy rather than rebuilt, so three runs cannot
diverge at the starting line through any non-determinism in construction.
"""

import shutil
from pathlib import Path

from autoprobe.adapters.base import BenchmarkAdapter
from autoprobe.adapters.mock import MockAdapter
from autoprobe.archive.qd_archive import QDArchive
from autoprobe.evaluation.budget import BudgetLedger
from autoprobe.evaluation.model_client import MockModelClient, ModelClient
from autoprobe.evaluation.subject_runner import SubjectRunner
from autoprobe.experiment.runner import ExperimentRunner, ExperimentSummary
from autoprobe.exploration import build_strategy
from autoprobe.generation.offline import SyntheticScientistClient
from autoprobe.generation.scientist import Scientist
from autoprobe.schemas.archive import ArchiveState, NicheCatalog
from autoprobe.schemas.experiment import ExperimentConfig, PricingTable
from autoprobe.schemas.task import TaskFamily
from autoprobe.storage.jsonl import read_json, read_jsonl
from autoprobe.storage.repository import ExperimentRepository


def build_adapter(config: ExperimentConfig) -> BenchmarkAdapter:
    if config.benchmark.name == "mock":
        return MockAdapter()
    if config.benchmark.name == "bfcl":
        from autoprobe.adapters.bfcl import BfclAdapter

        return BfclAdapter(config.benchmark)
    raise ValueError(f"no adapter for benchmark {config.benchmark.name!r}")


def build_scientist_client(config: ExperimentConfig, ledger: BudgetLedger | None) -> ModelClient:
    if not config.live:
        # Templates, not discoveries -- see autoprobe.generation.offline.
        return SyntheticScientistClient(
            model_name=config.scientist.name, instances=config.instances_per_family
        )
    from autoprobe.evaluation.openai_client import build_client

    return build_client(config.scientist, ledger)


def build_subject_client(config: ExperimentConfig, ledger: BudgetLedger | None) -> ModelClient:
    if not config.live:
        return MockModelClient("succeed", model_name=config.subject.name)
    from autoprobe.evaluation.openai_client import build_client

    return build_client(config.subject, ledger)


def load_initial_archive(path: str | Path | None, niches: NicheCatalog) -> QDArchive:
    """The archive every strategy starts from. Copied, never rebuilt."""
    if path is None:
        return QDArchive(niches)
    state = ArchiveState.model_validate(read_json(path))
    return QDArchive.deserialize(state, niches)


DEFAULT_SEED_FAMILIES = "outputs/seeds/bfcl/validated_initial_families.jsonl"


def load_initial_families(path: str | Path | None) -> list[TaskFamily]:
    """The seed families behind the initial archive.

    The archive stores ids; without the families themselves the scientist gets no
    parents, novelty compares against nothing, and the Novelty strategy has no
    distances to choose between.
    """
    if path is None:
        return []
    source = Path(path)
    if not source.exists():
        return []
    return read_jsonl(source, TaskFamily)


def run_experiment(
    config: ExperimentConfig,
    strategy_name: str,
    *,
    resume: bool = False,
    force: bool = False,
    initial_archive_path: str | Path | None = None,
    seed_families_path: str | Path | None = DEFAULT_SEED_FAMILIES,
    max_iterations: int | None = None,
    directory: str | Path | None = None,
) -> ExperimentSummary:
    """Run one strategy to its limits and return what it produced."""
    if config.live:
        # Credentials come from the environment at call time. Loading .env here
        # rather than in one CLI command keeps every live entry point equivalent.
        from autoprobe.evaluation.openai_client import load_dotenv_if_present

        load_dotenv_if_present()

    niches = NicheCatalog.from_yaml(config.niches_file)
    repository = ExperimentRepository.open(
        config, strategy=strategy_name, resume=resume, force=force, directory=directory
    )

    ledger = BudgetLedger.load(
        repository.budget_path,
        PricingTable.from_yaml(config.budget.pricing_file),
        config.budget.max_total_cost_usd,
        experiment_id=repository.experiment_id,
    )

    adapter = build_adapter(config)
    scientist = Scientist(
        build_scientist_client(config, ledger),
        adapter_name=adapter.name,
        scorer_name=_scorer_for(adapter),
        strategy=strategy_name,
        max_attempts=3,
    )
    subject_runner = SubjectRunner(
        adapter, build_subject_client(config, ledger), limits=config.limits
    )

    # A fresh experiment starts from the shared archive; a resumed one from its own.
    initial = load_initial_archive(initial_archive_path, niches)
    if initial_archive_path is not None and not repository.archive_path.exists():
        shutil.copyfile(initial_archive_path, repository.archive_path)

    runner = ExperimentRunner.resume(
        config,
        build_strategy(config.get_strategy(strategy_name)),
        scientist,
        adapter,
        subject_runner,
        niches,
        repository,
        initial_archive=initial,
        initial_families=load_initial_families(seed_families_path),
        ledger=ledger,
    )
    return runner.run(max_iterations=max_iterations)


def _scorer_for(adapter: BenchmarkAdapter) -> str:
    return "bfcl.ast_checker" if adapter.name == "bfcl" else "mock.expected_tool_calls"
