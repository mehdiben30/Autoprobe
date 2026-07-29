"""Calibrate the validated initial families, offline or live.

    python scripts/run_calibration.py                       # offline, mock subject
    python scripts/run_calibration.py --live --budget-usd 1 --subject-model gpt-5-mini

Live runs need OPENAI_API_KEY in the environment (a .env file is read if present)
and always require an explicit --budget-usd. The ledger refuses the first call
that could breach it, so the ceiling holds even if the plan was underestimated.
"""

import argparse
import sys
from pathlib import Path

from autoprobe.adapters.bfcl import BfclAdapter
from autoprobe.evaluation.budget import BudgetExceeded, BudgetLedger
from autoprobe.evaluation.model_client import MockModelClient
from autoprobe.evaluation.openai_client import (
    MissingCredentialsError,
    build_client,
    load_dotenv_if_present,
)
from autoprobe.experiment.calibration import calibrate_families, estimate
from autoprobe.schemas.archive import NicheCatalog
from autoprobe.schemas.experiment import BenchmarkConfig, ModelConfig, PricingTable
from autoprobe.schemas.task import TaskFamily
from autoprobe.storage.jsonl import read_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds-dir", default="outputs/seeds/bfcl")
    parser.add_argument("--calibration-id", default="calibration")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--family-limit", type=int, default=0, help="0 means all")
    parser.add_argument("--subject-model", default="mock-subject")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--budget-usd", type=float, default=None)
    parser.add_argument("--pricing-file", default="configs/pricing.yaml")
    parser.add_argument("--niches-file", default="configs/niches.yaml")
    arguments = parser.parse_args(argv)

    if arguments.live and arguments.budget_usd is None:
        print("error: --live requires an explicit --budget-usd ceiling", file=sys.stderr)
        return 2

    validated = Path(arguments.seeds_dir) / "validated_initial_families.jsonl"
    if not validated.exists():
        print(
            f"error: no validated families at {validated}. "
            f"Run: autoprobe build-initial-families --benchmark bfcl",
            file=sys.stderr,
        )
        return 2

    families = read_jsonl(validated, TaskFamily, missing_ok=False)
    if arguments.family_limit:
        families = families[: arguments.family_limit]

    plan = estimate(families, arguments.runs)
    print(f"families {plan['families']}, trajectories {plan['planned_trajectories']}")

    ledger = BudgetLedger(
        PricingTable.from_yaml(arguments.pricing_file),
        arguments.budget_usd or 0.0,
        experiment_id=arguments.calibration_id,
        path=Path("outputs/calibrations") / arguments.calibration_id / "budget.json",
    )
    warning = ledger.pricing_warning()
    if warning:
        print(f"WARNING: {warning}", file=sys.stderr)

    if arguments.live:
        load_dotenv_if_present()
        try:
            client = build_client(
                # temperature omitted: the gpt-5 family rejects an explicit value.
                ModelConfig(name=arguments.subject_model, provider="openai", temperature=None),
                ledger=ledger,
            )
        except MissingCredentialsError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    else:
        client = MockModelClient(model_name=arguments.subject_model)

    adapter = BfclAdapter(BenchmarkConfig.from_yaml("configs/bfcl_seeds.yaml", key="bfcl"))
    try:
        summaries, runs = calibrate_families(
            families,
            adapter,
            client,
            NicheCatalog.from_yaml(arguments.niches_file),
            calibration_id=arguments.calibration_id,
            runs_per_instance=arguments.runs,
            live=arguments.live,
        )
    except BudgetExceeded as error:
        print(f"error: {error}", file=sys.stderr)
        print(f"spent so far: ${ledger.state.spent_usd:.4f}", file=sys.stderr)
        return 2

    print(f"evaluated {len(summaries)} families over {len(runs)} trajectories")
    for summary in summaries:
        print(
            f"  {summary.family_id:32} pass_rate={summary.pass_rate:.2f} "
            f"({summary.evaluation_status})"
        )
    print(f"spent ${ledger.state.spent_usd:.4f} of ${ledger.state.max_total_cost_usd:.2f}")
    print(f"next: autoprobe initialize-archive --from-calibration {arguments.calibration_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
