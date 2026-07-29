"""Build the seed bank from a pinned benchmark subset.

    python scripts/build_seed_bank.py
    python scripts/build_seed_bank.py --show-selection   # reproduce the pinned ids

``--show-selection`` re-runs the documented selection rule so the ids recorded in
configs/bfcl_seeds.yaml can be verified against the data, rather than trusted.
"""

import argparse
import random
import sys

from autoprobe.adapters.bfcl import NO_CALL_CATEGORIES, BfclDataset
from autoprobe.schemas.experiment import BenchmarkConfig

#: The selection rule, fixed before any model was run. See configs/bfcl_seeds.yaml.
SELECTION_SEED = 0
SEEDS_PER_CATEGORY = 3
CATEGORY_ORDER = ["simple", "irrelevance", "parallel", "multiple"]


def reproduce_selection(dataset: BfclDataset) -> dict[str, list[str]]:
    """Re-derive the pinned task ids. Depends only on the data, never on a model."""
    rng = random.Random(SELECTION_SEED)
    chosen: dict[str, list[str]] = {}
    for category in CATEGORY_ORDER:
        ids = [record["id"] for record in dataset.records(category)]
        if category not in NO_CALL_CATEGORIES:
            available = dataset.ground_truths(category)
            ids = [task_id for task_id in ids if task_id in available]
        chosen[category] = sorted(rng.sample(ids, SEEDS_PER_CATEGORY))
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/bfcl_seeds.yaml")
    parser.add_argument("--output-dir", default="outputs/seed_bank")
    parser.add_argument("--show-selection", action="store_true")
    arguments = parser.parse_args(argv)

    config = BenchmarkConfig.from_yaml(arguments.config, key="bfcl")

    if arguments.show_selection:
        chosen = reproduce_selection(BfclDataset(config.data_dir))
        derived = sorted(task_id for ids in chosen.values() for task_id in ids)
        for category in CATEGORY_ORDER:
            print(f"{category:12} {chosen[category]}")
        if derived == sorted(config.task_ids):
            print("\nOK: the pinned task ids reproduce exactly.")
            return 0
        print("\nMISMATCH: the pinned ids differ from the rule.", file=sys.stderr)
        print(f"  pinned : {sorted(config.task_ids)}", file=sys.stderr)
        print(f"  derived: {derived}", file=sys.stderr)
        return 1

    from autoprobe.cli import build_seeds

    build_seeds(benchmark="bfcl", config=arguments.config, output_dir=arguments.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
