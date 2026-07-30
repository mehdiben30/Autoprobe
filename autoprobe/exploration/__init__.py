"""The three exploration strategies under comparison.

They differ in exactly two decisions -- which niche to target, and which parents
to show the scientist. Everything else is shared, so a difference in their results
is attributable to the selection rule and to nothing else.
"""

import random

from autoprobe.exploration.acquisition_strategy import (
    AcquisitionStrategy,
    coverage_gap,
    uncertainty,
)
from autoprobe.exploration.base import (
    DEFAULT_MEMORY_WINDOW,
    ExplorationMemory,
    ExplorationStrategy,
    SelectionTarget,
    best_by_score,
)
from autoprobe.exploration.novelty_strategy import NOVELTY_PROMPT_HINT, NoveltyStrategy
from autoprobe.exploration.random_strategy import RandomStrategy
from autoprobe.schemas.experiment import StrategyConfig

STRATEGIES: dict[str, type[ExplorationStrategy]] = {
    RandomStrategy.name: RandomStrategy,
    NoveltyStrategy.name: NoveltyStrategy,
    AcquisitionStrategy.name: AcquisitionStrategy,
}


def build_strategy(
    config: StrategyConfig, *, memory: ExplorationMemory | None = None
) -> ExplorationStrategy:
    """Construct the strategy a config names. Unknown names are refused loudly."""
    if config.name not in STRATEGIES:
        raise KeyError(f"unknown strategy {config.name!r}; available: {sorted(STRATEGIES)}")

    max_parents = int(config.parameters.get("max_parents", 2))
    if config.name == AcquisitionStrategy.name:
        return AcquisitionStrategy(
            weights=config.weights or None, max_parents=max_parents, memory=memory
        )
    return STRATEGIES[config.name](max_parents=max_parents, memory=memory)


def seeded_rng(seed: int, strategy_name: str) -> random.Random:
    """A per-strategy stream from one experiment seed.

    Derived rather than shared so the three strategies do not consume each other's
    random numbers, while the whole comparison still reproduces from one seed.
    """
    return random.Random(f"{seed}:{strategy_name}")


__all__ = [
    "DEFAULT_MEMORY_WINDOW",
    "NOVELTY_PROMPT_HINT",
    "STRATEGIES",
    "AcquisitionStrategy",
    "ExplorationMemory",
    "ExplorationStrategy",
    "NoveltyStrategy",
    "RandomStrategy",
    "SelectionTarget",
    "best_by_score",
    "build_strategy",
    "coverage_gap",
    "seeded_rng",
    "uncertainty",
]
