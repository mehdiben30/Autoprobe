"""Replication: the same experiment run several times, so a difference can be read.

One run per strategy answers "what happened once". It cannot answer "does this
strategy do better", because a single stochastic run has no spread to compare
against. This schema declares the repetitions and the seeds that make the second
question askable.

Two invariants are enforced here rather than at call time, because both are ways
of accidentally reporting a comparison that is not one:

* **every strategy sees the same seed list.** Replicate *i* means the same seed
  for all three arms, so the arms can be differenced pairwise within a replicate
  and the seed cancels. Giving each arm its own seeds would leave seed variance
  inside every difference.
* **the statistical unit is the replicate, never the trajectory.** 15 runs of 270
  trajectories is 5 observations per strategy, not 1,350. Nothing here exposes a
  trajectory count as a sample size.
"""

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from autoprobe.schemas.base import StrictModel, YamlLoadable

#: What the report calls each arm, against the identifier the code uses. Both are
#: accepted in configuration so a file written from the paper's vocabulary loads.
STRATEGY_ALIASES = {
    "uniform": "random",
    "autoprobe": "acquisition",
    "novelty_guided": "novelty",
}


def canonical_strategy(name: str) -> str:
    """The code's name for a strategy, whichever name the config used."""
    return STRATEGY_ALIASES.get(name.strip().lower(), name.strip().lower())


class ReplicationConfig(YamlLoadable):
    """How many times to repeat the experiment, with which seeds, under what ceiling."""

    name: str = Field(min_length=1)
    repetitions: PositiveInt = 5
    seeds: list[int] = Field(min_length=1)
    strategies: list[str] = Field(min_length=1)

    #: Ceiling for ONE (replicate, strategy) run. Enforced by that run's own ledger.
    max_cost_per_strategy_run_usd: PositiveFloat = 0.80
    #: Ceiling for the whole group. Checked before each run against what the
    #: group has already spent, so the group stops rather than overshooting.
    max_total_cost_usd: PositiveFloat = 12.00

    #: The archive every run starts from. One file, hashed and verified per run.
    initial_archive: str = Field(min_length=1)
    output_dir: str = "outputs"

    @model_validator(mode="after")
    def _check_replication_is_comparable(self) -> "ReplicationConfig":
        if len(self.seeds) != self.repetitions:
            raise ValueError(
                f"{len(self.seeds)} seeds for {self.repetitions} repetitions: a replicate "
                f"without its own seed would silently reuse another's, and two runs sharing "
                f"a seed are not two observations"
            )
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"duplicate seeds in {self.seeds}: replicates must be independent")
        canonical = [canonical_strategy(name) for name in self.strategies]
        if len(set(canonical)) != len(canonical):
            raise ValueError(f"a strategy is listed twice in {self.strategies}")

        worst_case = self.max_cost_per_strategy_run_usd * self.total_runs
        if worst_case > self.max_total_cost_usd:
            raise ValueError(
                f"{self.total_runs} runs at ${self.max_cost_per_strategy_run_usd:.2f} could "
                f"reach ${worst_case:.2f}, above the ${self.max_total_cost_usd:.2f} group "
                f"ceiling. Lower the per-run ceiling, raise the group ceiling, or run fewer "
                f"repetitions -- a group ceiling below the sum of its parts is not a ceiling"
            )
        return self

    @property
    def canonical_strategies(self) -> list[str]:
        return [canonical_strategy(name) for name in self.strategies]

    @property
    def total_runs(self) -> int:
        return self.repetitions * len(self.strategies)

    def schedule(self) -> list[tuple[int, int, str]]:
        """Every ``(replicate_id, replicate_seed, strategy)`` to run, in order.

        Replicate-major: replicate 1 runs all strategies before replicate 2
        starts. If the group is interrupted the completed replicates are whole,
        and a whole replicate is what a paired difference needs.
        """
        return [
            (index + 1, seed, strategy)
            for index, seed in enumerate(self.seeds)
            for strategy in self.canonical_strategies
        ]


class RunKey(StrictModel):
    """Identifies one ``(replicate, strategy)`` run within a group."""

    replicate_id: PositiveInt
    replicate_seed: int
    strategy: str = Field(min_length=1)

    @property
    def slug(self) -> str:
        return f"replicate_{self.replicate_id:02d}/{self.strategy}"


class GroupManifest(StrictModel):
    """Written once at group creation, checked before every run.

    The archive digest is the fairness guarantee made checkable: if two runs
    started from different archives their coverage numbers are not comparable,
    and the only way to know is to have recorded it.
    """

    name: str = Field(min_length=1)
    repetitions: PositiveInt
    seeds: list[int]
    strategies: list[str]
    total_runs: PositiveInt
    config_digest: str = Field(min_length=1)
    initial_archive_digest: str = Field(min_length=1)
    initial_archive_path: str
    generator_model: str
    subject_model: str
    max_cost_per_strategy_run_usd: float
    max_total_cost_usd: float
    autoprobe_version: str
    created_at: str
    schema_version: int = 1
