"""Experiment configuration schemas. Every one of them loads from YAML.

Two safety invariants are enforced at parse time rather than at call time, so a
misconfigured experiment fails before it can spend anything:

* ``live`` requires a positive cost ceiling;
* ``live`` and ``dry_run`` are mutually exclusive.

Credentials are structurally impossible here: ``extra="forbid"`` means a YAML file
containing ``api_key`` is rejected rather than loaded. Keys come from the
environment only.
"""

from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator

from autoprobe.schemas.base import StrictModel, YamlLoadable
from autoprobe.schemas.task import MIN_INSTANCES_PER_FAMILY

Provider = Literal["openai", "mock", "replay"]
StrategyName = Literal["random", "novelty", "acquisition"]
BenchmarkName = Literal["bfcl", "toolsandbox", "tau3", "mock"]

#: Default weights of the AutoProbe selection score (Phase 11). Configurable.
DEFAULT_AUTOPROBE_WEIGHTS: dict[str, float] = {
    "coverage_gap": 0.5,
    "uncertainty": 0.3,
    "recent_discovery_yield": 0.2,
}


class ModelConfig(YamlLoadable):
    """One model role. ``provider="mock"`` is the offline default."""

    name: str = Field(min_length=1)
    provider: Provider = "mock"
    #: None means "omit the parameter and take the provider's default". Required
    #: for models that reject any explicit temperature (the gpt-5 reasoning family
    #: allows only its default), where forcing 0.0 is a hard 400.
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    max_output_tokens: PositiveInt = 2048
    seed: int | None = None
    timeout_seconds: PositiveFloat = 120.0
    max_retries: int = Field(default=3, ge=0, le=10)

    @property
    def requires_network(self) -> bool:
        return self.provider == "openai"


class RunLimits(YamlLoadable):
    """Hard stops for a single trajectory, so one run cannot loop forever."""

    max_turns: PositiveInt = 10
    max_tool_calls: PositiveInt = 20
    timeout_seconds: PositiveFloat = 120.0


class BudgetConfig(YamlLoadable):
    """Spending ceilings. Enforced by the ledger before every call (Phase 7)."""

    max_total_cost_usd: NonNegativeFloat = 0.0
    max_cost_per_strategy_usd: NonNegativeFloat | None = None
    max_subject_trajectories: PositiveInt | None = None
    max_generator_attempts: PositiveInt | None = None
    pricing_file: str = "configs/pricing.yaml"

    @model_validator(mode="after")
    def _check_per_strategy_fits(self) -> "BudgetConfig":
        if (
            self.max_cost_per_strategy_usd is not None
            and self.max_cost_per_strategy_usd > self.max_total_cost_usd
        ):
            raise ValueError(
                f"max_cost_per_strategy_usd ({self.max_cost_per_strategy_usd}) exceeds "
                f"max_total_cost_usd ({self.max_total_cost_usd})"
            )
        return self


class StrategyConfig(YamlLoadable):
    """A selection strategy. Only target/parent selection may differ between these."""

    name: StrategyName
    weights: dict[str, float] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _apply_default_weights(cls, data: Any) -> Any:
        """Fill the AutoProbe score weights before validation rather than mutating after."""
        if isinstance(data, dict) and data.get("name") == "acquisition" and not data.get("weights"):
            return {**data, "weights": dict(DEFAULT_AUTOPROBE_WEIGHTS)}
        return data

    @model_validator(mode="after")
    def _check_weights(self) -> "StrategyConfig":
        if self.name == "acquisition":
            missing = set(DEFAULT_AUTOPROBE_WEIGHTS) - set(self.weights)
            if missing:
                raise ValueError(f"autoprobe weights missing: {sorted(missing)}")
        for key, value in self.weights.items():
            if value < 0:
                raise ValueError(f"weight {key!r} must be >= 0, got {value}")
        if self.weights and sum(self.weights.values()) <= 0:
            raise ValueError("weights must not all be zero")
        return self


class BenchmarkConfig(YamlLoadable):
    """A pinned benchmark subset. Version and licence are recorded, not inferred."""

    name: BenchmarkName
    version: str = Field(min_length=1)
    task_ids: list[str] = Field(default_factory=list)
    commit: str | None = None
    licence: str | None = None
    downloaded_at: str | None = None
    install_method: str | None = None
    data_dir: str | None = None

    @model_validator(mode="after")
    def _check_task_ids_unique(self) -> "BenchmarkConfig":
        duplicates = {task_id for task_id in self.task_ids if self.task_ids.count(task_id) > 1}
        if duplicates:
            raise ValueError(f"duplicate task_ids: {sorted(duplicates)}")
        return self


class ExperimentConfig(YamlLoadable):
    """Everything needed to reproduce one experiment.

    The whole object is hashed into the experiment_id (Phase 2), so any field that
    changes behaviour belongs here rather than in a CLI flag.
    """

    experiment_group: str = Field(min_length=1)
    description: str = ""
    seed: int = 0

    scientist: ModelConfig
    subject: ModelConfig
    benchmark: BenchmarkConfig
    strategies: list[StrategyConfig] = Field(min_length=1)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    limits: RunLimits = Field(default_factory=RunLimits)

    # Per-strategy work ceilings. Shared by every strategy: fairness requires that
    # only target and parent selection differ.
    target_accepted_families: PositiveInt = 10
    max_generator_attempts: PositiveInt = 20
    instances_per_family: PositiveInt = 5
    runs_per_instance: PositiveInt = 3

    live: bool = False
    dry_run: bool = True

    niches_file: str = "configs/niches.yaml"
    descriptors_file: str = "configs/descriptors.frozen.yaml"
    output_dir: str = "outputs"

    @model_validator(mode="after")
    def _check_safety_and_fairness(self) -> "ExperimentConfig":
        if self.instances_per_family < MIN_INSTANCES_PER_FAMILY:
            raise ValueError(
                f"instances_per_family must be >= {MIN_INSTANCES_PER_FAMILY}, "
                f"got {self.instances_per_family}"
            )

        if self.live and self.dry_run:
            raise ValueError(
                "live and dry_run are mutually exclusive: dry_run estimates without "
                "sending anything. Set dry_run: false to actually run live."
            )
        if self.live and self.budget.max_total_cost_usd <= 0:
            raise ValueError(
                "a live experiment requires budget.max_total_cost_usd > 0; "
                "no API call may be made without an explicit ceiling"
            )
        if not self.live:
            for role, model in (("scientist", self.scientist), ("subject", self.subject)):
                if model.requires_network:
                    raise ValueError(
                        f"{role} uses provider {model.provider!r} but the experiment is not "
                        f"live; offline runs must use the mock or replay provider"
                    )

        names = [strategy.name for strategy in self.strategies]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ValueError(f"duplicate strategies: {sorted(duplicates)}")
        return self

    @property
    def strategy_names(self) -> list[str]:
        return [strategy.name for strategy in self.strategies]

    def get_strategy(self, name: str) -> StrategyConfig:
        for strategy in self.strategies:
            if strategy.name == name:
                return strategy
        raise KeyError(f"strategy {name!r} is not configured; available: {self.strategy_names}")


class PricingEntry(StrictModel):
    """Per-model prices, in USD per million tokens."""

    input_per_million_usd: NonNegativeFloat
    output_per_million_usd: NonNegativeFloat
    cached_input_per_million_usd: NonNegativeFloat = 0.0


class PricingTable(YamlLoadable):
    """configs/pricing.yaml. Dated, because prices change and estimates must be auditable."""

    last_verified: str = Field(min_length=1)
    #: Where the figures were transcribed from, so a disputed cost is traceable.
    source: str | None = None
    models: dict[str, PricingEntry] = Field(default_factory=dict)

    def get(self, model_name: str) -> PricingEntry:
        if model_name not in self.models:
            raise KeyError(
                f"no price for model {model_name!r} in the pricing table "
                f"(last verified {self.last_verified}); refusing to estimate a cost"
            )
        return self.models[model_name]
