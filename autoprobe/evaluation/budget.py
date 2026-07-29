"""The spending ceiling, enforced before every call rather than reported after.

The order matters and is not negotiable:

1. estimate the **maximum** the next call could cost -- prompt tokens are known,
   output tokens are not, so the configured `max_output_tokens` is assumed;
2. refuse the call outright if that maximum could breach the ceiling;
3. only then send it;
4. record the **actual** usage the provider reports, and persist immediately.

Estimating the worst case rather than the likely case is the whole point: a
ceiling that is only checked against an average is not a ceiling.

Two other refusals, both deliberate:

* a model with no entry in pricing.yaml cannot be run at all. Guessing its price
  would make every subsequent ceiling meaningless.
* cached input is billed as a discounted *subset* of the input tokens, not as an
  extra. Adding them would silently overcharge and stop runs early.
"""

from datetime import date, datetime, timezone
from pathlib import Path

from pydantic import Field, NonNegativeFloat, NonNegativeInt

from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.experiment import PricingEntry, PricingTable
from autoprobe.schemas.trajectory import TokenUsage
from autoprobe.storage.jsonl import read_json, write_json_atomic

#: Characters per token. Only ever used for the pre-flight estimate; every
#: recorded figure comes from the provider's own usage report.
CHARS_PER_TOKEN = 4

#: Beyond this, the price table is old enough that its numbers should be checked.
PRICING_STALE_AFTER_DAYS = 90


class BudgetExceeded(RuntimeError):
    """The next call was refused because it could breach the ceiling."""


class UnpricedModelError(RuntimeError):
    """A model has no price, so its cost cannot be bounded."""


def estimate_tokens(text: str) -> int:
    """Rough token count for a pre-flight estimate. Never used for accounting."""
    return max(1, len(text) // CHARS_PER_TOKEN)


class CostBreakdown(StrictModel):
    """What one call cost, split so an unexpected bill can be traced."""

    input_usd: NonNegativeFloat = 0.0
    cached_input_usd: NonNegativeFloat = 0.0
    output_usd: NonNegativeFloat = 0.0

    @property
    def total_usd(self) -> float:
        return self.input_usd + self.cached_input_usd + self.output_usd


def compute_cost(usage: TokenUsage, entry: PricingEntry) -> CostBreakdown:
    """Price one call's usage.

    Cached tokens are a discounted subset of the input, so the uncached remainder
    is billed at the full rate and the cached part at the cached rate.
    """
    uncached = max(0, usage.input_tokens - usage.cached_input_tokens)
    return CostBreakdown(
        input_usd=uncached * entry.input_per_million_usd / 1_000_000,
        cached_input_usd=(
            usage.cached_input_tokens * entry.cached_input_per_million_usd / 1_000_000
        ),
        output_usd=usage.output_tokens * entry.output_per_million_usd / 1_000_000,
    )


class BudgetState(StrictModel):
    """The persisted ledger. Written after every recorded call."""

    experiment_id: str = "offline"
    max_total_cost_usd: NonNegativeFloat = 0.0
    spent_usd: NonNegativeFloat = 0.0
    calls: NonNegativeInt = 0
    refused_calls: NonNegativeInt = 0
    input_tokens: NonNegativeInt = 0
    cached_input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    per_model_usd: dict[str, float] = Field(default_factory=dict)
    pricing_last_verified: str | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BudgetLedger:
    """Enforces a hard spending ceiling across an experiment."""

    def __init__(
        self,
        pricing: PricingTable,
        max_total_cost_usd: float,
        *,
        experiment_id: str = "offline",
        state: BudgetState | None = None,
        path: str | Path | None = None,
    ) -> None:
        if max_total_cost_usd < 0:
            raise ValueError("a spending ceiling cannot be negative")
        self.pricing = pricing
        self.path = Path(path) if path is not None else None
        self.state = state or BudgetState(
            experiment_id=experiment_id,
            max_total_cost_usd=max_total_cost_usd,
            pricing_last_verified=pricing.last_verified,
        )
        # A reloaded ledger keeps its own history but adopts the ceiling in force.
        self.state.max_total_cost_usd = max_total_cost_usd

    # -- pricing ------------------------------------------------------------- #

    def price_of(self, model_name: str) -> PricingEntry:
        try:
            return self.pricing.get(model_name)
        except KeyError as error:
            raise UnpricedModelError(
                f"{model_name!r} has no entry in the pricing table (last verified "
                f"{self.pricing.last_verified}). Add it to configs/pricing.yaml; "
                f"AutoProbe refuses to run a model whose cost it cannot bound."
            ) from error

    def pricing_age_days(self) -> int | None:
        try:
            verified = date.fromisoformat(self.pricing.last_verified)
        except ValueError:
            return None
        return (date.today() - verified).days

    def pricing_warning(self) -> str | None:
        """A loud note when the table is old. Warns rather than blocks."""
        age = self.pricing_age_days()
        if age is None:
            return (
                f"pricing.yaml has an unparseable last_verified "
                f"({self.pricing.last_verified!r}); its prices cannot be dated."
            )
        if age > PRICING_STALE_AFTER_DAYS:
            return (
                f"pricing.yaml was last verified {age} days ago; every cost estimate "
                f"below may be wrong. Re-check {self.pricing.last_verified} against "
                f"the provider's current prices."
            )
        return None

    # -- before a call -------------------------------------------------------- #

    def estimate(
        self,
        model_name: str,
        input_tokens: int,
        max_output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> CostBreakdown:
        """The most this call could cost, assuming the output runs to its limit."""
        entry = self.price_of(model_name)
        usage = TokenUsage(
            input_tokens=input_tokens,
            cached_input_tokens=min(cached_input_tokens, input_tokens),
            output_tokens=max_output_tokens,
        )
        return compute_cost(usage, entry)

    def remaining(self) -> float:
        return max(0.0, self.state.max_total_cost_usd - self.state.spent_usd)

    def can_start(
        self,
        model_name: str,
        input_tokens: int,
        max_output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> bool:
        """Whether the worst case for this call still fits under the ceiling."""
        worst_case = self.estimate(
            model_name, input_tokens, max_output_tokens, cached_input_tokens
        ).total_usd
        return self.state.spent_usd + worst_case <= self.state.max_total_cost_usd

    def ensure_can_start(
        self,
        model_name: str,
        input_tokens: int,
        max_output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> CostBreakdown:
        """Raise unless the call fits. Counts the refusal so it is visible later."""
        worst_case = self.estimate(model_name, input_tokens, max_output_tokens, cached_input_tokens)
        if self.state.spent_usd + worst_case.total_usd > self.state.max_total_cost_usd:
            self.state.refused_calls += 1
            self.save()
            raise BudgetExceeded(
                f"refusing to call {model_name!r}: it could cost up to "
                f"${worst_case.total_usd:.4f}, and only ${self.remaining():.4f} of the "
                f"${self.state.max_total_cost_usd:.2f} ceiling remains "
                f"(${self.state.spent_usd:.4f} already spent over {self.state.calls} calls)."
            )
        return worst_case

    # -- after a call --------------------------------------------------------- #

    def record(self, model_name: str, usage: TokenUsage) -> CostBreakdown:
        """Charge the actual usage the provider reported, and persist at once."""
        cost = compute_cost(usage, self.price_of(model_name))
        self.state.spent_usd += cost.total_usd
        self.state.calls += 1
        self.state.input_tokens += usage.input_tokens
        self.state.cached_input_tokens += usage.cached_input_tokens
        self.state.output_tokens += usage.output_tokens
        self.state.per_model_usd[model_name] = (
            self.state.per_model_usd.get(model_name, 0.0) + cost.total_usd
        )
        self.state.updated_at = datetime.now(timezone.utc)
        self.save()
        return cost

    @property
    def exhausted(self) -> bool:
        """True once the ceiling has actually been reached by spending.

        A zero ceiling is *not* exhausted. An offline pilot runs with a ceiling of
        $0 and free models: nothing is being spent, so there is nothing to run out
        of, and treating it as exhausted would halt the loop before its first turn.
        Whether an individual call fits is `can_start`, which handles zero
        correctly on its own.
        """
        return (
            self.state.max_total_cost_usd > 0
            and self.state.spent_usd >= self.state.max_total_cost_usd
        )

    # -- persistence ---------------------------------------------------------- #

    def save(self, path: str | Path | None = None) -> Path | None:
        target = Path(path) if path is not None else self.path
        if target is None:
            return None
        write_json_atomic(target, self.state)
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        pricing: PricingTable,
        max_total_cost_usd: float,
        *,
        experiment_id: str = "offline",
    ) -> "BudgetLedger":
        """Resume a ledger. A missing file starts a fresh one at zero spent."""
        payload = read_json(path, missing_ok=True)
        state = BudgetState.model_validate(payload) if payload else None
        return cls(
            pricing,
            max_total_cost_usd,
            experiment_id=experiment_id,
            state=state,
            path=path,
        )

    def summary(self) -> dict[str, float | int | str | None]:
        return {
            "spent_usd": round(self.state.spent_usd, 6),
            "remaining_usd": round(self.remaining(), 6),
            "ceiling_usd": self.state.max_total_cost_usd,
            "calls": self.state.calls,
            "refused_calls": self.state.refused_calls,
            "input_tokens": self.state.input_tokens,
            "cached_input_tokens": self.state.cached_input_tokens,
            "output_tokens": self.state.output_tokens,
            "pricing_last_verified": self.state.pricing_last_verified,
        }
