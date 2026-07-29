"""Phase 7 tests: the ceiling holds before a call is ever made."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from autoprobe.evaluation import (
    BudgetExceeded,
    BudgetLedger,
    BudgetState,
    UnpricedModelError,
    compute_cost,
    estimate_tokens,
)
from autoprobe.schemas import PricingEntry, PricingTable, TokenUsage

PRICING_FILE = Path(__file__).resolve().parents[2] / "configs" / "pricing.yaml"

TABLE = PricingTable(
    last_verified=date.today().isoformat(),
    models={
        # $1 per million in, $0.10 cached, $2 per million out: round numbers so the
        # arithmetic in these tests is checkable by hand.
        "test-model": PricingEntry(
            input_per_million_usd=1.0,
            cached_input_per_million_usd=0.10,
            output_per_million_usd=2.0,
        ),
        "free-model": PricingEntry(
            input_per_million_usd=0.0,
            cached_input_per_million_usd=0.0,
            output_per_million_usd=0.0,
        ),
    },
)


def ledger(ceiling=1.0, **kwargs):
    return BudgetLedger(TABLE, ceiling, **kwargs)


# --------------------------------------------------------------------------- #
# Cost arithmetic
# --------------------------------------------------------------------------- #


def test_input_tokens_are_priced():
    cost = compute_cost(TokenUsage(input_tokens=1_000_000), TABLE.get("test-model"))
    assert cost.input_usd == pytest.approx(1.0)
    assert cost.total_usd == pytest.approx(1.0)


def test_output_tokens_are_priced():
    cost = compute_cost(TokenUsage(output_tokens=1_000_000), TABLE.get("test-model"))
    assert cost.output_usd == pytest.approx(2.0)


def test_cached_tokens_are_a_discounted_subset_not_an_extra():
    """Billing them on top of the input would overcharge and stop runs early."""
    usage = TokenUsage(input_tokens=1_000_000, cached_input_tokens=400_000)
    cost = compute_cost(usage, TABLE.get("test-model"))

    assert cost.input_usd == pytest.approx(0.6), "600k uncached at $1/M"
    assert cost.cached_input_usd == pytest.approx(0.04), "400k cached at $0.10/M"
    assert cost.total_usd == pytest.approx(0.64)
    # Not 1.04: the cached tokens are part of the input, not additional to it.
    assert cost.total_usd < 1.0


def test_a_fully_cached_prompt_costs_the_cached_rate():
    usage = TokenUsage(input_tokens=1_000_000, cached_input_tokens=1_000_000)
    assert compute_cost(usage, TABLE.get("test-model")).total_usd == pytest.approx(0.10)


def test_combined_usage_adds_up():
    usage = TokenUsage(input_tokens=500_000, cached_input_tokens=100_000, output_tokens=250_000)
    cost = compute_cost(usage, TABLE.get("test-model"))
    assert cost.total_usd == pytest.approx(0.4 + 0.01 + 0.5)


# --------------------------------------------------------------------------- #
# The ceiling
# --------------------------------------------------------------------------- #


def test_an_affordable_call_is_allowed():
    assert ledger(1.0).can_start("test-model", 1000, 1000)


def test_the_estimate_assumes_the_output_runs_to_its_limit():
    """A ceiling checked against an average is not a ceiling."""
    worst_case = ledger().estimate("test-model", input_tokens=0, max_output_tokens=1_000_000)
    assert worst_case.total_usd == pytest.approx(2.0)


def test_a_call_that_could_breach_the_ceiling_is_refused():
    book = ledger(0.5)
    assert not book.can_start("test-model", 0, 1_000_000)
    with pytest.raises(BudgetExceeded, match="refusing to call"):
        book.ensure_can_start("test-model", 0, 1_000_000)


def test_a_refusal_is_counted_and_persisted(tmp_path):
    book = ledger(0.0, path=tmp_path / "budget.json")
    with pytest.raises(BudgetExceeded):
        book.ensure_can_start("test-model", 1000, 1000)
    assert book.state.refused_calls == 1
    assert (tmp_path / "budget.json").exists()


def test_spending_reduces_what_remains():
    book = ledger(1.0)
    book.record("test-model", TokenUsage(input_tokens=200_000))
    assert book.state.spent_usd == pytest.approx(0.2)
    assert book.remaining() == pytest.approx(0.8)
    assert book.state.calls == 1


def test_the_next_call_is_refused_once_the_ceiling_is_reached():
    book = ledger(1.0)
    book.record("test-model", TokenUsage(input_tokens=1_000_000))
    assert book.exhausted
    assert book.remaining() == 0.0
    with pytest.raises(BudgetExceeded, match="already spent"):
        book.ensure_can_start("test-model", 1000, 1000)


def test_a_call_that_exactly_fits_is_allowed():
    book = ledger(1.0)
    assert book.can_start("test-model", 1_000_000, 0)
    book.ensure_can_start("test-model", 1_000_000, 0)


def test_a_zero_ceiling_refuses_everything_that_costs():
    book = ledger(0.0)
    with pytest.raises(BudgetExceeded):
        book.ensure_can_start("test-model", 1, 1)
    # A free model still runs: an offline pilot must work with the ledger in place.
    assert book.can_start("free-model", 1_000_000, 1_000_000)


def test_a_negative_ceiling_is_refused():
    with pytest.raises(ValueError, match="cannot be negative"):
        BudgetLedger(TABLE, -1.0)


# --------------------------------------------------------------------------- #
# Unpriced models
# --------------------------------------------------------------------------- #


def test_a_model_without_a_price_cannot_be_run():
    """Guessing a price would make every later ceiling meaningless."""
    book = ledger()
    with pytest.raises(UnpricedModelError, match="no entry in the pricing table"):
        book.estimate("mystery-model", 10, 10)
    with pytest.raises(UnpricedModelError):
        book.record("mystery-model", TokenUsage(input_tokens=10))


def test_the_error_says_how_to_fix_it():
    with pytest.raises(UnpricedModelError, match=r"configs/pricing\.yaml"):
        ledger().price_of("mystery-model")


# --------------------------------------------------------------------------- #
# Persistence and resume
# --------------------------------------------------------------------------- #


def test_a_ledger_resumes_with_its_spending_intact(tmp_path):
    path = tmp_path / "budget.json"
    first = ledger(1.0, path=path)
    first.record("test-model", TokenUsage(input_tokens=300_000, output_tokens=100_000))
    spent = first.state.spent_usd

    resumed = BudgetLedger.load(path, TABLE, 1.0)
    assert resumed.state.spent_usd == pytest.approx(spent)
    assert resumed.state.calls == 1
    assert resumed.remaining() == pytest.approx(1.0 - spent)


def test_resuming_a_missing_ledger_starts_at_zero(tmp_path):
    resumed = BudgetLedger.load(tmp_path / "absent.json", TABLE, 2.0)
    assert resumed.state.spent_usd == 0.0
    assert resumed.state.max_total_cost_usd == 2.0


def test_a_resumed_ledger_adopts_the_current_ceiling(tmp_path):
    """Spending is history; the ceiling is a decision made now."""
    path = tmp_path / "budget.json"
    ledger(4.0, path=path).record("test-model", TokenUsage(input_tokens=100_000))
    resumed = BudgetLedger.load(path, TABLE, 1.0)
    assert resumed.state.max_total_cost_usd == 1.0
    assert resumed.state.spent_usd == pytest.approx(0.1)


def test_spend_is_tracked_per_model():
    book = ledger(5.0)
    book.record("test-model", TokenUsage(input_tokens=1_000_000))
    book.record("free-model", TokenUsage(input_tokens=1_000_000))
    assert book.state.per_model_usd["test-model"] == pytest.approx(1.0)
    assert book.state.per_model_usd["free-model"] == 0.0


def test_the_summary_reports_what_a_human_needs():
    book = ledger(1.0)
    book.record("test-model", TokenUsage(input_tokens=100_000))
    summary = book.summary()
    assert summary["spent_usd"] == pytest.approx(0.1)
    assert summary["remaining_usd"] == pytest.approx(0.9)
    assert summary["calls"] == 1


# --------------------------------------------------------------------------- #
# Pricing table hygiene
# --------------------------------------------------------------------------- #


def test_the_shipped_pricing_table_loads_and_is_dated():
    table = PricingTable.from_yaml(PRICING_FILE)
    assert table.last_verified
    assert table.get("gpt-5.4-mini").input_per_million_usd == 0.75
    assert table.get("gpt-5.4-mini").cached_input_per_million_usd == 0.075
    assert table.get("gpt-5.4-mini").output_per_million_usd == 4.50


def test_offline_models_are_priced_at_zero():
    """The ledger runs unchanged in a mock pilot, and can prove it spent nothing."""
    table = PricingTable.from_yaml(PRICING_FILE)
    book = BudgetLedger(table, 0.0)
    for name in ("mock-subject", "mock-scientist", "replay-subject"):
        book.record(name, TokenUsage(input_tokens=10_000, output_tokens=10_000))
    assert book.state.spent_usd == 0.0
    assert book.state.calls == 3


def test_a_fresh_table_raises_no_staleness_warning():
    assert ledger().pricing_warning() is None


def test_a_stale_table_warns_loudly():
    old = TABLE.model_copy(
        update={"last_verified": (date.today() - timedelta(days=400)).isoformat()}
    )
    warning = BudgetLedger(old, 1.0).pricing_warning()
    assert warning and "may be wrong" in warning


def test_an_undated_table_warns_too():
    undated = TABLE.model_copy(update={"last_verified": "not-a-date"})
    warning = BudgetLedger(undated, 1.0).pricing_warning()
    assert warning and "cannot be dated" in warning


def test_the_models_config_names_only_priced_models():
    """A live run must not be able to name a model the ledger cannot bound."""
    import yaml

    table = PricingTable.from_yaml(PRICING_FILE)
    models = yaml.safe_load((PRICING_FILE.parent / "models.yaml").read_text(encoding="utf-8"))
    for profile in models.values():
        for role in profile.values():
            assert table.get(role["name"])


# --------------------------------------------------------------------------- #
# Token estimation
# --------------------------------------------------------------------------- #


def test_token_estimation_is_rough_but_never_zero():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 400) == 100


def test_budget_state_roundtrips():
    state = BudgetState(experiment_id="e", max_total_cost_usd=1.0, spent_usd=0.25, calls=2)
    assert BudgetState.model_validate_json(state.model_dump_json()) == state
