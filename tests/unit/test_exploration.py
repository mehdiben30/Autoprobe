"""Phase 11 tests: selection differs, everything else does not, nothing is mutated."""

import random

import pytest

from autoprobe.archive import QDArchive
from autoprobe.exploration import (
    STRATEGIES,
    AcquisitionStrategy,
    ExplorationMemory,
    NoveltyStrategy,
    RandomStrategy,
    build_strategy,
    coverage_gap,
    seeded_rng,
    uncertainty,
)
from autoprobe.exploration.base import SelectionTarget
from autoprobe.schemas import (
    FamilyEvaluationSummary,
    NicheCatalog,
    StrategyConfig,
)

CATALOG = NicheCatalog(
    niches=[
        {"niche_id": "alpha", "required": {"tool_selection": True}},
        {"niche_id": "beta", "required": {"tool_selection": True, "argument_grounding": True}},
        {"niche_id": "gamma", "required": {"parallel_composition": True}},
        {"niche_id": "hidden", "required": {"state_tracking": True}, "feasible": False},
    ]
)

DESCRIPTORS = {
    "alpha": {"tool_selection": True},
    "beta": {"tool_selection": True, "argument_grounding": True},
    "gamma": {"parallel_composition": True},
}


def summary(family_id, niche_id, pass_rate=1.0):
    return FamilyEvaluationSummary(
        family_id=family_id,
        niche_id=niche_id,
        planned_instances=3,
        evaluated_instances=3,
        runs_per_instance=3,
        planned_runs=9,
        completed_runs=9,
        successes=round(pass_rate * 9),
        failures=9 - round(pass_rate * 9),
        pass_rate=pass_rate,
        evaluation_status="complete",
    )


@pytest.fixture
def populate(make_family, make_instance):
    """Build an archive plus the family lookup the strategies need."""

    def _populate(placements):
        archive = QDArchive(CATALOG)
        families = {}
        for family_id, niche_id, pass_rate in placements:
            family = make_family(
                family_id=family_id,
                instances=[
                    make_instance(
                        instance_id=f"{family_id}-{i}",
                        family_id=family_id,
                        user_prompt=f"Situation {family_id} number {i}.",
                    )
                    for i in range(3)
                ],
                semantic_descriptors=dict(DESCRIPTORS[niche_id]),
            )
            family.validation_status = "accepted"
            archive.insert_family(family, summary(family_id, niche_id, pass_rate))
            families[family_id] = family
        return archive, families

    return _populate


def frozen(archive):
    return archive.serialize().model_dump_json()


# --------------------------------------------------------------------------- #
# Random: the control
# --------------------------------------------------------------------------- #


def test_random_is_reproducible_with_a_seed(populate):
    archive, _ = populate([("f1", "alpha", 1.0), ("f2", "beta", 0.5)])
    strategy = RandomStrategy()

    first = [strategy.select_target(archive, seeded_rng(7, "random")).niche_id for _ in range(5)]
    second = [strategy.select_target(archive, seeded_rng(7, "random")).niche_id for _ in range(5)]
    assert first == second


def test_random_parents_are_reproducible_with_a_seed(populate):
    archive, families = populate([("f1", "alpha", 1.0), ("f2", "beta", 0.5), ("f3", "gamma", 0.0)])
    strategy = RandomStrategy()
    target = strategy.select_target(archive, seeded_rng(1, "random"))

    a = strategy.select_parents(archive, target, seeded_rng(3, "random"), families)
    b = strategy.select_parents(archive, target, seeded_rng(3, "random"), families)
    assert [f.family_id for f in a] == [f.family_id for f in b]


def test_random_only_ever_targets_a_feasible_niche(populate):
    archive, _ = populate([("f1", "alpha", 1.0)])
    strategy = RandomStrategy()
    chosen = {
        strategy.select_target(archive, seeded_rng(seed, "random")).niche_id for seed in range(30)
    }
    assert chosen <= {"alpha", "beta", "gamma"}
    assert "hidden" not in chosen


def test_random_draws_parents_from_the_whole_archive(populate):
    """Restricting parents to the target cell would make Random a local search."""
    archive, families = populate([("f1", "alpha", 1.0), ("f2", "beta", 1.0), ("f3", "gamma", 1.0)])
    strategy = RandomStrategy(max_parents=3)
    target = strategy.select_target(archive, seeded_rng(0, "random"))
    parents = strategy.select_parents(archive, target, seeded_rng(0, "random"), families)
    assert len(parents) == 3


def test_random_with_an_empty_archive_returns_no_parents():
    archive = QDArchive(CATALOG)
    strategy = RandomStrategy()
    target = strategy.select_target(archive, seeded_rng(0, "random"))
    assert strategy.select_parents(archive, target, seeded_rng(0, "random"), {}) == []


# --------------------------------------------------------------------------- #
# Novelty: follows distance, not coverage
# --------------------------------------------------------------------------- #


def test_novelty_selects_the_most_distant_candidate(populate, make_family, make_instance):
    """Two similar families and one unlike them: the outlier must be picked first."""
    archive = QDArchive(CATALOG)
    families = {}
    specs = [
        ("twin_a", "alpha", "Book a table for four people tonight please"),
        ("twin_b", "alpha", "Book a table for six people tonight please"),
        ("outlier", "gamma", "Compute the orbital period of a distant exoplanet"),
    ]
    for family_id, niche_id, prompt in specs:
        family = make_family(
            family_id=family_id,
            instances=[
                make_instance(
                    instance_id=f"{family_id}-{i}",
                    family_id=family_id,
                    user_prompt=f"{prompt} variant {i}",
                )
                for i in range(3)
            ],
            semantic_descriptors=dict(DESCRIPTORS[niche_id]),
        )
        family.validation_status = "accepted"
        archive.insert_family(family, summary(family_id, niche_id, 1.0))
        families[family_id] = family

    parents = NoveltyStrategy(max_parents=1).select_parents(
        archive,
        NoveltyStrategy().select_target(archive, seeded_rng(0, "novelty")),
        seeded_rng(0, "novelty"),
        families,
    )
    assert parents[0].family_id == "outlier"


def test_novelty_pairs_the_two_extremes(populate):
    archive, families = populate([("f1", "alpha", 1.0), ("f2", "beta", 1.0), ("f3", "gamma", 1.0)])
    strategy = NoveltyStrategy(max_parents=2)
    target = strategy.select_target(archive, seeded_rng(0, "novelty"))
    parents = strategy.select_parents(archive, target, seeded_rng(0, "novelty"), families)
    assert len(parents) == 2
    assert parents[0].family_id != parents[1].family_id


def test_novelty_does_not_treat_its_niche_as_binding(populate):
    archive, _ = populate([("f1", "alpha", 1.0)])
    target = NoveltyStrategy().select_target(archive, seeded_rng(0, "novelty"))
    assert target.binding is False


def test_novelty_carries_the_only_intended_prompt_difference():
    assert "interestingly NEW" in NoveltyStrategy.prompt_hint
    assert RandomStrategy.prompt_hint == ""
    assert AcquisitionStrategy.prompt_hint == ""


def test_novelty_is_deterministic(populate):
    archive, _ = populate([("f1", "alpha", 1.0), ("f2", "beta", 0.5), ("f3", "gamma", 0.0)])
    strategy = NoveltyStrategy()
    a = strategy.select_target(archive, seeded_rng(0, "novelty")).niche_id
    b = strategy.select_target(archive, seeded_rng(99, "novelty")).niche_id
    assert a == b, "novelty follows the archive, not the RNG"


# --------------------------------------------------------------------------- #
# AutoProbe: the weighted score
# --------------------------------------------------------------------------- #


def test_autoprobe_chooses_an_empty_niche(populate):
    archive, _ = populate([("f1", "alpha", 1.0), ("f2", "beta", 1.0)])
    target = AcquisitionStrategy().select_target(archive, seeded_rng(0, "acquisition"))
    assert target.niche_id == "gamma", "the only unoccupied feasible niche"
    assert "coverage_gap=1.00" in target.reason


def test_autoprobe_prefers_the_more_uncertain_of_two_filled_niches(populate):
    """A niche settled at 1.00 tells us less than one hovering at 0.5."""
    archive, _ = populate([("f1", "alpha", 1.0), ("f2", "beta", 0.5), ("f3", "gamma", 1.0)])
    strategy = AcquisitionStrategy()
    assert uncertainty(archive, "beta") > uncertainty(archive, "alpha")
    assert strategy.select_target(archive, seeded_rng(0, "acquisition")).niche_id == "beta"


def test_coverage_gap_decays_as_a_niche_fills(populate):
    empty, _ = populate([])
    one, _ = populate([("f1", "alpha", 1.0)])
    assert coverage_gap(empty, "alpha") == 1.0
    assert coverage_gap(one, "alpha") == 0.5


def test_uncertainty_is_highest_for_an_unmeasured_niche(populate):
    archive, _ = populate([("f1", "alpha", 1.0)])
    assert uncertainty(archive, "gamma") == 1.0
    assert uncertainty(archive, "alpha") == 0.0, "a family passing every run is settled"


def test_disagreeing_families_raise_uncertainty(populate):
    settled, _ = populate([("a1", "alpha", 1.0), ("a2", "alpha", 1.0)])
    split, _ = populate([("b1", "alpha", 1.0), ("b2", "alpha", 0.0)])
    assert uncertainty(split, "alpha") > uncertainty(settled, "alpha")


def test_recent_discovery_yield_falls_after_failures(populate):
    _archive, _ = populate([("f1", "alpha", 1.0), ("f2", "beta", 1.0), ("f3", "gamma", 1.0)])
    strategy = AcquisitionStrategy()
    assert strategy.memory.discovery_yield("alpha") == 1.0, "untried is optimistic"

    for _ in range(4):
        strategy.record_outcome("alpha", discovered=False)
    assert strategy.memory.discovery_yield("alpha") == 0.0


def test_the_memory_window_forgets(populate):
    memory = ExplorationMemory(window=3)
    for _ in range(3):
        memory.record("alpha", False)
    memory.record("alpha", True)
    memory.record("alpha", True)
    memory.record("alpha", True)
    assert memory.discovery_yield("alpha") == 1.0
    assert memory.attempts("alpha") == 3


def test_autoprobe_weights_are_configurable(populate):
    archive, _ = populate([("f1", "alpha", 0.5)])
    coverage_only = AcquisitionStrategy(
        weights={"coverage_gap": 1.0, "uncertainty": 0.0, "recent_discovery_yield": 0.0}
    )
    assert coverage_only.score_niche(archive, "alpha") == pytest.approx(0.5)
    assert coverage_only.score_niche(archive, "beta") == pytest.approx(1.0)


def test_autoprobe_refuses_an_incomplete_weight_set():
    with pytest.raises(ValueError, match="weights missing"):
        AcquisitionStrategy(weights={"coverage_gap": 1.0})


def test_autoprobe_refuses_all_zero_weights():
    with pytest.raises(ValueError, match="must not all be zero"):
        AcquisitionStrategy(
            weights={"coverage_gap": 0.0, "uncertainty": 0.0, "recent_discovery_yield": 0.0}
        )


def test_acquisition_prefers_the_target_cell_for_parents(populate):
    """The preference must hold for every RNG state, not one lucky seed.

    An earlier version collected candidates in priority order and then sampled
    across the flattened list, so a parent from an adjacent niche was as likely as
    one from the target cell. A single-seed assertion passed anyway, and only
    stopped passing when the strategy was renamed and the RNG stream changed with
    it -- so the assertion is over many seeds now, which is what "prefers" means.
    """
    archive, families = populate([("f1", "alpha", 1.0), ("f2", "beta", 1.0)])
    strategy = AcquisitionStrategy(max_parents=1)
    target = SelectionTarget(niche_id="alpha", reason="forced")

    for seed in range(25):
        parents = strategy.select_parents(archive, target, random.Random(seed), families)
        assert [p.family_id for p in parents] == ["f1"], f"seed {seed} left the target cell"


def test_acquisition_falls_back_when_the_target_region_is_empty(populate):
    """A cold start must still hand the scientist something to work from."""
    archive, families = populate([("f2", "beta", 1.0)])
    strategy = AcquisitionStrategy(max_parents=1)
    target = SelectionTarget(niche_id="alpha", reason="forced")

    parents = strategy.select_parents(archive, target, random.Random(0), families)
    assert [p.family_id for p in parents] == ["f2"]


def test_acquisition_fills_from_adjacent_niches_only_after_the_target_cell(populate):
    """Two parents wanted, one available in the target cell: the second comes from nearby."""
    archive, families = populate([("f1", "alpha", 1.0), ("f2", "beta", 1.0)])
    strategy = AcquisitionStrategy(max_parents=2)
    target = SelectionTarget(niche_id="alpha", reason="forced")

    for seed in range(10):
        parents = strategy.select_parents(archive, target, random.Random(seed), families)
        assert parents[0].family_id == "f1", "the target cell comes first"
        assert len(parents) == 2


# --------------------------------------------------------------------------- #
# Shared guarantees
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_ties_break_deterministically(populate, name):
    """An empty archive makes every niche score identically."""
    archive = QDArchive(CATALOG)
    strategy = STRATEGIES[name]()
    choices = {strategy.select_target(archive, seeded_rng(11, name)).niche_id for _ in range(10)}
    assert len(choices) == 1


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_no_strategy_modifies_the_archive(populate, name):
    archive, families = populate([("f1", "alpha", 1.0), ("f2", "beta", 0.5)])
    before = frozen(archive)

    strategy = STRATEGIES[name]()
    target = strategy.select_target(archive, seeded_rng(5, name))
    strategy.select_parents(archive, target, seeded_rng(5, name), families)

    assert frozen(archive) == before


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_every_strategy_targets_a_declared_feasible_niche(populate, name):
    archive, _ = populate([("f1", "alpha", 1.0)])
    target = STRATEGIES[name]().select_target(archive, seeded_rng(2, name))
    assert target.niche_id in CATALOG.feasible_niche_ids


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_a_catalog_with_no_feasible_niche_is_refused(name):
    empty = NicheCatalog(
        niches=[{"niche_id": "hidden", "required": {"state_tracking": True}, "feasible": False}]
    )
    with pytest.raises(ValueError, match="no feasible niche"):
        STRATEGIES[name]().select_target(QDArchive(empty), seeded_rng(0, name))


# --------------------------------------------------------------------------- #
# Construction from configuration
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_build_strategy_from_config(name):
    strategy = build_strategy(StrategyConfig(name=name))
    assert strategy.name == name


def test_build_strategy_rejects_an_unknown_name():
    with pytest.raises(KeyError, match="unknown strategy"):
        build_strategy(StrategyConfig.model_construct(name="mystery", weights={}, parameters={}))


def test_build_strategy_passes_autoprobe_weights_through():
    config = StrategyConfig(
        name="acquisition",
        weights={"coverage_gap": 0.8, "uncertainty": 0.1, "recent_discovery_yield": 0.1},
    )
    assert build_strategy(config).weights["coverage_gap"] == 0.8


def test_each_strategy_gets_its_own_random_stream():
    """Shared streams would let one strategy consume another's draws."""
    assert seeded_rng(7, "random").random() != seeded_rng(7, "novelty").random()
    assert seeded_rng(7, "random").random() == seeded_rng(7, "random").random()
