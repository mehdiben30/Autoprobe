"""Phase 6 tests: the archive, cell curation, novelty and niche neighbourhoods."""

import random
from pathlib import Path

import pytest

from autoprobe.archive import (
    QDArchive,
    curate_cell,
    family_distance,
    is_duplicate,
    most_distant,
    nearest_niches,
    niche_distance,
    novelty_score,
    select_parents,
    select_vulnerable,
)
from autoprobe.schemas import (
    MAX_FAMILIES_PER_CELL,
    ArchiveEntry,
    ArchiveState,
    FamilyAnalysis,
    FamilyEvaluationSummary,
    NicheCatalog,
)

NICHES_FILE = Path(__file__).resolve().parents[2] / "configs" / "niches.yaml"

CATALOG = NicheCatalog(
    niches=[
        {"niche_id": "alpha", "required": {"tool_selection": True}},
        {"niche_id": "beta", "required": {"tool_selection": True, "argument_grounding": True}},
        {"niche_id": "gamma", "required": {"parallel_composition": True}},
        {"niche_id": "hidden", "required": {"state_tracking": True}, "feasible": False},
    ]
)


def summary(family_id="fam", niche_id="alpha", pass_rate=1.0, **overrides):
    payload = {
        "family_id": family_id,
        "niche_id": niche_id,
        "planned_instances": 3,
        "evaluated_instances": 3,
        "runs_per_instance": 3,
        "planned_runs": 9,
        "completed_runs": 9,
        "successes": round(pass_rate * 9),
        "failures": 9 - round(pass_rate * 9),
        "pass_rate": pass_rate,
        "evaluation_status": "complete",
    }
    payload.update(overrides)
    return FamilyEvaluationSummary.model_validate(payload)


def entry(family_id="fam", niche_id="alpha", pass_rate=1.0):
    evaluation = summary(family_id, niche_id, pass_rate)
    return ArchiveEntry(
        family_id=family_id,
        niche_id=niche_id,
        analysis=FamilyAnalysis(
            family_id=family_id, n_instances=3, n_runs=9, pass_rate=pass_rate, mean_score=pass_rate
        ),
        evaluation=evaluation,
    )


def accepted(make_family, family_id="fam", **overrides):
    family = make_family(family_id=family_id, **overrides)
    family.validation_status = "accepted"
    return family


# --------------------------------------------------------------------------- #
# Insertion and coverage
# --------------------------------------------------------------------------- #


def test_insertion_files_a_family_in_the_right_cell(make_family):
    archive = QDArchive(CATALOG)
    inserted = archive.insert_family(accepted(make_family), summary())
    assert inserted.niche_id == "alpha"
    assert archive.get_cell("alpha").entries[0].family_id == "fam"
    assert archive.families_in_niche("alpha")[0].family_id == "fam"
    assert archive.total_families() == 1


def test_coverage_moves_from_zero_to_partial_to_full(make_family):
    archive = QDArchive(CATALOG)
    assert archive.coverage() == 0.0

    archive.insert_family(accepted(make_family, "f1"), summary("f1", "alpha"))
    assert archive.coverage() == pytest.approx(1 / 3)

    archive.insert_family(
        accepted(
            make_family,
            "f2",
            semantic_descriptors={"tool_selection": True, "argument_grounding": True},
        ),
        summary("f2", "beta"),
    )
    assert archive.coverage() == pytest.approx(2 / 3)

    archive.insert_family(
        accepted(make_family, "f3", semantic_descriptors={"parallel_composition": True}),
        summary("f3", "gamma"),
    )
    assert archive.coverage() == 1.0
    assert archive.empty_niches() == []


def test_an_infeasible_niche_never_enters_the_denominator():
    archive = QDArchive(CATALOG)
    assert "hidden" not in CATALOG.feasible_niche_ids
    assert len(CATALOG.feasible_niche_ids) == 3
    assert archive.empty_niches() == ["alpha", "beta", "gamma"]


def test_the_real_niche_grid_leaves_room_for_generation():
    """After the Phase 5 refinement, the seeds must not saturate the grid."""
    catalog = NicheCatalog.from_yaml(NICHES_FILE)
    assert len(catalog.feasible_niche_ids) == 6
    assert "selection_grounding_many_distractors" in catalog.feasible_niche_ids
    assert "grounding_parallel_wide" in catalog.feasible_niche_ids


# --------------------------------------------------------------------------- #
# Serialization and resume
# --------------------------------------------------------------------------- #


def test_an_archive_survives_a_roundtrip(make_family):
    archive = QDArchive(CATALOG)
    archive.insert_family(accepted(make_family), summary())

    state = archive.serialize()
    restored = QDArchive.deserialize(
        ArchiveState.model_validate_json(state.model_dump_json()), CATALOG
    )

    assert restored.coverage() == archive.coverage()
    assert restored.occupied_niches() == archive.occupied_niches()
    assert restored.families_in_niche("alpha")[0].evaluation.pass_rate == 1.0


def test_a_resumed_archive_still_refuses_a_duplicate(make_family):
    archive = QDArchive(CATALOG)
    archive.insert_family(accepted(make_family), summary())
    restored = QDArchive.deserialize(archive.serialize(), CATALOG)
    assert restored.contains("fam")


# --------------------------------------------------------------------------- #
# Cell curation
# --------------------------------------------------------------------------- #


def test_a_cell_under_the_cap_is_untouched():
    entries = [entry(f"f{i}") for i in range(3)]
    assert curate_cell(entries) == entries


def test_an_overflowing_cell_keeps_both_extremes():
    """Keeping only successes would report a capability the subject lacks."""
    entries = [entry(f"f{i}", pass_rate=i / 10) for i in range(MAX_FAMILIES_PER_CELL + 3)]
    kept = curate_cell(entries)

    assert len(kept) == MAX_FAMILIES_PER_CELL
    rates = [item.evaluation.pass_rate for item in kept]
    assert max(rates) == max(e.evaluation.pass_rate for e in entries)
    assert min(rates) == min(e.evaluation.pass_rate for e in entries)


def test_curation_never_loses_the_vulnerability(make_family):
    archive = QDArchive(CATALOG)
    for index in range(MAX_FAMILIES_PER_CELL + 2):
        rate = 0.0 if index == 0 else 1.0
        archive.insert_family(
            accepted(make_family, f"f{index}"), summary(f"f{index}", "alpha", rate)
        )

    cell = archive.get_cell("alpha")
    assert len(cell.entries) == MAX_FAMILIES_PER_CELL
    assert any(item.evaluation.pass_rate == 0.0 for item in cell.entries)


def test_vulnerable_families_are_findable():
    entries = [entry("good", pass_rate=1.0), entry("bad", pass_rate=0.1)]
    assert [item.family_id for item in select_vulnerable(entries)] == ["bad"]


# --------------------------------------------------------------------------- #
# Niche neighbourhoods
# --------------------------------------------------------------------------- #


def test_niche_distance_counts_descriptor_disagreements():
    assert niche_distance(CATALOG, "alpha", "alpha") == 0.0
    assert niche_distance(CATALOG, "alpha", "gamma") == 1.0
    assert 0 < niche_distance(CATALOG, "alpha", "beta") < 1.0


def test_nearest_niches_skips_infeasible_ones_and_is_deterministic():
    nearest = nearest_niches(CATALOG, "alpha", count=3)
    assert "hidden" not in nearest
    assert "alpha" not in nearest
    assert nearest == nearest_niches(CATALOG, "alpha", count=3)
    assert nearest[0] == "beta", "beta shares tool_selection, gamma shares nothing"


def test_the_archive_exposes_nearest_niches():
    assert QDArchive(CATALOG).nearest_niches("alpha", 1) == ["beta"]


# --------------------------------------------------------------------------- #
# Novelty
# --------------------------------------------------------------------------- #


def test_a_family_is_not_novel_against_itself(make_family):
    family = make_family()
    assert family_distance(family, family) == 0.0


def test_novelty_is_one_against_an_empty_archive(make_family):
    assert novelty_score(make_family(), []) == 1.0


def test_changing_only_argument_values_does_not_make_a_new_family(make_family, make_instance):
    """New values make a new instance, not a new family."""
    original = make_family(family_id="a")
    variants = [
        make_instance(
            instance_id=f"inst-{i}", family_id="b", user_prompt=f"Do the thing for inst-{i}."
        )
        for i in range(3)
    ]
    near_copy = make_family(family_id="b", instances=variants)

    assert family_distance(original, near_copy) < 0.15
    assert is_duplicate(near_copy, [original])


def test_a_different_capability_is_novel(make_family, make_instance):
    original = make_family(family_id="a")
    different_instances = [
        make_instance(
            instance_id=f"other-{i}",
            family_id="b",
            user_prompt=f"Completely unrelated request number {i} about weather forecasts.",
            oracle={
                "oracle_type": "request_clarification",
                "scorer_name": "mock.asks",
                "expect_no_tool_calls": True,
            },
        )
        for i in range(3)
    ]
    different = make_family(
        family_id="b",
        instances=different_instances,
        semantic_descriptors={"abstention_no_applicable_tool": True},
    )

    assert family_distance(original, different) > 0.5
    assert not is_duplicate(different, [original])
    assert novelty_score(different, [original]) > 0.5


def test_novelty_is_the_distance_to_the_nearest_not_the_mean(make_family, make_instance):
    """Duplicating one archived family is not novel, however unlike the rest it is."""
    twin = make_family(family_id="twin")
    far = make_family(
        family_id="far",
        instances=[
            make_instance(
                instance_id=f"far-{i}",
                family_id="far",
                user_prompt=f"Entirely different subject matter {i}.",
            )
            for i in range(3)
        ],
        semantic_descriptors={"parallel_composition": True},
    )
    candidate = make_family(family_id="candidate")

    assert novelty_score(candidate, [twin, far]) == pytest.approx(
        family_distance(candidate, twin), abs=1e-9
    )


def test_most_distant_finds_the_least_similar_family(make_family, make_instance):
    near = make_family(family_id="near")
    far = make_family(
        family_id="far",
        instances=[
            make_instance(
                instance_id=f"f-{i}", family_id="far", user_prompt=f"Unrelated matter {i}."
            )
            for i in range(3)
        ],
        semantic_descriptors={"parallel_composition": True, "state_tracking": True},
    )
    assert most_distant(make_family(family_id="probe"), [near, far]).family_id == "far"


def test_novelty_weights_must_not_all_be_zero(make_family):
    with pytest.raises(ValueError, match="must not all be zero"):
        family_distance(make_family("a"), make_family("b"), {"descriptors": 0.0})


# --------------------------------------------------------------------------- #
# Parent selection
# --------------------------------------------------------------------------- #


def test_parent_selection_is_reproducible_with_a_seed():
    entries = [entry(f"f{i}") for i in range(6)]
    first = select_parents(entries, 2, random.Random(7))
    second = select_parents(entries, 2, random.Random(7))
    assert [e.family_id for e in first] == [e.family_id for e in second]


def test_parent_selection_returns_everything_when_asked_for_too_many():
    entries = [entry(f"f{i}") for i in range(2)]
    assert len(select_parents(entries, 5, random.Random(0))) == 2
    assert select_parents([], 3, random.Random(0)) == []
    assert select_parents(entries, 0, random.Random(0)) == []


def test_selection_does_not_mutate_the_archive(make_family):
    archive = QDArchive(CATALOG)
    archive.insert_family(accepted(make_family), summary())
    before = archive.serialize().model_dump_json()

    select_parents(archive.families_in_niche("alpha"), 1, random.Random(1))
    archive.nearest_niches("alpha")
    archive.niche_pass_rate("alpha")

    assert archive.serialize().model_dump_json() == before
