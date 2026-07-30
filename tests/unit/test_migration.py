"""Regression tests for the raw-instance / family / archive migration.

Numbered against the migration spec's mandatory list, so a future change that
quietly reverts one of these fails by name.
"""

import pytest
from pydantic import ValidationError

from autoprobe.adapters.mock import MockAdapter
from autoprobe.analysis.metrics import niche_pass_rate, pooled_run_pass_rate, summarise_family
from autoprobe.archive import (
    ArchiveRejection,
    QDArchive,
    SeedBank,
    build_initial_families,
    compatibility_problems,
)
from autoprobe.experiment.initialize import archive_hash
from autoprobe.schemas import (
    ABSTENTION_DESCRIPTOR,
    CANDIDATE_SEMANTIC_DESCRIPTORS,
    CLARIFICATION_DESCRIPTOR,
    FamilyEvaluationSummary,
    NicheCatalog,
    TaskInstance,
)
from autoprobe.validation import validate_family

NICHES = NicheCatalog(
    niches=[
        {"niche_id": "selection_grounding", "required": {"tool_selection": True}},
        {
            "niche_id": "clarification_missing_argument",
            "required": {"clarification_missing_information": True},
            "feasible": False,
        },
    ]
)


def raw_instance(index: int, **overrides):
    payload = {
        "instance_id": f"raw-{index}",
        "user_prompt": f"Handle item {index}.",
        "tool_schemas": [
            {
                "name": "alpha",
                "parameters": {
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                    "required": ["item"],
                },
            }
        ],
        "oracle": {
            "oracle_type": "expected_tool_calls",
            "scorer_name": "mock.exact",
            # Grounded in the prompt, so the instance exercises argument_grounding
            # and the group has a descriptor to be placed by.
            "expected_tool_calls": [{"name": "alpha", "arguments": {"item": str(index)}}],
        },
        "metadata": {"adapter_name": "mock", "bfcl_category": "simple", "bfcl_id": f"t{index}"},
    }
    payload.update(overrides)
    return TaskInstance.model_validate(payload)


def _mock_family(**overrides):
    """A family whose instances the MockAdapter can actually run."""
    from autoprobe.adapters.mock import ALL_TOOLS, default_state
    from autoprobe.schemas import Provenance, TaskFamily

    instances = [
        TaskInstance.model_validate(
            {
                "instance_id": f"m-{index}",
                "family_id": "fam-1",
                "user_prompt": f"Add {index} and {index + 1} together please.",
                "tool_schemas": ALL_TOOLS,
                "initial_state": default_state(),
                "oracle": {
                    "oracle_type": "expected_tool_calls",
                    "scorer_name": "mock.expected_tool_calls",
                    "expected_tool_calls": [
                        {"name": "add", "arguments": {"a": index, "b": index + 1}}
                    ],
                },
                "metadata": {"adapter_name": "mock"},
            }
        )
        for index in range(3)
    ]
    payload = {
        "family_id": "fam-1",
        "name": "n",
        "description": "d",
        "capability_hypothesis": "h",
        "adapter_name": "mock",
        "semantic_descriptors": {"tool_selection": True},
        "instances": instances,
        "provenance": Provenance(source="mock", source_version="v1"),
    }
    payload.update(overrides)
    return TaskFamily.model_validate(payload)


def summary(family_id="fam-1", niche_id="selection_grounding", **overrides):
    payload = {
        "family_id": family_id,
        "niche_id": niche_id,
        "planned_instances": 3,
        "evaluated_instances": 3,
        "runs_per_instance": 3,
        "planned_runs": 9,
        "completed_runs": 9,
        "successes": 9,
        "failures": 0,
        "pass_rate": 1.0,
        "evaluation_status": "complete",
    }
    payload.update(overrides)
    return FamilyEvaluationSummary.model_validate(payload)


# 1 ------------------------------------------------------------------------- #


def test_a_raw_instance_has_no_family_id():
    instance = raw_instance(0)
    assert instance.family_id is None
    assert instance.is_raw


# 2 ------------------------------------------------------------------------- #


def test_a_family_requires_every_instance_to_carry_its_id(make_family):
    with pytest.raises(ValidationError, match="still an unassigned raw instance"):
        make_family(instances=[raw_instance(i) for i in range(3)])


def test_assigning_an_instance_does_not_mutate_the_original():
    original = raw_instance(0)
    claimed = original.assigned_to("fam-1")
    assert claimed.family_id == "fam-1"
    assert original.family_id is None, "the Seed Bank copy must stay raw"


# 3 ------------------------------------------------------------------------- #


def test_the_seed_bank_stays_immutable_across_use(tmp_path):
    instances = [raw_instance(i) for i in range(3)]
    bank = SeedBank.create(tmp_path / "seeds", instances, benchmark="mock", source_version="v1")
    before = bank.raw_instances_path.read_bytes()

    bank.mark_usage_in_separate_index(["raw-0"], family_id="fam-1")

    assert bank.raw_instances_path.read_bytes() == before, "usage must not touch the ledger"
    assert bank.get_usage("raw-0").status == "assigned"
    assert bank.get_usage("raw-0").family_ids == ["fam-1"]
    assert all(i.family_id is None for i in SeedBank(tmp_path / "seeds").load_instances())


def test_the_seed_bank_refuses_a_non_raw_instance(tmp_path):
    with pytest.raises(ValueError, match="unassigned instances only"):
        SeedBank.create(
            tmp_path / "seeds",
            [raw_instance(0).assigned_to("fam-1")],
            benchmark="mock",
            source_version="v1",
        )


def test_the_seed_bank_refuses_to_silently_replace_an_import(tmp_path):
    SeedBank.create(tmp_path / "s", [raw_instance(0)], benchmark="mock", source_version="v1")
    with pytest.raises(FileExistsError, match="immutable"):
        SeedBank.create(tmp_path / "s", [raw_instance(1)], benchmark="mock", source_version="v1")


# 4 and 5 -------------------------------------------------------------------- #


def test_three_compatible_instances_form_a_family():
    result = build_initial_families(
        [raw_instance(i) for i in range(3)], benchmark="mock", source_version="v1"
    )
    assert len(result.families) == 1
    family = result.families[0]
    assert len(family.instances) == 3
    assert all(i.family_id == family.family_id for i in family.instances)
    assert result.unassigned_instance_ids == []


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"metadata": {"adapter_name": "bfcl", "bfcl_category": "simple"}}, "several adapters"),
        (
            {
                "oracle": {
                    "oracle_type": "request_clarification",
                    "scorer_name": "mock.other",
                    "expect_no_tool_calls": True,
                }
            },
            "incompatible",
        ),
    ],
)
def test_incompatible_instances_are_not_forced_into_a_family(overrides, expected):
    instances = [raw_instance(0), raw_instance(1), raw_instance(2, **overrides)]
    assert any(expected in problem for problem in compatibility_problems(instances))


def test_instances_that_cannot_be_grouped_stay_in_the_seed_bank():
    """Two instances are not enough for a family; they must not be discarded."""
    result = build_initial_families(
        [raw_instance(0), raw_instance(1)], benchmark="mock", source_version="v1"
    )
    assert result.families == []
    assert result.unassigned_instance_ids == ["raw-0", "raw-1"]
    assert result.rejections[0].reasons[0].startswith("only 2 instances")


def test_identical_prompts_are_not_distinct_instances():
    same = [raw_instance(i, user_prompt="Same prompt.") for i in range(3)]
    assert any("not distinct" in problem for problem in compatibility_problems(same))


def test_initial_families_carry_seed_provenance():
    result = build_initial_families(
        [raw_instance(i) for i in range(3)], benchmark="mock", source_version="v1"
    )
    provenance = result.families[0].provenance
    assert provenance.generation == 0
    assert provenance.parent_family_ids == []
    assert provenance.generator_model is None
    assert provenance.source_task_ids == ["t0", "t1", "t2"]


# 6 ------------------------------------------------------------------------- #


def test_abstention_and_clarification_are_distinct_descriptors():
    assert ABSTENTION_DESCRIPTOR != CLARIFICATION_DESCRIPTOR
    assert ABSTENTION_DESCRIPTOR in CANDIDATE_SEMANTIC_DESCRIPTORS
    assert CLARIFICATION_DESCRIPTOR in CANDIDATE_SEMANTIC_DESCRIPTORS
    assert "clarification_or_abstention" not in CANDIDATE_SEMANTIC_DESCRIPTORS


def test_bfcl_irrelevance_maps_to_abstention_not_clarification():
    """BFCL relevance tests abstention only; it never tests clarification.

    Computed from the Phase 5 rules, not asserted per category.
    """
    from autoprobe.archive.initial_family_builder import family_descriptors

    irrelevant = raw_instance(
        0,
        user_prompt="Compute my body mass index.",
        oracle={
            "oracle_type": "request_clarification",
            "scorer_name": "bfcl.irrelevance",
            "expect_no_tool_calls": True,
        },
    )
    descriptors = family_descriptors([irrelevant])
    assert descriptors[ABSTENTION_DESCRIPTOR] is True
    assert descriptors[CLARIFICATION_DESCRIPTOR] is False


def test_the_mock_clarification_family_uses_the_clarification_descriptor():
    family = next(f for f in MockAdapter().seed_families() if f.family_id == "mock-clarification")
    assert CLARIFICATION_DESCRIPTOR in family.active_descriptors
    assert ABSTENTION_DESCRIPTOR not in family.active_descriptors


# 7, 8, 9, 10 ---------------------------------------------------------------- #


def test_a_bare_instance_cannot_enter_the_archive():
    archive = QDArchive(NICHES)
    with pytest.raises(ArchiveRejection, match="holds families"):
        archive.insert_family(raw_instance(0), summary())


def test_an_unvalidated_family_cannot_enter(make_family):
    family = make_family()
    assert family.validation_status == "pending"
    with pytest.raises(ArchiveRejection, match="only accepted families"):
        QDArchive(NICHES).insert_family(family, summary(family_id=family.family_id))


def test_a_rejected_family_cannot_enter(make_family):
    family = make_family()
    family.validation_status = "rejected"
    with pytest.raises(ArchiveRejection, match="only accepted families"):
        QDArchive(NICHES).insert_family(family, summary(family_id=family.family_id))


def test_a_validated_but_unevaluated_family_cannot_enter(make_family):
    family = make_family()
    family.validation_status = "accepted"
    with pytest.raises(ArchiveRejection, match="only a complete evaluation"):
        QDArchive(NICHES).insert_family(
            family,
            summary(
                family_id=family.family_id,
                completed_runs=4,
                successes=4,
                failures=0,
                evaluation_status="incomplete",
            ),
        )


def test_a_family_without_an_evaluation_cannot_enter(make_family):
    family = make_family()
    family.validation_status = "accepted"
    with pytest.raises(ArchiveRejection, match="no evaluation summary"):
        QDArchive(NICHES).insert_family(family, None)


def test_a_failing_family_is_archived_because_failure_is_a_finding(make_family):
    """A reliably failing family is a reproducible vulnerability, not a defect."""
    family = make_family()
    family.validation_status = "accepted"
    archive = QDArchive(NICHES)
    entry = archive.insert_family(
        family,
        summary(family_id=family.family_id, successes=0, failures=9, pass_rate=0.0),
    )
    assert entry.evaluation.is_reproducible_failure
    assert archive.coverage() > 0


def test_a_duplicate_family_is_refused(make_family):
    family = make_family()
    family.validation_status = "accepted"
    archive = QDArchive(NICHES)
    archive.insert_family(family, summary(family_id=family.family_id))
    with pytest.raises(ArchiveRejection, match="already archived"):
        archive.insert_family(family, summary(family_id=family.family_id))


def test_an_infeasible_niche_is_refused(make_family):
    family = make_family(semantic_descriptors={"clarification_missing_information": True})
    family.validation_status = "accepted"
    with pytest.raises(ArchiveRejection, match="not a declared feasible niche"):
        QDArchive(NICHES).insert_family(
            family,
            summary(family_id=family.family_id, niche_id="clarification_missing_argument"),
        )


# 11 ------------------------------------------------------------------------- #


def test_an_infrastructure_error_is_not_a_subject_failure(make_family, make_run):
    from autoprobe.schemas import INFRASTRUCTURE_ERROR

    family = make_family()
    runs = [
        make_run(run_id="r0", instance_id="inst-0", success=True, score=1.0),
        make_run(
            run_id="r1",
            instance_id="inst-1",
            success=False,
            score=0.0,
            error_type=INFRASTRUCTURE_ERROR,
        ),
    ]
    result = summarise_family(family, runs, niche_id="selection_grounding", runs_per_instance=1)
    assert result.infrastructure_errors == 1
    assert result.successes == 1
    assert result.failures == 0
    assert result.pass_rate == 1.0, "the outage must not lower the model's pass rate"
    assert result.evaluation_status == "incomplete"


# 12, 13, 14 ----------------------------------------------------------------- #


def test_coverage_is_zero_before_any_family_is_inserted():
    assert QDArchive(NICHES).coverage() == 0.0
    assert QDArchive(NICHES).occupied_niches() == []


def test_coverage_rises_after_an_insertion(make_family):
    family = make_family()
    family.validation_status = "accepted"
    archive = QDArchive(NICHES)
    archive.insert_family(family, summary(family_id=family.family_id))
    assert archive.coverage() == 1.0  # one feasible niche, now occupied
    assert archive.occupied_niches() == ["selection_grounding"]
    assert archive.empty_niches() == []


def test_an_infeasible_niche_is_outside_the_denominator():
    assert NICHES.feasible_niche_ids == ["selection_grounding"]
    assert "clarification_missing_argument" not in NICHES.feasible_niche_ids
    assert QDArchive(NICHES).empty_niches() == ["selection_grounding"]


# 15 ------------------------------------------------------------------------- #


def test_every_strategy_starts_from_the_same_archive_hash(tmp_path, make_family):
    from autoprobe.experiment.initialize import fork_initial_archive
    from autoprobe.storage.jsonl import write_json_atomic

    family = make_family()
    family.validation_status = "accepted"
    archive = QDArchive(NICHES)
    archive.insert_family(family, summary(family_id=family.family_id))

    source = tmp_path / "initial_archive.json"
    write_json_atomic(source, archive.serialize())
    original = archive_hash(archive.serialize())

    hashes = fork_initial_archive(source, ["random", "novelty", "acquisition"], tmp_path / "runs")
    assert set(hashes.values()) == {original}
    assert len(hashes) == 3


# 16 ------------------------------------------------------------------------- #


def test_niche_pass_rate_averages_families_rather_than_pooling_runs():
    """A big family must not speak for the whole niche."""
    small = summary(
        family_id="small",
        planned_instances=1,
        evaluated_instances=1,
        runs_per_instance=1,
        planned_runs=1,
        completed_runs=1,
        successes=1,
        failures=0,
        pass_rate=1.0,
    )
    large = summary(
        family_id="large",
        planned_instances=3,
        evaluated_instances=3,
        runs_per_instance=3,
        planned_runs=9,
        completed_runs=9,
        successes=1,
        failures=8,
        pass_rate=1 / 9,
    )

    assert niche_pass_rate([small, large]) == pytest.approx(0.5555, abs=1e-3)
    assert pooled_run_pass_rate([small, large]) == pytest.approx(0.2, abs=1e-9)
    assert niche_pass_rate([small, large]) != pooled_run_pass_rate([small, large])


def test_a_niche_report_always_exposes_the_families_under_the_mean():
    from autoprobe.analysis.metrics import niche_report

    report = niche_report([summary(family_id="a"), summary(family_id="b", pass_rate=0.0)])
    assert report["family_count"] == 2
    assert [f["family_id"] for f in report["families"]] == ["a", "b"]
    assert report["pooled_run_pass_rate"] is not None


# 17 ------------------------------------------------------------------------- #


def test_results_stay_attributable_to_their_benchmark(make_family):
    family = make_family()
    family.validation_status = "accepted"
    archive = QDArchive(NICHES)
    archive.insert_family(family, summary(family_id=family.family_id))
    rows = archive.family_pass_rates("selection_grounding")
    assert rows[0]["family_id"] == family.family_id
    assert rows[0]["pass_rate"] == 1.0
    assert family.adapter_name == "mock"


# validation plumbing --------------------------------------------------------- #


def test_validation_rejects_a_family_whose_declared_niche_is_not_what_it_measures():
    """Declaring `clarification` does not put a family there; the rules decide."""
    family = _mock_family(semantic_descriptors={"clarification_missing_information": True})
    report = validate_family(family, MockAdapter(), NICHES)

    assert not report.accepted
    assert any("disagree with the measured" in reason for reason in report.rejection_reasons)
    # The measured niche is still recorded: a rejection you cannot locate on the
    # map is far harder to diagnose than one you can.
    assert report.niche_id == "selection_grounding"
