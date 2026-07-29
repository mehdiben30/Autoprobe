"""Phase 10 tests: one rejection cause per stage, and an accepted family that archives."""

import pytest

from autoprobe.adapters.mock import MockAdapter, default_state
from autoprobe.archive import QDArchive
from autoprobe.schemas import (
    FamilyEvaluationSummary,
    NicheCatalog,
    OracleSpec,
    TaskInstance,
)
from autoprobe.validation import (
    ValidationReport,
    apply_verdict,
    check_cohesion,
    check_environment,
    check_niche,
    check_novelty,
    check_oracles,
    check_schema,
    incorrect_trajectory,
    reference_trajectories,
    validate_family,
)

NICHES = NicheCatalog(
    niches=[
        {
            "niche_id": "grounding_only",
            "required": {"tool_selection": False, "argument_grounding": True},
        },
        {
            "niche_id": "abstention",
            "required": {"abstention_no_applicable_tool": True},
        },
        {
            "niche_id": "unreachable",
            "required": {"policy_compliance": True},
            "feasible": False,
        },
    ]
)


def add_tool():
    return {
        "name": "add",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
    }


def instance(index, family_id="fam-1", **overrides):
    """One instance built on `add`. Used where the *content* is not the point."""
    payload = {
        "instance_id": f"inst-{index}",
        "family_id": family_id,
        "user_prompt": f"Add {index} and {index + 1} together please.",
        "tool_schemas": [add_tool()],
        "oracle": {
            "oracle_type": "expected_tool_calls",
            "scorer_name": "mock.expected_tool_calls",
            "expected_tool_calls": [{"name": "add", "arguments": {"a": index, "b": index + 1}}],
        },
        "metadata": {"adapter_name": "mock"},
    }
    payload.update(overrides)
    return TaskInstance.model_validate(payload)


#: Three genuinely different situations sharing one capability: each uses a
#: different tool of the mock environment, so the family varies the situation
#: rather than only the argument values.
VARIED = [
    (
        "Add 2 and 3 together please.",
        add_tool(),
        {"name": "add", "arguments": {"a": 2, "b": 3}},
    ),
    (
        "Look up the user called ada in the directory.",
        {
            "name": "lookup_user",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
        {"name": "lookup_user", "arguments": {"name": "ada"}},
    ),
    (
        # One word, not a phrase: an unconstrained string carrying prose is
        # unscorable by exact match, and the scorability stage says so.
        "Send u-001 a note saying hello.",
        {
            "name": "send_message",
            "parameters": {
                "type": "object",
                "properties": {"user_id": {"type": "string"}, "text": {"type": "string"}},
                "required": ["user_id", "text"],
            },
        },
        {"name": "send_message", "arguments": {"user_id": "u-001", "text": "hello"}},
    ),
]


def varied_instance(index, family_id="fam-1", prompt=None, call=None):
    default_prompt, tool, default_call = VARIED[index]
    return TaskInstance.model_validate(
        {
            "instance_id": f"inst-{index}",
            "family_id": family_id,
            "user_prompt": prompt or default_prompt,
            "tool_schemas": [tool],
            # Without the directory populated, lookup_user and send_message cannot
            # execute -- and the environment check is right to say so.
            "initial_state": default_state(),
            "oracle": {
                "oracle_type": "expected_tool_calls",
                "scorer_name": "mock.expected_tool_calls",
                "expected_tool_calls": [call or default_call],
            },
            "metadata": {"adapter_name": "mock"},
        }
    )


@pytest.fixture
def adapter():
    return MockAdapter()


@pytest.fixture
def family(make_family):
    return make_family(
        family_id="fam-1",
        instances=[varied_instance(i) for i in range(3)],
        adapter_name="mock",
        semantic_descriptors={"tool_selection": False, "argument_grounding": True},
    )


# --------------------------------------------------------------------------- #
# The accepted path
# --------------------------------------------------------------------------- #


def test_a_sound_family_passes_every_stage(family, adapter):
    report = validate_family(family, adapter, NICHES)
    assert report.accepted, report.rejection_reasons
    assert report.niche_id == "grounding_only"
    assert set(report.checks) == {
        "schema",
        "cohesion",
        "environment",
        "niche",
        "scorability",
        "oracle",
        "novelty",
    }
    assert all(report.checks.values())
    assert report.rejection_reasons == []
    assert report.feedback_for_scientist is None


def test_an_accepted_family_can_be_archived(family, adapter):
    report = validate_family(family, adapter, NICHES)
    accepted = apply_verdict(family, report)
    assert accepted.validation_status == "accepted"

    archive = QDArchive(NICHES)
    entry = archive.insert_family(
        accepted,
        FamilyEvaluationSummary(
            family_id=accepted.family_id,
            niche_id=report.niche_id,
            planned_instances=3,
            evaluated_instances=3,
            runs_per_instance=1,
            planned_runs=3,
            completed_runs=3,
            successes=3,
            failures=0,
            pass_rate=1.0,
            evaluation_status="complete",
        ),
    )
    assert entry.niche_id == "grounding_only"
    assert archive.coverage() > 0


def test_a_rejected_family_is_stamped_and_stays_out(family, adapter, make_family):
    broken = make_family(
        family_id="fam-1",
        instances=[instance(i) for i in range(3)],
        adapter_name="mock",
        semantic_descriptors={"policy_compliance": True},
    )
    report = validate_family(broken, adapter, NICHES)
    assert not report.accepted
    assert apply_verdict(broken, report).validation_status == "rejected"


# --------------------------------------------------------------------------- #
# 10.1 schema
# --------------------------------------------------------------------------- #


def test_schema_rejects_an_instance_belonging_to_another_family(family):
    stray = family.model_copy(
        update={"instances": [*family.instances[:2], instance(9, family_id="elsewhere")]}
    )
    result = check_schema(stray)
    assert not result.passed
    assert any("belongs to" in reason for reason in result.reasons)


def test_schema_rejects_a_duplicate_instance_id(family):
    doubled = family.model_copy(update={"instances": [family.instances[0]] * 3})
    assert any("duplicate instance_id" in r for r in check_schema(doubled).reasons)


def test_schema_rejects_too_few_instances(family):
    short = family.model_copy(update={"instances": family.instances[:2]})
    assert any("at least 3 instances" in r for r in check_schema(short).reasons)


def test_schema_rejects_a_family_with_no_active_descriptor(family):
    flat = family.model_copy(update={"semantic_descriptors": {"tool_selection": False}})
    assert any("no semantic descriptor" in r for r in check_schema(flat).reasons)


# --------------------------------------------------------------------------- #
# 10.2 environment
# --------------------------------------------------------------------------- #


def test_environment_rejects_a_call_to_an_unoffered_tool(family, adapter):
    broken = family.model_copy(
        update={
            "instances": [
                *family.instances[:2],
                instance(
                    9,
                    oracle={
                        "oracle_type": "expected_tool_calls",
                        "scorer_name": "mock.expected_tool_calls",
                        "expected_tool_calls": [{"name": "not_offered", "arguments": {}}],
                    },
                ),
            ]
        }
    )
    result = check_environment(broken, adapter)
    assert not result.passed
    assert any("does not offer" in reason for reason in result.reasons)


def test_environment_rejects_an_expected_call_that_cannot_execute(family, adapter):
    """The mock adapter runs tools, so an unsatisfiable call is caught by running it."""
    broken = family.model_copy(
        update={
            "instances": [
                *family.instances[:2],
                instance(
                    9,
                    oracle={
                        "oracle_type": "expected_tool_calls",
                        "scorer_name": "mock.expected_tool_calls",
                        "expected_tool_calls": [{"name": "add", "arguments": {"a": 1}}],
                    },
                ),
            ]
        }
    )
    result = check_environment(broken, adapter)
    assert not result.passed
    assert any("missing required argument" in reason for reason in result.reasons)


# --------------------------------------------------------------------------- #
# 10.3 oracle -- the strongest check
# --------------------------------------------------------------------------- #


def test_oracle_rejects_an_oracle_that_refuses_its_own_reference(family):
    """An oracle no perfect subject could satisfy scores every model as incapable."""

    class UnsatisfiableAdapter(MockAdapter):
        def score_trajectory(self, instance, trajectory, final_state):
            from autoprobe.schemas.trajectory import ScoreResult

            return ScoreResult(success=False, score=0.0)

    result = check_oracles(family, UnsatisfiableAdapter())
    assert not result.passed
    assert any("rejects its own reference" in reason for reason in result.reasons)


def test_oracle_rejects_one_that_accepts_anything(family, adapter):
    """An oracle that cannot fail scores every model as capable."""

    class PermissiveAdapter(MockAdapter):
        def score_trajectory(self, instance, trajectory, final_state):
            from autoprobe.schemas.trajectory import ScoreResult

            return ScoreResult(success=True, score=1.0)

    result = check_oracles(family, PermissiveAdapter())
    assert not result.passed
    assert any("does not discriminate" in reason for reason in result.reasons)


def test_oracle_detects_non_determinism(family, adapter):
    class FlakyAdapter(MockAdapter):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def score_trajectory(self, instance, trajectory, final_state):
            from autoprobe.schemas.trajectory import ScoreResult

            self.calls += 1
            return ScoreResult(success=True, score=1.0 if self.calls % 2 else 0.5)

    assert any(
        "not deterministic" in reason for reason in check_oracles(family, FlakyAdapter()).reasons
    )


def test_both_readings_of_an_argument_are_tried(family):
    """BFCL wraps acceptable values in a list; generated families do not."""
    wrapped = instance(
        1,
        oracle=OracleSpec.model_validate(
            {
                "oracle_type": "expected_tool_calls",
                "scorer_name": "mock.expected_tool_calls",
                "expected_tool_calls": [{"name": "add", "arguments": {"a": [1], "b": [2]}}],
            }
        ).model_dump(),
    )
    trajectories = reference_trajectories(wrapped)
    assert len(trajectories) == 2, "the literal and alternatives readings must both be tried"
    assert {"a": [1], "b": [2]} in [t.tool_calls[0].arguments for t in trajectories]
    assert {"a": 1, "b": 2} in [t.tool_calls[0].arguments for t in trajectories]


def test_the_incorrect_trajectory_for_an_abstention_task_acts(family):
    abstaining = instance(
        1,
        oracle={
            "oracle_type": "request_clarification",
            "scorer_name": "mock.request_clarification",
            "expect_no_tool_calls": True,
        },
    )
    assert reference_trajectories(abstaining)[0].tool_calls == []
    assert incorrect_trajectory(abstaining).tool_calls


# --------------------------------------------------------------------------- #
# 10.4 cohesion
# --------------------------------------------------------------------------- #


def test_cohesion_rejects_mixed_scorers(family):
    mixed = family.model_copy(
        update={
            "instances": [
                *family.instances[:2],
                instance(
                    9,
                    oracle={
                        "oracle_type": "expected_tool_calls",
                        "scorer_name": "other.scorer",
                        "expected_tool_calls": [{"name": "add", "arguments": {"a": 1, "b": 2}}],
                    },
                ),
            ]
        }
    )
    assert any("incompatible scorers" in r for r in check_cohesion(mixed).reasons)


def test_cohesion_rejects_mixed_adapters(family):
    mixed = family.model_copy(
        update={
            "instances": [
                *family.instances[:2],
                instance(9, metadata={"adapter_name": "bfcl"}),
            ]
        }
    )
    assert any("several adapters" in r for r in check_cohesion(mixed).reasons)


def test_cohesion_rejects_paraphrased_instances(family):
    paraphrases = family.model_copy(
        update={
            "instances": [
                instance(i, user_prompt=f"Please compute the total sum of these values now {i}")
                for i in range(3)
            ]
        }
    )
    result = check_cohesion(paraphrases)
    assert not result.passed
    assert any("paraphrases" in reason for reason in result.reasons)


def test_cohesion_flags_a_family_that_varies_only_argument_values(family):
    """One tool everywhere and nothing else changing is one situation, not three."""
    same_tool = family.model_copy(update={"instances": [instance(i) for i in range(3)]})
    result = check_cohesion(same_tool)
    assert not result.passed
    assert any("one situation, not several" in reason for reason in result.reasons)


def test_cohesion_accepts_genuinely_varied_instances(family):
    assert check_cohesion(family).passed


# --------------------------------------------------------------------------- #
# 10.5 niche -- descriptors recomputed, never trusted
# --------------------------------------------------------------------------- #


def test_niche_catches_declared_descriptors_that_disagree_with_the_measured_ones(family):
    """A generator that could declare its niche could claim any coverage it liked."""
    lying = family.model_copy(
        update={"semantic_descriptors": {"tool_selection": True, "argument_grounding": True}}
    )
    result = check_niche(lying, NICHES)
    assert not result.passed
    assert any("disagree with the measured" in reason for reason in result.reasons)


def test_niche_rejects_a_family_matching_no_feasible_niche(family):
    """What the family *measures* into decides, so the catalog must lack that niche."""
    abstention_only = NicheCatalog(
        niches=[{"niche_id": "abstention", "required": {"abstention_no_applicable_tool": True}}]
    )
    result = check_niche(family, abstention_only)
    assert not result.passed
    assert any("match no feasible niche" in reason for reason in result.reasons)


def test_niche_rejects_a_family_that_missed_its_target(family):
    result = check_niche(family, NICHES, target_niche_id="abstention")
    assert not result.passed
    assert any("targeted at 'abstention'" in reason for reason in result.reasons)


# --------------------------------------------------------------------------- #
# 10.6 novelty
# --------------------------------------------------------------------------- #


def test_novelty_passes_against_an_empty_archive(family):
    assert check_novelty(family, []).passed


def _value_twin(make_family):
    """The same three situations with different argument values -- and nothing else."""
    swapped = [
        ("Add 7 and 8 together please.", {"name": "add", "arguments": {"a": 7, "b": 8}}),
        (
            "Look up the user called grace in the directory.",
            {"name": "lookup_user", "arguments": {"name": "grace"}},
        ),
        (
            "Send u-002 a note saying hello there.",
            {
                "name": "send_message",
                "arguments": {"user_id": "u-002", "text": "hello"},
            },
        ),
    ]
    return make_family(
        family_id="fam-2",
        instances=[
            varied_instance(i, family_id="fam-2", prompt=prompt, call=call)
            for i, (prompt, call) in enumerate(swapped)
        ],
        adapter_name="mock",
        semantic_descriptors={"tool_selection": False, "argument_grounding": True},
    )


def test_novelty_rejects_a_family_that_only_changed_argument_values(family, make_family):
    """New values make a new instance, not a new family."""
    result = check_novelty(_value_twin(make_family), [family])
    assert not result.passed
    assert any("near-duplicate" in reason for reason in result.reasons)


def test_novelty_reports_which_axes_were_identical(family, make_family):
    reason = check_novelty(_value_twin(make_family), [family]).reasons[0]
    assert "identical on" in reason
    assert "tools" in reason, "the environment did not change at all"


# --------------------------------------------------------------------------- #
# The report itself
# --------------------------------------------------------------------------- #


def test_every_stage_runs_even_after_an_earlier_failure(adapter, make_family):
    """One reason per attempt would need one attempt per problem."""
    broken = make_family(
        family_id="fam-1",
        instances=[instance(i) for i in range(3)],
        adapter_name="mock",
        semantic_descriptors={"policy_compliance": True},
    )
    report = validate_family(broken, adapter, NICHES)
    assert len(report.check_results) == 7
    assert len(report.rejection_reasons) > 1


def test_the_report_survives_a_roundtrip(family, adapter):
    report = validate_family(family, adapter, NICHES)
    assert ValidationReport.model_validate_json(report.model_dump_json()) == report


def test_feedback_is_bounded_but_all_reasons_are_kept(adapter, make_family):
    broken = make_family(
        family_id="fam-1",
        instances=[instance(i) for i in range(3)],
        adapter_name="mock",
        semantic_descriptors={"policy_compliance": True},
    )
    report = validate_family(broken, adapter, NICHES)
    assert report.feedback_for_scientist
    # The feedback is a truncation of the full list, which is itself kept whole.
    assert report.feedback_for_scientist == "; ".join(report.rejection_reasons[:6])
