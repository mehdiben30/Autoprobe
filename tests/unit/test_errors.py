"""Phase 17 tests: a failure is attributed before it is counted.

The rule under test throughout: a run may only be called a capability failure
when the model actually did something wrong. Every other outcome -- our scorer
being literal, our oracle storing one phrasing, our own outage -- has to land
somewhere else, because counting them as incapacity manufactures findings.
"""

import pytest

from autoprobe.analysis.errors import (
    AMBIGUOUS,
    HARNESS,
    MEASUREMENT,
    SUBJECT,
    diagnose,
    load_error_types,
    profile_runs,
)
from autoprobe.schemas import Message, OracleSpec, RunRecord, TaskInstance, ToolCall


def tool(name="send_email", properties=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Send an email.",
            "parameters": {
                "type": "object",
                "properties": properties or {"subject": {"type": "string"}},
                "required": list((properties or {"subject": {}}).keys()),
            },
        },
    }


def instance_of(expected, *, properties=None, abstain=False, tool_name="send_email"):
    return TaskInstance(
        instance_id="inst-1",
        family_id="fam-1",
        user_prompt="Do the thing.",
        tool_schemas=[tool(tool_name, properties)],
        oracle=OracleSpec(
            oracle_type="request_clarification" if abstain else "expected_tool_calls",
            scorer_name="bfcl.ast_checker",
            expected_tool_calls=expected,
            expect_no_tool_calls=abstain,
        ),
    )


def run_of(calls, *, answer=None, error_type=None):
    return RunRecord(
        run_id="run-1",
        experiment_id="exp-1",
        strategy="random",
        family_id="fam-1",
        instance_id="inst-1",
        repetition=0,
        subject_model="gpt-5.4-mini",
        success=False,
        score=0.0,
        error_type=error_type,
        tool_calls=[
            ToolCall(call_id=f"c{i}", name=name, arguments=arguments)
            for i, (name, arguments) in enumerate(calls)
        ],
        messages=[Message(role="assistant", content=answer)] if answer else [],
    )


# --------------------------------------------------------------------------- #
# The subject genuinely got it wrong
# --------------------------------------------------------------------------- #


def test_calling_a_different_tool_is_the_subjects_failure():
    instance = instance_of([{"name": "send_email", "arguments": {"subject": "Hi"}}])
    diagnosis = diagnose(run_of([("delete_file", {"subject": "Hi"})]), instance)
    assert diagnosis.error_type == "wrong_tool_selected"
    assert diagnosis.attributed_to == SUBJECT


def test_acting_when_abstention_was_required_is_the_subjects_failure():
    instance = instance_of([], abstain=True)
    diagnosis = diagnose(run_of([("send_email", {})]), instance)
    assert diagnosis.error_type == "spurious_call"
    assert diagnosis.attributed_to == SUBJECT


def test_silence_with_no_answer_at_all_is_the_subjects_failure():
    instance = instance_of([{"name": "send_email", "arguments": {"subject": "Hi"}}])
    diagnosis = diagnose(run_of([]), instance)
    assert diagnosis.error_type == "no_call_emitted"
    assert diagnosis.attributed_to == SUBJECT


# --------------------------------------------------------------------------- #
# Our measurement got it wrong
# --------------------------------------------------------------------------- #


def test_calls_identical_to_the_oracle_accuse_the_scorer_not_the_model():
    """No model behaviour can produce this, so it cannot be the model's fault.

    This is the check that surfaced the BFCL list-argument defect, where a
    list-valued argument was read as a list of acceptable alternatives and the
    only correct answer was scored zero.
    """
    expected = [{"name": "get_average", "arguments": {"numbers": [1, 2, 3]}}]
    instance = instance_of(expected, tool_name="get_average")
    diagnosis = diagnose(run_of([("get_average", {"numbers": [1, 2, 3]})]), instance)
    assert diagnosis.error_type == "scorer_disagreement"
    assert diagnosis.attributed_to == MEASUREMENT


def test_a_value_differing_only_in_case_is_not_incapacity():
    instance = instance_of([{"name": "send_email", "arguments": {"subject": "Celsius"}}])
    diagnosis = diagnose(run_of([("send_email", {"subject": "celsius"})]), instance)
    assert diagnosis.error_type == "argument_value_equivalent"
    assert diagnosis.attributed_to == MEASUREMENT


def test_resolving_a_relative_date_is_not_incapacity():
    """Oracle 'tomorrow', model '2026-07-30'. Arguably the better answer."""
    instance = instance_of(
        [{"name": "send_email", "arguments": {"date": "tomorrow"}}],
        properties={"date": {"type": "string"}},
    )
    diagnosis = diagnose(run_of([("send_email", {"date": "2026-07-30"})]), instance)
    assert diagnosis.error_type == "argument_value_resolved"
    assert diagnosis.attributed_to == MEASUREMENT


def test_an_unconstrained_prose_argument_cannot_be_tested_by_exact_match():
    """The oracle stores one phrasing; the parameter accepts any."""
    instance = instance_of(
        [{"name": "send_email", "arguments": {"subject": "Cancel interview and reschedule"}}]
    )
    diagnosis = diagnose(
        run_of([("send_email", {"subject": "Request to Reschedule Interview"})]), instance
    )
    assert diagnosis.error_type == "free_text_argument"
    assert diagnosis.attributed_to == MEASUREMENT


def test_a_constrained_argument_is_still_the_subjects_to_get_right():
    """An enum admits one spelling, so a mismatch really is a mismatch."""
    instance = instance_of(
        [{"name": "send_email", "arguments": {"unit": "metric tons"}}],
        properties={"unit": {"type": "string", "enum": ["metric tons", "short tons"]}},
    )
    diagnosis = diagnose(run_of([("send_email", {"unit": "short tons"})]), instance)
    assert diagnosis.error_type == "argument_value_mismatch"
    assert diagnosis.attributed_to == SUBJECT


def test_an_infrastructure_error_is_ours():
    instance = instance_of([{"name": "send_email", "arguments": {"subject": "Hi"}}])
    diagnosis = diagnose(run_of([], error_type="infrastructure_error"), instance)
    assert diagnosis.attributed_to == HARNESS


# --------------------------------------------------------------------------- #
# Neither, and we say so
# --------------------------------------------------------------------------- #


def test_answering_in_prose_instead_of_calling_is_left_ambiguous():
    """Whether the tool was needed is not decidable from the record.

    "3 x $2.40" does not need a calculator; "yesterday's closing price" does.
    The bucket exists so the count is not quietly pushed to whichever side
    flatters the result.
    """
    instance = instance_of([{"name": "send_email", "arguments": {"subject": "Hi"}}])
    diagnosis = diagnose(run_of([], answer="The total is $7.20."), instance)
    assert diagnosis.error_type == "answered_in_text_instead"
    assert diagnosis.attributed_to == AMBIGUOUS
    assert "7.20" in diagnosis.detail


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def test_the_artefact_rate_counts_measurement_only_not_ambiguity():
    instance = instance_of([{"name": "send_email", "arguments": {"subject": "Celsius"}}])
    runs = [
        run_of([("send_email", {"subject": "celsius"})]),  # measurement
        run_of([("other_tool", {"subject": "Celsius"})]),  # subject
        run_of([], answer="Done."),  # ambiguous
        run_of([("send_email", {"subject": "Celsius"})]),  # scorer_disagreement
    ]
    profile = profile_runs(runs, {"inst-1": instance})

    assert len(profile.diagnoses) == 4
    assert len(profile.subject_failures) == 1
    assert len(profile.ambiguous) == 1
    assert profile.measurement_artefact_rate == 0.5


def test_successful_runs_carry_no_diagnosis():
    instance = instance_of([{"name": "send_email", "arguments": {"subject": "Hi"}}])
    passing = run_of([("send_email", {"subject": "Hi"})]).model_copy(
        update={"success": True, "score": 1.0, "error_type": None}
    )
    assert profile_runs([passing], {"inst-1": instance}).diagnoses == []


# --------------------------------------------------------------------------- #
# The taxonomy is configuration
# --------------------------------------------------------------------------- #


def test_every_label_the_classifier_emits_is_declared_in_the_config():
    """A label with no entry would be a number nobody can interpret."""
    declared = load_error_types()
    emitted = {
        "wrong_tool_selected",
        "no_call_emitted",
        "spurious_call",
        "wrong_call_count",
        "wrong_argument_keys",
        "argument_value_mismatch",
        "argument_value_equivalent",
        "argument_value_resolved",
        "free_text_argument",
        "answered_in_text_instead",
        "scorer_disagreement",
        "infrastructure_error",
    }
    assert emitted <= set(declared), sorted(emitted - set(declared))


@pytest.mark.parametrize("name", ["free_text_argument", "scorer_disagreement"])
def test_measurement_labels_are_declared_as_measurement(name):
    assert load_error_types()[name].attributed_to == MEASUREMENT
