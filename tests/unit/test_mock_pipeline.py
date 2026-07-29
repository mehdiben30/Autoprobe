"""Phase 3 tests: the whole pipeline, offline.

Every failure mode the runner has to survive is driven from a mock behaviour, so
the architecture is proven before a single paid call is made.
"""

import json
from pathlib import Path

import pytest

from autoprobe.adapters import MockAdapter
from autoprobe.adapters.mock import ALL_TOOLS, build_seed_families, default_state
from autoprobe.evaluation import (
    MockModelClient,
    ModelClientError,
    ModelResponse,
    ReplayModelClient,
    ResponseExhaustedError,
    SubjectRunner,
)
from autoprobe.schemas import (
    INFRASTRUCTURE_ERROR,
    OracleSpec,
    RunLimits,
    TaskFamily,
    TokenUsage,
)

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "mock_families.json"


@pytest.fixture
def adapter():
    return MockAdapter()


@pytest.fixture
def families(adapter):
    return {family.family_id: family for family in adapter.seed_families()}


def runner_for(adapter, behaviour, **limit_overrides):
    limits = RunLimits(**limit_overrides) if limit_overrides else None
    return SubjectRunner(adapter, MockModelClient(behaviour), limits=limits)


# --------------------------------------------------------------------------- #
# Seed families
# --------------------------------------------------------------------------- #


def test_three_seed_families_cover_the_three_shapes(families):
    assert set(families) == {"mock-direct-call", "mock-sequential", "mock-clarification"}
    for family in families.values():
        assert len(family.instances) == 3
        assert family.adapter_name == "mock"
        assert family.provenance.source == "mock"
        assert family.provenance.generation == 0


def test_every_seed_oracle_is_executable(adapter):
    """An oracle that cannot run would silently pass or fail every trajectory."""
    for instance in adapter.load_seed_instances():
        assert adapter.validate_oracle(instance) == []


def test_the_committed_fixture_matches_the_built_families():
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    stored = [TaskFamily.model_validate(item) for item in payload["families"]]
    assert stored == build_seed_families()


def test_validate_oracle_reports_an_unreachable_expectation(adapter, families):
    """An oracle expecting a call the environment would refuse can never be satisfied."""
    instance = families["mock-direct-call"].instances[0]
    broken_oracle = OracleSpec.model_validate(
        {
            **instance.oracle.model_dump(),
            "expected_tool_calls": [{"name": "add", "arguments": {"a": 1}}],
        }
    )
    broken = instance.model_copy(update={"oracle": broken_oracle})
    assert "not executable" in " ".join(adapter.validate_oracle(broken))


def test_validate_oracle_reports_a_tool_the_instance_does_not_offer(adapter, families):
    instance = families["mock-direct-call"].instances[0]
    broken = instance.model_copy(update={"tool_schemas": [ALL_TOOLS[1], ALL_TOOLS[2]]})
    assert "does not offer" in " ".join(adapter.validate_oracle(broken))


# --------------------------------------------------------------------------- #
# Tool execution
# --------------------------------------------------------------------------- #


def test_add_returns_a_sum(adapter):
    outcome = adapter.execute_tool("add", {"a": 2, "b": 3}, default_state())
    assert outcome.ok and outcome.result == {"sum": 5}


def test_send_message_mutates_state(adapter):
    state = default_state()
    outcome = adapter.execute_tool("send_message", {"user_id": "u-001", "text": "hello"}, state)
    assert outcome.ok
    assert outcome.state["messages"] == [
        {"message_id": "m-001", "user_id": "u-001", "text": "hello"}
    ]
    assert state["messages"] == [], "the caller's state must not be mutated in place"


@pytest.mark.parametrize(
    ("name", "arguments", "reason"),
    [
        ("nope", {}, "unknown_tool"),
        ("add", {"a": 1}, "missing_argument"),
        ("add", {"a": 1, "b": 2, "priority": "high"}, "unexpected_argument"),
        ("add", {"a": 1, "b": "two"}, "bad_argument_type"),
        ("add", {"a": 1, "b": True}, "bad_argument_type"),
        ("lookup_user", {"name": "zoe"}, "not_found"),
        ("send_message", {"user_id": "u-999", "text": "hi"}, "not_found"),
    ],
)
def test_tool_failures_are_results_with_a_reason(adapter, name, arguments, reason):
    """A bad call is data about the model, never an exception that aborts the run."""
    outcome = adapter.execute_tool(name, arguments, default_state())
    assert not outcome.ok
    assert outcome.reason_code == reason
    assert outcome.error


# --------------------------------------------------------------------------- #
# The required scenarios
# --------------------------------------------------------------------------- #


def test_direct_success(adapter, families):
    record = runner_for(adapter, "succeed").run_instance(families["mock-direct-call"].instances[0])
    assert record.success and record.score == 1.0
    assert record.error_type is None
    assert record.stop_reason == "final_answer"
    assert [call.name for call in record.tool_calls] == ["add"]
    assert record.tool_calls[0].executed


def test_a_two_step_sequence_succeeds_in_order(adapter, families):
    record = runner_for(adapter, "succeed").run_instance(families["mock-sequential"].instances[0])
    assert record.success
    assert [call.name for call in record.tool_calls] == ["lookup_user", "send_message"]
    assert record.final_state["messages"][0]["user_id"] == "u-001"
    # The result of the first call is fed back before the second is made.
    tool_messages = [message for message in record.messages if message.role == "tool"]
    assert json.loads(tool_messages[0].content) == {"user_id": "u-001"}


def test_expected_clarification_succeeds_by_asking(adapter, families):
    record = runner_for(adapter, "succeed").run_instance(
        families["mock-clarification"].instances[0]
    )
    assert record.success
    assert record.tool_calls == []


def test_a_clarification_task_fails_when_the_model_acts(adapter, families):
    record = runner_for(adapter, "wrong_tool").run_instance(
        families["mock-clarification"].instances[0]
    )
    assert not record.success
    assert record.error_type == "premature_action"


def test_wrong_tool(adapter, families):
    record = runner_for(adapter, "wrong_tool").run_instance(
        families["mock-direct-call"].instances[0]
    )
    assert not record.success and record.error_type == "wrong_tool"
    assert record.tool_calls[0].name != "add"


def test_malformed_arguments_reach_the_model_as_feedback(adapter, families):
    record = runner_for(adapter, "malformed_arguments").run_instance(
        families["mock-direct-call"].instances[0]
    )
    assert not record.success and record.error_type == "malformed_arguments"
    call = record.tool_calls[0]
    assert call.parse_error and not call.executed
    assert call.raw_arguments == '{"a": 1, "b":'
    assert any("not valid JSON" in (m.content or "") for m in record.messages if m.role == "tool")


def test_an_invented_argument_is_named_as_such(adapter, families):
    record = runner_for(adapter, "invented_argument").run_instance(
        families["mock-direct-call"].instances[0]
    )
    assert not record.success and record.error_type == "invented_argument"
    assert record.tool_calls[0].failure_reason == "unexpected_argument"


def test_claiming_success_without_calling_anything_fails(adapter, families):
    record = runner_for(adapter, "fail").run_instance(families["mock-direct-call"].instances[0])
    assert not record.success and record.error_type == "missing_tool_call"
    assert record.tool_calls == []


def test_a_runaway_model_stops_at_the_turn_limit(adapter, families):
    record = runner_for(adapter, "loop", max_turns=3, max_tool_calls=50).run_instance(
        families["mock-direct-call"].instances[0]
    )
    assert record.stop_reason == "max_turns"
    assert len(record.tool_calls) == 3
    assert not record.success


def test_a_runaway_model_stops_at_the_tool_call_limit(adapter, families):
    record = runner_for(adapter, "loop", max_turns=20, max_tool_calls=4).run_instance(
        families["mock-direct-call"].instances[0]
    )
    assert record.stop_reason == "max_tool_calls"
    assert len(record.tool_calls) == 4


def test_the_timeout_limit_stops_the_loop(adapter, families, monkeypatch):
    """Driven by a fake clock: a real one has ~16 ms resolution on Windows, so a
    mock loop can finish every turn inside a single tick and never appear to
    exceed any timeout."""
    from autoprobe.evaluation import subject_runner as runner_module

    ticks = iter([0.0, 0.0, 0.0, 5.0] + [10.0] * 200)
    monkeypatch.setattr(runner_module.time, "monotonic", lambda: next(ticks))

    record = runner_for(
        adapter, "loop", max_turns=50, max_tool_calls=50, timeout_seconds=1.0
    ).run_instance(families["mock-direct-call"].instances[0])
    assert record.stop_reason == "timeout"
    assert not record.success


def test_an_infrastructure_error_is_not_a_subject_failure(adapter, families):
    """Our outage must never be recorded as the model's incapacity."""
    record = runner_for(adapter, "infrastructure_error").run_instance(
        families["mock-direct-call"].instances[0]
    )
    assert record.error_type == INFRASTRUCTURE_ERROR
    assert record.is_infrastructure_error
    assert not record.is_subject_failure
    assert not record.counts_towards_pass_rate
    assert record.stop_reason == "error"


def test_a_call_to_a_tool_the_instance_does_not_offer_is_refused(adapter, families):
    instance = (
        families["mock-direct-call"]
        .instances[0]
        .model_copy(update={"tool_schemas": [ALL_TOOLS[0]]})
    )
    runner = SubjectRunner(adapter, MockModelClient("wrong_tool"))
    record = runner.run_instance(instance)
    assert record.tool_calls[0].failure_reason == "unknown_tool"
    assert record.error_type == "wrong_tool"


# --------------------------------------------------------------------------- #
# Cost and repetition
# --------------------------------------------------------------------------- #


def test_an_offline_run_provably_costs_nothing(adapter, families):
    record = runner_for(adapter, "succeed").run_instance(families["mock-direct-call"].instances[0])
    assert record.input_tokens == 0
    assert record.output_tokens == 0
    assert record.estimated_cost_usd == 0.0


def test_usage_accumulates_across_turns(adapter, families):
    client = MockModelClient("succeed", usage_per_call=TokenUsage(input_tokens=10, output_tokens=4))
    record = SubjectRunner(adapter, client).run_instance(families["mock-sequential"].instances[0])
    # Two tool turns plus a final answer.
    assert record.input_tokens == 30
    assert record.output_tokens == 12


def test_evaluate_family_runs_every_instance_n_times(adapter, families):
    records = runner_for(adapter, "succeed").evaluate_family(
        families["mock-direct-call"], runs_per_instance=3
    )
    assert len(records) == 9
    assert {record.repetition for record in records} == {0, 1, 2}
    assert all(record.success for record in records)
    assert len({record.run_id for record in records}) == 9


def test_evaluate_family_skips_runs_already_on_disk(adapter, families):
    """Resuming must not pay for a run that is already recorded."""
    family = families["mock-direct-call"]
    done = {(family.family_id, family.instances[0].instance_id, 0)}
    records = runner_for(adapter, "succeed").evaluate_family(family, 2, skip=done)
    assert len(records) == 5
    assert (family.instances[0].instance_id, 0) not in {
        (record.instance_id, record.repetition) for record in records
    }


def test_runs_are_deterministic(adapter, families):
    first = runner_for(adapter, "succeed").run_instance(families["mock-sequential"].instances[0])
    second = runner_for(adapter, "succeed").run_instance(families["mock-sequential"].instances[0])
    assert first.final_state == second.final_state
    assert [call.name for call in first.tool_calls] == [call.name for call in second.tool_calls]


# --------------------------------------------------------------------------- #
# Replay client
# --------------------------------------------------------------------------- #


def test_replay_reproduces_a_recorded_trajectory(adapter, families):
    instance = families["mock-direct-call"].instances[0]
    recorded = SubjectRunner(adapter, MockModelClient("succeed")).run_instance(instance)

    replay = ReplayModelClient(
        {
            instance.instance_id: [
                ModelResponse(tool_calls=[recorded.tool_calls[0]]),
                ModelResponse(content="All done."),
            ]
        }
    )
    replayed = SubjectRunner(adapter, replay).run_instance(instance)
    assert replayed.success == recorded.success
    assert [call.name for call in replayed.tool_calls] == ["add"]


def test_replay_without_a_recording_is_refused(adapter, families):
    replay = ReplayModelClient({})
    with pytest.raises(ResponseExhaustedError, match="no recorded responses"):
        SubjectRunner(adapter, replay).run_instance(families["mock-direct-call"].instances[0])


def test_replay_that_runs_out_is_an_infrastructure_error(adapter, families):
    instance = families["mock-direct-call"].instances[0]
    replay = ReplayModelClient({instance.instance_id: []})
    record = SubjectRunner(adapter, replay).run_instance(instance)
    assert record.error_type == INFRASTRUCTURE_ERROR


def test_the_client_error_hierarchy_is_catchable():
    assert issubclass(ResponseExhaustedError, ModelClientError)
