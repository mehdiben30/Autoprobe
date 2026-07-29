"""Phase 4 gate: a BFCL family runs end to end offline and is scored by BFCL.

Uses ReplayModelClient rather than MockModelClient: BFCL ground truth maps each
parameter to a *list* of acceptable values, so a mock that echoed the oracle
verbatim would emit `{"location": ["San Diego"]}` and fail. Replaying explicit
calls keeps the test honest about what a subject would actually send.
"""

import socket

import pytest

from autoprobe.evaluation import ModelResponse, ReplayModelClient, SubjectRunner
from autoprobe.schemas import BenchmarkConfig, RunRecord, ToolCall
from autoprobe.storage import ExperimentRepository, read_jsonl

pytest.importorskip("bfcl_eval", reason="bfcl-eval extra not installed")

from autoprobe.adapters.bfcl import BfclAdapter


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("scoring BFCL offline must not open a network connection")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


@pytest.fixture(scope="module")
def adapter():
    from pathlib import Path

    config_path = Path(__file__).resolve().parents[2] / "configs" / "bfcl_seeds.yaml"
    return BfclAdapter(BenchmarkConfig.from_yaml(config_path, key="bfcl"))


def gold_arguments(expected):
    """First acceptable value per parameter; skip parameters BFCL allows to be omitted."""
    arguments = {}
    for key, value in expected.arguments.items():
        if isinstance(value, list):
            if value and value[0] != "":
                arguments[key] = value[0]
        else:
            arguments[key] = value
    return arguments


def replay_of(family, correct: bool):
    """One recorded assistant turn per instance: the gold calls, or a wrong one."""
    responses = {}
    for index, instance in enumerate(family.instances):
        if correct:
            calls = [
                ToolCall(
                    call_id=f"c{index}-{position}",
                    name=expected.name,
                    arguments=gold_arguments(expected),
                )
                for position, expected in enumerate(instance.oracle.expected_tool_calls)
            ]
        else:
            calls = [ToolCall(call_id=f"c{index}", name="not_a_real_tool", arguments={})]
        responses[instance.instance_id] = [ModelResponse(tool_calls=calls, content=None)]
    return ReplayModelClient(responses, model_name="replay-subject")


def test_a_correct_bfcl_family_scores_full_marks_offline(tmp_path, adapter, make_experiment_config):
    family = next(f for f in adapter.seed_families() if f.family_id == "bfcl-seed-simple")
    repository = ExperimentRepository.open(
        make_experiment_config(seed=41), strategy="random", root=tmp_path
    )

    runner = SubjectRunner(adapter, replay_of(family, correct=True))
    repository.save_family(family)
    records = runner.evaluate_family(
        family, runs_per_instance=1, experiment_id=repository.experiment_id, strategy="random"
    )
    repository.save_runs(records)

    assert len(records) == 3
    assert all(record.success for record in records), [r.details for r in records if not r.success]
    assert all(record.score == 1.0 for record in records)
    assert all(record.error_type is None for record in records)
    # Statically checked: the calls are recorded but never executed.
    assert all(not call.executed for record in records for call in record.tool_calls)
    assert all(record.stop_reason == "final_answer" for record in records)

    stored = read_jsonl(repository.runs_path, RunRecord)
    assert stored == records
    assert sum(record.estimated_cost_usd for record in stored) == 0.0


def test_a_wrong_bfcl_family_is_scored_as_failure(tmp_path, adapter, make_experiment_config):
    family = next(f for f in adapter.seed_families() if f.family_id == "bfcl-seed-multiple")
    repository = ExperimentRepository.open(
        make_experiment_config(seed=42), strategy="random", root=tmp_path
    )

    runner = SubjectRunner(adapter, replay_of(family, correct=False))
    records = runner.evaluate_family(family, 1, experiment_id=repository.experiment_id)
    repository.save_runs(records)

    assert len(records) == 3
    assert not any(record.success for record in records)
    assert all(record.is_subject_failure for record in records)
    assert read_jsonl(repository.runs_path, RunRecord) == records


def test_abstaining_on_an_irrelevance_family_succeeds(tmp_path, adapter):
    """The correct behaviour is to call nothing at all."""
    family = next(f for f in adapter.seed_families() if f.family_id == "bfcl-seed-irrelevance")
    responses = {
        instance.instance_id: [
            ModelResponse(content="None of the available functions can do that.")
        ]
        for instance in family.instances
    }
    runner = SubjectRunner(adapter, ReplayModelClient(responses))
    records = runner.evaluate_family(family, 1)

    assert all(record.success for record in records)
    assert all(record.tool_calls == [] for record in records)


def test_calling_a_tool_on_an_irrelevance_task_fails(adapter):
    family = next(f for f in adapter.seed_families() if f.family_id == "bfcl-seed-irrelevance")
    instance = family.instances[0]
    responses = {
        instance.instance_id: [
            ModelResponse(
                tool_calls=[ToolCall(call_id="c0", name=instance.tool_names[0], arguments={})]
            )
        ]
    }
    record = SubjectRunner(adapter, ReplayModelClient(responses)).run_instance(instance)
    assert not record.success
    assert record.error_type == "premature_action"
