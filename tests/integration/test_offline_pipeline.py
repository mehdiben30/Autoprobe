"""Phase 3 gate: family -> instances -> runs -> scores -> JSONL, with no network.

This is the architectural proof. Everything from Phase 4 on replaces a *part* of
this path (a real benchmark, a real subject, a real scientist) without changing
its shape.
"""

import socket

import pytest

from autoprobe.adapters import MockAdapter
from autoprobe.evaluation import MockModelClient, SubjectRunner
from autoprobe.schemas import INFRASTRUCTURE_ERROR, RunRecord
from autoprobe.storage import ExperimentRepository, read_jsonl


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail loudly if anything in this path tries to open a socket."""

    def forbidden(*args, **kwargs):
        raise AssertionError("the offline pipeline must not open a network connection")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def test_a_family_runs_end_to_end_and_lands_in_jsonl(tmp_path, make_experiment_config):
    adapter = MockAdapter()
    family = adapter.seed_families()[1]  # the sequential family
    config = make_experiment_config(subject={"name": "mock-subject", "provider": "mock"})
    repository = ExperimentRepository.open(config, strategy="random", root=tmp_path)

    runner = SubjectRunner(adapter, MockModelClient("succeed"))
    repository.save_family(family)
    records = runner.evaluate_family(
        family,
        runs_per_instance=3,
        experiment_id=repository.experiment_id,
        strategy="random",
    )
    repository.save_runs(records)

    assert len(records) == 9  # 3 instances x 3 repetitions
    assert all(record.success for record in records)

    stored = read_jsonl(repository.runs_path, RunRecord)
    assert len(stored) == 9
    assert stored == records
    assert {record.family_id for record in stored} == {family.family_id}
    assert repository.completed_run_keys() == {
        (family.family_id, instance.instance_id, repetition)
        for instance in family.instances
        for repetition in range(3)
    }
    assert repository.load_families() == [family]
    assert sum(record.estimated_cost_usd for record in stored) == 0.0


def test_a_failing_subject_produces_scored_failures_not_crashes(tmp_path, make_experiment_config):
    adapter = MockAdapter()
    family = adapter.seed_families()[0]
    repository = ExperimentRepository.open(
        make_experiment_config(seed=99), strategy="random", root=tmp_path
    )

    runner = SubjectRunner(adapter, MockModelClient("wrong_tool"))
    records = runner.evaluate_family(family, 2, experiment_id=repository.experiment_id)
    repository.save_runs(records)

    assert len(records) == 6
    assert not any(record.success for record in records)
    assert {record.error_type for record in records} == {"wrong_tool"}
    assert all(record.is_subject_failure for record in records)
    assert read_jsonl(repository.runs_path, RunRecord) == records


def test_an_interrupted_family_resumes_without_repeating_work(tmp_path, make_experiment_config):
    adapter = MockAdapter()
    family = adapter.seed_families()[0]
    config = make_experiment_config(seed=5)
    runner = SubjectRunner(adapter, MockModelClient("succeed"))

    first = ExperimentRepository.open(config, strategy="random", root=tmp_path)
    # An interruption after the first instance's runs were written.
    partial = runner.evaluate_family(
        family.model_copy(update={"instances": family.instances[:1]}),
        2,
        experiment_id=first.experiment_id,
    )
    first.save_runs(partial)
    assert first.run_count() == 2

    resumed = ExperimentRepository.open(config, strategy="random", root=tmp_path, resume=True)
    remaining = runner.evaluate_family(
        family, 2, experiment_id=resumed.experiment_id, skip=resumed.completed_run_keys()
    )
    resumed.save_runs(remaining)

    assert len(remaining) == 4, "only the missing runs are executed"
    assert resumed.run_count() == 6
    keys = [(run.instance_id, run.repetition) for run in resumed.load_runs()]
    assert len(keys) == len(set(keys)), "no run is recorded twice"


def test_infrastructure_errors_do_not_pollute_the_pass_rate(tmp_path, make_experiment_config):
    adapter = MockAdapter()
    family = adapter.seed_families()[0]
    repository = ExperimentRepository.open(
        make_experiment_config(seed=11), strategy="random", root=tmp_path
    )

    good = SubjectRunner(adapter, MockModelClient("succeed")).evaluate_family(family, 1)
    broken = SubjectRunner(adapter, MockModelClient("infrastructure_error")).evaluate_family(
        family, 1
    )
    repository.save_runs(good + broken)

    stored = repository.load_runs()
    scorable = [record for record in stored if record.counts_towards_pass_rate]
    assert len(stored) == 6
    assert len(scorable) == 3
    assert sum(record.success for record in scorable) / len(scorable) == 1.0
    assert {record.error_type for record in stored if not record.counts_towards_pass_rate} == {
        INFRASTRUCTURE_ERROR
    }
