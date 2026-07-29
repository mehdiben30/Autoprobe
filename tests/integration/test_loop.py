"""Phase 12 tests: the loop, its limits, and picking it back up after a crash."""

import json
import socket

import pytest

from autoprobe.adapters.mock import MockAdapter, default_state
from autoprobe.archive import QDArchive
from autoprobe.evaluation import MockModelClient, SubjectRunner
from autoprobe.experiment import (
    HALT_ATTEMPTS,
    HALT_TARGET_REACHED,
    HALT_TRAJECTORIES,
    ExperimentRunner,
)
from autoprobe.exploration import RandomStrategy
from autoprobe.generation import Scientist
from autoprobe.schemas import NicheCatalog, RunRecord
from autoprobe.storage import ExperimentRepository, read_jsonl

NICHES = NicheCatalog(
    niches=[
        {
            "niche_id": "grounding",
            "required": {"tool_selection": True, "argument_grounding": True},
        }
    ]
)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the loop must not open a network connection")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def tool_proposal(name, params):
    return {
        "name": name,
        "description": f"Tool {name}.",
        "parameters_json": json.dumps(
            {
                "type": "object",
                "properties": {p: {"type": "string", "description": p} for p in params},
                "required": list(params),
            }
        ),
    }


#: Two genuinely different families. Not two tags on the same one: the novelty
#: check rejects a proposal that varies only its wording or argument values, and
#: it is right to -- that makes a new instance, not a new family.
DIRECTORY = [
    ("Look up the user called grace in the directory.", "lookup_user", {"name": "grace"}),
    ("Look up the user called alan in the directory.", "lookup_user", {"name": "alan"}),
    ("Look up the user called ada in the directory.", "lookup_user", {"name": "ada"}),
]
ARITHMETIC = [
    ("What is 12 plus 30?", "add", {"a": 12, "b": 30}),
    ("Compute the total of 7 and 5 for me.", "add", {"a": 7, "b": 5}),
    ("I need the sum of 100 and 250.", "add", {"a": 100, "b": 250}),
]
FAMILIES = {
    "a": (DIRECTORY, ["lookup_user", "send_message"], "resolving people in a directory"),
    "b": (ARITHMETIC, ["add", "lookup_user"], "arithmetic over numbers in the prompt"),
}


def proposal(tag, n=3):
    """A family the mock adapter can run and the pipeline will accept."""
    situations, offered, domain = FAMILIES[tag]
    specs = {
        "lookup_user": ["name"],
        "send_message": ["user_id", "text"],
        "add": ["a", "b"],
    }
    instances = [
        {
            "user_prompt": prompt,
            "tools": [tool_proposal(name, specs[name]) for name in offered],
            "expected_calls": [{"name": target, "arguments_json": json.dumps(arguments)}],
            "expect_no_tool_calls": False,
        }
        for prompt, target, arguments in situations[:n]
    ]
    return {
        "name": f"Family {tag}",
        "description": f"Selection and grounding while {domain}.",
        "capability_hypothesis": "The subject picks the right tool and grounds its arguments.",
        "instances": instances,
    }


OK = {"verdict": "ok", "problems": [], "revised": None}
BAD = {"name": "x", "description": "d", "capability_hypothesis": "h", "instances": []}


def build_runner(tmp_path, make_experiment_config, scripted, *, config_overrides=None, **kwargs):
    config = make_experiment_config(
        seed=5,
        instances_per_family=3,
        runs_per_instance=1,
        **(config_overrides or {}),
    )
    repository = ExperimentRepository.open(config, strategy="random", root=tmp_path)
    adapter = MockAdapter()

    scientist = Scientist(
        MockModelClient(model_name="mock-scientist", structured_responses=scripted),
        adapter_name="mock",
        scorer_name="mock.expected_tool_calls",
        strategy="random",
        max_attempts=1,
    )
    runner = ExperimentRunner.resume(
        config,
        RandomStrategy(),
        scientist,
        adapter,
        SubjectRunner(adapter, MockModelClient("succeed")),
        NICHES,
        repository,
        initial_archive=QDArchive(NICHES),
        **kwargs,
    )
    return runner, repository, config


def patch_initial_state(monkeypatch):
    """Generated instances carry no state; give the mock its directory."""
    from autoprobe.generation import instance_generator

    original = instance_generator.build_family

    def with_state(proposal_obj, **kw):
        family = original(proposal_obj, **kw)
        return family.model_copy(
            update={
                "instances": [
                    i.model_copy(update={"initial_state": default_state()})
                    for i in family.instances
                ]
            }
        )

    monkeypatch.setattr(instance_generator, "build_family", with_state)
    from autoprobe.generation import scientist as scientist_module

    monkeypatch.setattr(scientist_module, "build_family", with_state)


# --------------------------------------------------------------------------- #
# One accepted iteration
# --------------------------------------------------------------------------- #


def test_an_accepted_iteration_writes_everything(tmp_path, make_experiment_config, monkeypatch):
    patch_initial_state(monkeypatch)
    runner, repository, _ = build_runner(
        tmp_path, make_experiment_config, [proposal("a"), OK], config_overrides={}
    )
    summary = runner.run(max_iterations=1)

    assert summary.accepted_families == 1
    assert summary.rejected_families == 0
    assert summary.subject_trajectories == 3
    assert summary.coverage == 1.0
    assert summary.validity_rate == 1.0

    assert len(repository.load_families()) == 1
    assert repository.run_count() == 3
    assert repository.load_archive() is not None
    assert repository.load_checkpoint() is not None
    assert repository.validations_path.exists()


def test_the_archive_and_the_family_ledger_agree(tmp_path, make_experiment_config, monkeypatch):
    patch_initial_state(monkeypatch)
    runner, repository, _ = build_runner(tmp_path, make_experiment_config, [proposal("a"), OK])
    runner.run(max_iterations=1)

    archived = {
        entry.family_id
        for niche in runner.state.archive.occupied_niches()
        for entry in runner.state.archive.families_in_niche(niche)
    }
    assert archived == {family.family_id for family in repository.load_families()}


# --------------------------------------------------------------------------- #
# One rejected iteration
# --------------------------------------------------------------------------- #


def test_a_rejected_iteration_records_the_rejection_and_continues(
    tmp_path, make_experiment_config, monkeypatch
):
    patch_initial_state(monkeypatch)
    runner, repository, _ = build_runner(tmp_path, make_experiment_config, [BAD, proposal("a"), OK])
    summary = runner.run(max_iterations=2)

    assert summary.rejected_families == 1
    assert summary.accepted_families == 1
    assert summary.validity_rate == 0.5
    assert repository.run_count() == 3, "only the accepted family was evaluated"
    assert summary.outcomes[0].rejection_reasons


def test_a_generator_failure_reaches_the_validation_ledger(
    tmp_path, make_experiment_config, monkeypatch
):
    """The rejection must be on disk, not only in the returned summary.

    A turn where the generator produced nothing never reaches the validator, so it
    used to return before writing anything. validations.jsonl then held successes
    only and reported a 100% validity rate whatever happened -- and validity rate
    is compared between strategies, so the number has to come off disk intact.
    """
    from autoprobe.experiment.iteration import GENERATION_FAILURE_PREFIX
    from autoprobe.validation.pipeline import ValidationReport

    patch_initial_state(monkeypatch)
    runner, repository, _ = build_runner(tmp_path, make_experiment_config, [BAD, proposal("a"), OK])
    summary = runner.run(max_iterations=2)

    records = read_jsonl(repository.validations_path, ValidationReport)
    assert [record.accepted for record in records] == [False, True]

    failure = records[0]
    assert failure.family_id.startswith(GENERATION_FAILURE_PREFIX)
    assert failure.checks == {"generation": False}
    assert failure.rejection_reasons, "the reasons are the point of the record"

    on_disk = sum(1 for record in records if record.accepted) / len(records)
    assert on_disk == summary.validity_rate


def test_every_turn_is_recorded_in_the_outcome_ledger(
    tmp_path, make_experiment_config, monkeypatch
):
    """One record per turn, whatever happened, with the niche it aimed at.

    The counters in the checkpoint can say nine proposals were lost; they cannot
    say which niche a strategy kept aiming at and failing to fill, and that is the
    thing being compared between strategies.
    """
    from autoprobe.experiment.iteration import IterationOutcome

    patch_initial_state(monkeypatch)
    runner, repository, _ = build_runner(tmp_path, make_experiment_config, [BAD, proposal("a"), OK])
    summary = runner.run(max_iterations=2)

    outcomes = read_jsonl(repository.outcomes_path, IterationOutcome)
    assert len(outcomes) == summary.iterations == 2
    assert [outcome.accepted for outcome in outcomes] == [False, True]
    assert [outcome.index for outcome in outcomes] == [1, 2]
    assert all(outcome.target_niche for outcome in outcomes), "the aim is the point"

    # The ledger, not the counter, is what the analysis reads.
    accepted = sum(1 for outcome in outcomes if outcome.accepted)
    assert accepted == summary.accepted_families
    assert len(outcomes) - accepted == summary.rejected_families


def test_a_rejection_still_checkpoints(tmp_path, make_experiment_config, monkeypatch):
    """A replayed rejection costs a paid generator call to re-derive."""
    patch_initial_state(monkeypatch)
    runner, repository, _ = build_runner(tmp_path, make_experiment_config, [BAD])
    runner.run(max_iterations=1)

    checkpoint = repository.load_checkpoint()
    assert checkpoint is not None
    assert checkpoint.iteration == 1
    assert checkpoint.rejected_families == 1


# --------------------------------------------------------------------------- #
# Limits
# --------------------------------------------------------------------------- #


def test_the_loop_stops_when_the_family_target_is_reached(
    tmp_path, make_experiment_config, monkeypatch
):
    patch_initial_state(monkeypatch)
    runner, _, _ = build_runner(
        tmp_path,
        make_experiment_config,
        [proposal("a"), OK, proposal("b"), OK],
        config_overrides={"target_accepted_families": 1},
    )
    summary = runner.run()
    assert summary.halt_reason == HALT_TARGET_REACHED
    assert summary.accepted_families == 1


def test_the_loop_stops_when_generator_attempts_run_out(
    tmp_path, make_experiment_config, monkeypatch
):
    patch_initial_state(monkeypatch)
    runner, _, _ = build_runner(
        tmp_path,
        make_experiment_config,
        [BAD] * 6,
        config_overrides={"target_accepted_families": 10, "max_generator_attempts": 2},
    )
    summary = runner.run()
    assert summary.halt_reason == HALT_ATTEMPTS
    assert summary.accepted_families == 0


def test_the_loop_stops_at_the_trajectory_ceiling(tmp_path, make_experiment_config, monkeypatch):
    patch_initial_state(monkeypatch)
    runner, _, _ = build_runner(
        tmp_path,
        make_experiment_config,
        [proposal("a"), OK, proposal("b"), OK],
        config_overrides={
            "target_accepted_families": 10,
            "budget": {"max_total_cost_usd": 0.0, "max_subject_trajectories": 2},
        },
    )
    summary = runner.run()
    assert summary.halt_reason == HALT_TRAJECTORIES


def test_the_halt_reason_is_always_reported(tmp_path, make_experiment_config, monkeypatch):
    """ "It finished" and "it ran out" produce different archives."""
    patch_initial_state(monkeypatch)
    runner, _, _ = build_runner(
        tmp_path,
        make_experiment_config,
        [proposal("a"), OK],
        config_overrides={"target_accepted_families": 1},
    )
    assert runner.run().halt_reason


# --------------------------------------------------------------------------- #
# Interruption and resume
# --------------------------------------------------------------------------- #


def test_an_interrupted_run_resumes_without_repeating_work(
    tmp_path, make_experiment_config, monkeypatch
):
    patch_initial_state(monkeypatch)
    config_overrides = {"target_accepted_families": 2}

    first, repository, config = build_runner(
        tmp_path, make_experiment_config, [proposal("a"), OK], config_overrides=config_overrides
    )
    first.run(max_iterations=1)
    assert repository.run_count() == 3
    families_after_first = {f.family_id for f in repository.load_families()}

    # A fresh process picks the experiment back up from disk alone.
    adapter = MockAdapter()
    resumed = ExperimentRunner.resume(
        config,
        RandomStrategy(),
        Scientist(
            MockModelClient(model_name="mock-scientist", structured_responses=[proposal("b"), OK]),
            adapter_name="mock",
            scorer_name="mock.expected_tool_calls",
            max_attempts=1,
        ),
        adapter,
        SubjectRunner(adapter, MockModelClient("succeed")),
        NICHES,
        ExperimentRepository(repository.experiment_id, root=tmp_path),
    )
    assert resumed.state.accepted_families == 1
    assert len(resumed.state.completed_runs) == 3
    assert families_after_first <= set(resumed.state.families)

    summary = resumed.run(max_iterations=1)
    assert summary.accepted_families == 2


def test_no_run_is_ever_recorded_twice(tmp_path, make_experiment_config, monkeypatch):
    patch_initial_state(monkeypatch)
    runner, repository, _config = build_runner(
        tmp_path,
        make_experiment_config,
        [proposal("a"), OK, proposal("b"), OK],
        config_overrides={"target_accepted_families": 2},
    )
    runner.run(max_iterations=2)

    stored = read_jsonl(repository.runs_path, RunRecord)
    keys = [(run.family_id, run.instance_id, run.repetition) for run in stored]
    assert len(keys) == len(set(keys))
    assert len({run.run_id for run in stored}) == len(stored)


def test_resuming_restores_the_random_state(tmp_path, make_experiment_config, monkeypatch):
    """Without this, a resumed run diverges from an uninterrupted one."""
    patch_initial_state(monkeypatch)
    runner, repository, config = build_runner(tmp_path, make_experiment_config, [BAD])
    runner.run(max_iterations=1)
    expected = runner.state.rng.random()

    from autoprobe.experiment.resume import restore

    resumed = restore(
        ExperimentRepository(repository.experiment_id, root=tmp_path),
        NICHES,
        strategy_name="random",
        seed=config.seed,
    )
    assert resumed.rng.random() == expected


def test_a_resumed_archive_keeps_its_coverage(tmp_path, make_experiment_config, monkeypatch):
    patch_initial_state(monkeypatch)
    runner, repository, config = build_runner(tmp_path, make_experiment_config, [proposal("a"), OK])
    runner.run(max_iterations=1)

    from autoprobe.experiment.resume import restore

    resumed = restore(
        ExperimentRepository(repository.experiment_id, root=tmp_path),
        NICHES,
        strategy_name="random",
        seed=config.seed,
    )
    assert resumed.archive.coverage() == runner.state.archive.coverage()
    assert resumed.archive.total_families() == 1


def test_a_fresh_experiment_reports_itself_as_fresh(tmp_path, make_experiment_config):
    config = make_experiment_config(seed=1)
    repository = ExperimentRepository.open(config, strategy="random", root=tmp_path)
    from autoprobe.experiment.resume import restore

    state = restore(repository, NICHES, strategy_name="random", seed=config.seed)
    assert state.is_fresh
    assert state.iterations_done == 0
    assert state.completed_runs == set()


# --------------------------------------------------------------------------- #
# The seed families behind an initial archive must be visible
# --------------------------------------------------------------------------- #


def seeded_archive(niches, make_family, count=2):
    """An archive holding families, as `initialize-archive` produces."""
    from autoprobe.schemas import FamilyEvaluationSummary

    archive = QDArchive(niches)
    families = []
    # All in one cell: a cell holds several families, and what matters here is
    # that they are reachable, not where they sit.
    niche_id = niches.feasible_niche_ids[0]
    for index in range(count):
        family = make_family(family_id=f"seed-{index}")
        family.validation_status = "accepted"
        archive.insert_family(
            family,
            FamilyEvaluationSummary(
                family_id=family.family_id,
                niche_id=niche_id,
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
        families.append(family)
    return archive, families


def test_seed_families_are_offered_as_parents(tmp_path, make_experiment_config, make_family):
    """The archive stores ids; without the families the scientist generates blind.

    Novelty in particular chooses parents *by distance*, so with an empty lookup it
    stops implementing its own mechanism entirely.
    """
    from autoprobe.experiment.resume import restore
    from autoprobe.exploration import seeded_rng

    niches = NicheCatalog(niches=[{"niche_id": "grounding", "required": {"tool_selection": True}}])
    config = make_experiment_config(seed=3)
    repository = ExperimentRepository.open(config, strategy="random", root=tmp_path)
    archive, families = seeded_archive(niches, make_family)
    repository.save_archive(archive.serialize())

    without = restore(repository, niches, strategy_name="random", seed=3)
    assert without.archive.total_families() == 2
    assert without.families == {}, "the archive alone cannot supply families"

    with_seeds = restore(
        repository, niches, strategy_name="random", seed=3, initial_families=families
    )
    assert len(with_seeds.families) == 2
    assert with_seeds.accepted_families == 0, "seed families belong to no strategy"

    strategy = RandomStrategy()
    target = strategy.select_target(with_seeds.archive, seeded_rng(3, "random"))
    parents = strategy.select_parents(
        with_seeds.archive, target, seeded_rng(3, "random"), with_seeds.families
    )
    assert parents, "the scientist must be offered the seed families as parents"


def test_seed_families_do_not_count_towards_the_strategy_target(
    tmp_path, make_experiment_config, make_family
):
    from autoprobe.experiment.resume import restore

    niches = NicheCatalog(niches=[{"niche_id": "grounding", "required": {"tool_selection": True}}])
    config = make_experiment_config(seed=4)
    repository = ExperimentRepository.open(config, strategy="random", root=tmp_path)
    _, families = seeded_archive(niches, make_family, count=1)

    state = restore(repository, niches, strategy_name="random", seed=4, initial_families=families)
    assert state.accepted_families == 0
    assert len(state.families) == 1
