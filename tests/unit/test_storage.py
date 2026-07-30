"""Phase 2 tests: durability, identity, and refusing to destroy existing work."""

import builtins
import json
import os
import random

import pytest

from autoprobe.schemas import ArchiveState, RunRecord, TaskFamily
from autoprobe.storage import (
    Checkpoint,
    CorruptRecordError,
    ExperimentExistsError,
    ExperimentMismatchError,
    ExperimentRepository,
    FileLockedError,
    append_jsonl,
    compute_experiment_id,
    count_jsonl,
    encode_rng_state,
    read_json,
    read_jsonl,
    restore_rng,
    slugify,
    stable_digest,
    write_json_atomic,
    write_text_atomic,
)
from autoprobe.storage import jsonl as jsonl_module


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch):
    """Retries are exercised for their logic, not their patience."""
    monkeypatch.setattr(jsonl_module, "_sleep_backoff", lambda attempt: None)


# --------------------------------------------------------------------------- #
# JSONL ledgers
# --------------------------------------------------------------------------- #


def test_append_then_read_roundtrip(tmp_path, make_run):
    path = tmp_path / "nested" / "runs.jsonl"
    runs = [make_run(run_id=f"run-{index}", repetition=index) for index in range(3)]
    for run in runs:
        append_jsonl(path, run)

    assert path.exists(), "parent directories must be created"
    assert read_jsonl(path, RunRecord) == runs
    assert count_jsonl(path) == 3


def test_append_writes_one_line_per_object(tmp_path, make_family):
    path = tmp_path / "families.jsonl"
    append_jsonl(path, make_family(family_id="fam-1"))
    append_jsonl(path, make_family(family_id="fam-2"))

    raw = path.read_bytes()
    assert raw.count(b"\n") == 2
    assert b"\r\n" not in raw, "line endings must stay LF so ledgers diff cleanly"


def test_append_preserves_unicode_readably(tmp_path, make_family):
    path = tmp_path / "families.jsonl"
    append_jsonl(path, make_family(description="Réserve une table à 20 h — ça marche ?"))
    assert "Réserve une table à 20 h" in path.read_text(encoding="utf-8")


def test_read_of_a_missing_ledger_is_empty_not_an_error(tmp_path):
    assert read_jsonl(tmp_path / "absent.jsonl", RunRecord) == []
    assert count_jsonl(tmp_path / "absent.jsonl") == 0
    with pytest.raises(FileNotFoundError):
        read_jsonl(tmp_path / "absent.jsonl", RunRecord, missing_ok=False)


def test_blank_lines_are_ignored(tmp_path, make_run):
    path = tmp_path / "runs.jsonl"
    append_jsonl(path, make_run())
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n")
    assert len(read_jsonl(path, RunRecord)) == 1


def test_truncated_final_line_is_recoverable(tmp_path, make_run):
    """A crash mid-append must not make the whole experiment unreadable."""
    path = tmp_path / "runs.jsonl"
    append_jsonl(path, make_run(run_id="run-0"))
    append_jsonl(path, make_run(run_id="run-1"))
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"run_id": "run-2", "experiment')  # killed mid-write

    with pytest.raises(CorruptRecordError):
        read_jsonl(path, RunRecord)

    recovered = read_jsonl(path, RunRecord, tolerate_partial_tail=True)
    assert [run.run_id for run in recovered] == ["run-0", "run-1"]


def test_corruption_before_the_last_line_is_never_tolerated(tmp_path, make_run):
    """Dropping a record we already reported as durable would be silent data loss."""
    path = tmp_path / "runs.jsonl"
    append_jsonl(path, make_run(run_id="run-0"))
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write("{ not json\n")
    append_jsonl(path, make_run(run_id="run-2"))

    with pytest.raises(CorruptRecordError) as error:
        read_jsonl(path, RunRecord, tolerate_partial_tail=True)
    assert error.value.line_number == 2


def test_wellformed_json_of_the_wrong_shape_is_a_hard_error(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text('{"unexpected": true}\n', encoding="utf-8")
    with pytest.raises(CorruptRecordError, match="does not match RunRecord"):
        read_jsonl(path, RunRecord, tolerate_partial_tail=True)


# --------------------------------------------------------------------------- #
# Atomic writes
# --------------------------------------------------------------------------- #


def test_atomic_write_leaves_no_temporary_files(tmp_path):
    path = tmp_path / "checkpoint.json"
    write_json_atomic(path, Checkpoint(experiment_id="exp-1", iteration=3))

    assert read_json(path)["iteration"] == 3
    assert [entry.name for entry in tmp_path.iterdir()] == ["checkpoint.json"]


def test_atomic_write_replaces_the_previous_content_entirely(tmp_path):
    path = tmp_path / "state.json"
    write_json_atomic(path, {"a": 1, "long_key": "x" * 500})
    write_json_atomic(path, {"a": 2})
    assert read_json(path) == {"a": 2}


def test_a_failed_atomic_write_keeps_the_old_file_and_cleans_up(tmp_path, monkeypatch):
    """The checkpoint on disk must survive a failed attempt to replace it."""
    path = tmp_path / "checkpoint.json"
    write_json_atomic(path, {"iteration": 1})

    monkeypatch.setattr(
        jsonl_module.os, "replace", lambda *args: (_ for _ in ()).throw(PermissionError("locked"))
    )
    with pytest.raises(FileLockedError, match="OneDrive"):
        write_json_atomic(path, {"iteration": 2})

    assert read_json(path) == {"iteration": 1}
    assert [entry.name for entry in tmp_path.iterdir()] == ["checkpoint.json"]


def test_a_transiently_locked_file_is_retried(tmp_path, monkeypatch):
    """OneDrive holds a handle for a moment; that must not end the experiment."""
    real_replace = os.replace
    attempts = {"count": 0}

    def flaky_replace(source, target):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise PermissionError("locked by a sync client")
        real_replace(source, target)

    monkeypatch.setattr(jsonl_module.os, "replace", flaky_replace)
    path = tmp_path / "checkpoint.json"
    write_json_atomic(path, {"iteration": 9})

    assert attempts["count"] == 3
    assert read_json(path) == {"iteration": 9}


def test_a_locked_append_target_is_retried(tmp_path, monkeypatch, make_run):
    """Appends hit the same sync-client locks that replaces do."""
    path = tmp_path / "runs.jsonl"
    real_open = builtins.open
    attempts = {"count": 0}

    def flaky_open(file, *args, **kwargs):
        if str(file) == str(path):
            attempts["count"] += 1
            if attempts["count"] < 2:
                raise PermissionError("locked by a sync client")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", flaky_open)
    append_jsonl(path, make_run())
    monkeypatch.undo()

    assert attempts["count"] == 2
    assert len(read_jsonl(path, RunRecord)) == 1


def test_atomic_write_uses_lf_endings(tmp_path):
    path = tmp_path / "manifest.json"
    write_text_atomic(path, "line one\nline two\n")
    assert path.read_bytes() == b"line one\nline two\n"


def test_read_json_rejects_a_non_object(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(Exception, match="expected a JSON object"):
        read_json(path)


def test_read_json_missing_ok(tmp_path):
    assert read_json(tmp_path / "absent.json", missing_ok=True) is None
    with pytest.raises(FileNotFoundError):
        read_json(tmp_path / "absent.json")


# --------------------------------------------------------------------------- #
# Experiment identity
# --------------------------------------------------------------------------- #


def test_the_same_config_always_yields_the_same_id(make_experiment_config):
    first = compute_experiment_id(make_experiment_config())
    second = compute_experiment_id(make_experiment_config())
    assert first == second
    assert first.startswith("pilot-")


def test_changing_the_seed_changes_the_id(make_experiment_config):
    assert compute_experiment_id(make_experiment_config(seed=1)) != compute_experiment_id(
        make_experiment_config(seed=2)
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"subject": {"name": "other-subject"}},
        {"scientist": {"name": "other-scientist"}},
        {"benchmark": {"name": "bfcl", "version": "v4", "task_ids": ["simple_0"]}},
        {"runs_per_instance": 5},
        {"instances_per_family": 5},
        {"experiment_group": "main"},
    ],
    ids=["subject", "scientist", "benchmark-version", "runs", "instances", "group"],
)
def test_anything_that_changes_results_changes_the_id(make_experiment_config, overrides):
    baseline = compute_experiment_id(make_experiment_config())
    assert compute_experiment_id(make_experiment_config(**overrides)) != baseline


@pytest.mark.parametrize(
    "overrides",
    [{"description": "a note for humans"}, {"output_dir": "somewhere/else"}],
    ids=["description", "output-dir"],
)
def test_cosmetic_fields_do_not_change_the_id(make_experiment_config, overrides):
    """Renaming a run or moving its output must not orphan its directory."""
    baseline = compute_experiment_id(make_experiment_config())
    assert compute_experiment_id(make_experiment_config(**overrides)) == baseline


def test_each_strategy_gets_its_own_experiment(make_experiment_config):
    config = make_experiment_config()
    random_id = compute_experiment_id(config, strategy="random")
    novelty_id = compute_experiment_id(config, strategy="novelty")
    assert random_id != novelty_id
    assert "-random-" in random_id and "-novelty-" in novelty_id


def test_adding_a_strategy_does_not_orphan_the_others(make_experiment_config):
    """The id of an already-run strategy must not depend on its siblings."""
    two = make_experiment_config()
    three = make_experiment_config(
        strategies=[{"name": "random"}, {"name": "novelty"}, {"name": "acquisition"}]
    )
    assert compute_experiment_id(two, strategy="random") == compute_experiment_id(
        three, strategy="random"
    )


def test_selecting_an_unconfigured_strategy_is_refused(make_experiment_config):
    with pytest.raises(KeyError, match="not configured"):
        compute_experiment_id(make_experiment_config(), strategy="acquisition")


def test_the_id_is_not_time_based(make_experiment_config):
    identifier = compute_experiment_id(make_experiment_config())
    assert not any(part.isdigit() and len(part) == 8 for part in identifier.split("-"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("main run", "main-run"), ("BFCL/v3", "bfcl-v3"), ("  ", "unnamed"), ("é!", "unnamed")],
)
def test_slugify_produces_safe_fragments(raw, expected):
    assert slugify(raw) == expected


def test_digest_is_order_independent():
    assert stable_digest({"a": 1, "b": 2}) == stable_digest({"b": 2, "a": 1})


# --------------------------------------------------------------------------- #
# Repository lifecycle
# --------------------------------------------------------------------------- #


def test_open_creates_the_documented_layout(tmp_path, make_experiment_config):
    config = make_experiment_config()
    repository = ExperimentRepository.open(config, strategy="random", root=tmp_path)

    assert repository.directory.parent.name == "experiments"
    assert repository.experiment_exists()
    assert repository.config_path.exists()
    manifest = repository.load_manifest()
    assert manifest.experiment_id == repository.experiment_id
    assert manifest.autoprobe_version
    assert manifest.strategy == "random"
    assert repository.load_config() == config


def test_an_existing_experiment_is_not_overwritten(tmp_path, make_experiment_config):
    config = make_experiment_config()
    ExperimentRepository.open(config, root=tmp_path)
    with pytest.raises(ExperimentExistsError, match="resume=True"):
        ExperimentRepository.open(config, root=tmp_path)


def test_resume_reopens_the_same_directory_with_its_data(
    tmp_path, make_experiment_config, make_run, make_family
):
    config = make_experiment_config()
    first = ExperimentRepository.open(config, root=tmp_path)
    first.save_family(make_family(family_id="fam-1"))
    first.save_run(make_run(run_id="run-0", instance_id="inst-0"))
    first.save_run(make_run(run_id="run-1", instance_id="inst-1"))

    resumed = ExperimentRepository.open(config, root=tmp_path, resume=True)
    assert resumed.directory == first.directory
    assert resumed.family_ids() == {"fam-1"}
    assert resumed.completed_run_keys() == {("fam-1", "inst-0", 0), ("fam-1", "inst-1", 0)}
    assert resumed.run_count() == 2


def test_resume_refuses_a_directory_whose_manifest_disagrees(tmp_path, make_experiment_config):
    """The last line of defence: a hand-edited, corrupted or version-skewed manifest.

    A changed configuration normally lands in a different directory, since the id
    is the configuration's hash. This guard catches the case where the two have
    been decoupled by something other than the configuration itself.
    """
    config = make_experiment_config()
    repository = ExperimentRepository.open(config, root=tmp_path)

    tampered = repository.load_manifest().model_dump(mode="json")
    tampered["config_digest"] = "0" * 64
    write_json_atomic(repository.manifest_path, tampered)

    with pytest.raises(ExperimentMismatchError, match="would mix results"):
        ExperimentRepository.open(config, root=tmp_path, resume=True)


def test_a_changed_configuration_lands_in_its_own_directory(tmp_path, make_experiment_config):
    """Two configurations can never share a directory, so their results cannot merge."""
    first = ExperimentRepository.open(make_experiment_config(seed=1), root=tmp_path)
    second = ExperimentRepository.open(make_experiment_config(seed=2), root=tmp_path)
    assert first.directory != second.directory
    assert first.experiment_exists() and second.experiment_exists()


def test_force_sets_the_old_experiment_aside_instead_of_deleting_it(
    tmp_path, make_experiment_config, make_run
):
    config = make_experiment_config()
    first = ExperimentRepository.open(config, root=tmp_path)
    first.save_run(make_run())
    original_directory = first.directory

    second = ExperimentRepository.open(config, root=tmp_path, force=True)
    assert second.directory == original_directory
    assert second.run_count() == 0, "a forced experiment starts empty"

    set_aside = [
        entry
        for entry in original_directory.parent.iterdir()
        if entry.name.startswith(f"{original_directory.name}.replaced-")
    ]
    assert len(set_aside) == 1
    assert count_jsonl(set_aside[0] / "runs.jsonl") == 1, "the old runs are preserved"


def test_resume_and_force_together_are_refused(tmp_path, make_experiment_config):
    config = make_experiment_config()
    ExperimentRepository.open(config, root=tmp_path)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ExperimentRepository.open(config, root=tmp_path, resume=True, force=True)


def test_resume_of_a_never_started_experiment_just_creates_it(tmp_path, make_experiment_config):
    repository = ExperimentRepository.open(make_experiment_config(), root=tmp_path, resume=True)
    assert repository.experiment_exists()


def test_families_and_runs_survive_a_reopen(tmp_path, make_experiment_config, make_family):
    config = make_experiment_config()
    repository = ExperimentRepository.open(config, root=tmp_path)
    family = make_family(family_id="fam-1")
    repository.save_family(family)

    reopened = ExperimentRepository(repository.experiment_id, root=tmp_path)
    stored = reopened.load_families()
    assert stored == [family]
    assert isinstance(stored[0], TaskFamily)


def test_archive_and_budget_roundtrip(tmp_path, make_experiment_config):
    repository = ExperimentRepository.open(make_experiment_config(), root=tmp_path)
    assert repository.load_archive() is None
    assert repository.load_budget() is None

    state = ArchiveState(feasible_niche_ids=["a", "b"])
    repository.save_archive(state)
    repository.save_budget({"spent_usd": 0.42})

    assert repository.load_archive().feasible_niche_ids == ["a", "b"]
    assert repository.load_budget() == {"spent_usd": 0.42}


def test_validations_accept_any_model_until_phase_10(tmp_path, make_experiment_config, make_run):
    repository = ExperimentRepository.open(make_experiment_config(), root=tmp_path)
    repository.save_validation(make_run(run_id="stand-in"))
    assert len(repository.load_validations(RunRecord)) == 1


# --------------------------------------------------------------------------- #
# Checkpoints and RNG
# --------------------------------------------------------------------------- #


def test_checkpoint_roundtrip(tmp_path, make_experiment_config):
    repository = ExperimentRepository.open(make_experiment_config(), root=tmp_path)
    assert repository.load_checkpoint() is None

    checkpoint = Checkpoint(
        experiment_id=repository.experiment_id,
        strategy="random",
        iteration=4,
        accepted_families=2,
        spent_usd=1.25,
    )
    repository.save_checkpoint(checkpoint)
    restored = repository.load_checkpoint()
    assert restored == checkpoint


def test_a_restored_rng_continues_the_same_sequence():
    """Without this, "reproducible with seed N" holds only for uninterrupted runs."""
    rng = random.Random(1234)
    [rng.random() for _ in range(5)]
    expected = [rng.random() for _ in range(5)]

    rewound = random.Random(1234)
    [rewound.random() for _ in range(5)]
    state = encode_rng_state(rewound)

    resumed = restore_rng(json.loads(json.dumps(state)))
    assert [resumed.random() for _ in range(5)] == expected


def test_checkpoint_carries_the_rng_across_disk(tmp_path, make_experiment_config):
    """A resumed run must draw what the uninterrupted run would have drawn next."""
    repository = ExperimentRepository.open(make_experiment_config(), root=tmp_path)
    rng = random.Random(99)
    [rng.random() for _ in range(3)]

    repository.save_checkpoint(Checkpoint.start(repository.experiment_id, "random", rng))
    expected = [rng.random() for _ in range(4)]

    resumed = repository.load_checkpoint().rng()
    assert [resumed.random() for _ in range(4)] == expected


def test_a_checkpoint_without_rng_state_still_gives_a_usable_rng():
    assert isinstance(Checkpoint(experiment_id="exp-1").rng(), random.Random)


def test_malformed_rng_state_is_rejected():
    with pytest.raises(ValueError, match="malformed RNG state"):
        restore_rng({"version": 3})
