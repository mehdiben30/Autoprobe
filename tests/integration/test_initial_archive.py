"""The migration's acceptance scenario, end to end and offline.

12 BFCL tasks -> 12 raw instances in the Seed Bank -> ~4 candidate families of 3
-> validation -> archive still empty -> 3 runs per instance -> family summaries
-> only valid, evaluated families inserted -> uncovered niches still empty
-> the same initial archive handed to all three strategies.
"""

import socket

import pytest

from autoprobe.archive import QDArchive, SeedBank, build_initial_families
from autoprobe.evaluation import ModelResponse, ReplayModelClient
from autoprobe.experiment.calibration import calibrate_families
from autoprobe.experiment.initialize import (
    archive_hash,
    fork_initial_archive,
    initialize_archive_from_calibration,
)
from autoprobe.schemas import BenchmarkConfig, NicheCatalog, ToolCall
from autoprobe.storage.jsonl import append_jsonl
from autoprobe.validation import apply_verdict, validate_family

pytest.importorskip("bfcl_eval", reason="bfcl-eval extra not installed")

from autoprobe.adapters.bfcl import BfclAdapter, BfclDataset, load_raw_instances


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the offline pipeline must not open a network connection")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


@pytest.fixture(scope="module")
def config():
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "configs" / "bfcl_seeds.yaml"
    return BenchmarkConfig.from_yaml(path, key="bfcl")


@pytest.fixture(scope="module")
def niches():
    from pathlib import Path

    return NicheCatalog.from_yaml(Path(__file__).resolve().parents[2] / "configs" / "niches.yaml")


def gold_client(families):
    """A subject that answers every instance correctly, replayed offline."""
    responses = {}
    for family in families:
        for index, instance in enumerate(family.instances):
            calls = []
            for position, expected in enumerate(instance.oracle.expected_tool_calls):
                arguments = {}
                for key, value in expected.arguments.items():
                    if isinstance(value, list):
                        if value and value[0] != "":
                            arguments[key] = value[0]
                    else:
                        arguments[key] = value
                calls.append(
                    ToolCall(
                        call_id=f"c{index}-{position}", name=expected.name, arguments=arguments
                    )
                )
            responses[instance.instance_id] = [
                ModelResponse(tool_calls=calls, content=None if calls else "I cannot do that.")
            ] * 3
    return ReplayModelClient(responses, model_name="replay-subject")


def test_the_full_migration_scenario(tmp_path, config, niches):
    adapter = BfclAdapter(config)
    dataset = BfclDataset(adapter.dataset.data_dir)

    # 12 BFCL tasks -> 12 raw instances
    instances = load_raw_instances(dataset, config)
    assert len(instances) == 12
    assert all(instance.is_raw for instance in instances)

    seeds = tmp_path / "seeds" / "bfcl"
    bank = SeedBank.create(
        seeds, instances, benchmark="bfcl", source_version=config.version, licence=config.licence
    )
    assert len(bank.load_instances()) == 12
    assert len(bank.unassigned_instances()) == 12
    ledger_before = bank.raw_instances_path.read_bytes()

    # ~4 candidate families of 3 instances
    result = build_initial_families(
        bank.load_instances(), benchmark="bfcl", source_version=config.version, niches=niches
    )
    assert len(result.families) == 4
    assert all(len(family.instances) == 3 for family in result.families)
    assert all(family.provenance.generation == 0 for family in result.families)

    # validation
    validated = []
    for family in result.families:
        report = validate_family(family, adapter, niches)
        assert report.accepted, report.rejection_reasons
        judged = apply_verdict(family, report)
        validated.append(judged)
        append_jsonl(seeds / "validated_initial_families.jsonl", judged)
        append_jsonl(seeds / "initial_family_candidates.jsonl", family)
        bank.mark_usage_in_separate_index(judged.instance_ids, family_id=judged.family_id)

    # the Seed Bank ledger never changed
    assert bank.raw_instances_path.read_bytes() == ledger_before
    assert bank.unassigned_instances() == []

    # the archive is still empty
    empty = QDArchive(niches)
    assert empty.coverage() == 0.0
    assert empty.total_families() == 0

    # 3 runs per instance
    summaries, runs = calibrate_families(
        validated,
        adapter,
        gold_client(validated),
        niches,
        calibration_id="calib-test",
        runs_per_instance=3,
        root=tmp_path,
    )
    assert len(runs) == 36  # 4 families x 3 instances x 3 runs
    assert len(summaries) == 4
    assert all(summary.evaluation_status == "complete" for summary in summaries)
    assert all(summary.pass_rate == 1.0 for summary in summaries), [
        (s.family_id, s.pass_rate) for s in summaries
    ]
    assert sum(run.estimated_cost_usd for run in runs) == 0.0

    # only valid, evaluated families are inserted
    report = initialize_archive_from_calibration(
        calibration_id="calib-test",
        seeds_dir=seeds,
        niches_file=__import__("pathlib").Path(__file__).resolve().parents[2]
        / "configs"
        / "niches.yaml",
        output_dir=tmp_path / "archives",
        root=tmp_path,
    )
    manifest = report["manifest"]
    assert manifest["raw_instances"] == 12
    assert manifest["validated_families"] == 4
    assert manifest["inserted_families"] == 4
    assert manifest["refused_families"] == []

    # The seeds fill four of the six feasible niches. The other two exist because
    # a grid the seeds saturate on arrival would pin coverage at 1.0 and make it
    # useless for comparing exploration strategies; they are reachable by
    # generation and scorable by BFCL's checker, so they are genuinely empty
    # rather than decorative. See configs/niches.yaml.
    assert manifest["coverage"] == pytest.approx(4 / 6)
    assert set(manifest["occupied_niches"]) == {
        "grounding_single_tool",
        "selection_grounding",
        "grounding_parallel",
        "abstention_no_tool",
    }
    assert set(manifest["empty_niches"]) == {
        "selection_grounding_many_distractors",
        "grounding_parallel_wide",
    }
    assert manifest["calibration_cost_usd"] == 0.0

    # the same initial archive goes to all three strategies
    hashes = fork_initial_archive(
        tmp_path / "archives" / "initial_archive.json",
        ["random", "novelty", "acquisition"],
        tmp_path / "runs",
    )
    assert len(set(hashes.values())) == 1
    assert set(hashes) == {"random", "novelty", "acquisition"}


def test_an_unevaluated_family_is_refused_by_initialization(tmp_path, config, niches):
    """A family that was validated but never calibrated must not occupy a niche."""
    adapter = BfclAdapter(config)
    instances = load_raw_instances(BfclDataset(adapter.dataset.data_dir), config)
    seeds = tmp_path / "seeds" / "bfcl"
    SeedBank.create(seeds, instances, benchmark="bfcl", source_version=config.version)

    result = build_initial_families(
        instances, benchmark="bfcl", source_version=config.version, niches=niches
    )
    for family in result.families:
        append_jsonl(
            seeds / "validated_initial_families.jsonl",
            apply_verdict(family, validate_family(family, adapter, niches)),
        )

    # Calibrate only the first family; the other three stay unevaluated.
    calibrate_families(
        result.families[:1],
        adapter,
        gold_client(result.families[:1]),
        niches,
        calibration_id="partial",
        runs_per_instance=3,
        root=tmp_path,
    )

    report = initialize_archive_from_calibration(
        calibration_id="partial",
        seeds_dir=seeds,
        niches_file=__import__("pathlib").Path(__file__).resolve().parents[2]
        / "configs"
        / "niches.yaml",
        output_dir=tmp_path / "archives",
        root=tmp_path,
    )
    manifest = report["manifest"]
    assert manifest["inserted_families"] == 1
    assert len(manifest["refused_families"]) == 3
    assert all("not evaluated" in r["reason"] for r in manifest["refused_families"])


def test_the_archive_hash_ignores_write_timestamps(tmp_path, config, niches):
    """Three copies must hash identically, so the hash cannot include write time."""
    from autoprobe.schemas import ArchiveState
    from autoprobe.storage.jsonl import read_json, write_json_atomic

    state = ArchiveState(feasible_niche_ids=niches.feasible_niche_ids)
    first = archive_hash(state)
    path = tmp_path / "a.json"
    write_json_atomic(path, state)
    reloaded = ArchiveState.model_validate(read_json(path))
    assert archive_hash(reloaded) == first
