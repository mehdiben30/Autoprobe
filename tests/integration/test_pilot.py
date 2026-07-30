"""Phase 13 gate: the whole pilot, three strategies, offline, provably free."""

import socket
from pathlib import Path

import pytest

from autoprobe.analysis.report import collect, compare, validity_rate, write_report
from autoprobe.experiment.pilot import run_experiment
from autoprobe.schemas import ExperimentConfig, NicheCatalog, RunRecord, TaskFamily
from autoprobe.storage import ExperimentRepository, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "configs" / "pilot.yaml"
NICHES = NicheCatalog.from_yaml(ROOT / "configs" / "niches.yaml")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the offline pilot must not open a network connection")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


@pytest.fixture
def config(tmp_path):
    """The shipped pilot config, writing into a temp directory."""
    loaded = ExperimentConfig.from_yaml(PILOT)
    return loaded.model_copy(
        update={"output_dir": str(tmp_path), "niches_file": str(ROOT / "configs" / "niches.yaml")}
    )


@pytest.fixture
def pilot(config):
    """Run all three strategies once and hand back their summaries."""
    return {name: run_experiment(config, name, force=True) for name in config.strategy_names}


# --------------------------------------------------------------------------- #
# The shipped configuration
# --------------------------------------------------------------------------- #


def test_the_pilot_config_cannot_spend_anything():
    """Not merely configured to be free -- structurally incapable of spending."""
    loaded = ExperimentConfig.from_yaml(PILOT)
    assert loaded.live is False
    assert loaded.budget.max_total_cost_usd == 0.0
    assert loaded.scientist.provider == "mock"
    assert loaded.subject.provider == "mock"
    assert not loaded.scientist.requires_network
    assert not loaded.subject.requires_network


def test_the_pilot_config_matches_the_plan():
    loaded = ExperimentConfig.from_yaml(PILOT)
    assert loaded.strategy_names == ["random", "novelty", "acquisition"]
    assert loaded.target_accepted_families == 3
    assert loaded.instances_per_family == 3
    assert loaded.runs_per_instance == 1


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #


def test_all_three_strategies_run(pilot):
    assert set(pilot) == {"random", "novelty", "acquisition"}
    for summary in pilot.values():
        assert summary.halt_reason, "a run must always say why it stopped"
        assert summary.iterations > 0


def test_every_budget_stays_at_zero(pilot, tmp_path):
    """The ledger ran; it did not spend. That is stronger than not running it."""
    for summary in pilot.values():
        assert summary.total_cost_usd == 0.0

    for summary in pilot.values():
        repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
        budget = repository.load_budget()
        assert budget is not None, "the ledger must have been exercised, not skipped"
        assert budget["spent_usd"] == 0.0

        for run in repository.load_runs():
            assert run.estimated_cost_usd == 0.0


def test_each_strategy_gets_its_own_archive(pilot, tmp_path):
    identifiers = {summary.experiment_id for summary in pilot.values()}
    assert len(identifiers) == 3, "one experiment directory per strategy"
    for summary in pilot.values():
        repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
        assert repository.load_archive() is not None


def test_the_strategies_produce_different_families(pilot, tmp_path):
    """If all three built the same archive, the comparison would be empty."""
    per_strategy = {}
    for name, summary in pilot.items():
        repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
        per_strategy[name] = {family.family_id for family in repository.load_families()}

    assert any(per_strategy[a] != per_strategy[b] for a in per_strategy for b in per_strategy)
    assert any(per_strategy.values()), "at least one strategy accepted something"


def test_coverage_moves_off_zero(pilot):
    assert any(summary.coverage > 0 for summary in pilot.values())
    for summary in pilot.values():
        assert 0.0 <= summary.coverage <= 1.0


def test_families_are_generated_not_seeded(pilot, tmp_path):
    for summary in pilot.values():
        repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
        for family in repository.load_families():
            assert family.provenance.source == "generated"
            assert family.provenance.generation >= 1
            assert family.provenance.generator_model == "mock-scientist"
            assert family.validation_status == "accepted"


def test_every_archived_family_was_actually_evaluated(pilot, tmp_path):
    """A niche may only be occupied by something that was measured."""
    for summary in pilot.values():
        repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
        state = repository.load_archive()
        run_families = {run.family_id for run in repository.load_runs()}
        for cell in state.cells.values():
            for entry in cell.entries:
                assert entry.evaluation is not None
                assert entry.evaluation.evaluation_status == "complete"
                assert entry.family_id in run_families


def test_rejections_are_recorded(pilot, tmp_path):
    """Validity rate is unmeasurable if a rejection leaves no trace."""
    rejected = [s for s in pilot.values() if s.rejected_families > 0]
    assert rejected, "the pilot should exercise the rejection path at least once"
    for summary in rejected:
        repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
        assert repository.validations_path.exists()


def test_no_run_is_duplicated(pilot, tmp_path):
    for summary in pilot.values():
        repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
        keys = [
            (run.family_id, run.instance_id, run.repetition)
            for run in read_jsonl(repository.runs_path, RunRecord)
        ]
        assert len(keys) == len(set(keys))


def test_the_pilot_is_reproducible(config):
    """Same config, same seed, same archive."""
    first = run_experiment(config, "acquisition", force=True)
    second = run_experiment(config, "acquisition", force=True)
    assert first.accepted_families == second.accepted_families
    assert first.coverage == second.coverage
    assert first.occupied_niches == second.occupied_niches


# --------------------------------------------------------------------------- #
# Resume
# --------------------------------------------------------------------------- #


def test_an_interrupted_pilot_resumes(config, tmp_path):
    partial = run_experiment(config, "random", force=True, max_iterations=1)
    repository = ExperimentRepository(partial.experiment_id, root=tmp_path)
    runs_before = repository.run_count()

    resumed = run_experiment(config, "random", resume=True)
    assert resumed.iterations > partial.iterations
    assert repository.run_count() >= runs_before
    keys = [(run.family_id, run.instance_id, run.repetition) for run in repository.load_runs()]
    assert len(keys) == len(set(keys)), "resuming must not repeat a run"


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


def test_a_report_is_written_for_each_strategy(pilot, tmp_path):
    for summary in pilot.values():
        repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
        written = write_report(repository, NICHES, tmp_path / "reports")
        assert written["markdown"].exists()
        assert written["summary"].exists()

        text = written["markdown"].read_text(encoding="utf-8")
        assert "## Coverage" in text
        assert "## Validity" in text
        assert "$0.0000" in text


def test_the_report_states_that_the_scientist_was_synthetic(pilot, tmp_path):
    """A pilot that looked like a finding would be worse than no pilot."""
    summary = next(iter(pilot.values()))
    repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
    written = write_report(repository, NICHES, tmp_path / "reports")
    text = written["markdown"].read_text(encoding="utf-8")
    assert "synthetic offline generator" in text
    assert "templates, not discoveries" in text
    assert "No leaderboard score" in text


def test_the_report_shows_both_pass_rate_conventions(pilot, tmp_path):
    summary = next(s for s in pilot.values() if s.accepted_families > 0)
    repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
    collected = collect(repository, NICHES)
    for data in collected["niches"].values():
        assert "niche_pass_rate" in data
        assert "pooled_run_pass_rate" in data


def test_the_comparison_table_covers_every_strategy(pilot, tmp_path):
    collected = [
        collect(ExperimentRepository(s.experiment_id, root=tmp_path), NICHES)
        for s in pilot.values()
    ]
    text = compare(collected)
    for name in ("random", "novelty", "acquisition"):
        assert f"`{name}`" in text
    assert "Only" in text and "selection differ" in text


def test_validity_rate_is_accepted_over_proposed(pilot, tmp_path):
    summary = next(iter(pilot.values()))
    collected = collect(ExperimentRepository(summary.experiment_id, root=tmp_path), NICHES)
    proposed = collected["families_accepted"] + collected["families_rejected"]
    if proposed:
        assert validity_rate(collected) == collected["families_accepted"] / proposed


def test_a_report_over_an_empty_experiment_does_not_crash(config, tmp_path):
    repository = ExperimentRepository.open(config, strategy="random", root=tmp_path, force=True)
    written = write_report(repository, NICHES, tmp_path / "reports")
    assert "coverage: **0.00**" in written["markdown"].read_text(encoding="utf-8")


def test_generated_families_load_back_from_disk(pilot, tmp_path):
    summary = next(s for s in pilot.values() if s.accepted_families > 0)
    repository = ExperimentRepository(summary.experiment_id, root=tmp_path)
    families = read_jsonl(repository.families_path, TaskFamily)
    assert families
    assert all(len(family.instances) == 3 for family in families)
