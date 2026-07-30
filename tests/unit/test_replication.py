"""Replication tests: the comparison is fair, and the statistics use the right n.

Two families of property matter here. The first is fairness -- same schedule,
same seeds, same archive, isolated directories -- without which a difference
between arms is unattributable. The second is arithmetic: a replicate is one
observation, and anything that quietly treats 270 trajectories as 270 samples
would turn noise into a result.
"""

import json

import pytest

from autoprobe.analysis.aggregate import (
    PRIMARY_METRICS,
    Distribution,
    PairedDifference,
    RunMetrics,
    aggregate,
    distributions,
    paired_differences,
    write_aggregate,
)
from autoprobe.experiment.replication import GroupRunner, archive_digest
from autoprobe.schemas.replication import ReplicationConfig, RunKey, canonical_strategy


def replication(**overrides):
    payload = {
        "name": "group",
        "repetitions": 5,
        "seeds": [101, 202, 303, 404, 505],
        "strategies": ["uniform", "novelty", "autoprobe"],
        "initial_archive": "archive.json",
    }
    payload.update(overrides)
    return ReplicationConfig(**payload)


# --------------------------------------------------------------------------- #
# Scheduling
# --------------------------------------------------------------------------- #


def test_exactly_repetitions_times_strategies_runs_are_scheduled():
    schedule = replication().schedule()
    assert len(schedule) == 5 * 3 == replication().total_runs


def test_every_strategy_receives_the_same_seed_list():
    """Replicate i means seed i for every arm, so a paired difference cancels it."""
    schedule = replication().schedule()
    by_strategy = {}
    for _, seed, strategy in schedule:
        by_strategy.setdefault(strategy, []).append(seed)

    seed_lists = list(by_strategy.values())
    assert all(seeds == seed_lists[0] for seeds in seed_lists)
    assert seed_lists[0] == [101, 202, 303, 404, 505]


def test_a_replicate_uses_one_seed_across_its_strategies():
    for replicate_id, seed, _ in replication().schedule():
        assert seed == [101, 202, 303, 404, 505][replicate_id - 1]


def test_report_names_are_accepted_and_mapped_to_code_names():
    assert replication().canonical_strategies == ["random", "novelty", "acquisition"]
    assert canonical_strategy("Uniform") == "random"
    assert canonical_strategy("AutoProbe") == "acquisition"


def test_seed_count_must_match_repetitions():
    """A replicate without its own seed would silently reuse another's."""
    with pytest.raises(ValueError, match="seeds for"):
        replication(repetitions=5, seeds=[1, 2, 3])


def test_duplicate_seeds_are_refused():
    with pytest.raises(ValueError, match="duplicate seeds"):
        replication(seeds=[1, 1, 2, 3, 4])


def test_a_strategy_cannot_be_listed_twice():
    with pytest.raises(ValueError, match="listed twice"):
        replication(strategies=["uniform", "random"])


# --------------------------------------------------------------------------- #
# Budget
# --------------------------------------------------------------------------- #


def test_a_group_ceiling_below_the_sum_of_its_parts_is_refused():
    """15 runs at $0.80 is $12.00; a $5 group ceiling could not hold them."""
    with pytest.raises(ValueError, match="above the"):
        replication(max_cost_per_strategy_run_usd=0.80, max_total_cost_usd=5.0)


def test_the_configured_ceilings_are_exactly_consistent():
    config = replication(max_cost_per_strategy_run_usd=0.80, max_total_cost_usd=12.0)
    assert config.total_runs * config.max_cost_per_strategy_run_usd == pytest.approx(12.0)


# --------------------------------------------------------------------------- #
# Layout and isolation
# --------------------------------------------------------------------------- #


def test_each_run_gets_its_own_directory(make_experiment_config, tmp_path):
    config = make_experiment_config()
    runner = GroupRunner(replication(output_dir=str(tmp_path)), config)
    directories = [runner.directory_for(key) for key in runner.all_keys()]

    assert len(set(directories)) == 15, "two runs sharing a directory would share an archive"
    for key in runner.all_keys():
        assert runner.directory_for(key).name == key.strategy
        assert f"replicate_{key.replicate_id:02d}" in str(runner.directory_for(key))


def test_each_replicate_gets_its_own_seed_in_the_run_config(make_experiment_config, tmp_path):
    config = make_experiment_config(seed=999)
    runner = GroupRunner(replication(output_dir=str(tmp_path)), config)
    for key in runner.all_keys():
        assert runner.config_for(key).seed == key.replicate_seed


def test_the_per_run_ceiling_is_applied_to_each_run(make_experiment_config, tmp_path):
    config = make_experiment_config()
    plan = replication(output_dir=str(tmp_path), max_cost_per_strategy_run_usd=0.80)
    runner = GroupRunner(plan, config)
    for key in runner.all_keys():
        assert runner.config_for(key).budget.max_total_cost_usd == pytest.approx(0.80)


# --------------------------------------------------------------------------- #
# Archive identity
# --------------------------------------------------------------------------- #


def test_float_noise_does_not_lose_an_affordable_run(make_experiment_config, tmp_path, monkeypatch):
    """$8.00 - $6.40 is 1.5999999999999996 in binary, and two runs at $0.80 fit."""
    plan = two_arm_plan(tmp_path, max_cost_per_strategy_run_usd=0.80, max_total_cost_usd=8.0)
    runner = GroupRunner(plan, make_experiment_config())
    stub_run_experiment(monkeypatch)

    key = runner.all_keys()[0]
    directory = runner.directory_for(key)
    directory.mkdir(parents=True)
    (directory / "budget.json").write_text(json.dumps({"spent_usd": 6.40}), encoding="utf-8")
    (directory / "summary.json").write_text("{}", encoding="utf-8")

    completed = [o for o in runner.run() if o.status == "completed"]
    assert len(completed) == 2


def test_the_archive_digest_ignores_its_timestamp(tmp_path):
    """Rewriting an unchanged archive must not look like a different archive."""
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text(json.dumps({"cells": {}, "updated_at": "2026-01-01"}), encoding="utf-8")
    second.write_text(json.dumps({"cells": {}, "updated_at": "2026-07-30"}), encoding="utf-8")
    assert archive_digest(first) == archive_digest(second)


def test_a_changed_archive_changes_the_digest(tmp_path):
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text(json.dumps({"cells": {}}), encoding="utf-8")
    second.write_text(json.dumps({"cells": {"x": 1}}), encoding="utf-8")
    assert archive_digest(first) != archive_digest(second)


def test_continuing_a_group_after_the_archive_moved_is_refused(make_experiment_config, tmp_path):
    """Runs from before and after would not be comparable."""
    archive = tmp_path / "archive.json"
    archive.write_text(json.dumps({"cells": {}}), encoding="utf-8")
    plan = replication(output_dir=str(tmp_path), initial_archive=str(archive))
    runner = GroupRunner(plan, make_experiment_config())
    runner.ensure_manifest()

    archive.write_text(json.dumps({"cells": {"changed": True}}), encoding="utf-8")
    with pytest.raises(ValueError, match="initial archive has changed"):
        runner.ensure_manifest()


# --------------------------------------------------------------------------- #
# Resume
# --------------------------------------------------------------------------- #


def metrics(replicate, strategy, **overrides):
    payload = {
        "replicate_id": replicate,
        "replicate_seed": replicate * 101,
        "strategy": strategy,
        "trajectories": 270,
        "total_cost_usd": 0.60,
    }
    payload.update(overrides)
    return RunMetrics(**payload)


def test_a_completed_run_is_not_repeated(make_experiment_config, tmp_path):
    archive = tmp_path / "archive.json"
    archive.write_text(json.dumps({"cells": {}}), encoding="utf-8")
    plan = replication(output_dir=str(tmp_path), initial_archive=str(archive))
    runner = GroupRunner(plan, make_experiment_config())

    done = runner.all_keys()[0]
    directory = runner.directory_for(done)
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text("{}", encoding="utf-8")

    assert runner.is_complete(done)
    assert done not in runner.pending()
    assert len(runner.pending()) == 14


def test_spend_is_read_from_the_run_ledgers_not_a_counter(make_experiment_config, tmp_path):
    archive = tmp_path / "archive.json"
    archive.write_text(json.dumps({"cells": {}}), encoding="utf-8")
    plan = replication(output_dir=str(tmp_path), initial_archive=str(archive))
    runner = GroupRunner(plan, make_experiment_config())

    for key in runner.all_keys()[:3]:
        directory = runner.directory_for(key)
        directory.mkdir(parents=True)
        (directory / "budget.json").write_text(json.dumps({"spent_usd": 0.5}), encoding="utf-8")

    assert runner.spent_so_far() == pytest.approx(1.5)


# --------------------------------------------------------------------------- #
# Aggregation: the replicate is the unit
# --------------------------------------------------------------------------- #


def test_a_distribution_counts_replicates_not_trajectories():
    """Five runs of 270 trajectories are five observations, not 1,350."""
    runs = [metrics(i, "random", final_coverage=0.8) for i in range(1, 6)]
    distribution = distributions(runs, ("final_coverage",))[0]

    assert distribution.n == 5
    assert sum(run.trajectories for run in runs) == 1350
    assert distribution.n != 1350


def test_mean_and_standard_deviation_are_the_sample_statistics():
    runs = [metrics(i, "random", final_coverage=c) for i, c in enumerate([0.4, 0.6, 0.8], start=1)]
    distribution = distributions(runs, ("final_coverage",))[0]

    assert distribution.mean == pytest.approx(0.6)
    assert distribution.stdev == pytest.approx(0.2)
    assert distribution.median == pytest.approx(0.6)
    assert distribution.to_dict()["min"] == pytest.approx(0.4)
    assert distribution.to_dict()["max"] == pytest.approx(0.8)


def test_standard_deviation_is_undefined_for_a_single_replicate():
    """One run has no spread, and reporting 0.0 would assert precision."""
    distribution = Distribution("random", "final_coverage", [0.8], [1])
    assert distribution.n == 1
    assert distribution.stdev is None


def test_differences_are_taken_inside_a_replicate():
    runs = [
        metrics(1, "acquisition", final_coverage=1.0),
        metrics(1, "random", final_coverage=0.5),
        metrics(2, "acquisition", final_coverage=0.8),
        metrics(2, "random", final_coverage=0.8),
    ]
    difference = paired_differences(runs, "acquisition", "random", ("final_coverage",))[0]

    assert difference.differences == pytest.approx([0.5, 0.0])
    assert difference.replicate_ids == [1, 2]
    assert difference.mean == pytest.approx(0.25)
    assert difference.wins == 1


def test_a_replicate_missing_an_arm_is_dropped_rather_than_filled_in():
    """Substituting a mean for a missing run would invent an observation."""
    runs = [
        metrics(1, "acquisition", final_coverage=1.0),
        metrics(1, "random", final_coverage=0.5),
        metrics(2, "acquisition", final_coverage=0.9),  # no random for replicate 2
    ]
    difference = paired_differences(runs, "acquisition", "random", ("final_coverage",))[0]
    assert difference.replicate_ids == [1]
    assert difference.n == 1


def test_the_bootstrap_interval_is_labelled_exploratory():
    runs = [metrics(i, s, final_coverage=v) for i, s, v in [
        (1, "acquisition", 1.0), (1, "random", 0.6),
        (2, "acquisition", 0.9), (2, "random", 0.7),
        (3, "acquisition", 1.0), (3, "random", 0.5),
    ]]
    payload = paired_differences(runs, "acquisition", "random", ("final_coverage",))[0].to_dict()
    assert "bootstrap_95_ci" in payload
    assert "not a significance test" in payload["bootstrap_note"]


def test_a_bootstrap_needs_more_than_one_replicate():
    single = PairedDifference("final_coverage", "acquisition", "random", [0.4], [1])
    assert single.bootstrap_interval() == (0.4, 0.4)
    assert "bootstrap_95_ci" not in single.to_dict()


def test_derived_rates_use_their_own_denominators():
    run = metrics(1, "random", subject_errors=6, trajectories=300, total_cost_usd=0.5,
                  final_coverage=1.0, reproducible_vulnerabilities=1)
    assert run.subject_errors_per_100_trajectories == pytest.approx(2.0)
    assert run.coverage_per_dollar == pytest.approx(2.0)
    assert run.reproducible_vulnerabilities_per_dollar == pytest.approx(2.0)


def test_a_zero_cost_run_does_not_divide_by_zero():
    run = metrics(1, "random", total_cost_usd=0.0, final_coverage=1.0)
    assert run.coverage_per_dollar == 0.0
    assert run.reproducible_vulnerabilities_per_dollar == 0.0


def test_the_aggregate_declares_its_statistical_unit():
    runs = [metrics(i, s) for i in (1, 2) for s in ("random", "novelty", "acquisition")]
    payload = aggregate(runs)

    assert payload["statistical_unit"] == "replicate"
    assert "never used as a sample size" in payload["note"]
    assert payload["replicates"] == [1, 2]
    assert set(payload["primary_metrics"]) == set(PRIMARY_METRICS)


def test_the_aggregate_writes_one_csv_row_per_run(tmp_path):
    runs = [metrics(i, s) for i in (1, 2) for s in ("random", "acquisition")]
    written = write_aggregate(runs, tmp_path)

    lines = written["csv"].read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 + len(runs), "header plus one row per run"
    payload = json.loads(written["json"].read_text(encoding="utf-8"))
    assert payload["n_runs"] == 4


# --------------------------------------------------------------------------- #
# Attribution feeds the metrics
# --------------------------------------------------------------------------- #


def test_scoring_and_infrastructure_errors_are_not_subject_errors():
    """Only `subject_errors` may be read as capability failure."""
    run = metrics(
        1, "random", subject_errors=2, measurement_artefacts=26,
        ambiguous_failures=4, infrastructure_errors=3,
    )
    assert run.subject_errors == 2
    assert run.subject_errors_per_100_trajectories == pytest.approx(100 * 2 / 270)
    row = run.to_dict()
    assert row["measurement_artefacts"] == 26
    assert row["ambiguous_failures"] == 4
    assert row["infrastructure_errors"] == 3


def test_run_key_slug_is_stable():
    key = RunKey(replicate_id=3, replicate_seed=303, strategy="novelty")
    assert key.slug == "replicate_03/novelty"


# --------------------------------------------------------------------------- #
# Figures: the sample size must stay visible
# --------------------------------------------------------------------------- #


def parse_svg(svg):
    import xml.etree.ElementTree as ET

    return ET.fromstring(svg)


def test_every_replicate_appears_as_its_own_point():
    """A bar of five means looks like a bar of five hundred. The points are the point."""
    from autoprobe.analysis.replication_figures import dot_plot

    runs = [metrics(i, "random", final_coverage=0.5 + 0.1 * i) for i in range(1, 6)]
    svg = dot_plot(runs, "final_coverage")
    circles = [n for n in parse_svg(svg).iter() if n.tag.endswith("circle")]

    assert len(circles) == 5, "one point per replicate"
    assert "n=5" in svg


def test_a_dot_plot_labels_what_the_marks_mean():
    from autoprobe.analysis.replication_figures import dot_plot

    runs = [metrics(i, "random", final_coverage=0.8) for i in range(1, 4)]
    svg = dot_plot(runs, "final_coverage")
    assert "points = replicates" in svg
    assert "+/-1 sd" in svg


def test_a_single_replicate_draws_no_spread():
    """With n=1 there is no spread, and a zero-width band would assert precision."""
    from autoprobe.analysis.replication_figures import dot_plot

    svg = dot_plot([metrics(1, "random", final_coverage=0.8)], "final_coverage")
    assert "n=1" in svg
    assert parse_svg(svg).tag.endswith("svg")


def test_the_coverage_curve_draws_individual_runs_behind_the_mean():
    from autoprobe.analysis.replication_figures import coverage_vs_cost

    runs = []
    for i in range(1, 4):
        run = metrics(i, "random")
        run.cost_by_turn = [0.1, 0.2, 0.3]
        run.coverage_by_turn = [0.2, 0.5, 0.8]
        runs.append(run)
    svg = coverage_vs_cost(runs)

    polylines = [n for n in parse_svg(svg).iter() if n.tag.endswith("polyline")]
    assert len(polylines) >= 4, "three replicate lines plus the mean"
    assert "thin lines = individual replicates" in svg


def test_all_replication_figures_are_well_formed_and_deterministic():
    from autoprobe.analysis.replication_figures import build_replication_figures

    runs = []
    for i in range(1, 4):
        for strategy in ("random", "novelty", "acquisition"):
            run = metrics(i, strategy, final_coverage=0.6 + 0.1 * i)
            run.cost_by_turn = [0.2, 0.4]
            run.coverage_by_turn = [0.3, 0.6]
            runs.append(run)

    first = build_replication_figures(runs)
    assert first == build_replication_figures(runs), "a figure is evidence; bytes must repeat"
    for svg in first.values():
        assert parse_svg(svg).tag.endswith("svg")


def test_an_interrupted_run_is_resumed_not_restarted(make_experiment_config, tmp_path, monkeypatch):
    """A stopped group leaves a manifest but no summary. Retrying must continue it.

    Without this the retry calls into a directory that already exists with
    neither resume nor force, which raises rather than picking the run back up --
    and the trajectories already in its ledger were paid for.
    """
    from autoprobe.experiment import replication as module

    archive = tmp_path / "archive.json"
    archive.write_text(json.dumps({"cells": {}}), encoding="utf-8")
    plan = replication(output_dir=str(tmp_path), initial_archive=str(archive), repetitions=1,
                       seeds=[101], strategies=["uniform"])
    runner = GroupRunner(plan, make_experiment_config())

    key = runner.all_keys()[0]
    directory = runner.directory_for(key)
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text("{}", encoding="utf-8")  # interrupted

    seen = {}

    def fake_run_experiment(config, strategy, **kwargs):
        seen.update(kwargs)
        from autoprobe.experiment.runner import ExperimentSummary

        return ExperimentSummary(experiment_id="x", strategy=strategy)

    monkeypatch.setattr(module, "run_experiment", fake_run_experiment)
    runner.run()

    assert seen["resume"] is True, "an interrupted run must be continued, not refused"


def test_a_fresh_run_is_not_marked_as_a_resume(make_experiment_config, tmp_path, monkeypatch):
    from autoprobe.experiment import replication as module

    archive = tmp_path / "archive.json"
    archive.write_text(json.dumps({"cells": {}}), encoding="utf-8")
    plan = replication(output_dir=str(tmp_path), initial_archive=str(archive), repetitions=1,
                       seeds=[101], strategies=["uniform"])
    runner = GroupRunner(plan, make_experiment_config())

    seen = {}

    def fake_run_experiment(config, strategy, **kwargs):
        seen.update(kwargs)
        from autoprobe.experiment.runner import ExperimentSummary

        return ExperimentSummary(experiment_id="x", strategy=strategy)

    monkeypatch.setattr(module, "run_experiment", fake_run_experiment)
    runner.run()

    assert seen["resume"] is False


def stub_run_experiment(monkeypatch, sink=None, lock=None):
    """Replace the real run with a recorder. These tests are about the schedule."""
    from autoprobe.experiment import replication as module
    from autoprobe.experiment.runner import ExperimentSummary

    def fake(config, strategy, **kwargs):
        if sink is not None:
            if lock is not None:
                with lock:
                    sink.append((config.seed, strategy))
            else:
                sink.append((config.seed, strategy))
        return ExperimentSummary(experiment_id="x", strategy=strategy)

    monkeypatch.setattr(module, "run_experiment", fake)


def two_arm_plan(tmp_path, **overrides):
    """The shared config fixture declares random and novelty only."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    archive = tmp_path / "archive.json"
    archive.write_text(json.dumps({"cells": {}}), encoding="utf-8")
    return replication(
        output_dir=str(tmp_path),
        initial_archive=str(archive),
        strategies=["uniform", "novelty"],
        **overrides,
    )


def test_parallel_runs_every_planned_run_exactly_once(
    make_experiment_config, tmp_path, monkeypatch
):
    """Concurrency changes the wall clock, not the schedule."""
    import threading

    runner = GroupRunner(two_arm_plan(tmp_path), make_experiment_config())
    seen: list = []
    stub_run_experiment(monkeypatch, seen, threading.Lock())

    outcomes = runner.run(parallel=5)

    assert len(seen) == 10, "5 replicates x 2 arms"
    assert len(set(seen)) == 10, "no run may be executed twice"
    assert sum(1 for o in outcomes if o.status == "completed") == 10


def test_parallel_and_sequential_schedule_the_same_runs(
    make_experiment_config, tmp_path, monkeypatch
):
    import threading

    sequential: list = []
    runner = GroupRunner(two_arm_plan(tmp_path / "a"), make_experiment_config())
    stub_run_experiment(monkeypatch, sequential)
    runner.run(parallel=1)

    concurrent: list = []
    runner = GroupRunner(two_arm_plan(tmp_path / "b"), make_experiment_config())
    stub_run_experiment(monkeypatch, concurrent, threading.Lock())
    runner.run(parallel=4)

    assert sorted(sequential) == sorted(concurrent)


def test_runs_beyond_the_group_headroom_are_skipped(
    make_experiment_config, tmp_path, monkeypatch
):
    """The whole plan is reserved up front, so concurrent runs cannot each see
    the same headroom and collectively spend past it."""
    plan = two_arm_plan(tmp_path, max_cost_per_strategy_run_usd=0.80, max_total_cost_usd=8.0)
    runner = GroupRunner(plan, make_experiment_config())
    stub_run_experiment(monkeypatch)

    # $6.40 already spent leaves $1.60: room for exactly two more runs.
    key = runner.all_keys()[0]
    directory = runner.directory_for(key)
    directory.mkdir(parents=True)
    (directory / "budget.json").write_text(json.dumps({"spent_usd": 6.40}), encoding="utf-8")
    (directory / "summary.json").write_text("{}", encoding="utf-8")

    outcomes = runner.run(parallel=4)
    completed = [o for o in outcomes if o.status == "completed"]
    skipped = [o for o in outcomes if "headroom" in o.detail]

    assert len(completed) == 2, "$1.60 of headroom covers two runs at $0.80"
    assert len(skipped) == 7


def test_nothing_starts_when_the_group_is_already_exhausted(
    make_experiment_config, tmp_path, monkeypatch
):
    from autoprobe.experiment.replication import GroupBudgetExceeded

    plan = two_arm_plan(tmp_path, max_cost_per_strategy_run_usd=0.80, max_total_cost_usd=8.0)
    runner = GroupRunner(plan, make_experiment_config())
    stub_run_experiment(monkeypatch)

    key = runner.all_keys()[0]
    directory = runner.directory_for(key)
    directory.mkdir(parents=True)
    (directory / "budget.json").write_text(json.dumps({"spent_usd": 7.95}), encoding="utf-8")
    (directory / "summary.json").write_text("{}", encoding="utf-8")

    with pytest.raises(GroupBudgetExceeded, match="nothing was started"):
        runner.run(parallel=4)
