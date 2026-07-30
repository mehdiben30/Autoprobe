"""Phase 1 tests: the schemas encode the invariants, not just the field names."""

import pytest
import yaml
from pydantic import ValidationError

from autoprobe.schemas import (
    INFRASTRUCTURE_ERROR,
    MAX_FAMILIES_PER_CELL,
    ArchiveCell,
    ArchiveEntry,
    ArchiveState,
    BenchmarkConfig,
    BudgetConfig,
    ExperimentConfig,
    FamilyAnalysis,
    Message,
    ModelConfig,
    NicheCatalog,
    NicheSpec,
    OracleSpec,
    PricingTable,
    Provenance,
    RunRecord,
    StrategyConfig,
    StructuralFeatures,
    TaskFamily,
    TaskInstance,
    extract_tool_name,
)

# --------------------------------------------------------------------------- #
# TaskFamily: the invariants the plan names explicitly
# --------------------------------------------------------------------------- #


def test_valid_family_is_accepted(make_family):
    family = make_family()
    assert len(family.instances) == 3
    assert family.validation_status == "pending"
    assert family.active_descriptors == frozenset({"tool_selection"})
    assert family.instance_ids == ["inst-0", "inst-1", "inst-2"]


def test_family_with_two_instances_is_rejected(make_family):
    with pytest.raises(ValidationError, match="at least 3 instances"):
        make_family(n_instances=2)


def test_family_with_mixed_family_ids_is_rejected(make_family, make_instance):
    instances = [
        make_instance(instance_id="inst-0", family_id="fam-1"),
        make_instance(instance_id="inst-1", family_id="fam-1"),
        make_instance(instance_id="inst-2", family_id="OTHER"),
    ]
    with pytest.raises(ValidationError, match="belongs to family"):
        make_family(family_id="fam-1", instances=instances)


def test_family_with_duplicate_instance_ids_is_rejected(make_family, make_instance):
    instances = [make_instance(instance_id="dup") for _ in range(3)]
    with pytest.raises(ValidationError, match="duplicate instance_id"):
        make_family(instances=instances)


@pytest.mark.parametrize(
    "descriptors",
    [{}, {"tool_selection": False}, {"tool_selection": False, "state_tracking": False}],
    ids=["empty", "single-false", "all-false"],
)
def test_family_without_an_active_descriptor_is_rejected(make_family, descriptors):
    with pytest.raises(ValidationError, match="at least one semantic descriptor"):
        make_family(semantic_descriptors=descriptors)


def test_family_cannot_straddle_two_adapters(make_family, make_instance):
    """A family mixing benchmarks would mix environments and scorers."""
    instances = [
        make_instance(instance_id="inst-0"),
        make_instance(instance_id="inst-1"),
        make_instance(instance_id="inst-2", metadata={"adapter_name": "toolsandbox"}),
    ]
    with pytest.raises(ValidationError, match="declares adapter"):
        make_family(adapter_name="bfcl", instances=instances)


def test_family_json_roundtrip_is_lossless(make_family):
    family = make_family()
    restored = TaskFamily.model_validate_json(family.model_dump_json())
    assert restored == family


def test_unknown_field_is_rejected(make_family):
    """A hallucinated field from the scientist must be loud, not silently dropped."""
    payload = make_family().model_dump()
    payload["difficulty_level"] = "hard"
    with pytest.raises(ValidationError, match="difficulty_level"):
        TaskFamily.model_validate(payload)


def test_assignment_is_validated(make_family):
    family = make_family()
    family.validation_status = "accepted"
    assert family.validation_status == "accepted"
    with pytest.raises(ValidationError):
        family.validation_status = "maybe"


# --------------------------------------------------------------------------- #
# TaskInstance
# --------------------------------------------------------------------------- #


def test_instance_requires_at_least_one_tool(make_instance):
    with pytest.raises(ValidationError):
        make_instance(tool_schemas=[])


def test_instance_rejects_duplicate_tool_names(make_instance, tool_schema):
    with pytest.raises(ValidationError, match="duplicate tool name"):
        make_instance(tool_schemas=[tool_schema("alpha"), tool_schema("alpha")])


def test_instance_rejects_nameless_tool(make_instance):
    with pytest.raises(ValidationError, match="no resolvable tool name"):
        make_instance(tool_schemas=[{"description": "no name here"}])


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"name": "flat"}, "flat"),
        ({"type": "function", "function": {"name": "nested"}}, "nested"),
        ({"description": "none"}, None),
        ({"name": ""}, None),
    ],
)
def test_extract_tool_name_handles_both_conventions(schema, expected):
    assert extract_tool_name(schema) == expected


def test_instance_tool_names(make_instance):
    assert make_instance().tool_names == ["alpha", "beta"]


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #


def test_default_lists_are_not_shared_between_instances():
    """Field(default_factory=list): mutating one object must not affect the next."""
    first = Provenance(source="bfcl", source_version="v3")
    second = Provenance(source="bfcl", source_version="v3")
    first.source_task_ids.append("simple_0")
    assert second.source_task_ids == []


def test_generated_family_must_record_its_generator():
    with pytest.raises(ValidationError, match="generator_model"):
        Provenance(source="generated", source_version="v1", generation=1)


def test_generated_family_cannot_be_generation_zero():
    with pytest.raises(ValidationError, match="generation >= 1"):
        Provenance(source="generated", source_version="v1", generator_model="mock")


def test_seed_family_must_be_generation_zero():
    with pytest.raises(ValidationError, match="must have generation 0"):
        Provenance(source="bfcl", source_version="v3", generation=2)


def test_generated_provenance_keeps_its_lineage():
    provenance = Provenance(
        source="generated",
        source_version="v1",
        source_task_ids=["simple_3"],
        parent_family_ids=["fam-seed"],
        generation=1,
        generator_model="mock-scientist",
        strategy="acquisition",
    )
    assert provenance.parent_family_ids == ["fam-seed"]
    assert provenance.source_task_ids == ["simple_3"]


# --------------------------------------------------------------------------- #
# StructuralFeatures
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "field",
    [
        "required_calls",
        "available_tools",
        "irrelevant_tools",
        "dependency_depth",
        "parallel_width",
        "turn_count",
        "state_mutations",
        "policy_constraint_count",
        "missing_required_fields",
    ],
)
def test_negative_structural_values_are_rejected(make_structural_features, field):
    with pytest.raises(ValidationError):
        make_structural_features(**{field: -1})


def test_irrelevant_tools_cannot_exceed_available_tools(make_structural_features):
    with pytest.raises(ValidationError, match="cannot exceed"):
        make_structural_features(available_tools=2, irrelevant_tools=3)


def test_structural_features_are_required_not_defaulted():
    """A silently-zero descriptor would file a task under the wrong niche."""
    with pytest.raises(ValidationError):
        StructuralFeatures(required_calls=1)


# --------------------------------------------------------------------------- #
# OracleSpec
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "payload",
    [
        {"oracle_type": "expected_tool_calls", "scorer_name": "s"},
        {"oracle_type": "expected_final_state", "scorer_name": "s"},
        {"oracle_type": "milestones", "scorer_name": "s"},
        {"oracle_type": "request_clarification", "scorer_name": "s"},
    ],
    ids=["tool-calls", "final-state", "milestones", "clarification"],
)
def test_oracle_without_a_payload_is_rejected(payload):
    """An oracle that checks nothing would accept every trajectory."""
    with pytest.raises(ValidationError, match="requires"):
        OracleSpec.model_validate(payload)


def test_programmatic_oracle_needs_only_a_scorer():
    oracle = OracleSpec(oracle_type="programmatic", scorer_name="mock.check_state")
    assert oracle.deterministic is True


def test_oracle_requires_a_scorer_name():
    with pytest.raises(ValidationError):
        OracleSpec(oracle_type="programmatic", scorer_name="")


def test_clarification_oracle_accepts_abstention_signal():
    oracle = OracleSpec(
        oracle_type="request_clarification",
        scorer_name="mock.asks_question",
        expect_no_tool_calls=True,
    )
    assert oracle.expect_no_tool_calls is True


# --------------------------------------------------------------------------- #
# Trajectory / RunRecord
# --------------------------------------------------------------------------- #


def _run_payload(**overrides):
    payload = {
        "run_id": "run-1",
        "experiment_id": "exp-1",
        "strategy": "random",
        "family_id": "fam-1",
        "instance_id": "inst-0",
        "repetition": 0,
        "subject_model": "mock-subject",
        "success": True,
        "score": 1.0,
    }
    payload.update(overrides)
    return payload


def test_run_record_json_roundtrip_preserves_timestamp():
    record = RunRecord.model_validate(_run_payload())
    restored = RunRecord.model_validate_json(record.model_dump_json())
    assert restored == record
    assert restored.created_at == record.created_at


def test_cached_tokens_cannot_exceed_input_tokens():
    with pytest.raises(ValidationError, match="cannot exceed"):
        RunRecord.model_validate(_run_payload(input_tokens=100, cached_input_tokens=101))


def test_successful_run_cannot_carry_an_error_type():
    with pytest.raises(ValidationError, match="cannot carry error_type"):
        RunRecord.model_validate(_run_payload(success=True, error_type="wrong_tool"))


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_score_stays_in_the_unit_interval(score):
    with pytest.raises(ValidationError):
        RunRecord.model_validate(_run_payload(score=score))


def test_infrastructure_error_is_not_a_subject_failure():
    """Our outage must not be recorded as the model's incapacity."""
    record = RunRecord.model_validate(
        _run_payload(success=False, score=0.0, error_type=INFRASTRUCTURE_ERROR)
    )
    assert record.is_infrastructure_error
    assert not record.is_subject_failure
    assert not record.counts_towards_pass_rate


def test_subject_failure_counts_towards_pass_rate():
    record = RunRecord.model_validate(
        _run_payload(success=False, score=0.0, error_type="wrong_tool")
    )
    assert record.is_subject_failure
    assert record.counts_towards_pass_rate


def test_tool_message_must_reference_its_call():
    with pytest.raises(ValidationError, match="tool_call_id"):
        Message(role="tool", content="42")


def test_only_assistant_messages_carry_tool_calls():
    with pytest.raises(ValidationError, match="cannot carry tool_calls"):
        Message(
            role="user",
            content="hi",
            tool_calls=[{"call_id": "c1", "name": "alpha"}],
        )


# --------------------------------------------------------------------------- #
# Archive
# --------------------------------------------------------------------------- #


def _analysis(family_id="fam-1", **overrides):
    payload = {
        "family_id": family_id,
        "n_instances": 3,
        "n_runs": 9,
        "pass_rate": 0.5,
        "mean_score": 0.5,
    }
    payload.update(overrides)
    return FamilyAnalysis.model_validate(payload)


def test_niche_matches_only_on_declared_requirements():
    niche = NicheSpec(niche_id="selection_grounding", required={"tool_selection": True})
    assert niche.matches({"tool_selection": True, "state_tracking": True})
    assert not niche.matches({"tool_selection": False})
    assert not niche.matches({})


def test_niche_defined_only_by_absences_is_rejected():
    with pytest.raises(ValidationError, match="no active descriptor"):
        NicheSpec(niche_id="empty", required={"tool_selection": False})


def test_niche_catalog_denominator_excludes_infeasible_niches():
    catalog = NicheCatalog(
        niches=[
            {"niche_id": "a", "required": {"tool_selection": True}},
            {"niche_id": "b", "required": {"state_tracking": True}, "feasible": False},
        ]
    )
    assert catalog.feasible_niche_ids == ["a"]
    assert catalog.get("b").feasible is False
    with pytest.raises(KeyError, match="unknown niche_id"):
        catalog.get("missing")


def test_niche_catalog_rejects_duplicate_ids():
    with pytest.raises(ValidationError, match="duplicate niche_id"):
        NicheCatalog(
            niches=[
                {"niche_id": "a", "required": {"tool_selection": True}},
                {"niche_id": "a", "required": {"state_tracking": True}},
            ]
        )


def test_archive_entry_must_match_its_analysis():
    with pytest.raises(ValidationError, match="carries analysis for"):
        ArchiveEntry(family_id="fam-1", niche_id="a", analysis=_analysis("fam-OTHER"))


def test_cell_rejects_the_same_family_twice():
    entry = ArchiveEntry(family_id="fam-1", niche_id="a", analysis=_analysis())
    with pytest.raises(ValidationError, match="appears twice"):
        ArchiveCell(niche_id="a", entries=[entry, entry])


def test_cell_is_capped_but_raw_results_are_not():
    entries = [
        ArchiveEntry(family_id=f"fam-{i}", niche_id="a", analysis=_analysis(f"fam-{i}"))
        for i in range(MAX_FAMILIES_PER_CELL + 1)
    ]
    with pytest.raises(ValidationError):
        ArchiveCell(niche_id="a", entries=entries)


def test_archive_state_rejects_a_cell_outside_the_denominator():
    cell = ArchiveCell(niche_id="ghost")
    with pytest.raises(ValidationError, match="not among the declared feasible niches"):
        ArchiveState(cells={"ghost": cell}, feasible_niche_ids=["a"])


def test_archive_state_roundtrip():
    entry = ArchiveEntry(family_id="fam-1", niche_id="a", analysis=_analysis())
    state = ArchiveState(
        cells={"a": ArchiveCell(niche_id="a", entries=[entry])},
        feasible_niche_ids=["a", "b"],
    )
    restored = ArchiveState.model_validate_json(state.model_dump_json())
    assert restored == state
    assert restored.cells["a"].is_occupied


# --------------------------------------------------------------------------- #
# Experiment configuration
# --------------------------------------------------------------------------- #


def _experiment_payload(**overrides):
    payload = {
        "experiment_group": "pilot",
        "seed": 7,
        "scientist": {"name": "mock-scientist"},
        "subject": {"name": "mock-subject"},
        "benchmark": {"name": "bfcl", "version": "v3", "task_ids": ["simple_0"]},
        "strategies": [{"name": "random"}],
        "instances_per_family": 3,
    }
    payload.update(overrides)
    return payload


def test_offline_experiment_is_the_default():
    config = ExperimentConfig.model_validate(_experiment_payload())
    assert config.live is False
    assert config.dry_run is True
    assert config.budget.max_total_cost_usd == 0.0


def test_live_experiment_requires_a_budget():
    with pytest.raises(ValidationError, match="explicit ceiling"):
        ExperimentConfig.model_validate(_experiment_payload(live=True, dry_run=False))


def test_live_and_dry_run_are_mutually_exclusive():
    with pytest.raises(ValidationError, match="mutually exclusive"):
        ExperimentConfig.model_validate(
            _experiment_payload(live=True, budget={"max_total_cost_usd": 4.0})
        )


def test_live_experiment_with_a_budget_is_accepted():
    config = ExperimentConfig.model_validate(
        _experiment_payload(
            live=True,
            dry_run=False,
            budget={"max_total_cost_usd": 4.0},
            scientist={"name": "gpt-x", "provider": "openai"},
            subject={"name": "gpt-y", "provider": "openai"},
        )
    )
    assert config.subject.requires_network


def test_offline_experiment_refuses_a_network_provider():
    with pytest.raises(ValidationError, match="offline runs must use"):
        ExperimentConfig.model_validate(
            _experiment_payload(subject={"name": "gpt-y", "provider": "openai"})
        )


def test_config_cannot_carry_credentials():
    """extra='forbid' makes a leaked key structurally impossible in a config file."""
    with pytest.raises(ValidationError, match="api_key"):
        ModelConfig.model_validate({"name": "gpt-x", "api_key": "sk-secret"})


def test_family_size_floor_applies_to_the_config_too():
    with pytest.raises(ValidationError, match="instances_per_family"):
        ExperimentConfig.model_validate(_experiment_payload(instances_per_family=2))


def test_duplicate_strategies_are_rejected():
    with pytest.raises(ValidationError, match="duplicate strategies"):
        ExperimentConfig.model_validate(
            _experiment_payload(strategies=[{"name": "random"}, {"name": "random"}])
        )


def test_autoprobe_weights_default_to_the_documented_split():
    strategy = StrategyConfig(name="acquisition")
    assert strategy.weights == {
        "coverage_gap": 0.5,
        "uncertainty": 0.3,
        "recent_discovery_yield": 0.2,
    }


def test_autoprobe_weights_are_configurable():
    strategy = StrategyConfig(
        name="acquisition",
        weights={"coverage_gap": 0.8, "uncertainty": 0.1, "recent_discovery_yield": 0.1},
    )
    assert strategy.weights["coverage_gap"] == 0.8


def test_autoprobe_rejects_a_partial_weight_set():
    with pytest.raises(ValidationError, match="weights missing"):
        StrategyConfig(name="acquisition", weights={"coverage_gap": 1.0})


def test_per_strategy_budget_cannot_exceed_the_total():
    with pytest.raises(ValidationError, match="exceeds"):
        BudgetConfig(max_total_cost_usd=4.0, max_cost_per_strategy_usd=5.0)


def test_benchmark_rejects_duplicate_task_ids():
    with pytest.raises(ValidationError, match="duplicate task_ids"):
        BenchmarkConfig(name="bfcl", version="v3", task_ids=["a", "a"])


def test_pricing_refuses_to_estimate_an_unpriced_model():
    table = PricingTable(
        last_verified="2026-07-28",
        models={"m": {"input_per_million_usd": 1.0, "output_per_million_usd": 2.0}},
    )
    assert table.get("m").cached_input_per_million_usd == 0.0
    with pytest.raises(KeyError, match="no price for model"):
        table.get("unknown")


# --------------------------------------------------------------------------- #
# YAML loading (every config must come from a file)
# --------------------------------------------------------------------------- #


def test_every_config_loads_from_yaml(tmp_path):
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(_experiment_payload()), encoding="utf-8")
    config = ExperimentConfig.from_yaml(path)
    assert config.experiment_group == "pilot"
    assert config.get_strategy("random").name == "random"
    with pytest.raises(KeyError, match="not configured"):
        config.get_strategy("acquisition")


def test_yaml_can_select_a_nested_key(tmp_path):
    """configs/bfcl_seeds.yaml nests its payload under the benchmark name."""
    path = tmp_path / "bfcl_seeds.yaml"
    path.write_text(
        yaml.safe_dump({"bfcl": {"name": "bfcl", "version": "v3", "task_ids": ["simple_0"]}}),
        encoding="utf-8",
    )
    benchmark = BenchmarkConfig.from_yaml(path, key="bfcl")
    assert benchmark.task_ids == ["simple_0"]
    with pytest.raises(KeyError, match="missing top-level key"):
        BenchmarkConfig.from_yaml(path, key="toolsandbox")


def test_yaml_roundtrip_through_disk(tmp_path):
    config = ExperimentConfig.model_validate(_experiment_payload())
    path = tmp_path / "out" / "config.yaml"
    config.to_yaml(path)
    assert ExperimentConfig.from_yaml(path) == config


def test_yaml_rejects_a_non_mapping(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(TypeError, match="expected a YAML mapping"):
        ExperimentConfig.from_yaml(path)


def test_instance_is_reachable_from_the_package_root():
    assert TaskInstance.__module__ == "autoprobe.schemas.task"
