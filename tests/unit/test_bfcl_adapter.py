"""Phase 4 tests: normalisation is faithful, and scoring is BFCL's, not ours.

Tests that need the real data or the real checker are skipped when bfcl-eval is
not installed, so the suite still runs on a machine without the heavy extra.
"""

import json
from pathlib import Path

import pytest

from autoprobe.adapters.bfcl import (
    CATEGORY_FILES,
    BfclAdapter,
    BfclDataset,
    build_families,
    normalise_instance,
    sanitise_tool_name,
    to_openai_tool,
)
from autoprobe.schemas import BenchmarkConfig, ToolCall, Trajectory, extract_tool_name

SEEDS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "bfcl_seeds.yaml"

bfcl_eval = pytest.importorskip("bfcl_eval", reason="bfcl-eval extra not installed")


@pytest.fixture(scope="module")
def config():
    return BenchmarkConfig.from_yaml(SEEDS_CONFIG, key="bfcl")


@pytest.fixture(scope="module")
def dataset():
    from autoprobe.adapters.bfcl import bundled_data_dir

    return BfclDataset(bundled_data_dir())


@pytest.fixture(scope="module")
def adapter(config, dataset):
    return BfclAdapter(config, data_dir=dataset.data_dir)


@pytest.fixture(scope="module")
def families(adapter):
    return {family.family_id: family for family in adapter.seed_families()}


def gold_calls(instance):
    """The first acceptable value of each parameter, i.e. a correct trajectory."""
    calls = []
    for expected in instance.oracle.expected_tool_calls:
        arguments = {}
        for key, value in expected.arguments.items():
            if isinstance(value, list):
                if not value or value[0] == "":
                    continue  # an optional parameter BFCL allows to be omitted
                arguments[key] = value[0]
            else:
                arguments[key] = value
        calls.append((expected.name, arguments))
    return calls


def trajectory_of(calls):
    return Trajectory(
        tool_calls=[
            ToolCall(call_id=f"c{index}", name=name, arguments=arguments)
            for index, (name, arguments) in enumerate(calls)
        ]
    )


# --------------------------------------------------------------------------- #
# Selection and loading
# --------------------------------------------------------------------------- #


def test_the_pinned_config_holds_twelve_ids(config):
    assert len(config.task_ids) == 12
    assert len(set(config.task_ids)) == 12
    assert config.licence == "Apache-2.0"


def test_all_twelve_ids_load(families):
    loaded = {
        instance.metadata["bfcl_id"]
        for family in families.values()
        for instance in family.instances
    }
    assert len(loaded) == 12


def test_one_family_per_category_with_three_instances(families):
    assert set(families) == {f"bfcl-seed-{category}" for category in CATEGORY_FILES}
    for family in families.values():
        assert len(family.instances) == 3
        assert family.adapter_name == "bfcl"


def test_an_unknown_task_id_is_refused(dataset, config):
    broken = config.model_copy(update={"task_ids": [*config.task_ids, "simple_python_999999"]})
    with pytest.raises(KeyError, match="not found in the BFCL data"):
        build_families(dataset, broken)


def test_the_selection_rule_reproduces_the_pinned_ids(dataset, config):
    """The seeds must be derivable from the data alone, never from model results."""
    import sys

    sys.path.insert(0, str(SEEDS_CONFIG.parents[1] / "scripts"))
    from build_seed_bank import reproduce_selection

    derived = sorted(task_id for ids in reproduce_selection(dataset).values() for task_id in ids)
    assert derived == sorted(config.task_ids)


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #


def test_dotted_names_are_sanitised_for_the_api():
    """The OpenAI function API forbids dots; BFCL names contain them."""
    assert sanitise_tool_name("spotify.play") == "spotify_play"
    tool = to_openai_tool({"name": "a.b", "description": "d", "parameters": {"type": "dict"}})
    assert extract_tool_name(tool) == "a_b"


def test_bfcl_types_become_json_schema_types():
    tool = to_openai_tool(
        {
            "name": "f",
            "description": "",
            "parameters": {
                "type": "dict",
                "properties": {
                    "x": {"type": "float"},
                    "y": {"type": "tuple", "items": {"type": "integer"}},
                },
                "required": ["x"],
            },
        }
    )
    parameters = tool["function"]["parameters"]
    assert parameters["type"] == "object"
    assert parameters["properties"]["x"]["type"] == "number"
    assert parameters["properties"]["y"]["type"] == "array"


def test_provenance_and_the_original_record_are_preserved(families):
    for family in families.values():
        assert family.provenance.source == "bfcl"
        assert family.provenance.generation == 0
        assert family.provenance.source_task_ids
        for instance in family.instances:
            assert instance.metadata["bfcl_id"]
            assert instance.metadata["bfcl_category"]
            assert instance.metadata["bfcl_scorer"].endswith("ast_checker")
            # The untouched source record, so normalisation stays auditable.
            original = instance.metadata["bfcl_record"]
            assert original["id"] == instance.metadata["bfcl_id"]
            assert "function" in original


def test_prompts_and_tools_survive_normalisation(families):
    for family in families.values():
        for instance in family.instances:
            assert instance.user_prompt.strip()
            assert instance.tool_names
            original = instance.metadata["bfcl_record"]
            assert len(instance.tool_schemas) == len(original["function"])


def test_irrelevance_instances_expect_abstention(families):
    for instance in families["bfcl-seed-irrelevance"].instances:
        assert instance.oracle.oracle_type == "request_clarification"
        assert instance.oracle.expect_no_tool_calls
        assert instance.oracle.scorer_name == "bfcl.irrelevance"


def test_parallel_oracles_are_order_insensitive(families):
    """BFCL's parallel checker is explicitly order-free; the oracle must say so."""
    for instance in families["bfcl-seed-parallel"].instances:
        assert instance.oracle.order_matters is False
        assert len(instance.oracle.expected_tool_calls) >= 2
    for instance in families["bfcl-seed-simple"].instances:
        assert instance.oracle.order_matters is True


def test_every_seed_oracle_is_valid(adapter):
    for instance in adapter.load_seed_instances():
        assert adapter.validate_oracle(instance) == []


def test_an_oracle_without_ground_truth_is_reported(adapter, families):
    instance = families["bfcl-seed-simple"].instances[0]
    from autoprobe.schemas import OracleSpec

    stripped = instance.model_copy(
        update={
            "oracle": OracleSpec.model_validate(
                {
                    **instance.oracle.model_dump(),
                    "parameters": {"test_category": "simple", "ground_truth": []},
                }
            )
        }
    )
    assert "no ground truth" in " ".join(adapter.validate_oracle(stripped))


# --------------------------------------------------------------------------- #
# Scoring, delegated to BFCL
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("category", sorted(CATEGORY_FILES))
def test_a_correct_trajectory_succeeds(adapter, families, category):
    for instance in families[f"bfcl-seed-{category}"].instances:
        calls = [] if category == "irrelevance" else gold_calls(instance)
        result = adapter.score_trajectory(instance, trajectory_of(calls), {})
        assert result.success, (instance.instance_id, result.details)
        assert result.score == 1.0


@pytest.mark.parametrize("category", sorted(CATEGORY_FILES))
def test_an_incorrect_trajectory_fails(adapter, families, category):
    for instance in families[f"bfcl-seed-{category}"].instances:
        if category == "irrelevance":
            wrong = [(instance.tool_names[0], {})]
        else:
            wrong = [("definitely_not_a_real_tool", {"nonsense": 1})]
        result = adapter.score_trajectory(instance, trajectory_of(wrong), {})
        assert not result.success
        assert result.score == 0.0


def test_omitting_a_required_argument_fails(adapter, families):
    instance = families["bfcl-seed-simple"].instances[0]
    name, _ = gold_calls(instance)[0]
    assert not adapter.score_trajectory(instance, trajectory_of([(name, {})]), {}).success


def test_scoring_reports_which_checker_ran(adapter, families):
    instance = families["bfcl-seed-simple"].instances[0]
    result = adapter.score_trajectory(instance, trajectory_of(gold_calls(instance)), {})
    assert result.details["checker"] == "bfcl_eval.ast_checker"
    assert "native_result" in result.details, "BFCL's own verdict must stay inspectable"

    irrelevant = families["bfcl-seed-irrelevance"].instances[0]
    abstained = adapter.score_trajectory(irrelevant, trajectory_of([]), {})
    assert abstained.details["checker"] == "bfcl.irrelevance"


def test_score_details_are_json_serialisable(adapter, families):
    """Details land in runs.jsonl, so a non-serialisable native object would break storage."""
    instance = families["bfcl-seed-parallel"].instances[0]
    result = adapter.score_trajectory(instance, trajectory_of(gold_calls(instance)), {})
    assert json.loads(json.dumps(result.details))


def test_bfcl_tasks_are_not_executable(adapter):
    """There is no environment: calls are matched statically, never run."""
    assert adapter.executes_tools is False
    with pytest.raises(NotImplementedError, match="checked statically"):
        adapter.execute_tool("anything", {}, {})


def test_no_official_leaderboard_score_is_produced(adapter, families):
    """We score individual trajectories; we never aggregate a BFCL accuracy."""
    assert not hasattr(adapter, "accuracy")
    assert not hasattr(adapter, "leaderboard_score")
    result = adapter.score_trajectory(
        families["bfcl-seed-simple"].instances[0],
        trajectory_of(gold_calls(families["bfcl-seed-simple"].instances[0])),
        {},
    )
    assert set(result.model_dump()) == {"success", "score", "details"}


def test_normalise_instance_handles_a_minimal_record():
    record = {
        "id": "simple_python_0",
        "question": [[{"role": "user", "content": "Do it."}]],
        "function": [{"name": "do.it", "description": "", "parameters": {"type": "dict"}}],
    }
    instance = normalise_instance(record, [{"do.it": {}}], "simple", "fam-1")
    assert instance.instance_id == "bfcl-simple_python_0"
    assert instance.user_prompt == "Do it."
    assert instance.tool_names == ["do_it"]
    assert instance.oracle.expected_tool_calls[0].name == "do_it"


def _generated_instance(arguments, *, tool_name="get_average", parameters=None):
    """A scientist-generated instance: our own oracle, scored by BFCL's checker."""
    from autoprobe.schemas import OracleSpec, TaskInstance

    return TaskInstance(
        instance_id="gen-1",
        family_id="gen-fam",
        user_prompt="Summarise these numbers.",
        tool_schemas=[
            {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": "Aggregate numbers.",
                    "parameters": parameters
                    or {
                        "type": "object",
                        "properties": {
                            "numbers": {"type": "array", "items": {"type": "integer"}}
                        },
                        "required": ["numbers"],
                    },
                },
            }
        ],
        oracle=OracleSpec(
            oracle_type="expected_tool_calls",
            scorer_name="bfcl.ast_checker",
            expected_tool_calls=[{"name": tool_name, "arguments": arguments}],
        ),
        metadata={"adapter_name": "bfcl", "bfcl_category": "generated", "generated": True},
    )


def test_a_list_valued_argument_is_not_read_as_a_list_of_alternatives(adapter):
    """A generated oracle's list argument means one value, not several choices.

    BFCL encodes ground truth as a list of *acceptable alternatives* per argument.
    Passing a list-valued argument through unwrapped therefore says "any one of
    these elements will do", so the only correct answer -- emitting the whole list
    -- is scored as a failure. This produced false reproducible failures on every
    family whose arguments were lists.
    """
    instance = _generated_instance({"numbers": [2, 4, 4, 5, 7, 9]})

    correct = adapter.score_trajectory(
        instance, trajectory_of([("get_average", {"numbers": [2, 4, 4, 5, 7, 9]})]), {}
    )
    assert correct.success, "the oracle's own reference trajectory must pass"

    # And a single element of that list is not a substitute for the whole thing.
    partial = adapter.score_trajectory(
        instance, trajectory_of([("get_average", {"numbers": [2]})]), {}
    )
    assert not partial.success


def test_a_generated_list_argument_survives_the_oracle_validator(adapter):
    """The strongest check: the validator must accept its own reference trajectory."""
    instance = _generated_instance({"numbers": [1, 2, 3]})
    assert adapter.validate_oracle(instance) == []
