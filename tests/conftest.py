"""Shared factories for building valid schema objects in tests.

Exposed as fixtures rather than a helper module so later phases can override
pieces without import gymnastics. Each factory returns the *minimal valid*
object; tests pass overrides to break exactly one invariant at a time.
"""

from typing import Any

import pytest

from autoprobe.schemas import (
    ExperimentConfig,
    OracleSpec,
    Provenance,
    RunRecord,
    StructuralFeatures,
    TaskFamily,
    TaskInstance,
)


def _tool_schema(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Test tool {name}.",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
        },
    }


@pytest.fixture
def tool_schema():
    return _tool_schema


@pytest.fixture
def make_oracle():
    def _make(**overrides: Any) -> OracleSpec:
        payload: dict[str, Any] = {
            "oracle_type": "expected_tool_calls",
            "scorer_name": "mock.exact_tool_calls",
            "expected_tool_calls": [{"name": "alpha", "arguments": {"value": "x"}}],
        }
        payload.update(overrides)
        return OracleSpec.model_validate(payload)

    return _make


@pytest.fixture
def make_instance(make_oracle):
    def _make(
        instance_id: str = "inst-1",
        family_id: str = "fam-1",
        **overrides: Any,
    ) -> TaskInstance:
        payload: dict[str, Any] = {
            "instance_id": instance_id,
            "family_id": family_id,
            "user_prompt": f"Do the thing for {instance_id}.",
            "tool_schemas": [_tool_schema("alpha"), _tool_schema("beta")],
            "oracle": make_oracle(),
        }
        payload.update(overrides)
        return TaskInstance.model_validate(payload)

    return _make


@pytest.fixture
def make_provenance():
    def _make(**overrides: Any) -> Provenance:
        payload: dict[str, Any] = {
            "source": "bfcl",
            "source_version": "v3-2026-01",
            "source_task_ids": ["simple_0"],
        }
        payload.update(overrides)
        return Provenance.model_validate(payload)

    return _make


@pytest.fixture
def make_family(make_instance, make_provenance):
    def _make(
        family_id: str = "fam-1",
        n_instances: int = 3,
        instances: list[TaskInstance] | None = None,
        **overrides: Any,
    ) -> TaskFamily:
        if instances is None:
            instances = [
                make_instance(instance_id=f"inst-{index}", family_id=family_id)
                for index in range(n_instances)
            ]
        payload: dict[str, Any] = {
            "family_id": family_id,
            "name": "Tool selection under distractors",
            "description": "Pick the one relevant tool among distractors.",
            "capability_hypothesis": "The subject selects the correct tool when distractors exist.",
            "adapter_name": "mock",
            "semantic_descriptors": {"tool_selection": True, "state_tracking": False},
            "instances": instances,
            "provenance": make_provenance(),
        }
        payload.update(overrides)
        return TaskFamily.model_validate(payload)

    return _make


@pytest.fixture
def make_run():
    def _make(
        run_id: str = "run-0",
        family_id: str = "fam-1",
        instance_id: str = "inst-0",
        repetition: int = 0,
        **overrides: Any,
    ) -> RunRecord:
        payload: dict[str, Any] = {
            "run_id": run_id,
            "experiment_id": "exp-1",
            "strategy": "random",
            "family_id": family_id,
            "instance_id": instance_id,
            "repetition": repetition,
            "subject_model": "mock-subject",
            "success": True,
            "score": 1.0,
        }
        payload.update(overrides)
        return RunRecord.model_validate(payload)

    return _make


@pytest.fixture
def make_experiment_config():
    def _make(**overrides: Any) -> ExperimentConfig:
        payload: dict[str, Any] = {
            "experiment_group": "pilot",
            "seed": 7,
            "scientist": {"name": "mock-scientist"},
            "subject": {"name": "mock-subject"},
            "benchmark": {"name": "bfcl", "version": "v3", "task_ids": ["simple_0"]},
            "strategies": [{"name": "random"}, {"name": "novelty"}],
            "instances_per_family": 3,
        }
        payload.update(overrides)
        return ExperimentConfig.model_validate(payload)

    return _make


@pytest.fixture
def make_structural_features():
    def _make(**overrides: Any) -> StructuralFeatures:
        payload: dict[str, Any] = {
            "required_calls": 1,
            "available_tools": 3,
            "irrelevant_tools": 2,
            "dependency_depth": 1,
            "parallel_width": 1,
            "turn_count": 1,
            "state_mutations": 0,
            "policy_constraint_count": 0,
            "missing_required_fields": 0,
        }
        payload.update(overrides)
        return StructuralFeatures.model_validate(payload)

    return _make
