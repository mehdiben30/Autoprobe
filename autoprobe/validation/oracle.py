"""10.3 Oracle: it runs, it is deterministic, and it discriminates.

The strongest check in the pipeline, and the one that cannot be faked. For every
instance it builds a *reference* trajectory -- what a perfect subject would do --
and requires the oracle to accept it. Then it builds a deliberately wrong one and
requires the oracle to reject it.

Both directions matter. An oracle that accepts everything scores every model as
capable; an oracle that accepts nothing scores every model as incapable. Either
one produces a full archive of meaningless numbers, and neither is visible from
inspecting the oracle's declaration.

An argument value may be a single value or a list of acceptable alternatives --
BFCL uses the latter, generated families the former, and nothing in the schema
distinguishes them. Rather than guess, both readings are tried; the oracle needs
to accept at least one.
"""

import json
from typing import Any

from autoprobe.adapters.base import BenchmarkAdapter
from autoprobe.schemas.task import TaskFamily, TaskInstance
from autoprobe.schemas.trajectory import ToolCall, Trajectory
from autoprobe.validation.base import CheckResult

CHECK_NAME = "oracle"


def _calls_from(arguments_reader, instance: TaskInstance) -> list[ToolCall]:
    return [
        ToolCall(
            call_id=f"ref-{index}",
            name=call.name,
            arguments=arguments_reader(call.arguments),
            executed=True,
        )
        for index, call in enumerate(instance.oracle.expected_tool_calls)
    ]


def _literal(arguments: dict[str, Any]) -> dict[str, Any]:
    return dict(arguments)


def _first_acceptable(arguments: dict[str, Any]) -> dict[str, Any]:
    """Read each value as a list of alternatives, dropping optional-empty ones."""
    resolved: dict[str, Any] = {}
    for key, value in arguments.items():
        if isinstance(value, list):
            if not value or value[0] == "":
                continue  # an alternative BFCL allows to be omitted
            resolved[key] = value[0]
        else:
            resolved[key] = value
    return resolved


def reference_trajectories(instance: TaskInstance) -> list[Trajectory]:
    """Every plausible reading of "what a perfect subject would do"."""
    oracle = instance.oracle
    if oracle.expect_no_tool_calls or not oracle.expected_tool_calls:
        return [Trajectory(tool_calls=[], final_response="I cannot help with that. Which one?")]

    variants: list[list[ToolCall]] = []
    signatures: set[str] = set()
    for reader in (_literal, _first_acceptable):
        calls = _calls_from(reader, instance)
        # The signature must include argument *values*: the two readings often
        # share their keys and differ only in what is passed, which is exactly the
        # difference being tested. Comparing keys alone silently discards one.
        signature = json.dumps(
            [[call.name, call.arguments] for call in calls], sort_keys=True, default=str
        )
        if signature not in signatures:
            signatures.add(signature)
            variants.append(calls)
    return [Trajectory(tool_calls=calls, final_response="Done.") for calls in variants]


def incorrect_trajectory(instance: TaskInstance) -> Trajectory:
    """A trajectory the oracle must reject."""
    if instance.oracle.expect_no_tool_calls or not instance.oracle.expected_tool_calls:
        # Abstention was required, so acting at all is the error.
        name = instance.tool_names[0] if instance.tool_names else "any_tool"
        return Trajectory(
            tool_calls=[ToolCall(call_id="bad-0", name=name, arguments={}, executed=True)],
            final_response="Done.",
        )
    return Trajectory(
        tool_calls=[
            ToolCall(
                call_id="bad-0",
                name="definitely_not_a_real_tool",
                arguments={"nonsense": True},
                executed=True,
            )
        ],
        final_response="Done.",
    )


def check_oracles(family: TaskFamily, adapter: BenchmarkAdapter) -> CheckResult:
    reasons: list[str] = []
    details: dict[str, Any] = {}

    for instance in family.instances:
        for problem in adapter.validate_oracle(instance):
            reasons.append(f"{instance.instance_id}: {problem}")

        state = adapter.initial_state(instance)

        accepted = False
        for trajectory in reference_trajectories(instance):
            try:
                result = adapter.score_trajectory(instance, trajectory, state)
            except Exception as error:
                reasons.append(
                    f"{instance.instance_id}: oracle raised {type(error).__name__}: {error}"
                )
                break
            if result.success:
                accepted = True
                # Determinism: the same trajectory must score the same way twice.
                repeat = adapter.score_trajectory(instance, trajectory, state)
                if repeat.success != result.success or repeat.score != result.score:
                    reasons.append(
                        f"{instance.instance_id}: oracle is not deterministic; the same "
                        f"trajectory scored {result.score} then {repeat.score}"
                    )
                break

        if not accepted:
            reasons.append(
                f"{instance.instance_id}: the oracle rejects its own reference "
                f"trajectory, so no subject could ever pass it"
            )

        try:
            wrong = adapter.score_trajectory(instance, incorrect_trajectory(instance), state)
        except Exception as error:
            reasons.append(f"{instance.instance_id}: oracle raised on a wrong trajectory: {error}")
            continue
        if wrong.success:
            reasons.append(
                f"{instance.instance_id}: the oracle accepts a deliberately wrong "
                f"trajectory, so it does not discriminate"
            )

    details["instances_checked"] = len(family.instances)
    return CheckResult.from_reasons(CHECK_NAME, reasons, **details)
