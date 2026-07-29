"""10.2 Environment: the tools exist, the arguments fit, the calls are runnable.

A task whose expected call cannot execute is unsatisfiable: the subject would be
scored against something the environment refuses to do. For adapters with no
executable environment (BFCL's AST categories) the calls are checked statically
against the declared schemas instead, since there is nothing to run them in.
"""

from typing import Any

from autoprobe.adapters.base import BenchmarkAdapter
from autoprobe.descriptors.structural import required_parameters
from autoprobe.schemas.task import TaskFamily, TaskInstance, extract_tool_name
from autoprobe.validation.base import CheckResult

CHECK_NAME = "environment"


def _schemas_by_name(instance: TaskInstance) -> dict[str, dict[str, Any]]:
    return {
        name: schema
        for schema in instance.tool_schemas
        if (name := extract_tool_name(schema)) is not None
    }


def _declared_properties(schema: dict[str, Any]) -> set[str]:
    function = schema.get("function", schema)
    properties = (function.get("parameters") or {}).get("properties") or {}
    return set(properties)


def check_environment(family: TaskFamily, adapter: BenchmarkAdapter) -> CheckResult:
    reasons: list[str] = []

    for instance in family.instances:
        schemas = _schemas_by_name(instance)

        for call in instance.oracle.expected_tool_calls:
            schema = schemas.get(call.name)
            if schema is None:
                reasons.append(
                    f"{instance.instance_id}: expects {call.name!r}, "
                    f"which the instance does not offer"
                )
                continue

            declared = _declared_properties(schema)
            if declared:
                unknown = sorted(set(call.arguments) - declared)
                if unknown:
                    reasons.append(
                        f"{instance.instance_id}: {call.name!r} is given argument(s) "
                        f"{unknown} that its schema does not declare"
                    )
                missing = sorted(set(required_parameters(schema)) - set(call.arguments))
                if missing:
                    reasons.append(
                        f"{instance.instance_id}: {call.name!r} is missing required "
                        f"argument(s) {missing}"
                    )

        for name in instance.oracle.forbidden_tool_names:
            if name not in schemas:
                reasons.append(
                    f"{instance.instance_id}: forbids {name!r}, which is not offered anyway"
                )

        if adapter.executes_tools:
            reasons.extend(_probe_execution(instance, adapter))
        elif instance.initial_state:
            reasons.append(
                f"{instance.instance_id}: declares an initial state, but adapter "
                f"{adapter.name!r} does not execute tools"
            )

    return CheckResult.from_reasons(CHECK_NAME, reasons, executes_tools=adapter.executes_tools)


def _probe_execution(instance: TaskInstance, adapter: BenchmarkAdapter) -> list[str]:
    """Actually run each expected call. Only meaningful when there is an environment."""
    reasons: list[str] = []
    state = adapter.initial_state(instance)
    for call in instance.oracle.expected_tool_calls:
        try:
            outcome = adapter.execute_tool(call.name, call.arguments, state)
        except NotImplementedError:  # pragma: no cover - guarded by executes_tools
            return reasons
        if not outcome.ok:
            reasons.append(
                f"{instance.instance_id}: expected call to {call.name!r} does not "
                f"execute: {outcome.error}"
            )
        state = outcome.state
    return reasons
