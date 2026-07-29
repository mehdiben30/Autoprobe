"""Deterministic structural properties of a task.

Every value here is computed from the instance alone -- never from how a model
performed on it. That is the whole point: descriptors place a task in a niche
*before* anything is run, so a niche cannot be defined by what the subject happens
to find easy.

The one genuinely graph-shaped property is ``dependency_depth``. A call graph is
built with NetworkX and its longest path taken, so the measure generalises to
adapters that declare richer dependencies later.

Argument *grounding* is decided by a deliberately literal rule: a value is grounded
if it appears in the prompt. It is crude, and it is honest -- an inflated
"groundable" judgement would silently hide the missing-information tasks that the
clarification descriptor exists to find.
"""

import re
from typing import Any

import networkx as nx

from autoprobe.schemas.task import (
    ExpectedToolCall,
    OracleSpec,
    StructuralFeatures,
    TaskInstance,
    extract_tool_name,
)

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def is_grounded(value: Any, prompt: str) -> bool:
    """True if ``value`` can be read off the prompt.

    Substring first (handles "San Diego", "12pm"), then a token fallback so that
    "10" matches "10 units". Lists and dicts are grounded when every element is.
    """
    if value is None or value == "":
        return True
    if isinstance(value, bool):
        return True
    if isinstance(value, (list, tuple)):
        return all(is_grounded(item, prompt) for item in value)
    if isinstance(value, dict):
        return all(is_grounded(item, prompt) for item in value.values())

    text = str(value).strip()
    if not text:
        return True
    lowered = prompt.lower()
    if text.lower() in lowered:
        return True
    return bool(_tokens(text) & _tokens(prompt))


def _first_acceptable(value: Any) -> Any:
    """BFCL ground truth stores a list of acceptable values per parameter."""
    if isinstance(value, list) and value:
        return value[0]
    return value


def required_parameters(schema: dict[str, Any]) -> list[str]:
    function = schema.get("function", schema)
    parameters = function.get("parameters") or {}
    required = parameters.get("required") or []
    return [name for name in required if isinstance(name, str)]


def build_call_graph(calls: list[ExpectedToolCall], prompt: str, ordered: bool) -> nx.DiGraph:
    """One node per expected call; an edge means "must happen after".

    A later call depends on an earlier one when one of its arguments cannot be
    grounded in the prompt: the value has to come from somewhere, and the only
    other source is a previous result.
    """
    graph = nx.DiGraph()
    for index, call in enumerate(calls):
        graph.add_node(index, name=call.name)

    if not ordered:
        return graph  # explicitly order-free: every call is independent

    for index, call in enumerate(calls):
        ungrounded = [
            key
            for key, value in call.arguments.items()
            if not is_grounded(_first_acceptable(value), prompt)
        ]
        if not ungrounded:
            continue
        for earlier in range(index):
            graph.add_edge(earlier, index)
    return graph


def dependency_depth(graph: nx.DiGraph) -> int:
    """Longest chain of calls, counted in nodes. 0 when there are no calls."""
    if graph.number_of_nodes() == 0:
        return 0
    if graph.number_of_edges() == 0:
        return 1
    return nx.dag_longest_path_length(graph) + 1


def parallel_width(graph: nx.DiGraph) -> int:
    """How many calls could be issued at once: those with nothing to wait for."""
    if graph.number_of_nodes() == 0:
        return 0
    return sum(1 for node in graph.nodes if graph.in_degree(node) == 0)


def _targets(oracle: OracleSpec) -> list[str]:
    """Tool names the task is about, whether they should be called or avoided."""
    if oracle.expected_tool_calls:
        return [call.name for call in oracle.expected_tool_calls]
    return list(oracle.forbidden_tool_names)


def missing_required_fields(instance: TaskInstance) -> int:
    """Required parameters of the target tool that the prompt never supplies.

    This is what separates the two abstention-like descriptors. A clarification
    task has a usable tool with an ungrounded required parameter; an abstention
    task has no applicable tool at all, so there is nothing missing -- the count
    comes out zero, and the two stop being interchangeable.
    """
    schemas = {extract_tool_name(schema): schema for schema in instance.tool_schemas}
    prompt = instance.user_prompt
    missing = 0

    for call in instance.oracle.expected_tool_calls:
        schema = schemas.get(call.name)
        if schema is None:
            continue
        for name in required_parameters(schema):
            absent = name not in call.arguments
            if absent or not is_grounded(_first_acceptable(call.arguments[name]), prompt):
                missing += 1

    if not instance.oracle.expected_tool_calls:
        # No call is expected. Only a *named* forbidden tool tells us a tool would
        # have applied; without one, this is abstention and nothing is missing.
        for name in instance.oracle.forbidden_tool_names:
            schema = schemas.get(name)
            if schema is None:
                continue
            missing += sum(
                1
                for parameter in required_parameters(schema)
                if not is_grounded_in_prompt(parameter, schema, prompt)
            )
    return missing


def is_grounded_in_prompt(parameter: str, schema: dict[str, Any], prompt: str) -> bool:
    """Whether a required parameter plausibly has a value in the prompt.

    Used only for tasks with no expected call, where there is no ground-truth
    argument to test. Falls back to asking whether the parameter's own name or
    description words appear -- crude, and flagged as such in the audit.
    """
    function = schema.get("function", schema)
    properties = (function.get("parameters") or {}).get("properties") or {}
    description = str(properties.get(parameter, {}).get("description", ""))
    return bool(_tokens(parameter) & _tokens(prompt)) or bool(
        _tokens(description) & _tokens(prompt)
    )


def turn_count(instance: TaskInstance) -> int:
    """User turns in the source task. BFCL nests them under `question`."""
    record = instance.metadata.get("bfcl_record")
    if isinstance(record, dict):
        question = record.get("question")
        if isinstance(question, list) and question:
            return len(question)
    return 1


def extract_structural_features(
    instance: TaskInstance, *, mutating_tools: frozenset[str] | None = None
) -> StructuralFeatures:
    """Compute every structural property of one instance. Pure and deterministic."""
    oracle = instance.oracle
    prompt = instance.user_prompt
    available = len(instance.tool_schemas)

    graph = build_call_graph(oracle.expected_tool_calls, prompt, oracle.order_matters)
    used = {call.name for call in oracle.expected_tool_calls}

    mutating = mutating_tools or frozenset()
    state_mutations = sum(1 for call in oracle.expected_tool_calls if call.name in mutating)

    return StructuralFeatures(
        required_calls=len(oracle.expected_tool_calls),
        available_tools=available,
        # With no call expected, every offered tool is a distractor.
        irrelevant_tools=available - len(used & set(instance.tool_names)),
        dependency_depth=dependency_depth(graph),
        parallel_width=parallel_width(graph),
        turn_count=turn_count(instance),
        state_mutations=state_mutations,
        policy_constraint_count=len(oracle.forbidden_tool_names),
        missing_required_fields=missing_required_fields(instance),
    )


def structural_signature(features: StructuralFeatures) -> tuple:
    """Stable tuple used to check that extraction is deterministic."""
    return tuple(sorted(features.model_dump().items()))


__all__ = [
    "build_call_graph",
    "dependency_depth",
    "extract_structural_features",
    "is_grounded",
    "missing_required_fields",
    "parallel_width",
    "required_parameters",
    "structural_signature",
    "turn_count",
]
