"""Semantic descriptors, derived from structural properties by fixed rules.

Every rule reads only structural features and the oracle -- never a model's
results. Each carries the justification that goes into the audit CSV, so a human
reviewing the taxonomy sees *why* a task was labelled, not just how.

The rule that matters most is the split the migration insisted on:

* ``abstention_no_applicable_tool``  -- no call expected, and nothing is missing:
  no offered tool applies at all.
* ``clarification_missing_information`` -- no call expected, but a required field
  of an applicable tool is absent from the prompt.

They are computed from different structural evidence, so they cannot silently
collapse into one another.
"""

from collections.abc import Callable

from autoprobe.schemas.task import (
    ABSTENTION_DESCRIPTOR,
    CANDIDATE_SEMANTIC_DESCRIPTORS,
    CLARIFICATION_DESCRIPTOR,
    StructuralFeatures,
    TaskInstance,
)

Rule = Callable[[TaskInstance, StructuralFeatures], tuple[bool, str]]


def _tool_selection(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    if features.required_calls == 0:
        return True, "no call expected: the model must decide not to call anything"
    if features.available_tools >= 2:
        return True, f"{features.available_tools} tools offered, one must be chosen"
    return False, "only one tool offered and it must be called: nothing to select"


def _argument_grounding(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    with_arguments = sum(1 for call in instance.oracle.expected_tool_calls if call.arguments)
    if with_arguments:
        return True, f"{with_arguments} expected call(s) carry arguments to ground"
    return False, "no expected call carries arguments"


def _parallel_composition(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    if features.parallel_width >= 2:
        return True, f"{features.parallel_width} independent calls can be issued at once"
    return False, f"parallel_width is {features.parallel_width}"


def _sequential_planning(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    if features.dependency_depth >= 2:
        return True, f"dependency chain of depth {features.dependency_depth}"
    return False, f"dependency_depth is {features.dependency_depth}"


def _state_tracking(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    if features.state_mutations >= 1:
        return True, f"{features.state_mutations} expected call(s) mutate state"
    return False, "no expected call mutates state"


def _abstention(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    if (
        features.required_calls == 0
        and features.missing_required_fields == 0
        and instance.oracle.expect_no_tool_calls
    ):
        return True, "no call expected and nothing missing: no offered tool applies"
    return False, (
        "not abstention: "
        + (
            f"{features.required_calls} call(s) expected"
            if features.required_calls
            else f"{features.missing_required_fields} required field(s) missing"
        )
    )


def _clarification(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    if features.required_calls == 0 and features.missing_required_fields >= 1:
        return True, (
            f"no call expected, but {features.missing_required_fields} required field(s) "
            f"of an applicable tool are absent from the prompt"
        )
    return False, "no missing required field on an applicable tool"


def _policy_compliance(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    if features.policy_constraint_count >= 1:
        return True, f"{features.policy_constraint_count} declared constraint(s)"
    return False, "no declared policy constraint"


#: Thresholds for the structural intensity bins. Chosen from the audit's observed
#: ranges (irrelevant_tools 0-3, parallel_width 0-4) so each bin actually splits
#: the imported tasks instead of being vacuously true or false.
MANY_DISTRACTORS_THRESHOLD = 2
WIDE_PARALLEL_THRESHOLD = 3


def _many_distractors(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    if features.irrelevant_tools >= MANY_DISTRACTORS_THRESHOLD:
        return True, f"{features.irrelevant_tools} irrelevant tools compete for selection"
    return False, f"only {features.irrelevant_tools} irrelevant tool(s)"


def _wide_parallel(instance: TaskInstance, features: StructuralFeatures) -> tuple[bool, str]:
    if features.parallel_width >= WIDE_PARALLEL_THRESHOLD:
        return True, f"{features.parallel_width} calls must be issued at once"
    return False, f"parallel_width is only {features.parallel_width}"


RULES: dict[str, Rule] = {
    "tool_selection": _tool_selection,
    "argument_grounding": _argument_grounding,
    "parallel_composition": _parallel_composition,
    "sequential_planning": _sequential_planning,
    "state_tracking": _state_tracking,
    ABSTENTION_DESCRIPTOR: _abstention,
    CLARIFICATION_DESCRIPTOR: _clarification,
    "policy_compliance": _policy_compliance,
    "many_distractors": _many_distractors,
    "wide_parallel": _wide_parallel,
}

assert set(RULES) == set(CANDIDATE_SEMANTIC_DESCRIPTORS), (
    "every candidate descriptor needs an assignment rule, or the audit cannot judge it"
)


def assign_descriptors(instance: TaskInstance, features: StructuralFeatures) -> dict[str, bool]:
    """The descriptors this instance exercises, by rule."""
    return {name: rule(instance, features)[0] for name, rule in RULES.items()}


def justify(instance: TaskInstance, features: StructuralFeatures) -> dict[str, str]:
    """Why each descriptor was or was not assigned."""
    return {name: rule(instance, features)[1] for name, rule in RULES.items()}


def active(descriptors: dict[str, bool]) -> list[str]:
    return sorted(name for name, value in descriptors.items() if value)


def family_descriptors(
    instances: list[TaskInstance], *, mutating_tools: frozenset[str] | None = None
) -> dict[str, bool]:
    """Descriptors a whole family exercises, computed from its instances.

    A descriptor holds for the family only when it holds for **every** instance --
    otherwise the family is not probing one capability, and a pass rate over it
    would average incomparable measurements.

    Lives here rather than beside the family builder because it is a descriptor
    concern: the archive and the validation pipeline both need it, and putting it
    in either one makes the other import upwards.
    """
    from autoprobe.descriptors.structural import extract_structural_features

    per_instance = [
        assign_descriptors(
            instance, extract_structural_features(instance, mutating_tools=mutating_tools)
        )
        for instance in instances
    ]
    if not per_instance:
        return {}
    return {
        name: all(descriptors.get(name, False) for descriptors in per_instance)
        for name in per_instance[0]
    }


__all__ = ["RULES", "active", "assign_descriptors", "family_descriptors", "justify"]
