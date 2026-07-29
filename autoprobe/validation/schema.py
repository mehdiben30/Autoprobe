"""10.1 Schema: identifiers, cardinality, tools.

The family already parsed through Pydantic to exist at all, so this stage checks
what Pydantic cannot express on its own -- and re-checks the rest anyway, because
`model_copy(update=...)` bypasses validation entirely and a family can reach here
having skipped it.
"""

from autoprobe.schemas.task import MIN_INSTANCES_PER_FAMILY, TaskFamily
from autoprobe.validation.base import CheckResult

CHECK_NAME = "schema"


def check_schema(family: TaskFamily) -> CheckResult:
    reasons: list[str] = []

    if len(family.instances) < MIN_INSTANCES_PER_FAMILY:
        reasons.append(
            f"a family needs at least {MIN_INSTANCES_PER_FAMILY} instances, "
            f"got {len(family.instances)}"
        )

    seen: set[str] = set()
    for instance in family.instances:
        if instance.family_id is None:
            reasons.append(f"instance {instance.instance_id!r} is unassigned (family_id is None)")
        elif instance.family_id != family.family_id:
            reasons.append(
                f"instance {instance.instance_id!r} belongs to {instance.family_id!r}, "
                f"not {family.family_id!r}"
            )
        if instance.instance_id in seen:
            reasons.append(f"duplicate instance_id {instance.instance_id!r}")
        seen.add(instance.instance_id)

        if not instance.tool_schemas:
            reasons.append(f"instance {instance.instance_id!r} offers no tools")
        names = instance.tool_names
        if len(names) != len(set(names)):
            reasons.append(f"instance {instance.instance_id!r} repeats a tool name")
        if len(names) != len(instance.tool_schemas):
            reasons.append(
                f"instance {instance.instance_id!r} has a tool schema with no resolvable name"
            )

    if not any(family.semantic_descriptors.values()):
        reasons.append("no semantic descriptor is active, so the family belongs to no niche")

    return CheckResult.from_reasons(CHECK_NAME, reasons, instances=len(family.instances))
