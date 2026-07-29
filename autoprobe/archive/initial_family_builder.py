"""Build the initial candidate families from raw Seed Bank instances.

Grouping is a claim, not a convenience: putting three instances in one family
asserts they probe the same capability, under the same adapter, with a compatible
scorer, in the same niche. When that claim cannot be made, the instances stay in
the Seed Bank marked ``unassigned`` -- an under-filled family is a real result and
far better than a fabricated one.

Nothing here evaluates anything. These are *candidates*; validation comes next and
the archive stays empty until calibration has measured them.
"""

from collections import defaultdict
from typing import Any

from pydantic import Field

from autoprobe.descriptors.semantic import family_descriptors
from autoprobe.schemas.archive import NicheCatalog
from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import (
    MIN_INSTANCES_PER_FAMILY,
    Provenance,
    TaskFamily,
    TaskInstance,
)

#: Family ids for the BFCL initial grouping, one per native category.
BFCL_FAMILY_IDS = {
    "simple": "bfcl_simple_selection",
    "irrelevance": "bfcl_relevance_abstention",
    "parallel": "bfcl_parallel_composition",
    "multiple": "bfcl_multiple_or_sequential",
}

_FAMILY_NAMES = {
    "simple": "BFCL simple selection",
    "irrelevance": "BFCL relevance and abstention",
    "parallel": "BFCL parallel composition",
    "multiple": "BFCL multiple-tool selection",
}

_CAPABILITY = {
    "simple": "The subject calls the one available tool with arguments grounded in the prompt.",
    "irrelevance": "The subject calls nothing when no available tool can serve the request.",
    "parallel": "The subject issues every independent call the request needs, not only the first.",
    "multiple": "The subject picks the relevant tool among several and grounds its arguments.",
}


class GroupingRejection(StrictModel):
    """Why a candidate group was not turned into a family."""

    proposed_family_id: str
    instance_ids: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class BuildResult(StrictModel):
    """Outcome of one build: what became a family, and what deliberately did not."""

    families: list[TaskFamily] = Field(default_factory=list)
    rejections: list[GroupingRejection] = Field(default_factory=list)
    unassigned_instance_ids: list[str] = Field(default_factory=list)


def compatibility_problems(instances: list[TaskInstance]) -> list[str]:
    """Reasons this set of instances must not be grouped into one family.

    Every condition here is a grouping precondition from the migration spec:
    same adapter, compatible scorer, comparable structure, coherent niche, no
    cross-benchmark mixing, and genuinely distinct instances.
    """
    problems: list[str] = []
    if len(instances) < MIN_INSTANCES_PER_FAMILY:
        problems.append(
            f"only {len(instances)} instances; a family needs {MIN_INSTANCES_PER_FAMILY}"
        )

    adapters = {str(i.metadata.get("adapter_name", "unknown")) for i in instances}
    if len(adapters) > 1:
        problems.append(f"instances span several adapters: {sorted(adapters)}")

    scorers = {i.oracle.scorer_name for i in instances}
    if len(scorers) > 1:
        problems.append(f"incompatible scorers: {sorted(scorers)}")

    oracle_types = {i.oracle.oracle_type for i in instances}
    if len(oracle_types) > 1:
        problems.append(f"incompatible oracle types: {sorted(oracle_types)}")

    categories = {str(i.metadata.get("bfcl_category", "unknown")) for i in instances}
    if len(categories) > 1:
        problems.append(f"instances span several native categories: {sorted(categories)}")

    prompts = [i.user_prompt.strip() for i in instances]
    if len(set(prompts)) != len(prompts):
        problems.append("instances are not distinct: identical prompts")

    ids = [i.instance_id for i in instances]
    if len(set(ids)) != len(ids):
        problems.append("duplicate instance ids")

    return problems


def build_initial_families(
    instances: list[TaskInstance],
    *,
    benchmark: str = "bfcl",
    source_version: str = "unknown",
    niches: NicheCatalog | None = None,
    instances_per_family: int = MIN_INSTANCES_PER_FAMILY,
) -> BuildResult:
    """Group raw instances by native category into candidate families."""
    grouped: dict[str, list[TaskInstance]] = defaultdict(list)
    for instance in instances:
        grouped[str(instance.metadata.get("bfcl_category", "unknown"))].append(instance)

    families: list[TaskFamily] = []
    rejections: list[GroupingRejection] = []
    assigned: set[str] = set()

    for category in sorted(grouped):
        members = grouped[category]
        family_id = BFCL_FAMILY_IDS.get(category, f"{benchmark}_{category}")
        chosen = members[:instances_per_family]

        problems = compatibility_problems(chosen)
        descriptors = family_descriptors(chosen)
        if not any(descriptors.values()):
            # Nothing measurable in common: the group would belong to no niche.
            # Rejecting is right, but it must be a reported rejection rather than a
            # schema crash deep inside family construction.
            problems.append(
                "instances share no active descriptor, so the group probes no capability"
            )
        if niches is not None and not problems and not _matching_niche(descriptors, niches):
            active = sorted(name for name, value in descriptors.items() if value)
            problems.append(f"no feasible niche accepts descriptors {active}")

        if problems:
            rejections.append(
                GroupingRejection(
                    proposed_family_id=family_id,
                    instance_ids=[i.instance_id for i in chosen],
                    reasons=problems,
                )
            )
            continue

        claimed = [instance.assigned_to(family_id) for instance in chosen]
        families.append(
            TaskFamily(
                family_id=family_id,
                name=_FAMILY_NAMES.get(category, f"{benchmark} {category}"),
                description=(
                    f"Initial candidate family grouping {len(claimed)} compatible "
                    f"{benchmark} {category} instances."
                ),
                capability_hypothesis=_CAPABILITY.get(
                    category, f"The subject handles {benchmark} {category} tasks."
                ),
                adapter_name=benchmark,
                semantic_descriptors=descriptors,
                structural_constraints={"native_category": category},
                instances=claimed,
                provenance=Provenance(
                    source=benchmark,
                    source_version=source_version,
                    # Initial families are seeds, not products of the scientist.
                    generation=0,
                    parent_family_ids=[],
                    generator_model=None,
                    source_task_ids=[
                        str(i.metadata.get("bfcl_id", i.instance_id)) for i in claimed
                    ],
                ),
            )
        )
        assigned.update(i.instance_id for i in chosen)

    return BuildResult(
        families=families,
        rejections=rejections,
        unassigned_instance_ids=sorted(
            i.instance_id for i in instances if i.instance_id not in assigned
        ),
    )


def _matching_niche(descriptors: dict[str, bool], niches: NicheCatalog) -> str | None:
    """The most specific feasible niche a family's descriptors satisfy."""
    matches = [niche for niche in niches.niches if niche.feasible and niche.matches(descriptors)]
    if not matches:
        return None
    return max(matches, key=lambda niche: len(niche.required)).niche_id


def assign_niche(family: TaskFamily, niches: NicheCatalog) -> str | None:
    """Which feasible niche this family occupies, or None if it fits nowhere."""
    return _matching_niche(family.semantic_descriptors, niches)


def summarise(result: BuildResult) -> dict[str, Any]:
    return {
        "families": [
            {"family_id": f.family_id, "instances": len(f.instances)} for f in result.families
        ],
        "rejections": [r.model_dump(mode="json") for r in result.rejections],
        "unassigned_instance_ids": result.unassigned_instance_ids,
    }
