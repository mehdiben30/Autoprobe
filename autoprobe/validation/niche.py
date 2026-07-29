"""10.5 Niche: recompute the descriptors, independently of whoever proposed them.

The family arrives carrying `semantic_descriptors`. This stage ignores them and
derives them again from the instances with the frozen Phase 5 rules, then requires
the two to agree.

Without this, a generator could place itself anywhere on the map simply by
asserting it. Coverage would then measure what the scientist claimed rather than
what the tasks do -- and the claim is exactly the thing under test.
"""

from autoprobe.descriptors.semantic import family_descriptors
from autoprobe.schemas.archive import NicheCatalog
from autoprobe.schemas.task import TaskFamily
from autoprobe.validation.base import CheckResult

CHECK_NAME = "niche"


def recomputed_descriptors(family: TaskFamily) -> dict[str, bool]:
    return family_descriptors(family.instances)


def assign_niche(family: TaskFamily, niches: NicheCatalog) -> str | None:
    """The most specific feasible niche the *recomputed* descriptors satisfy."""
    descriptors = recomputed_descriptors(family)
    matches = [n for n in niches.niches if n.feasible and n.matches(descriptors)]
    if not matches:
        return None
    return max(matches, key=lambda niche: len(niche.required)).niche_id


def check_niche(
    family: TaskFamily, niches: NicheCatalog, target_niche_id: str | None = None
) -> CheckResult:
    reasons: list[str] = []
    computed = recomputed_descriptors(family)

    disagreements = sorted(
        name
        for name in set(computed) | set(family.semantic_descriptors)
        if bool(computed.get(name, False)) != bool(family.semantic_descriptors.get(name, False))
    )
    if disagreements:
        reasons.append(
            "the declared descriptors disagree with the measured ones for "
            + ", ".join(
                f"{name} (declared "
                f"{'YES' if family.semantic_descriptors.get(name) else 'NO'}, measured "
                f"{'YES' if computed.get(name) else 'NO'})"
                for name in disagreements
            )
        )

    niche_id = assign_niche(family, niches)
    if niche_id is None:
        active = sorted(name for name, value in computed.items() if value)
        reasons.append(
            f"the measured descriptors {active} match no feasible niche; "
            f"feasible niches are {niches.feasible_niche_ids}"
        )
    elif target_niche_id is not None and niche_id != target_niche_id:
        reasons.append(
            f"the family was targeted at {target_niche_id!r} but measures into {niche_id!r}"
        )

    return CheckResult.from_reasons(
        CHECK_NAME, reasons, niche_id=niche_id, measured_descriptors=computed
    )
