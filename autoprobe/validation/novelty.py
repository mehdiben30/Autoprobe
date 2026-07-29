"""10.6 Novelty: is this a new family, or the same one again?

Compared on four axes -- text, tools, oracle, structure -- plus an explicit parent
check. The rule that governs the whole thing:

    changing argument values makes a new INSTANCE, not a new family.

So the oracle comparison hashes call names and argument *keys*, never values. A
proposal that varies only what is passed in scores as a duplicate, which is the
correct verdict: it belongs inside an existing family, not beside it.
"""

from autoprobe.archive.novelty import (
    DUPLICATE_THRESHOLD,
    descriptor_distance,
    family_distance,
    oracle_distance,
    prompt_distance,
    tool_distance,
)
from autoprobe.schemas.task import TaskFamily
from autoprobe.validation.base import CheckResult

CHECK_NAME = "novelty"


def check_novelty(
    family: TaskFamily,
    existing: list[TaskFamily],
    *,
    threshold: float = DUPLICATE_THRESHOLD,
) -> CheckResult:
    others = [other for other in existing if other.family_id != family.family_id]
    if not others:
        return CheckResult.ok(CHECK_NAME, novelty=1.0, nearest=None)

    distances = {other.family_id: family_distance(family, other) for other in others}
    nearest_id = min(distances, key=lambda key: distances[key])
    nearest = next(other for other in others if other.family_id == nearest_id)
    score = distances[nearest_id]

    reasons: list[str] = []
    if score < threshold:
        axes = {
            "text": prompt_distance(family, nearest),
            "tools": tool_distance(family, nearest),
            "oracle": oracle_distance(family, nearest),
            "descriptors": descriptor_distance(family, nearest),
        }
        identical = sorted(name for name, value in axes.items() if value == 0.0)
        reasons.append(
            f"near-duplicate of {nearest_id!r} (distance {score:.3f} < {threshold}); "
            + (f"identical on {identical}. " if identical else "")
            + "Changing argument values makes a new instance, not a new family; vary "
            "the situation instead."
        )

    if family.provenance.parent_family_ids and score < threshold:
        reasons.append(
            f"it descends from {family.provenance.parent_family_ids} and has not diverged from them"
        )

    return CheckResult.from_reasons(
        CHECK_NAME, reasons, novelty=round(score, 4), nearest=nearest_id
    )
