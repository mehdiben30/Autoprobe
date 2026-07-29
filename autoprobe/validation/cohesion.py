"""10.4 Cohesion: one capability, one adapter, one scorer, genuinely varied instances.

A family is a claim that its instances measure the same thing. If they differ in
capability, in scorer, or in anything other than the situation, then a pass rate
over them averages incomparable results and means nothing.

The confound check is the subtle one. Instances that all share a single tool name,
or whose prompts are near-identical, produce a family that looks like several
measurements of a capability but is really one measurement repeated -- and it will
report a confident pass rate either way.
"""

from autoprobe.schemas.task import TaskFamily
from autoprobe.validation.base import CheckResult

CHECK_NAME = "cohesion"

#: Above this Jaccard overlap on prompt tokens, two instances are the same situation.
MAX_PROMPT_OVERLAP = 0.8


def _tokens(text: str) -> set[str]:
    return {word for word in text.lower().split() if len(word) > 3}


def check_cohesion(family: TaskFamily) -> CheckResult:
    reasons: list[str] = []

    adapters = {family.adapter_name} | {
        str(instance.metadata.get("adapter_name", family.adapter_name))
        for instance in family.instances
    }
    if len(adapters) > 1:
        reasons.append(f"instances span several adapters: {sorted(adapters)}")

    scorers = {instance.oracle.scorer_name for instance in family.instances}
    if len(scorers) > 1:
        reasons.append(f"instances use incompatible scorers: {sorted(scorers)}")

    oracle_types = {instance.oracle.oracle_type for instance in family.instances}
    if len(oracle_types) > 1:
        reasons.append(f"instances use different oracle types: {sorted(oracle_types)}")

    prompts = [instance.user_prompt.strip() for instance in family.instances]
    if len(set(prompts)) != len(prompts):
        reasons.append("two instances share an identical prompt")

    reasons.extend(_overlap_reasons(family))

    if len(family.instances) > 1:
        tool_sets = [frozenset(instance.tool_names) for instance in family.instances]
        if len(set(tool_sets)) == 1 and len(tool_sets[0]) == 1:
            reasons.append(
                "every instance offers the same single tool, so the family varies "
                "nothing but the argument values; that is one situation, not several"
            )

    return CheckResult.from_reasons(
        CHECK_NAME, reasons, scorers=sorted(scorers), adapters=sorted(adapters)
    )


def _overlap_reasons(family: TaskFamily) -> list[str]:
    reasons: list[str] = []
    instances = family.instances
    for left in range(len(instances)):
        for right in range(left + 1, len(instances)):
            a, b = _tokens(instances[left].user_prompt), _tokens(instances[right].user_prompt)
            union = a | b
            if not union:
                continue
            overlap = len(a & b) / len(union)
            if overlap > MAX_PROMPT_OVERLAP:
                reasons.append(
                    f"{instances[left].instance_id} and {instances[right].instance_id} "
                    f"are {overlap:.0%} identical in wording; they are paraphrases, "
                    f"not different situations"
                )
    return reasons
