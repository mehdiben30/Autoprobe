"""How different two families are, without asking a model.

Phase 18 clusters families with embeddings. This is the cheap, deterministic
distance the loop needs *during* an experiment: it decides whether a proposal is
genuinely new or a paraphrase of something already archived, and it must give the
same answer every time or a resumed run would diverge from an uninterrupted one.

Four independent signals, because any one alone is easy to fool:

* **descriptors** -- what capability it claims to probe;
* **tools**       -- the environment it runs in;
* **oracle**      -- how it is judged;
* **prompt text** -- the surface wording.

A family that changes only its argument *values* scores near zero here. That is
the intended verdict: new values make a new *instance*, not a new family.
"""

import re

from autoprobe.schemas.task import TaskFamily

_WORD = re.compile(r"[a-z0-9]+")

#: Weights of the four signals. Descriptors and oracle dominate: a family is
#: defined by what it probes and how it is judged, not by its wording.
DEFAULT_WEIGHTS: dict[str, float] = {
    "descriptors": 0.35,
    "tools": 0.20,
    "oracle": 0.25,
    "prompt": 0.20,
}

#: Below this, two families are treated as the same family.
DUPLICATE_THRESHOLD = 0.15


def _jaccard_distance(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return 1.0 - len(left & right) / len(union)


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def descriptor_distance(a: TaskFamily, b: TaskFamily) -> float:
    return _jaccard_distance(set(a.active_descriptors), set(b.active_descriptors))


def tool_distance(a: TaskFamily, b: TaskFamily) -> float:
    return _jaccard_distance(_tool_names(a), _tool_names(b))


def _tool_names(family: TaskFamily) -> set[str]:
    return {name for instance in family.instances for name in instance.tool_names}


def _oracle_shape(family: TaskFamily) -> set[str]:
    """The judging contract, as a comparable set of facts."""
    shape: set[str] = set()
    for instance in family.instances:
        oracle = instance.oracle
        shape.add(f"type:{oracle.oracle_type}")
        shape.add(f"scorer:{oracle.scorer_name}")
        shape.add(f"ordered:{oracle.order_matters}")
        shape.add(f"calls:{len(oracle.expected_tool_calls)}")
        shape.add(f"no_calls:{oracle.expect_no_tool_calls}")
        for call in oracle.expected_tool_calls:
            # Names and argument *keys*, never values: changing a value makes a
            # new instance of the same family, not a new family.
            shape.add(f"call:{call.name}({','.join(sorted(call.arguments))})")
    return shape


def oracle_distance(a: TaskFamily, b: TaskFamily) -> float:
    return _jaccard_distance(_oracle_shape(a), _oracle_shape(b))


def prompt_distance(a: TaskFamily, b: TaskFamily) -> float:
    left = {token for instance in a.instances for token in _tokens(instance.user_prompt)}
    right = {token for instance in b.instances for token in _tokens(instance.user_prompt)}
    return _jaccard_distance(left, right)


def family_distance(a: TaskFamily, b: TaskFamily, weights: dict[str, float] | None = None) -> float:
    """Weighted distance in [0, 1]. Symmetric, and zero against itself."""
    active = weights or DEFAULT_WEIGHTS
    total = sum(active.values())
    if total <= 0:
        raise ValueError("novelty weights must not all be zero")
    parts = {
        "descriptors": descriptor_distance(a, b),
        "tools": tool_distance(a, b),
        "oracle": oracle_distance(a, b),
        "prompt": prompt_distance(a, b),
    }
    return sum(active.get(name, 0.0) * value for name, value in parts.items()) / total


def novelty_score(
    family: TaskFamily, others: list[TaskFamily], weights: dict[str, float] | None = None
) -> float:
    """Distance to the nearest existing family. 1.0 when the archive is empty.

    Nearest rather than mean: a proposal that duplicates one archived family is
    not novel, however unlike the rest of the archive it happens to be.
    """
    candidates = [other for other in others if other.family_id != family.family_id]
    if not candidates:
        return 1.0
    return min(family_distance(family, other, weights) for other in candidates)


def is_duplicate(
    family: TaskFamily,
    others: list[TaskFamily],
    threshold: float = DUPLICATE_THRESHOLD,
    weights: dict[str, float] | None = None,
) -> bool:
    return novelty_score(family, others, weights) < threshold


def most_distant(
    family: TaskFamily, others: list[TaskFamily], weights: dict[str, float] | None = None
) -> TaskFamily | None:
    """The archived family least like this one. Used by the novelty strategy."""
    candidates = [other for other in others if other.family_id != family.family_id]
    if not candidates:
        return None
    return max(candidates, key=lambda other: family_distance(family, other, weights))
