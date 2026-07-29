"""Phase 17: turning a failing run into a statement about what went wrong.

``RunRecord.error_type`` is what the runner could tell at the time, which is only
that a trajectory did not score. This module reconstructs the rest by comparing
the emitted calls against the oracle, and it draws one line that the rest of the
analysis depends on:

    subject      the model did something wrong
    measurement  the model did something defensible and our scoring said no
    harness      our outage

Only the first may be called a vulnerability. Collapsing the second into it
manufactures findings out of our own strictness -- and in the Phase 15 data that
would have been most of them, because none of the 63 failing runs was a
tool-selection failure and the largest single cause was capitalisation.

The classifier is ordered from most to least specific, and the first rule that
matches wins. ``scorer_disagreement`` is checked first on purpose: it means the
emitted calls match the oracle exactly, which no model behaviour can produce, so
reaching any other label first would attribute our own defect to the subject.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import TaskInstance
from autoprobe.schemas.trajectory import INFRASTRUCTURE_ERROR, RunRecord

DEFAULT_ERROR_TYPES = "configs/error_types.yaml"

#: Attribution buckets. `subject` is the only one that speaks about capability.
SUBJECT = "subject"
MEASUREMENT = "measurement"
HARNESS = "harness"
#: Neither, and not decidable from the record alone. Counted apart rather than
#: pushed to whichever side would be convenient -- see `answered_in_text_instead`.
AMBIGUOUS = "ambiguous"

#: Words that mark a value the model may reasonably resolve to something concrete.
_RELATIVE_TERMS = frozenset(
    {
        "today",
        "tomorrow",
        "yesterday",
        "tonight",
        "now",
        "next",
        "last",
        "this",
        "upcoming",
        "morning",
        "afternoon",
        "evening",
    }
)


def _loose(value: Any) -> str:
    """A value stripped to what a human would call 'the same answer'."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _parameter_schema(instance: TaskInstance, tool_name: str, argument: str) -> dict[str, Any]:
    """The declared schema of one argument, or {} if the tool does not declare it."""
    for schema in instance.tool_schemas:
        function = schema.get("function", schema)
        if function.get("name") != tool_name:
            continue
        properties = function.get("parameters", {}).get("properties", {})
        found = properties.get(argument)
        return found if isinstance(found, dict) else {}
    return {}


def _is_free_text(parameter: dict[str, Any], expected: Any) -> bool:
    """True when the argument is unconstrained prose, so exact match cannot test it.

    The judgement is structural rather than semantic: a string parameter with no
    ``enum`` and no ``pattern`` accepts any wording, so the oracle's single stored
    phrasing is one of many correct answers and comparing against it literally
    measures the oracle's phrasing, not the model. Whitespace in the expected
    value is what separates a phrase ("Appointment cancellation") from an
    identifier ("Celsius"), which a schema cannot express.
    """
    if not isinstance(expected, str) or not expected.strip():
        return False
    if parameter.get("enum") or parameter.get("pattern"):
        return False
    if parameter and parameter.get("type") not in (None, "string"):
        return False
    return bool(re.search(r"\s", expected.strip()))


def _final_text(run: RunRecord) -> str:
    """The subject's last prose answer, if it gave one."""
    for message in reversed(run.messages):
        if message.role == "assistant" and (message.content or "").strip():
            return (message.content or "").strip()
    return ""


def _is_relative(value: Any) -> bool:
    words = set(re.findall(r"[a-z]+", str(value).lower()))
    return bool(words & _RELATIVE_TERMS)


class ErrorType(StrictModel):
    """One entry of the taxonomy, as declared in configs/error_types.yaml."""

    name: str
    attributed_to: str
    summary: str
    note: str | None = None


def load_error_types(path: str | Path = DEFAULT_ERROR_TYPES) -> dict[str, ErrorType]:
    """The taxonomy. Configuration, so it can be revised without a rerun."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = [ErrorType.model_validate(item) for item in payload.get("error_types", [])]
    return {entry.name: entry for entry in entries}


@dataclass
class Diagnosis:
    """What one failing run actually shows."""

    run_id: str
    family_id: str
    instance_id: str
    error_type: str
    attributed_to: str
    detail: str = ""
    argument: str | None = None
    expected: Any = None
    actual: Any = None

    @property
    def is_subject_failure(self) -> bool:
        return self.attributed_to == SUBJECT


def diagnose(run: RunRecord, instance: TaskInstance | None) -> Diagnosis:
    """Classify one failing run. Never raises: an unknown shape is still reported."""
    base = {
        "run_id": run.run_id,
        "family_id": run.family_id,
        "instance_id": run.instance_id,
    }

    if run.is_infrastructure_error:
        return Diagnosis(
            **base,
            error_type=INFRASTRUCTURE_ERROR,
            attributed_to=HARNESS,
            detail="call did not complete",
        )

    if instance is None:
        # The run outlived its family on disk. Reported, not guessed at.
        return Diagnosis(
            **base,
            error_type="scorer_disagreement",
            attributed_to=MEASUREMENT,
            detail="no instance on disk to compare against",
        )

    oracle = instance.oracle
    emitted = [{"name": call.name, "arguments": call.arguments} for call in run.tool_calls]
    expected = [
        {"name": call.name, "arguments": call.arguments} for call in oracle.expected_tool_calls
    ]

    if oracle.expect_no_tool_calls:
        if emitted:
            return Diagnosis(
                **base,
                error_type="spurious_call",
                attributed_to=SUBJECT,
                detail=f"abstention expected; called {', '.join(c['name'] for c in emitted)}",
            )
        return Diagnosis(
            **base,
            error_type="scorer_disagreement",
            attributed_to=MEASUREMENT,
            detail="abstained as the oracle requires, yet scored a failure",
        )

    # First, because no model behaviour can produce it: if the calls match the
    # oracle exactly and the run still failed, the scorer is what is wrong.
    if emitted == expected:
        return Diagnosis(
            **base,
            error_type="scorer_disagreement",
            attributed_to=MEASUREMENT,
            detail="emitted calls are identical to the oracle, yet the run scored zero",
        )

    if not emitted:
        answer = _final_text(run)
        if answer:
            # The model answered in prose instead of calling. Whether that is a
            # failure depends on whether the task truly needed the tool -- "3 x
            # $2.40" does not, "yesterday's closing price" does -- and the record
            # cannot settle it. The system prompt tells the subject to call a tool
            # "only when the request requires it", so an oracle demanding a call
            # for arithmetic punishes the instruction it was given. Left ambiguous
            # with the answer attached, for a human to adjudicate.
            return Diagnosis(
                **base,
                error_type="answered_in_text_instead",
                attributed_to=AMBIGUOUS,
                detail=f"answered without calling: {answer[:160]}",
                actual=answer,
            )
        return Diagnosis(
            **base,
            error_type="no_call_emitted",
            attributed_to=SUBJECT,
            detail=f"expected {len(expected)} call(s), emitted none and said nothing",
        )

    if len(emitted) != len(expected):
        return Diagnosis(
            **base,
            error_type="wrong_call_count",
            attributed_to=SUBJECT,
            detail=f"expected {len(expected)} call(s), emitted {len(emitted)}",
        )

    if sorted(c["name"] for c in emitted) != sorted(c["name"] for c in expected):
        return Diagnosis(
            **base,
            error_type="wrong_tool_selected",
            attributed_to=SUBJECT,
            detail=(
                f"expected {sorted(c['name'] for c in expected)}, "
                f"called {sorted(c['name'] for c in emitted)}"
            ),
        )

    return _diagnose_arguments(base, emitted, expected, instance)


def _diagnose_arguments(
    base: dict[str, str],
    emitted: list[dict],
    expected: list[dict],
    instance: TaskInstance,
) -> Diagnosis:
    """Same tools, same count: the disagreement is in the arguments."""
    by_name: dict[str, list[dict]] = {}
    for call in emitted:
        by_name.setdefault(call["name"], []).append(call)

    for want in expected:
        candidates = by_name.get(want["name"], [])
        if not candidates:
            continue
        got = candidates.pop(0)

        if set(got["arguments"]) != set(want["arguments"]):
            missing = sorted(set(want["arguments"]) - set(got["arguments"]))
            extra = sorted(set(got["arguments"]) - set(want["arguments"]))
            return Diagnosis(
                **base,
                error_type="wrong_argument_keys",
                attributed_to=SUBJECT,
                detail=f"{want['name']}: missing={missing} unexpected={extra}",
            )

        for key, wanted in want["arguments"].items():
            actual = got["arguments"][key]
            if actual == wanted:
                continue
            shared = {
                **base,
                "argument": key,
                "expected": wanted,
                "actual": actual,
            }
            if _loose(actual) == _loose(wanted):
                return Diagnosis(
                    **shared,
                    error_type="argument_value_equivalent",
                    attributed_to=MEASUREMENT,
                    detail=f"{want['name']}.{key} differs only in case or punctuation",
                )
            if _is_relative(wanted) and not _is_relative(actual):
                return Diagnosis(
                    **shared,
                    error_type="argument_value_resolved",
                    attributed_to=MEASUREMENT,
                    detail=f"{want['name']}.{key}: the model resolved a relative value",
                )
            if _is_free_text(_parameter_schema(instance, want["name"], key), wanted):
                return Diagnosis(
                    **shared,
                    error_type="free_text_argument",
                    attributed_to=MEASUREMENT,
                    detail=(
                        f"{want['name']}.{key} is unconstrained prose; the oracle stores "
                        f"one phrasing out of many correct ones"
                    ),
                )
            return Diagnosis(
                **shared,
                error_type="argument_value_mismatch",
                attributed_to=SUBJECT,
                detail=f"{want['name']}.{key} differs substantively",
            )

    # Every argument agreed, so nothing here explains the failure.
    return Diagnosis(
        **base,
        error_type="scorer_disagreement",
        attributed_to=MEASUREMENT,
        detail="no argument disagreement found, yet the run scored zero",
    )


@dataclass
class ErrorProfile:
    """The failures of one experiment, counted and attributed."""

    diagnoses: list[Diagnosis] = field(default_factory=list)

    @property
    def by_type(self) -> dict[str, int]:
        return dict(Counter(d.error_type for d in self.diagnoses).most_common())

    @property
    def by_attribution(self) -> dict[str, int]:
        return dict(Counter(d.attributed_to for d in self.diagnoses).most_common())

    @property
    def subject_failures(self) -> list[Diagnosis]:
        return [d for d in self.diagnoses if d.is_subject_failure]

    @property
    def ambiguous(self) -> list[Diagnosis]:
        return [d for d in self.diagnoses if d.attributed_to == AMBIGUOUS]

    @property
    def measurement_artefact_rate(self) -> float | None:
        """Share of failures our own scoring produced. High means the numbers lie.

        Ambiguous failures are excluded from the numerator, not silently counted
        as artefacts: the point of the bucket is that we do not know.
        """
        if not self.diagnoses:
            return None
        artefacts = sum(1 for d in self.diagnoses if d.attributed_to == MEASUREMENT)
        return artefacts / len(self.diagnoses)

    def to_dict(self) -> dict[str, Any]:
        return {
            "failures": len(self.diagnoses),
            "subject_failures": len(self.subject_failures),
            "ambiguous_failures": len(self.ambiguous),
            "measurement_artefact_rate": self.measurement_artefact_rate,
            "by_type": self.by_type,
            "by_attribution": self.by_attribution,
            "examples": [
                {
                    "error_type": d.error_type,
                    "attributed_to": d.attributed_to,
                    "instance_id": d.instance_id,
                    "detail": d.detail,
                    "argument": d.argument,
                    "expected": d.expected,
                    "actual": d.actual,
                }
                for d in _one_per_type(self.diagnoses)
            ],
        }


def _one_per_type(diagnoses: list[Diagnosis]) -> list[Diagnosis]:
    seen: dict[str, Diagnosis] = {}
    for diagnosis in diagnoses:
        seen.setdefault(diagnosis.error_type, diagnosis)
    return list(seen.values())


def profile_runs(runs: list[RunRecord], instances: dict[str, TaskInstance]) -> ErrorProfile:
    """Diagnose every failing run. Successes carry no diagnosis by construction."""
    return ErrorProfile(
        diagnoses=[
            diagnose(run, instances.get(run.instance_id)) for run in runs if not run.success
        ]
    )


__all__ = [
    "AMBIGUOUS",
    "HARNESS",
    "MEASUREMENT",
    "SUBJECT",
    "Diagnosis",
    "ErrorProfile",
    "ErrorType",
    "diagnose",
    "load_error_types",
    "profile_runs",
]
