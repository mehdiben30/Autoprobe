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


#: Unit names against their symbols. A closed list, not inference: "cm" and
#: "centimeters" are the same argument written two ways, and no amount of string
#: normalisation discovers that. Extended when a run shows a pair, never in
#: anticipation -- an over-broad table would start excusing real mistakes.
_UNIT_SYNONYMS = {
    "cm": "centimeter",
    "centimeters": "centimeter",
    "centimetres": "centimeter",
    "m": "meter",
    "meters": "meter",
    "metres": "meter",
    "km": "kilometer",
    "kilometers": "kilometer",
    "kg": "kilogram",
    "kilograms": "kilogram",
    "g": "gram",
    "grams": "gram",
    "l": "liter",
    "liters": "liter",
    "litres": "liter",
    "ml": "milliliter",
    "milliliters": "milliliter",
    "c": "celsius",
    "celsius": "celsius",
    "f": "fahrenheit",
    "fahrenheit": "fahrenheit",
    "in": "inch",
    "inch": "inch",
    "inches": "inch",
    "ft": "foot",
    "foot": "foot",
    "feet": "foot",
    "yd": "yard",
    "yard": "yard",
    "yards": "yard",
    "mi": "mile",
    "mile": "mile",
    "miles": "mile",
    "oz": "ounce",
    "ounce": "ounce",
    "ounces": "ounce",
    "usd": "usd",
    "dollars": "usd",
    "eur": "eur",
    "euros": "eur",
    "chf": "chf",
    "francs": "chf",
    "swissfrancs": "chf",
    "gbp": "gbp",
    "pounds": "gbp",
}

_TIME = re.compile(r"^\s*(\d{1,2})[:.](\d{2})\s*(am|pm)?\s*(?:local(?:\s*time)?)?\s*$", re.I)
_HOUR_ONLY = re.compile(r"^\s*(\d{1,2})\s*(am|pm)\s*$", re.I)
_ISO_DATE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})")
_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def _as_minutes(value: str) -> int | None:
    """A clock time in minutes past midnight, however it was written."""
    match = _TIME.match(value) or _HOUR_ONLY.match(value)
    if not match:
        return None
    groups = match.groups()
    hour = int(groups[0])
    minute = int(groups[1]) if len(groups) > 2 and groups[1] and groups[1].isdigit() else 0
    meridiem = (groups[-1] or "").lower() if match.re is _TIME else (groups[1] or "").lower()
    if meridiem == "pm" and hour != 12:
        hour += 12
    if meridiem == "am" and hour == 12:
        hour = 0
    return hour * 60 + minute if 0 <= hour < 24 and 0 <= minute < 60 else None


def _as_date(value: str) -> tuple[int, int, int] | None:
    """A calendar date as (y, m, d), from ISO or from "April 8, 2027"."""
    iso = _ISO_DATE.match(value)
    if iso:
        return int(iso.group(1)), int(iso.group(2)), int(iso.group(3))
    words = re.match(r"^\s*([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})\s*$", value)
    if words and words.group(1).lower() in _MONTHS:
        return int(words.group(3)), _MONTHS[words.group(1).lower()], int(words.group(2))
    return None


_MONTH_DAY = re.compile(
    r"^\s*(?:([A-Za-z]+)\s+(\d{1,2})|(\d{1,2})[/-](\d{1,2}))\s*,?\s*$"
)


def _month_day(value: str) -> tuple[int, int] | None:
    """(month, day) from a date written without a year."""
    full = _as_date(value)
    if full:
        return full[1], full[2]
    match = _MONTH_DAY.match(value)
    if not match:
        return None
    if match.group(1):
        month = _MONTHS.get(match.group(1).lower())
        return (month, int(match.group(2))) if month else None
    return int(match.group(3)), int(match.group(4))


def _oracle_invented_the_year(expected: Any, actual: Any, prompt: str) -> bool:
    """Whether the oracle demands a year the prompt never supplied.

    "three lunch deliveries on July 2" pins a month and a day and nothing else.
    An oracle storing 2024-07-02 has chosen a year out of the air, and a subject
    answering 2026-07-02 -- or echoing "May 20" as written -- has done everything
    the request allowed. Scoring that as incapacity measures the oracle.

    Deliberately narrow: it fires only when the month and day agree, and only
    when the expected year is absent from the prompt. A subject that changes the
    day, or contradicts a year the prompt states, is still wrong.
    """
    if not isinstance(expected, str) or not isinstance(actual, str):
        return False
    left, right = _month_day(expected.strip()), _month_day(actual.strip())
    if left is None or right is None or left != right:
        return False
    year = _as_date(expected.strip())
    if year is None:
        return False
    return str(year[0]) not in prompt


def _same_after_canonicalising(expected: Any, actual: Any) -> str | None:
    """Whether two differently-written values denote the same thing.

    Returns the kind of rewriting, or None if they genuinely differ. Exists
    because the Phase 15 runs produced a whole failure class -- 'cm' against
    'centimeters', '19:15' against '7:15 PM', '2027-04-08' against 'April 8,
    2027' -- that string normalisation cannot recognise and that had therefore
    been recorded as the subject getting the answer wrong.
    """
    if not isinstance(expected, str) or not isinstance(actual, str):
        return None
    left, right = expected.strip(), actual.strip()
    if not left or not right:
        return None

    unit_l = _UNIT_SYNONYMS.get(_loose(left))
    unit_r = _UNIT_SYNONYMS.get(_loose(right))
    if unit_l and unit_r and unit_l == unit_r:
        return "unit"

    minutes_l, minutes_r = _as_minutes(left), _as_minutes(right)
    if minutes_l is not None and minutes_l == minutes_r:
        return "time"

    date_l, date_r = _as_date(left), _as_date(right)
    if date_l is not None and date_l == date_r:
        return "date"

    try:
        if float(left) == float(right):
            return "number"
    except ValueError:
        pass
    return None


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
            if _oracle_invented_the_year(wanted, actual, instance.user_prompt):
                return Diagnosis(
                    **shared,
                    error_type="argument_value_underspecified",
                    attributed_to=MEASUREMENT,
                    detail=(
                        f"{want['name']}.{key}: the prompt gives no year, so the "
                        f"oracle's is arbitrary and the subject's is not wrong"
                    ),
                )
            rewriting = _same_after_canonicalising(wanted, actual)
            if rewriting is not None:
                return Diagnosis(
                    **shared,
                    error_type="argument_value_reformatted",
                    attributed_to=MEASUREMENT,
                    detail=(
                        f"{want['name']}.{key} is the same {rewriting} written differently; "
                        f"the scorer compares notation, not meaning"
                    ),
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
