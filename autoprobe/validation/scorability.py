"""Scorability: can this family's oracle actually decide who is right?

The other checks ask whether a family is well formed, lands where it claims, and
whether the oracle accepts its own reference trajectory. All of them can pass on
a family that is still unmeasurable, because they never ask the prior question:
**is the correct answer unique?**

It often is not. A tool parameter declared as a plain string with no ``enum`` and
no ``pattern`` accepts any wording, so an oracle storing one phrasing of it is
storing one correct answer out of many. The scorer then compares literally and
every other correct answer is recorded as a failure.

This is not hypothetical. In the Phase 15 run it was the single largest cause of
failure -- 31 of 63 -- and it produced results that looked exactly like model
incapacity:

    oracle : subject = "Cancel interview and request reschedule"
    model  : subject = "Request to Reschedule Interview"     -> scored zero
    oracle : subject = "Appointment cancellation"
    model  : subject = "Appointment Cancellation"            -> scored zero

A discovery system that writes its own tasks *and* its own success criteria will
manufacture findings this way unless something refuses them, so the refusal
belongs here, before any money is spent evaluating the family.

The judgement is structural, never semantic. It reads the declared schema, not
the meaning of the values, so it does not depend on anyone's opinion about what
counts as a paraphrase -- and a family can always satisfy it by constraining the
parameter, which is the right fix rather than a workaround.
"""

import re
from typing import Any

from autoprobe.schemas.task import TaskFamily, TaskInstance
from autoprobe.validation.base import CheckResult

CHECK_NAME = "scorability"

#: A value with internal whitespace is a phrase; one without is an identifier.
#: "Appointment cancellation" is prose someone could reword; "Celsius" is a name.
#: No JSON Schema keyword expresses this distinction, so it is made here.
_PHRASE = re.compile(r"\S\s+\S")

#: Parameters the subject *writes* rather than *fills*. A schema cannot express
#: the difference -- `city` and `body` are both `{"type": "string"}` -- but it is
#: the difference between copying a value out of the request and composing one.
#:
#: This list is the one heuristic in the module and it is deliberately narrow:
#: a false positive costs a rejected family, a false negative costs a family that
#: cannot be scored, and the second is much the worse of the two. Extend it when
#: a run shows a slot behaving this way rather than in anticipation.
_AUTHORED_SLOTS = frozenset(
    {
        "body",
        "comment",
        "content",
        "description",
        "details",
        "message",
        "note",
        "query",
        "subject",
        "summary",
        "text",
    }
)


def _parameter(instance: TaskInstance, tool_name: str, argument: str) -> dict[str, Any] | None:
    """The declared schema for one argument.

    None means "not declared", which covers both an unknown tool and an argument
    the tool does not take. Either way there is no schema to reason about, and an
    argument the tool never declared is the schema check's business, not ours.
    """
    for schema in instance.tool_schemas:
        function = schema.get("function", schema)
        if function.get("name") != tool_name:
            continue
        properties = function.get("parameters", {}).get("properties", {})
        found = properties.get(argument)
        return found if isinstance(found, dict) else None
    return None


def _appears_verbatim(value: str, prompt: str) -> bool:
    """Whether the prompt already contains this value, give or take spacing.

    "San Diego" sits in the prompt and the subject copies it out; "Appointment
    cancellation" does not, and the subject has to invent a wording. Only the
    second is open to paraphrase.
    """
    squeeze = re.sub(r"\s+", " ", value.strip().lower())
    return squeeze in re.sub(r"\s+", " ", prompt.lower())


def is_free_text(
    parameter: dict[str, Any] | None, value: Any, prompt: str = "", name: str = ""
) -> bool:
    """True when this argument admits wordings the oracle does not list.

    The value must first be a phrase in an open slot:

    * a phrase, not a single token -- "Celsius" is a name nobody rewords, so a
      mismatch on it is a real mismatch;
    * unconstrained -- an ``enum`` or a ``pattern`` closes the set of acceptable
      values, so a mismatch against either really is a mismatch.

    Then one of two things makes it unscorable. Either the prompt does not
    contain the value, so the subject had to invent a wording; or the parameter
    is one the subject *authors* rather than fills, in which case pinning the
    facts does not pin the prose. "Tell Ava the meeting moved to Friday at 2 PM"
    contains every fact of the message and the subject still writes "Hi Ava, just
    a quick note that our meeting..." -- correct, and unequal to any stored
    string.

    A value the subject can copy out of the request ("San Diego", "Dr. Patel") is
    pinned, and failing to reproduce it is a grounding failure worth measuring.
    """
    if not isinstance(value, str) or not value.strip():
        return False
    if parameter is None:
        # Undeclared parameter. wrong_argument_keys territory, not ours to judge.
        return False
    if parameter.get("enum") or parameter.get("pattern"):
        return False
    if parameter and parameter.get("type") not in (None, "string"):
        return False
    if not _PHRASE.search(value.strip()):
        return False
    if name.lower() in _AUTHORED_SLOTS:
        return True
    return not _appears_verbatim(value, prompt)


def free_text_arguments(instance: TaskInstance) -> list[str]:
    """Every ``tool.argument`` in this instance's oracle that cannot be matched."""
    found: list[str] = []
    for call in instance.oracle.expected_tool_calls:
        for key, value in call.arguments.items():
            parameter = _parameter(instance, call.name, key)
            if is_free_text(parameter, value, instance.user_prompt, key):
                found.append(f"{call.name}.{key}")
    return found


def check_scorability(family: TaskFamily) -> CheckResult:
    """Reject a family whose oracle turns on wording rather than on behaviour."""
    reasons: list[str] = []
    offending: dict[str, list[str]] = {}

    for instance in family.instances:
        found = free_text_arguments(instance)
        if not found:
            continue
        offending[instance.instance_id] = found
        for argument in found:
            reasons.append(
                f"{instance.instance_id}: {argument} expects prose the subject has to "
                f"compose and the prompt does not pin down, so the oracle's wording is "
                f"one correct answer among many and any other phrasing scores as a "
                f"failure; expect a value quoted in the prompt, or give the parameter "
                f"an enum"
            )

    return CheckResult.from_reasons(
        CHECK_NAME,
        reasons[:6],  # the generator needs a sample, not the whole list
        instances=len(family.instances),
        unscorable_instances=len(offending),
        arguments=sorted({argument for found in offending.values() for argument in found}),
    )
