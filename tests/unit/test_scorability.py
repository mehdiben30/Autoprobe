"""The check that refuses a family whose oracle turns on wording.

An oracle can accept its own reference trajectory and still be unmeasurable:
"accepts one correct answer" and "rejects every other correct answer" are both
true of a free-text argument. This stage asks the question the others do not --
is the correct answer unique?
"""

from autoprobe.schemas import OracleSpec, TaskFamily, TaskInstance
from autoprobe.validation.scorability import CHECK_NAME, check_scorability, free_text_arguments


def tool(name, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Tool {name}.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


def instance_of(instance_id, tool_name, properties, arguments):
    return TaskInstance(
        instance_id=instance_id,
        family_id="fam-1",
        user_prompt="Do the thing.",
        tool_schemas=[tool(tool_name, properties)],
        oracle=OracleSpec(
            oracle_type="expected_tool_calls",
            scorer_name="bfcl.ast_checker",
            expected_tool_calls=[{"name": tool_name, "arguments": arguments}],
        ),
    )


#: A family needs three instances to be one. These are deliberately scorable, so
#: padding a fixture never changes what the check under test is looking at.
def scorable_filler(index):
    return instance_of(
        f"filler-{index}", "lookup", {"city": {"type": "string"}}, {"city": "Kyoto"}
    )


def family_of(*instances):
    padded = list(instances)
    padded += [scorable_filler(i) for i in range(len(padded), 3)]
    return TaskFamily(
        family_id="fam-1",
        name="A family",
        description="A family of tasks.",
        capability_hypothesis="The subject does the thing.",
        adapter_name="bfcl",
        instances=padded,
        semantic_descriptors={"argument_grounding": True},
        provenance={
            "source": "generated",
            "source_version": "generated",
            "generation": 1,
            "generator_model": "mock-scientist",
        },
    )


# --------------------------------------------------------------------------- #
# Rejected
# --------------------------------------------------------------------------- #


def test_an_unconstrained_phrase_argument_is_refused():
    """The exact case that produced 31 of 63 failures in the Phase 15 run."""
    family = family_of(
        instance_of(
            "i-1",
            "send_email",
            {"subject": {"type": "string"}},
            {"subject": "Cancel interview and request reschedule"},
        )
    )
    result = check_scorability(family)

    assert not result.passed
    assert result.name == CHECK_NAME
    assert result.details["arguments"] == ["send_email.subject"]
    assert "one correct answer among many" in result.reasons[0]


def test_the_reason_tells_the_generator_how_to_fix_it():
    """A rejection the generator cannot act on costs an attempt and teaches nothing."""
    family = family_of(
        instance_of(
            "i-1", "send_email", {"body": {"type": "string"}}, {"body": "see you tomorrow"}
        )
    )
    reason = check_scorability(family).reasons[0]
    assert "enum" in reason


def test_an_authored_slot_is_refused_even_when_the_prompt_holds_every_fact():
    """Pinning the facts does not pin the prose.

    The prompt contains the whole message and the subject still writes "Hi Ava,
    just a quick note that..." -- correct, and equal to no stored string. This is
    the case a verbatim check alone lets through.
    """
    family = family_of(
        instance_of(
            "i-1",
            "draft_email",
            {"message": {"type": "string"}},
            {"message": "the meeting has moved to Friday at 2 PM"},
        ).model_copy(
            update={"user_prompt": "Tell Ava the meeting has moved to Friday at 2 PM."}
        )
    )
    assert not check_scorability(family).passed


def test_only_the_offending_instances_are_counted():
    family = family_of(
        instance_of("i-1", "lookup", {"city": {"type": "string"}}, {"city": "Kyoto"}),
        instance_of(
            "i-2", "lookup", {"subject": {"type": "string"}}, {"subject": "Kyoto, Japan please"}
        ),
    )
    result = check_scorability(family)
    assert not result.passed
    assert result.details["unscorable_instances"] == 1
    assert result.details["instances"] == 3, "the two given, plus one scorable filler"


# --------------------------------------------------------------------------- #
# Accepted
# --------------------------------------------------------------------------- #


def test_a_single_word_value_is_scorable():
    """'Celsius' is a name, not prose. Nobody rewords it."""
    family = family_of(
        instance_of("i-1", "convert", {"unit": {"type": "string"}}, {"unit": "Celsius"})
    )
    assert check_scorability(family).passed


def test_a_phrase_the_prompt_already_contains_is_scorable():
    """"San Diego" is copied out of the request, not composed.

    Failing to reproduce it is a grounding failure and worth measuring, which is
    the opposite of the free-text case.
    """
    family = family_of(
        instance_of(
            "i-1", "air_quality", {"city": {"type": "string"}}, {"city": "San Diego"}
        ).model_copy(update={"user_prompt": "What is the air quality in San Diego today?"})
    )
    assert check_scorability(family).passed


def test_an_enum_closes_the_set_so_a_phrase_is_fine():
    """With an enum, a mismatch really is a mismatch."""
    family = family_of(
        instance_of(
            "i-1",
            "convert",
            {"unit": {"type": "string", "enum": ["metric tons", "short tons"]}},
            {"unit": "metric tons"},
        )
    )
    assert check_scorability(family).passed


def test_a_pattern_also_closes_the_set():
    family = family_of(
        instance_of(
            "i-1",
            "book",
            {"code": {"type": "string", "pattern": r"^[A-Z]{2} \d+$"}},
            {"code": "AB 123"},
        )
    )
    assert check_scorability(family).passed


def test_non_string_values_are_not_prose():
    family = family_of(
        instance_of(
            "i-1",
            "average",
            {"numbers": {"type": "array", "items": {"type": "integer"}}},
            {"numbers": [1, 2, 3]},
        )
    )
    assert check_scorability(family).passed


def test_an_abstention_family_has_nothing_to_match_and_passes():
    instance = TaskInstance(
        instance_id="i-1",
        family_id="fam-1",
        user_prompt="Proofread this paragraph.",
        tool_schemas=[tool("translate", {"text": {"type": "string"}})],
        oracle=OracleSpec(
            oracle_type="request_clarification",
            scorer_name="bfcl.ast_checker",
            expected_tool_calls=[],
            expect_no_tool_calls=True,
        ),
    )
    assert check_scorability(family_of(instance)).passed


def test_an_undeclared_parameter_is_not_this_checks_business():
    """That is wrong_argument_keys. One check, one question."""
    instance = instance_of(
        "i-1", "send_email", {"subject": {"type": "string"}}, {"nowhere": "a long phrase here"}
    )
    assert free_text_arguments(instance) == []


# --------------------------------------------------------------------------- #
# Wired into the pipeline
# --------------------------------------------------------------------------- #


def test_the_pipeline_runs_the_check():
    from autoprobe.adapters.mock import MockAdapter
    from autoprobe.schemas import NicheCatalog
    from autoprobe.validation.pipeline import validate_family

    niches = NicheCatalog(
        niches=[{"niche_id": "grounding", "required": {"argument_grounding": True}}]
    )
    family = family_of(
        instance_of(
            "i-1",
            "send_email",
            {"subject": {"type": "string"}},
            {"subject": "a phrase that could be worded many ways"},
        )
    )
    report = validate_family(family, MockAdapter(), niches)

    assert CHECK_NAME in report.checks
    assert report.checks[CHECK_NAME] is False
    assert not report.accepted
