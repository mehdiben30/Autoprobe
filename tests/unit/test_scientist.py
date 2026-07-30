"""Phase 9 tests: the scientist, driven entirely by MockModelClient. No network."""

import json
from pathlib import Path

import pytest

from autoprobe.evaluation import MockModelClient
from autoprobe.generation import (
    FamilyProposal,
    ProposalRejected,
    Scientist,
    ScientistRequest,
    build_family,
    niche_mismatch,
    strict_json_schema,
)
from autoprobe.schemas import NicheCatalog, NicheSpec

NICHES = NicheCatalog.from_yaml(Path(__file__).resolve().parents[2] / "configs" / "niches.yaml")
SELECTION = NICHES.get("selection_grounding_many_distractors")
ABSTENTION = NICHES.get("abstention_no_tool")


def tool(name, params=("city",)):
    properties = {p: {"type": "string", "description": p} for p in params}
    return {
        "name": name,
        "description": f"Tool {name}.",
        "parameters_json": json.dumps(
            {"type": "object", "properties": properties, "required": list(params)}
        ),
    }


def instance(prompt, target="lookup_weather", value="Lisbon", distractors=3, no_call=False):
    tools = [tool(target)] + [tool(f"unrelated_{i}") for i in range(distractors)]
    payload = {"user_prompt": prompt, "tools": tools, "expect_no_tool_calls": no_call}
    payload["expected_calls"] = (
        [] if no_call else [{"name": target, "arguments_json": json.dumps({"city": value})}]
    )
    return payload


def proposal(n=5, **overrides):
    cities = ["Lisbon", "Oslo", "Cairo", "Lima", "Perth", "Dakar"]
    payload = {
        "name": "Selection under distraction",
        "description": "Pick the weather tool among several irrelevant ones.",
        "capability_hypothesis": "The subject selects the relevant tool despite distractors.",
        "instances": [
            instance(f"What is the weather in {c} right now?", value=c) for c in cities[:n]
        ],
    }
    payload.update(overrides)
    return payload


def scientist(responses, **kwargs):
    client = MockModelClient(model_name="mock-scientist", structured_responses=responses)
    return Scientist(
        client,
        adapter_name="bfcl",
        scorer_name="bfcl.ast_checker",
        strategy="acquisition",
        **kwargs,
    )


def request(niche=SELECTION, **kwargs):
    return ScientistRequest(target_niche=niche, **kwargs)


OK_CRITIQUE = {"verdict": "ok", "problems": [], "revised": None}


# --------------------------------------------------------------------------- #
# The happy path
# --------------------------------------------------------------------------- #


def test_a_valid_proposal_becomes_a_family():
    result = scientist([proposal(), OK_CRITIQUE]).generate(request())
    assert result.accepted
    family = result.family
    assert len(family.instances) == 5
    assert family.adapter_name == "bfcl"
    assert family.validation_status == "pending", "the scientist never self-validates"
    assert result.attempts == 1


def test_the_family_lands_in_the_requested_niche():
    result = scientist([proposal(), OK_CRITIQUE]).generate(request())
    assert SELECTION.matches(result.family.semantic_descriptors)
    assert niche_mismatch(result.family, SELECTION) is None


def test_provenance_records_the_lineage(make_family):
    parent = make_family(family_id="seed-1")
    result = scientist([proposal(), OK_CRITIQUE]).generate(request(parent_families=[parent]))
    provenance = result.family.provenance
    assert provenance.source == "generated"
    assert provenance.generation == 1
    assert provenance.parent_family_ids == ["seed-1"]
    assert provenance.generator_model == "mock-scientist"
    assert provenance.strategy == "acquisition"


def test_descriptors_are_recomputed_not_taken_from_the_model():
    """A scientist that could declare its niche could claim any coverage it liked."""
    result = scientist([proposal(), OK_CRITIQUE]).generate(request())
    descriptors = result.family.semantic_descriptors
    assert descriptors["many_distractors"] is True, "3 irrelevant tools were offered"
    assert descriptors["tool_selection"] is True
    assert descriptors["parallel_composition"] is False
    # The proposal schema has no field the model could have used to assert these.
    assert "semantic_descriptors" not in FamilyProposal.model_fields


# --------------------------------------------------------------------------- #
# Rejections, each with reusable feedback
# --------------------------------------------------------------------------- #


def test_invalid_json_is_rejected_and_retried():
    good = proposal()
    result = scientist([{"nonsense": True}, good, OK_CRITIQUE]).generate(request())
    assert result.accepted
    assert result.attempts == 2
    assert "malformed proposal" in result.rejection_reasons[0]


def test_too_few_instances_is_rejected():
    result = scientist([proposal(n=2), OK_CRITIQUE] * 3).generate(request())
    assert not result.accepted
    assert any("2 instances" in reason for reason in result.rejection_reasons)


def test_paraphrased_instances_are_rejected():
    """Repeating a prompt verbatim makes one situation, not five."""
    repeated = proposal()
    repeated["instances"] = [instance("Identical prompt.", value="X") for _ in range(5)]
    result = scientist([repeated, OK_CRITIQUE] * 3).generate(request())
    assert not result.accepted
    assert any("distinct" in reason for reason in result.rejection_reasons)


def test_a_family_missing_its_niche_is_rejected_with_the_difference():
    """Asked for heavy distraction, produced none."""
    thin = proposal()
    thin["instances"] = [
        instance(f"Weather in {c}?", value=c, distractors=0)
        for c in ("Rome", "Kyiv", "Doha", "Bern", "Sofia")
    ]
    result = scientist([thin, OK_CRITIQUE] * 3).generate(request())
    assert not result.accepted
    reason = result.rejection_reasons[0]
    assert "does not land in selection_grounding_many_distractors" in reason
    assert "many_distractors should be YES but measured NO" in reason


def test_a_call_to_an_unoffered_tool_is_rejected():
    broken = proposal()
    broken["instances"][0]["expected_calls"] = [{"name": "not_offered", "arguments_json": "{}"}]
    result = scientist([broken, OK_CRITIQUE] * 3).generate(request())
    assert not result.accepted
    assert any("does not offer" in reason for reason in result.rejection_reasons)


def test_an_unscorable_instance_is_rejected():
    """Neither expected calls nor an abstention flag: nothing could be scored."""
    empty = proposal()
    empty["instances"][0]["expected_calls"] = []
    result = scientist([empty, OK_CRITIQUE] * 3).generate(request())
    assert not result.accepted


def test_malformed_argument_json_is_rejected_with_the_reason():
    broken = proposal()
    broken["instances"][0]["expected_calls"][0]["arguments_json"] = "{not json"
    result = scientist([broken, OK_CRITIQUE] * 3).generate(request())
    assert not result.accepted
    assert any("not valid JSON" in reason for reason in result.rejection_reasons)


def test_a_near_duplicate_of_a_parent_is_rejected():
    first = scientist([proposal(), OK_CRITIQUE]).generate(request())
    assert first.accepted
    again = scientist([proposal(), OK_CRITIQUE] * 3).generate(
        request(parent_families=[first.family])
    )
    assert not again.accepted
    assert any("near-duplicate" in reason for reason in again.rejection_reasons)


# --------------------------------------------------------------------------- #
# Retry behaviour
# --------------------------------------------------------------------------- #


def test_retries_are_bounded():
    result = scientist([proposal(n=2), OK_CRITIQUE] * 10, max_attempts=2).generate(request())
    assert not result.accepted
    assert result.attempts == 2
    assert len(result.rejection_reasons) == 2


def test_each_rejection_is_fed_into_the_next_prompt():
    """Retrying without saying what was wrong just buys the same mistake again."""
    client = MockModelClient(
        model_name="mock-scientist",
        structured_responses=[proposal(n=2), OK_CRITIQUE, proposal(), OK_CRITIQUE],
    )
    captured: list[str] = []
    original = client.complete_structured

    def spy(messages, schema, schema_name="response"):
        captured.append(messages[-1].content or "")
        return original(messages, schema, schema_name)

    client.complete_structured = spy
    result = Scientist(client, adapter_name="bfcl", scorer_name="bfcl.ast_checker").generate(
        request()
    )

    assert result.accepted
    second_generation_prompt = captured[2]
    assert "REJECTED" in second_generation_prompt
    assert "instances were produced" in second_generation_prompt


def test_prior_feedback_is_carried_into_the_first_attempt():
    client = MockModelClient(
        model_name="mock-scientist", structured_responses=[proposal(), OK_CRITIQUE]
    )
    captured: list[str] = []
    original = client.complete_structured

    def spy(messages, schema, schema_name="response"):
        captured.append(messages[-1].content or "")
        return original(messages, schema, schema_name)

    client.complete_structured = spy
    Scientist(client, adapter_name="bfcl", scorer_name="bfcl.ast_checker").generate(
        request(rejected_attempt_feedback=["an earlier family drifted to another niche"])
    )
    assert "drifted to another niche" in captured[0]


# --------------------------------------------------------------------------- #
# Self-critique
# --------------------------------------------------------------------------- #


def test_a_revision_replaces_the_candidate():
    bad = proposal(n=2)
    revision = {"verdict": "revise", "problems": ["only two instances"], "revised": proposal()}
    result = scientist([bad, revision]).generate(request())
    assert result.accepted
    assert result.critique_applied
    assert len(result.family.instances) == 5


def test_a_revision_still_goes_through_the_schema():
    """A critique cannot smuggle in a family the schema would reject."""
    revision = {
        "verdict": "revise",
        "problems": ["fixing"],
        "revised": proposal(n=2),  # still too few
    }
    result = scientist([proposal(n=2), revision] * 3).generate(request())
    assert not result.accepted


def test_an_unparseable_critique_leaves_the_candidate_intact():
    """A broken review is no reason to discard a candidate the schema accepted."""
    result = scientist([proposal(), {"garbage": 1}]).generate(request())
    assert result.accepted
    assert not result.critique_applied


def test_critique_can_be_disabled():
    result = scientist([proposal()], critique=False).generate(request())
    assert result.accepted
    assert not result.critique_applied


# --------------------------------------------------------------------------- #
# Abstention families and the schema itself
# --------------------------------------------------------------------------- #


def test_an_abstention_family_can_be_generated():
    payload = proposal()
    payload["instances"] = [
        instance(f"Do something unrelated number {i}.", no_call=True, distractors=1)
        for i in range(5)
    ]
    result = scientist([payload, OK_CRITIQUE]).generate(request(niche=ABSTENTION))
    assert result.accepted
    assert result.family.semantic_descriptors["abstention_no_applicable_tool"] is True
    assert all(i.oracle.expect_no_tool_calls for i in result.family.instances)


def test_an_instance_cannot_both_expect_calls_and_abstain():
    payload = proposal()
    payload["instances"][0]["expect_no_tool_calls"] = True
    result = scientist([payload, OK_CRITIQUE] * 3).generate(request())
    assert not result.accepted


def test_the_json_schema_is_strict_mode_compatible():
    """Strict mode requires additionalProperties false and all properties required."""
    schema = strict_json_schema(FamilyProposal)
    for node in [schema, *(schema.get("$defs") or {}).values()]:
        if "properties" in node:
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])


def test_build_family_rejects_a_proposal_with_no_measurable_descriptor():
    payload = proposal()
    payload["instances"] = [
        {
            "user_prompt": f"Just do it {i}.",
            "tools": [tool("only_tool", params=())],
            "expected_calls": [{"name": "only_tool", "arguments_json": "{}"}],
            "expect_no_tool_calls": False,
        }
        for i in range(5)
    ]
    with pytest.raises(ProposalRejected, match="no measurable descriptor"):
        build_family(
            FamilyProposal.model_validate(payload),
            niche=SELECTION,
            adapter_name="bfcl",
            scorer_name="s",
            generator_model="mock",
            strategy="random",
        )


def test_the_same_proposal_always_gets_the_same_family_id():
    a = build_family(
        FamilyProposal.model_validate(proposal()),
        niche=SELECTION,
        adapter_name="bfcl",
        scorer_name="s",
        generator_model="mock",
        strategy="random",
    )
    b = build_family(
        FamilyProposal.model_validate(proposal()),
        niche=SELECTION,
        adapter_name="bfcl",
        scorer_name="s",
        generator_model="mock",
        strategy="random",
    )
    assert a.family_id == b.family_id


def test_a_niche_with_no_match_reports_every_difference():
    niche = NicheSpec(
        niche_id="impossible", required={"state_tracking": True, "policy_compliance": True}
    )
    family = build_family(
        FamilyProposal.model_validate(proposal()),
        niche=SELECTION,
        adapter_name="bfcl",
        scorer_name="s",
        generator_model="mock",
        strategy="random",
    )
    reason = niche_mismatch(family, niche)
    assert "state_tracking should be YES" in reason
    assert "policy_compliance should be YES" in reason
