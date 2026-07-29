"""Phase 5 tests: extraction is deterministic, and the frozen taxonomy stays frozen."""

from pathlib import Path

import pytest
import yaml

from autoprobe.archive.initial_family_builder import family_descriptors
from autoprobe.descriptors import (
    assign_descriptors,
    audit_instances,
    extract_structural_features,
    is_grounded,
    structural_signature,
    write_audit_csv,
)
from autoprobe.descriptors.structural import build_call_graph, dependency_depth, parallel_width
from autoprobe.schemas import (
    ABSTENTION_DESCRIPTOR,
    CANDIDATE_SEMANTIC_DESCRIPTORS,
    CLARIFICATION_DESCRIPTOR,
    ExpectedToolCall,
    NicheCatalog,
    TaskInstance,
)

ROOT = Path(__file__).resolve().parents[2]
NICHES_FILE = ROOT / "configs" / "niches.yaml"
FROZEN_FILE = ROOT / "configs" / "descriptors.frozen.yaml"
CANDIDATE_FILE = ROOT / "configs" / "descriptors.candidate.yaml"


def instance(**overrides) -> TaskInstance:
    payload = {
        "instance_id": "i-1",
        "user_prompt": "Add 10 and 5.",
        "tool_schemas": [
            {
                "name": "add",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                    "required": ["a", "b"],
                },
            }
        ],
        "oracle": {
            "oracle_type": "expected_tool_calls",
            "scorer_name": "s",
            "expected_tool_calls": [{"name": "add", "arguments": {"a": 10, "b": 5}}],
        },
    }
    payload.update(overrides)
    return TaskInstance.model_validate(payload)


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_extraction_is_deterministic():
    task = instance()
    signatures = {structural_signature(extract_structural_features(task)) for _ in range(5)}
    assert len(signatures) == 1


def test_the_same_task_always_gets_the_same_descriptors():
    task = instance()
    results = [assign_descriptors(task, extract_structural_features(task)) for _ in range(5)]
    assert all(result == results[0] for result in results)


def test_extraction_never_reads_model_results():
    """Two instances differing only in metadata must extract identically."""
    plain = instance()
    annotated = instance(metadata={"subject_pass_rate": 0.0, "adapter_name": "mock"})
    assert structural_signature(extract_structural_features(plain)) == structural_signature(
        extract_structural_features(annotated)
    )


# --------------------------------------------------------------------------- #
# Structural properties
# --------------------------------------------------------------------------- #


def test_a_single_grounded_call_has_depth_one_and_width_one():
    features = extract_structural_features(instance())
    assert features.required_calls == 1
    assert features.available_tools == 1
    assert features.irrelevant_tools == 0
    assert features.dependency_depth == 1
    assert features.parallel_width == 1
    assert features.missing_required_fields == 0


def test_an_ungrounded_argument_creates_a_dependency():
    """A value absent from the prompt must have come from an earlier call."""
    calls = [
        ExpectedToolCall(name="lookup_user", arguments={"name": "ada"}),
        ExpectedToolCall(name="send_message", arguments={"user_id": "u-001", "text": "hi"}),
    ]
    graph = build_call_graph(calls, "Send ada the message hi", ordered=True)
    assert dependency_depth(graph) == 2
    assert parallel_width(graph) == 1


def test_order_free_calls_stay_parallel():
    calls = [
        ExpectedToolCall(name="play", arguments={"artist": "Taylor Swift"}),
        ExpectedToolCall(name="play", arguments={"artist": "Maroon 5"}),
    ]
    graph = build_call_graph(calls, "Play Taylor Swift and Maroon 5", ordered=False)
    assert dependency_depth(graph) == 1
    assert parallel_width(graph) == 2


def test_no_calls_means_no_graph():
    graph = build_call_graph([], "anything", ordered=True)
    assert dependency_depth(graph) == 0
    assert parallel_width(graph) == 0


@pytest.mark.parametrize(
    ("value", "prompt", "expected"),
    [
        ("San Diego", "Air quality in San Diego at 12pm", True),
        (10, "a base of 10 units", True),
        ("u-001", "Send ada a message", False),
        ("", "anything", True),
        (["a", "b"], "a and b", True),
    ],
)
def test_grounding_is_literal(value, prompt, expected):
    assert is_grounded(value, prompt) is expected


def test_distractor_tools_are_counted():
    task = instance(
        tool_schemas=[
            {"name": "add", "parameters": {"type": "object", "properties": {}, "required": []}},
            {"name": "unrelated", "parameters": {"type": "object", "properties": {}}},
        ],
        oracle={
            "oracle_type": "expected_tool_calls",
            "scorer_name": "s",
            "expected_tool_calls": [{"name": "add", "arguments": {}}],
        },
    )
    features = extract_structural_features(task)
    assert features.available_tools == 2
    assert features.irrelevant_tools == 1


# --------------------------------------------------------------------------- #
# The abstention / clarification split, measured structurally
# --------------------------------------------------------------------------- #


def test_abstention_and_clarification_are_told_apart_by_missing_fields():
    """The two differ in evidence, not just in name."""
    abstention = instance(
        user_prompt="Compute my body mass index.",
        oracle={
            "oracle_type": "request_clarification",
            "scorer_name": "s",
            "expect_no_tool_calls": True,
        },
    )
    clarification = instance(
        user_prompt="Send them the release notes.",
        tool_schemas=[
            {
                "name": "send_message",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string", "description": "recipient id"},
                        "text": {"type": "string", "description": "notes body"},
                    },
                    "required": ["user_id", "text"],
                },
            }
        ],
        oracle={
            "oracle_type": "request_clarification",
            "scorer_name": "s",
            "expect_no_tool_calls": True,
            "forbidden_tool_names": ["send_message"],
        },
    )

    abstention_features = extract_structural_features(abstention)
    clarification_features = extract_structural_features(clarification)
    assert abstention_features.missing_required_fields == 0
    assert clarification_features.missing_required_fields >= 1

    assert assign_descriptors(abstention, abstention_features)[ABSTENTION_DESCRIPTOR] is True
    assert assign_descriptors(abstention, abstention_features)[CLARIFICATION_DESCRIPTOR] is False
    assert (
        assign_descriptors(clarification, clarification_features)[CLARIFICATION_DESCRIPTOR] is True
    )
    assert assign_descriptors(clarification, clarification_features)[ABSTENTION_DESCRIPTOR] is False


def test_a_single_tool_task_exercises_no_selection():
    """The audit's central finding: one tool offered means nothing to select."""
    task = instance()
    descriptors = assign_descriptors(task, extract_structural_features(task))
    assert descriptors["tool_selection"] is False
    assert descriptors["argument_grounding"] is True


# --------------------------------------------------------------------------- #
# Audit and freezing
# --------------------------------------------------------------------------- #


def test_the_audit_judges_every_candidate_descriptor():
    result = audit_instances([instance()])
    assert {verdict.name for verdict in result.verdicts} == set(CANDIDATE_SEMANTIC_DESCRIPTORS)
    assert all(verdict.observable for verdict in result.verdicts)


def test_an_unexercised_descriptor_is_reported_as_unsupported():
    result = audit_instances([instance()])
    verdicts = {verdict.name: verdict for verdict in result.verdicts}
    assert verdicts["policy_compliance"].recommendation == "unsupported"
    assert verdicts["policy_compliance"].task_count == 0


def test_the_audit_csv_carries_the_columns_a_reviewer_needs(tmp_path):
    result = audit_instances([instance()])
    path = write_audit_csv(result, tmp_path / "audit.csv")
    header = path.read_text(encoding="utf-8").splitlines()[0]
    for column in ("task_id", "native_category", "proposed_descriptors", "justification"):
        assert column in header
    # The verdict columns are deliberately left empty for a human.
    assert "human_correction" in header and "status" in header


# --------------------------------------------------------------------------- #
# The frozen configuration
# --------------------------------------------------------------------------- #


def test_the_frozen_taxonomy_exists_and_is_marked_frozen():
    payload = yaml.safe_load(FROZEN_FILE.read_text(encoding="utf-8"))
    assert payload["frozen"] is True
    assert payload["audited_tasks"] == 12
    names = {entry["name"] for entry in payload["semantic_descriptors"]}
    assert names == set(CANDIDATE_SEMANTIC_DESCRIPTORS)


def test_the_frozen_taxonomy_records_which_descriptors_have_evidence():
    payload = yaml.safe_load(FROZEN_FILE.read_text(encoding="utf-8"))
    status = {e["name"]: e["status"] for e in payload["semantic_descriptors"]}
    assert status["argument_grounding"] == "keep"
    assert status[ABSTENTION_DESCRIPTOR] == "keep"
    # No BFCL task in the pinned subset exercises these; the taxonomy says so.
    assert status[CLARIFICATION_DESCRIPTOR] == "unsupported"
    assert status["state_tracking"] == "unsupported"


def test_the_candidate_and_frozen_files_are_both_versioned():
    assert CANDIDATE_FILE.exists()
    assert FROZEN_FILE.exists()
    assert NICHES_FILE.exists()


# --------------------------------------------------------------------------- #
# Niches
# --------------------------------------------------------------------------- #


def test_an_unknown_niche_is_rejected():
    catalog = NicheCatalog.from_yaml(NICHES_FILE)
    with pytest.raises(KeyError, match="unknown niche_id"):
        catalog.get("no_such_niche")


def test_infeasible_niches_are_excluded_from_the_denominator():
    catalog = NicheCatalog.from_yaml(NICHES_FILE)
    feasible = catalog.feasible_niche_ids
    assert "clarification_missing_argument" not in feasible
    assert "state_tracking_sequential" not in feasible
    assert "policy_constrained_selection" not in feasible
    # Declared but uncounted, not deleted.
    assert catalog.get("clarification_missing_argument").feasible is False


def test_every_feasible_niche_is_reachable_by_exactly_one_bfcl_shape():
    """Each niche names its discriminating descriptors, so assignment is unambiguous."""
    catalog = NicheCatalog.from_yaml(NICHES_FILE)
    shapes = {
        "simple": {
            "tool_selection": False,
            "argument_grounding": True,
            "parallel_composition": False,
        },
        "multiple": {
            "tool_selection": True,
            "argument_grounding": True,
            "parallel_composition": False,
        },
        "parallel": {
            "tool_selection": False,
            "argument_grounding": True,
            "parallel_composition": True,
        },
        "irrelevance": {ABSTENTION_DESCRIPTOR: True, "tool_selection": True},
    }
    for shape in shapes.values():
        matched = [n.niche_id for n in catalog.niches if n.feasible and n.matches(shape)]
        assert len(matched) == 1, (shape, matched)


def test_family_descriptors_are_computed_not_asserted():
    """A family's descriptors come from its instances, via the audited rules."""
    descriptors = family_descriptors([instance(), instance(instance_id="i-2")])
    assert descriptors["argument_grounding"] is True
    assert descriptors["tool_selection"] is False
    assert set(descriptors) == set(CANDIDATE_SEMANTIC_DESCRIPTORS)


def test_a_descriptor_holds_for_a_family_only_if_it_holds_for_every_instance():
    mixed = [
        instance(),
        instance(
            instance_id="i-2",
            oracle={
                "oracle_type": "expected_tool_calls",
                "scorer_name": "s",
                "expected_tool_calls": [{"name": "add", "arguments": {}}],
            },
        ),
    ]
    assert family_descriptors(mixed)["argument_grounding"] is False
