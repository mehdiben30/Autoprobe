"""Task schemas: provenance, structural descriptors, oracles, instances, families.

The unit of experimentation is the **family**: one capability hypothesis, one
adapter, one scorer, several instances that differ in context rather than in
wording. A family is the thing that gets validated, evaluated and archived; an
instance is one concrete task; a run is one attempt at one instance.
"""

from typing import Any, Literal

from pydantic import Field, NonNegativeInt, model_validator

from autoprobe.schemas.base import StrictModel

#: Where a task ultimately comes from. "generated" means produced by the scientist;
#: "mock" is the offline fixture adapter and never appears in a reported result.
BenchmarkSource = Literal["bfcl", "toolsandbox", "tau3", "mock", "generated"]

#: Oracle families supported by the validation and scoring pipeline.
OracleType = Literal[
    "expected_tool_calls",
    "expected_final_state",
    "milestones",
    "request_clarification",
    "programmatic",
]

ValidationStatus = Literal["pending", "accepted", "rejected"]

#: A family with fewer instances cannot show that a result is a property of the
#: capability rather than of one lucky prompt.
MIN_INSTANCES_PER_FAMILY = 3

#: The candidate semantic taxonomy, until the Phase 5 audit freezes it.
#:
#: Abstention and clarification are deliberately two descriptors, never one.
#: "No tool here can do this" and "one required argument is missing" are different
#: capabilities with different correct behaviours, and BFCL's relevance category
#: exercises only the first. Merging them would let an abstention result stand in
#: for a clarification result that was never measured.
#: The last two are *structural intensity* bins, not new capabilities. They exist
#: because the four capability descriptors alone produced a niche grid the imported
#: seeds saturated on arrival, leaving coverage pinned at 1.0 and unable to tell
#: three exploration strategies apart. Splitting each capability by how hard its
#: instance is gives generation somewhere to go, within what BFCL can still score.
CANDIDATE_SEMANTIC_DESCRIPTORS: tuple[str, ...] = (
    "tool_selection",
    "argument_grounding",
    "parallel_composition",
    "sequential_planning",
    "state_tracking",
    "abstention_no_applicable_tool",
    "clarification_missing_information",
    "policy_compliance",
    "many_distractors",
    "wide_parallel",
)

#: The model must call nothing, because no available tool fits the request.
ABSTENTION_DESCRIPTOR = "abstention_no_applicable_tool"
#: The model must ask for a required piece of information before acting.
CLARIFICATION_DESCRIPTOR = "clarification_missing_information"


def extract_tool_name(schema: dict[str, Any]) -> str | None:
    """Return the tool name from either the flat or the OpenAI-nested schema form.

    Accepts ``{"name": ...}`` and ``{"type": "function", "function": {"name": ...}}``
    because BFCL, ToolSandbox and the OpenAI API do not agree on one shape.
    """
    name = schema.get("name")
    if isinstance(name, str) and name:
        return name
    function = schema.get("function")
    if isinstance(function, dict):
        nested = function.get("name")
        if isinstance(nested, str) and nested:
            return nested
    return None


class Provenance(StrictModel):
    """Where a family came from, and what produced it.

    Kept on every family so a generated task can always be traced back to the
    benchmark tasks it descends from.
    """

    source: BenchmarkSource
    source_version: str = Field(min_length=1)
    source_task_ids: list[str] = Field(default_factory=list)
    parent_family_ids: list[str] = Field(default_factory=list)
    generation: NonNegativeInt = 0
    generator_model: str | None = None
    strategy: str | None = None

    @model_validator(mode="after")
    def _check_generation_matches_source(self) -> "Provenance":
        if self.source == "generated":
            if self.generation < 1:
                raise ValueError("a generated family must have generation >= 1")
            if not self.generator_model:
                raise ValueError("a generated family must record its generator_model")
        elif self.generation != 0:
            raise ValueError(
                f"source {self.source!r} is a benchmark seed and must have generation 0, "
                f"got {self.generation}"
            )
        return self


class StructuralFeatures(StrictModel):
    """Deterministically computed properties of a task (Phase 5).

    Required rather than defaulted: a silently-zero descriptor would place a task
    in the wrong niche, and a wrong niche corrupts the coverage denominator.
    """

    required_calls: NonNegativeInt
    available_tools: NonNegativeInt
    irrelevant_tools: NonNegativeInt
    dependency_depth: NonNegativeInt
    parallel_width: NonNegativeInt
    turn_count: NonNegativeInt
    state_mutations: NonNegativeInt
    policy_constraint_count: NonNegativeInt
    missing_required_fields: NonNegativeInt

    @model_validator(mode="after")
    def _check_tool_counts(self) -> "StructuralFeatures":
        if self.irrelevant_tools > self.available_tools:
            raise ValueError(
                f"irrelevant_tools ({self.irrelevant_tools}) cannot exceed "
                f"available_tools ({self.available_tools})"
            )
        return self


class ExpectedToolCall(StrictModel):
    """One call the oracle expects to see.

    An argument value may be a list of acceptable values: BFCL's AST checker
    treats several literals as equally correct for the same parameter.
    """

    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class Milestone(StrictModel):
    """A checkpoint in a stateful task (ToolSandbox-style scoring, Phase 20)."""

    milestone_id: str = Field(min_length=1)
    description: str = ""
    predicate: str | None = None


class OracleSpec(StrictModel):
    """How a trajectory is judged. Programmatic wherever possible.

    ``scorer_name`` names the callable that runs the check; the adapter owns the
    implementation, so the same spec can be scored by BFCL's native checker
    rather than a reimplementation.
    """

    oracle_type: OracleType
    scorer_name: str = Field(min_length=1)
    expected_tool_calls: list[ExpectedToolCall] = Field(default_factory=list)
    order_matters: bool = True
    expected_final_state: dict[str, Any] | None = None
    milestones: list[Milestone] = Field(default_factory=list)
    forbidden_tool_names: list[str] = Field(default_factory=list)
    expect_no_tool_calls: bool = False
    parameters: dict[str, Any] = Field(default_factory=dict)
    deterministic: bool = True

    @model_validator(mode="after")
    def _check_type_has_its_payload(self) -> "OracleSpec":
        """An oracle with nothing to check would accept every trajectory."""
        if self.oracle_type == "expected_tool_calls" and not self.expected_tool_calls:
            raise ValueError("oracle_type 'expected_tool_calls' requires expected_tool_calls")
        if self.oracle_type == "expected_final_state" and self.expected_final_state is None:
            raise ValueError("oracle_type 'expected_final_state' requires expected_final_state")
        if self.oracle_type == "milestones" and not self.milestones:
            raise ValueError("oracle_type 'milestones' requires milestones")
        if self.oracle_type == "request_clarification" and not (
            self.expect_no_tool_calls or self.forbidden_tool_names
        ):
            raise ValueError(
                "oracle_type 'request_clarification' requires expect_no_tool_calls "
                "or forbidden_tool_names, otherwise nothing is being checked"
            )
        return self


class TaskInstance(StrictModel):
    """One concrete task: a prompt, the tools offered, the starting state, an oracle."""

    instance_id: str = Field(min_length=1)
    #: None while the instance is a raw import sitting in the Seed Bank. A benchmark
    #: task belongs to no family until one is deliberately built from it; inventing
    #: a placeholder id here would make every raw import look like a one-task family.
    family_id: str | None = None
    user_prompt: str = Field(min_length=1)
    tool_schemas: list[dict[str, Any]] = Field(min_length=1)
    initial_state: dict[str, Any] = Field(default_factory=dict)
    oracle: OracleSpec
    metadata: dict[str, Any] = Field(default_factory=dict)
    #: Filled by the Phase 5 extractor; None until descriptors have been computed.
    structural_features: StructuralFeatures | None = None

    @model_validator(mode="after")
    def _check_tool_schemas(self) -> "TaskInstance":
        seen: set[str] = set()
        for position, schema in enumerate(self.tool_schemas):
            name = extract_tool_name(schema)
            if name is None:
                raise ValueError(f"tool_schemas[{position}] has no resolvable tool name")
            if name in seen:
                raise ValueError(f"duplicate tool name {name!r} in tool_schemas")
            seen.add(name)
        return self

    @property
    def tool_names(self) -> list[str]:
        names = [extract_tool_name(schema) for schema in self.tool_schemas]
        return [name for name in names if name is not None]

    @property
    def is_raw(self) -> bool:
        """True while this instance belongs to no family (Seed Bank state)."""
        return self.family_id is None

    def assigned_to(self, family_id: str) -> "TaskInstance":
        """A copy claimed by a family. The Seed Bank original is never mutated."""
        return self.model_copy(update={"family_id": family_id})


class TaskFamily(StrictModel):
    """A set of instances probing one capability, under one adapter, with one oracle shape."""

    family_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    capability_hypothesis: str = Field(min_length=1)
    adapter_name: str = Field(min_length=1)
    semantic_descriptors: dict[str, bool] = Field(default_factory=dict)
    structural_constraints: dict[str, Any] = Field(default_factory=dict)
    instances: list[TaskInstance] = Field(default_factory=list)
    provenance: Provenance
    validation_status: ValidationStatus = "pending"

    @model_validator(mode="after")
    def _check_family_is_coherent(self) -> "TaskFamily":
        if len(self.instances) < MIN_INSTANCES_PER_FAMILY:
            raise ValueError(
                f"a family needs at least {MIN_INSTANCES_PER_FAMILY} instances, "
                f"got {len(self.instances)}"
            )

        seen_ids: set[str] = set()
        for instance in self.instances:
            if instance.family_id is None:
                raise ValueError(
                    f"instance {instance.instance_id!r} is still an unassigned raw "
                    f"instance (family_id is None); assign it to {self.family_id!r} "
                    f"before putting it in a family"
                )
            if instance.family_id != self.family_id:
                raise ValueError(
                    f"instance {instance.instance_id!r} belongs to family "
                    f"{instance.family_id!r}, not {self.family_id!r}"
                )
            if instance.instance_id in seen_ids:
                raise ValueError(f"duplicate instance_id {instance.instance_id!r}")
            seen_ids.add(instance.instance_id)

            # A family must never straddle two benchmarks: their environments and
            # scorers are not interchangeable.
            declared = instance.metadata.get("adapter_name")
            if declared is not None and declared != self.adapter_name:
                raise ValueError(
                    f"instance {instance.instance_id!r} declares adapter {declared!r}, "
                    f"family uses {self.adapter_name!r}"
                )

        if not any(self.semantic_descriptors.values()):
            raise ValueError(
                "a family must activate at least one semantic descriptor, "
                "otherwise it belongs to no niche"
            )
        return self

    @property
    def instance_ids(self) -> list[str]:
        return [instance.instance_id for instance in self.instances]

    @property
    def active_descriptors(self) -> frozenset[str]:
        """The descriptors set to True -- the family's coordinates in the archive."""
        return frozenset(name for name, active in self.semantic_descriptors.items() if active)
