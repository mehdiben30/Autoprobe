"""What the scientist is allowed to emit, and how it becomes a TaskFamily.

The proposal schema is deliberately *smaller* than `TaskFamily`. The scientist
proposes only content -- prompts, tools, expected calls. It never supplies the
family id, the provenance, the validation status, or the semantic descriptors:
those are assigned or **recomputed** by us. A generator that could declare its own
descriptors could put itself in any niche it liked, and the coverage map would
become a record of the model's claims rather than of what was measured.

Nested free-form objects are carried as JSON *strings* (`arguments_json`,
`parameters_json`). OpenAI's strict structured-output mode requires every object
to declare all its properties with `additionalProperties: false`, which cannot
express an arbitrary argument map. Parsing them ourselves also puts the failure
where we can act on it: a malformed argument string becomes feedback for the
critique step rather than an exception.
"""

import json
from typing import Any

from pydantic import Field, model_validator

from autoprobe.schemas.base import StrictModel


class ToolProposal(StrictModel):
    """One tool the generated instance offers to the subject."""

    name: str = Field(min_length=1)
    description: str = ""
    #: A JSON Schema object, as a string.
    parameters_json: str = "{}"

    def parameters(self) -> dict[str, Any]:
        return _decode_object(self.parameters_json, f"tool {self.name!r} parameters")

    def to_tool_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters(),
            },
        }


class ExpectedCallProposal(StrictModel):
    """One call the oracle will require."""

    name: str = Field(min_length=1)
    #: A JSON object mapping parameter name to expected value, as a string.
    arguments_json: str = "{}"

    def arguments(self) -> dict[str, Any]:
        return _decode_object(self.arguments_json, f"expected call {self.name!r} arguments")


class InstanceProposal(StrictModel):
    """One proposed task."""

    user_prompt: str = Field(min_length=1)
    tools: list[ToolProposal] = Field(min_length=1)
    expected_calls: list[ExpectedCallProposal] = Field(default_factory=list)
    #: True for abstention tasks, where the correct behaviour is to call nothing.
    expect_no_tool_calls: bool = False

    @model_validator(mode="after")
    def _check_oracle_is_decidable(self) -> "InstanceProposal":
        if self.expect_no_tool_calls and self.expected_calls:
            raise ValueError("an instance cannot both expect no tool call and list expected calls")
        if not self.expect_no_tool_calls and not self.expected_calls:
            raise ValueError(
                "an instance must either expect at least one call or declare "
                "expect_no_tool_calls; otherwise nothing can be scored"
            )
        names = {tool.name for tool in self.tools}
        for call in self.expected_calls:
            if call.name not in names:
                raise ValueError(
                    f"expected call to {call.name!r}, which this instance does not offer"
                )
        return self


class FamilyProposal(StrictModel):
    """A whole family, as proposed. Content only -- identity is ours to assign."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    capability_hypothesis: str = Field(min_length=1)
    instances: list[InstanceProposal] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_instances_are_distinct(self) -> "FamilyProposal":
        prompts = [instance.user_prompt.strip().lower() for instance in self.instances]
        if len(set(prompts)) != len(prompts):
            raise ValueError("instances repeat a prompt verbatim; they must be distinct contexts")
        return self


class CritiqueVerdict(StrictModel):
    """The scientist's own review of its candidate."""

    verdict: str = Field(min_length=1)
    problems: list[str] = Field(default_factory=list)
    revised: FamilyProposal | None = None

    @property
    def needs_revision(self) -> bool:
        return self.verdict.strip().lower() != "ok"


def _decode_object(raw: str, what: str) -> dict[str, Any]:
    try:
        decoded = json.loads(raw or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"{what} is not valid JSON: {error.msg}") from error
    if not isinstance(decoded, dict):
        raise ValueError(f"{what} must be a JSON object, got {type(decoded).__name__}")
    return decoded


def strict_json_schema(model: type[StrictModel]) -> dict[str, Any]:
    """A JSON Schema the provider's strict mode will accept.

    Strict mode demands `additionalProperties: false` and every property listed as
    required, including optional ones -- so defaults are expressed as nullable
    rather than absent.
    """
    schema = model.model_json_schema()
    _tighten(schema)
    for definition in (schema.get("$defs") or {}).values():
        _tighten(definition)
    return schema


def _tighten(node: dict[str, Any]) -> None:
    if node.get("type") == "object" or "properties" in node:
        node["additionalProperties"] = False
        properties = node.get("properties") or {}
        node["required"] = list(properties)
