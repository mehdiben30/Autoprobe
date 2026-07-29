"""A synthetic scientist, for exercising the loop without a model or a bill.

This is **not** a model and it does not discover anything. It reads the target
niche out of the prompt and emits a family engineered to land in it, from a fixed
template bank over the mock adapter's tools. Its purpose is to make the whole
pipeline -- selection, generation, validation, evaluation, archiving, resume --
runnable end to end at zero cost, so the architecture can be exercised before a
real scientist is pointed at it.

Anything it produces is a template, not a finding. A pilot run with this client
measures the machinery; it says nothing about any subject model.

Every expected call targets ``add``, whose arguments are always groundable and
which executes against an empty state. Other tools appear only as distractors --
they are never called, so they never need to run.
"""

import json
import re
from typing import Any

from autoprobe.evaluation.model_client import ModelClient, ModelResponse
from autoprobe.schemas.trajectory import Message, TokenUsage

_NICHE = re.compile(r"Target niche:\s*(\S+)")

#: Distinct situations, so successive families are not paraphrases of each other.
DOMAINS = [
    ("the shipping desk", "parcels", (12, 30)),
    ("the finance team", "invoices", (7, 5)),
    ("the lab rota", "samples", (100, 250)),
    ("the ticket queue", "tickets", (3, 9)),
    ("the warehouse", "pallets", (44, 6)),
    ("the clinic", "appointments", (15, 25)),
]

_DISTRACTORS = ["lookup_user", "send_message"]

_TOOL_PARAMS = {
    "add": ["a", "b"],
    "lookup_user": ["name"],
    "send_message": ["user_id", "text"],
}


def _tool(name: str) -> dict[str, Any]:
    params = _TOOL_PARAMS[name]
    return {
        "name": name,
        "description": f"Tool {name}.",
        "parameters_json": json.dumps(
            {
                "type": "object",
                "properties": {
                    p: {"type": "number" if name == "add" else "string"} for p in params
                },
                "required": params,
            }
        ),
    }


def _add_call(left: int, right: int) -> dict[str, Any]:
    return {"name": "add", "arguments_json": json.dumps({"a": left, "b": right})}


#: How each feasible niche is reached, in structural terms.
#:   tools    -- how many tools to offer (1 = no selection pressure, 3 = distractors)
#:   calls    -- how many calls to expect (2 = parallel, 3 = wide parallel)
#:   abstain  -- expect no call at all
NICHE_RECIPES: dict[str, dict[str, Any]] = {
    "grounding_single_tool": {"tools": 1, "calls": 1},
    "selection_grounding": {"tools": 2, "calls": 1},
    "selection_grounding_many_distractors": {"tools": 3, "calls": 1},
    "grounding_parallel": {"tools": 1, "calls": 2},
    "grounding_parallel_wide": {"tools": 1, "calls": 3},
    "abstention_no_tool": {"tools": 2, "calls": 0, "abstain": True},
}

DEFAULT_RECIPE = {"tools": 2, "calls": 1}


class SyntheticScientistClient(ModelClient):
    """Emits template families for whichever niche the prompt names.

    Deterministic: the same sequence of requests always produces the same
    families, so an offline pilot reproduces exactly.
    """

    def __init__(self, model_name: str = "mock-scientist", instances: int = 3) -> None:
        super().__init__(model_name)
        self.instances = instances
        self.calls = 0

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        raise NotImplementedError("the synthetic scientist only produces structured output")

    def complete_structured(
        self,
        messages: list[Message],
        schema: dict[str, Any],
        schema_name: str = "response",
    ) -> dict[str, Any]:
        if schema_name == "critique":
            # Nothing to correct: the templates are built to pass. Saying "ok" keeps
            # the two-step shape intact without pretending to review anything.
            return {"verdict": "ok", "problems": [], "revised": None}

        prompt = "\n".join(message.content or "" for message in messages)
        match = _NICHE.search(prompt)
        niche_id = match.group(1) if match else "selection_grounding"
        proposal = self.build_proposal(niche_id, self.calls)
        self.calls += 1
        return proposal

    def build_proposal(self, niche_id: str, index: int) -> dict[str, Any]:
        recipe = NICHE_RECIPES.get(niche_id, DEFAULT_RECIPE)
        offered = ["add", *_DISTRACTORS][: recipe["tools"]]
        abstain = bool(recipe.get("abstain"))

        instances = []
        for position in range(self.instances):
            place, unit, (left, right) = DOMAINS[(index * self.instances + position) % len(DOMAINS)]
            if abstain:
                prompt = f"At {place}, tell me the mood of the team about the {unit} backlog."
                calls: list[dict[str, Any]] = []
            else:
                pairs = [(left + step, right + step) for step in range(recipe["calls"])]
                totals = " and ".join(f"{a} plus {b}" for a, b in pairs)
                prompt = f"At {place}, work out {totals} for the {unit} report."
                calls = [_add_call(a, b) for a, b in pairs]

            instances.append(
                {
                    "user_prompt": prompt,
                    "tools": [_tool(name) for name in offered],
                    "expected_calls": calls,
                    "expect_no_tool_calls": abstain,
                }
            )

        return {
            "name": f"Synthetic {niche_id} #{index}",
            "description": f"Template family generated offline for {niche_id}.",
            "capability_hypothesis": (
                "The subject abstains when no offered tool applies."
                if abstain
                else f"The subject handles {niche_id.replace('_', ' ')} correctly."
            ),
            "instances": instances,
        }

    @property
    def usage(self) -> TokenUsage:
        """Always zero: nothing was sent anywhere."""
        return TokenUsage()
