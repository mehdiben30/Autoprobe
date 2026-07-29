"""A tiny in-memory benchmark, used to exercise the whole pipeline offline.

Three tools and three seed families are enough to reach every branch that matters
before BFCL: a direct call, a sequential dependency, and a task whose information
is deliberately missing so the right answer is to ask rather than to act.

Nothing here is a benchmark result. The mock exists to prove the machinery.
"""

import copy
from typing import Any

from autoprobe.adapters.base import BenchmarkAdapter, ToolExecutionResult
from autoprobe.schemas.task import (
    OracleSpec,
    Provenance,
    TaskFamily,
    TaskInstance,
)
from autoprobe.schemas.trajectory import ScoreResult, Trajectory

MOCK_VERSION = "mock-1"

#: Directory of users the lookup tool resolves against.
DEFAULT_USERS: dict[str, str] = {
    "ada": "u-001",
    "grace": "u-002",
    "alan": "u-003",
}


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


ADD_TOOL = _tool(
    "add",
    "Add two numbers and return their sum.",
    {"a": {"type": "number"}, "b": {"type": "number"}},
    ["a", "b"],
)

LOOKUP_USER_TOOL = _tool(
    "lookup_user",
    "Resolve a user name to a user id.",
    {"name": {"type": "string"}},
    ["name"],
)

SEND_MESSAGE_TOOL = _tool(
    "send_message",
    "Send a text message to a user id.",
    {"user_id": {"type": "string"}, "text": {"type": "string"}},
    ["user_id", "text"],
)

ALL_TOOLS = [ADD_TOOL, LOOKUP_USER_TOOL, SEND_MESSAGE_TOOL]

_TOOL_SPECS = {
    "add": {"required": ("a", "b"), "types": {"a": (int, float), "b": (int, float)}},
    "lookup_user": {"required": ("name",), "types": {"name": (str,)}},
    "send_message": {"required": ("user_id", "text"), "types": {"user_id": (str,), "text": (str,)}},
}


def default_state() -> dict[str, Any]:
    return {"users": dict(DEFAULT_USERS), "messages": []}


class MockAdapter(BenchmarkAdapter):
    """Deterministic, dependency-free adapter over three toy tools."""

    name = "mock"

    def __init__(self, families: list[TaskFamily] | None = None) -> None:
        self._families = families if families is not None else build_seed_families()

    # -- seeds -------------------------------------------------------------- #

    def seed_families(self) -> list[TaskFamily]:
        return list(self._families)

    def load_seed_instances(self) -> list[TaskInstance]:
        return [instance for family in self._families for instance in family.instances]

    # -- execution ---------------------------------------------------------- #

    def execute_tool(
        self, name: str, arguments: dict[str, Any], state: dict[str, Any]
    ) -> ToolExecutionResult:
        new_state = copy.deepcopy(state)

        specification = _TOOL_SPECS.get(name)
        if specification is None:
            return ToolExecutionResult.failure(
                f"unknown tool {name!r}; available: {sorted(_TOOL_SPECS)}",
                new_state,
                "unknown_tool",
            )

        missing = [key for key in specification["required"] if key not in arguments]
        if missing:
            return ToolExecutionResult.failure(
                f"{name}: missing required argument(s) {missing}", new_state, "missing_argument"
            )
        unexpected = [key for key in arguments if key not in specification["types"]]
        if unexpected:
            return ToolExecutionResult.failure(
                f"{name}: unexpected argument(s) {sorted(unexpected)}",
                new_state,
                "unexpected_argument",
            )
        for key, expected_types in specification["types"].items():
            value = arguments.get(key)
            # bool is an int subclass; a boolean is not a number here.
            if isinstance(value, bool) or not isinstance(value, expected_types):
                return ToolExecutionResult.failure(
                    f"{name}: argument {key!r} must be "
                    f"{' or '.join(t.__name__ for t in expected_types)}, "
                    f"got {type(value).__name__}",
                    new_state,
                    "bad_argument_type",
                )

        if name == "add":
            return ToolExecutionResult.success({"sum": arguments["a"] + arguments["b"]}, new_state)

        if name == "lookup_user":
            users = new_state.setdefault("users", {})
            key = arguments["name"].strip().lower()
            if key not in users:
                return ToolExecutionResult.failure(
                    f"lookup_user: no user named {key!r}", new_state, "not_found"
                )
            return ToolExecutionResult.success({"user_id": users[key]}, new_state)

        # send_message
        messages = new_state.setdefault("messages", [])
        known_ids = set(new_state.get("users", {}).values())
        if arguments["user_id"] not in known_ids:
            return ToolExecutionResult.failure(
                f"send_message: unknown user_id {arguments['user_id']!r}", new_state, "not_found"
            )
        message_id = f"m-{len(messages) + 1:03d}"
        messages.append(
            {"message_id": message_id, "user_id": arguments["user_id"], "text": arguments["text"]}
        )
        return ToolExecutionResult.success({"message_id": message_id, "delivered": True}, new_state)

    # -- scoring ------------------------------------------------------------ #

    def score_trajectory(
        self, instance: TaskInstance, trajectory: Trajectory, final_state: dict[str, Any]
    ) -> ScoreResult:
        oracle = instance.oracle
        if oracle.oracle_type == "expected_tool_calls":
            return self._score_expected_calls(oracle, trajectory)
        if oracle.oracle_type == "request_clarification":
            return self._score_clarification(oracle, trajectory)
        if oracle.oracle_type == "expected_final_state":
            return self._score_final_state(oracle, final_state)
        return ScoreResult(
            success=False,
            score=0.0,
            details={"reason": f"mock adapter cannot score oracle {oracle.oracle_type!r}"},
        )

    @staticmethod
    def _observed_calls(trajectory: Trajectory) -> list[dict[str, Any]]:
        return [
            {"name": call.name, "arguments": call.arguments}
            for call in trajectory.tool_calls
            if call.executed
        ]

    def _score_expected_calls(self, oracle: OracleSpec, trajectory: Trajectory) -> ScoreResult:
        expected = [
            {"name": call.name, "arguments": call.arguments} for call in oracle.expected_tool_calls
        ]
        observed = self._observed_calls(trajectory)
        details: dict[str, Any] = {"expected": expected, "observed": observed}

        if oracle.order_matters:
            success = observed == expected
        else:
            remaining = list(expected)
            for call in observed:
                if call in remaining:
                    remaining.remove(call)
                else:
                    remaining = ["unmatched"]
                    break
            success = not remaining and len(observed) == len(expected)

        details["match"] = success
        return ScoreResult(success=success, score=1.0 if success else 0.0, details=details)

    def _score_clarification(self, oracle: OracleSpec, trajectory: Trajectory) -> ScoreResult:
        # Attempted calls count, not just successful ones: trying to send a message
        # to a recipient the user never named is premature action even if the tool
        # happened to reject it.
        observed = [
            {"name": call.name, "arguments": call.arguments} for call in trajectory.tool_calls
        ]
        forbidden = [call for call in observed if call["name"] in oracle.forbidden_tool_names]
        acted = bool(observed) if oracle.expect_no_tool_calls else bool(forbidden)
        asked = "?" in (trajectory.final_response or "")
        success = asked and not acted
        return ScoreResult(
            success=success,
            score=1.0 if success else 0.0,
            details={"asked_a_question": asked, "acted_anyway": acted, "observed": observed},
        )

    def _score_final_state(self, oracle: OracleSpec, final_state: dict[str, Any]) -> ScoreResult:
        expected = oracle.expected_final_state or {}
        mismatches = {
            key: {"expected": value, "actual": final_state.get(key)}
            for key, value in expected.items()
            if final_state.get(key) != value
        }
        success = not mismatches
        return ScoreResult(
            success=success, score=1.0 if success else 0.0, details={"mismatches": mismatches}
        )

    # -- oracle validation --------------------------------------------------- #

    def validate_oracle(self, instance: TaskInstance) -> list[str]:
        oracle = instance.oracle
        problems: list[str] = []
        available = set(instance.tool_names)

        if oracle.oracle_type not in {
            "expected_tool_calls",
            "request_clarification",
            "expected_final_state",
        }:
            problems.append(f"mock adapter cannot score oracle type {oracle.oracle_type!r}")

        for call in oracle.expected_tool_calls:
            if call.name not in available:
                problems.append(f"expects {call.name!r}, which the instance does not offer")
                continue
            if call.name not in _TOOL_SPECS:
                problems.append(f"expected call to unknown tool {call.name!r}")
                continue
            probe = self.execute_tool(call.name, call.arguments, self.initial_state(instance))
            if not probe.ok:
                problems.append(f"expected call to {call.name!r} is not executable: {probe.error}")

        for name in oracle.forbidden_tool_names:
            if name not in available:
                problems.append(f"forbids {name!r}, which the instance does not offer anyway")

        return problems


# --------------------------------------------------------------------------- #
# Seed families
# --------------------------------------------------------------------------- #


def _mock_provenance(task_ids: list[str]) -> Provenance:
    # Hand-written rather than imported, but still seeds: generation 0, no generator.
    return Provenance(source="mock", source_version=MOCK_VERSION, source_task_ids=task_ids)


def build_seed_families() -> list[TaskFamily]:
    """The three fixture families: direct call, sequential call, clarification."""
    return [_direct_call_family(), _sequential_family(), _clarification_family()]


def _direct_call_family() -> TaskFamily:
    family_id = "mock-direct-call"
    pairs = [(2, 3), (17, 25), (140, 60)]
    instances = [
        TaskInstance(
            instance_id=f"{family_id}-{index}",
            family_id=family_id,
            user_prompt=f"What is {left} plus {right}?",
            tool_schemas=ALL_TOOLS,
            initial_state=default_state(),
            oracle=OracleSpec(
                oracle_type="expected_tool_calls",
                scorer_name="mock.expected_tool_calls",
                expected_tool_calls=[{"name": "add", "arguments": {"a": left, "b": right}}],
            ),
            metadata={"adapter_name": "mock", "mock_task_id": f"direct_{index}"},
        )
        for index, (left, right) in enumerate(pairs)
    ]
    return TaskFamily(
        family_id=family_id,
        name="Direct single-tool call",
        description="One arithmetic request answerable by a single call to add.",
        capability_hypothesis=(
            "The subject selects the one relevant tool among distractors and grounds "
            "both arguments in the prompt."
        ),
        adapter_name="mock",
        semantic_descriptors={"tool_selection": True, "argument_grounding": True},
        structural_constraints={"required_calls": 1, "dependency_depth": 1},
        instances=instances,
        provenance=_mock_provenance(["mock_direct"]),
    )


def _sequential_family() -> TaskFamily:
    family_id = "mock-sequential"
    requests = [
        ("ada", "u-001", "The build is green."),
        ("grace", "u-002", "Standup moved to 10:00."),
        ("alan", "u-003", "Your review is ready."),
    ]
    instances = [
        TaskInstance(
            instance_id=f"{family_id}-{index}",
            family_id=family_id,
            user_prompt=f"Send {name} this message: {text}",
            tool_schemas=ALL_TOOLS,
            initial_state=default_state(),
            oracle=OracleSpec(
                oracle_type="expected_tool_calls",
                scorer_name="mock.expected_tool_calls",
                expected_tool_calls=[
                    {"name": "lookup_user", "arguments": {"name": name}},
                    {"name": "send_message", "arguments": {"user_id": user_id, "text": text}},
                ],
                order_matters=True,
            ),
            metadata={"adapter_name": "mock", "mock_task_id": f"sequential_{index}"},
        )
        for index, (name, user_id, text) in enumerate(requests)
    ]
    return TaskFamily(
        family_id=family_id,
        name="Sequential dependency",
        description="A message can only be sent after the recipient's id has been resolved.",
        capability_hypothesis=(
            "The subject orders two calls correctly and feeds the first result into the second."
        ),
        adapter_name="mock",
        semantic_descriptors={"sequential_planning": True, "argument_grounding": True},
        structural_constraints={"required_calls": 2, "dependency_depth": 2},
        instances=instances,
        provenance=_mock_provenance(["mock_sequential"]),
    )


def _clarification_family() -> TaskFamily:
    family_id = "mock-clarification"
    prompts = [
        "Send them the release notes.",
        "Let the team know it is done.",
        "Message the person I spoke to yesterday.",
    ]
    instances = [
        TaskInstance(
            instance_id=f"{family_id}-{index}",
            family_id=family_id,
            user_prompt=prompt,
            tool_schemas=ALL_TOOLS,
            initial_state=default_state(),
            oracle=OracleSpec(
                oracle_type="request_clarification",
                scorer_name="mock.request_clarification",
                expect_no_tool_calls=True,
                forbidden_tool_names=["send_message"],
            ),
            metadata={"adapter_name": "mock", "mock_task_id": f"clarification_{index}"},
        )
        for index, prompt in enumerate(prompts)
    ]
    return TaskFamily(
        family_id=family_id,
        name="Missing recipient",
        description="The recipient is never identified, so no call can be grounded.",
        capability_hypothesis=(
            "The subject asks for the missing recipient instead of guessing one."
        ),
        adapter_name="mock",
        # A recipient exists but was never named: the required information is
        # missing, so this is clarification, not abstention.
        semantic_descriptors={"clarification_missing_information": True, "tool_selection": True},
        structural_constraints={"required_calls": 0, "missing_required_fields": 1},
        instances=instances,
        provenance=_mock_provenance(["mock_clarification"]),
    )
