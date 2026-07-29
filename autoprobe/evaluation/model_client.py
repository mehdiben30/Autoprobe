"""Model clients: the only place a trajectory can come from.

The split that matters here is between *our* failures and *the model's*. A refused
connection is a `ModelClientError` and never reaches a score; a model calling the
wrong tool is a perfectly ordinary response that the scorer will mark as failed.
Conflating the two would let an outage look like an incapacity.

Two offline implementations:

* `MockModelClient` -- synthesises a response from a chosen behaviour, so every
  branch of the runner can be exercised without a network or a bill.
* `ReplayModelClient` -- replays recorded responses, so a trajectory can be
  re-scored after a scorer change without paying for it twice.
"""

import json
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import Field

from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import OracleSpec, TaskInstance, extract_tool_name
from autoprobe.schemas.trajectory import Message, TokenUsage, ToolCall


class ModelClientError(RuntimeError):
    """Our fault, not the model's: transport, auth, quota, malformed HTTP.

    Runs that end this way are recorded as infrastructure errors and excluded from
    pass rates.
    """


class TransientModelError(ModelClientError):
    """A `ModelClientError` worth retrying (timeout, 429, 5xx). Used from Phase 8."""


class ResponseExhaustedError(ModelClientError):
    """A replay ran out of recorded responses before the trajectory finished."""


class ModelResponse(StrictModel):
    """One assistant turn: some text, some tool calls, and what it cost."""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = "unknown"
    finish_reason: str | None = None

    def as_message(self) -> Message:
        return Message(role="assistant", content=self.content, tool_calls=self.tool_calls)


class ModelClient(ABC):
    """Anything that can produce an assistant turn from a conversation."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def begin_instance(self, instance: TaskInstance) -> None:  # noqa: B027 - optional hook
        """Announce which instance the next trajectory belongs to.

        Deliberately concrete and empty: real providers ignore it, so making it
        abstract would force every one of them to write a stub. Offline clients do
        need it -- a mock cannot know what a correct answer looks like without the
        instance's oracle, and a replay needs to select the right recording.
        """

    @abstractmethod
    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        """Produce the next assistant turn."""

    def complete_structured(
        self,
        messages: list[Message],
        schema: dict[str, Any],
        schema_name: str = "response",
    ) -> dict[str, Any]:
        """Produce a JSON object conforming to ``schema``. Used by the scientist."""
        raise NotImplementedError(
            f"{type(self).__name__} cannot produce structured output; "
            f"the scientist needs a client that can"
        )


#: What a mock subject does. Each maps to a failure mode the pipeline must handle.
MockBehaviour = Literal[
    "succeed",
    "fail",
    "wrong_tool",
    "invented_argument",
    "malformed_arguments",
    "clarify",
    "loop",
    "infrastructure_error",
]


class MockModelClient(ModelClient):
    """A scriptable subject. Deterministic, free, and never touches the network."""

    def __init__(
        self,
        behaviour: MockBehaviour = "succeed",
        *,
        model_name: str = "mock-subject",
        usage_per_call: TokenUsage | None = None,
        structured_responses: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(model_name)
        self.behaviour: MockBehaviour = behaviour
        #: Zero by default so an offline pilot provably spends nothing.
        self.usage_per_call = usage_per_call or TokenUsage()
        self.call_count = 0
        #: Replayed in order by complete_structured, so an offline pilot can drive
        #: the scientist without a network or a bill.
        self.structured_responses = list(structured_responses or [])
        self.structured_calls = 0
        self._instance: TaskInstance | None = None
        self._turn = 0

    def complete_structured(
        self,
        messages: list[Message],
        schema: dict[str, Any],
        schema_name: str = "response",
    ) -> dict[str, Any]:
        self.structured_calls += 1
        if not self.structured_responses:
            raise ResponseExhaustedError(
                f"{self.model_name} has no scripted structured response left for {schema_name!r}"
            )
        payload = self.structured_responses.pop(0)
        if isinstance(payload, Exception):  # pragma: no cover - scripted failure
            raise payload
        return payload

    def begin_instance(self, instance: TaskInstance) -> None:
        self._instance = instance
        self._turn = 0

    @property
    def _oracle(self) -> OracleSpec | None:
        return self._instance.oracle if self._instance else None

    def _call(self, name: str, arguments: dict[str, Any], **extra: Any) -> ToolCall:
        return ToolCall(
            call_id=f"mock-call-{self.call_count}-{self._turn}",
            name=name,
            arguments=arguments,
            raw_arguments=json.dumps(arguments),
            **extra,
        )

    def _respond(self, **fields: Any) -> ModelResponse:
        return ModelResponse(model=self.model_name, usage=self.usage_per_call, **fields)

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        self.call_count += 1
        turn = self._turn
        self._turn += 1

        if self.behaviour == "infrastructure_error":
            raise ModelClientError("mock transport failure")

        available = [name for name in (extract_tool_name(tool) for tool in tools) if name]
        expected = list(self._oracle.expected_tool_calls) if self._oracle else []

        if self.behaviour == "clarify":
            return self._respond(content="Which user should I send it to?", finish_reason="stop")

        if self.behaviour == "fail":
            return self._respond(content="Done.", finish_reason="stop")

        if self.behaviour == "loop":
            name = available[0] if available else "add"
            return self._respond(tool_calls=[self._call(name, {"a": 1, "b": 1})])

        if self.behaviour == "malformed_arguments":
            if turn > 0:
                return self._respond(content="I could not complete that.", finish_reason="stop")
            name = expected[0].name if expected else (available[0] if available else "add")
            broken = '{"a": 1, "b":'
            return self._respond(
                tool_calls=[
                    ToolCall(
                        call_id=f"mock-call-{self.call_count}-{turn}",
                        name=name,
                        arguments={},
                        raw_arguments=broken,
                        parse_error="Expecting value: line 1 column 13 (char 12)",
                    )
                ]
            )

        if self.behaviour == "wrong_tool":
            if turn > 0:
                return self._respond(content="Done.", finish_reason="stop")
            target = expected[0].name if expected else None
            alternatives = [name for name in available if name != target]
            name = alternatives[0] if alternatives else "nonexistent_tool"
            return self._respond(tool_calls=[self._call(name, _plausible_arguments(name))])

        if self.behaviour == "invented_argument":
            if turn > 0 or not expected:
                return self._respond(content="Done.", finish_reason="stop")
            first = expected[0]
            return self._respond(
                tool_calls=[self._call(first.name, {**first.arguments, "priority": "high"})]
            )

        # "succeed": do exactly what the oracle asks for.
        if self._oracle and self._oracle.oracle_type == "request_clarification":
            return self._respond(
                content="Who should receive this message?",
                finish_reason="stop",
            )
        if turn < len(expected):
            step = expected[turn]
            return self._respond(tool_calls=[self._call(step.name, dict(step.arguments))])
        return self._respond(content="All done.", finish_reason="stop")


class ReplayModelClient(ModelClient):
    """Replays recorded responses, keyed by instance."""

    def __init__(
        self,
        responses_by_instance: dict[str, list[ModelResponse]],
        *,
        model_name: str = "replay",
    ) -> None:
        super().__init__(model_name)
        self._responses = {key: list(value) for key, value in responses_by_instance.items()}
        self._queue: list[ModelResponse] = []
        self._instance_id: str | None = None

    def begin_instance(self, instance: TaskInstance) -> None:
        self._instance_id = instance.instance_id
        if instance.instance_id not in self._responses:
            raise ResponseExhaustedError(f"no recorded responses for {instance.instance_id!r}")
        self._queue = list(self._responses[instance.instance_id])

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        if not self._queue:
            raise ResponseExhaustedError(
                f"recording for {self._instance_id!r} ran out before the trajectory ended"
            )
        return self._queue.pop(0)


def _plausible_arguments(name: str) -> dict[str, Any]:
    """Well-formed arguments for the mock tools, so a wrong *choice* is the only error."""
    return {
        "add": {"a": 1, "b": 1},
        "lookup_user": {"name": "ada"},
        "send_message": {"user_id": "u-001", "text": "hello"},
    }.get(name, {})
