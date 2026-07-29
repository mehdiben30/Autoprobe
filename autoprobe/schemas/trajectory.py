"""Trajectory schemas: what the subject did, and what it cost.

A ``RunRecord`` is the atomic result unit and is append-only: one attempt at one
instance by one subject model. Everything downstream (metrics, failure analysis,
budget accounting) reads these records rather than recomputing anything.
"""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, NonNegativeInt, model_validator

from autoprobe.schemas.base import StrictModel, UnitInterval

MessageRole = Literal["system", "user", "assistant", "tool"]

#: Why the loop stopped. Anything other than "final_answer" is a truncated attempt.
StopReason = Literal["final_answer", "max_turns", "max_tool_calls", "timeout", "error"]

#: The one error type that is ours, not the subject's. Kept as a constant because
#: metrics must exclude these runs rather than score them as failures. The rest of
#: the taxonomy is configuration (configs/error_types.yaml, Phase 17).
INFRASTRUCTURE_ERROR = "infrastructure_error"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ToolCall(StrictModel):
    """A tool call requested by the subject, and its outcome once executed.

    ``raw_arguments`` is retained even when parsing succeeds: distinguishing
    "malformed JSON" from "invented argument" during failure analysis needs the
    text the model actually emitted, not the reconstruction.
    """

    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    parse_error: str | None = None
    executed: bool = False
    result: Any = None
    error: str | None = None
    #: Adapter-independent reason the call was refused (see adapters.base.FailureReason).
    #: Typed loosely to keep the schema layer free of adapter imports.
    failure_reason: str | None = None
    latency_seconds: NonNegativeFloat | None = None


class Message(StrictModel):
    """One turn of the conversation, in the shape the model API expects."""

    role: MessageRole
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    @model_validator(mode="after")
    def _check_role_payload(self) -> "Message":
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("a tool message must reference its tool_call_id")
        if self.role != "assistant" and self.tool_calls:
            raise ValueError(f"a {self.role!r} message cannot carry tool_calls")
        return self


class Trajectory(StrictModel):
    """The full record of one attempt, before scoring."""

    messages: list[Message] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    final_state: dict[str, Any] = Field(default_factory=dict)
    stop_reason: StopReason = "final_answer"
    turns_used: NonNegativeInt = 0
    final_response: str | None = None

    @property
    def executed_tool_calls(self) -> list[ToolCall]:
        return [call for call in self.tool_calls if call.executed]


class ScoreResult(StrictModel):
    """The adapter's verdict on a trajectory.

    ``details`` carries the native scorer's output so a wrapped BFCL result stays
    inspectable instead of collapsing to a boolean.
    """

    success: bool
    score: UnitInterval
    details: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(StrictModel):
    """Usage as reported by the provider. Never estimated after the fact."""

    input_tokens: NonNegativeInt = 0
    cached_input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0

    @model_validator(mode="after")
    def _check_cached_subset(self) -> "TokenUsage":
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                f"cached_input_tokens ({self.cached_input_tokens}) cannot exceed "
                f"input_tokens ({self.input_tokens}); cached tokens are billed as a "
                f"discounted subset of the input"
            )
        return self


class RunRecord(StrictModel):
    """One scored attempt. The append-only unit of everything downstream."""

    run_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    strategy: str = Field(min_length=1)
    family_id: str = Field(min_length=1)
    instance_id: str = Field(min_length=1)
    repetition: NonNegativeInt
    subject_model: str = Field(min_length=1)

    success: bool
    score: UnitInterval
    #: Validated against configs/error_types.yaml at analysis time, not here: the
    #: taxonomy is configuration and must be extensible without a schema change.
    error_type: str | None = None

    messages: list[Message] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    final_state: dict[str, Any] = Field(default_factory=dict)
    stop_reason: StopReason = "final_answer"

    input_tokens: NonNegativeInt = 0
    cached_input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    estimated_cost_usd: NonNegativeFloat = 0.0
    latency_seconds: NonNegativeFloat = 0.0
    created_at: datetime = Field(default_factory=_utcnow)

    @model_validator(mode="after")
    def _check_outcome_is_coherent(self) -> "RunRecord":
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                f"cached_input_tokens ({self.cached_input_tokens}) cannot exceed "
                f"input_tokens ({self.input_tokens})"
            )
        if self.success and self.error_type is not None:
            raise ValueError(f"a successful run cannot carry error_type {self.error_type!r}")
        return self

    @property
    def is_infrastructure_error(self) -> bool:
        return self.error_type == INFRASTRUCTURE_ERROR

    @property
    def is_subject_failure(self) -> bool:
        """A failure attributable to the subject model.

        Infrastructure errors are excluded: they say nothing about the model's
        capability and must not be counted in pass rates.
        """
        return not self.success and not self.is_infrastructure_error

    @property
    def counts_towards_pass_rate(self) -> bool:
        return not self.is_infrastructure_error
