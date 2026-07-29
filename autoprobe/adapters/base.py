"""The contract every benchmark must satisfy to be probed by AutoProbe.

An adapter owns four things a benchmark does not share with any other: how its
tasks are loaded, how its tools execute, how a trajectory is scored, and whether
an oracle is runnable at all. Everything above this line (generation, validation,
archive, metrics) is benchmark-agnostic.

Tool failures are *results*, not exceptions: a model calling a tool with a missing
argument is data about the model, and must reach the trajectory rather than abort
the run.
"""

import copy
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import Field

from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import TaskInstance
from autoprobe.schemas.trajectory import ScoreResult, Trajectory

#: Why a call was refused, in adapter-independent terms. The adapter knows this;
#: the runner would otherwise have to guess it by reading error strings.
FailureReason = Literal[
    "unknown_tool",
    "missing_argument",
    "unexpected_argument",
    "bad_argument_type",
    "not_found",
    "precondition_failed",
]


class ToolExecutionResult(StrictModel):
    """Outcome of one tool call, plus the state that follows it.

    The new state is returned rather than mutated in place so a caller can always
    tell what a call changed, and so a failed call cannot leave a half-updated world.
    """

    ok: bool
    result: Any = None
    error: str | None = None
    reason_code: FailureReason | None = None
    state: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def success(cls, result: Any, state: dict[str, Any]) -> "ToolExecutionResult":
        return cls(ok=True, result=result, state=state)

    @classmethod
    def failure(
        cls, error: str, state: dict[str, Any], reason_code: FailureReason | None = None
    ) -> "ToolExecutionResult":
        return cls(ok=False, error=error, reason_code=reason_code, state=state)


class BenchmarkAdapter(ABC):
    """Base class for benchmark integrations (mock, BFCL, ToolSandbox)."""

    #: Matches TaskFamily.adapter_name. A family may never mix two of these.
    name: str = "abstract"

    #: False for statically-checked benchmarks (BFCL's AST categories): the model
    #: emits calls, nothing runs them, and the calls are matched against ground
    #: truth. The runner must then stop after the first assistant turn rather than
    #: feed back invented tool results.
    executes_tools: bool = True

    @abstractmethod
    def load_seed_instances(self) -> list[TaskInstance]:
        """Every seed task this adapter provides, already normalised."""

    @abstractmethod
    def execute_tool(
        self, name: str, arguments: dict[str, Any], state: dict[str, Any]
    ) -> ToolExecutionResult:
        """Run one tool call against ``state``. Never raises on model error."""

    @abstractmethod
    def score_trajectory(
        self, instance: TaskInstance, trajectory: Trajectory, final_state: dict[str, Any]
    ) -> ScoreResult:
        """Judge a completed trajectory against the instance's oracle."""

    @abstractmethod
    def validate_oracle(self, instance: TaskInstance) -> list[str]:
        """Problems that make this instance's oracle unusable.

        Returns an empty list when the oracle is executable against this adapter.
        Phase 10's validation pipeline aggregates these into a ValidationReport.
        """

    def initial_state(self, instance: TaskInstance) -> dict[str, Any]:
        """A private copy of the instance's starting state, safe to mutate."""
        return copy.deepcopy(instance.initial_state)
