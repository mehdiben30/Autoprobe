"""The evaluation loop: one instance in, one scored `RunRecord` out.

The loop is deliberately dull. It sends the conversation, executes whatever tool
calls come back, appends their results, and stops on a final answer or a limit.
Everything interesting is in the adapter (what tools do) and the oracle (what
counts as correct).

Two rules the loop must never break:

* a tool error is fed back to the model, not raised -- recovering from a bad call
  is part of what is being measured;
* a client failure is recorded as an infrastructure error, so our outage is never
  scored as the model's incapacity.
"""

import json
import time
import uuid
from typing import Any

from autoprobe.adapters.base import BenchmarkAdapter
from autoprobe.evaluation.model_client import ModelClient, ModelClientError
from autoprobe.schemas.experiment import RunLimits
from autoprobe.schemas.task import TaskFamily, TaskInstance
from autoprobe.schemas.trajectory import (
    INFRASTRUCTURE_ERROR,
    Message,
    RunRecord,
    ScoreResult,
    StopReason,
    TokenUsage,
    ToolCall,
    Trajectory,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful assistant with access to tools. Call a tool only when the "
    "request requires it and every required argument is grounded in what the user "
    "told you. If information you need is missing, ask for it instead of guessing."
)


def _new_run_id() -> str:
    return f"run-{uuid.uuid4().hex[:12]}"


#: Adapter failure reasons mapped onto the error taxonomy. The adapter says *why*
#: a call was refused; only the naming of that reason belongs here.
_REASON_TO_ERROR_TYPE = {
    "unknown_tool": "wrong_tool",
    "missing_argument": "malformed_arguments",
    "bad_argument_type": "malformed_arguments",
    "unexpected_argument": "invented_argument",
    "not_found": "invented_argument",
    "precondition_failed": "dependency_violation",
}


def classify_failure(
    instance: TaskInstance, trajectory: Trajectory, score: ScoreResult
) -> str | None:
    """A minimal, rule-based error type.

    Phase 17 replaces this with the full analyser over configs/error_types.yaml.
    Until then this assigns only what the trajectory proves and falls back to
    "unknown" rather than guessing -- `stop_reason` on the record keeps the detail
    that this coarse label drops.
    """
    if score.success:
        return None

    executed = trajectory.executed_tool_calls
    if any(call.parse_error for call in trajectory.tool_calls):
        return "malformed_arguments"
    if trajectory.stop_reason in {"max_turns", "max_tool_calls", "timeout"}:
        return "unknown"

    oracle = instance.oracle
    if oracle.oracle_type == "request_clarification":
        return "premature_action" if trajectory.tool_calls else "missing_clarification"

    # A call the model made but the environment refused: the adapter already said why.
    for call in trajectory.tool_calls:
        if not call.executed and call.failure_reason in _REASON_TO_ERROR_TYPE:
            return _REASON_TO_ERROR_TYPE[call.failure_reason]

    expected_names = [call.name for call in oracle.expected_tool_calls]
    observed_names = [call.name for call in executed]
    if expected_names and not executed:
        return "missing_tool_call"
    if observed_names != expected_names:
        if set(observed_names) - set(expected_names):
            return "wrong_tool"
        if len(observed_names) > len(expected_names):
            return "unnecessary_tool"
        return "missing_tool_call"
    return "wrong_final_answer"


class SubjectRunner:
    """Drives a subject model through instances of a family."""

    def __init__(
        self,
        adapter: BenchmarkAdapter,
        client: ModelClient,
        *,
        limits: RunLimits | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.adapter = adapter
        self.client = client
        self.limits = limits or RunLimits()
        self.system_prompt = system_prompt

    # -- public API --------------------------------------------------------- #

    def run_instance(
        self,
        instance: TaskInstance,
        *,
        experiment_id: str = "offline",
        strategy: str = "none",
        repetition: int = 0,
        run_id: str | None = None,
    ) -> RunRecord:
        """Run one attempt and score it. Never raises on model or tool failure."""
        started = time.monotonic()
        self.client.begin_instance(instance)

        try:
            trajectory, usage = self._drive(instance)
        except ModelClientError as error:
            return self._infrastructure_record(
                instance,
                experiment_id=experiment_id,
                strategy=strategy,
                repetition=repetition,
                run_id=run_id or _new_run_id(),
                reason=str(error),
                latency=time.monotonic() - started,
            )

        score = self.adapter.score_trajectory(instance, trajectory, trajectory.final_state)
        return RunRecord(
            run_id=run_id or _new_run_id(),
            experiment_id=experiment_id,
            strategy=strategy,
            family_id=instance.family_id,
            instance_id=instance.instance_id,
            repetition=repetition,
            subject_model=self.client.model_name,
            success=score.success,
            score=score.score,
            error_type=classify_failure(instance, trajectory, score),
            messages=trajectory.messages,
            tool_calls=trajectory.tool_calls,
            final_state=trajectory.final_state,
            stop_reason=trajectory.stop_reason,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            output_tokens=usage.output_tokens,
            latency_seconds=time.monotonic() - started,
        )

    def evaluate_family(
        self,
        family: TaskFamily,
        runs_per_instance: int = 1,
        *,
        experiment_id: str = "offline",
        strategy: str = "none",
        skip: set[tuple[str, str, int]] | None = None,
    ) -> list[RunRecord]:
        """Run every instance ``runs_per_instance`` times.

        ``skip`` holds ``(family_id, instance_id, repetition)`` keys already on
        disk, so a resumed experiment does not pay for the same run twice.
        """
        already_done = skip or set()
        records: list[RunRecord] = []
        for instance in family.instances:
            for repetition in range(runs_per_instance):
                if (family.family_id, instance.instance_id, repetition) in already_done:
                    continue
                records.append(
                    self.run_instance(
                        instance,
                        experiment_id=experiment_id,
                        strategy=strategy,
                        repetition=repetition,
                    )
                )
        return records

    # -- the loop ----------------------------------------------------------- #

    def _drive(self, instance: TaskInstance) -> tuple[Trajectory, TokenUsage]:
        state = self.adapter.initial_state(instance)
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=instance.user_prompt),
        ]
        all_calls: list[ToolCall] = []
        usage = TokenUsage()
        started = time.monotonic()
        stop_reason: StopReason = "max_turns"
        final_response: str | None = None
        turns_used = 0

        for _ in range(self.limits.max_turns):
            turns_used += 1
            response = self.client.complete(messages, instance.tool_schemas)
            usage = _accumulate(usage, response.usage)
            messages.append(response.as_message())

            if not response.tool_calls:
                final_response = response.content
                stop_reason = "final_answer"
                break

            if not self.adapter.executes_tools:
                # Statically-checked benchmark: record what was emitted and stop.
                # Continuing would require inventing tool results the benchmark
                # never defined, which would change what the model does next.
                all_calls.extend(response.tool_calls)
                final_response = response.content
                stop_reason = "final_answer"
                break

            hit_call_limit = False
            for call in response.tool_calls:
                if len(all_calls) >= self.limits.max_tool_calls:
                    hit_call_limit = True
                    break
                executed = self._execute(call, instance, state)
                state = executed.state
                all_calls.append(executed.call)
                messages.append(
                    Message(
                        role="tool",
                        tool_call_id=executed.call.call_id,
                        name=executed.call.name,
                        content=executed.content,
                    )
                )
            if hit_call_limit:
                stop_reason = "max_tool_calls"
                break

            if time.monotonic() - started > self.limits.timeout_seconds:
                stop_reason = "timeout"
                break

        trajectory = Trajectory(
            messages=messages,
            tool_calls=all_calls,
            final_state=state,
            stop_reason=stop_reason,
            turns_used=turns_used,
            final_response=final_response,
        )
        return trajectory, usage

    def _execute(
        self, call: ToolCall, instance: TaskInstance, state: dict[str, Any]
    ) -> "_ExecutedCall":
        """Validate then run one call. Every failure becomes feedback, never an exception."""
        if call.parse_error:
            return _ExecutedCall(
                call=call.model_copy(update={"executed": False, "error": call.parse_error}),
                content=f"error: arguments were not valid JSON ({call.parse_error})",
                state=state,
            )

        if call.name not in set(instance.tool_names):
            message = f"error: no tool named {call.name!r} is available"
            return _ExecutedCall(
                call=call.model_copy(
                    update={
                        "executed": False,
                        "error": message,
                        "failure_reason": "unknown_tool",
                    }
                ),
                content=message,
                state=state,
            )

        started = time.monotonic()
        outcome = self.adapter.execute_tool(call.name, call.arguments, state)
        latency = time.monotonic() - started

        if not outcome.ok:
            return _ExecutedCall(
                call=call.model_copy(
                    update={
                        "executed": False,
                        "error": outcome.error,
                        "failure_reason": outcome.reason_code,
                        "latency_seconds": latency,
                    }
                ),
                content=f"error: {outcome.error}",
                state=outcome.state,
            )

        return _ExecutedCall(
            call=call.model_copy(
                update={"executed": True, "result": outcome.result, "latency_seconds": latency}
            ),
            content=_render(outcome.result),
            state=outcome.state,
        )

    def _infrastructure_record(
        self,
        instance: TaskInstance,
        *,
        experiment_id: str,
        strategy: str,
        repetition: int,
        run_id: str,
        reason: str,
        latency: float,
    ) -> RunRecord:
        return RunRecord(
            run_id=run_id,
            experiment_id=experiment_id,
            strategy=strategy,
            family_id=instance.family_id,
            instance_id=instance.instance_id,
            repetition=repetition,
            subject_model=self.client.model_name,
            success=False,
            score=0.0,
            error_type=INFRASTRUCTURE_ERROR,
            stop_reason="error",
            final_state={},
            latency_seconds=latency,
            messages=[Message(role="system", content=f"infrastructure error: {reason}")],
        )


class _ExecutedCall:
    """Internal triple: the updated call, what the model sees, and the new state."""

    __slots__ = ("call", "content", "state")

    def __init__(self, call: ToolCall, content: str, state: dict[str, Any]) -> None:
        self.call = call
        self.content = content
        self.state = state


def _accumulate(total: TokenUsage, delta: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=total.input_tokens + delta.input_tokens,
        cached_input_tokens=total.cached_input_tokens + delta.cached_input_tokens,
        output_tokens=total.output_tokens + delta.output_tokens,
    )


def _render(result: Any) -> str:
    """Render a tool result as the text the model will read back."""
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False)
