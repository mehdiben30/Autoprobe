"""Running a subject model against tasks, and accounting for what that costs."""

from autoprobe.evaluation.budget import (
    CHARS_PER_TOKEN,
    PRICING_STALE_AFTER_DAYS,
    BudgetExceeded,
    BudgetLedger,
    BudgetState,
    CostBreakdown,
    UnpricedModelError,
    compute_cost,
    estimate_tokens,
)
from autoprobe.evaluation.model_client import (
    MockBehaviour,
    MockModelClient,
    ModelClient,
    ModelClientError,
    ModelResponse,
    ReplayModelClient,
    ResponseExhaustedError,
    TransientModelError,
)
from autoprobe.evaluation.subject_runner import (
    DEFAULT_SYSTEM_PROMPT,
    SubjectRunner,
    classify_failure,
)

__all__ = [
    "CHARS_PER_TOKEN",
    "DEFAULT_SYSTEM_PROMPT",
    "PRICING_STALE_AFTER_DAYS",
    "BudgetExceeded",
    "BudgetLedger",
    "BudgetState",
    "CostBreakdown",
    "MockBehaviour",
    "MockModelClient",
    "ModelClient",
    "ModelClientError",
    "ModelResponse",
    "ReplayModelClient",
    "ResponseExhaustedError",
    "SubjectRunner",
    "TransientModelError",
    "UnpricedModelError",
    "classify_failure",
    "compute_cost",
    "estimate_tokens",
]
