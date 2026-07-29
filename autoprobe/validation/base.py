"""The shape of a validation verdict.

Every check returns the same thing, so the pipeline can run them uniformly and a
rejection always carries a reason a generator can act on. A check that fails
without saying why is only marginally better than no check.
"""

from typing import Any

from pydantic import Field

from autoprobe.schemas.base import StrictModel


class CheckResult(StrictModel):
    """The outcome of one validation stage."""

    name: str = Field(min_length=1)
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(cls, name: str, **details: Any) -> "CheckResult":
        return cls(name=name, passed=True, details=details)

    @classmethod
    def failed(cls, name: str, reasons: list[str], **details: Any) -> "CheckResult":
        return cls(name=name, passed=False, reasons=reasons, details=details)

    @classmethod
    def from_reasons(cls, name: str, reasons: list[str], **details: Any) -> "CheckResult":
        """Passed exactly when nothing was found wrong."""
        return cls(name=name, passed=not reasons, reasons=reasons, details=details)
