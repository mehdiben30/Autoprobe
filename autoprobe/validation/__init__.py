"""The validation pipeline: nothing invalid enters an experiment.

Six stages, each with its own module and its own reasons:

1. **schema**      -- identifiers, cardinality, tools;
2. **cohesion**    -- one capability, one adapter, one scorer, varied instances;
3. **environment** -- the tools exist and the expected calls can run;
4. **niche**       -- descriptors recomputed, never taken from the proposer;
5. **oracle**      -- accepts a reference trajectory, rejects a wrong one;
6. **novelty**     -- not a rewording of something already archived.

A rejected family stays on record with its reasons: traceable, reusable as
feedback, and permanently barred from the archive.
"""

from autoprobe.validation.base import CheckResult
from autoprobe.validation.cohesion import check_cohesion
from autoprobe.validation.environment import check_environment
from autoprobe.validation.niche import assign_niche, check_niche, recomputed_descriptors
from autoprobe.validation.novelty import check_novelty
from autoprobe.validation.oracle import (
    check_oracles,
    incorrect_trajectory,
    reference_trajectories,
)
from autoprobe.validation.pipeline import (
    MAX_FEEDBACK_REASONS,
    ValidationReport,
    apply_verdict,
    validate_family,
)
from autoprobe.validation.schema import check_schema

__all__ = [
    "MAX_FEEDBACK_REASONS",
    "CheckResult",
    "ValidationReport",
    "apply_verdict",
    "assign_niche",
    "check_cohesion",
    "check_environment",
    "check_niche",
    "check_novelty",
    "check_oracles",
    "check_schema",
    "incorrect_trajectory",
    "recomputed_descriptors",
    "reference_trajectories",
    "validate_family",
]
