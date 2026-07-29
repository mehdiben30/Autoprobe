"""Checkpoint schema and RNG serialisation.

A checkpoint holds only what cannot be recomputed from the ledgers. Which runs
completed is *derived* from runs.jsonl rather than mirrored here: two sources of
truth for the same fact will eventually disagree, and the ledger is the one that
survives a crash.

What genuinely cannot be derived is the random state. Restoring it is what makes
a resumed experiment take the same path as an uninterrupted one -- without it,
"reproducible with seed N" is only true for runs that were never interrupted.
"""

import random
from datetime import datetime, timezone
from typing import Any

from pydantic import Field, NonNegativeFloat, NonNegativeInt

from autoprobe.schemas.base import StrictModel


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def encode_rng_state(rng: random.Random) -> dict[str, Any]:
    """Serialise a Random's internal state to JSON-safe primitives."""
    version, internal, gauss_next = rng.getstate()
    return {"version": version, "internal": list(internal), "gauss_next": gauss_next}


def decode_rng_state(payload: dict[str, Any]) -> tuple[int, tuple[int, ...], float | None]:
    """Rebuild the tuple ``Random.setstate`` expects (JSON turns tuples into lists)."""
    try:
        return (int(payload["version"]), tuple(payload["internal"]), payload["gauss_next"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"malformed RNG state: {payload!r}") from error


def restore_rng(payload: dict[str, Any]) -> random.Random:
    """Return a Random positioned exactly where the checkpointed one had stopped."""
    rng = random.Random()
    rng.setstate(decode_rng_state(payload))
    return rng


class Checkpoint(StrictModel):
    """Resume point for one experiment.

    Counters are cheap to store and expensive to recompute correctly (an attempt
    that was rejected leaves no ledger entry of its own cost), so they live here.
    """

    experiment_id: str = Field(min_length=1)
    strategy: str | None = None

    iteration: NonNegativeInt = 0
    generator_attempts: NonNegativeInt = 0
    accepted_families: NonNegativeInt = 0
    rejected_families: NonNegativeInt = 0
    subject_trajectories: NonNegativeInt = 0

    #: Mirror of the ledger in budget.json, which stays authoritative (Phase 7).
    #: Kept here so a resume can detect a budget file that disagrees.
    spent_usd: NonNegativeFloat = 0.0

    rng_state: dict[str, Any] | None = None
    last_family_id: str | None = None
    updated_at: datetime = Field(default_factory=_utcnow)
    schema_version: int = 1

    @classmethod
    def start(cls, experiment_id: str, strategy: str | None, rng: random.Random) -> "Checkpoint":
        return cls(
            experiment_id=experiment_id,
            strategy=strategy,
            rng_state=encode_rng_state(rng),
        )

    def with_rng(self, rng: random.Random) -> "Checkpoint":
        """Return a copy carrying the current random state and a fresh timestamp."""
        return self.model_copy(update={"rng_state": encode_rng_state(rng), "updated_at": _utcnow()})

    def rng(self) -> random.Random:
        """The Random this checkpoint was saved with, or a fresh one if none was stored."""
        if self.rng_state is None:
            return random.Random()
        return restore_rng(self.rng_state)
