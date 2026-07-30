"""AutoProbe: a weighted heuristic over three signals.

    score = 0.5 * coverage_gap + 0.3 * uncertainty + 0.2 * recent_discovery_yield

This is an **autotelic heuristic, not meta-learning**. Nothing here is trained,
and the weights are fixed configuration rather than something the system adjusts
from its own results. Saying so matters: a hand-tuned weighted sum that is
reported as "learned" would claim a result the experiment never produced.

The three terms answer three different questions:

* **coverage_gap** -- is there map left to fill here?
* **uncertainty** -- do we actually know how the subject does here, or is our
  estimate resting on one family that happened to pass?
* **recent_discovery_yield** -- has aiming here paid off lately?

Coverage alone would stop being informative the moment every niche held one
family. Uncertainty alone would circle a single ambiguous cell forever. Yield
alone would mine an exhausted seam. Each term covers a way the other two fail.
"""

import random
from collections.abc import Mapping

from autoprobe.archive.qd_archive import QDArchive
from autoprobe.archive.selection import select_parents as sample_entries
from autoprobe.exploration.base import (
    ExplorationMemory,
    ExplorationStrategy,
    SelectionTarget,
    best_by_score,
)
from autoprobe.schemas.experiment import DEFAULT_AUTOPROBE_WEIGHTS
from autoprobe.schemas.task import TaskFamily


def coverage_gap(archive: QDArchive, niche_id: str) -> float:
    """1.0 for an empty niche, decaying as it fills.

    Graded rather than binary: once every niche holds one family a binary gap
    would be zero everywhere and the term would go silent exactly when the
    interesting question -- is one family enough to trust? -- starts to matter.
    """
    return 1.0 / (1.0 + len(archive.families_in_niche(niche_id)))


def uncertainty(archive: QDArchive, niche_id: str) -> float:
    """How unsure the archive is about the subject's ability here, in [0, 1].

    Per family, ``4p(1-p)`` peaks at a pass rate of 0.5 and falls to zero at 0 or
    1: a family the subject always passes, or always fails, is settled. Their
    spread is added, because two families disagreeing is itself uncertainty about
    the capability rather than about any one task.
    """
    entries = [e for e in archive.families_in_niche(niche_id) if e.evaluation is not None]
    if not entries:
        return 1.0  # nothing measured here at all

    rates = [entry.evaluation.pass_rate for entry in entries]
    within = sum(4.0 * rate * (1.0 - rate) for rate in rates) / len(rates)
    if len(rates) < 2:
        return within
    mean = sum(rates) / len(rates)
    spread = sum(abs(rate - mean) for rate in rates) / len(rates)
    return min(1.0, within + spread)


class AcquisitionStrategy(ExplorationStrategy):
    """Selects the niche with the highest weighted score."""

    name = "acquisition"

    def __init__(
        self,
        *,
        weights: dict[str, float] | None = None,
        max_parents: int = 2,
        memory: ExplorationMemory | None = None,
    ) -> None:
        super().__init__(max_parents=max_parents, memory=memory)
        self.weights = dict(weights or DEFAULT_AUTOPROBE_WEIGHTS)
        missing = set(DEFAULT_AUTOPROBE_WEIGHTS) - set(self.weights)
        if missing:
            raise ValueError(f"autoprobe weights missing: {sorted(missing)}")
        if any(value < 0 for value in self.weights.values()):
            raise ValueError("autoprobe weights must be non-negative")
        if sum(self.weights.values()) <= 0:
            raise ValueError("autoprobe weights must not all be zero")

    def score_niche(self, archive: QDArchive, niche_id: str) -> float:
        terms = self.terms(archive, niche_id)
        return sum(self.weights.get(name, 0.0) * value for name, value in terms.items())

    def terms(self, archive: QDArchive, niche_id: str) -> dict[str, float]:
        """The three signals, exposed so a selection can be explained afterwards."""
        return {
            "coverage_gap": coverage_gap(archive, niche_id),
            "uncertainty": uncertainty(archive, niche_id),
            "recent_discovery_yield": self.memory.discovery_yield(niche_id),
        }

    def select_target(self, archive: QDArchive, rng: random.Random) -> SelectionTarget:
        candidates = self.candidate_niches(archive)
        if not candidates:
            raise ValueError("no feasible niche is declared; nothing can be targeted")

        scores = {niche_id: self.score_niche(archive, niche_id) for niche_id in candidates}
        chosen = best_by_score(scores)
        terms = self.terms(archive, chosen)
        return SelectionTarget(
            niche_id=chosen,
            score=scores[chosen],
            reason=(
                "highest weighted score: "
                + ", ".join(f"{name}={value:.2f}" for name, value in terms.items())
            ),
        )

    def select_parents(
        self,
        archive: QDArchive,
        target: SelectionTarget,
        rng: random.Random,
        families: Mapping[str, TaskFamily] | None = None,
    ) -> list[TaskFamily]:
        """Prefer the target's own cell, then its nearest niches.

        Showing the scientist families from adjacent niches gives it the shape of
        the region it is being asked to extend. Falling back to the whole archive
        only when those are empty keeps a cold start from returning nothing.
        """
        if not families:
            return []

        ordered_niches = [target.niche_id, *archive.nearest_niches(target.niche_id, 3)]

        # Priority is exhausted group by group, and the sampling happens *within*
        # a group. Flattening first and sampling across the whole list would throw
        # the ordering away: a parent from an adjacent niche would be as likely as
        # one from the target cell, and "prefer the target's own cell" would be a
        # comment rather than a behaviour.
        chosen_entries = []
        seen: set[str] = set()
        for niche_id in ordered_niches:
            if len(chosen_entries) >= self.max_parents:
                break
            group = [
                entry
                for entry in archive.families_in_niche(niche_id)
                if entry.family_id in families and entry.family_id not in seen
            ]
            if not group:
                continue
            wanted = min(self.max_parents - len(chosen_entries), len(group))
            for entry in sample_entries(group, wanted, rng):
                seen.add(entry.family_id)
                chosen_entries.append(entry)

        if not chosen_entries:
            # Cold start: the target's region is empty, so anything is better than
            # showing the scientist nothing at all.
            fallback = [
                entry
                for niche_id in archive.niches.feasible_niche_ids
                for entry in archive.families_in_niche(niche_id)
                if entry.family_id in families
            ]
            if not fallback:
                return []
            chosen_entries = sample_entries(fallback, min(self.max_parents, len(fallback)), rng)

        return [families[entry.family_id] for entry in chosen_entries]
