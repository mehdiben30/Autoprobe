"""The one thing that may differ between Random, Novelty and AutoProbe.

Everything else -- the scientist, its prompts, the validator, the subject, the
budget, the limits, the seeds -- is shared verbatim. If two strategies differed
anywhere else, a difference in their results would be unattributable, and the
comparison would measure the implementation rather than the idea.

So a strategy is exactly two decisions:

* which **niche** to aim at next;
* which **parent families** to show the scientist.

A strategy never touches the archive. It reads it and returns a choice; the runner
does everything else. That is what keeps a selection rule from quietly becoming a
second, invisible insertion policy.
"""

import random
from abc import ABC, abstractmethod
from collections.abc import Mapping

from pydantic import Field

from autoprobe.archive.qd_archive import QDArchive
from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import TaskFamily

#: How many past attempts per niche the discovery-yield term looks back over.
DEFAULT_MEMORY_WINDOW = 10


class SelectionTarget(StrictModel):
    """Where the next family should go, and why this niche was chosen."""

    niche_id: str = Field(min_length=1)
    reason: str = ""
    score: float | None = None
    #: False when the niche follows from the chosen parents rather than driving the
    #: choice. Novelty works this way: it explores where things are different, not
    #: where the map is empty, but a family still has to land somewhere to be validated.
    binding: bool = True


class ExplorationMemory(StrictModel):
    """Recent outcomes per niche, for the discovery-yield term.

    Bounded on purpose. A niche that paid off twenty families ago is not evidence
    that it will pay off now; a strategy that never forgets keeps mining a seam it
    has already exhausted.
    """

    window: int = DEFAULT_MEMORY_WINDOW
    outcomes: dict[str, list[bool]] = Field(default_factory=dict)

    def record(self, niche_id: str, discovered: bool) -> None:
        history = self.outcomes.setdefault(niche_id, [])
        history.append(discovered)
        del history[: max(0, len(history) - self.window)]

    def attempts(self, niche_id: str) -> int:
        return len(self.outcomes.get(niche_id, []))

    def discovery_yield(self, niche_id: str) -> float:
        """Fraction of recent attempts here that produced something worth keeping.

        An untried niche scores 1.0: with no evidence, the optimistic reading is
        the one that gets it tried at all.
        """
        history = self.outcomes.get(niche_id, [])
        if not history:
            return 1.0
        return sum(1 for outcome in history if outcome) / len(history)


class ExplorationStrategy(ABC):
    """Chooses a target niche and parent families. Never mutates the archive."""

    name: str = "abstract"

    #: Appended to the scientist's prompt. Empty for every strategy except Novelty,
    #: whose defining instruction *is* a prompt difference (Phase 11). Kept explicit
    #: so the one intended deviation from prompt-parity stays visible.
    prompt_hint: str = ""

    def __init__(self, *, max_parents: int = 2, memory: ExplorationMemory | None = None) -> None:
        self.max_parents = max_parents
        self.memory = memory or ExplorationMemory()

    @abstractmethod
    def select_target(self, archive: QDArchive, rng: random.Random) -> SelectionTarget:
        """Which niche to aim the next family at."""

    @abstractmethod
    def select_parents(
        self,
        archive: QDArchive,
        target: SelectionTarget,
        rng: random.Random,
        families: Mapping[str, TaskFamily] | None = None,
    ) -> list[TaskFamily]:
        """Which archived families to show the scientist.

        ``families`` resolves the archive's entries (which store ids, not content)
        into the families themselves. Novelty cannot compute a distance without them.
        """

    # -- shared helpers -------------------------------------------------------- #

    @staticmethod
    def candidate_niches(archive: QDArchive) -> list[str]:
        """Every feasible niche, in the catalog's fixed order."""
        return list(archive.niches.feasible_niche_ids)

    @staticmethod
    def families_in(
        archive: QDArchive, niche_id: str, families: Mapping[str, TaskFamily] | None
    ) -> list[TaskFamily]:
        if not families:
            return []
        return [
            families[entry.family_id]
            for entry in archive.families_in_niche(niche_id)
            if entry.family_id in families
        ]

    @staticmethod
    def all_families(
        archive: QDArchive, families: Mapping[str, TaskFamily] | None
    ) -> list[TaskFamily]:
        if not families:
            return []
        return [
            families[entry.family_id]
            for niche_id in archive.niches.feasible_niche_ids
            for entry in archive.families_in_niche(niche_id)
            if entry.family_id in families
        ]

    def record_outcome(self, niche_id: str, discovered: bool) -> None:
        self.memory.record(niche_id, discovered)


def best_by_score(scores: dict[str, float]) -> str:
    """Highest score wins; ties break on niche id so the choice is reproducible."""
    return min(scores, key=lambda niche_id: (-scores[niche_id], niche_id))
