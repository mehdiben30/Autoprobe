"""Random: the control.

Uniform over feasible niches, uniform over parents. It exists to answer the only
question that makes the other two interpretable -- how much of their result comes
from choosing well, and how much from simply running a scientist and a validator
that many times.

A comparison without this baseline cannot tell a good selection rule from a good
generator.
"""

import random
from collections.abc import Mapping

from autoprobe.archive.qd_archive import QDArchive
from autoprobe.archive.selection import select_parents as sample_entries
from autoprobe.exploration.base import ExplorationStrategy, SelectionTarget
from autoprobe.schemas.task import TaskFamily


class RandomStrategy(ExplorationStrategy):
    """Uniform niche, uniform parents. Reproducible for a given RNG state."""

    name = "random"

    def select_target(self, archive: QDArchive, rng: random.Random) -> SelectionTarget:
        candidates = self.candidate_niches(archive)
        if not candidates:
            raise ValueError("no feasible niche is declared; nothing can be targeted")
        niche_id = rng.choice(candidates)
        return SelectionTarget(
            niche_id=niche_id,
            reason="chosen uniformly at random from the feasible niches",
        )

    def select_parents(
        self,
        archive: QDArchive,
        target: SelectionTarget,
        rng: random.Random,
        families: Mapping[str, TaskFamily] | None = None,
    ) -> list[TaskFamily]:
        """Uniform over everything archived, not just the target's own cell.

        Restricting parents to the target niche would make Random a weak
        neighbourhood search rather than a control.
        """
        pool = self.all_families(archive, families)
        if not pool:
            return []
        entries = [
            entry
            for niche_id in archive.niches.feasible_niche_ids
            for entry in archive.families_in_niche(niche_id)
            if entry.family_id in (families or {})
        ]
        chosen = sample_entries(entries, min(self.max_parents, len(entries)), rng)
        return [families[entry.family_id] for entry in chosen]
