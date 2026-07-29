"""Novelty: the ACD-like baseline.

It does not aim at coverage. It looks for whatever is most unlike what already
exists and pushes further in that direction -- open-ended search with no map to
fill in. The niche it reports is a *consequence* of the parents it picked, not the
reason it picked them, which is why its target is marked non-binding.

This is the one strategy with a prompt difference, and it is deliberate: asking
for something "interestingly new" is what the baseline *is*. The shared system
prompt is identical; only this line is added.
"""

import random
from collections.abc import Mapping

from autoprobe.archive.novelty import family_distance
from autoprobe.archive.qd_archive import QDArchive
from autoprobe.exploration.base import ExplorationStrategy, SelectionTarget
from autoprobe.schemas.task import TaskFamily

NOVELTY_PROMPT_HINT = (
    "\n\nAim for a family that is interestingly NEW: unlike anything above in the "
    "situation it puts the subject in, not merely in its wording or its argument "
    "values. Surprise is the goal, not coverage of a grid."
)


class NoveltyStrategy(ExplorationStrategy):
    """Follows semantic distance, not coverage."""

    name = "novelty"
    prompt_hint = NOVELTY_PROMPT_HINT

    def select_target(self, archive: QDArchive, rng: random.Random) -> SelectionTarget:
        """The niche holding the most isolated family, or a random one when empty.

        "Most isolated" means: the family whose nearest neighbour is furthest away.
        That is where the archive is thinnest in *content* terms, which is not
        generally where it is thinnest in coverage terms.
        """
        candidates = self.candidate_niches(archive)
        if not candidates:
            raise ValueError("no feasible niche is declared; nothing can be targeted")

        occupied = archive.occupied_niches()
        if not occupied:
            return SelectionTarget(
                niche_id=rng.choice(candidates),
                reason="archive is empty, so nothing is yet more novel than anything else",
                binding=False,
            )

        # With only ids in the archive, isolation is approximated by cell
        # sparseness: the emptiest occupied cell is the least explored region.
        counts = {niche_id: len(archive.families_in_niche(niche_id)) for niche_id in occupied}
        fewest = min(counts.values())
        thinnest = sorted(niche_id for niche_id, count in counts.items() if count == fewest)
        return SelectionTarget(
            niche_id=thinnest[0],
            reason=f"least densely explored occupied region ({fewest} families)",
            binding=False,
        )

    def select_parents(
        self,
        archive: QDArchive,
        target: SelectionTarget,
        rng: random.Random,
        families: Mapping[str, TaskFamily] | None = None,
    ) -> list[TaskFamily]:
        """The most mutually distant families in the archive.

        Picks the single most isolated family, then the one furthest from it, so
        the scientist sees the two extremes of what has been tried rather than two
        neighbours that would pull it back towards the middle.
        """
        pool = self.all_families(archive, families)
        if len(pool) <= 1:
            return pool

        def isolation(family: TaskFamily) -> float:
            others = [other for other in pool if other.family_id != family.family_id]
            return min(family_distance(family, other) for other in others)

        # Ties break on family_id so the choice is reproducible across runs.
        first = max(pool, key=lambda family: (isolation(family), family.family_id))
        if self.max_parents <= 1:
            return [first]

        rest = [family for family in pool if family.family_id != first.family_id]
        second = max(rest, key=lambda f: (family_distance(first, f), f.family_id))
        return [first, second][: self.max_parents]
