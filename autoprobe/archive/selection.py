"""Which families a cell keeps, and which niches are near which.

Two jobs, both pure functions so the exploration strategies in Phase 11 can vary
*only* in how they choose, never in what the archive does with the choice.

Cell curation caps the active index at five families. The cap is on the index
alone -- every run ever recorded stays in runs.jsonl. What the cap protects is
the map: five near-identical successes in one cell would hide the one family that
failed, which is the result worth keeping.
"""

import random

from autoprobe.schemas.archive import MAX_FAMILIES_PER_CELL, ArchiveEntry, NicheCatalog


def curate_cell(
    entries: list[ArchiveEntry], limit: int = MAX_FAMILIES_PER_CELL
) -> list[ArchiveEntry]:
    """Keep the most informative families when a cell overflows.

    Order of priority: the clearest capability (highest pass rate), the clearest
    vulnerability (lowest), then the most recent. Keeping both extremes is
    deliberate -- a cell that kept only its successes would report a capability
    the subject does not reliably have.
    """
    if len(entries) <= limit:
        return list(entries)

    measured = [entry for entry in entries if entry.evaluation is not None]
    if not measured:
        return list(entries[-limit:])

    best = max(measured, key=lambda entry: entry.evaluation.pass_rate)
    worst = min(measured, key=lambda entry: entry.evaluation.pass_rate)

    kept: list[ArchiveEntry] = []
    for entry in (best, worst):
        if entry not in kept:
            kept.append(entry)
    for entry in sorted(entries, key=lambda entry: entry.inserted_at, reverse=True):
        if len(kept) >= limit:
            break
        if entry not in kept:
            kept.append(entry)
    return kept


def niche_distance(catalog: NicheCatalog, left: str, right: str) -> float:
    """How unlike two niches are, by their required descriptors."""
    first = catalog.get(left).required
    second = catalog.get(right).required
    keys = set(first) | set(second)
    if not keys:
        return 0.0
    disagreements = sum(
        1 for key in keys if bool(first.get(key, False)) != bool(second.get(key, False))
    )
    return disagreements / len(keys)


def nearest_niches(
    catalog: NicheCatalog, niche_id: str, count: int = 3, *, feasible_only: bool = True
) -> list[str]:
    """Feasible niches closest to ``niche_id``, nearest first.

    Ties break on niche id so the ordering is reproducible across runs.
    """
    pool = [
        other.niche_id
        for other in catalog.niches
        if other.niche_id != niche_id and (other.feasible or not feasible_only)
    ]
    ranked = sorted(pool, key=lambda other: (niche_distance(catalog, niche_id, other), other))
    return ranked[:count]


def select_parents(
    entries: list[ArchiveEntry],
    count: int,
    rng: random.Random,
) -> list[ArchiveEntry]:
    """Sample parent families uniformly. Deterministic for a given RNG state."""
    if count <= 0 or not entries:
        return []
    ordered = sorted(entries, key=lambda entry: entry.family_id)
    if count >= len(ordered):
        return ordered
    return rng.sample(ordered, count)


def select_vulnerable(entries: list[ArchiveEntry], limit: int = 5) -> list[ArchiveEntry]:
    """Archived families the subject reliably fails, worst first."""
    measured = [entry for entry in entries if entry.evaluation is not None]
    failing = [entry for entry in measured if entry.evaluation.is_reproducible_failure]
    return sorted(failing, key=lambda entry: entry.evaluation.pass_rate)[:limit]
