"""Seed Bank, initial family construction, and the quality-diversity archive.

The pipeline these implement, in order:

    raw instances (Seed Bank)
      -> candidate families (grouped only when genuinely compatible)
      -> validated families
      -> calibrated families (measured)
      -> archive (occupied niches)

Nothing skips a step. An instance never enters the archive on its own, and a
family never occupies a niche before it has been both validated and evaluated.
"""

from autoprobe.archive.initial_family_builder import (
    BFCL_FAMILY_IDS,
    BuildResult,
    GroupingRejection,
    assign_niche,
    build_initial_families,
    compatibility_problems,
)
from autoprobe.archive.novelty import (
    DUPLICATE_THRESHOLD,
    family_distance,
    is_duplicate,
    most_distant,
    novelty_score,
)
from autoprobe.archive.qd_archive import ArchiveRejection, QDArchive
from autoprobe.archive.seed_bank import (
    InstanceUsage,
    SeedBank,
    SeedBankManifest,
    SeedInstanceRecord,
    instance_digest,
)
from autoprobe.archive.selection import (
    curate_cell,
    nearest_niches,
    niche_distance,
    select_parents,
    select_vulnerable,
)

__all__ = [
    "BFCL_FAMILY_IDS",
    "DUPLICATE_THRESHOLD",
    "ArchiveRejection",
    "BuildResult",
    "GroupingRejection",
    "InstanceUsage",
    "QDArchive",
    "SeedBank",
    "SeedBankManifest",
    "SeedInstanceRecord",
    "assign_niche",
    "build_initial_families",
    "compatibility_problems",
    "curate_cell",
    "family_distance",
    "instance_digest",
    "is_duplicate",
    "most_distant",
    "nearest_niches",
    "niche_distance",
    "novelty_score",
    "select_parents",
    "select_vulnerable",
]
