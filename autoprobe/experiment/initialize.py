"""Build the initial archive from calibrated families, and hand it to strategies.

Two guarantees this module exists to provide:

1. Only families that were both **validated** and **evaluated** occupy a niche.
   Uncovered niches stay visibly empty; nothing is filled to make the map look better.
2. Random, Novelty and AutoProbe all start from *the same* archive. It is built
   once, hashed, and copied per strategy -- never rebuilt independently, which
   would let three "identical" starting points quietly diverge.
"""

import hashlib
import shutil
from pathlib import Path
from typing import Any

from autoprobe.archive.qd_archive import ArchiveRejection, QDArchive
from autoprobe.archive.seed_bank import SeedBank
from autoprobe.experiment.calibration import load_manifest, load_summaries
from autoprobe.schemas.archive import ArchiveState, NicheCatalog
from autoprobe.schemas.task import TaskFamily
from autoprobe.storage.jsonl import canonical_json, read_json, read_jsonl, write_json_atomic

INITIAL_ARCHIVE_FILE = "initial_archive.json"
INITIAL_MANIFEST_FILE = "initial_archive_manifest.json"


def archive_hash(state: ArchiveState) -> str:
    """Digest of the archive's *content*, ignoring write timestamps.

    Timestamps would differ between three copies of the same archive and make an
    equality check meaningless, so they are excluded deliberately.
    """
    payload = state.model_dump(mode="json")
    payload.pop("updated_at", None)
    for cell in payload.get("cells", {}).values():
        for entry in cell.get("entries", []):
            entry.pop("inserted_at", None)
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def initialize_archive_from_calibration(
    *,
    calibration_id: str,
    seeds_dir: str | Path = "outputs/seeds/bfcl",
    niches_file: str | Path = "configs/niches.yaml",
    output_dir: str | Path = "outputs/archives",
    root: str | Path = "outputs",
) -> dict[str, Any]:
    """Insert every validated, completely evaluated family into a fresh archive."""
    seeds = Path(seeds_dir)
    validated_path = seeds / "validated_initial_families.jsonl"
    if not validated_path.exists():
        raise FileNotFoundError(
            f"no validated families at {validated_path}. "
            f"Run: autoprobe build-initial-families --benchmark bfcl"
        )

    niches = NicheCatalog.from_yaml(niches_file)
    families = {
        family.family_id: family
        for family in read_jsonl(validated_path, TaskFamily, missing_ok=False)
    }
    summaries = {summary.family_id: summary for summary in load_summaries(calibration_id, root)}

    archive = QDArchive(niches)
    inserted: list[str] = []
    refused: list[dict[str, str]] = []

    for family_id in sorted(families):
        family = families[family_id]
        summary = summaries.get(family_id)
        if summary is None:
            refused.append({"family_id": family_id, "reason": "not evaluated in this calibration"})
            continue
        try:
            archive.insert_family(family, summary)
            inserted.append(family_id)
        except ArchiveRejection as rejection:
            refused.append({"family_id": family_id, "reason": str(rejection)})

    state = archive.serialize()
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target / INITIAL_ARCHIVE_FILE, state)

    candidates_path = seeds / "initial_family_candidates.jsonl"
    rejected_path = seeds / "rejected_initial_families.jsonl"
    bank = SeedBank(seeds)
    calibration = load_manifest(calibration_id, root)

    manifest = {
        "calibration_id": calibration_id,
        "archive_hash": archive_hash(state),
        "raw_instances": len(bank.load_instances()) if bank.exists() else 0,
        "candidate_families": _count(candidates_path),
        "validated_families": len(families),
        "rejected_families": _count(rejected_path),
        "inserted_families": len(inserted),
        "refused_families": refused,
        "occupied_niches": archive.occupied_niches(),
        "empty_niches": archive.empty_niches(),
        "coverage": archive.coverage(),
        "calibration_cost_usd": calibration.get("total_cost_usd", 0.0),
        "unassigned_instances": (
            [i.instance_id for i in bank.unassigned_instances()] if bank.exists() else []
        ),
        "note": (
            "Only validated and completely evaluated families occupy a niche. "
            "Empty niches are left visibly empty."
        ),
    }
    write_json_atomic(target / INITIAL_MANIFEST_FILE, manifest)

    lines = [
        f"Initial archive -> {target / INITIAL_ARCHIVE_FILE}",
        f"  raw instances       {manifest['raw_instances']}",
        f"  candidate families  {manifest['candidate_families']}",
        f"  validated families  {manifest['validated_families']}",
        f"  rejected families   {manifest['rejected_families']}",
        f"  inserted families   {manifest['inserted_families']}",
        f"  occupied niches     {len(manifest['occupied_niches'])} {manifest['occupied_niches']}",
        f"  empty niches        {len(manifest['empty_niches'])} {manifest['empty_niches']}",
        f"  coverage            {manifest['coverage']:.2f}",
        f"  calibration cost    ${manifest['calibration_cost_usd']:.4f}",
        f"  archive hash        {manifest['archive_hash'][:16]}",
    ]
    for entry in refused:
        lines.append(f"  refused: {entry['family_id']} ({entry['reason']})")

    return {"manifest": manifest, "lines": lines, "archive": archive}


def fork_initial_archive(
    source: str | Path,
    strategies: list[str],
    destination_root: str | Path,
) -> dict[str, str]:
    """Give each strategy its own copy of the same archive, and prove they match.

    Copies rather than rebuilds: three independent builds could diverge through any
    non-determinism and silently break the equal-start fairness rule.
    """
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"no initial archive at {source_path}")

    original = archive_hash(ArchiveState.model_validate(read_json(source_path)))
    hashes: dict[str, str] = {}
    for strategy in strategies:
        target_dir = Path(destination_root) / strategy
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / INITIAL_ARCHIVE_FILE
        shutil.copyfile(source_path, target)
        hashes[strategy] = archive_hash(ArchiveState.model_validate(read_json(target)))

    mismatched = {name: value for name, value in hashes.items() if value != original}
    if mismatched:  # pragma: no cover - a copy that changes content is a bug
        raise RuntimeError(
            f"strategies must start from an identical archive, but these differ: {mismatched}"
        )
    return hashes


def _count(path: Path) -> int:
    from autoprobe.storage.jsonl import count_jsonl

    return count_jsonl(path)
