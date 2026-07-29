"""The Seed Bank: raw benchmark instances, imported once and never rewritten.

What lives here is a `TaskInstance` with ``family_id is None`` -- a benchmark task
that belongs to no family yet. Families are *built* from these later, deliberately
and under validation; they are not a property of the import.

Immutability is the whole point. ``raw_instances.jsonl`` is written once and only
ever read afterwards, so any later claim about what was imported can be checked
against it. Which instances have been used, and for what, is therefore recorded in
a *separate* ``usage_index.json`` -- marking an instance as used must never edit
the instance.
"""

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import Field

from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import TaskInstance
from autoprobe.storage.jsonl import (
    append_jsonl,
    canonical_json,
    read_json,
    read_jsonl,
    write_json_atomic,
)

RAW_INSTANCES_FILE = "raw_instances.jsonl"
MANIFEST_FILE = "manifest.json"
USAGE_INDEX_FILE = "usage_index.json"
UNASSIGNED_FILE = "unassigned_instances.jsonl"


def instance_digest(instance: TaskInstance) -> str:
    """Digest of the normalised instance, so drift in an import is detectable."""
    payload = instance.model_dump(mode="json")
    payload.pop("family_id", None)  # assignment is not part of the task's identity
    return "sha256:" + hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:32]


class SeedInstanceRecord(StrictModel):
    """One manifest row: what was imported, from where, and checked how."""

    instance_id: str = Field(min_length=1)
    source_task_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    native_category: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    licence: str | None = None
    commit: str | None = None
    scorer: str = Field(min_length=1)
    instance_digest: str = Field(min_length=1)
    imported_at: datetime


class SeedBankManifest(StrictModel):
    """Provenance of a whole import."""

    benchmark: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    licence: str | None = None
    commit: str | None = None
    imported_at: datetime
    instance_count: int = 0
    categories: dict[str, int] = Field(default_factory=dict)
    instances: list[SeedInstanceRecord] = Field(default_factory=list)
    note: str = "Pinned subset used to seed generation. Not an official benchmark score."


class InstanceUsage(StrictModel):
    """How one raw instance has been used. Lives outside the immutable ledger."""

    instance_id: str = Field(min_length=1)
    status: str = "unassigned"
    family_ids: list[str] = Field(default_factory=list)
    note: str | None = None


class SeedBank:
    """Read-only view over imported raw instances, plus a mutable usage index."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._instances: dict[str, TaskInstance] | None = None

    # -- paths -------------------------------------------------------------- #

    @property
    def raw_instances_path(self) -> Path:
        return self.directory / RAW_INSTANCES_FILE

    @property
    def manifest_path(self) -> Path:
        return self.directory / MANIFEST_FILE

    @property
    def usage_index_path(self) -> Path:
        return self.directory / USAGE_INDEX_FILE

    @property
    def unassigned_path(self) -> Path:
        return self.directory / UNASSIGNED_FILE

    def exists(self) -> bool:
        return self.raw_instances_path.exists()

    # -- import ------------------------------------------------------------- #

    @classmethod
    def create(
        cls,
        directory: str | Path,
        instances: list[TaskInstance],
        *,
        benchmark: str,
        source_version: str,
        licence: str | None = None,
        commit: str | None = None,
        scorer: str = "unknown",
        overwrite: bool = False,
    ) -> "SeedBank":
        """Write a Seed Bank once. Refuses to silently replace an existing import."""
        bank = cls(directory)
        if bank.exists() and not overwrite:
            raise FileExistsError(
                f"{bank.raw_instances_path} already exists and the Seed Bank is immutable. "
                f"Pass overwrite=True only to deliberately re-import."
            )
        bank.directory.mkdir(parents=True, exist_ok=True)
        if bank.raw_instances_path.exists():
            bank.raw_instances_path.unlink()

        raw = [instance for instance in instances]
        for instance in raw:
            if not instance.is_raw:
                raise ValueError(
                    f"instance {instance.instance_id!r} arrives with family_id "
                    f"{instance.family_id!r}; the Seed Bank holds unassigned instances only"
                )
            append_jsonl(bank.raw_instances_path, instance)

        imported_at = datetime.now(timezone.utc)
        categories: dict[str, int] = {}
        records: list[SeedInstanceRecord] = []
        for instance in raw:
            category = str(instance.metadata.get("bfcl_category", "unknown"))
            categories[category] = categories.get(category, 0) + 1
            records.append(
                SeedInstanceRecord(
                    instance_id=instance.instance_id,
                    source_task_id=str(instance.metadata.get("bfcl_id", instance.instance_id)),
                    source=benchmark,
                    native_category=category,
                    source_version=source_version,
                    licence=licence,
                    commit=commit,
                    scorer=str(instance.metadata.get("bfcl_scorer", scorer)),
                    instance_digest=instance_digest(instance),
                    imported_at=imported_at,
                )
            )

        write_json_atomic(
            bank.manifest_path,
            SeedBankManifest(
                benchmark=benchmark,
                source_version=source_version,
                licence=licence,
                commit=commit,
                imported_at=imported_at,
                instance_count=len(raw),
                categories=dict(sorted(categories.items())),
                instances=records,
            ),
        )
        bank.reset_usage()
        return bank

    # -- reading ------------------------------------------------------------ #

    def load_instances(self) -> list[TaskInstance]:
        """Every raw instance, in import order. Cached; the file never changes."""
        if self._instances is None:
            loaded = read_jsonl(self.raw_instances_path, TaskInstance, missing_ok=False)
            self._instances = {instance.instance_id: instance for instance in loaded}
        return list(self._instances.values())

    def get_instance(self, instance_id: str) -> TaskInstance:
        self.load_instances()
        assert self._instances is not None
        if instance_id not in self._instances:
            raise KeyError(f"no such instance in the Seed Bank: {instance_id!r}")
        return self._instances[instance_id]

    def sample_instances(
        self,
        count: int | None = None,
        *,
        category: str | None = None,
        rng: Any = None,
    ) -> list[TaskInstance]:
        """Instances, optionally filtered by native category and randomly sampled."""
        pool = self.load_instances()
        if category is not None:
            pool = [i for i in pool if i.metadata.get("bfcl_category") == category]
        if count is None or count >= len(pool):
            return pool
        if rng is None:
            return pool[:count]
        return rng.sample(pool, count)

    def manifest(self) -> SeedBankManifest:
        payload = read_json(self.manifest_path)
        return SeedBankManifest.model_validate(payload)

    def instance_ids(self) -> list[str]:
        return [instance.instance_id for instance in self.load_instances()]

    # -- usage, kept strictly outside the immutable ledger ------------------- #

    def reset_usage(self) -> None:
        write_json_atomic(
            self.usage_index_path,
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "usage": {
                    instance.instance_id: InstanceUsage(
                        instance_id=instance.instance_id
                    ).model_dump(mode="json")
                    for instance in self.load_instances()
                },
            },
        )
        self._write_unassigned()

    def usage_index(self) -> dict[str, InstanceUsage]:
        payload = read_json(self.usage_index_path, missing_ok=True) or {"usage": {}}
        return {
            key: InstanceUsage.model_validate(value)
            for key, value in payload.get("usage", {}).items()
        }

    def get_usage(self, instance_id: str) -> InstanceUsage:
        usage = self.usage_index()
        if instance_id not in usage:
            raise KeyError(f"no such instance in the Seed Bank: {instance_id!r}")
        return usage[instance_id]

    def mark_usage_in_separate_index(
        self,
        instance_ids: list[str],
        *,
        family_id: str,
        status: str = "assigned",
        note: str | None = None,
    ) -> None:
        """Record that instances were used, without touching raw_instances.jsonl."""
        usage = self.usage_index()
        for instance_id in instance_ids:
            if instance_id not in usage:
                raise KeyError(f"no such instance in the Seed Bank: {instance_id!r}")
            entry = usage[instance_id]
            families = list(entry.family_ids)
            if family_id not in families:
                families.append(family_id)
            usage[instance_id] = entry.model_copy(
                update={"status": status, "family_ids": families, "note": note}
            )
        write_json_atomic(
            self.usage_index_path,
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "usage": {key: value.model_dump(mode="json") for key, value in usage.items()},
            },
        )
        self._write_unassigned()

    def unassigned_instances(self) -> list[TaskInstance]:
        """Instances no family claimed. They stay available, never discarded."""
        usage = self.usage_index()
        return [
            instance
            for instance in self.load_instances()
            if instance.instance_id not in usage
            or usage[instance.instance_id].status == "unassigned"
        ]

    def _write_unassigned(self) -> None:
        if self.unassigned_path.exists():
            self.unassigned_path.unlink()
        for instance in self.unassigned_instances():
            append_jsonl(self.unassigned_path, instance)
