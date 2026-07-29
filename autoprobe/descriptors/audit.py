"""Audit the candidate taxonomy against the imported instances, then freeze it.

The audit exists so the niche grid is not simply asserted. It runs the rules over
real tasks and reports, per descriptor, whether it is:

* **observable**   -- the rule can decide it from the instance;
* **distinct**     -- it does not co-occur perfectly with another descriptor;
* **present**      -- it fires on more than one task.

A descriptor that fails these is a candidate for merging or dropping, and the CSV
carries empty ``human_correction`` and ``status`` columns because that decision is
a person's, not this module's.
"""

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import Field

from autoprobe.descriptors.semantic import RULES, active, assign_descriptors, justify
from autoprobe.descriptors.structural import extract_structural_features
from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import CANDIDATE_SEMANTIC_DESCRIPTORS, StructuralFeatures, TaskInstance

#: A descriptor firing on fewer tasks than this cannot be called "present in several".
MIN_TASKS_FOR_PRESENCE = 2

AUDIT_COLUMNS = [
    "task_id",
    "instance_id",
    "native_category",
    "proposed_descriptors",
    *[f"struct_{name}" for name in StructuralFeatures.model_fields],
    "justification",
    "human_correction",
    "status",
]


class AuditRow(StrictModel):
    """One audited task."""

    task_id: str
    instance_id: str
    native_category: str
    descriptors: dict[str, bool] = Field(default_factory=dict)
    features: StructuralFeatures
    justification: dict[str, str] = Field(default_factory=dict)

    def to_csv_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "task_id": self.task_id,
            "instance_id": self.instance_id,
            "native_category": self.native_category,
            "proposed_descriptors": " ".join(active(self.descriptors)) or "(none)",
            "justification": " | ".join(
                f"{name}: {reason}"
                for name, reason in self.justification.items()
                if self.descriptors.get(name)
            ),
            # Left empty on purpose: the verdict is a human's.
            "human_correction": "",
            "status": "",
        }
        row.update({f"struct_{name}": value for name, value in self.features.model_dump().items()})
        return row


class DescriptorVerdict(StrictModel):
    """What the data says about one candidate descriptor."""

    name: str
    task_count: int
    observable: bool
    present_in_several: bool
    distinct: bool
    duplicates: list[str] = Field(default_factory=list)
    recommendation: str

    @property
    def keep(self) -> bool:
        return self.recommendation == "keep"


class AuditResult(StrictModel):
    rows: list[AuditRow] = Field(default_factory=list)
    verdicts: list[DescriptorVerdict] = Field(default_factory=list)

    @property
    def kept(self) -> list[str]:
        return [verdict.name for verdict in self.verdicts if verdict.keep]


def audit_instances(
    instances: list[TaskInstance], *, mutating_tools: frozenset[str] | None = None
) -> AuditResult:
    """Run the rules over every instance and judge each descriptor."""
    rows: list[AuditRow] = []
    for instance in instances:
        features = extract_structural_features(instance, mutating_tools=mutating_tools)
        rows.append(
            AuditRow(
                task_id=str(instance.metadata.get("bfcl_id", instance.instance_id)),
                instance_id=instance.instance_id,
                native_category=str(instance.metadata.get("bfcl_category", "unknown")),
                descriptors=assign_descriptors(instance, features),
                features=features,
                justification=justify(instance, features),
            )
        )

    counts = Counter()
    for row in rows:
        for name, value in row.descriptors.items():
            if value:
                counts[name] += 1

    # Two descriptors are indistinguishable when they fire on exactly the same tasks.
    firing: dict[str, frozenset[str]] = {
        name: frozenset(row.instance_id for row in rows if row.descriptors.get(name))
        for name in CANDIDATE_SEMANTIC_DESCRIPTORS
    }

    verdicts: list[DescriptorVerdict] = []
    for name in CANDIDATE_SEMANTIC_DESCRIPTORS:
        count = counts.get(name, 0)
        duplicates = sorted(
            other
            for other in CANDIDATE_SEMANTIC_DESCRIPTORS
            if other != name and firing[other] and firing[other] == firing[name]
        )
        present = count >= MIN_TASKS_FOR_PRESENCE
        distinct = not duplicates
        if count == 0:
            recommendation = "unsupported"
        elif not present:
            recommendation = "review"
        elif not distinct:
            recommendation = "merge"
        else:
            recommendation = "keep"
        verdicts.append(
            DescriptorVerdict(
                name=name,
                task_count=count,
                observable=name in RULES,
                present_in_several=present,
                distinct=distinct,
                duplicates=duplicates,
                recommendation=recommendation,
            )
        )
    return AuditResult(rows=rows, verdicts=verdicts)


def write_audit_csv(result: AuditResult, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        for row in result.rows:
            writer.writerow(row.to_csv_row())
    return target


def freeze_payload(result: AuditResult, *, source: str) -> dict[str, Any]:
    """The content of descriptors.frozen.yaml, with the evidence that justified it."""
    return {
        "frozen": True,
        "source": source,
        "audited_tasks": len(result.rows),
        "note": (
            "Frozen after the Phase 5 audit. Must not change during an experiment: "
            "the niche grid and every coverage figure depend on it."
        ),
        "semantic_descriptors": [
            {
                "name": verdict.name,
                "status": verdict.recommendation,
                "supported_by_audited_tasks": verdict.task_count,
                "distinct": verdict.distinct,
                "co_occurs_exactly_with": verdict.duplicates,
            }
            for verdict in result.verdicts
        ],
    }
