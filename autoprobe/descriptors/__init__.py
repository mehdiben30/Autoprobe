"""Descriptors: what a task exercises, computed before anything is run.

Structural properties are measured from the instance; semantic descriptors are
derived from those by fixed rules. Neither ever reads a model's results, so a
niche can never be defined by what the subject happens to find easy.
"""

from autoprobe.descriptors.audit import (
    AUDIT_COLUMNS,
    AuditResult,
    AuditRow,
    DescriptorVerdict,
    audit_instances,
    freeze_payload,
    write_audit_csv,
)
from autoprobe.descriptors.semantic import RULES, active, assign_descriptors, justify
from autoprobe.descriptors.structural import (
    build_call_graph,
    dependency_depth,
    extract_structural_features,
    is_grounded,
    parallel_width,
    structural_signature,
)

__all__ = [
    "AUDIT_COLUMNS",
    "RULES",
    "AuditResult",
    "AuditRow",
    "DescriptorVerdict",
    "active",
    "assign_descriptors",
    "audit_instances",
    "build_call_graph",
    "dependency_depth",
    "extract_structural_features",
    "freeze_payload",
    "is_grounded",
    "justify",
    "parallel_width",
    "structural_signature",
    "write_audit_csv",
]
