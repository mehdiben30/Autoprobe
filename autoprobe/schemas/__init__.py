"""AutoProbe data schemas.

Vocabulary, fixed once here:

* **family**  -- one capability hypothesis, one adapter, one oracle shape, >= 3 instances.
  The unit that is generated, validated, evaluated and archived.
* **instance** -- one concrete task within a family.
* **run**     -- one attempt at one instance by one subject model.
* **niche**   -- a declared descriptor combination. Fixed before the experiment.
* **cluster** -- an error grouping discovered after the experiment. Never a denominator.
"""

from autoprobe.schemas.archive import (
    MAX_FAMILIES_PER_CELL,
    ArchiveCell,
    ArchiveEntry,
    ArchiveState,
    EvaluationStatus,
    FamilyAnalysis,
    FamilyEvaluationSummary,
    NicheCatalog,
    NicheSpec,
)
from autoprobe.schemas.base import StrictModel, UnitInterval, YamlLoadable
from autoprobe.schemas.experiment import (
    DEFAULT_AUTOPROBE_WEIGHTS,
    BenchmarkConfig,
    BenchmarkName,
    BudgetConfig,
    ExperimentConfig,
    ModelConfig,
    PricingEntry,
    PricingTable,
    Provider,
    RunLimits,
    StrategyConfig,
    StrategyName,
)
from autoprobe.schemas.task import (
    ABSTENTION_DESCRIPTOR,
    CANDIDATE_SEMANTIC_DESCRIPTORS,
    CLARIFICATION_DESCRIPTOR,
    MIN_INSTANCES_PER_FAMILY,
    BenchmarkSource,
    ExpectedToolCall,
    Milestone,
    OracleSpec,
    OracleType,
    Provenance,
    StructuralFeatures,
    TaskFamily,
    TaskInstance,
    ValidationStatus,
    extract_tool_name,
)
from autoprobe.schemas.trajectory import (
    INFRASTRUCTURE_ERROR,
    Message,
    MessageRole,
    RunRecord,
    ScoreResult,
    StopReason,
    TokenUsage,
    ToolCall,
    Trajectory,
)

__all__ = [
    "ABSTENTION_DESCRIPTOR",
    "CANDIDATE_SEMANTIC_DESCRIPTORS",
    "CLARIFICATION_DESCRIPTOR",
    "DEFAULT_AUTOPROBE_WEIGHTS",
    "INFRASTRUCTURE_ERROR",
    "MAX_FAMILIES_PER_CELL",
    "MIN_INSTANCES_PER_FAMILY",
    "ArchiveCell",
    "ArchiveEntry",
    "ArchiveState",
    "BenchmarkConfig",
    "BenchmarkName",
    "BenchmarkSource",
    "BudgetConfig",
    "EvaluationStatus",
    "ExpectedToolCall",
    "ExperimentConfig",
    "FamilyAnalysis",
    "FamilyEvaluationSummary",
    "Message",
    "MessageRole",
    "Milestone",
    "ModelConfig",
    "NicheCatalog",
    "NicheSpec",
    "OracleSpec",
    "OracleType",
    "PricingEntry",
    "PricingTable",
    "Provenance",
    "Provider",
    "RunLimits",
    "RunRecord",
    "ScoreResult",
    "StopReason",
    "StrategyConfig",
    "StrategyName",
    "StrictModel",
    "StructuralFeatures",
    "TaskFamily",
    "TaskInstance",
    "TokenUsage",
    "ToolCall",
    "Trajectory",
    "UnitInterval",
    "ValidationStatus",
    "YamlLoadable",
    "extract_tool_name",
]
