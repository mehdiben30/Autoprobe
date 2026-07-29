"""The scientist: proposing new task families for a target niche.

It supplies content only. Identity, provenance and -- critically -- the semantic
descriptors are computed on our side, so a family lands in the niche it *measures*
into rather than the one it claims.
"""

from autoprobe.generation.instance_generator import (
    ProposalRejected,
    build_family,
    family_id_for,
    niche_mismatch,
)
from autoprobe.generation.prompts import (
    CRITIQUE_CHECKLIST,
    CRITIQUE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_critique_prompt,
    build_generation_prompt,
)
from autoprobe.generation.proposals import (
    CritiqueVerdict,
    ExpectedCallProposal,
    FamilyProposal,
    InstanceProposal,
    ToolProposal,
    strict_json_schema,
)
from autoprobe.generation.scientist import (
    DEFAULT_MAX_ATTEMPTS,
    Scientist,
    ScientistRequest,
    ScientistResult,
)

__all__ = [
    "CRITIQUE_CHECKLIST",
    "CRITIQUE_SYSTEM_PROMPT",
    "DEFAULT_MAX_ATTEMPTS",
    "SYSTEM_PROMPT",
    "CritiqueVerdict",
    "ExpectedCallProposal",
    "FamilyProposal",
    "InstanceProposal",
    "ProposalRejected",
    "Scientist",
    "ScientistRequest",
    "ScientistResult",
    "ToolProposal",
    "build_critique_prompt",
    "build_family",
    "build_generation_prompt",
    "family_id_for",
    "niche_mismatch",
    "strict_json_schema",
]
