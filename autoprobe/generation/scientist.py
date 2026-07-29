"""The scientist: propose a family, critique it, correct it, hand it over.

Two logical steps, deliberately separate:

1. **propose** -- a candidate for the target niche;
2. **critique** -- the same model reviewing its own candidate against a fixed
   checklist, and returning a corrected version.

The correction always re-enters through the Pydantic schema and the descriptor
extractor. A revision is a new proposal, not a patch we trust: if the critique
step could edit the family in place, it could quietly repair a schema violation
that the validator exists to catch.

Retries are bounded and *informed* -- each rejection's reason is fed into the next
attempt. Retrying a generator without telling it what was wrong just buys the same
mistake again at full price.
"""

import json

from pydantic import Field, ValidationError

from autoprobe.archive.novelty import is_duplicate
from autoprobe.evaluation.model_client import ModelClient
from autoprobe.generation.instance_generator import (
    ProposalRejected,
    build_family,
    niche_mismatch,
)
from autoprobe.generation.prompts import (
    CRITIQUE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_critique_prompt,
    build_generation_prompt,
)
from autoprobe.generation.proposals import (
    CritiqueVerdict,
    FamilyProposal,
    strict_json_schema,
)
from autoprobe.schemas.archive import NicheSpec
from autoprobe.schemas.base import StrictModel
from autoprobe.schemas.task import TaskFamily
from autoprobe.schemas.trajectory import Message

#: Bounded on purpose. A generator that needs many tries on one niche is telling
#: you something about the niche, and each try costs money.
DEFAULT_MAX_ATTEMPTS = 3


class ScientistRequest(StrictModel):
    """Everything the scientist needs, and nothing that would let it cheat."""

    target_niche: NicheSpec
    parent_families: list[TaskFamily] = Field(default_factory=list)
    available_tools: list[dict] = Field(default_factory=list)
    adapter_constraints: dict = Field(default_factory=dict)
    rejected_attempt_feedback: list[str] = Field(default_factory=list)
    requested_instances: int = Field(default=5, ge=3)
    #: Appended verbatim to the generation prompt. Empty for every strategy except
    #: Novelty, whose defining instruction is a prompt difference (Phase 11).
    prompt_hint: str = ""


class ScientistResult(StrictModel):
    """What came out, and what it took."""

    family: TaskFamily | None = None
    attempts: int = 0
    rejection_reasons: list[str] = Field(default_factory=list)
    critique_applied: bool = False

    @property
    def accepted(self) -> bool:
        return self.family is not None


class Scientist:
    """Generates candidate families for a target niche."""

    def __init__(
        self,
        client: ModelClient,
        *,
        adapter_name: str,
        scorer_name: str,
        strategy: str = "none",
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        critique: bool = True,
        duplicate_check: bool = True,
    ) -> None:
        self.client = client
        self.adapter_name = adapter_name
        self.scorer_name = scorer_name
        self.strategy = strategy
        self.max_attempts = max(1, max_attempts)
        self.critique = critique
        self.duplicate_check = duplicate_check

    # -- public API ----------------------------------------------------------- #

    def generate(self, request: ScientistRequest) -> ScientistResult:
        """Try up to `max_attempts` times, feeding each rejection into the next."""
        feedback = list(request.rejected_attempt_feedback)
        reasons: list[str] = []
        critique_applied = False

        for attempt in range(1, self.max_attempts + 1):
            try:
                proposal = self._propose(request, feedback)
            except (ValueError, ValidationError) as error:
                reason = f"attempt {attempt}: malformed proposal: {_short(error)}"
                reasons.append(reason)
                feedback.append(reason)
                continue

            if self.critique:
                revised, applied = self._critique(request.target_niche, proposal)
                critique_applied = critique_applied or applied
                proposal = revised

            # Checked before building: the family schema would reject a short
            # proposal with a cardinality error, and that raw message is far worse
            # feedback than saying plainly how many instances were asked for.
            shortfall = self._instance_count_problem(proposal, request)
            if shortfall:
                reason = f"attempt {attempt}: {shortfall}"
                reasons.append(reason)
                feedback.append(reason)
                continue

            try:
                family = build_family(
                    proposal,
                    niche=request.target_niche,
                    adapter_name=self.adapter_name,
                    scorer_name=self.scorer_name,
                    generator_model=self.client.model_name,
                    strategy=self.strategy,
                    parents=request.parent_families,
                )
            except ProposalRejected as error:
                reason = f"attempt {attempt}: {error}"
                reasons.append(reason)
                feedback.append(reason)
                continue

            problem = self._reject_reason(family, request)
            if problem:
                reason = f"attempt {attempt}: {problem}"
                reasons.append(reason)
                feedback.append(reason)
                continue

            return ScientistResult(
                family=family,
                attempts=attempt,
                rejection_reasons=reasons,
                critique_applied=critique_applied,
            )

        return ScientistResult(
            family=None,
            attempts=self.max_attempts,
            rejection_reasons=reasons,
            critique_applied=critique_applied,
        )

    # -- steps ---------------------------------------------------------------- #

    def _propose(self, request: ScientistRequest, feedback: list[str]) -> FamilyProposal:
        messages = [
            Message(role="system", content=SYSTEM_PROMPT),
            Message(
                role="user",
                content=build_generation_prompt(
                    request.target_niche,
                    request.parent_families,
                    request.available_tools,
                    request.adapter_constraints,
                    request.requested_instances,
                    feedback,
                )
                + request.prompt_hint,
            ),
        ]
        payload = self.client.complete_structured(
            messages, strict_json_schema(FamilyProposal), schema_name="family_proposal"
        )
        return FamilyProposal.model_validate(payload)

    def _critique(self, niche: NicheSpec, proposal: FamilyProposal) -> tuple[FamilyProposal, bool]:
        """Review and correct. A failed critique leaves the candidate untouched."""
        messages = [
            Message(role="system", content=CRITIQUE_SYSTEM_PROMPT),
            Message(
                role="user",
                content=build_critique_prompt(
                    niche, json.dumps(proposal.model_dump(mode="json"), indent=2)[:6000]
                ),
            ),
        ]
        try:
            payload = self.client.complete_structured(
                messages, strict_json_schema(CritiqueVerdict), schema_name="critique"
            )
            verdict = CritiqueVerdict.model_validate(payload)
        except (ValueError, ValidationError, NotImplementedError):
            # A critique that cannot be parsed is not a reason to discard a
            # candidate the schema already accepted.
            return proposal, False

        if verdict.needs_revision and verdict.revised is not None:
            return verdict.revised, True
        return proposal, False

    @staticmethod
    def _instance_count_problem(proposal: FamilyProposal, request: ScientistRequest) -> str | None:
        produced = len(proposal.instances)
        if produced < request.requested_instances:
            return (
                f"only {produced} instances were produced, "
                f"{request.requested_instances} instances were requested"
            )
        return None

    def _reject_reason(self, family: TaskFamily, request: ScientistRequest) -> str | None:
        """Checks that need the built family. Each message is reusable as feedback."""
        mismatch = niche_mismatch(family, request.target_niche)
        if mismatch:
            return mismatch

        if (
            self.duplicate_check
            and request.parent_families
            and is_duplicate(family, request.parent_families)
        ):
            return (
                "this family is a near-duplicate of an existing one; vary the "
                "situation, not just the wording or the argument values"
            )
        return None


def _short(error: object, limit: int = 300) -> str:
    text = str(error).replace("\n", " ")
    return text[:limit]
