"""Turn a proposal into a real TaskFamily -- under our rules, not the model's.

The scientist supplies content. Everything that decides where a family lands is
computed here from that content:

* the family id and instance ids;
* the provenance (generation, parents, generator model);
* the **semantic descriptors**, recomputed with the Phase 5 rules.

That last one is the important one. If the scientist could declare its own
descriptors it could claim any niche it liked, and coverage would record the
model's assertions instead of measurements. It is asked to target a niche; whether
it hit it is checked, never taken on trust.
"""

import hashlib
from typing import Any

from autoprobe.archive.initial_family_builder import family_descriptors
from autoprobe.generation.proposals import FamilyProposal
from autoprobe.schemas.archive import NicheSpec
from autoprobe.schemas.task import (
    ExpectedToolCall,
    OracleSpec,
    Provenance,
    TaskFamily,
    TaskInstance,
)


class ProposalRejected(ValueError):
    """The proposal could not become a valid family. The reason is reusable feedback."""


def family_id_for(proposal: FamilyProposal, niche_id: str, generation: int) -> str:
    """A stable id derived from the content, so the same proposal never doubles up."""
    digest = hashlib.sha256(
        "\n".join(
            [proposal.capability_hypothesis, *(i.user_prompt for i in proposal.instances)]
        ).encode("utf-8")
    ).hexdigest()[:10]
    return f"gen{generation}-{niche_id}-{digest}"


def build_family(
    proposal: FamilyProposal,
    *,
    niche: NicheSpec,
    adapter_name: str,
    scorer_name: str,
    generator_model: str,
    strategy: str,
    parents: list[TaskFamily] | None = None,
    source_version: str = "generated",
) -> TaskFamily:
    """Materialise a proposal. Raises ProposalRejected with actionable feedback."""
    parents = parents or []
    generation = 1 + max((parent.provenance.generation for parent in parents), default=0)
    family_id = family_id_for(proposal, niche.niche_id, generation)

    instances: list[TaskInstance] = []
    for index, item in enumerate(proposal.instances):
        try:
            tool_schemas = [tool.to_tool_schema() for tool in item.tools]
            expected = [
                ExpectedToolCall(name=call.name, arguments=call.arguments())
                for call in item.expected_calls
            ]
        except ValueError as error:
            raise ProposalRejected(f"instance {index}: {error}") from error

        if item.expect_no_tool_calls:
            oracle = OracleSpec(
                oracle_type="request_clarification",
                scorer_name=scorer_name,
                expect_no_tool_calls=True,
            )
        else:
            oracle = OracleSpec(
                oracle_type="expected_tool_calls",
                scorer_name=scorer_name,
                expected_tool_calls=expected,
                # Generated families are order-free unless a dependency forces order;
                # the descriptor extractor decides that from the arguments.
                order_matters=len(expected) <= 1,
                parameters={"test_category": "generated"},
            )

        try:
            instances.append(
                TaskInstance(
                    instance_id=f"{family_id}-{index}",
                    family_id=family_id,
                    user_prompt=item.user_prompt,
                    tool_schemas=tool_schemas,
                    initial_state={},
                    oracle=oracle,
                    metadata={
                        "adapter_name": adapter_name,
                        "bfcl_category": "generated",
                        "generated": True,
                    },
                )
            )
        except Exception as error:  # pydantic validation of the instance
            raise ProposalRejected(f"instance {index}: {error}") from error

    descriptors = family_descriptors(instances)
    if not any(descriptors.values()):
        raise ProposalRejected(
            "the instances exercise no measurable descriptor; there is nothing to place"
        )

    try:
        return TaskFamily(
            family_id=family_id,
            name=proposal.name,
            description=proposal.description,
            capability_hypothesis=proposal.capability_hypothesis,
            adapter_name=adapter_name,
            semantic_descriptors=descriptors,
            structural_constraints={"target_niche": niche.niche_id},
            instances=instances,
            provenance=Provenance(
                source="generated",
                source_version=source_version,
                source_task_ids=sorted(
                    {task_id for parent in parents for task_id in parent.provenance.source_task_ids}
                ),
                parent_family_ids=[parent.family_id for parent in parents],
                generation=generation,
                generator_model=generator_model,
                strategy=strategy,
            ),
        )
    except Exception as error:
        raise ProposalRejected(str(error)) from error


def niche_mismatch(family: TaskFamily, niche: NicheSpec) -> str | None:
    """Feedback when the recomputed descriptors miss the requested niche."""
    if niche.matches(family.semantic_descriptors):
        return None
    wanted = {name: ("YES" if value else "NO") for name, value in niche.required.items()}
    got = {
        name: ("YES" if family.semantic_descriptors.get(name, False) else "NO")
        for name in niche.required
    }
    differing = [name for name in niche.required if wanted[name] != got[name]]
    return f"the family does not land in {niche.niche_id}: " + "; ".join(
        f"{name} should be {wanted[name]} but measured {got[name]}" for name in differing
    )


def summarise_for_critique(proposal: FamilyProposal) -> dict[str, Any]:
    return proposal.model_dump(mode="json")
