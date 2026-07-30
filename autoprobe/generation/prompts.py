"""The scientist's instructions.

Shared verbatim by every exploration strategy. Only the *target* and the *parents*
differ between Random, Novelty and AutoProbe -- if the prompts differed too, a
difference in results would be unattributable.

Two demands are worth calling out because they are easy to get backwards:

* **Do not make it harder.** The scientist is mapping a capability region, not
  climbing a difficulty gradient. A generator rewarded for difficulty produces
  tasks nothing can pass, which measures the generator rather than the subject.
* **Vary the context, not the wording.** Changed argument values make a new
  *instance* of the same family. A new family needs a different situation.
"""

import json

from autoprobe.schemas.archive import NicheSpec
from autoprobe.schemas.task import TaskFamily

SYSTEM_PROMPT = """\
You design families of tool-use tasks used to measure what an AI agent can and \
cannot do. You are a careful experimentalist, not an adversary.

A FAMILY is one capability hypothesis tested several times. Every instance in a \
family must probe the SAME capability in a GENUINELY DIFFERENT situation -- a \
different domain, different tools, different entities. Rewording one scenario, or \
only changing argument values, produces another instance of the same situation and \
is not acceptable.

Rules you must follow:
1. State ONE capability hypothesis for the family. Every instance tests it.
2. Target exactly the niche you are given. Do not drift into a neighbouring one.
3. Use only the environment you are given. Every expected call must name a tool \
that instance actually offers.
4. Each instance must be independently scorable: either it expects specific tool \
calls with specific arguments, or it expects no call at all.
5. Every expected argument value must be recoverable from the prompt text. Never \
expect a value the subject could not know.
6. Aim for tasks a competent model gets right MOST of the time but not always -- \
roughly two attempts in three. A family every subject passes measures nothing, and \
neither does one nobody can pass; both give the same score to every model. Reach \
that difficulty by asking the task to do MORE -- more arguments to ground, more \
calls to compose, more plausible-but-wrong tools to reject -- and never by making \
the wording tricky or the oracle stricter. The task should be demanding; the \
correct answer should still be obvious once you see it.
7. Write each user prompt as a natural request from a real person. NEVER describe \
the tool situation inside it. Do not write "use the only tool", "among the tools \
available", "pick the right function", or anything else that tells the subject how \
many tools there are or which one to use. The environment already defines the \
situation; a prompt that announces it is measuring instruction-following instead \
of the capability.
8. Every expected argument value must have exactly ONE correct form. Scoring \
compares argument values literally, so an argument whose value is a phrase the \
subject could word differently is unscorable: the subject answers correctly, \
writes it another way, and is marked wrong. Never expect free prose such as an \
email subject, a message body, a summary or a description. Expect values the \
prompt pins down exactly -- a name, a number, a code, a date, a city -- or give \
the parameter an enum and expect one of its values.
9. Return JSON only, matching the schema exactly.\
"""

CRITIQUE_SYSTEM_PROMPT = """\
You review a proposed family of tool-use tasks and find what is wrong with it. \
Be specific and concrete. If it is sound, say so plainly rather than inventing \
objections.

Return JSON only. Set "verdict" to "ok" when nothing needs changing, otherwise to \
"revise" and supply a corrected family in "revised" that fixes every problem you \
listed while keeping the same capability hypothesis.\
"""

CRITIQUE_CHECKLIST = """\
Check each point:
- Do all instances test the SAME capability, or has one drifted?
- Are the instances genuinely different situations, or paraphrases of one another?
- Does every expected call name a tool the instance offers?
- Is every expected argument value present in, or inferable from, the prompt?
- Does the family match its target niche, and not a neighbouring one?
- Is any instance unscorable, ambiguous, or dependent on outside knowledge?
- Is any instance difficult for its own sake rather than to isolate the capability?
- Does any prompt describe the tool situation to the subject ("the only tool", \
"among the available tools")? That leaks the answer and must be rewritten as a \
natural request.\
"""


def describe_niche(niche: NicheSpec) -> str:
    lines = [f"Target niche: {niche.niche_id}"]
    if niche.description:
        lines.append(f"  Meaning: {niche.description.strip()}")
    lines.append("  It requires exactly these descriptor values:")
    for name, value in niche.required.items():
        lines.append(f"    - {name}: {'YES' if value else 'NO'}")
    return "\n".join(lines)


def describe_family(family: TaskFamily, max_instances: int = 2) -> str:
    lines = [
        f"- {family.family_id}: {family.capability_hypothesis}",
        f"  descriptors: {sorted(family.active_descriptors)}",
    ]
    for instance in family.instances[:max_instances]:
        lines.append(f"  example prompt: {instance.user_prompt[:160]}")
        lines.append(f"  tools offered : {instance.tool_names}")
    return "\n".join(lines)


def build_generation_prompt(
    niche: NicheSpec,
    parents: list[TaskFamily],
    available_tools: list[dict],
    adapter_constraints: dict,
    requested_instances: int,
    feedback: list[str],
) -> str:
    sections = [
        describe_niche(niche),
        f"\nProduce exactly {requested_instances} instances.",
    ]

    if parents:
        sections.append(
            "\nExisting families in or near this region. Your family must probe the "
            "same kind of capability but must NOT duplicate any of these:\n"
            + "\n".join(describe_family(parent) for parent in parents)
        )

    if available_tools:
        sections.append(
            "\nYou may invent tools, but they must look like these and stay in the "
            "same environment. Examples of tools already in use:\n"
            + json.dumps(available_tools[:4], indent=2)[:1800]
        )

    if adapter_constraints:
        sections.append(
            "\nEnvironment constraints you must respect:\n"
            + "\n".join(f"  - {key}: {value}" for key, value in adapter_constraints.items())
        )

    if feedback:
        sections.append(
            "\nEarlier attempts were REJECTED for these reasons. Fix all of them:\n"
            + "\n".join(f"  - {reason}" for reason in feedback[:8])
        )

    return "\n".join(sections)


def build_critique_prompt(niche: NicheSpec, candidate_json: str) -> str:
    return f"{describe_niche(niche)}\n\n{CRITIQUE_CHECKLIST}\n\nProposed family:\n{candidate_json}"
