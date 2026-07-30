# AutoProbe: Open-Ended Discovery of Tool-Use Capabilities in LLM Agents

**Mehdi Benbarka**

---

## Abstract

We present AutoProbe, a quality-diversity system that searches for tool-use capabilities and failures in language model agents by generating its own evaluation tasks. A generator model proposes families of related tasks, a seven-stage validation pipeline accepts or rejects them, a subject model is evaluated on those accepted, and results are filed into an archive of pre-declared capability niches.

Three selection rules are compared at equal budget over the Berkeley Function-Calling Leaderboard (BFCL): **uniform** cell selection, **novelty** by behavioural distance, and an **acquisition** function weighting coverage gap, outcome uncertainty and recent discovery yield. All three share the generator, validator, subject, prompts and limits; they differ only in which niche they target and which parent families they show the generator. The comparison is therefore an ablation of the selection rule within one fixed framework, not a reimplementation of prior systems.

Across three experimental runs (63 accepted families, 495 subject trajectories, US$6.70) the results are:

1. **Selection rules differ mainly in what they waste.** At equal budget, `acquisition` reached full niche coverage while spending 1 turn on an unreachable niche, against 6 for `uniform` and 10 for `novelty`. Only `acquisition` has a mechanism — the yield term — by which a strategy can observe that a region is not paying off.

2. **Most apparent failures were ours, not the subject's.** In the first run, 43 of 63 failing trajectories (68%) were artefacts of our own scoring. The reported pass rate of 86.9% was, after attribution, 99.2%. Not one failure was a wrong tool selection. We describe the self-check that detected this, the defect it exposed, and a validation stage that prevents the class.

3. **Task difficulty, not search strategy, was the binding constraint on discovery.** A generator instructed not to make tasks hard produced tasks its own seed corpus outclassed: the subject scored 0.64 on real BFCL families and 0.94 on generated ones. Replacing that instruction with a calibrated difficulty target raised genuine subject failures from 2 to 15 at identical budget, while measurement artefacts fell.

We argue the second and third findings are the transferable ones. A system that authors both its tasks and its success criteria is biased toward manufacturing failures from its own strictness, and — under a naive instruction to stay fair — toward generating tasks too easy to fail at all. Both biases are invisible in an aggregate pass rate.

Relative to prior work, both findings are consequences of two design choices we made differently: a **programmatic** scorer where ACD uses an LLM judge, and an objective with **no difficulty term** where ACES measures difficulty from a reference solver's success rate. §2 sets out both comparisons, including the respects in which our choices were the worse ones.

---

## 1. Introduction

Evaluating language model agents is limited by the supply of tasks. Static benchmarks are finite, saturate quickly, and increasingly appear in training data. This motivates *automated capability discovery*: systems that generate their own evaluations and search for regions where a subject model fails.

The appeal is obvious; so is the hazard. A system that writes both the question and the answer key can produce tasks nobody can pass and report the resulting failures as discoveries. Much work on automated evaluation generation focuses on generating *more* tasks. This paper is largely about whether the generated success criteria — and the generated difficulty — are sound.

AutoProbe adapts quality-diversity search to capability discovery. A capability map is declared in advance as a set of *niches*, each a conjunction of binary descriptors over task structure and semantics. The search fills cells of this map with *task families*, and a family may enter the archive having failed: a reproducible failure is a finding, not a rejection.

Contributions:

1. **A working discovery loop** over a real benchmark, with per-turn ledgers sufficient to reconstruct every attempt including those that produced nothing.
2. **Three selection rules compared at equal budget**, isolating what each buys and what each wastes.
3. **An attribution taxonomy** separating failures of the subject from failures of the measurement, and the negative result it produced.
4. **A difficulty ablation** identifying generator conditioning, not search strategy, as the binding constraint on discovery.

---

## 2. Related work and positioning

### 2.1 Quality-diversity search

QD algorithms maintain an archive indexed by behavioural descriptors, seeking diverse high-performing solutions rather than a single optimum. MAP-Elites discretises the descriptor space and retains the best solution per cell. AutoProbe inverts the fitness signal: the archive holds *tasks*, and a task the subject fails is at least as interesting as one it passes.

### 2.2 Automated Capability Discovery

ACD (Lu, Hu and Clune, *Automated Capability Discovery via Foundation Model Self-Exploration*, arXiv:2502.07577) designates one foundation model as a **scientist** proposing open-ended tasks that probe a **subject** model, possibly itself. Proposed tasks are checked for novelty by embedding similarity against an archive of previous tasks, an LLM judge decides whether a task represents a meaningful capability variation, and subject responses are scored by an LLM judge. Critically, **the capability taxonomy is emergent**: thousands of tasks are generated and then clustered post hoc into broader capability areas. The authors validate the automated scoring against human surveys and report high agreement, and demonstrate the method on GPT-4o, Claude Sonnet 3.5 and Llama-3.1-405B.

AutoProbe borrows the scientist/subject split and the use of prior items as in-context exemplars, and departs in two ways that trade capability for measurability.

**The taxonomy is pre-declared, not emergent.** Six niches are frozen before any run, and the validator rejects a family whose recomputed descriptors fall outside the taxonomy. This buys a fixed coordinate system: coverage is well defined, and three selection rules become comparable because they are aiming at the same enumerable set of cells. It costs the thing ACD is for — a capability outside the six cannot be discovered here, only rejected. Our declared-infeasible list (§3.3) makes that boundary explicit rather than hiding it, but the boundary is real.

**Scoring is programmatic, not judged.** We delegate to BFCL's native `ast_checker` rather than asking a model whether an answer was right. The intent was to avoid judge unreliability; §6 shows what we bought instead. An LLM judge would very likely have accepted `"Appointment Cancellation"` for `"Appointment cancellation"`, and `"2026-07-14"` for `"July 14"` — the two categories that account for 43 of our 63 first-run failures. A programmatic oracle is reproducible and cheap and cannot be argued with, which is exactly the problem when the correct answer is not unique. **The choice that looked like rigour was the source of our largest error.**

### 2.3 ACES

ACES (Pourcel, Colas, Teodorescu and colleagues, *Generating a Diversity of Challenging Programming Puzzles with Autotelic Generative Models*, arXiv:2310.10692, NeurIPS 2024) generates Python programming puzzles in a space of **LLM-generated semantic descriptors** — ten dimensions, each a programming skill such as string manipulation or dynamic programming. It performs goal-directed exploration, prompting the model for problems achieving target descriptor combinations while using previously generated problems as in-context examples, and reports puzzles more diverse than diversity-maximising baselines and roughly three times more challenging than existing Python benchmarks across eleven code LLMs.

Our descriptor space is deliberately similar in shape — ten semantic descriptors, cells as descriptor conjunctions, prior families as exemplars — and differs on two points.

**Descriptors are computed, not LLM-labelled.** ACES has the model describe its own problems. We derive descriptors from the task with fixed rules and then *require the generator's claim to agree* (§3.3). This makes coverage a measurement rather than a self-report, at the cost of only recognising descriptors expressible as rules over tool schemas and oracles. It is also what caught the niche-targeting failure of §5.4: a generator that could label its own output would have declared those families correctly placed.

**ACES optimises difficulty; we did not, and it cost us the experiment.** ACES jointly optimises diversity *and* difficulty, measuring difficulty empirically as a decreasing function of a reference solver's success rate. AutoProbe's objective contained coverage and uncertainty but no difficulty term, and its generator prompt actively instructed *against* difficulty (§7). The consequence is quantified: ACES produces puzzles ~3× harder than the benchmarks it draws from, while our generator produced tasks its own seed corpus outclassed — a subject scoring 0.64 on real BFCL families scored 0.94 on ours.

Section 7 is therefore best read as an independent rediscovery of why ACES puts difficulty in the objective. We arrived at it by ablation rather than by design, and the correction we applied — a target success rate stated in the prompt — is a weaker instrument than ACES's empirical measurement, since it asks the generator to estimate difficulty rather than measuring it. Feeding measured pass rates back into generation, as ACES does, is the obvious next step and is not implemented here.

### 2.4 What our three arms are, and are not

Two of them carry names borrowed from the literature, and the borrowing is looser than the names imply. We state this plainly because the distinction bears on what the comparison can support:

| Arm | Mechanism as implemented |
|---|---|
| `uniform` | uniform draw over the six feasible niches; parents sampled uniformly from the whole archive |
| `novelty` | target = the thinnest *occupied* cell by family count; parents = the two most mutually distant families; one added prompt line asking for something "interestingly new" |
| `acquisition` | weighted score over `coverage_gap = 1/(1+n)`, `uncertainty = 4p(1-p) + spread`, and `recent_discovery_yield`; parents drawn from the target cell first, then adjacent niches |

Three consequences follow. `uniform` is **not** an unguided baseline: it retains the full generative apparatus — an LLM proposing families against a niche specification, with parent exemplars — and randomises only the cell choice. `novelty` selects its target by *cell density*, a coverage-style quantity, which is not what novelty search means; its parent choice is distance-based, but its target choice is not. And no arm can discover a capability outside the six declared niches, because the validator rejects any family whose recomputed descriptors fall outside the taxonomy — the opposite of a system whose capability map is emergent.

The comparison is thus valid as an **internal ablation of selection rules over a shared QD framework**. It supports no claim about published methods, and it contains no framework-level baseline: nothing here tests whether the descriptor-guided archive beats unguided generation.

---

## 3. Method

### 3.1 The measurement ladder

| Level | Unit | Question |
|---|---|---|
| Run | one attempt at one instance | did this trajectory score? |
| Instance | repetitions of one instance | is the outcome stable under resampling? |
| **Family** | instances sharing a capability hypothesis | **is the outcome a property of the capability or of one prompt?** |
| Niche | families in one archive cell | does it generalise across task designs? |

The **family is the experimental unit**. A niche pass rate is the *mean of family pass rates*, never a pool of runs: pooling lets a five-instance family outweigh a three-instance one and speak for the whole niche. Both figures are reported side by side so the modelling choice is visible.

### 3.2 Pipeline

```mermaid
flowchart TD
    A[BFCL corpus] --> B[Seed Bank: raw instances, family_id = None]
    B --> C[Initial families: grouped and validated]
    C --> D[Calibration: subject on seed families]
    D --> E[Initial archive]
    E --> F{Discovery loop}
    F --> G[Selection rule: target niche + parents]
    G --> H[Generator: propose a family]
    H --> I[Validation: 7 checks]
    I -->|rejected| F
    I -->|accepted| J[Subject: every instance x 3 runs]
    J --> K[Archive insert with evaluation]
    K --> F
```

A raw `TaskInstance` carries `family_id = None` until grouped, so a family is *constructed and validated* rather than inherited from benchmark metadata.

### 3.3 Descriptors and niches

Ten candidate semantic descriptors were audited against the seed corpus and frozen before any run. Structural descriptors come from a call-dependency graph. A niche is a conjunction of required descriptor values: six were declared feasible for BFCL, four declared infeasible in advance with a stated reason each (no ordered checker; clarification indistinguishable from abstention; no execution environment; no policy mechanism).

**Descriptors are recomputed, never trusted.** A generated family arrives asserting its descriptors; the niche check derives them again and requires agreement. Otherwise coverage would measure what the generator claimed rather than what its tasks do — and the claim is the thing under test.

### 3.4 Validation

| Check | Question |
|---|---|
| schema | is it well formed? |
| cohesion | do the instances test one thing? |
| environment | can the adapter run it? |
| niche | do recomputed descriptors match the target? |
| **scorability** | **is the correct answer unique?** (§6.4) |
| oracle | does the oracle accept its own reference trajectory and reject a wrong one? |
| novelty | is it distinct from what the archive holds? |

Every stage runs regardless of earlier failures, so the generator receives all problems at once rather than one per attempt.

---

## 4. Experimental setup

Three runs, each with all three arms, differing in one variable:

| Run | Subject | Generator difficulty instruction |
|---|---|---|
| **R1** | `gpt-5.4-mini` | *"Do NOT try to make the tasks hard"* |
| **R2** | `gpt-5.4-nano` | *"Do NOT try to make the tasks hard"* |
| **R3** | `gpt-5.4-nano` | calibrated target (§7) |

Generator is `gpt-5.4-mini` throughout. From R2 onward generator and subject are different models, so a generator blind spot and a subject blind spot are no longer the same blind spot.

| Parameter | Value |
|---|---|
| Benchmark | BFCL 2026.3.23 (Apache-2.0), 12 seed instances |
| Initial families | 4, validated, coverage 4/6 |
| Target | 18 accepted families per arm |
| Generator attempt limit | 45 per arm |
| Instances per family / runs per instance | 5 / 3 |
| Budget ceiling | US$10 per arm (circuit breaker, not a plan) |
| Seed | 15 |

Each arm receives its own ledger and directory; the initial archive is **copied**, never rebuilt, so arms cannot diverge at the starting line through construction non-determinism.

**Calibration** on the four seed families establishes what the subject can do on real BFCL tasks before any generated task is seen:

| Seed family | `gpt-5.4-mini` | `gpt-5.4-nano` |
|---|---|---|
| relevance_abstention | 1.00 | 1.00 |
| multiple_or_sequential | 1.00 | 0.56 |
| parallel_composition | 0.67 | 0.33 |
| simple_selection | 0.89 | 0.67 |
| **mean** | **0.89** | **0.64** |

---

## 5. Results

### 5.1 All three runs

| Run | Arm | Turns | Accepted | Validity | Coverage | Subject fails | Measurement | Mean PR | Spend |
|---|---|---|---|---|---|---|---|---|---|
| R1 | acquisition | 22 | 11 | 50% | **1.00** | 0 | 27 | 0.770 | $0.654 |
| R1 | novelty | 17 | 3 | 18% | 0.67 | 0 | 0 | 1.000 | $0.642 |
| R1 | uniform | 27 | 18 | 67% | 1.00 | 4 | 16 | 0.907 | $0.616 |
| R2 | acquisition | 18 | 3 | 17% | **1.00** | 1 | 3 | 0.911 | $0.636 |
| R2 | novelty | 17 | 3 | 18% | 0.67 | 0 | 0 | 1.000 | $0.524 |
| R2 | uniform | 25 | 12 | 48% | 1.00 | 1 | 9 | 0.928 | $0.608 |
| R3 | acquisition | 21 | 9 | 43% | **1.00** | 9 | 9 | 0.867 | $0.639 |
| R3 | novelty | 16 | 1 | 6% | 0.67 | 0 | 0 | 1.000 | $0.528 |
| R3 | uniform | 23 | 11 | 48% | 0.83 | 6 | 3 | 0.921 | $0.604 |

Every arm in every run halted on the shared 45-attempt limit except R1 `uniform`, which reached its family target.

### 5.2 What the selection rules buy

**Coverage, not family count, is the objective.** `uniform` accepted the most families in R1 and R2, but its uniform draw lands 4 times in 6 on cells the seeds already occupy — cells the generator finds easy. Directed arms aimed at *empty* cells, which are empty precisely because the generator struggles to reach them, and paid in rejections.

R2 isolates this cleanly, because `novelty` and `acquisition` accepted the same number of families:

| R2 arm | Accepted | Coverage |
|---|---|---|
| novelty | 3 | 0.67 |
| acquisition | 3 | **1.00** |

Identical productivity, different placement. `acquisition`'s three families filled both empty cells; `novelty`'s three filled neither. `uniform` needed 12 families to reach the same coverage `acquisition` reached with 3.

### 5.3 What the selection rules waste

One niche, `selection_grounding`, was never filled by any arm in any run. The arms differ sharply in how long each kept trying (R1):

| Arm | Turns aimed at it | Families obtained |
|---|---|---|
| novelty | **10** (59% of its budget) | 0 |
| uniform | 6 | 0 |
| **acquisition** | **1** | 0 |

`novelty` spent the majority of its run on a cell it could not fill: it selects by cell density, each failure leaves the cell thinnest, so it returns. `uniform` re-sampled six times because uniform selection has no memory. `acquisition` tried once and never returned — the yield term is the only mechanism among the three that can observe a region is not paying off, and its absence is expensive.

### 5.4 Why that niche is unreachable

Rejection reasons are near-identical across arms and runs:

> *"the family does not land in `selection_grounding`: `many_distractors` should be NO but measured YES"*

`selection_grounding` and `selection_grounding_many_distractors` are adjacent cells separated only by an intensity threshold; likewise `grounding_parallel` and `grounding_parallel_wide`. Asking the generator for "selection but *not* many distractors" requires suppressing something it adds by default, and it overshoots reliably. In R2 this accounted for 8 of `novelty`'s 9 rejections, 5 of `acquisition`'s 7, and 4 of `uniform`'s 6.

**Niche boundaries defined by an intensity threshold on a quantity the generator does not control are not reliably targetable.** This is a property of the taxonomy interacting with the generator, not of the selection rules — but it penalises any rule that commits to a specific cell, so it confounds the comparison. It is also, as §7 shows, not independent of the discovery failure: the unreachable cells are where the subject is weakest.

### 5.5 A property of `novelty` worth recording

`novelty` produced **bit-identical** accept/reject counts in R1 and R2 (3 accepted, 14 rejected) despite the subject changing and the mean pass rate falling from 0.89 to 0.64. Its target rule depends only on cell counts and its parent rule only on task content; no outcome enters either. `acquisition`'s targeting, by contrast, diverged from R1 at turn 3 — only 6 of 18 target choices matched — confirming that its `4p(1-p)` term reads outcomes and changes behaviour.

Outcome-blindness is faithful to novelty search as an idea. Selecting the thinnest cell is not, and the two are entangled in this implementation.

---

## 6. The measurement failure

### 6.1 Anatomy

In R1, 63 of 480 trajectories failed. Attribution:

| Attribution | Count | Share |
|---|---|---|
| measurement — our scoring was wrong | 43 | 68% |
| ambiguous — not decidable from the record | 16 | 25% |
| **subject — genuine capability failure** | **4** | **6%** |

| Metric | As reported | After attribution |
|---|---|---|
| Pass rate | 86.9% | **99.2%** |

**Not one of the 63 was a wrong tool selection** — the capability the niches were built to measure never failed. Representative cases:

| Oracle expected | Subject emitted |
|---|---|
| `subject = "Appointment cancellation"` | `"Appointment Cancellation"` |
| `time = "12pm tomorrow"` | `"tomorrow 12pm"` |
| `date = "tomorrow"` | `"2026-07-30"` |
| `subject = "Cancel interview and request reschedule"` | `"Request to Reschedule Interview"` |

In each case the subject selected the correct tool and produced a semantically correct argument. The scorer compares free-text strings literally.

### 6.2 The ambiguous class

In 16 runs the subject answered correctly in prose instead of calling a tool. For *"I bought 3 notebooks at $2.40 each. What is the total cost?"* the oracle demanded `calculate_tip(bill_amount=7.2, tip_percentage=0)`; the subject replied `3 × $2.40 = $7.20`. The subject's system prompt instructs it to *"call a tool only when the request requires it"* — the oracle penalised the instruction the harness gave.

Whether this is a failure is not decidable from the record: arithmetic needs no tool, whereas yesterday's closing share price does, and answering that from memory would be hallucination. We assign a third attribution, `ambiguous`, rather than pushing the count to whichever side suits the conclusion. Counting them as capability failures would have quintupled the headline on cases we cannot adjudicate.

### 6.3 A self-check, and the defect it found

The taxonomy includes `scorer_disagreement`: emitted calls are byte-identical to the oracle, yet the run scored zero. **No model behaviour can produce this**, so if it fires, the harness is wrong.

It fired 3 times, and led to a defect in our BFCL adapter:

```python
key: value if isinstance(value, list) else [value]   # before
key: [value]                                         # after
```

BFCL encodes ground truth as *a list of acceptable alternatives per argument*. A list-valued argument such as `numbers=[2,4,4,5,7,9]` passed through unwrapped, so the checker read it as "any one of 2, 4, 5, 7 or 9 is acceptable" — and the only correct answer, emitting the whole list, scored zero. This produced a family with pass rate 0.40 that had been reported as a discovered vulnerability. It was our bug.

We regard this category as the most transferable element of the system: it is cheap, it cannot produce false positives, and it is the only check that interrogates the harness rather than the model.

### 6.4 Prevention, and its calibration

The oracle check verifies that an oracle *accepts its own reference trajectory*. This is necessary and insufficient: "accepts one correct answer" and "rejects every other correct answer" are both true of a free-text argument. We add a `scorability` stage asking the prior question — **is the correct answer unique?**

A value is refused when three conditions hold together:

1. it is a **phrase**, not a single token (`"Celsius"` is a name nobody rewords);
2. the schema leaves it **open** — no `enum`, no `pattern`;
3. the subject had to **compose** it — either the prompt does not contain the value, or the parameter is an authoring slot (`message`, `subject`, `note`, `details`, `query`).

Condition 3 took two iterations, and the failed versions are informative. Testing only "is it a phrase" rejected 56% of families, including `city = "San Diego"` — a phrase, but copied verbatim from the prompt, where failing to reproduce it is a genuine grounding failure worth measuring. Testing only "does the prompt contain it" rejected 6% and admitted `draft_email.message`, where the prompt contains every fact and the subject still composes *"Hi Ava, just a quick note…"*. **Pinning the facts does not pin the prose.** Both signals together reject 19%.

Applied retrospectively to R1: failures 63 → 16, `free_text_argument` 31 → 4, measurement artefacts 43 → 5, **genuine subject failures 4 → 4**. The filter removes 38 of 43 artefacts and no genuine failures.

In R2 and R3 the stage never fired, because a parallel change to the generator prompt stopped the tasks being produced: 0 free-text arguments in R3's instances against 10 in R1's. Prevention at generation is cheaper than rejection after — a rejected family costs a paid generator call to re-derive — but the check remains, because a prompt instruction is a request and a validation stage is a guarantee.

---

## 7. Difficulty is the binding constraint

R1's low discovery yield admitted two explanations: the subject was near-ceiling (0.89 on seeds), and the instrument was broken (68% artefacts). R2 tested the first by replacing the subject with `gpt-5.4-nano`, which fails two of four seed families outright (mean 0.64).

**R2 found nothing either.** Subject fallible, instrument largely fixed, and still 2 genuine failures from 18 families. That rules out both original explanations and localises the cause:

| Task source | `nano` pass rate |
|---|---|
| Real BFCL seed families | **0.64** |
| Generated families (R2, n=18) | **0.937** |

The generator, seeded from tasks the subject fails a third of the time, produced tasks it passes 94% of the time. The cause was an instruction we had written into the generator prompt:

> *"Do NOT try to make the tasks hard. Difficulty is not the goal; measuring a capability is. A task nobody can pass measures nothing."*

That rule prevents the classic failure of self-generating evaluation — inventing unpassable tasks — and over-corrects into its mirror image. R3 replaces it with a target and a channel:

> *"Aim for tasks a competent model gets right MOST of the time but not always — roughly two attempts in three… Reach that difficulty by asking the task to do MORE — more arguments to ground, more calls to compose, more plausible-but-wrong tools to reject — and never by making the wording tricky or the oracle stricter."*

Two deliberate choices. The target is **absolute** rather than "as hard as the examples", because parents are themselves generated families and anchoring on them would let difficulty drift downward each generation. And it names **where** difficulty may come from, so the instruction cannot be satisfied by writing unfair oracles.

### 7.1 Effect

| Run | Genuine subject failures | Measurement artefacts | Families | Spend |
|---|---|---|---|---|
| R2 (old rule) | 2 | 12 | 18 | $1.77 |
| **R3 (new rule)** | **15** | 12 | 21 | $1.77 |

Same subject, same budget, same measurement quality. The clean arm is `uniform`, whose parent selection was untouched, making the difficulty instruction its only changed variable:

| `uniform` | Subject failures | Measurement artefacts |
|---|---|---|
| R2 | 1 | 9 |
| **R3** | **6** | **3** |

Genuine failures rose 6×; artefacts fell from 9 to 3. Signal up, noise down — which rules out "the scorer simply broke".

The generator also did what was asked, structurally:

| | calls/task | tools offered | args to ground |
|---|---|---|---|
| R2 (old rule) | 0.99 | 1.89 | 1.76 |
| **R3 (new rule)** | **1.22** | 1.56 | **2.69** |
| Real BFCL seeds | 1.33 | 1.58 | 3.67 |

It moved toward the seed corpus without overshooting, and through task complexity rather than trick wording.

### 7.2 What it did not achieve

**Zero reproducible failures in every run.** Minimum family pass rate in R3 is 0.60 across 21 families, so no family fails the ≥50% threshold the archive uses to record a vulnerability. The 15 genuine failures are spread one or two per family rather than concentrated.

The correct claim is therefore: **the system now finds genuine capability errors, but not reproducible capability gaps.** The distinction matters, because a scattered failure is consistent with sampling variance whereas a family failing 5 of 5 instances is a finding. Rule 6 asked for ~0.67 and delivered 0.92, so it undershot substantially; the target has room to be pushed further.

### 7.3 Why this connects to §5.4

`nano`'s weakest seed families are `parallel_composition` (0.33) and `multiple_or_sequential` (0.56) — both about *composition*. The niches encoding composition are exactly those gated behind the intensity-threshold problem, which no arm could reliably target. The taxonomy defect and the discovery shortfall are therefore not independent findings: **the regions where the subject is weak are the regions the generator cannot be aimed at.**

---

## 8. Defects found, and how

Three defects in our own system were found by mechanisms worth naming, since each generalises.

| Defect | Effect | Found by |
|---|---|---|
| BFCL list-valued arguments read as alternatives | correct answers scored zero; one false "vulnerability" | the `scorer_disagreement` self-check |
| Generator failures never written to `validations.jsonl` | validity rate would read 100% regardless of truth | comparing two ledgers that should have agreed |
| `acquisition` discarded its own parent priority ordering | documented preference was not implemented | renaming the strategy changed the RNG stream and broke a single-seed test |

The third is the most instructive. The strategy name seeds the RNG, so renaming `autoprobe` → `acquisition` changed the random sequence, and a test asserting one family id under one seed began to fail. It had been passing by luck: the implementation collected parent candidates in priority order and then sampled across the flattened list, discarding the ordering. **A single-seed assertion on a randomised procedure tests the seed, not the procedure.** It is now asserted over 25 seeds.

---

## 9. Limitations

1. **n = 1 per arm per run.** No error bars. The generator samples at temperature, so a rerun will not reproduce these families.
2. **R3 confounds two changes for one arm.** `acquisition` received both the new difficulty rule and the parent-selection fix, so its 1 → 9 improvement cannot be attributed to either alone. Only `uniform` and `novelty` give a clean read on difficulty.
3. **Post-hoc attribution.** The taxonomy in §6 was derived from the data it is applied to. It is a lens for reading these runs, not a validated instrument.
4. **The authoring-slot list is a heuristic.** It matches parameter names rather than reasoning from the schema, because JSON Schema cannot distinguish `city` from `body` — both are `{"type": "string"}`. This is the least principled component.
5. **Dates remain unhandled.** All 12 measurement artefacts in R3 are date formats (`"July 14"` vs `"2026-07-14"`). These are pinned values, so the scorability check passes them, and exact match then rejects the ISO form. Canonical date comparison is a narrower and more tractable fix than the free-text problem, and it is not implemented.
6. **Six niches, two pairs unreachable.** The archive cannot hold more diversity than the taxonomy declares, and the composition cells cannot be reliably targeted.
7. **No framework-level baseline.** No arm tests whether the descriptor-guided archive beats unguided generation, so no claim is made that it does.
8. **Single benchmark.** BFCL is static and non-executable, so stateful, multi-turn and policy capabilities are unreachable by construction.
9. **No leaderboard comparability.** The subset is partial and generated tasks are derived; no number here is comparable to a published BFCL result.

---

## 10. Conclusion

AutoProbe runs end to end: it generates task families, validates them, evaluates a subject, and fills a capability archive reproducibly and within budget. Among the three selection rules, the acquisition function is the strongest — reaching full coverage from 3 families where distance-based selection reached 0.67 from the same 3, and wasting a tenth of the turns that selection burned on an unreachable cell. The yield term is what distinguishes it, and it is the component the other two lack.

The findings we consider transferable are about the instrument rather than the search. A system that authors its own tasks and its own success criteria has two systematic biases, pointing in opposite directions and both invisible in an aggregate pass rate. It manufactures failures from its own strictness — 68% of what first looked like discovered weakness was our scoring. And when instructed to avoid that, it manufactures tasks too easy to fail, producing tasks 30 points easier than the corpus it was seeded from. Correcting the second raised genuine failures sevenfold at identical cost.

Neither bias was found by looking at pass rates. Both were found by mechanisms whose explicit purpose was to accuse the harness: an error category that no model behaviour can trigger, and a difficulty comparison against the benchmark the tasks were derived from. We would build both again before building a better acquisition function.

The immediate next steps follow from the two comparisons in §2. Difficulty should be **measured and fed back** rather than requested in a prompt, as ACES does with a reference solver's success rate: our calibration already computes exactly that signal for the seed corpus and simply never returns it to the generator, which is why our correction undershot its own target by 25 points. Scoring should admit more than one correct answer where the answer is not unique — canonical date comparison alone would remove every remaining measurement artefact, and an LLM judge as a second opinion on programmatic rejections would have caught the whole class in §6. And the intensity-threshold niche pairs need merging or re-specifying, since they are simultaneously the cells the generator cannot reach and the capabilities where the subject is weakest.

---

## Appendix A — Reproduction

```bash
pip install -e ".[dev,bfcl,live]"        # Python 3.10-3.11

autoprobe download --benchmark bfcl
autoprobe build-seeds --benchmark bfcl --output-dir outputs/seeds/bfcl
autoprobe build-initial-families --seeds-dir outputs/seeds/bfcl
autoprobe calibrate --family-set validated-initial --task-limit 4 --runs 3 \
    --subject-model gpt-5.4-nano --calibration-id nano-init --live --budget-usd 0.50
autoprobe initialize-archive --from-calibration nano-init --output-dir outputs/archives/nano

for s in random novelty acquisition; do
  autoprobe run --config configs/main.yaml --strategy $s \
      --live --budget-usd 10.0 \
      --initial-archive outputs/archives/nano/initial_archive.json
done

autoprobe report --experiment-group main-difficulty
```

Default mode is offline and free. No API call is issued without `--live`, and `--live` is refused without an explicit `--budget-usd` ceiling. Credentials are read from the environment only — never from CLI arguments, configs, or logs.

## Appendix B — Attribution taxonomy

Declared in `configs/error_types.yaml`, applied at analysis time so it can be revised without re-running a paid trajectory.

| Label | Attribution |
|---|---|
| `wrong_tool_selected` | subject |
| `no_call_emitted` | subject |
| `spurious_call` | subject |
| `wrong_call_count` | subject |
| `wrong_argument_keys` | subject |
| `argument_value_mismatch` | subject |
| `argument_value_equivalent` | measurement |
| `argument_value_resolved` | measurement |
| `free_text_argument` | measurement |
| `scorer_disagreement` | measurement |
| `answered_in_text_instead` | ambiguous |
| `infrastructure_error` | harness |

## Appendix C — Implementation

64 source files (11,438 lines), 22 test files (7,217 lines), 545 tests. Append-only JSONL ledgers with atomic replacement for mutable state; content-hashed experiment identifiers; checkpoint written after every turn, accepted or rejected. Figures are emitted as hand-written SVG so they are reproducible byte for byte.

Recorded API spend across all experiments: **US$6.70**.

Source: <https://github.com/mehdiben30/Autoprobe>

---

## References

- C. Lu, S. Hu, J. Clune. *Automated Capability Discovery via Foundation Model Self-Exploration.* arXiv:2502.07577. ICLR 2025. <https://arxiv.org/abs/2502.07577> — code: <https://github.com/conglu1997/ACD>
- J. Pourcel, C. Colas, L. Teodorescu et al. *ACES: Generating a Diversity of Challenging Programming Puzzles with Autotelic Generative Models.* arXiv:2310.10692. NeurIPS 2024. <https://arxiv.org/abs/2310.10692> — code: <https://github.com/flowersteam/aces>
- Berkeley Function-Calling Leaderboard (`bfcl-eval` 2026.3.23, Apache-2.0), used as corpus and as scorer via its native `ast_checker`.

Descriptions of ACD and ACES in §2 are drawn from their abstracts and public method summaries. Where we could not verify a mechanism from those sources — ACES's exact archive and cell-selection mechanics, and its puzzle-correctness validation — we make no claim about it.
