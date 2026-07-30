# AutoProbe — measured results

Every figure below is read from the experiment ledgers (`outputs/experiments/*/`) and the generated summaries (`outputs/reports/*/summary.json`). Nothing is estimated.

## Table 1 — All three runs, all arms

| Run | Subject | Rule 6 | Arm | Turns | Accepted | Rejected | Validity | Coverage | Trajectories | Spend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | `gpt-5.4-mini` | old rule 6 | `acquisition` | 22 | 11 | 11 | 50% | 1.00 | 165 | $0.6541 |
| R1 | `gpt-5.4-mini` | old rule 6 | `novelty` | 17 | 3 | 14 | 18% | 0.67 | 45 | $0.6421 |
| R1 | `gpt-5.4-mini` | old rule 6 | `random` | 27 | 18 | 9 | 67% | 1.00 | 270 | $0.6162 |
| R2 | `gpt-5.4-nano` | old rule 6 | `acquisition` | 18 | 3 | 15 | 17% | 1.00 | 45 | $0.6357 |
| R2 | `gpt-5.4-nano` | old rule 6 | `novelty` | 17 | 3 | 14 | 18% | 0.67 | 45 | $0.5241 |
| R2 | `gpt-5.4-nano` | old rule 6 | `random` | 25 | 12 | 13 | 48% | 1.00 | 180 | $0.6081 |
| R3 | `gpt-5.4-nano` | NEW rule 6 | `acquisition` | 21 | 9 | 12 | 43% | 1.00 | 135 | $0.6391 |
| R3 | `gpt-5.4-nano` | NEW rule 6 | `novelty` | 16 | 1 | 15 | 6% | 0.67 | 15 | $0.5275 |
| R3 | `gpt-5.4-nano` | NEW rule 6 | `random` | 23 | 11 | 12 | 48% | 0.83 | 165 | $0.6044 |

## Table 2 — Failure attribution

| Run | Arm | Failing runs | Subject | Measurement | Ambiguous | Artefact rate |
| --- | --- | --- | --- | --- | --- | --- |
| R1 | `acquisition` | 38 | 0 | 27 | 11 | 71% |
| R1 | `novelty` | 0 | 0 | 0 | 0 | n/a |
| R1 | `random` | 25 | 4 | 16 | 5 | 64% |
| R2 | `acquisition` | 4 | 1 | 3 | 0 | 75% |
| R2 | `novelty` | 0 | 0 | 0 | 0 | n/a |
| R2 | `random` | 13 | 0 | 10 | 3 | 77% |
| R3 | `acquisition` | 18 | 1 | 17 | 0 | 94% |
| R3 | `novelty` | 0 | 0 | 0 | 0 | n/a |
| R3 | `random` | 13 | 0 | 9 | 4 | 69% |

| Run | Failing runs | **Subject** | Measurement | Ambiguous |
| --- | --- | --- | --- | --- |
| **R1** | 63 | **4** | 43 | 16 |
| **R2** | 17 | **1** | 13 | 3 |
| **R3** | 31 | **1** | 26 | 4 |

## Table 3 — Failure types per run

| Error type | R1 | R2 | R3 |
| --- | --- | --- | --- |
| `answered_in_text_instead` | 16 | 3 | 4 |
| `argument_value_equivalent` | 2 | 0 | 0 |
| `argument_value_mismatch` | 1 | 1 | 0 |
| `argument_value_reformatted` | 6 | 1 | 26 |
| `argument_value_resolved` | 7 | 6 | 0 |
| `free_text_argument` | 25 | 6 | 0 |
| `scorer_disagreement` | 3 | 0 | 0 |
| `wrong_call_count` | 3 | 0 | 1 |

## Table 4 — Pass rates over generated families

| Run | Arm | Families | Mean PR | Min PR | Max PR | Perfect (1.00) | Reproducible failures (<=0.50) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | `acquisition` | 11 | 0.770 | 0.00 | 1.00 | 7 | 2 |
| R1 | `novelty` | 3 | 1.000 | 1.00 | 1.00 | 3 | 0 |
| R1 | `random` | 18 | 0.907 | 0.40 | 1.00 | 12 | 1 |
| R2 | `acquisition` | 3 | 0.911 | 0.80 | 1.00 | 1 | 0 |
| R2 | `novelty` | 3 | 1.000 | 1.00 | 1.00 | 3 | 0 |
| R2 | `random` | 12 | 0.928 | 0.60 | 1.00 | 9 | 0 |
| R3 | `acquisition` | 9 | 0.867 | 0.60 | 1.00 | 4 | 0 |
| R3 | `novelty` | 1 | 1.000 | 1.00 | 1.00 | 1 | 0 |
| R3 | `random` | 11 | 0.921 | 0.60 | 1.00 | 8 | 0 |

## Table 5 — Targeting: turns aimed vs families obtained

**R1**

| Arm | Niche | Turns aimed | Families | Wasted |
| --- | --- | --- | --- | --- |
| `acquisition` | `selection_grounding_many_distractors` | 7 | 3 |  |
| `acquisition` | `grounding_parallel` | 7 | 2 |  |
| `acquisition` | `grounding_single_tool` | 4 | 3 |  |
| `acquisition` | `grounding_parallel_wide` | 2 | 2 |  |
| `acquisition` | `abstention_no_tool` | 1 | 1 |  |
| `acquisition` | `selection_grounding` | 1 | 0 | **yes** |
| `novelty` | `selection_grounding` | 10 | 0 | **yes** |
| `novelty` | `grounding_parallel` | 5 | 1 |  |
| `novelty` | `abstention_no_tool` | 1 | 1 |  |
| `novelty` | `grounding_single_tool` | 1 | 1 |  |
| `random` | `abstention_no_tool` | 8 | 8 |  |
| `random` | `grounding_single_tool` | 6 | 4 |  |
| `random` | `selection_grounding` | 6 | 0 | **yes** |
| `random` | `selection_grounding_many_distractors` | 4 | 3 |  |
| `random` | `grounding_parallel_wide` | 2 | 2 |  |
| `random` | `grounding_parallel` | 1 | 1 |  |

**R2**

| Arm | Niche | Turns aimed | Families | Wasted |
| --- | --- | --- | --- | --- |
| `acquisition` | `selection_grounding` | 12 | 0 | **yes** |
| `acquisition` | `selection_grounding_many_distractors` | 2 | 1 |  |
| `acquisition` | `grounding_single_tool` | 2 | 1 |  |
| `acquisition` | `grounding_parallel_wide` | 1 | 1 |  |
| `acquisition` | `grounding_parallel` | 1 | 0 | **yes** |
| `novelty` | `grounding_parallel` | 8 | 1 |  |
| `novelty` | `selection_grounding` | 7 | 0 | **yes** |
| `novelty` | `abstention_no_tool` | 1 | 1 |  |
| `novelty` | `grounding_single_tool` | 1 | 1 |  |
| `random` | `grounding_single_tool` | 7 | 4 |  |
| `random` | `selection_grounding_many_distractors` | 6 | 2 |  |
| `random` | `abstention_no_tool` | 5 | 5 |  |
| `random` | `selection_grounding` | 4 | 0 | **yes** |
| `random` | `grounding_parallel_wide` | 2 | 1 |  |
| `random` | `grounding_parallel` | 1 | 0 | **yes** |

**R3**

| Arm | Niche | Turns aimed | Families | Wasted |
| --- | --- | --- | --- | --- |
| `acquisition` | `selection_grounding` | 12 | 0 | **yes** |
| `acquisition` | `grounding_parallel` | 3 | 3 |  |
| `acquisition` | `grounding_single_tool` | 3 | 3 |  |
| `acquisition` | `grounding_parallel_wide` | 2 | 2 |  |
| `acquisition` | `selection_grounding_many_distractors` | 1 | 1 |  |
| `novelty` | `grounding_parallel` | 15 | 0 | **yes** |
| `novelty` | `abstention_no_tool` | 1 | 1 |  |
| `random` | `abstention_no_tool` | 6 | 6 |  |
| `random` | `selection_grounding` | 6 | 0 | **yes** |
| `random` | `grounding_single_tool` | 5 | 4 |  |
| `random` | `selection_grounding_many_distractors` | 4 | 1 |  |
| `random` | `grounding_parallel` | 2 | 0 | **yes** |

## Table 6 — Per-niche pass rates (R3)

| Arm | Niche | Families | Niche PR (mean of families) | Pooled run PR |
| --- | --- | --- | --- | --- |
| `acquisition` | `abstention_no_tool` | 1 | 1.000 | 1.000 |
| `acquisition` | `grounding_parallel` | 4 | 0.733 | 0.778 |
| `acquisition` | `grounding_parallel_wide` | 2 | 0.900 | 0.900 |
| `acquisition` | `grounding_single_tool` | 4 | 0.767 | 0.778 |
| `acquisition` | `selection_grounding` | 1 | 0.556 | 0.556 |
| `acquisition` | `selection_grounding_many_distractors` | 1 | 1.000 | 1.000 |
| `novelty` | `abstention_no_tool` | 2 | 1.000 | 1.000 |
| `novelty` | `grounding_parallel` | 1 | 0.333 | 0.333 |
| `novelty` | `grounding_single_tool` | 1 | 0.667 | 0.667 |
| `novelty` | `selection_grounding` | 1 | 0.556 | 0.556 |
| `random` | `abstention_no_tool` | 5 | 1.000 | 1.000 |
| `random` | `grounding_parallel` | 1 | 0.333 | 0.333 |
| `random` | `grounding_single_tool` | 5 | 0.800 | 0.812 |
| `random` | `selection_grounding` | 1 | 0.556 | 0.556 |
| `random` | `selection_grounding_many_distractors` | 1 | 0.800 | 0.800 |

## Table 7 - Calibration: the subject on real BFCL seed families

Measured before any generated task was seen. This is what the subject can do on
the benchmark the tasks are derived from.

| Seed family | `gpt-5.4-mini` | `gpt-5.4-nano` |
| --- | --- | --- |
| `bfcl_relevance_abstention` | 1.00 | 1.00 |
| `bfcl_multiple_or_sequential` | 1.00 | 0.56 |
| `bfcl_parallel_composition` | 0.67 | 0.33 |
| `bfcl_simple_selection` | 0.89 | 0.67 |
| **mean** | **0.89** | **0.64** |

## Table 8 - Structural difficulty of generated tasks

| Source | Instances | Calls/task | Tools offered | Args to ground |
| --- | --- | --- | --- | --- |
| **Real BFCL seeds** | 12 | 1.33 | 1.58 | **3.67** |
| R1 generated (old rule 6) | 160 | 1.11 | 2.14 | 2.38 |
| R2 generated (old rule 6) | 90 | 0.99 | 1.89 | 1.76 |
| R3 generated (**new rule 6**) | 105 | 1.14 | 1.71 | **2.59** |

R3 against R2 is the difficulty ablation: arguments to ground rose 47% (1.76 to
2.59) and calls per task 15%, both moving toward the seed corpus without
overshooting it. The generator does respond to the instruction. Table 2 shows
what that bought.

## Table 9 - Genuine subject failures, enumerated

Every failure attributed to the subject across all three runs. There are six.

| Run | Type | Oracle expected | Model emitted |
| --- | --- | --- | --- |
| R1 | `argument_value_mismatch` | `'gallons'` | `'gallon'` |
| R1 | `wrong_call_count` | - | - |
| R1 | `wrong_call_count` | - | - |
| R1 | `wrong_call_count` | - | - |
| R2 | `argument_value_mismatch` | `'apples'` | `'apple'` |
| R3 | `wrong_call_count` | - | - |

Two of the six are singular/plural differences, which are arguably measurement
artefacts the taxonomy has not yet absorbed. The four `wrong_call_count` cases
are the only unambiguous capability failures in 1,065 trajectories.

## Table 10 - Cost

| Item | Amount |
| --- | --- |
| R1 (three arms) | $1.9124 |
| R2 (three arms) | $1.7679 |
| R3 (three arms) | $1.7710 |
| Calibration `gpt-5.4-mini` | $0.0173 |
| Calibration `gpt-5.4-nano` | $0.0055 |
| **All experiment ledgers** (incl. pilots and superseded runs) | **$6.6983** |

## Table 11 - Defects found in our own system

| Defect | Effect | Found by |
| --- | --- | --- |
| BFCL list-valued arguments read as a list of alternatives | correct answers scored zero; one false "vulnerability" | the `scorer_disagreement` self-check |
| Generator failures never written to `validations.jsonl` | validity rate would read 100% regardless of truth | two ledgers that should have agreed, disagreeing |
| `acquisition` discarded its own parent priority ordering | documented preference was not implemented | renaming the arm changed the RNG stream, breaking a single-seed test |
| `errors.py` and `scorability.py` held divergent copies of the free-text rule | notation differences attributed to the subject, inflating apparent discovery 15x | auditing the failures behind a headline number before publishing it |

## Implementation

| | |
| --- | --- |
| Source | 64 files, 11,438 lines |
| Tests | 22 files, 7,217 lines, 545 passing |
| Trajectories across all runs | 1,065 |
| Accepted families across all runs | 63 |
| Benchmark | BFCL 2026.3.23 (Apache-2.0) |
| Generator | `gpt-5.4-mini` throughout |
| Seed | 15 |
| Initial archive digest | R1/R2 `991add36c773eebd`, R3 `ce2f5df39903ef20` |
