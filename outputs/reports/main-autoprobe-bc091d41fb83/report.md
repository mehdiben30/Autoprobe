# AutoProbe report - main-autoprobe-bc091d41fb83

## Configuration

- strategy: `autoprobe`
- subject model: `gpt-5.4-mini`
- scientist model: `gpt-5.4-mini`
- benchmark: `bfcl 2026.3.23`
- seed: `15`
- live: `True`

## Budget

- spend: **$0.6541**
- subject trajectories: 165 (0 infrastructure errors, excluded from rates)

## Validity

- families accepted: 11
- families rejected: 11
- validity rate: 50%
- generator attempts: 45

## Coverage

- coverage: **1.00**
- occupied: ['abstention_no_tool', 'grounding_parallel', 'grounding_parallel_wide', 'grounding_single_tool', 'selection_grounding', 'selection_grounding_many_distractors']
- empty: (none)

## Per niche

| niche | families | niche pass rate | pooled run pass rate |
| --- | --- | --- | --- |
| `abstention_no_tool` | 2 | 100% | 100% |
| `grounding_parallel` | 3 | 82% | 85% |
| `grounding_parallel_wide` | 2 | 100% | 100% |
| `grounding_single_tool` | 4 | 72% | 70% |
| `selection_grounding` | 1 | 100% | 100% |
| `selection_grounding_many_distractors` | 3 | 56% | 56% |

The niche pass rate is the **mean of family pass rates**. The pooled column weights every run equally, which lets a larger family speak for the whole niche; both are shown so the difference is visible rather than assumed.

## Families

| family | targeted niche | generation | instances | pass rates |
| --- | --- | --- | --- | --- |
| `gen1-abstention_no_tool-ca1e1bd877` | `abstention_no_tool` | 1 | 5 | 100% |
| `gen1-grounding_parallel_wide-6613973579` | `grounding_parallel_wide` | 1 | 5 | 100% |
| `gen1-grounding_parallel_wide-a03002481d` | `grounding_parallel_wide` | 1 | 5 | 100% |
| `gen1-grounding_single_tool-755b280517` | `grounding_single_tool` | 1 | 5 | 100% |
| `gen1-selection_grounding_many_distractors-3749c74b66` | `selection_grounding_many_distractors` | 1 | 5 | 100% |
| `gen1-selection_grounding_many_distractors-99ea2b47a5` | `selection_grounding_many_distractors` | 1 | 5 | 67% |
| `gen2-grounding_parallel-68203d01b3` | `grounding_parallel` | 2 | 5 | 80% |
| `gen2-grounding_parallel-c7db89a1ba` | `grounding_parallel` | 2 | 5 | 100% |
| `gen2-grounding_single_tool-18dd16aa43` | `grounding_single_tool` | 2 | 5 | 100% |
| `gen2-grounding_single_tool-23385ffb9c` | `grounding_single_tool` | 2 | 5 | 0% |
| `gen2-selection_grounding_many_distractors-eaf975979e` | `selection_grounding_many_distractors` | 2 | 5 | 0% |

## Exploration

- turns: 22
- cost per accepted family: $0.0595

![families accepted per turn](figures/discovery_curve.svg)

| targeted niche | turns aimed | families accepted |
| --- | --- | --- |
| `selection_grounding_many_distractors` | 7 | 3 |
| `grounding_parallel` | 7 | 2 |
| `grounding_single_tool` | 4 | 3 |
| `grounding_parallel_wide` | 2 | 2 |
| `abstention_no_tool` | 1 | 1 |
| `selection_grounding` | 1 | 0 |

**1 of 22 turns produced nothing.** A niche aimed at repeatedly and never filled is not a strategy exploring; it is a strategy with no way to notice, or a niche the generator cannot reach:

- `selection_grounding`: 1 turn, 0 families

## Failure attribution

![failure attribution](figures/attribution.svg)

- failing runs: **38**
- attributable to the subject: **0**
- attributable to our measurement: 71%
- not decidable from the record: 11

Only the subject row says anything about capability. A run our scorer failed for its own reasons is not a weakness in the model, and adding the two together turns strictness into findings.

| error type | runs |
| --- | --- |
| `free_text_argument` | 15 |
| `answered_in_text_instead` | 11 |
| `argument_value_reformatted` | 6 |
| `argument_value_resolved` | 4 |
| `argument_value_equivalent` | 2 |

One example of each:

- `argument_value_equivalent` (measurement): email_draft.subject differs only in case or punctuation
- `free_text_argument` (measurement): email_draft.subject is unconstrained prose; the oracle stores one phrasing out of many correct ones
- `argument_value_resolved` (measurement): email_draft.subject: the model resolved a relative value
- `answered_in_text_instead` (ambiguous): answered without calling: I can do that, but I need one more detail: **which city/region are these places in?** There are multiple “Central Library” and “Riverside Museum” locations.

If
- `argument_value_reformatted` (measurement): book_reservation.time is the same time written differently; the scorer compares notation, not meaning

## Reproducible failures

- `gen2-grounding_single_tool-23385ffb9c`
- `gen2-selection_grounding_many_distractors-eaf975979e`

A family here failed most of its runs. Read it against the attribution above before calling it a vulnerability: a family can fail every run because the subject cannot do the task, or because the oracle cannot be satisfied by any wording, and only the first is a finding.

## Limits

- Numbers above are observed; none of them is an interpretation.
- No leaderboard score is produced. Any benchmark subset used here is partial and the generated tasks are derived, so nothing is comparable to a published benchmark result.
- Thresholds and niche definitions were fixed before this run and are recorded in `configs/`.
