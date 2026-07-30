# AutoProbe report - main-nano-random-f71281627d00

## Configuration

- strategy: `random`
- subject model: `gpt-5.4-nano`
- scientist model: `gpt-5.4-mini`
- benchmark: `bfcl 2026.3.23`
- seed: `15`
- live: `True`

## Budget

- spend: **$0.6081**
- subject trajectories: 180 (0 infrastructure errors, excluded from rates)

## Validity

- families accepted: 12
- families rejected: 13
- validity rate: 48%
- generator attempts: 47

## Coverage

- coverage: **1.00**
- occupied: ['abstention_no_tool', 'grounding_parallel', 'grounding_parallel_wide', 'grounding_single_tool', 'selection_grounding', 'selection_grounding_many_distractors']
- empty: (none)

## Per niche

| niche | families | niche pass rate | pooled run pass rate |
| --- | --- | --- | --- |
| `abstention_no_tool` | 5 | 100% | 100% |
| `grounding_parallel` | 1 | 33% | 33% |
| `grounding_parallel_wide` | 1 | 100% | 100% |
| `grounding_single_tool` | 5 | 76% | 77% |
| `selection_grounding` | 1 | 56% | 56% |
| `selection_grounding_many_distractors` | 2 | 100% | 100% |

The niche pass rate is the **mean of family pass rates**. The pooled column weights every run equally, which lets a larger family speak for the whole niche; both are shown so the difference is visible rather than assumed.

## Families

| family | targeted niche | generation | instances | pass rates |
| --- | --- | --- | --- | --- |
| `gen1-abstention_no_tool-301f7a4a8e` | `abstention_no_tool` | 1 | 5 | n/a |
| `gen1-abstention_no_tool-3531ce8abc` | `abstention_no_tool` | 1 | 5 | 100% |
| `gen2-abstention_no_tool-1772bbd620` | `abstention_no_tool` | 2 | 5 | 100% |
| `gen2-abstention_no_tool-38536f1819` | `abstention_no_tool` | 2 | 5 | 100% |
| `gen2-grounding_single_tool-6d237e29ec` | `grounding_single_tool` | 2 | 5 | 73% |
| `gen2-grounding_single_tool-865ce71a7c` | `grounding_single_tool` | 2 | 5 | 80% |
| `gen2-grounding_single_tool-e14291dc9e` | `grounding_single_tool` | 2 | 5 | 60% |
| `gen3-abstention_no_tool-37d8598e9b` | `abstention_no_tool` | 3 | 5 | 100% |
| `gen3-grounding_parallel_wide-3899826464` | `grounding_parallel_wide` | 3 | 5 | 100% |
| `gen3-selection_grounding_many_distractors-b7b6632cca` | `selection_grounding_many_distractors` | 3 | 5 | 100% |
| `gen4-grounding_single_tool-6c8f5331b6` | `grounding_single_tool` | 4 | 5 | 100% |
| `gen4-selection_grounding_many_distractors-014dba769e` | `selection_grounding_many_distractors` | 4 | 5 | 100% |

## Exploration

- turns: 25
- cost per accepted family: $0.0507

![families accepted per turn](figures/discovery_curve.svg)

| targeted niche | turns aimed | families accepted |
| --- | --- | --- |
| `grounding_single_tool` | 7 | 4 |
| `selection_grounding_many_distractors` | 6 | 2 |
| `abstention_no_tool` | 5 | 5 |
| `selection_grounding` | 4 | 0 |
| `grounding_parallel_wide` | 2 | 1 |
| `grounding_parallel` | 1 | 0 |

**5 of 25 turns produced nothing.** A niche aimed at repeatedly and never filled is not a strategy exploring; it is a strategy with no way to notice, or a niche the generator cannot reach:

- `selection_grounding`: 4 turns, 0 families
- `grounding_parallel`: 1 turn, 0 families

## Failure attribution

![failure attribution](figures/attribution.svg)

- failing runs: **13**
- attributable to the subject: **0**
- attributable to our measurement: 77%
- not decidable from the record: 3

Only the subject row says anything about capability. A run our scorer failed for its own reasons is not a weakness in the model, and adding the two together turns strictness into findings.

| error type | runs |
| --- | --- |
| `free_text_argument` | 6 |
| `answered_in_text_instead` | 3 |
| `argument_value_resolved` | 3 |
| `argument_value_reformatted` | 1 |

One example of each:

- `argument_value_reformatted` (measurement): convert_units.from_unit is the same unit written differently; the scorer compares notation, not meaning
- `free_text_argument` (measurement): set_reminder.date is unconstrained prose; the oracle stores one phrasing out of many correct ones
- `answered_in_text_instead` (ambiguous): answered without calling: Sure—what tracking number (carrier code/number) corresponds to “ZX2049”?  
Once you share the actual tracking number, I can look it up.
- `argument_value_resolved` (measurement): get_weather.date: the model resolved a relative value

## Reproducible failures

- `bfcl_parallel_composition`

A family here failed most of its runs. Read it against the attribution above before calling it a vulnerability: a family can fail every run because the subject cannot do the task, or because the oracle cannot be satisfied by any wording, and only the first is a finding.

## Limits

- Numbers above are observed; none of them is an interpretation.
- No leaderboard score is produced. Any benchmark subset used here is partial and the generated tasks are derived, so nothing is comparable to a published benchmark result.
- Thresholds and niche definitions were fixed before this run and are recorded in `configs/`.
