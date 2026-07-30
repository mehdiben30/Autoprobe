# AutoProbe report - main-nano-autoprobe-4160671ef380

## Configuration

- strategy: `autoprobe`
- subject model: `gpt-5.4-nano`
- scientist model: `gpt-5.4-mini`
- benchmark: `bfcl 2026.3.23`
- seed: `15`
- live: `True`

## Budget

- spend: **$0.6357**
- subject trajectories: 45 (0 infrastructure errors, excluded from rates)

## Validity

- families accepted: 3
- families rejected: 15
- validity rate: 17%
- generator attempts: 46

## Coverage

- coverage: **1.00**
- occupied: ['abstention_no_tool', 'grounding_parallel', 'grounding_parallel_wide', 'grounding_single_tool', 'selection_grounding', 'selection_grounding_many_distractors']
- empty: (none)

## Per niche

| niche | families | niche pass rate | pooled run pass rate |
| --- | --- | --- | --- |
| `abstention_no_tool` | 1 | 100% | 100% |
| `grounding_parallel` | 1 | 33% | 33% |
| `grounding_parallel_wide` | 1 | 93% | 93% |
| `grounding_single_tool` | 2 | 83% | 88% |
| `selection_grounding` | 1 | 56% | 56% |
| `selection_grounding_many_distractors` | 1 | 80% | 80% |

The niche pass rate is the **mean of family pass rates**. The pooled column weights every run equally, which lets a larger family speak for the whole niche; both are shown so the difference is visible rather than assumed.

## Families

| family | targeted niche | generation | instances | pass rates |
| --- | --- | --- | --- | --- |
| `gen1-grounding_parallel_wide-10a36df566` | `grounding_parallel_wide` | 1 | 5 | 93% |
| `gen1-grounding_single_tool-349a513fd5` | `grounding_single_tool` | 1 | 5 | 100% |
| `gen1-selection_grounding_many_distractors-95384c1760` | `selection_grounding_many_distractors` | 1 | 5 | 80% |

## Exploration

- turns: 18
- cost per accepted family: $0.2119

![families accepted per turn](figures/discovery_curve.svg)

| targeted niche | turns aimed | families accepted |
| --- | --- | --- |
| `selection_grounding` | 12 | 0 |
| `selection_grounding_many_distractors` | 2 | 1 |
| `grounding_single_tool` | 2 | 1 |
| `grounding_parallel_wide` | 1 | 1 |
| `grounding_parallel` | 1 | 0 |

**13 of 18 turns produced nothing.** A niche aimed at repeatedly and never filled is not a strategy exploring; it is a strategy with no way to notice, or a niche the generator cannot reach:

- `selection_grounding`: 12 turns, 0 families
- `grounding_parallel`: 1 turn, 0 families

## Failure attribution

![failure attribution](figures/attribution.svg)

- failing runs: **4**
- attributable to the subject: **1**
- attributable to our measurement: 75%
- not decidable from the record: 0

Only the subject row says anything about capability. A run our scorer failed for its own reasons is not a weakness in the model, and adding the two together turns strictness into findings.

| error type | runs |
| --- | --- |
| `argument_value_resolved` | 3 |
| `argument_value_mismatch` | 1 |

One example of each:

- `argument_value_mismatch` (subject): get_food_calories.food differs substantively
- `argument_value_resolved` (measurement): get_weather_forecast.date: the model resolved a relative value

## Reproducible failures

- `bfcl_parallel_composition`

A family here failed most of its runs. Read it against the attribution above before calling it a vulnerability: a family can fail every run because the subject cannot do the task, or because the oracle cannot be satisfied by any wording, and only the first is a finding.

## Limits

- Numbers above are observed; none of them is an interpretation.
- No leaderboard score is produced. Any benchmark subset used here is partial and the generated tasks are derived, so nothing is comparable to a published benchmark result.
- Thresholds and niche definitions were fixed before this run and are recorded in `configs/`.
