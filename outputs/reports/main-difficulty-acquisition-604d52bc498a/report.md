# AutoProbe report - main-difficulty-acquisition-604d52bc498a

## Configuration

- strategy: `acquisition`
- subject model: `gpt-5.4-nano`
- scientist model: `gpt-5.4-mini`
- benchmark: `bfcl 2026.3.23`
- seed: `15`
- live: `True`

## Budget

- spend: **$0.6391**
- subject trajectories: 135 (0 infrastructure errors, excluded from rates)

## Validity

- families accepted: 9
- families rejected: 12
- validity rate: 43%
- generator attempts: 46

## Coverage

- coverage: **1.00**
- occupied: ['abstention_no_tool', 'grounding_parallel', 'grounding_parallel_wide', 'grounding_single_tool', 'selection_grounding', 'selection_grounding_many_distractors']
- empty: (none)

## Per niche

| niche | families | niche pass rate | pooled run pass rate |
| --- | --- | --- | --- |
| `abstention_no_tool` | 1 | 100% | 100% |
| `grounding_parallel` | 4 | 73% | 78% |
| `grounding_parallel_wide` | 2 | 90% | 90% |
| `grounding_single_tool` | 4 | 77% | 78% |
| `selection_grounding` | 1 | 56% | 56% |
| `selection_grounding_many_distractors` | 1 | 100% | 100% |

The niche pass rate is the **mean of family pass rates**. The pooled column weights every run equally, which lets a larger family speak for the whole niche; both are shown so the difference is visible rather than assumed.

## Families

| family | targeted niche | generation | instances | pass rates |
| --- | --- | --- | --- | --- |
| `gen1-grounding_parallel_wide-77805d9524` | `grounding_parallel_wide` | 1 | 5 | 80% |
| `gen1-selection_grounding_many_distractors-ab459df039` | `selection_grounding_many_distractors` | 1 | 5 | 100% |
| `gen2-grounding_parallel-78d256862d` | `grounding_parallel` | 2 | 5 | 100% |
| `gen3-grounding_parallel-af71d28a93` | `grounding_parallel` | 3 | 5 | 60% |
| `gen3-grounding_parallel-b9de14855b` | `grounding_parallel` | 3 | 5 | 100% |
| `gen3-grounding_parallel_wide-b370754df4` | `grounding_parallel_wide` | 3 | 5 | 100% |
| `gen3-grounding_single_tool-4db037f225` | `grounding_single_tool` | 3 | 5 | 80% |
| `gen4-grounding_single_tool-c0282032be` | `grounding_single_tool` | 4 | 5 | 80% |
| `gen5-grounding_single_tool-1a1b573d88` | `grounding_single_tool` | 5 | 5 | 80% |

## Exploration

- turns: 21
- cost per accepted family: $0.0710

![families accepted per turn](figures/discovery_curve.svg)

| targeted niche | turns aimed | families accepted |
| --- | --- | --- |
| `selection_grounding` | 12 | 0 |
| `grounding_parallel` | 3 | 3 |
| `grounding_single_tool` | 3 | 3 |
| `grounding_parallel_wide` | 2 | 2 |
| `selection_grounding_many_distractors` | 1 | 1 |

**12 of 21 turns produced nothing.** A niche aimed at repeatedly and never filled is not a strategy exploring; it is a strategy with no way to notice, or a niche the generator cannot reach:

- `selection_grounding`: 12 turns, 0 families

## Failure attribution

![failure attribution](figures/attribution.svg)

- failing runs: **18**
- attributable to the subject: **1**
- attributable to our measurement: 94%
- not decidable from the record: 0

Only the subject row says anything about capability. A run our scorer failed for its own reasons is not a weakness in the model, and adding the two together turns strictness into findings.

| error type | runs |
| --- | --- |
| `argument_value_reformatted` | 17 |
| `wrong_call_count` | 1 |

One example of each:

- `argument_value_reformatted` (measurement): get_weather_forecast.date_time is the same date written differently; the scorer compares notation, not meaning
- `wrong_call_count` (subject): expected 2 call(s), emitted 1

## Reproducible failures

- `bfcl_parallel_composition`

A family here failed most of its runs. Read it against the attribution above before calling it a vulnerability: a family can fail every run because the subject cannot do the task, or because the oracle cannot be satisfied by any wording, and only the first is a finding.

## Limits

- Numbers above are observed; none of them is an interpretation.
- No leaderboard score is produced. Any benchmark subset used here is partial and the generated tasks are derived, so nothing is comparable to a published benchmark result.
- Thresholds and niche definitions were fixed before this run and are recorded in `configs/`.
