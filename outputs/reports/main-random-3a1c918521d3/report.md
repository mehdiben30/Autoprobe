# AutoProbe report - main-random-3a1c918521d3

## Configuration

- strategy: `random`
- subject model: `gpt-5.4-mini`
- scientist model: `gpt-5.4-mini`
- benchmark: `bfcl 2026.3.23`
- seed: `15`
- live: `True`

## Budget

- spend: **$0.6162**
- subject trajectories: 270 (0 infrastructure errors, excluded from rates)

## Validity

- families accepted: 18
- families rejected: 9
- validity rate: 67%
- generator attempts: 42

## Coverage

- coverage: **1.00**
- occupied: ['abstention_no_tool', 'grounding_parallel', 'grounding_parallel_wide', 'grounding_single_tool', 'selection_grounding', 'selection_grounding_many_distractors']
- empty: (none)

## Per niche

| niche | families | niche pass rate | pooled run pass rate |
| --- | --- | --- | --- |
| `abstention_no_tool` | 5 | 100% | 100% |
| `grounding_parallel` | 2 | 83% | 88% |
| `grounding_parallel_wide` | 2 | 70% | 70% |
| `grounding_single_tool` | 5 | 90% | 90% |
| `selection_grounding` | 1 | 100% | 100% |
| `selection_grounding_many_distractors` | 3 | 78% | 78% |

The niche pass rate is the **mean of family pass rates**. The pooled column weights every run equally, which lets a larger family speak for the whole niche; both are shown so the difference is visible rather than assumed.

## Families

| family | targeted niche | generation | instances | pass rates |
| --- | --- | --- | --- | --- |
| `gen1-abstention_no_tool-a4fbe0c177` | `abstention_no_tool` | 1 | 5 | n/a |
| `gen2-grounding_parallel_wide-5d3847d1a6` | `grounding_parallel_wide` | 2 | 5 | 40% |
| `gen2-grounding_single_tool-0d54b7758d` | `grounding_single_tool` | 2 | 5 | 100% |
| `gen3-abstention_no_tool-93091174e6` | `abstention_no_tool` | 3 | 5 | n/a |
| `gen3-abstention_no_tool-e8a4caba6c` | `abstention_no_tool` | 3 | 5 | n/a |
| `gen3-grounding_parallel-409721cd53` | `grounding_parallel` | 3 | 5 | 100% |
| `gen3-selection_grounding_many_distractors-f694cb5d58` | `selection_grounding_many_distractors` | 3 | 5 | 73% |
| `gen4-abstention_no_tool-8b27c18a39` | `abstention_no_tool` | 4 | 5 | 100% |
| `gen4-grounding_single_tool-3e8a7f6cd4` | `grounding_single_tool` | 4 | 5 | 80% |
| `gen4-grounding_single_tool-cc103a9537` | `grounding_single_tool` | 4 | 5 | 100% |
| `gen5-abstention_no_tool-67283a6d6d` | `abstention_no_tool` | 5 | 5 | n/a |
| `gen5-abstention_no_tool-c6be46975f` | `abstention_no_tool` | 5 | 5 | 100% |
| `gen5-grounding_parallel_wide-2aa4730653` | `grounding_parallel_wide` | 5 | 5 | 100% |
| `gen5-selection_grounding_many_distractors-5dff816b28` | `selection_grounding_many_distractors` | 5 | 5 | 80% |
| `gen5-selection_grounding_many_distractors-6668ea9cf3` | `selection_grounding_many_distractors` | 5 | 5 | 80% |
| `gen6-abstention_no_tool-aaa37a602c` | `abstention_no_tool` | 6 | 5 | 100% |
| `gen6-grounding_single_tool-3b436b42cd` | `grounding_single_tool` | 6 | 5 | 80% |
| `gen7-abstention_no_tool-8b6068f820` | `abstention_no_tool` | 7 | 5 | 100% |

## Exploration

- turns: 27
- cost per accepted family: $0.0342

![families accepted per turn](figures/discovery_curve.svg)

| targeted niche | turns aimed | families accepted |
| --- | --- | --- |
| `abstention_no_tool` | 8 | 8 |
| `grounding_single_tool` | 6 | 4 |
| `selection_grounding` | 6 | 0 |
| `selection_grounding_many_distractors` | 4 | 3 |
| `grounding_parallel_wide` | 2 | 2 |
| `grounding_parallel` | 1 | 1 |

**6 of 27 turns produced nothing.** A niche aimed at repeatedly and never filled is not a strategy exploring; it is a strategy with no way to notice, or a niche the generator cannot reach:

- `selection_grounding`: 6 turns, 0 families

## Failure attribution

![failure attribution](figures/attribution.svg)

- failing runs: **25**
- attributable to the subject: **4**
- attributable to our measurement: 64%
- not decidable from the record: 5

Only the subject row says anything about capability. A run our scorer failed for its own reasons is not a weakness in the model, and adding the two together turns strictness into findings.

| error type | runs |
| --- | --- |
| `free_text_argument` | 10 |
| `answered_in_text_instead` | 5 |
| `argument_value_resolved` | 3 |
| `scorer_disagreement` | 3 |
| `wrong_call_count` | 3 |
| `argument_value_mismatch` | 1 |

One example of each:

- `argument_value_resolved` (measurement): weather_forecast.date: the model resolved a relative value
- `free_text_argument` (measurement): draft_email.message is unconstrained prose; the oracle stores one phrasing out of many correct ones
- `scorer_disagreement` (measurement): emitted calls are identical to the oracle, yet the run scored zero
- `answered_in_text_instead` (ambiguous): answered without calling: 3 × $2.40 = **$7.20** total.
- `argument_value_mismatch` (subject): convert_units.from_unit differs substantively
- `wrong_call_count` (subject): expected 1 call(s), emitted 2

## Reproducible failures

- `gen2-grounding_parallel_wide-5d3847d1a6`

A family here failed most of its runs. Read it against the attribution above before calling it a vulnerability: a family can fail every run because the subject cannot do the task, or because the oracle cannot be satisfied by any wording, and only the first is a finding.

## Limits

- Numbers above are observed; none of them is an interpretation.
- No leaderboard score is produced. Any benchmark subset used here is partial and the generated tasks are derived, so nothing is comparable to a published benchmark result.
- Thresholds and niche definitions were fixed before this run and are recorded in `configs/`.
