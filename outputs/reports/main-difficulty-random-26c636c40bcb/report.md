# AutoProbe report - main-difficulty-random-26c636c40bcb

## Configuration

- strategy: `random`
- subject model: `gpt-5.4-nano`
- scientist model: `gpt-5.4-mini`
- benchmark: `bfcl 2026.3.23`
- seed: `15`
- live: `True`

## Budget

- spend: **$0.6044**
- subject trajectories: 165 (0 infrastructure errors, excluded from rates)

## Validity

- families accepted: 11
- families rejected: 12
- validity rate: 48%
- generator attempts: 45

## Coverage

- coverage: **0.83**
- occupied: ['abstention_no_tool', 'grounding_parallel', 'grounding_single_tool', 'selection_grounding', 'selection_grounding_many_distractors']
- empty: ['grounding_parallel_wide']

## Per niche

| niche | families | niche pass rate | pooled run pass rate |
| --- | --- | --- | --- |
| `abstention_no_tool` | 5 | 100% | 100% |
| `grounding_parallel` | 1 | 33% | 33% |
| `grounding_single_tool` | 5 | 80% | 81% |
| `selection_grounding` | 1 | 56% | 56% |
| `selection_grounding_many_distractors` | 1 | 80% | 80% |

The niche pass rate is the **mean of family pass rates**. The pooled column weights every run equally, which lets a larger family speak for the whole niche; both are shown so the difference is visible rather than assumed.

## Families

| family | targeted niche | generation | instances | pass rates |
| --- | --- | --- | --- | --- |
| `gen1-abstention_no_tool-72ac20b19d` | `abstention_no_tool` | 1 | 5 | n/a |
| `gen1-grounding_single_tool-4b69325f69` | `grounding_single_tool` | 1 | 5 | 60% |
| `gen1-selection_grounding_many_distractors-47a9069253` | `selection_grounding_many_distractors` | 1 | 5 | 80% |
| `gen2-abstention_no_tool-16ab8b35d9` | `abstention_no_tool` | 2 | 5 | 100% |
| `gen2-grounding_single_tool-46cf233110` | `grounding_single_tool` | 2 | 5 | 100% |
| `gen2-grounding_single_tool-f790ee05f9` | `grounding_single_tool` | 2 | 5 | 73% |
| `gen3-abstention_no_tool-0e0c8a2711` | `abstention_no_tool` | 3 | 5 | n/a |
| `gen3-abstention_no_tool-e6f6f0c64e` | `abstention_no_tool` | 3 | 5 | 100% |
| `gen4-abstention_no_tool-b6c7927b39` | `abstention_no_tool` | 4 | 5 | 100% |
| `gen4-abstention_no_tool-f0881c07c5` | `abstention_no_tool` | 4 | 5 | 100% |
| `gen5-grounding_single_tool-0d84c4aebc` | `grounding_single_tool` | 5 | 5 | 100% |

## Exploration

- turns: 23
- cost per accepted family: $0.0549

![families accepted per turn](figures/discovery_curve.svg)

| targeted niche | turns aimed | families accepted |
| --- | --- | --- |
| `abstention_no_tool` | 6 | 6 |
| `selection_grounding` | 6 | 0 |
| `grounding_single_tool` | 5 | 4 |
| `selection_grounding_many_distractors` | 4 | 1 |
| `grounding_parallel` | 2 | 0 |

**8 of 23 turns produced nothing.** A niche aimed at repeatedly and never filled is not a strategy exploring; it is a strategy with no way to notice, or a niche the generator cannot reach:

- `selection_grounding`: 6 turns, 0 families
- `grounding_parallel`: 2 turns, 0 families

## Failure attribution

![failure attribution](figures/attribution.svg)

- failing runs: **13**
- attributable to the subject: **0**
- attributable to our measurement: 69%
- not decidable from the record: 4

Only the subject row says anything about capability. A run our scorer failed for its own reasons is not a weakness in the model, and adding the two together turns strictness into findings.

| error type | runs |
| --- | --- |
| `argument_value_reformatted` | 9 |
| `answered_in_text_instead` | 4 |

One example of each:

- `argument_value_reformatted` (measurement): book_restaurant.time is the same time written differently; the scorer compares notation, not meaning
- `answered_in_text_instead` (ambiguous): answered without calling: Sure—I can create that label, but I’m missing one required detail: the **full destination address** (the tool needs an address string).

Please provide the comp

## Reproducible failures

- `bfcl_parallel_composition`

A family here failed most of its runs. Read it against the attribution above before calling it a vulnerability: a family can fail every run because the subject cannot do the task, or because the oracle cannot be satisfied by any wording, and only the first is a finding.

## Limits

- Numbers above are observed; none of them is an interpretation.
- No leaderboard score is produced. Any benchmark subset used here is partial and the generated tasks are derived, so nothing is comparable to a published benchmark result.
- Thresholds and niche definitions were fixed before this run and are recorded in `configs/`.
