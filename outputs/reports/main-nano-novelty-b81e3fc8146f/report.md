# AutoProbe report - main-nano-novelty-b81e3fc8146f

## Configuration

- strategy: `novelty`
- subject model: `gpt-5.4-nano`
- scientist model: `gpt-5.4-mini`
- benchmark: `bfcl 2026.3.23`
- seed: `15`
- live: `True`

## Budget

- spend: **$0.5241**
- subject trajectories: 45 (0 infrastructure errors, excluded from rates)

## Validity

- families accepted: 3
- families rejected: 14
- validity rate: 18%
- generator attempts: 45

## Coverage

- coverage: **0.67**
- occupied: ['abstention_no_tool', 'grounding_parallel', 'grounding_single_tool', 'selection_grounding']
- empty: ['selection_grounding_many_distractors', 'grounding_parallel_wide']

## Per niche

| niche | families | niche pass rate | pooled run pass rate |
| --- | --- | --- | --- |
| `abstention_no_tool` | 2 | 100% | 100% |
| `grounding_parallel` | 2 | 67% | 75% |
| `grounding_single_tool` | 2 | 83% | 88% |
| `selection_grounding` | 1 | 56% | 56% |

The niche pass rate is the **mean of family pass rates**. The pooled column weights every run equally, which lets a larger family speak for the whole niche; both are shown so the difference is visible rather than assumed.

## Families

| family | targeted niche | generation | instances | pass rates |
| --- | --- | --- | --- | --- |
| `gen1-abstention_no_tool-9b8bcd3b79` | `abstention_no_tool` | 1 | 5 | 100% |
| `gen1-grounding_parallel-a880473562` | `grounding_parallel` | 1 | 5 | 100% |
| `gen1-grounding_single_tool-a1bd05e541` | `grounding_single_tool` | 1 | 5 | 100% |

## Exploration

- turns: 17
- cost per accepted family: $0.1747

![families accepted per turn](figures/discovery_curve.svg)

| targeted niche | turns aimed | families accepted |
| --- | --- | --- |
| `grounding_parallel` | 8 | 1 |
| `selection_grounding` | 7 | 0 |
| `abstention_no_tool` | 1 | 1 |
| `grounding_single_tool` | 1 | 1 |

**7 of 17 turns produced nothing.** A niche aimed at repeatedly and never filled is not a strategy exploring; it is a strategy with no way to notice, or a niche the generator cannot reach:

- `selection_grounding`: 7 turns, 0 families

## Failure attribution

No failing runs.

## Reproducible failures

- `bfcl_parallel_composition`

A family here failed most of its runs. Read it against the attribution above before calling it a vulnerability: a family can fail every run because the subject cannot do the task, or because the oracle cannot be satisfied by any wording, and only the first is a finding.

## Limits

- Numbers above are observed; none of them is an interpretation.
- No leaderboard score is produced. Any benchmark subset used here is partial and the generated tasks are derived, so nothing is comparable to a published benchmark result.
- Thresholds and niche definitions were fixed before this run and are recorded in `configs/`.
