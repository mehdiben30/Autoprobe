# Strategy comparison

Equal budget: the strategies share the seed bank, the initial archive, both models, the validator, the prompts and every limit. Only target and parent selection differ.

![families accepted per turn](figures/discovery_curve.svg)

## What each strategy produced

| strategy | turns | accepted | rejected | validity | coverage | $/family | spend |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `acquisition` | 21 | 9 | 12 | 43% | 1.00 | $0.0710 | $0.6391 |
| `novelty` | 16 | 1 | 15 | 6% | 0.67 | $0.5275 | $0.5275 |
| `random` | 23 | 11 | 12 | 48% | 0.83 | $0.0549 | $0.6044 |

Coverage, not the family count, is what these strategies are being asked for. Counting families rewards refilling a cell that is already full, which is the opposite of open-ended discovery -- and a strategy aiming at empty cells is attempting the part that is hard by construction.

## What each strategy wasted

| strategy | turns | turns that produced nothing | worst niche |
| --- | --- | --- | --- |
| `acquisition` | 21 | 12 | `selection_grounding` (12 turns) |
| `novelty` | 16 | 15 | `grounding_parallel` (15 turns) |
| `random` | 23 | 8 | `selection_grounding` (6 turns) |

## Failure attribution

| strategy | failing runs | subject | measurement | ambiguous |
| --- | --- | --- | --- | --- |
| `acquisition` | 18 | 1 | 17 | 0 |
| `novelty` | 0 | 0 | 0 | 0 |
| `random` | 13 | 0 | 9 | 4 |

Only the subject column counts as a discovered weakness. A high measurement column means the tasks were unscorable rather than hard, and any conclusion drawn from the raw pass rate is measuring the oracle.

## Limits

- One run per strategy. Nothing here has an error bar, and the generator is sampled at temperature, so a rerun will not reproduce these families.
- No leaderboard score is produced. The benchmark subset is partial and the generated tasks are derived, so nothing is comparable to a published benchmark result.
