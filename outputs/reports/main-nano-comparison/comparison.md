# Strategy comparison

Equal budget: the strategies share the seed bank, the initial archive, both models, the validator, the prompts and every limit. Only target and parent selection differ.

![families accepted per turn](figures/discovery_curve.svg)

## What each strategy produced

| strategy | turns | accepted | rejected | validity | coverage | $/family | spend |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `autoprobe` | 18 | 3 | 15 | 17% | 1.00 | $0.2119 | $0.6357 |
| `novelty` | 17 | 3 | 14 | 18% | 0.67 | $0.1747 | $0.5241 |
| `random` | 25 | 12 | 13 | 48% | 1.00 | $0.0507 | $0.6081 |

Coverage, not the family count, is what these strategies are being asked for. Counting families rewards refilling a cell that is already full, which is the opposite of open-ended discovery -- and a strategy aiming at empty cells is attempting the part that is hard by construction.

## What each strategy wasted

| strategy | turns | turns that produced nothing | worst niche |
| --- | --- | --- | --- |
| `autoprobe` | 18 | 13 | `selection_grounding` (12 turns) |
| `novelty` | 17 | 7 | `selection_grounding` (7 turns) |
| `random` | 25 | 5 | `selection_grounding` (4 turns) |

## Failure attribution

| strategy | failing runs | subject | measurement | ambiguous |
| --- | --- | --- | --- | --- |
| `autoprobe` | 4 | 1 | 3 | 0 |
| `novelty` | 0 | 0 | 0 | 0 |
| `random` | 13 | 0 | 10 | 3 |

Only the subject column counts as a discovered weakness. A high measurement column means the tasks were unscorable rather than hard, and any conclusion drawn from the raw pass rate is measuring the oracle.

## Limits

- One run per strategy. Nothing here has an error bar, and the generator is sampled at temperature, so a rerun will not reproduce these families.
- No leaderboard score is produced. The benchmark subset is partial and the generated tasks are derived, so nothing is comparable to a published benchmark result.
