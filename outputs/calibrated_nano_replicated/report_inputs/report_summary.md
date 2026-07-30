# Report inputs — replicated calibrated experiment

Source: `outputs/calibrated_nano_replicated/` · configuration `configs/calibrated_nano_replicated.yaml`

All values below are read from the run ledgers. No API call was made to produce
this analysis, and no experiment file was modified.

## 1. Complete matched replicates

**3 complete matched replicates**: `replicate_01`, `replicate_02`, `replicate_03` — each containing all three of Uniform, Novelty-guided and Adaptive-QD.

| Replicate | Seed | Status | Source |
| --- | --- | --- | --- |
| `replicate_01` | 101 | complete (3/3 arms) | `outputs/calibrated_nano_replicated/replicate_01/` |
| `replicate_02` | 202 | complete (3/3 arms) | `outputs/calibrated_nano_replicated/replicate_02/` |
| `replicate_03` | 303 | complete (3/3 arms) | `outputs/calibrated_nano_replicated/replicate_03/` |
| `replicate_04` | — | not started | — |
| `replicate_05` | — | not started | — |

Replicates 04 and 05 were planned (seeds 404, 505) and never executed; the
group was reduced to k=3 for wall-clock reasons. No replicate was excluded for
being partially complete.

## 2. Strategy comparison

Per-replicate values, then mean and standard deviation across the 3 replicates.
The unit of comparison is the replicate.

| Metric | Uniform | Novelty-guided | Adaptive-QD |
| --- | --- | --- | --- |
| Final niche coverage | 1.000 ± 0.000<br><sub>1.000, 1.000, 1.000</sub> | 0.667 ± 0.000<br><sub>0.667, 0.667, 0.667</sub> | 1.000 ± 0.000<br><sub>1.000, 1.000, 1.000</sub> |
| Coverage gain / $ | 0.536 ± 0.024<br><sub>0.562, 0.515, 0.530</sub> | 0.000 ± 0.000<br><sub>0.000, 0.000, 0.000</sub> | 0.473 ± 0.031<br><sub>0.437, 0.493, 0.489</sub> |
| Validity rate (accepted / attempts) | 0.397 ± 0.034<br><sub>0.429, 0.400, 0.362</sub> | 0.050 ± 0.025<br><sub>0.022, 0.065, 0.064</sub> | 0.150 ± 0.066<br><sub>0.217, 0.085, 0.149</sub> |
| Accepted families | 18 ± 0.577<br><sub>18, 18, 17</sub> | 2 ± 1.155<br><sub>1, 3, 3</sub> | 7 ± 3.000<br><sub>10, 4, 7</sub> |
| Generator attempts | 45 ± 2.517<br><sub>42, 45, 47</sub> | 46 ± 0.577<br><sub>46, 46, 47</sub> | 47 ± 0.577<br><sub>46, 47, 47</sub> |
| Subject trajectories | 271 ± 13.528<br><sub>285, 270, 258</sub> | 35 ± 17.321<br><sub>15, 45, 45</sub> | 115 ± 52.678<br><sub>165, 60, 120</sub> |
| Genuine subject errors | 6 ± 5.196<br><sub>3, 12, 3</sub> | 0 ± 0.577<br><sub>0, 1, 0</sub> | 5 ± 7.000<br><sub>13, 0, 2</sub> |
| Genuine errors / 100 trajectories | 2.22 ± 1.927<br><sub>1.05, 4.44, 1.16</sub> | 0.74 ± 1.283<br><sub>0.00, 2.22, 0.00</sub> | 3.18 ± 4.152<br><sub>7.88, 0.00, 1.67</sub> |
| Reproducible vulnerabilities | 1 ± 1.000<br><sub>0, 2, 1</sub> | 0 ± 0.000<br><sub>0, 0, 0</sub> | 1 ± 1.155<br><sub>2, 0, 0</sub> |
| Scoring artefacts | 18 ± 18.230<br><sub>2, 38, 15</sub> | 0 ± 0.000<br><sub>0, 0, 0</sub> | 7 ± 11.015<br><sub>20, 0, 2</sub> |
| Infrastructure errors | 1 ± 1.732<br><sub>3, 0, 0</sub> | 0 ± 0.000<br><sub>0, 0, 0</sub> | 5 ± 6.429<br><sub>2, 0, 12</sub> |
| Total cost (USD) | 0.6233 ± 0.027<br><sub>0.5935, 0.6476, 0.6287</sub> | 0.6361 ± 0.054<br><sub>0.6132, 0.5968, 0.6983</sub> | 0.7071 ± 0.048<br><sub>0.7625, 0.6767, 0.6821</sub> |

Stop reasons:

| Replicate | Uniform | Novelty-guided | Adaptive-QD |
| --- | --- | --- | --- |
| `replicate_01` | `target_accepted_families reached` | `max_generator_attempts exhausted` | `max_generator_attempts exhausted` |
| `replicate_02` | `target_accepted_families reached` | `max_generator_attempts exhausted` | `max_generator_attempts exhausted` |
| `replicate_03` | `max_generator_attempts exhausted` | `max_generator_attempts exhausted` | `max_generator_attempts exhausted` |

Per-run detail: `outputs/calibrated_nano_replicated/report_inputs/run_metrics.csv`. Per-metric aggregates: `strategy_summary.csv`.

## 3. Matched coverage differences

Differences taken **inside each replicate**, where all three arms share a seed.

| Comparison | `replicate_01` | `replicate_02` | `replicate_03` | Mean | SD |
| --- | --- | --- | --- | --- | --- |
| Adaptive-QD − Uniform | +0.0000 | +0.0000 | +0.0000 | +0.0000 | 0.0000 |
| Adaptive-QD − Novelty-guided | +0.3333 | +0.3333 | +0.3333 | +0.3333 | 0.0000 |

Adaptive-QD and Uniform both reached 1.000 coverage in every replicate, so their
difference is exactly zero three times over. Adaptive-QD exceeded Novelty-guided
by 0.3333 (two niches of six) in every replicate. **No significance is claimed:**
k=3, and a difference that is identical across replicates reflects a ceiling at
1.000 rather than a measured spread.

## 4. Niche-level results for GPT-5.4-nano

Aggregated over all three strategies and all three replicates.

| Niche | Families | Trajectories | Mean family pass rate | Min–max | Genuine errors / 100 traj | Vulnerable families | Scoring artefacts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `abstention_no_tool` | 17 | 255 | 1.000 | 1.00–1.00 | 0.00 | 0 | 0 |
| `grounding_parallel` | 14 | 210 | 0.867 | 0.53–1.00 | 5.71 | 0 | 13 |
| `grounding_parallel_wide` | 25 | 375 | 0.824 | 0.00–1.00 | 5.07 | 3 | 40 |
| `grounding_single_tool` | 16 | 240 | 0.979 | 0.80–1.00 | 0.00 | 0 | 4 |
| `selection_grounding_many_distractors` | 9 | 138 | 0.728 | 0.20–1.00 | 2.17 | 2 | 20 |

Per-strategy breakdown and per-family rows: `niche_capabilities.csv`, `family_capabilities.csv`.

## 5. GPT-5.4-nano: evidence-backed strengths and weaknesses

Based **only** on failures attributed to the subject. Scoring artefacts,
ambiguous outcomes and infrastructure errors are excluded throughout.

### Calibration on the four BFCL seed families

| Seed family | Pass rate |
| --- | --- |
| `bfcl_relevance_abstention` | 1.00 |
| `bfcl_multiple_or_sequential` | 0.56 |
| `bfcl_parallel_composition` | 0.33 |
| `bfcl_simple_selection` | 0.67 |
| **mean** | **0.64** |

Source: calibration `nano-init`, `outputs/calibrations/nano-init/`.

**Mean pass rate on generated families: 0.888** (n=81 families), against **0.64** on the real BFCL seed
families. Generated tasks were easier than the corpus they were derived from.

### Genuine subject errors by type

| Error type | Count | Share |
| --- | --- | --- |
| `wrong_call_count` | 28 | 82% |
| `argument_value_mismatch` | 5 | 15% |
| `wrong_tool_selected` | 1 | 3% |
| **total** | **34** | |

No `no_call_emitted`, `spurious_call` or `wrong_argument_keys` occurred.

For contrast, failures attributed to measurement rather than the subject:

| Artefact type | Count |
| --- | --- |
| `free_text_argument` | 53 |
| `argument_value_reformatted` | 12 |
| `argument_value_underspecified` | 12 |
| **total** | **77** |

### Where the errors are

`wrong_call_count` — 28 of the 34 genuine errors — falls entirely in the two
parallel niches:

| Niche | wrong_call_count |
| --- | --- |
| `grounding_parallel_wide` | 16 |
| `grounding_parallel` | 12 |

### Handled reliably

- **Tool selection.** One `wrong_tool_selected` across 1,263 trajectories. Across
  all niches including `selection_grounding_many_distractors`, the subject
  chose the right tool essentially always.
- **Abstention.** Zero `spurious_call`: the subject never invoked a tool where
  the oracle required none.
- **Emitting a call at all.** Zero `no_call_emitted`.

### Weakest

- **Parallel call composition.** All 28 `wrong_call_count` errors occur in
  `grounding_parallel` (12) and `grounding_parallel_wide` (16): asked for three
  or more calls, the subject emits fewer. This matches its seed calibration,
  where `bfcl_parallel_composition` was its worst family at 0.33.
- **Minor argument imprecision.** 5 `argument_value_mismatch`: merging a date
  into a time field (3), and carrying a unit into an item name (2).

### Isolated or reproducible

**5 of 81 families** met the reproducible-vulnerability
threshold (family pass rate ≤ 0.50):

| Replicate | Strategy | Family | Niche | Pass rate | Genuine errors |
| --- | --- | --- | --- | --- | --- |
| `replicate_01` | Adaptive-QD | `gen2-selection_grounding_many_distractors-8876c5296e` | `selection_grounding_many_distractors` | 0.40 | 1 |
| `replicate_01` | Adaptive-QD | `gen3-grounding_parallel_wide-19f3cdc905` | `grounding_parallel_wide` | 0.40 | 7 |
| `replicate_02` | Uniform | `gen4-grounding_parallel_wide-fec30a6b5a` | `grounding_parallel_wide` | 0.00 | 3 |
| `replicate_02` | Uniform | `gen3-grounding_parallel_wide-f30192d215` | `grounding_parallel_wide` | 0.47 | 0 |
| `replicate_03` | Uniform | `gen5-selection_grounding_many_distractors-0135eef577` | `selection_grounding_many_distractors` | 0.20 | 0 |

So the parallel weakness is **reproducible within a family** in a small number of
cases, and otherwise appears as scattered single-run failures.

### Capability dimensions

| Dimension | Evidence |
| --- | --- |
| Tool selection | strong — 1 error in 1,263 trajectories |
| Abstention | strong — 0 spurious calls |
| Argument grounding | mostly sound — 5 minor mismatches; the large apparent
  failure count was measurement, not the subject |
| **Parallel calls** | **weakest — all 28 under-calling errors** |
| Sequential calls | **no evidence** — no feasible niche isolates ordering |
| Distractors | no measured weakness; but see limitations |

## 6. Limitations of this evidence

1. **k=3.** Three replicates per arm. Differences are reported without any
   significance claim, and the coverage difference is identical across all three
   replicates because two arms sit at a 1.000 ceiling.
2. **Coverage is ceilinged.** Uniform and Adaptive-QD both reached 6/6 in every
   replicate, so the primary metric cannot separate them here.
3. **Novelty-guided produced almost nothing to measure.** 1–3 accepted families
   per run and 15–45 trajectories, against 258–285 for Uniform. Its per-100
   error rates rest on very few trajectories.
4. **Generated tasks were easier than the seed corpus** (0.89 against 0.64), so these results
   understate what the subject would fail on real BFCL tasks.
5. **Measurement still dominates the raw failure count.** 77 scoring artefacts against 34
   genuine errors. Every number above depends on that attribution being right,
   and the taxonomy was derived from earlier data from this same system.
6. **Two niches are effectively unreachable**, and rejections concentrate there,
   so per-niche family counts are uneven.
7. **Sequential composition is untested.** No feasible niche isolates call
   ordering, so nothing here speaks to it.
8. **Scope.** BFCL-derived, single-turn, non-executable tool use, one subject
   model. Nothing generalises beyond that setting.

