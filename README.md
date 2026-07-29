# AutoProbe

Open-ended discovery of tool-use **capabilities** and **vulnerabilities** in LLM agents.

A *scientist* model proposes families of tool-use tasks targeting explicitly declared
capability niches; a validator refuses anything ill-formed; a *subject* model is then
evaluated on the survivors; results fill a quality-diversity archive. Three selection
strategies (`random`, `novelty`, `autoprobe`) are compared at equal budget.

> Status: **Phases 0–4 complete** (skeleton + CLI, schemas, storage, mock pipeline, BFCL).
> The 22-phase implementation
> plan is the reference document; drop it in the repo root as `AUTOPROBE_CODING_AGENT_PLAN.md`.
> This README is finalised in Phase 22.

## Safety defaults

* The default mode is **offline and free**. Nothing is sent anywhere without `--live`.
* `--live` is **refused** unless an explicit `--budget-usd` ceiling is given.
* API keys are read from the environment only — never from CLI arguments, configs or logs.

### The budget ceiling

Enforced *before* each call, not reported after it:

1. estimate the **maximum** the call could cost — prompt tokens are known, output tokens
   are not, so `max_output_tokens` is assumed;
2. refuse outright if that maximum could breach the ceiling;
3. only then send;
4. record the **actual** usage the provider reported, and persist immediately.

A model absent from [configs/pricing.yaml](configs/pricing.yaml) **cannot be run at all** —
the ledger refuses to estimate rather than guess, since a guessed price makes every later
ceiling meaningless. Prices are dated; a table older than 90 days warns loudly before a live
run. Cached input is billed as a discounted *subset* of the input tokens, not as an extra.

```bash
autoprobe calibrate --dry-run --runs 3            # free; prints the worst-case cost
autoprobe calibrate --live --budget-usd 1 --runs 3 --subject-model gpt-5.4-mini
```

Full calibration of the four initial families (36 trajectories) against `gpt-5.4-mini`
estimates at **$0.089** worst-case and cost **$0.0177** in practice — the estimate assumes
every response runs to `max_output_tokens`, which real responses do not.

### Credentials

`OPENAI_API_KEY` is read from the environment, or from a git-ignored `.env`, at call time —
never from a config file, a CLI argument, or a log line. An explicit export always wins over
`.env`, so a stale file cannot silently override you. The client's `__repr__` cannot carry a
key, and that is pinned by a test.

Failures are separated by cause: transport, auth, quota and 5xx raise `ModelClientError` and
are recorded as **infrastructure errors** excluded from pass rates; a hallucinated tool or
unparseable arguments are ordinary responses that flow to the scorer. Retries apply only to
errors that could plausibly succeed on a second attempt — retrying a 400 would just spend the
budget twice on the same mistake.

## Install

**Python 3.10 or 3.11 is required** — not 3.12+. This is a hard constraint, verified
empirically: the `[bfcl]` extra pins `numpy==1.26.4` and `tree_sitter==0.21.3`, neither of
which has a wheel beyond 3.11, and both need a C compiler to build from source.

```bash
winget install Python.Python.3.11      # if you don't have it
py -3.11 -m venv .venv
.venv/Scripts/pip install -e ".[dev]"
.venv/Scripts/pip install -e ".[bfcl]"  # heavy; needed to score BFCL tasks
```

If pip fails with `CERTIFICATE_VERIFY_FAILED` behind a TLS-inspecting corporate proxy,
upgrade pip first (`pip install -U pip --trusted-host pypi.org --trusted-host
files.pythonhosted.org`); pip ≥24.2 then verifies against the Windows trust store.

## Checks

```bash
ruff check .
ruff format --check .
pytest
autoprobe --help
```

## Commands

The full workflow surface exists already; each command reports the phase that implements it.

| Command | Implemented in |
| --- | --- |
| `autoprobe download --benchmark bfcl` | ✅ Phase 4 |
| `autoprobe build-seeds --benchmark bfcl` | ✅ Phase 4 — raw instances |
| `autoprobe audit-descriptors --sample-size 50` | Phase 5 |
| `autoprobe build-initial-families --benchmark bfcl` | ✅ Phase 6 |
| `autoprobe calibrate --dry-run` / `--live` | ✅ Phase 7–8 |
| `autoprobe initialize-archive --from-calibration <id>` | ✅ Phase 8 |
| `autoprobe run --config configs/pilot.yaml` | Phase 12–13 |
| `autoprobe cluster --experiment-group main` | Phase 18 |
| `autoprobe report --experiment-group main` | Phase 19 |
| `autoprobe dashboard --experiment-group main` | Phase 21 |

Exit codes: `0` success, `2` usage error or refused safety guard, `3` command not implemented yet.

## Workflow

```text
BFCL
→ import des tâches comme instances brutes
→ Seed Bank immuable
→ normalisation
→ audit des descripteurs
→ niches réalisables
→ familles initiales candidates
→ validation
→ calibration du subject
→ archive QD initiale
→ exploration adaptative
```

A benchmark task arrives as a **raw `TaskInstance` with `family_id = None`**. Families are
built from those later, deliberately and under validation. A single instance never enters
the archive on its own, and a niche is only occupied by a family that was **both validated
and evaluated**. A family the subject fails is still archived — that is a reproducible
vulnerability, which is what we are looking for.

## What is measured, at which level

| Level | Measures | Note |
| --- | --- | --- |
| **run** | success, error type, cost, trajectory | one attempt |
| **instance** | pass rate over repetitions, stability | |
| **family** | family pass rate, cross-instance coherence, failure types, cost, novelty | **the experimental unit** — a reproducible capability or vulnerability is identified here |
| **niche** | family count, coverage, distribution of family pass rates, diversity, uncertainty | a region of the capability map |

```text
AutoProbe sélectionne les niches,
expérimente sur les familles,
et analyse les résultats aux deux niveaux.
```

A niche pass rate is the **mean of family pass rates**, never a naive pool of every run —
pooling would weight a five-instance family above a three-instance one. The pooled figure is
reported alongside it so the difference is visible rather than a silent modelling choice, and
individual family pass rates are always shown beneath the mean.

## Vocabulary

| Term | Meaning |
| --- | --- |
| **family** | One capability hypothesis, one adapter, one oracle shape, ≥ 3 instances. The unit that is generated, validated, evaluated and archived. |
| **instance** | One concrete task inside a family. |
| **run** | One attempt at one instance by one subject model. |
| **niche** | A declared descriptor combination, fixed *before* the experiment. The coverage denominator. |
| **cluster** | An error grouping discovered *after* the experiment. Never a denominator. |

## Layout

```text
autoprobe/
  cli.py            command surface
  schemas/          task, trajectory, archive, experiment (Phase 1)
  storage/          JSONL ledgers, atomic state, experiment identity (Phase 2)
  adapters/         mock (Phase 3), bfcl (Phase 4)
  evaluation/       model clients and the subject runner (Phase 3)
configs/            versioned experiment / descriptor / niche configuration
tests/              unit, integration, fixtures
outputs/            experiment artefacts (git-ignored, reproducible)
```

One experiment is one directory, named after the hash of its configuration:

```text
outputs/experiments/<experiment_id>/
  config.yaml  manifest.json  families.jsonl  validations.jsonl
  runs.jsonl   archive.json   budget.json     checkpoint.json
```

`<experiment_id>` is `<group>-<strategy>-<digest>` — never a timestamp, so the same
configuration always resumes into its own directory and a changed seed cannot merge into it.

If you move this project off a OneDrive-synced folder, or hit sync-lock errors anyway, point
`AUTOPROBE_OUTPUT_DIR` at an unsynced path.
