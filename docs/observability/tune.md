# Observability audit: tune

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/tune`. The definitions are in [README.md](README.md). Gaps are `TU-F01` to `TU-F05`, open questions `TU-D1` and `TU-D2`.
Searched first and reused: the case builders, `failureFixture` and the run handle's own `end`.

## 1. Numbers

| what                                                    | count                                                                                                        |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| entries tagged `@index estimator` or `@index algorithm` | 8                                                                                                            |
| cases                                                   | 11: the study (twice), TPE, Bayesian optimisation (twice), the schedule simulation, four searches and `tune` |
| indexed, not covered                                    | 0                                                                                                            |
| exemptions left                                         | none                                                                                                         |
| failure fixtures                                        | 3 (the study, TPE, Bayesian optimisation)                                                                    |

## 2. Judgements

- A study, TPE and Bayesian optimisation end with their trials, their sampler or a lack of improvement: none has a stop measure, so `R3.stop` is skipped.
- A search fits every candidate. Its scores go to its observable channels, a step each, not to its run, so `R3` is skipped, and it is a direct estimator with no `.method`.
- With several directions no one value of a trial is the objective, so a multi-objective study tags none.

## 3. Gaps, ranked, all fixed

- **TU-F01.** A search whose every candidate failed, or whose refit threw, left its run on the tape with no `end` event. It ends `failed` with the message.
- **TU-F02.** The study, TPE and Bayesian optimisation tagged no objective. The study's `value` (one direction), TPE's `loss` and Bayesian optimisation's `value` are the objective; its `evaluations` are tagged too.
- **TU-F03.** A study that ended on a rule of its own gave the reason only in a `stop` message, and one that ended `failed` had none on its `end` event.
- **TU-F04.** A search and the schedule simulation ended `completed` with no reason.
- **TU-F05.** Bayesian optimisation declared `beta` for every acquisition and logged it only for the confidence bound.

## 4. Behaviour changes

Results are unchanged (compared case by case before and after). `beta` is no longer declared unless the acquisition is `ucb`.

## 5. Open, for the owner

- **TU-D1.** `tpeAlgorithm` takes an infinite loss as a value and `bayesianOptimisationAlgorithm` refuses it. Should they agree? (Optuna accepts it.)
- **TU-D2.** A study that stops after `patience` trials with no improvement, or a constant objective, says `converged`. The same question as decision 1 of [decisions.md](decisions.md).

## 6. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/tune/observables.test.ts --maxWorkers=1
```
