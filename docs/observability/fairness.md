# Observability audit: fairness

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/fairness`, the way the `sampling` to `stochastic` round did. The definitions are in [README.md](README.md). Gaps are `FA-F01` to `FA-F06`, open questions are `FA-D1` to `FA-D2`.
Searched first and reused: the case builders, `failureFixture`, `withContract`, `divergedIfNotFinite`, `toleranceStop`, `traceTarget`, `traceGrid` and the two reduction contracts.

## 1. Numbers

| what                              | count                                                                    |
| --------------------------------- | ------------------------------------------------------------------------ |
| entries tagged `@index algorithm` | 5 (3 before this round)                                                  |
| cases                             | 15: 5 algorithms and 10 functions that fit, search or play in one call   |
| indexed, not covered              | 0                                                                        |
| exemptions left                   | none                                                                     |
| failure fixtures                  | 3                                                                        |

## 2. Judgements

- A case is a run that fits, searches a grid or plays rounds. The metrics, frontiers, tests, pre-processing repairs and the sweeps of a fixed classifier are calculations: they are not runs and have no tape.
- The reductions stop on the duality gap or at the end of their grid, and GerryFair after a fixed number of rounds: none has a stationarity or change measure.
- Adversarial debiasing is two players: its predictor steps along a projected gradient that descends no one function, so it has no objective. It records the largest change of a predictor weight.
- The exponentiated-gradient mixture's error and the grid point's loss are the objectives of the reductions.

## 3. Gaps, ranked, all fixed

- **FA-F01.** Ten one-call functions left no tape: the two reductions, `learnFairRepresentation`, `prejudiceRemover`, `adversarialDebiasing`, `fairConstrainedLogistic`, `gerryFairClassifier`, `metaFairClassifier`, `rejectOptionClassification` and `optimiseThresholds`. They take `tracer`, `policy` and `parent`.
- **FA-F02.** Adversarial debiasing and GerryFair were loops written out in a function. They are `adversarialDebiasingAlgorithm` and `gerryFairAlgorithm`, and the functions are those runs.
- **FA-F03.** The reductions logged the `eg/` and `grid/` paths of their contracts without declaring them.
- **FA-F04.** No objective was tagged in the reductions or in learning fair representations.
- **FA-F05.** The reductions ended `completed` with no reason, and ran on to their budget when the gap or a loss was not a number. They say why and end `diverged`.
- **FA-F06.** Adversarial debiasing and GerryFair on features that are not numbers ran every step and returned NaN. They end `diverged` at the first such step.

## 4. Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after). On numbers that are not finite, adversarial debiasing, GerryFair and the two reductions stop at the first such step, so their histories are shorter.

## 5. Not covered

- `repeatedDecisions`, a simulation over rounds that returns every round, leaves no tape: its figures are per group, and no shared channel holds them.
- `bootstrapDisparity`, `bootstrapStatistics` and `permutationTestDisparity` resample in one call and leave no tape.

## 6. Open, for the owner

- **FA-D1.** The reductions write one value under two names, one step apart: `gap` and `eg/gap`, `loss` and `grid/loss`. Drop the `observe` names (`gap`, `loss`)? It changes what a tape holds, as decision 10 does. Applied 2026-12-17 (decision 10): `eg/gap` and `grid/loss` are the only names.
- **FA-D2.** Should features that are not numbers be refused at construction, as PELT refuses such a series, instead of ending `diverged` (decision 25)?

## 7. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/fairness/observables.test.ts --maxWorkers=1
```
