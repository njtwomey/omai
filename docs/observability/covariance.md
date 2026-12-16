# Observability audit: covariance

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/covariance`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). The typed channels of the estimators are in [channels.md](channels.md). Gaps are `CV-F01` to `CV-F07`, open questions are `CV-D1` to `CV-D4`.
Searched first and reused: the case builders, `failureFixture`, `channels`, `startRun`, `traceTarget`, `toleranceStop`, `divergedIfNotFinite`, `matrixView` and the covariance channel tables.

## 1. Numbers

| what                 | count                                                                    |
| -------------------- | ------------------------------------------------------------------------ |
| indexed              | 8 algorithms and 12 estimators                                           |
| cases                | 39: 16 algorithms, 11 estimator configurations and 12 one-call functions |
| indexed, not covered | 0                                                                        |
| exemptions left      | none                                                                     |

## 2. Judgements

- The graphical lasso minimises a penalised likelihood: the objective is the objective and the duality gap measures stationarity. FastMCD lowers a log-determinant: it is the objective, and its fall is the change. The nearest correlation matrix minimises a distance, which is the objective.
- A closed form takes one step and minimises nothing along it. A search over a penalty grid or a list of candidates ends when every entry has been scored. Both are excused the objective and stop-measure rules.
- Input that is refused when the algorithm is built has no failure fixture. The fixtures for runs that go bad use finite entries large enough for their squares to overflow.

## 3. Gaps, ranked, all fixed

- **CV-F01.** `covarianceSelectionEstimator` threw on `fit` with every record switched on. It fits.
- **CV-F02.** A covariance that was not finite ended `converged` in the concentration steps and `completed` in the closed forms and the grids. It ends `diverged`.
- **CV-F03.** `neighbourhoodSelection` accepted an entry that is not a number and ended `converged`. It refuses it, as the other estimators of the area do.
- **CV-F04.** Twelve one-call functions left no tape. They take `tracer`, `policy` and `parent`.
- **CV-F05.** `tylerScatter` and `mEstimatorScatter` record the change of the scatter and the scatter at each iteration.
- **CV-F06.** Runs ended without saying why.
- **CV-F07.** Objective, stationarity and change had no quantity, and the concentration steps had no stop measure: `change` was added, with the typed channel `solver/change` on `minCovDet` and `ellipticEnvelope`.

## 4. Behaviour changes

Results on finite inputs are unchanged: compared case by case before and after.
- `neighbourhoodSelection` throws on an entry that is not a number.
- Runs whose estimate is not finite end `diverged`.
- `minCovDet` and `ellipticEnvelope` have one more channel, `solver/change`. It can be below zero by rounding.
- Runs gain end reasons; one that stops at a tolerance gains `stopValue` and `stopTolerance`.

## 5. Limits

- The unit tests of the source files were not run in this round, only the conformance tests of the area.
- The sweeps inside FastMCD's starts and the inner graphical lasso fits of the penalty search are not traced.

## 6. Open, for the owner

- **CV-D1.** Neighbourhood selection, CLIME, the adaptive graphical lasso and the penalty search end `converged` after a fixed amount of work. Should they say `completed`?
- **CV-D2.** A FastMCD support on a hyperplane ends `converged` with a log-determinant of minus infinity. Should it say so in another status?
- **CV-D3.** `graphicalLassoSelectionAlgorithm` counts a penalty whose fit failed with an identity precision. Should it end `failed`?
- **CV-D4.** `clipCorrelation`, `targetShrinkage`, `quadraticInverseShrinkage` and `poetCovariance` are closed forms with no tape. Is that right?

## 7. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/covariance/observables.test.ts packages/engine/src/lib/covariance/channels.test.ts
```
