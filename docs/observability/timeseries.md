# Observability audit: timeseries

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/timeseries`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `TS-F01` to `TS-F10`, open questions are `TS-D1` and `TS-D2`.
Searched first and reused: `solverCase`, `onlineCase`, `simulationCase`, `estimatorCase`, `pathCase`, `failureFixture`, `divergedIfNotFinite`, `withContract`, `channels`, `TraceTarget`, `slotAlgorithm` and the contracts the folder already had. The helper is unchanged. New and shared inside the folder: `targetOf` (`_series.ts`), `PROFILE_SCHEMA` (`_matrix-profile.ts`), `NO_LIKELIHOOD` (`_ml.ts`).

## 1. Numbers

| what                                                    | count                                                                                                                                                                                                            |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| entries tagged `@index algorithm` or `@index estimator` | 21                                                                                                                                                                                                               |
| cases                                                   | 48: the 21, six exported algorithms with no tag (MSTL, the shapelet scan and the ARIMA, ETS, GARCH and asymmetric fits), VECM a second time under L-BFGS, and 20 functions that run one of them in a single call |
| indexed, not covered                                    | 0                                                                                                                                                                                                                |
| exemptions left                                         | `R1.never-emitted` and `R1.schema` on `nonlinearFilter` and `particleFilter` (TS-F10)                                                                                                                            |
| failure fixtures                                        | 14                                                                                                                                                                                                               |

## 2. Judgements (skips)

- The matrix profiles and the innovations recursion are of the kind `simulation`; CUSUM, Page-Hinkley, the ETS and GARCH filters, STUMPI and FLOSS are `online`.
- The three estimators are `bayesian`. They read each observation once, so they have no stop value (`R3.stop`).
- The AR order scan, the cointegration rank tests, STL, MSTL and the shapelet scan are finite procedures (`R3.objective`, `R3.stop`).
- A value that is not a number is a missing value to the matrix profiles and the shapelet scan, so they have no failure fixture. ARIMA throws at the start on such a series, so it has none either.

## 3. Gaps, ranked

Fixed:
- **TS-F01.** A likelihood fit that found no finite likelihood did not say so: `etsFit` on a series with a missing value ended `converged` (`EtsFit.converged` true) at the penalty value, and GARCH and the asymmetric models ended `failed`. All four fits now end `diverged` with a reason, and record no log-likelihood at the penalty.
- **TS-F02.** A value that is not finite did not show in CUSUM, Page-Hinkley, the ETS and GARCH filters, STL, MSTL, the innovations recursion, the cointegration rank tests or the AR order scan: they ran to their end and said `converged`. They now end `diverged`.
- **TS-F03.** Ends gave no reason.
- **TS-F04.** The eight matrix-profile algorithms declared no schema and recorded no tensor. They now record `profile` (FLOSS records `cac`).
- **TS-F05.** The AR order scan and the cointegration rank tests logged by a contract and declared no schema.
- **TS-F06.** 13 one-call functions left no tape: `cusum`, `pageHinkley`, `innovations`, `selectArOrder`, `selectCointegrationRank`, `etsFit`, `garchFit`, `asymmetricFit`, `stl`, `mstl`, `vecmFit`, `fitLearnedShapelets`, `findShapelets`. They take `tracer`, `policy` and `parent`.
- **TS-F07.** No objective was tagged on the likelihood fits under the solver slot, VECM, the learned shapelets or the AR order scan.
- **TS-F08.** The first point of several series was a sentinel (a likelihood of 0, a variance or forecast of NaN, a gain of 0, a smallest distance of infinity). It is left out.
- **TS-F09.** The closed-form VECM on an ill-conditioned problem, with its gradient above the tolerance, repeated the same point to the cap of 500 steps. It now ends after one step.

Left:
- **TS-F10.** `nonlinearFilter` and `particleFilter` declare `filter/*` and `pf/*`, which a session never writes (it writes `solver/filter/*` and `solver/pf/*`), and the renamed tensors have the role `state` where the declaration says `output`. Typed observables collect them correctly. The fix is in the observable base (`lib/learn/bases`), which another change is working on. Since fixed: the iterative base gives a particular's path to the record the solver already writes, and the suite passes R1 with no exemption for both.

## 4. Behaviour changes

Fitted results are unchanged (compared case by case before and after). The ends and first points differ as TS-F01, TS-F02, TS-F08 and TS-F09 say. `findShapelets` now runs through `runAlgorithm`.

## 5. Open, for the owner

- **TS-D1.** ARIMA, the cointegration tests and VECM throw on a value that is not finite; the filters, STL and the ETS and GARCH fits accept it and end `diverged`. Should they all throw, by the failure convention (F5)?
- **TS-D2.** The EGARCH fit of the case series ends `failed` (precision loss): BFGS on a central-difference gradient does not reach `gradTol`. A looser default, or an analytic gradient?

Not verified: the site pages that read these paths (no path a page is known to read was renamed), and a failing run of `fitLearnedShapelets` beyond the algorithm's own fixture.

## 6. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/timeseries/observables.test.ts
```
