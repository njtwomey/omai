# Observability audit: pgm

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/pgm`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `PG-F01` to `PG-F06`, bugs `PG-B1` and `PG-B2`, open questions are `PG-D1` to `PG-D5`.
Searched first and reused: the case builders, `divergedIfNotFinite`'s convention, `toleranceStop`, `withContract`, `TraceTarget` and the contracts the folder already had. One helper is new, `traceTarget` in `lib/trace` (the trace fields of an options object); the copy made for `timeseries` in the round before is gone.

## 1. Numbers

| what                    | count                                                                                                                                                               |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| entries tagged `@index` | 37 algorithms and 7 estimators                                                                                                                                      |
| cases                   | 90: the algorithms (some with more than one solver), exported algorithms with no tag, the two CRF estimators and 38 functions that run one of them in a single call |
| indexed, not covered    | 5: the structured oracles, which fit nothing                                                                                                                        |
| exemptions left         | none                                                                                                                                                                |
| failure fixtures        | 21                                                                                                                                                                  |

## 2. Judgements (skips)

- Message passing (belief propagation, the two forms of expectation propagation, Gaussian belief propagation, TRW) is a fixed-point iteration and descends no objective (`R3.objective`).
- MPLP and AD3 report a dual bound and the best assignment so far; README 2.8 gives neither a quantity. AD3 also stops on the ADMM residuals.
- The elimination orderings, variable elimination, the junction tree, Meek's rules and the graph searches are finite procedures.
- NOTEARS records the least-squares loss, only the smooth part of what it minimises, and stops on the acyclicity constraint.
- The samplers are of the kind `simulation`. The graph CRF estimator is plain: it has `fit` and no session.

## 3. Gaps, ranked, all fixed

- **PG-F01.** A run whose numbers were not finite did not end `diverged`: MPLP and the Gibbs sampler ran to their cap, ICM, the ratings and the four structured SVM solvers ended `converged`, and the sequence tagger ended `completed` with a NaN loss. The other iterative methods now check for NaN as well.
- **PG-F02.** The tape held `-1` or infinity where a value did not exist yet (`residual`, `change`, `logLikelihood`, `h`, `moves`, `changed`, the AD3 residuals). Those points are now left out.
- **PG-F03.** Eleven algorithms logged by a contract and declared no schema. Belief propagation did not declare its frames, the tagger declared `params` and wrote `params.<path>`, the structured SVM declared values some solvers never write, and FCI declared two numbers for a tensor that can be empty.
- **PG-F04.** Objectives, changes and gradient norms had no quantity. MPLP and the HMM family record the `change` their stop test reads.
- **PG-F05.** Ends at a tolerance, and the tagger's end at its epochs, gave no reason.
- **PG-F06.** One-call runs left no tape. They take `tracer`, `policy` and `parent`; `graphCrfEstimator` passes the tracer of `fit` on.

## 4. Bugs

- **PG-B1.** MPLP took minus infinity from minus infinity on a model with a deterministic factor. The dual was NaN for all 1000 passes and the assignment could be impossible. It now returns the best assignment with a finite bound.
- **PG-B2.** The structured SVM treated a hinge loss that was not a number as zero, so a feature of NaN ended `converged` with zero weights.

## 5. Behaviour changes

Fitted results on finite inputs are unchanged (compared case by case before and after), except MPLP on models with impossible states (PG-B1). The tapes lose the placeholder points of PG-F02, gain reasons and the `change` series, and runs on non-finite inputs stop with `diverged`.

## 6. Open, for the owner

- **PG-D1.** Is the Bethe free energy the objective of belief propagation, and the dual that of MPLP and AD3? As it stands their runs name none.
- **PG-D2.** NOTEARS ends `converged` when its penalty reaches `rhoMax` with `h` still above `hTol`. The reason now says so. Should the status be `completed`?
- **PG-D3.** The CRF and structured trainers record `mistakes` as `-1` before the first epoch and `-2` for batch solvers. Leaving those out changes the declared channel `solver/mistakes`.
- **PG-D4.** The samplers and the ratings end `converged` after a count (as SA-D1).
- **PG-D5.** AD3, the graph-cut moves, GES, DirectLiNGAM and NOTEARS throw on a number that is not finite when they are built; the others end `diverged` (as GA-D3).

## 7. Reproduce

```
nice -n 15 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/pgm/observables.test.ts
```
