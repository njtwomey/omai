# Open decisions

Choices the gap rounds left to the owner, each with a recommendation. Nothing here is applied. Noted 2026-12-16.

| #   | Question                                                                                                                                                           | Recommendation                                           |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------- |
| 1   | Should linear runs that end on a fixed count say `completed`, not `converged`?                                                                                     | yes                                                      |
| 2   | Should a huge but finite loss count as `diverged`?                                                                                                                 | no, any threshold is arbitrary                           |
| 3   | Should closed-form fits get a step-by-step session?                                                                                                                | no, they already leave a record                          |
| 4   | Should all linear regressors offer residuals, leverage, degrees of freedom and rank?                                                                               | yes, off by default                                      |
| 5   | Should every minimiser record its gradient and Hessian evaluation counts?                                                                                          | yes                                                      |
| 6   | Should the end of a run carry the last value of each logged number?                                                                                                | yes                                                      |
| 7   | Should a board that stops changing, or a species that dies out, end the run?                                                                                       | no                                                       |
| 8   | Add `residual` and `invariant` quantities, and one name for progress?                                                                                              | yes                                                      |
| 9   | Does the meta-learning validation loss count as the objective?                                                                                                     | no, Reptile does not minimise it                         |
| 10  | Where one value has two names (`grad_norm`, `gradNorm`), keep only the second?                                                                                     | yes                                                      |
| 11  | Rejection sampling, annealed importance sampling, SMC, `rolloutPlanner` and `sampledShapley` say `converged` after a count, best-arm says `completed` after a test | a count ends `completed`, a test ends `converged`        |
| 12  | NashConv, exploitability, primal-dual and the cross-entropy planner have no quantity                                                                               | add a `gap` quantity                                     |
| 13  | Should non-finite input always throw? ARIMA and VECM do; the filters, STL, ETS, GARCH and `normalFormGame` accept it                                               | throw, unless the method documents it as a missing value |
| 14  | Should nested sampling with zero likelihood everywhere end `failed`, not run to a million removals?                                                                | yes                                                      |
| 15  | Should a step-size search that hits the floating-point limit end `failed`, not `converged`?                                                                        | yes                                                      |
| 16  | The warm-ups record the step size under two names                                                                                                                  | keep one                                                 |
| 17  | `policyIteration` and `rolloutPlanner` have an option `policy` that hides the trace policy                                                                         | rename theirs (breaking)                                 |
| 18  | TD3+BC reports the critics' gradient norm only                                                                                                                     | enough                                                   |
| 19  | Should self-play also end on its own statistics, not only its returns?                                                                                             | yes, when they are not finite                            |
| 20  | EGARCH ends `failed` on a healthy series of 60 points                                                                                                              | give it an exact gradient, do not loosen the tolerance   |

## Bugs found on the way, not fixed

- `trimap` never returns when `n - nInliers - 1 < nOutliers`.
- The four bagging estimators, `kernelRidge` and `covarianceSelectionEstimator` throw on `fit(data, { logs: 'all' })`.
- Node 24.22.1 returned wrong numbers from the reference loop of `bivariate-group.test.ts` when a 64-cell run was
  followed by a 24-cell one in the same process; with `--no-maglev` the numbers were right.
