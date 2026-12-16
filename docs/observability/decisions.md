# Open decisions

Choices the gap rounds left to the owner, each with a recommendation. Nothing here is applied. Noted 2026-12-16.

Most come down to two rules: a run that ends on a count says `completed` and one that passes a test says `converged`;
bad input throws and a run that goes bad ends `diverged`.

| #   | Question                                                                                                                                                           | Recommendation                                             |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------- |
| 1   | Should linear runs that end on a fixed count say `completed`, not `converged`?                                                                                     | yes                                                        |
| 2   | Should a huge but finite loss count as `diverged`?                                                                                                                 | no, any threshold is arbitrary                             |
| 3   | Should closed-form fits get a step-by-step session?                                                                                                                | no, they already leave a record                            |
| 4   | Should all linear regressors offer residuals, leverage, degrees of freedom and rank?                                                                               | yes, off by default                                        |
| 5   | Should every minimiser record its gradient and Hessian evaluation counts?                                                                                          | yes                                                        |
| 6   | Should the end of a run carry the last value of each logged number?                                                                                                | yes                                                        |
| 7   | Should a board that stops changing, or a species that dies out, end the run?                                                                                       | no                                                         |
| 8   | Add `residual` and `invariant` quantities, and one name for progress?                                                                                              | yes                                                        |
| 9   | Does the meta-learning validation loss count as the objective?                                                                                                     | no, Reptile does not minimise it                           |
| 10  | Where one value has two names (`grad_norm`, `gradNorm`), keep only the second?                                                                                     | yes                                                        |
| 11  | Rejection sampling, annealed importance sampling, SMC, `rolloutPlanner` and `sampledShapley` say `converged` after a count, best-arm says `completed` after a test | a count ends `completed`, a test ends `converged`          |
| 12  | NashConv, exploitability, primal-dual and the cross-entropy planner have no quantity                                                                               | add a `gap` quantity                                       |
| 13  | Should non-finite input always throw? ARIMA and VECM do; the filters, STL, ETS, GARCH and `normalFormGame` accept it                                               | throw, unless the method documents it as a missing value   |
| 14  | Should nested sampling with zero likelihood everywhere end `failed`, not run to a million removals?                                                                | yes                                                        |
| 15  | Should a step-size search that hits the floating-point limit end `failed`, not `converged`?                                                                        | yes                                                        |
| 16  | The warm-ups record the step size under two names                                                                                                                  | keep one                                                   |
| 17  | `policyIteration` and `rolloutPlanner` have an option `policy` that hides the trace policy                                                                         | rename theirs (breaking)                                   |
| 18  | TD3+BC reports the critics' gradient norm only                                                                                                                     | enough                                                     |
| 19  | Should self-play also end on its own statistics, not only its returns?                                                                                             | yes, when they are not finite                              |
| 20  | EGARCH ends `failed` on a healthy series of 60 points                                                                                                              | give it an exact gradient, do not loosen the tolerance     |
| 21  | Do the Bethe free energy (belief propagation) and the dual (MPLP, AD3) count as the objective?                                                                     | yes                                                        |
| 22  | NOTEARS ends `converged` at its penalty cap with the constraint unmet                                                                                              | end `completed`, with a reason naming the unmet constraint |
| 23  | Should the `-1` and `-2` placeholders in `solver/mistakes` go? It changes a declared channel                                                                       | yes                                                        |
| 24  | Samplers and ratings in `pgm` end `converged` after a fixed count                                                                                                  | end `completed`, as in 11                                  |
| 25  | Some `pgm` methods throw on non-finite input, others end `diverged`                                                                                                | throw on bad input, `diverged` when a run goes bad         |
| 26  | An epidemic that reaches its horizon ends `converged`                                                                                                              | end `completed`                                            |
| 27  | Is the current split in `graph` between `completed` and `converged` right?                                                                                         | apply the rule in 11                                       |
| 28  | `vf2` is a generator and takes no tracer                                                                                                                           | leave it                                                   |
| 29  | Should a NaN score rank worst so a search carries on, instead of ending `diverged`?                                                                                | no, keep `diverged`                                        |
| 30  | A NaN heuristic goes unnoticed                                                                                                                                     | reject it                                                  |
| 31  | Should the search result types gain a `diverged` status?                                                                                                           | yes                                                        |
| 32  | The step beam records its score and candidate count twice                                                                                                          | keep one                                                   |
| 33  | Reaching a target ends the genetic algorithm `converged` and NEAT `completed`                                                                                      | `converged`, a test was met                                |
| 34  | DPP samplers end `converged` after a fixed count                                                                                                                   | end `completed`                                            |
| 35  | A NaN thinning intensity throws, a NaN path ends `diverged`                                                                                                        | keep both, as in 25                                        |

## Bugs found on the way, not fixed

- `trimap` never returns when `n - nInliers - 1 < nOutliers`.
- The four bagging estimators, `kernelRidge` and `covarianceSelectionEstimator` throw on `fit(data, { logs: 'all' })`.
- Node 24.22.1 returned wrong numbers from the reference loop of `bivariate-group.test.ts` when a 64-cell run was
  followed by a 24-cell one in the same process; with `--no-maglev` the numbers were right.
