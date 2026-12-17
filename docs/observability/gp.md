# Observability audit: gp

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/gp`, as in the rounds before. The definitions are in [README.md](README.md). Gaps are `GP-F01` to `GP-F06`, the open question is `GP-D1`.
Searched first and reused: `bayesianCase`, `estimatorCase`, `failureFixture`, `divergedIfNotFinite`, `toleranceStop`, `withContract`, `defineContract` and the `onlyWhen` entries already in the channel tables. Nothing new was added to `lib/trace`.

## 1. Numbers

| what                    | count                                                      |
| ----------------------- | ---------------------------------------------------------- |
| entries tagged `@index` | 3 algorithms and 5 estimators                              |
| cases                   | 11: 4 runs of algorithms, 7 estimators (two of them twice) |
| indexed, not covered    | 0                                                          |
| exemptions left         | none                                                       |
| failure fixtures        | 4                                                          |

## 2. Judgements

- Every method here is kind `bayesian`: the log marginal likelihood, or the bound on it, is tagged `evidence`.
- Gaussian-process regression with its hyperparameters held optimises nothing (`R3`).

## 3. Gaps, ranked, all fixed

- **GP-F01.** The hyperparameter searches of `gpRegression`, `gpClassifier` and `sparseGp` reported `converged` however their solver had stopped: on a line search that broke down, at the iteration cap, and on a likelihood that was nowhere finite. They report the status and the words of the solver run that gave the best point, and `diverged` when no point had a finite value. The classifier also reports `completed` when its Laplace or EP iteration stops at its cap.
- **GP-F02.** Runs on lost numbers: `svgpAlgorithm` with a bound that was not a number ran to its step cap and ended `completed`; the relevance vector machine on targets whose variance overflows ended `converged`. Both end `diverged`, as do the Laplace and EP iterations.
- **GP-F03.** `svgpAlgorithm` run on its own logged six paths it did not declare. Its schema declares them.
- **GP-F04.** `change` was declared and never written by the Laplace iteration and the relevance vector machine, and EP wrote zero at the end of every sweep, the one step where its stop test reads it. All three record the value the test read.
- **GP-F05.** No metric had a quantity, the gradient norms had no direction, and no end had a reason but the runner's.
- **GP-F06.** Tensors had no shape, and `svgp` declared a length scale and a noise variance for models that have none.

## 4. Behaviour changes

Fitted results on finite inputs are unchanged (compared case by case before and after, 11 of 11; the two state records differ only in the new or corrected `change` field). A run that used to end `converged` can now end `failed`, `completed` or `diverged`: on noise-free data with a very small `alpha`, `gpRegression` ends `failed` with `abnormal termination in line search`, where scikit-learn would warn. `relevanceVectorMachine` has one more channel, `solver/change`.

## 5. Left

- The mode search inside `laplaceMarginal` and `epMarginal` now takes `tracer`, `policy` and `parent` (fixed later). The classifier's hyperparameter search, which runs one at every step, does not pass them on.
- `gpRegression` with its hyperparameters held writes no log marginal likelihood on the tape (the channel says so); it is in the fitted parameters.

## 6. Open, for the owner

- **GP-D1.** Is `failed` right for a hyperparameter search whose line search broke down close to an optimum? The alternative is `stopped` with the same reason.

## 7. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/gp/observables.test.ts
```
