# Observability audit: kernel-methods

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/kernel-methods`, as in the rounds before. The definitions are in [README.md](README.md). Gaps are `KM-F01` to `KM-F06`, the open question is `KM-D1`.
Searched first and reused: the case builders, `failureFixture`, `divergedIfNotFinite`, `traceTarget`, `traceFit`, `withContract`, `solverContract` and `gradientContract`. Nothing new was added to `lib/trace`.

## 1. Numbers

| what                    | count                                                                                           |
| ----------------------- | ----------------------------------------------------------------------------------------------- |
| entries tagged `@index` | 2 algorithms and 14 estimators                                                                  |
| cases                   | 31: 10 runs of exported algorithms, 18 estimators (some with two solvers), 3 one-call functions |
| indexed, not covered    | 0                                                                                               |
| exemptions left         | none                                                                                            |
| failure fixtures        | 11                                                                                              |

## 2. Judgements (skips)

- Kernel partial least squares finds one component per step: it has no objective of its own and no stop test (`R3`).
- The closed forms (kernel ridge, and the slot models with their default direct solve) take one step: no stop test (`R3.stop`).
- The import vector machine stops on the relative gain of the next row, which is not a first-order measure (`R3.stop`).

## 3. Gaps, ranked, all fixed

- **KM-F01.** A run whose numbers had left the finite range ended `converged`: KLMS, the kernel perceptron and passive-aggressive learners, KRLS, NORMA and kernel PLS. They end `diverged`. A self-kernel that overflows made the passive-aggressive step zero, so the run said nothing was wrong; the margin of such a row is now recorded as not a number.
- **KM-F02.** A session of `kernelRidge` with every path subscribed threw at step 0: the kind's probe read a model before its one solve. The first state is now the model `f = 0`.
- **KM-F03.** `tuneKernelRidge`, `fitMultipleKernel` and `steinGoodnessOfFit` left no tape. They take `tracer`, `policy` and `parent`.
- **KM-F04.** `mklAlgorithm` logged by a contract and declared no schema.
- **KM-F05.** Kernel ridge recorded no objective; the models on the solver slot and the import vector machine recorded one with no quantity, and their largest-gradient-entry series had none. All are tagged, and kernel ridge records `solver/objective`.
- **KM-F06.** Ends on a count gave no reason, and the coefficient tensors of the online learners had no shape.

## 4. Behaviour changes

Fitted results on finite inputs are unchanged (compared case by case before and after, 31 of 31). On numbers that are not finite the online learners stop at the step that lost them, so the fitted model is the one of that step. `kernelRidge` has one more channel, `solver/objective`.

## 5. Left

- `alignmentWeights` and `easyMkl` are loops inside a function, not algorithms: through `fitMultipleKernel` their tape is one run with an end and no steps.
- `kernelQuantileRegression` is one linear program. Fixed later: it and `quantileRegression` take `tracer`, `policy` and `parent` and pass them to the solver.
- The inner NIPALS iteration of kernel PLS records how many passes it took, not whether it settled.

## 6. Open, for the owner

- **KM-D1.** The online learners, kernel PLS and the wild bootstrap end `converged` after a fixed count (as SA-D1). Should they end `completed`?

## 7. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/kernel-methods/observables.test.ts
```

## The kernels folder

Looked at later (2026-12-17). `lib/kernels` has no algorithm of its own. Two of its one-call functions run one and took
no tracer: the Weisfeiler-Lehman subtree features and kernel (now one run for each graph, with its own id) and
`nystroem` with k-means landmarks (now the run of the clustering). The case table is
`testing/observables-kernels-cases.ts`. Nothing else in the folder iterates: the kernels, their state-space forms, the
structured-interpolation operator and the leverage scores are direct computations.
