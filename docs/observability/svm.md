# Observability audit: svm

Written 2026-12-16 on branch `agent-o20-gaps`: audit and fix in one pass over `packages/engine/src/lib/svm`, as in the rounds before. The definitions are in [README.md](README.md). Gaps are `SVM-F01` to `SVM-F05`, the open question is `SVM-D1`.
Searched first and reused: `estimatorCase`, `failureFixture`, `divergedIfNotFinite`, `toleranceStop`, `metricsOfQuantity` and `onlyWhen`. Nothing new was added to `lib/trace`.

## 1. Numbers

| what                    | count                                                                        |
| ----------------------- | ---------------------------------------------------------------------------- |
| entries tagged `@index` | 8 estimators (and 3 solver tables, which have no run of their own)           |
| cases                   | 15: the 8 estimators, and variants for probabilities, L-BFGS and owlqn       |
| indexed, not covered    | 0                                                                            |
| exemptions left         | none                                                                         |
| failure fixtures        | 7: 4 are refused or fail on a kernel that overflows, 3 are the linear models |

## 2. Judgement

The README gives a dual no quantity, because it is usually a bound on the objective. Under SMO the dual is what the method raises, so `solver/dual` is tagged `objective`, as `smoAlgorithm` in `optim` tags its own. Under a smooth solver the primal is what is lowered: it is recorded as `solver/objective` with the tag, and the dual has none.

## 3. Gaps, ranked, all fixed

- **SVM-F01.** A linear machine on features whose squared norm overflows ended `converged` (the classifier, after one sweep with zero weights) or `completed` (the regressor, after its sweep cap). Both dual coordinate descent solvers of `optim` end `diverged` and say why.
- **SVM-F02.** A smooth or orthant-wise solver that ended `diverged` or `failed` was reported `converged`, by the kernel machines and by the linear ones. The run takes the solver's status and reason, and a lost problem of a one-versus-one or one-versus-rest fit ends it there. A problem that stopped at the solver's own cap ends `completed`.
- **SVM-F03.** No run gave a reason for its end. SMO gives its violation against the tolerance.
- **SVM-F04.** No metric had a quantity, and the linear machines recorded no stop measure. They record `solver/violation` (dual coordinate descent) or `solver/gradNorm`.
- **SVM-F05.** The dual variables had no shape, and under a smooth solver the working pair and its change were declared and never written.

## 4. Behaviour changes

Fitted results on finite inputs are unchanged (compared case by case before and after, 15 of 15). New channels: `solver/objective` (kernel machines under a smooth solver), `solver/violation` and `solver/gradNorm` (linear machines). Under a smooth solver the schema no longer declares the working pair.

## 5. Not covered

- The cross-validation behind Platt's probabilities runs SMO ten times without a tracer: its step is on the tape, its inner solves are not.

## 6. Open, for the owner

- **SVM-D1.** Is the tag on the SMO dual right, or should an SVM under SMO record the primal as its objective? The primal costs nothing more (it is the dual plus the gap) but is not monotone under SMO.

## 7. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/svm/observables.test.ts
```
