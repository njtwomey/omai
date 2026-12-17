# Observability audit: numerics

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/numerics`. The definitions are in [README.md](README.md). Gaps are `NU-F01` to `NU-F07`.
Searched first and reused: the case builders, `failureFixture`, `pathCase`, `divergedIfNotFinite`, `toleranceStop`, `withContract` and the contracts the folder already declared. The picker of tracer, policy and parent exists three times elsewhere, each private to its domain; `numerics/_trace.ts` is the one for this domain.

## 1. Numbers

| what                              | count                                                             |
| --------------------------------- | ----------------------------------------------------------------- |
| what                              | count                                                             |
| entries tagged `@index algorithm` | 34                                                                |
| cases                             | 77: 42 runs of an algorithm and 35 one-call forms                 |
| indexed, not covered              | 0                                                                 |
| exemptions left                   | 11, all `R3.stop` on methods that stop on a residual (question 8) |
| failure fixtures                  | 40                                                                |

## 2. Judgements

- A root finder, a system solver, a fixed point, a Riccati doubling and a linear solver solve an equation: they report no objective (skipped, with the reason).
- A residual norm has no quantity (question 8). The exception is a least-squares iteration, where the residual norm is the value being minimised and is tagged `objective`.
- A quadrature is judged only when it ends: splitting an interval can move the nodes off a singular point.
- A sweep count (ALS, SGD, implicit ALS, the regularising iterations) is not a stopping test; those runs end `completed`.
- `romberg`, `tanhSinh`, `adaptiveSimpson`, `derivative`, `sqrtm`, `kmeansCodebook`, `productQuantiser`, `homotopy` and `arcLengthContinuation` have no `Algorithm` form and left no tape. Fixed later: they take `tracer`, `policy` and `parent` and record their series
  through `traceGrid`, with how the run ended (`adaptiveSimpson` is one step; its recursion has no iterations).

## 3. Gaps, ranked, all fixed

- **NU-F01.** LSQR divided zero by zero once its bidiagonalisation ended exactly, so `regularise(lsqrAlgorithm(identity, b), 4)` returned `NaN`, as did `b = 0`. It now ends `converged` with the solution.
- **NU-F02.** A matrix, function or point that is not a number ran to the end and said `converged` or `completed`: the root finders, eigenvalue iterations, matrix completion, the regularising iterations, Jacobi SVD (a column that is not a number passed as orthogonal), Lanczos, Arnoldi, `eigsh`, HNSW, NN-descent and `quad`. They end `diverged` and say why.
- **NU-F03.** 24 one-call functions dropped the tracer, so they left no tape. They take `tracer`, `policy` and `parent`.
- **NU-F04.** The root finders, systems, fixed point, Riccati, eigenvalue iterations, Remez, chebfun, quadrature, smoothing spline, Krylov eigensolvers and HNSW declared no schema. They declare one, and a path that a run never logs (a bracket for an open method, a restart for Arnoldi, `error` without a true solution, `recall` without the true neighbours) is not declared.
- **NU-F05.** Tensors had no shape. The interval table of `quad` and the Riccati `H` were declared as matrices and logged flat; they are declared flat.
- **NU-F06.** Quantities: `objective` on matrix completion, the least-squares iterations, Remez and the spline; `change` on the root step, the system move (`system/change`, new), the fixed-point change, the eigenvalue change (`eig/change`, new), the Riccati change, soft-impute and NN-descent.
- **NU-F07.** A run that did not converge said nothing. Each says why.

## 4. Behaviour changes

- Results on finite inputs are unchanged (77 cases compared with the previous commit), except LSQR after an exact finish (NU-F01).
- A run that is not finite ends `diverged`. NN-descent on such points stops at its start. `eigsh` reports it with a `convergence` error.
- LSQR stops at an exact finish, so it may take fewer steps than asked.
- Single and multiple shooting run `fsolve` and now have a stop measure: their two exemptions in `dynamics` are removed.

## 5. Open, for the owner

- **NU-D1.** A BiCGSTAB breakdown ends `diverged`, because it is marked by setting the residual to `NaN`. `failed` would describe it better. Not applied.
- **NU-D2.** The interval table of `quad` and the Riccati `H` would read better logged as matrices. That changes what is on the tape. Not applied.

## 6. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/numerics/observables.test.ts --maxWorkers=1
```
