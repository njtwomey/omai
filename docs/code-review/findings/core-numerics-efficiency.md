# Core review: numerics, efficiency

Where `packages/engine/src/lib/numerics` spends time or memory it does not need to, and where its design makes the code built
on it slower than it should be, with the correctness defects met on the way. Read-only: no source changed. It follows
`docs/perf/small-tensor-overhead.md` and `docs/perf/core-efficiency-audit.md` (2026-11-28) and does not repeat them; the
earlier correctness reviews (`docs/numerics-review.md`, `docs/code-review/findings/numerics.md`) are cited where one of
their open items still costs time.

## How it was measured

Node 24.22 on macOS (Apple silicon), the engine source run directly (`node --conditions=source
--experimental-transform-types`), source at fc06f39bb. Each figure is the median of 5 ms batches after a warm-up of a quarter
of the budget (0.25 to 1.5 s per workload); profiles with `node --cpu-prof` at 100 to 250 us, counting only the samples under
the workload's own call. The machine was shared (load average 12 to 17), so single figures carry 20 to 30% noise; every
before-and-after pair was measured back to back in one process. Prototypes of fixes were written in the scratchpad against
the library's own kernels and checked against the library with `Object.is` on every element (or the largest relative
difference where the fix is expected to move the last bits). Sizes were kept small: no process above about 250 MB resident.
Profiles under `--experimental-transform-types` report shifted line numbers; the lines below are read from the source.

## 1. Summary

The kernels are sound and mostly at the speed a scalar JavaScript loop allows: `?? 0` on typed-array reads costs nothing
(a 200 x 200 product: 9.94 ms with and without it), the special functions run at the speed of their kernels through the
tensor wrapper, and the large items of the earlier reviews are fixed (`matmul(A, v)` now matches `dgemv` at n >= 100,
`solveTridiagonal` is 19 us at n = 200, `diagonal` is O(n), general `eig` is O(n^3)). What costs time is the layer around
the kernels and the shape of the derivative rules:
1. **Every linear-algebra primitive copies its operands, one to three times, through `Float64Array.from` on a subarray**
   (about 10 ns an element, five times `slice`), and the kernels copy again inside. A Cholesky solve with a given factor is
   2 to 3 times slower than it needs to be at every size (n = 4: 4.3 us against 1.5; n = 100: 54 us against 21); the copy is
   34% of `choSolve` at n = 100, 24% of a 3 x 3 Gaussian log-density and 12% of a Kalman filter.
2. **Derivative rules compute what nobody asked for.** The linear-algebra and special-function rules ignore `needs`, so the
   gradient of `x^T A^-1 x` in `x` with a constant `A` builds the full cotangent of `A` (5 to 8 times slower than needed), and
   the gradient of `betainc(a, b, x)` in `x` evaluates the shape derivatives in `a` and `b` (36 ms against about 13 for 10,000
   values). And they re-factorise: `solve`'s rules run a second LU, `slogdet`'s an LU inverse, and the SPD route goes through
   the general Cholesky rule, so the gradient of a Gaussian log-density in its covariance costs 11 times the density
   (`solve(..., { assume: 'spd' })` has a gradient 4 times slower than plain LU, a trap for the migration the numerics review
   recommended). A prototype that keeps the factor and inverts by `potri` is 3 times faster.
3. **Interpolation builds dense `[queries, knots]` weight matrices**: `interp` of 1,000 points on 1,000 knots takes 10.4 ms
   (a binary-search loop takes 16 us) and its temporaries grow as m n (80 MB for 2,000 x 1,000; a quantile transform of
   100,000 rows on 1,000 quantiles would ask for several GB). `interp1d` with a spline kind and `bspline(...).evaluate` are
   O(m n^2) and O(m n). The same construction makes `interp` return NaN everywhere when one data value is infinite or NaN.
4. **One matrix against a batch of right-hand sides is factored once per batch member**, in a direct call and under `vmap`:
   400 vectors against one 50 x 50 matrix cost 34 ms (43 ms under `vmap`) against 2.2 ms as one solve with 400 columns.
5. **A correctness defect in the solve family**: `solve`, `choSolve` and `solveTriangular` never check that the right-hand
   side has n rows. A `[3, 2]` right-hand side against a 2 x 2 matrix silently uses two rows; `[1, 2]` reads past its end as
   zeros; a batch of vectors given as `[B, n]` is read as one B x n matrix and broadcast to `[B, B, n]`.

Smaller but clear: values-only spectral routines are missing (`eigvalsh` 3 times faster bit for bit), Gauss rules are rebuilt
by a dense eigensolve on every call (`normalExpectation` is 93% rule construction), `rfft` does a full complex transform, the
Sylvester and Lyapunov solvers are O(n^6), and `norm` copies its input to a JavaScript array.

## 2. Findings

Ranked by the gain on realistic callers times the ease of the fix. IDs are `NE-` (numerics, efficiency) and `NC-`
(numerics, correctness). "Last bits" means results can change in the last digits, at the tolerances of the fixtures.

| #   | ID    | Finding                                                                                                               | Where                                                                                                                                                             | Measured                                                                                                   | Fix effort      | Risk                                         |
| --- | ----- | --------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | --------------- | -------------------------------------------- |
| 1   | NE-1  | Linear-algebra primitives copy operands through `Float64Array.from`; kernels copy again; `assemble` copies the result | `linalg/_matrix.ts:69-75`, `linalg/_kernels.ts:36,68,116`, `linalg/triangular.ts:38-46`, `linalg/lu.ts:58-66`                                                     | `choSolve` 2 to 3x at n = 2 to 100; `solve` 1.3 to 1.9x at n <= 20                                         | small           | none (bit-identical)                         |
| 2   | NC-1  | The solve family does not check the right-hand side's row count                                                       | `linalg/lu.ts:124-150`, `linalg/cholesky.ts:139-145`, `linalg/triangular.ts:116-128`, `linalg/_matrix.ts:126-139`                                                 | silent wrong answers; `[B, n]` broadcast to `[B, B, n]` (14x slower, O(B^2) memory)                        | small           | behaviour: throws where it returned garbage  |
| 3   | NE-2  | Linear-algebra and special-function vjps ignore `needs`                                                               | `linalg/triangular.ts:59-64`, `linalg/lu.ts:77-81`, `special/_elementwise.ts:83-88`                                                                               | gradient in b with constant L 5 to 8x; `betainc` gradient in x 2.8x; MVN gradient in x 3 to 5x the density | small           | none (bit-identical)                         |
| 4   | NE-3  | Interpolation through dense `[m, n]` weight matrices                                                                  | `interpolate/grid.ts:71-123,138-186,216-245`, `interpolate/splines.ts:348-396`                                                                                    | `interp` 1,000 x 1,000: 10.4 ms against 16 us; O(m n) memory; NaN poisoning (NC-2)                         | medium          | signed zeros (linear); last bits (B-splines) |
| 5   | NE-4  | A shared matrix with a batched right-hand side is factored per batch member (direct and `vmap`)                       | `linalg/_matrix.ts:126-134`, the `batch` rules (`batchLeading`) of `solve` and `solveTriangular`                                                                  | 400 x [50, 50]: `solve` 34 ms against 2.2; `vmap` 43 ms against 4.5                                        | small to medium | none (same operations per column)            |
| 6   | NE-5  | Derivative rules re-factorise, and the SPD route goes through the general Cholesky rule                               | `linalg/lu.ts:68-81,127`, `linalg/basics.ts:97-104,162-170`, `linalg/cholesky.ts:78-90`                                                                           | MVN gradient in the covariance 11x the density (5.9 ms at n = 100); prototype 3x faster                    | medium          | last bits; new derivative rules              |
| 7   | NE-6  | No SPD inverse: `inv` of a covariance runs LU on the identity; callers form `L L^T` to invert it                      | `linalg/lu.ts:163-167`; callers `gp/likelihood.ts:99`, `dists/multivariate/normal.ts:75,144`, `dists/exponential-family.ts:420,445`, `dists/conjugacy.ts:208-239` | n = 100: LU inverse 2.40 ms, from L by two solves 1.92 ms, `potri` 0.49 ms                                 | small           | last bits                                    |
| 8   | NE-7  | Gauss rules are rebuilt on every call, Hermite, Laguerre and Jacobi by a dense eigensolve with vectors                | `quadrature/gauss.ts:33-46,161,186,304,329`                                                                                                                       | `gaussHermite(32)` 217 us a call; `normalExpectation` 71 us, 66 of it the rule                             | small           | none                                         |
| 9   | NE-8  | No values-only spectral routes: `eigvalsh`, `eigvals`, `svdvals` compute vectors                                      | `linalg/eigh.ts:181`, `linalg/eig.ts:94`, `linalg/_schur.ts:96-140`, `linalg/svd.ts:209`                                                                          | `eigvalsh` n = 100: 2.35 ms against 0.80 values-only (bit-identical)                                       | medium          | none for `eigvalsh`; last bits for `svdvals` |
| 10  | NE-9  | `rfft` and `irfft` run the full complex transform; Bluestein plans are rebuilt per call; no mixed radix               | `fourier/fft.ts:44-56,168-176,193-211`, `fourier/_kernel.ts:79-101,152-184`                                                                                       | `rfft` 64 x 4096: 12.2 ms, a half-length complex transform 4.2 ms; 1,000 points 10x 1,024                  | medium          | last bits                                    |
| 11  | NE-10 | Sylvester and Lyapunov equations solved through the Kronecker system: O(n^6) time, O(n^4) memory                      | `linalg/equations.ts:65-71,86-110`                                                                                                                                | n = 10: 0.63 ms, 20: 33 ms, 30: 354 ms (50: about 8 s)                                                     | medium to large | last bits                                    |
| 12  | NE-11 | `cholesky` makes four passes over its input before factoring (finite, symmetry, scale, symmetrised copy)              | `linalg/cholesky.ts:63-77`, `linalg/_kernels.ts:25-36`, `linalg/_matrix.ts:149-186`                                                                               | estimated 10 to 15% of a factorisation at n >= 50, more below                                              | small           | none                                         |
| 13  | NE-12 | `norm` copies the vector to a JavaScript array for its scale test and runs six operations                             | `linalg/basics.ts:309-325`                                                                                                                                        | 10,000 entries: 88.7 us; `sqrt(sum(square(x)))` 35.6; `dnrm2` 14.3                                         | small           | none                                         |
| 14  | NE-13 | Krylov solvers send every product through tensors and back, allocate per step and grow the history by spread          | `sparse/iterative.ts:35-37,155,261,272`, `sparse/eigen.ts:34-37,571`                                                                                              | CG at n = 2,000: 88 us an iteration for a 15 us product                                                    | small           | none                                         |
| 15  | NE-14 | Scalar root finders cost about 3 us of driver overhead a call                                                         | `roots/scalar.ts:58-60`                                                                                                                                           | `brentq` with 8 evaluations 3.07 us; a plain Brent loop 0.14 us                                            | none advised    | none                                         |

All paths are under `packages/engine/src/lib/numerics/` unless they name another domain.

### NE-1. Linear-algebra primitives copy their operands, and the kernels copy again

- **Where.** `matrices` (`linalg/_matrix.ts:69-75`) copies every matrix of a tensor with
  `Float64Array.from(x.data.subarray(...))` inside `Array.from({ length })`. `Float64Array.from` on a subarray walks the
  iterator: 102 us for 10,000 elements against 19 us for `slice()` and 16 us for `new Float64Array(sub)`; 112 ns against 57 for
  four. The triangular primitive copies both operands this way (`triangular.ts:43-44`) although its kernel only reads the
  matrix and copies the right-hand side itself (`_kernels.ts:68`); `solve` copies A and B (`lu.ts:63-64`) and then `luKernel`
  copies A again (`_kernels.ts:116`), the permuted right-hand side is a third copy and each triangular pass a fourth and fifth;
  `slogdet`, `det` (`basics.ts:69-96,142-158`), `eigh` (`eigh.ts:75-80`), `qr` and `svd` copy through `matrices` where the
  kernel copies or only reads; `assemble` (`_matrix.ts:89-103`) copies every result into a fresh array even when there is
  one float64 matrix (only `cholesky` wraps its kernel output directly).
- **Evidence.** Profiles: `matrices` and its copy are 34.5% of `choSolve` at n = 100, 23.8% of the composition
  `cholesky` + `choSolve` + `choleskyLogdet` at n = 3, and 11.7% of `kalmanFilter` (T = 400, state 4, observation 2; 47 us a
  step, about 40% of it in linear algebra). A prototype of the triangular and solve primitives that reads float64 operands as
  views and wraps a single result directly, bit-identical on every element:

  | n   | `choSolve(L, b)` now | views   | `solve(A, b)` now | views   |
  | --- | -------------------- | ------- | ----------------- | ------- |
  | 2   | 2.91 us              | 1.49 us | 2.03 us           | 1.09 us |
  | 4   | 4.31 us              | 1.52 us | 3.43 us           | 1.93 us |
  | 20  | 8.03 us              | 2.90 us | 11.8 us           | 9.19 us |
  | 100 | 53.6 us              | 20.5 us | 501 us            | 484 us  |

- **Who pays.** Every call of a factorisation or solve: Kalman filters and smoothers, Gaussian densities and conditionals,
  GPs, Newton and IRLS steps, EP's Gaussian updates, the Laplace and Gaussian probprog engines, kernel methods (97 files call
  `solve`, 53 `cholesky`, 21 `choSolve`, 20 `solveTriangular`).
- **Fix.** `matrixViews` for every read-only kernel input of float64 data (the triangular matrix, the LU, `slogdet`, `det`,
  `eigh`, `svd` and `qr` inputs, whose kernels copy what they write); where a copy is needed, `slice` (float64) or
  `new Float64Array(sub)` (other dtypes); `triangularKernel` writes into the array it is given when the caller owns it;
  `assemble` wraps a single float64 part. The finite scans the boundary needs (`assertFinite`) stay.
- **Gain.** 2 to 3x on `choSolve` and `solveTriangular` at every size; 1.3 to 1.9x on `solve` below n = 20; about 10% on a
  Kalman filter; less copying in every batched call (batched `choSolve` of 1,000 2 x 2 systems: 0.75 ms against 0.27 ms of
  kernels).
- **Risk.** None to results (the prototype is bit-identical). A kernel that starts writing into its input would corrupt the
  caller's tensor: each kernel given a view must be read-only, stated in its comment.
- **Effort.** Small. `_kernels.ts` is being edited by the column-walk agent: the two copies inside the kernels
  (`_kernels.ts:68,116`) wait for that merge.

### NC-1. The solve family does not check the right-hand side's row count

- **Where.** `solve` (`lu.ts:124-150`), `choSolve` (`cholesky.ts:139-145`), `solveTriangular` (`triangular.ts:116-128`):
  `asColumns` and `broadcastBatch` (`_matrix.ts:126-139`) never compare `b.shape[-2]` with n, and neither the primitives nor the
  kernels do (the kernels read past the end with `?? 0`). `abstractEval` gives the shape of `b` while `impl` assembles
  `[n, k]`, so the traced and concrete shapes disagree.
- **Evidence.**

  | Call                                                  | Returns                                                                | numpy |
  | ----------------------------------------------------- | ---------------------------------------------------------------------- | ----- |
  | `solve([[2, .5], [.5, 2]], [[1, 2], [3, 4], [5, 6]])` | a 2 x 2 from the first two rows                                        | error |
  | `solve(A 2 x 2, [[1, 2]])`                            | 2 x 2, the missing row read as zeros: `[[0.53, 1.07], [-0.13, -0.27]]` | error |
  | `solve(A 2 x 2, [1, 2, 3])`                           | two values, the third ignored                                          | error |
  | `solve(A [3, 2, 2], b [3, 2])` (a batch of vectors)   | `[3, 2, 2]`: b read as one 3 x 2 matrix, broadcast to every member     | error |

  The last form is also slow: 1,000 2 x 2 systems with `b` as `[1000, 2]` take 13.1 ms (`solve`) and 10.9 ms (`choSolve`),
  because `b` is broadcast to `[1000, 1000, 2]`; with the correct `[1000, 2, 1]` they take 0.9 and 0.75 ms.
- **Who pays.** Any caller that passes a batch of vectors as `[B, n]` (the numpy-1 habit) or a mis-shaped right-hand side
  gets numbers that look valid.
- **Fix.** Check `b.shape[-2] === n` (`b.length === n` for a vector) in the three wrappers and in the primitives'
  `abstractEval`; throw `shape` naming both shapes.
- **Gain.** Correctness; removes the O(B^2) broadcast.
- **Risk.** Behaviour: calls that returned garbage now throw. Grep the library for `solve(`, `choSolve(` and
  `solveTriangular(` with a 2-D right-hand side before merging.
- **Effort.** Small.

### NE-2. Derivative rules ignore `needs`

- **Where.** Reverse mode passes each rule `needs` (`autodiff/reverse.ts:154`); only `matmul` and the binary elementwise
  factory read it. The triangular rule (`linalg/triangular.ts:59-64`) always forms `-tril(gb x^T)` with a transpose; `solve`
  (`linalg/lu.ts:77-81`) always forms `-gb x^T`; the special-function primitive (`special/_elementwise.ts:83-88`) evaluates
  every partial derivative, including the shape derivatives of the incomplete gamma and beta functions (`gammaincDa`,
  `betaincDa`, `betaincDb`, each as costly as the function), and the finite-difference partials (two more evaluations each).
- **Evidence.** Value and gradient in `b` of `b^T A^-1 b` through `choSolve` with a constant factor, against a prototype
  triangular primitive that returns no cotangent for an input that needs none (and reads views), bit-identical:

  | n   | `choSolve` value | value and gradient now | needs honoured | needs ignored, views only |
  | --- | ---------------- | ---------------------- | -------------- | ------------------------- |
  | 5   | 4.2 us           | 45.5 us                | 6.5 us         | 17.1 us                   |
  | 20  | 7.2 us           | 59.8 us                | 12.2 us        | 31.9 us                   |
  | 100 | 74 us            | 849 us                 | 101 us         | 349 us                    |
  | 300 | 488 us           | 4.82 ms                | 0.63 ms        | 3.09 ms                   |

  The last column is from a second run, whose library figures were 58.6 us, 43.6 us, 642 us and 3.53 ms.

  The multivariate normal's `logProb` gradient in `x` with a fixed covariance costs 3.0, 4.2 and 5.1 times the density at
  d = 10, 50 and 200. Special functions on 10,000 values: `betainc` 11.7 ms, its gradient in `x` 36.1 ms (the two shape
  derivatives, about 12 to 14 ms each, are computed and dropped); `gammainc` 2.24 ms, gradient in `x` 5.42 ms.
- **Who pays.** HMC and NUTS on targets with fixed covariances, VI over locations, Gaussian likelihoods differentiated in the
  data or the mean, Kalman likelihoods differentiated in the state, censored and ordinal likelihoods built on `betainc`,
  `gammainc`, `stdtr`.
- **Fix.** In the triangular, `solve`, `slogdet` and `det` rules, return `null` for an input with `needs[j] === false`
  before computing its cotangent; in `special`, compute only the partials whose input is needed.
- **Gain.** 3 to 8x on gradients in the right-hand side; 2 to 3x on special-function gradients in one argument.
- **Risk.** None to results (the cotangents that remain are computed by the same expressions).
- **Effort.** Small.

### NE-3. Interpolation through dense weight matrices

- **Where.** `axisWeights` (`interpolate/grid.ts:71-123`) builds, for m queries on n knots, two dense `[m, n]` indicator
  arrays, multiplies them by `[m, 1]` columns and adds them (five `[m, n]` temporaries), and `interp` (`:138-186`) and
  `interp1d` (`:216-245`) multiply that by the data. For spline kinds it fits n cardinal splines to an n x n identity
  (`:78-80`) and evaluates all of them. `bspline(...).evaluate` (`interpolate/splines.ts:388-396`) multiplies a dense design
  matrix `[m, knots]`, built degree by degree with full-width operations, by the coefficients; the knot span of each query is
  found by a linear scan (`:358`). `regularGridInterpolator` uses `axisWeights` per axis.
- **Evidence.**

  | n = m | `interp` | `interp1d` linear | `interp1d` cubic (build and evaluate) | `makeInterpSpline(...).evaluate` | `cubicSpline(...).evaluate` | binary-search loop |
  | ----- | -------- | ----------------- | ------------------------------------- | -------------------------------- | --------------------------- | ------------------ |
  | 100   | 139 us   | 126 us            | 5.8 ms                                | 1.03 ms                          | 21 us                       | 1.0 us             |
  | 300   | 919 us   | 886 us            | 125 ms                                | 8.6 ms                           | 42 us                       | 4.0 us             |
  | 1,000 | 10.4 ms  | 11.1 ms           | (about 5 s, not run)                  | 109 ms                           | 218 us                      | 15.6 us            |

  Memory: `interp` of 2,000 queries on 1,000 knots takes 31 ms and 80 MB of temporaries (16 MB each), and the peak resident
  size rises by 85 MB. With 100,000 queries on 1,000 knots each temporary is 800 MB.
- **Who pays.** `interp`: isotonic calibration's predict (`learn/calibration.ts:135,1002`), the quantile transformer
  (`learn/preprocessing/scalers.ts:430-439`: every sample against `nQuantiles` knots), threshold tuning
  (`learn/model-selection/threshold.ts:320`), learning-curve resampling (`rl/evaluation.ts:532`), system responses
  (`systems/responses.ts:149`), FIR design (`signal/filters/fir.ts:212`). B-spline evaluation: spline features
  (`learn/preprocessing/features.ts:291`); the GAM bases (`stats/smoothing/bases.ts`, `penalties.ts`) need the design matrix
  itself and are fine with it.
- **Fix.** Linear, nearest, previous and next: find the interval of each query once (binary search, or a merge when the
  queries are sorted), then gather `fp` at `i` and `i + 1` with `take` and combine `fp_i (1 - t) + fp_{i+1} t` with operations,
  which keeps the result differentiable in `x` and `fp` and costs O(m log n). Spline kinds: fit one spline to `fp` (still
  linear in `fp`) and evaluate it by de Boor (or convert to `ppoly`, whose evaluation is already gathered); keep
  `designMatrix` for callers that want the matrix. `regularGridInterpolator`: gather the 2^d corners.
- **Gain.** 100 to 600x at a thousand points and O(m) memory instead of O(m n).
- **Risk.** The linear form computes the same two products and the same sum without the zero terms, so the values are
  bit-identical except where a zero term turned -0 into +0; de Boor changes the last bits of B-spline values.
- **Effort.** Medium.

### NC-2. `interp` and `interp1d` return NaN everywhere when one data value is not finite

- **Where.** The weight-matrix product of NE-3: `0 x Infinity` is NaN, so one infinite or NaN entry of `fp` poisons every
  output.
- **Evidence.** `interp([0.5, 2.5], [0, 1, 2, 3], [0, 1, Infinity, 3])` gives `[NaN, NaN]` (numpy: `[0.5, inf]`);
  `interp([0.5], [0, 1, 2, 3], [0, 1, NaN, 3])` gives `[NaN]` (numpy: `[0.5]`); `interp1d` the same.
- **Fix.** The gather form of NE-3 fixes it. Effort: none beyond NE-3. Risk: behaviour (finite answers where NaN was returned).

### NE-4. A shared matrix with a batched right-hand side is factored once per batch member

- **Where.** `broadcastBatch` (`linalg/_matrix.ts:126-134`) materialises the matrix to the right-hand side's batch shape, and
  the primitives then factor every copy; the `batch` rules (`batchLeading`, `tensor/batching.ts:178-187`) do the same under
  `vmap`.
- **Evidence.** A 50 x 50 matrix against 400 vectors:

  | Call                                  | Time                         |
  | ------------------------------------- | ---------------------------- |
  | `solve(A, b [400, 50, 1])`            | 33.8 ms (400 LUs)            |
  | `vmap(v => solve(A, v))(b [400, 50])` | 43.1 ms                      |
  | `solve(A, b as [50, 400])`            | 2.19 to 4.52 ms              |
  | `choSolve(L, b [400, 50, 1])`         | 9.77 ms (L copied 400 times) |
  | `vmap(v => choSolve(L, v))`           | 18.2 ms                      |
  | `choSolve(L, b as [50, 400])`         | 2.26 ms                      |

- **Who pays.** Any vectorised evaluation of a density or predictor with a fixed covariance or Gram matrix (`vmap` over data
  points, batched particles, batched EP sites), and the `vmap`-based Hessians the autodiff agent is writing, when the function
  contains a solve.
- **Fix.** When the matrix has no batch axes of its own (or they broadcast), move the right-hand side's batch axes behind its
  columns, solve once with `n x (batch k)` columns, and move them back; in the batch rules, when only the right-hand side is
  batched, do the same instead of broadcasting the matrix.
- **Gain.** 4 to 15x on such calls; memory O(n^2) instead of O(batch n^2).
- **Risk.** None to results: the factorisation is the same matrix's, and the triangular passes treat each column with the
  same operations in the same order.
- **Effort.** Small to medium.

### NE-5. Derivative rules re-factorise, and the SPD route has the general Cholesky rule's cost

- **Where.** A primitive's rules see only its inputs and outputs (`tensor/primitive.ts`), and no linear-algebra primitive
  outputs its factorisation, so: `solve`'s jvp and vjp (`linalg/lu.ts:68-81`) solve with A^T by a new LU; `slogdet`'s and
  `det`'s rules (`linalg/basics.ts:97-104,162-170`) call `inv`, an LU and two triangular solves with n right-hand sides
  (8/3 n^3 against the forward's 2/3 n^3), and `det` under a trace also computes the determinant once more for its
  singularity test (`basics.ts:191-216`); `solve(..., { assume: 'spd' })` (`lu.ts:127`) is `choSolve(cholesky(A), b)`, whose
  gradient in A goes through the Cholesky rule (`linalg/cholesky.ts:78-90`: a matrix product and two triangular solves with n
  right-hand sides, about 3 n^3 against the forward's n^3 / 3), although the cotangent of an SPD solve is `-sym(A^-1 g x^T)`,
  O(n^2 k) given the factor.
- **Evidence.** Value and gradient in A, as a multiple of the value alone:

  | n   | `slogdet`      | `choleskyLogdet(cholesky(A))` | `x^T solve(A, x)` | the same with `assume: 'spd'` | MVN log-density in the covariance |
  | --- | -------------- | ----------------------------- | ----------------- | ----------------------------- | --------------------------------- |
  | 5   | 6.2x           | 7.8x                          | 3.2x              | 6.7x                          | 6.5x                              |
  | 20  | 5.0x           | 7.8x                          | 2.2x              | 7.6x                          | 6.9x                              |
  | 50  | 5.7x           | 9.3x                          | 2.3x              | 10.8x                         | 11.3x                             |
  | 100 | 5.5x (3.98 ms) | 11.4x                         | 2.2x (1.78 ms)    | 11.5x (6.88 ms)               | 11.0x (5.87 ms)                   |

  A prototype with two primitives, an SPD solve and an SPD log-determinant, each outputting its Cholesky factor next to its
  value so the rules reuse it (`A^-1 g` by two triangular solves, the log-determinant's cotangent `A^-1` by a `potri`-style
  inverse, NE-6), gives the Gaussian log-density's value and gradient in the covariance in 1.83 ms at n = 100 (5.55 ms now),
  297 us at n = 50 (885), 52 us at n = 20 (139) and 26 us at n = 5 (73), within 1.4e-15 of the library's gradient. It
  factors twice (once per primitive); one primitive for both would save one more Cholesky.
- **Who pays.** Gradients in a covariance or Gram matrix: Gaussian likelihoods with learned covariances, SVGP bounds
  (`gp/svgp-bound.ts`), Wishart and matrix-normal densities, the Laplace and Gaussian probprog engines, the Kalman likelihood
  differentiated in the model's matrices, normalising flows' log-determinants (`dists/bijectors/flows.ts`). The GP marginal
  likelihood avoids the cost by writing its gradient by hand (`gp/likelihood.ts:84-104`), which is the symptom.
- **Fix.** Give the factorising primitives their factor as an extra output and use it in the rules: `solve` outputs the packed
  LU and pivots, and its rules solve with A^T from them (as `luSolve` with `transpose` does); `slogdet` and `det` do the same
  and form `A^-T` from the factors; an SPD solve primitive (the `assume: 'spd'` route) with the direct rule above; an SPD
  log-determinant primitive (`assume: 'spd'` on `slogdet`) whose cotangent is the inverse from the factor. The extra output is
  never shown to callers. JAX does the same with `custom_linear_solve` and residuals.
- **Gain.** 2x on `solve` gradients, about 2x on `slogdet` and `det` gradients, 3 to 4x on SPD gradients, and the
  `assume: 'spd'` route becomes faster than LU in both directions.
- **Risk.** Last bits of gradients (other but equivalent expressions). The tape holds one more n^2 array per call while the
  backward pass is pending. The rules must stay written in operations (differentiable twice); the factor outputs are then
  differentiated like any other output. New code, so `checkPrimitive` on every rule.
- **Effort.** Medium.

### NE-6. No SPD inverse

- **Where.** `inv` (`linalg/lu.ts:163-167`) is `solve(A, I)`: an LU and two triangular solves on the identity. There is no
  inverse from a Cholesky factor, so callers write `choSolve(L, eye(n))` (`gp/likelihood.ts:99`, the MVN's `precision()` at
  `dists/multivariate/normal.ts:144`) or form `L L^T` and invert it by LU (`dists/exponential-family.ts:420,445`,
  `dists/conjugacy.ts:208-239`), and `scaleTrilOf({ precision })` is `cholesky(inv(P))` (`normal.ts:75`).
- **Evidence.** Kernel level, from the factor (the identity's zeros skipped, the result formed as `W^T W` with `W = L^-1`,
  LAPACK's `potri`), within 3.2e-15 of `choSolve(L, I)`:

  | n   | Cholesky | LU inverse (`inv`) | two triangular solves on I (`choSolve(L, eye)`) | `potri` |
  | --- | -------- | ------------------ | ----------------------------------------------- | ------- |
  | 20  | 3.5 us   | 24.5 us            | 17.5 us                                         | 5.2 us  |
  | 50  | 39 us    | 311 us             | 243 us                                          | 66 us   |
  | 100 | 261 us   | 2.40 ms            | 1.92 ms                                         | 0.49 ms |
  | 200 | 1.84 ms  | 18.7 ms            | 15.2 ms                                         | 3.74 ms |

  The column-walk fix of the triangular kernel (the audit's finding 7) gives the two-solve route about 1.5x; `potri` stays
  about 2.5x ahead because it never solves against the zeros of the identity.
- **Who pays.** GP fits (the audit measured the identity solve at 54% of the marginal likelihood), kernel ridge (the audit's
  finding 12), conjugate updates of Gaussian priors, precision-parameterised Gaussians, Laplace covariances.
- **Fix.** A `choInverse(L)` primitive (kernel as above; rule `-A^-1 dA A^-1` written with operations) and
  `inv(a, { assume: 'spd' })` on top of it; migrate the callers above.
- **Gain.** 4 to 5x on SPD inverses; the GP marginal likelihood about 1.7x on top of the column-walk fix.
- **Risk.** Last bits. **Effort.** Small (kernel), plus a sweep of the callers.

### NE-7. Gauss rules are rebuilt on every call

- **Where.** `gaussHermite`, `gaussLaguerre`, `gaussJacobi` and `gaussLegendre` up to 64 points
  (`quadrature/gauss.ts:33-46,161,186`) run Golub-Welsch through the dense `eigh`, computing all eigenvectors to read one row, on
  every call; nothing is cached; `fixedQuad` (`:304`) and `normalExpectation` (`:329`) build their rule per call. The
  message-passing numerics keep their own cache (`message-passing/numerics/_quadrature.ts:9-20`), a second implementation of
  the same thing.
- **Evidence.** `gaussHermite` 14 us (9 points), 66 us (20), 217 us (32), 394 us (40), 1.44 ms (64); `gaussLegendre(16)`
  50 us; `normalExpectation(exp, 0, 1, 20)` 71 us of which 66 us is the rule; `fixedQuad(sin, 0, 1, 5)` 10.1 us of which 7.6.
- **Who pays.** `probitProbs` (`probprog/model/dists/families.ts:89`, 32 points per density evaluation), the GP classifier's
  predictive (`gp/classification.ts:281`, 40 points per call), SVGP (`gp/svgp.ts:289`), IRT (`pgm/irt.ts:139`), EP's
  quadrature (`pgm/inference/ep.ts:406`), every `normalExpectation` and `fixedQuad`.
- **Fix.** Memoise the rules by `(family, n, alpha, beta)` in `gauss.ts` (a small bounded map, as `twiddleCache` in the FFT),
  returning tensors callers cannot write into (copies, which cost 2n doubles); remove the message-passing copy. Optionally the
  tridiagonal QL with only the first row of the vectors (Golub-Welsch's own O(n^2) form).
- **Gain.** 10 to 15x on `normalExpectation` and `fixedQuad`; 0.2 to 1.4 ms saved per call of the callers above.
- **Risk.** None. **Effort.** Small.

### NE-8. No values-only spectral routes

- **Where.** `eigvalsh` (`linalg/eigh.ts:181`) is `eigh(a).eigenvalues`: the tridiagonal reduction accumulates Q and the QL
  sweeps rotate all n columns of it. `eigvals` (`linalg/eig.ts:94`) runs the full real Schur form, accumulating Z and updating
  all of H in every Francis step (`linalg/_schur.ts:96-140`), where the eigenvalues need only the active block. `svdvals`
  (`linalg/svd.ts:209`) is `svd(a).s` by one-sided Jacobi with V accumulated and the left vectors re-orthogonalised.
- **Evidence.** A values-only copy of `eighQlKernel` (the reduction without the accumulation, QL without the column
  rotations), with bit-identical eigenvalues: n = 10: 6.3 us against 2.6; n = 50: 303 against 107 us; n = 100: 2.27 against
  0.80 ms; n = 200: 17.4 against 5.85 ms. `eigvals` at n = 100: 28.4 ms (`eig` 35.8); Golub and Van Loan count about 10 n^3
  flops for the eigenvalues alone against 25 n^3 for T and Z, so about 2.5x is expected. `svdvals` at n = 100 costs the full
  SVD's 37 ms; Golub-Kahan with vectors takes 14.8 ms, and less without them.
- **Who pays.** `eigvalsh`: the SDP solver's LMI checks every iteration (`optim/conic.ts:325`), graph spectra
  (`graph/measures.ts:666`), the Laplace and linear-response engines, FID (`metrics/generative.ts:108,360`), multiple-kernel
  learning. `eigvals`: `polyroots` through the companion matrix (stationarity checks in time series), stability checks in
  `systems`. `svdvals`: `matrixRank`, `cond`, `norm(A, 2 | 'nuc')`, H-infinity norms by bisection
  (`systems/norms.ts:68,132-137`), `nn/certify.ts:551` (the largest singular value only).
- **Fix.** A values-only kernel for each (tred1 and tql1; Hessenberg QR without T and Z; for `svdvals` Jacobi without V or
  Golub-Kahan without vectors); `eigvalsh` and `svdvals` as primitives of their own whose impl is values-only and whose rules
  call the full decomposition, so only differentiated calls pay for the vectors.
- **Gain.** `eigvalsh` 3x (bit-identical), `eigvals` about 2.5x, `svdvals` 2.5x or more.
- **Risk.** None for `eigvalsh` and `eigvals` (the iteration on the values is the same); last bits for `svdvals` if it
  changes method.
- **Effort.** Medium.

### NE-9. Real transforms run complex transforms; Bluestein plans are rebuilt; no mixed radix

- **Where.** `rfft` (`fourier/fft.ts:168-176`) transforms the real signal with a zero imaginary part at full length and
  slices half; `irfft` (`:193-211`) rebuilds the full Hermitian spectrum with `concat`, `flip` and `neg` and runs a full complex
  inverse. The primitive copies both parts (`:47-48`) and `transformAxis` copies them again (`fourier/_kernel.ts:163-164`). The
  Bluestein plan is built once per call (`_kernel.ts:168`) but not kept between calls, and every length that is not a power of
  two goes through Bluestein. Items (2) and (3) of the earlier finding F13 are still open.
- **Evidence.** `rfft` of 64 rows of 4,096: 12.2 ms, a complex transform of 2,048 points per row 4.19 ms; one row of 4,096:
  172 us against 79 us. A 1,000-point line: 204 us with its plan, 125 us per row when 64 rows share one, against 19.8 us for
  1,024 points. `irfft(rfft(x))` of 4,096 points: 470 us.
- **Who pays.** Autocorrelations in the MCMC diagnostics (`sampling/diagnostics/_draws.ts:105-107`: every ESS and R-hat),
  Fourier neural operators (`nn/blocks/operators.ts:184-274`, forward and backward), spectrograms and STFT
  (`signal/time-frequency.ts`, `signal/spectral.ts`), audio features, `fftConvolve`.
- **Fix.** The real transform through a half-length complex transform and an O(n) untangling step (and its inverse); a
  bounded cache of Bluestein plans by `(n, sign)` beside `twiddleCache`; mixed-radix butterflies for lengths with factors 2, 3
  and 5; one copy in the primitive.
- **Gain.** 2.5 to 3x on real transforms; 1.8x on single non-power-of-two lines (the plan); 4 to 6x on 3- and 5-smooth lengths.
- **Risk.** Last bits. **Effort.** Medium.

### NE-10. Sylvester and Lyapunov equations through the Kronecker system

- **Where.** `solveSylvester` (`linalg/equations.ts:65-71`) builds `A kron I + I kron B^T`, an mn x mn matrix, and solves it by
  LU; `solveContinuousLyapunov` calls it; `solveDiscreteLyapunov` (`:105-110`) builds `I - A kron A`.
- **Evidence.** `solveContinuousLyapunov`: 33 us (n = 5), 0.63 ms (10), 33 ms (20), 354 ms (30). The growth is n^6; at n = 50
  the system holds 50 MB and the solve takes about 8 s.
- **Who pays.** Gramians and H2 norms in `systems/analysis.ts:137`; anything that calls them for a state of more than about 20.
- **Fix.** Bartels-Stewart (the Schur forms of A and B, which `_schur.ts` computes, then a quasi-triangular substitution),
  O(n^3), as a primitive whose rule is another Sylvester solve with the transposes; the discrete form by the same reduction.
- **Gain.** About 100x at n = 30; feasible sizes go from about 30 to several hundred.
- **Risk.** Last bits. **Effort.** Medium to large (the 2 x 2 blocks of the real Schur form).

### NE-11. `cholesky` makes four passes before it factors

- **Where.** The primitive scans for non-finite entries (`matrixViews` with a name), then `requireSymmetric` scans for the
  asymmetry (`linalg/_matrix.ts:149-186`, which also notices non-finite entries), then the kernel scans for the scale
  (`scaleExponent`, `linalg/_kernels.ts:28`) and copies the symmetrised matrix (`:36`) although it reads only the lower
  triangle. `eigh` does the same.
- **Evidence.** Reasoned from measured parts: a scan of 10,000 doubles costs 10 to 20 us and the copy about as much, against a
  260 to 320 us factorisation at n = 100 (10 to 15%); at n <= 10 they are a larger share of a 1 to 2 us call.
- **Fix.** One pass that rejects non-finite entries and measures the asymmetry and the largest magnitude; the kernel reads
  `0.5 a_ij + 0.5 a_ji` where it reads `a_ij` (the expression of `symmetrised`, so bit-identical).
- **Gain.** 10 to 15% of `cholesky` and `eigh` at n >= 50. **Risk.** None. **Effort.** Small (after the column-walk merge).

### NE-12. `norm` copies its input

- **Where.** `euclidean` (`linalg/basics.ts:309-325`) calls `scaleExponent(toFlat(primalOf(v)))`, a copy of the whole tensor
  into a JavaScript array for a scan that accepts the typed array, then square, sum, equal, where, sqrt, where. `powNorm`
  copies twice (`toFlat(...).map(Math.abs)`).
- **Evidence.** 10,000 entries: `norm` 88.7 us, `sqrt(sum(square(x)))` 35.6 us, `dnrm2` 14.3 us.
- **Who pays.** 45 files call `norm`: gradient norms in optimisers and clipping, convergence tests, distances.
- **Fix.** Scan `primalOf(v).data` without copying; keep the zero rule.
- **Gain.** About 2x. **Risk.** None. **Effort.** Small.

### NE-13. Krylov solvers round-trip through tensors

- **Where.** `numeric` (`sparse/iterative.ts:35-37`, again in `sparse/eigen.ts:34-37,571`) wraps each vector as a tensor, calls
  the operator, and copies the result twice (`toFlat`, then `Float64Array.from`); the default preconditioner copies the
  residual; each step allocates new `x`, `r` and `p` and grows the history by spread (`:155,261,272` and in GMRES and MINRES).
  Finding F9 gave `spmv` a kernel, but `numeric` has no primal path to it.
- **Evidence.** CG on a tridiagonal system: n = 2,000, 88 us an iteration against 15 us for the product; n = 20,000, 550 to
  720 us against 150 us.
- **Who pays.** TRPO's natural gradient (`agents/policy-gradient.ts:192`, where the Fisher product dominates), `eigsh` in
  graph spectra (`graph/spectral.ts:520`), `optim/landscape.ts:413`. Few callers.
- **Fix.** For CSR and dense operators, run the CSR or `dgemv` loop on the `Float64Array` directly; no copy in the default
  preconditioner; the history as a list the result reads out.
- **Gain.** About 2x on CG iterations. **Risk.** None. **Effort.** Small.

### NE-14. Scalar root finders carry about 3 us of overhead

- **Where.** `brentq` and the other scalar finders (`roots/scalar.ts:58-60`) run as traced algorithms with a history.
- **Evidence.** `brentq` on x^3 - 2x - 5 over [2, 3] (8 evaluations): 3.07 us; a plain Brent loop with the same tolerances
  0.14 us; `bisect` (41 evaluations) 13 us.
- **Who pays.** ODE event location (`dynamics/ode/solve-ivp.ts:512`), the hidden semi-Markov model's updates
  (`pgm/learning/hsmm.ts:313,344`), quantile searches in `stats`. In each of them the function costs more than the driver.
- **Fix.** None advised: decision D6 of `small-tensor-overhead.md` (no scalar twins) applies. Listed so that a caller who puts
  `brentq` in an inner loop knows the price.

## 3. Fix batches

Each batch is one agent's work. A and B touch the same files and run one after the other; every other batch has files of
its own. None touches the files of the three agents at work now, except where stated below the table.

| Order | Batch                                               | Findings                                              | Files                                                                                                                                                                    | Expected gain                                                                                              | Owner decision                                                                                                       |
| ----- | --------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 1     | A. Linear-algebra primitive layer                   | NE-1, NC-1, NE-2 (linear algebra), NE-4, NE-11, NE-12 | `numerics/linalg/_matrix.ts`, `lu.ts`, `triangular.ts`, `cholesky.ts`, `basics.ts`, `structured.ts`; `_kernels.ts` for the two internal copies and the Cholesky pre-pass | small solves 2 to 3x; gradients in a right-hand side 3 to 8x; batched right-hand sides 4 to 15x; `norm` 2x | NC-1 turns silent wrong answers into `shape` errors (recommended)                                                    |
| 2     | C. Interpolation                                    | NE-3, NC-2                                            | `numerics/interpolate/grid.ts`, `splines.ts`                                                                                                                             | 100 to 600x at a thousand points, O(m) memory, no NaN poisoning                                            | none for the linear kinds; last bits for B-spline evaluation                                                         |
| 3     | E. Quadrature rules and special-function cotangents | NE-7, NE-2 (special functions)                        | `numerics/quadrature/gauss.ts`, `numerics/special/_elementwise.ts`, `message-passing/numerics/_quadrature.ts` (to use the shared cache)                                  | `normalExpectation` 10 to 15x; special-function gradients 2 to 3x                                          | none                                                                                                                 |
| 4     | B. Factor-reusing and SPD routes (after A)          | NE-5, NE-6                                            | `numerics/linalg/lu.ts`, `cholesky.ts`, `basics.ts`, `_kernels.ts` (the `potri` kernel); then the callers of NE-6 in `gp` and `dists`                                    | gradients through solves and log-determinants 2x, SPD gradients 3 to 4x, SPD inverses 4 to 5x              | interface: `assume` on `inv` and `slogdet`, a `choInverse` (or `invSpd`) export; last bits of gradients and inverses |
| 5     | D. Values-only spectral routes                      | NE-8                                                  | `numerics/linalg/eigh.ts`, `eig.ts`, `svd.ts`, `_schur.ts`, a new private kernel file for the values-only QL (to stay out of `_kernels.ts`)                              | `eigvalsh` 3x, `eigvals` about 2.5x, `svdvals` 2.5x or more                                                | last bits only if `svdvals` changes method                                                                           |
| 6     | F. Fourier transforms                               | NE-9                                                  | `numerics/fourier/_kernel.ts`, `fft.ts`                                                                                                                                  | real transforms 2.5 to 3x; smooth lengths 4 to 6x                                                          | last bits                                                                                                            |
| 7     | G. Matrix equations                                 | NE-10                                                 | `numerics/linalg/equations.ts` (reads `_schur.ts`)                                                                                                                       | about 100x at n = 30                                                                                       | last bits                                                                                                            |
| 8     | H. Krylov solvers                                   | NE-13                                                 | `numerics/sparse/iterative.ts`, `eigen.ts`, `csr.ts`                                                                                                                     | about 2x per iteration                                                                                     | none                                                                                                                 |

**Overlaps with the agents at work.** The column-walk agent edits `numerics/linalg/_kernels.ts`: batch A's two copy removals
and Cholesky pre-pass, and batch B's `potri` kernel, wait for its merge (batch D puts its kernel in a new file for that
reason); NE-6's gains are stated against both the current and the row-oriented triangular kernel. The autodiff agent's
`vmap`-based Hessians will exercise the linear-algebra batch rules that batch A changes (NE-4): no shared file, and A makes
their Hessians of functions with a solve inside cheaper. The distances and neighbours agent's files
(`geometry/distances.ts`, `spatial/trees.ts`, `learn/neighbours.ts`) are untouched; `spatial/graphs.ts` and
`spatial/hashing.ts` were left out of this review because they sit on that work.

**Decisions for the owner.** (1) NC-1: throw a `shape` error for a right-hand side with the wrong number of rows (recommended:
today the answer is silently wrong). (2) Batch B's interface: `assume` on `inv` and `slogdet` (as `solve` has), and the name
of the inverse from a factor (`choInverse(L)`, scipy has no direct twin; LAPACK calls it `potri`). (3) Last-bit changes in
batches B, C (B-splines only), D (`svdvals`), F and G: the fixtures' tiers hold; golden pins that compare bits would move.

**Earlier open items that still cost time.** From `docs/numerics-review.md`: the structure routes of section 6.3 exist for
`solve` only (`assume`), not for `inv`, `slogdet` or `det`, and no caller in the library passes `assume` yet (batch B);
`eigvalsh` still computes vectors (section 6.1; batch D); F31's Newton route covers Legendre above 64 points, while Hermite,
Laguerre and Jacobi stay O(n^3) and uncached (batch E). From `docs/code-review/findings/numerics.md`: F13 (2) mixed radix and
(3) the half-length real transform (batch F); F9's primal path for `numeric` and F17's CSR product copies (batch H). Fixed
and confirmed: F32 (`diagonal`; `choleskyLogdet` 4.7 us at n = 100), F33 (`solveTridiagonal` 19 us at n = 200), F34
(`matmul(A, v)` 11.7 us against `dgemv` 11.2 at n = 100), F7 (`eig` 35.8 ms against `eigvals` 28.4 at n = 100), F8, F14.

## 4. Looked at and found fine

- **Typed-array reads with `?? 0`.** A 200 x 200 product: 9.94 ms with the defaults, 9.94 ms without; V8 removes them.
- **Special-function dispatch.** Through the tensor wrapper `betainc` on 10,000 values costs what its kernel loop costs (12.6
  against 12.9 ms) and `lgamma` the same (0.42 against 0.48 ms); the three-argument path that broadcasts and spreads arguments
  is lost in the continued fraction. The cost of `betainc` (1.2 us a value) is the function itself (the audit's conclusion),
  and `erf` is the audit's finding 10.
- **Batched factorisations of many small matrices.** `cholesky` of 1,000 2 x 2 matrices: 163 us against 84 us of kernels; 200
  10 x 10: 441 against 271 us. Batch A's copy fix narrows the rest.
- **Matrix-vector products and structured solves** (the earlier F33 and F34): see above.
- **`quad`.** Evaluates its integrand on the 15 Kronrod points of an interval at once, as a tensor.
- **`cubicSpline` evaluation** (the `ppoly` path): 218 us for 1,000 points on 1,000 knots, gathered coefficients and Horner.
- **`expm`, `qr`, `lstsq`.** `expm` 8 us (2 x 2), 25 us (4 x 4), 135 us (20 x 20); `qr` 7 us at 4 x 4 and 45 us at 20 x 20.
  `lstsq` forms Q explicitly, about a third more work than applying the reflectors, small next to everything above.
- **General `eig` and the Schur kernels.** O(n^3) since F7; the small arrays `reflector` allocates per bulge step are 2.4% of
  `eigvals` at n = 100.
- **Root finding, differentiation and polynomials.** `brentq` costs 3 us a call (NE-14); `jacobianFd` and `hessianFd` work on
  plain arrays; `polyval` is Horner with one operation per coefficient on whole vectors.
- **`convNd`** uses `im2col`, the usual CPU form; its memory is that of the unfolded input, as in PyTorch.
- **Not reviewed in depth:** `approximation/`, `geometry/` (other than `distances`, which belongs to another agent),
  `quadrature/multidim.ts`, `spatial/graphs.ts` and `hashing.ts`, `linalg/completion.ts`, `linalg/randomized.ts`.
