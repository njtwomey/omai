# Numerics review (2026-11-14)

A read-only correctness review of `packages/engine/src/lib/numerics` (special functions, linear algebra, quadrature, root
finding, polynomials, interpolation, Fourier, approximation helpers), the helpers it leans on (`base/numbers.ts`, the tensor
reductions and elementwise ops it uses), and, at the owner's request, a section on structure-aware linear algebra and typed
matrices. Nothing in the source, tests or fixtures was changed. Every finding was reproduced by running it, except where the
text says "suspected" (the cause of a measured error, or a value derived by hand); the one-line reproductions can be pasted
into a scratch script (`node --conditions=source --experimental-transform-types`).

## How this was measured

- References: mpmath 1.3.0 at 40 to 500 digits (from the main checkout's `.venv`, nothing installed) for the special functions,
  the incomplete functions, Bessel, elliptic, Gauss rules and the matrix families. Inverses were judged by evaluating the
  forward function in mpmath at the returned double and converting the residual to an implied relative error in x.
- Grids: the whole real axis with the tails (`1e-320` to `1e300`), the zeros and poles, subnormals, `+-0`, `+-Infinity`, NaN.
  Matrix families: Hilbert 4 to 12, Vandermonde, Kahan, Frank, Pascal, Lotkin, Wilkinson, SPD with cond 1e8 and 1e12, a graded
  matrix (cond 3e25), a nearly singular 2 x 2, and the same matrices scaled by 1e-300 to 1e300.
- Relative error is `|got - ref| / |ref|` unless stated. Near a zero of a function only the absolute error is meaningful and
  I say so.
- Timing: niced, one process at a time, median of five batches, arm64 Node 24, through the tensor API unless "kernel" is said.
- Scripts live in the scratchpad and are not committed.

## Contents

1. Summary and top ten
2. Findings, ranked
3. What is solid
4. Test gaps
5. Improvements
6. Structure-aware routes and typed matrices
7. What I could not examine

---

## 1. Summary

38 findings, ranked by (how likely a user meets it) x (how bad the consequence). The severity label is on each.

| Severity                                                       | Count |
| -------------------------------------------------------------- | ----- |
| wrong result                                                   | 12    |
| fragile                                                        | 4     |
| crash or NaN (non-finite or thrown where the answer is finite) | 6     |
| silent inaccuracy                                              | 8     |
| performance                                                    | 4     |
| API                                                            | 4     |

The package is in good shape at its core: Cholesky, LU, QR, SVD (both methods), symmetric eigen, the Gauss rules, the error
function family, gamma family, the incomplete gamma function and the Bessel K functions all measured at or near double
precision on grids that include the tails (section 3). The bugs are at the edges: unscaled intermediate results, absolute
tolerances where relative ones are needed, a few branches that lose the sign or an exponent, and iteration caps.

### Top ten

1. **F01** `beta` and `binom` return the wrong sign for negative non-integer arguments (`beta(-0.5, 3.5) = +5.89`, true `-5.89`).
2. **F02** `betaincinv` is wrong by up to 1.4e-3 (relative) when p is near 1 and the quantile is below 1/2 (Beta quantiles, Student t).
3. **F03** `quad` returns `Infinity` for integrable endpoint singularities at tight tolerance (`x^-1/2 e^-x` on `[0, inf)`).
4. **F04** `fsolve` uses an absolute `ftol = 1e-14` on `|f|`: a problem scaled by 1e-20 "converges" after one Newton step at the wrong point.
5. **F05** `isSymmetric` has an absolute tolerance of 1e-10, so `isPositiveDefinite` rejects positive definite matrices at scale 1e8 and accepts asymmetric ones at scale 1e-12.
6. **F06** `powerToOrtho` zeroes every coefficient below 1e-14 in absolute value (a polynomial scaled by 1e-20 converts to all zeros).
7. **F07** `quantileOf` returns NaN when an `Infinity` is one of the interpolation neighbours (`median([1, 2, Infinity])`).
8. **F08** `gammaincinv(a > 1, p < ~1e-60)` stops after 200 halvings: `gammaincinv(2, 1e-300)` is 6.2e-64, the answer is 1.4e-150.
9. **F09** `eigh(..., { method: 'jacobi' })` (and the matrix `symmetrised` copy) are wrong for entries outside about 1e-154 to 1e154 or above 9e307.
10. **F10** `householderReflector` is unscaled: `[3e-200, 4e-200]` gives `tau = 0` (no reflection), `[1e200, 1e200]` gives `NaN`.

The structure section (6) adds three performance findings worth reading next to these: the banded, tridiagonal and Toeplitz
solvers build a dense matrix and run LU (F33, up to 1250 times slower than O(n) at n = 200), tensor `diagonal` and `trace`
are O(n^2) (F32), and `matmul(A, v)` is 4 times slower than the `dgemv` kernel (F34).

---

## 2. Findings, ranked

Format: id, title, severity, location, minimal reproduction (observed against reference and how the reference was got),
suggested fix.

### F01 `beta` and `binom` lose the sign for negative non-integer arguments

Severity: wrong result. `numerics/special/_kernels.ts:499` (`beta`), `:510` (`binom`); public `beta`, `binom` in `special/gamma.ts`.

`beta(a, b)` is `gamma(a) gamma(b) / gamma(a + b)` only when `a > 0`, `b > 0`, `a + b < 171`; otherwise `exp(lbeta(a, b))`, and
`lbeta` is `log |B|`. For `a < 0` (non-integer) B can be negative.

```ts
S.beta(-0.5, 3.5) // 5.890486225480862      true -5.890486225480863 (mpmath: gamma(-.5) gamma(3.5) / gamma(3))
S.beta(-0.5, 1) // 1.999999999999999      true -2
S.binom(1, 2.5) // 0.08488263631567752    true -0.08488263631567751 (mpmath binomial)
```

Across the grid, 24 of 144 `beta` points and 78 of 368 `binom` points were flagged, all the sign cases plus the accuracy of F28.
Fix: compute the sign from the signs of the gamma factors (`sign Gamma(x)` is `(-1)^ceil(-x)` for negative non-integer x) and
return `sign * exp(lbeta)`; route `binom` through it.

### F02 `betaincinv` is wrong near p = 1 when the quantile is below 1/2

Severity: wrong result. `numerics/special/_incomplete.ts:470-478`.

For `p > 1/2` the code solves the complementary problem `1 - betaInverseLower(b, a, 1 - p)`; if that comes out below 1/2 it
"solves again directly" with the residual `betainc(a, b, x) - p`. With p within 1e-10 of 1 that residual has an absolute error of
1e-16, which is a relative error of 1e-6 in `1 - p`, and the density at the root is tiny, so x is off by far more than 1e-14.

```ts
betaincinv(0.5, 1000, 0.999999999999999) // 0.03175605555912392   true 0.031710390280707544   rel 1.4e-3
betaincinv(0.5, 100, 0.9999999999) // 0.18910890871121117   true 0.18910891230966278    rel 1.9e-8
betaincinv(0.01, 100, 0.9999999999) // 0.14548654507689537   true 0.1454865444323665     rel 4.4e-9
```

True values: bisection on mpmath `betainc(..., regularized=True)` at 50 digits. 44 of 686 grid points exceeded 1e-12.
Fix: when `1 - xLower >= 1/2` do not fall back to the residual in p; Newton on the upper tail `betainc(b, a, 1 - x) - (1 - p)` in x
directly (its relative accuracy is the point of the complement). `stdtrit` calls this function, so it inherits the error.

### F03 `quad` returns `Infinity` for integrable endpoint singularities at tight tolerance

Severity: wrong result. `numerics/quadrature/adaptive.ts:171-270` (`quadAlgorithm`, the node formula `mid + half * x` and the `[0, 1]` map in `transform`).

Bisection continues until the nodes of a subinterval round onto the singular point, and the integrand is evaluated there.

```ts
quad((x) => x ** -0.5 * Math.exp(-x), 0, Infinity, { epsabs: 1e-12, epsrel: 1e-12, limit: 200 }).value // Infinity, true sqrt(pi)
quad((x) => 1 / Math.sqrt(Math.abs(x - 0.3)), 0, 1, { points: [0.3], epsabs: 1e-12, epsrel: 1e-12, limit: 200 }).value // Infinity
```

`error` is `NaN` and `converged` is false, but `value` is `Infinity`, and a caller that reads `value` gets it. At the default
tolerance both converge (to 9e-9 and 1.5e-5). QUADPACK stops on roundoff (`ier = 2, 4`) and extrapolates (qags).
Fix: stop splitting and report `status: 'stopped'` when a node coincides with an endpoint, drop non-finite node values from
an interval that is already smaller than the roundoff floor, and keep the best finite estimate (see also F20).

### F04 `fsolve` and `broyden` converge on an absolute `ftol`

Severity: wrong result. `numerics/roots/systems.ts:218` (`ftol = 1e-14`), `:259` and `:370` (`converged: fnorm <= ftol || ...`).

```ts
fsolve((x) => mul(sub(pow(x, 3), 2), 1e-20), [1]) // x = 1.3333333333333335 converged = true iterations = 1; true root 1.2599210498948732
fsolve((x) => sub(pow(x, 3), 2), [1]) // x = 1.2599210498948732 converged = true iterations = 5
```

After one step `|f| < 1e-14` for any f of order 1e-20, so the test is met at the wrong point. The second criterion
(`moved <= xtol (|x| + xtol)`) is relative, the first is not.
Fix: make `ftol` relative to `|f(x0)|` (`fnorm <= ftol * max(1, fnorm0)`, or `fnorm <= ftol * fnorm0`), as MINPACK's `ftol` is.

### F05 `isSymmetric` has an absolute tolerance, so `isPositiveDefinite` is scale dependent

Severity: fragile. `numerics/linalg/basics.ts:287-291` (`tol = 1e-10`, `allclose(v, mT(v), 0, tol)`) and `:326`.

```ts
const a = 1e8 * (0.1 + 0.2),
  b = 1e8 * 0.3 // 30000000.000000004 and 30000000, a - b = 3.7e-9
isPositiveDefinite([
  [2e8, a],
  [b, 2e8],
]) // false   (the matrix is positive definite; cholesky() factors it)
isPositiveDefinite([
  [1e-12, 5e-13],
  [0, 1e-12],
]) // true    (not symmetric, entry 5e-13 against 0)
isSymmetric([
  [1e-12, 2e-12],
  [3e-12, 1e-12],
]) // true
```

Fix: `|a_ij - a_ji| <= tol * max(|a_ij|, |a_ji|, scale)` with `scale` the largest entry, default `tol = 8 n eps`; document that
`cholesky` itself symmetrises (so `isPositiveDefinite` may skip the symmetry test, or take `{ symmetrise: true }`).

### F06 `powerToOrtho` zeroes small coefficients in absolute terms

Severity: wrong result. `numerics/polynomial/orthogonal.ts:258` (`Math.abs(v) < 1e-14 ? 0 : v`).

```ts
powerToOrtho('legendre', [1e-20, 2e-20]) // [0, 0]       true [1e-20, 2e-20]
powerToOrtho('legendre', [1, 2]) // [1, 2]
```

The cleaning is for the rounding residue of the back substitution, which scales with the largest input, not with 1e-14.
Fix: clean relative to `max |c|` (`< 1e-14 * max`), or do not clean at all (numpy does not).

### F07 `quantileOf` returns NaN when interpolating next to an `Infinity`

Severity: wrong result. `base/numbers.ts:399-415` (`a + (h - lo) * (b - a)`).

```ts
quantileOf([1, 2, Infinity], 0.5) // NaN, expected 2 (numpy.quantile gives 2.0)
quantileOf([1, Infinity], 0) // NaN, expected 1
quantileOf([Infinity, Infinity], 0.5) // NaN, expected Infinity
```

`0 * (Infinity - 2)` is NaN, and `Infinity - Infinity` is NaN. Fix: if `h === lo` return `a`; else `a + t (b - a)` only when
`b - a` is finite, otherwise `a === b ? a : (t < 1/2 ? ... )` as numpy's lerp does (`t >= 0.5 ? b - (b - a)(1 - t) : a + (b - a) t` with an equal-values guard).

### F08 `gammaincinv` stops short in the deep lower tail for a > 1

Severity: wrong result. `numerics/special/_incomplete.ts:260-310` (`gammaInverse`, `logTailNewton`).

The starting point is clamped to at least `1e-3`; for `p < 1e-6` Newton runs on `log P`, where `P ~ x^a`, so a full step overshoots to
`x <= 0` and the update is `x / 2`. That halves 200 times and stops.

```ts
gammaincinv(2, 1e-300) // 6.223015277861142e-64    true 1.4142e-150 (P(2, x) = x^2/2 (1 - 2x/3 + ...) so x = sqrt(2 p))
```

With `a = 0.001` and `p <= 0.3` the answer underflows (`x = p^(1/a)` is below 5e-324) and the function returns `Number.MIN_VALUE`
instead of 0, which is at least honest to a factor.
Fix: start from `(p Gamma(a + 1))^(1/a)` for small p (computed as `exp(log(p Gamma(a+1)) / a)`, clamped to 0 on underflow), and solve in
`t = log x`, where `log P` is nearly linear.

### F09 Jacobi `eigh` and the `symmetrised` copy break outside the double range of squares

Severity: wrong result. `numerics/linalg/_kernels.ts:9-14` (`symmetrised`), `:216-236` (`eighKernel`, convergence test on `sum a^2`).

```ts
eigh(
  [
    [1e-170, 1e-170],
    [1e-170, 1e-170],
  ],
  { method: 'jacobi' },
).eigenvalues // [1e-170, 1e-170]    true [0, 2e-170]
eigh(
  [
    [1e200, 1e200],
    [1e200, 1e200],
  ],
  { method: 'jacobi' },
).eigenvalues // [1e200, 1e200]      true [0, 2e200]
cholesky([
  [1e308, 0],
  [0, 1e308],
]) // [[Infinity, 0], [0, Infinity]]  true 1e154 on the diagonal
eigh([
  [1e308, 1e308],
  [1e308, 1e308],
]).eigenvalues // [Infinity, Infinity]   true [0, Infinity]
```

The squares underflow to 0 (`off = 0 = total`, so `off <= eps^2 total` is true at sweep 0 and no rotation is made) or overflow;
`symmetrised` computes `0.5 * (a_ij + a_ji)` and the sum overflows above 8.99e307. The default QL method and the SVD, QR, LU,
solve paths are scaled correctly (they pass `degenerate.test.ts` at 1e-310 to 1e300).
Fix: `0.5 * a_ij + 0.5 * a_ji`; in the Jacobi kernel scale by a power of two so the largest entry is in [1, 2), as `euclidean` in `basics.ts` already does, and scale back.

### F10 `householderReflector` is unscaled

Severity: wrong result. `numerics/linalg/qr.ts:212-225`.

```ts
householderReflector([3e-200, 4e-200]) // { v: [1, 0], tau: 0, alpha: 3e-200 }   true alpha -5e-200, v [1, -2/3 ...], tau 1.6
householderReflector([1e200, 1e200]) // { v: [1, 0], tau: NaN, alpha: -Infinity }   true alpha -1.414e200
householderReflector([3, 4]) // { v: [1, 0.5], tau: 1.6, alpha: -5 }  correct
```

`tailNorm` is computed as `sqrt(sum v^2)`. The private `qrKernel` already does this right (dnrm2 and a power-of-two scaling).
Fix: use `dnrm2` for both norms and test `tailNorm === 0` after it, as `qrKernel` does.

### F11 `lambertW` is wrong above about 3e307

Severity: wrong result. `numerics/special/_kernels.ts:531-545`.

The Halley denominator contains `(w + 2) * f`, which overflows to `-Infinity` when `f` is of the order of x (it is, for the first step
near the overflow threshold), so `step = f / Infinity = -0` and the loop exits at the starting guess.

```ts
lambertW(5e307) // 701.9384966500588    true 701.9492004242667   rel 1.5e-5
lambertW(1.7976931348623157e308) // 703.2163461180331    true 703.2270331047702   rel 1.5e-5
lambertW(1e307) // correct
```

Fix: divide through by `exp(w)` first: `r = w - x / ew; step = r / ((w + 1) - (w + 2) r / (2 w + 2))`. (Near the branch point `-1/e` the function also
loses digits: see F28.)

### F12 `norm(x, p)` over- and underflows for p not equal to 2

Severity: wrong result. `numerics/linalg/basics.ts:194-196` (`powNorm`), reached from `vectorNorm`.

```ts
norm([1e200, 1e200], 3) // Infinity      true 1.2599e200
norm([1e-200, 1e-200], 3) // 0             true 1.2599e-200
norm([3e-200, 4e-200]) // 5e-200        (p = 2 is scaled, correct)
```

Fix: scale by the largest absolute value `m`: `m * (sum (|x|/m)^p)^(1/p)`.

### F13 `stdtrit` returns `-Infinity` where the quantile is representable

Severity: wrong result. `numerics/special/_incomplete.ts:518-534`.

For `df < 2` and tiny p the intermediate `x = betaincinv(df/2, 1/2, 2p)` underflows (`x ~ p^(2/df)`), and `sqrt(df (1 - x) / x)` becomes `Infinity` although `t ~ p^(-1/df)` is finite.

```ts
stdtrit(1, 1e-300) // -Infinity     true -3.1831e299  (Cauchy: -1/tan(pi p))
stdtrit(1.5, 1e-300) // -Infinity     the quantile scales like p^(-1/df), about 1e200 (derived, not run against mpmath)
stdtrit(2, 1e-300) // finite, correct
```

Fix: solve for `log x` (return `log1p`-style from the inverse) or use the closed form for df = 1 and an asymptotic start in `t` for df < 2.

### F14 `beta(a, b)` overflows although the result is small

Severity: crash or NaN (Infinity for a finite answer). `numerics/special/_kernels.ts:499-502`.

```ts
beta(170, 1e-5) // Infinity     true 99994.29010117406 (mpmath)
```

`gamma(170) gamma(1e-5)` is 4e309. The test `a + b < 171` does not bound the product. Fix: use `exp(lbeta)` once `max(gamma(a), gamma(b))` can exceed 1e150, or compute `gamma(a) / gamma(a + b) * gamma(b)` in an order that stays in range.

### F15 `sqrtm` throws on singular positive semidefinite matrices

Severity: crash or NaN. `numerics/linalg/functions.ts:165-215` (a scaled Newton-type iteration, "an iterate is singular").

```ts
sqrtm([
  [1, 1],
  [1, 1],
]) // THROWS: an iterate is singular     true [[0.7071..., 0.7071...], [0.7071..., 0.7071...]]
sqrtm([
  [2, 0],
  [0, 0],
]) // THROWS                             true [[1.414.., 0], [0, 0]]
```

scipy returns the principal root (Schur method). Rank deficient covariance matrices are the common case.
Fix: for symmetric input use `funmSymmetric(a, sqrt(max(w, 0)))`; for general input use the Schur (Bjorck-Hammarling) recurrence, which needs only `t_ii + t_jj != 0`.

### F16 `lgamma` of a subnormal returns `Infinity`; `gamma` flushes subnormal results

Severity: crash or NaN (scipy parity, mathematically wrong). `numerics/special/_kernels.ts:264-280`, `:282-298`.

```ts
lgamma(1e-310) // Infinity      true 713.8013788281542 (mpmath)
lgamma(5e-324) // Infinity      true 744.4400719213812
gamma(-171.5) // 0             mpmath gives a nonzero subnormal (`pi / (sin(pi x) gamma(172.5))`, and `gamma(172.5)` overflows)
```

`Math.PI / Math.abs(sinpi(x))` overflows for `|x| < 1.4e-308`. scipy has the same defect (`gammaln(5e-324) = inf`) and the test
`limits.test.ts` pins it (`['lgamma', [5e-324], INF]`). Fix: for `|x| < 1e-300`, `lgamma(x) = -log|x|` (error `~ gamma_E |x|`).

### F17 `expi(x)` overflows from 709.78, although the value is representable to 745

Severity: crash or NaN. `numerics/special/_kernels.ts:587-611`.

```ts
expi(710) // Infinity     true 3.1509156882062014e305
```

`Math.exp(x) * (1 + sum) / x` overflows in `exp(x)` before the division. Fix: `Math.exp(x / 2) * ((1 + sum) / x) * Math.exp(x / 2)`.

### F18 `hurwitzZeta` and `polygamma` underflow to 0 where the result is representable

Severity: crash or NaN (zero for a finite answer). `numerics/special/_kernels.ts:348-382`, `:427-442`.

```ts
hurwitzZeta(2, 1e200) // 0       true 1e-200
hurwitzZeta(3, 1e150) // 0       true 5e-301
polygamma(2, 1e108) // -0      true -1.1e-216
polygamma(170, 100) // 0       true -8.9e-36   (scipy also returns 0)
```

The first term `q ** -s` underflows while the Euler-Maclaurin tail `q^(1-s) / (s - 1)` does not. Fix: form `q^(1-s)` directly in the tail, and for `n!`
times zeta work in logs once either factor leaves the range.

### F19 `twoSum`, `twoProduct`, Kahan: NaN error terms and NaN poisoning

Severity: crash or NaN. `numerics/approximation/floating-point.ts:197-248`, `:250-270`.

```ts
twoProduct(1e301, 1) // [1e301, NaN]    (Veltkamp split overflows above 6.7e299)
twoSum(1e308, 1e308) // [Infinity, NaN]
compensatedSum([1, Infinity, 1], 'kahan') // NaN             ('neumaier' gives Infinity)
```

The same Dekker split is copied in `special/_incomplete.ts:30-38` (`twoProd`, safe for the arguments it sees). Fix: return `[p, 0]` when `p` is not finite, and scale the split for `|a| > 1e290`.

### F20 `quad` error estimate is the raw `|K15 - G7|` and there is no extrapolation

Severity: fragile (and costly). `numerics/quadrature/adaptive.ts:189`.

QUADPACK rescales the difference by `resasc` (`err = resasc min(1, (200 err / resasc)^1.5)`), which brings the estimate to about the true error for smooth
integrands. Here the estimate overstates it by many orders, so the default tolerance is not met within the 50-interval default:

```ts
quad(sin(50 x), 0, 10)                 // value 0.0376769854697113 (true error 1.1e-12), error 1.6e-3, converged false, 1485 evaluations
quad(x ** -0.9, 0, 1)                  // 9.8355 (true 10), converged false at the default limit; 5e-6 error at limit 200, tol 1e-12
```

`tanhSinh` gets `x^-0.9`, `x^-0.5`, `log x` and `sqrt x` right to 1e-15. Narrow peaks that fall between the 15 nodes of the first interval are
missed entirely (`exp(-((x - 0.123)/1e-4)^2 / 2)` on `[0, 1]`: value 0, error 0, converged true; QUADPACK has the same weakness, so `points` should be advertised).
Fix: use the QUADPACK error rule, add Wynn epsilon extrapolation (qags) and roundoff detection, and have `converged` require `error` finite.

### F21 `polygamma(n, x)` for n >= 8 and negative non-integer x

Severity: silent inaccuracy. `numerics/special/_kernels.ts:427-442`.

The recurrence adds `n! / y^(n+1)` terms of both signs near neighbouring poles, which cancel catastrophically at the midpoints between poles.

```ts
polygamma(8, -2.5) // -0.5763846534596269    true -0.5763846518699325    rel 2.8e-9
polygamma(12, -2.5) // -42.17241510935128     true -42.17265738445786     rel 5.7e-6
polygamma(20, -2.5) // +43893166.0625         true -9182070.2049         wrong sign
polygamma(170, -0.5) // NaN                    true -5.6e276   (n!/0.5^171 overflows, Infinity - Infinity)
```

Positive x and `n <= 5` are good to 6e-16. Fix: use the reflection formula for `psi^(n)(1 - x) + (-1)^(n+1) psi^(n)(x) = (-1)^n pi d^n/dx^n cot(pi x)`, with the cot derivative from its Laurent series; or return NaN with a documented domain.

### F22 `ndtri` (and `erfcinv`) lose digits near p = 1/2

Severity: silent inaccuracy. `numerics/special/_kernels.ts:149-179`, `:209-213`.

The Halley refinement uses the residual `ndtr(x) - p`, where `ndtr(x)` near 1/2 carries an absolute error of 1e-16: that is a relative error of 1e-16 / |p - 1/2| in x. Inside about 1e-8 the refinement does nothing and the Acklam start (1.1e-9) remains.

| `|p - 1/2|` | 1e-1 | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-8 and below |
| --- | --- | --- | --- | --- | --- | --- | --- |
| relative error of `ndtri` | 1.5e-16 | 1.0e-15 | 2.7e-14 | 2.4e-13 | 1.4e-12 | 1.8e-11 | 1.13e-9 |

`erfcinv(1 + 1e-6)` is off by 1.8e-11. The `erfinv` branch below 0.01 uses a series and is fine. Fix: in `|p - 1/2| < 0.25` form the residual as `0.5 erf(x / sqrt 2) - (p - 1/2)` (`p - 1/2` is exact, `erf` of a small argument keeps relative accuracy).

### F23 `det` is `sign * exp(logabsdet)`

Severity: silent inaccuracy. `numerics/linalg/basics.ts:129`.

The relative error is about `|log det| eps`, so it grows with the size of the determinant.

```ts
det(2 I_50) / 2 ** 50 - 1        // -3.5e-14
det([[2, 0], [0, 2]])            // 4 (exact here; the 2 x 2 case happens to round right)
```

`degenerate.test.ts` checks `det(c I_3)` to 1e-12, which this passes. Fix: take the product of the pivots with a running power-of-two scale (frexp), and use `exp(logabsdet)` only when the product would overflow.

### F24 Tensor `sum` accumulates left to right

Severity: silent inaccuracy. `tensor/_cpu/reduce.ts:36-45` (and the strided branches).

```ts
sum(full([1e7], 0.1)) - 1e6          // -1.6e-4   (relative 1.6e-10)
pairwiseSum(...) - 1e6               // 0         (base/numbers.ts, exists, unused by the tensor op)
mean(full([1e7], 0.1)) - 0.1         // -1.6e-11
cumsum(full([1e6], 0.1))[last] - 1e5 // 1.3e-6
```

The comment in `reduce.ts` says sums are bit-identical to the strided walk on purpose. `numpy.sum` is pairwise. Fix: blocked pairwise accumulation (blocks of 128 as numpy) in the contiguous branches; keep the strided walk in the same order within a block so the two paths still agree.

### F25 `d logNdtr` loses digits in the far tail

Severity: silent inaccuracy. `numerics/special/normal.ts:30-32`.

The derivative is `exp(-x^2/2 - log sqrt(2 pi) - logNdtr(x))`, a difference of two numbers near `-x^2/2`.

| x              | -40     | -1e3    | -1e5   |
| -------------- | ------- | ------- | ------ |
| relative error | 1.4e-13 | 1.6e-10 | 1.3e-6 |

Fix: `sqrt(2/pi) / erfcx(-x / sqrt 2)` (already used inside `ndtri`'s tail iteration); it measured at 1e-15 at every point above.

### F26 `gammaincc(a, x)` for small a: relative error up to 1e-6

Severity: silent inaccuracy. `numerics/special/_incomplete.ts:178-186`.

For `x <= 1 || x <= a` it returns `-expm1(log P)`. With `a = 1e-10` the log P is `a log x - x - lgamma(a) - log a + log(sum)`, and `lgamma(a)` and `log a` (both about 23) cancel with an absolute error of 2.5e-15.

```ts
gammaincc(1e-10, 1e-13) // 2.9356388388177656e-9   true 2.9356390501013525e-9   rel 7.2e-8
gammaincc(1e-10, 1e-10) // 2.2448656242068374e-9   true 2.244863524002411e-9    rel 9.4e-7
gammaincc(1e-10, 1) // rel 2.3e-5
gammaincc(1e-3, 1) // rel 8.4e-13
```

`logGammaincc` inherits it (up to 5e-8 on the log). Fix: `Gamma(a) P(a, x)` through `lgamma1p(a)` (`log Gamma(1 + a)`, already in `_kernels.ts`) so the pair does not cancel: `log P = a log x - x - lgamma1p(a) + log(sum)`.

### F27 `betainc` in the deep tail for b >= 1e4, and by the complement for tiny b

Severity: silent inaccuracy. `numerics/special/_incomplete.ts:55-70` (`betaPrefix`, the Stirling branch at `STIRLING_BETA = 10000`), `:388-410` (`betaDual`).

```ts
betainc(30, 1e4, 1e-8) // 3.937052091241495e-153    true 3.9370520926169859e-153   rel 3.5e-10 (b = 9999 gives 1.2e-13)
betainc(2, 1e-5, 0.75) // 6.3629514907e-6           true 6.3629514924e-6           rel 2.7e-10
```

Cause of the first: `u = x s / a - 1 = -0.9999967`, then `log1p(u)`; the relative error of `1 + u` (3e-6) is `eps / 3e-6`, times `a`. Fix: for `u < -1/2` use `log(x s / a)` instead of `log1p(u)`; the same holds in `gammaPrefix` for `a >= 1000` and `x << a`. The second is `1 - w` with `w ~ 1`; use both `betainc` and its complement and take the smaller.

Of 928 grid points 61 exceeded 3e-14; apart from these two the worst was 9.3e-11 (a = 0.5, b = 1e-5, x = 0.75, the same complement effect).

### F28 Smaller special-function losses

Severity: silent inaccuracy. Each was measured against mpmath.
- `gamma(x)` for `x` in 60 to 171.5: 1e-13 (worst 1.03e-13 at 171.6), because `t = z + 7.5` rounds and the exponent `z + 1/2` multiplies it. `beta` inherits 1e-13 at `a` near 100 to 170, and `binom(n, k)` for `k >= 60` uses `1 / ((n + 1) beta)` at 5e-14 (`binom(1000, 100)` 5.2e-14, `binom(1000, 500)` 5.9e-14). `gamma` at integers is exact (factorials); `lgamma` is at 1.6e-14 on [0.5, 10) and 2e-16 above 30. `kernels.ts:282-298`.
- `lambertW` near the branch point `-1/e`: relative 3e-10 at `x + 1/e = 1e-16` (the cancellation `x e + 1` costs 16 digits; use a double-double `1/e`). `kernels.ts:531`.
- `iv`, `ive` for `x <= 1e-6`: relative 6.9e-9 at `(v = 1.5, x = 1.8e-8)`, 1.5e-9 at 1e-7, 7e-11 at 1e-6, 4e-13 at 1e-4 (the value comes from the Wronskian of the K continued fraction, which loses a digit per decade). Use the power series `(x/2)^v / Gamma(v + 1) sum (x^2/4)^k / (k! (v + 1)_k)` for `x < 2 sqrt(v + 1)`. `logIv(0, 1e-8)` returns `3.4e-16` for `2.5e-17` (the log of `1 + 2.5e-17`); use `log1p` of the series. `_bessel.ts:201-232`.
- `jv`, `yv` at large order: error relative to the amplitude `sqrt(2 / (pi x))` is 2.2e-11 (`jv`) and 8.6e-10 (`yv`) at `(v = 100, x = 1e4)`; elsewhere 1e-12 or better up to `x = 1e3`. `x = 1e4` is just below the Hankel switch `30 + (v + 1)^2 = 10231`, so the Steed continued fraction runs about `x` iterations and accumulates error (suspected; the error grows with x between 1e3 and 1e4). `_bessel.ts:273-`.
- `owensT(h, a)` for `h = 20`: relative errors of 1.6e-8 (a = 0.1), 6e-3 (a = 1), 0.29 (a = 100); the values are 1e-89 and the result saturates at `1.3768e-89` for every `a >= 0.5` (the quadrature panel). `h <= 10` is at 1e-14. `_misc.ts:216-229`.
- Absolute-only accuracy at zeros: `digamma` near 1.4616321449683623 (abs 3.8e-16, relative 3), `lgamma` at the negative zeros -2.457..., -2.747... (abs 2e-15), `expi` near 0.3725 (abs 6e-17), `ci` near 0.6165. scipy has the same for `lgamma`; `digamma` has a Taylor series about its root in scipy.

### F29 Root finders: absolute `xtol` default and no argument validation

Severity: fragile. `numerics/roots/scalar-algorithms.ts:283`, `:348`, `:465` (`xtol = 2e-12`, as scipy).

```ts
brentq((x) => x - 1e-15, 0, 1).root // 0      (flag 'converged', 2 iterations)
bisect((x) => x - 1e-15, 0, 1).root // 1.8e-12
ridder((x) => x - 1e-15, 0, 1).root // 1.0e-12
toms748((x) => x - 1e-15, 0, 1).root // 1e-15  (exact; the other three are not)
ridder((x) => (x - 0.5) * 1e300 * 1e300, 0, 1) // THROWS "f(NaN) is NaN" (f(0) = -Infinity); bisect, brentq and toms748 return 0.5
bisect(f, a, b, { xtol: -1 }) // accepted; 100 iterations then "maximum iterations"
newton(() => NaN, 0, { fprime: () => 1 }) // runs 50 iterations and reports 'maximum iterations', root NaN
```

Same as scipy, but a root below 1e-11 is returned with 100% error and flag `converged`. Fix: document it in the TSDoc of the four bracketing methods, validate `xtol >= 0` and `rtol >= 0`, give `newton` a distinct flag for a non-finite f, and consider `xtol` defaulting to `0` with a relative-only mode.

### F30 `kahanSum`, `pairwiseSum`, `meanOf` overflow in a partial sum; `logSumExpOf` near zero

Severity: fragile. `base/numbers.ts:103-125`, `:128-150`, `:195-205`.

```ts
kahanSum([1e308, 1e308, -1e308]) // Infinity    true 1e308 (partial sum overflows; numpy gives inf too)
meanOf([1e308, 1e308]) // Infinity    true 1e308
logSumExpOf([0, -40]) // 0           true 4.248354255291589e-18 (absolute 1e-16, relative 1)
```

The same absolute-only accuracy appears in the tensor `logsumexp` (`_cpu/reduce.ts` fused loop). `softmaxOf([-Infinity, -Infinity])` is `[NaN, NaN]` (numpy gives NaN too). Fix, if wanted: `m + log1p(sum of exp(x_i - m) over the others)`, and scale the mean by a power of two.

### F31 `gaussLegendre` is O(n^3) and not exactly symmetric

Severity: performance. `numerics/quadrature/gauss.ts:60-100` (Golub-Welsch through the dense `eigh`, then three unguarded Newton steps).

| n                                | 20      | 101     | 500     | 1000    |
| -------------------------------- | ------- | ------- | ------- | ------- |
| time                             | 3 ms    | 47 ms   | 1.0 s   | 10.6 s  |
| max asymmetry of nodes / weights | 8.9e-16 | 2.3e-15 | 2.0e-14 | 5.0e-13 |

scipy's `roots_legendre(1000)` takes about a millisecond. The weights come out positive with the right sum to 3e-15 at every n tried. Accuracy against mpmath: nodes 1e-16 absolute (n up to 80), weights 2e-14 (n = 40); `gaussHermite` 3e-13 (n = 80), `gaussLaguerre` 4e-13 (n = 80) relative, including weights down to 1e-67.
The reported "zeros under an x64 emulator for n >= 6" could **not** be reproduced here (arm64). The code has no platform-sensitive primitive except `Math.hypot`/`sqrt` in the QL step and no convergence test or guard in the Newton polish (`if (dp !== 0)`; a node that leaves (-1, 1) would give a negative or NaN weight, not a zero); I could not run an emulator, so this stays unexplained.
Fix: Newton from the Tricomi/asymptotic starting guesses (O(n^2) with the recurrence, no eigenproblem) or Glaser-Liu-Rokhlin / Bogaert for n > 100; enforce `x[n-1-i] = -x[i]` and equal weights by computing half.

### F32 Tensor `diagonal` and `trace` are O(n^2)

Severity: performance. `tensor/ops/linear.ts:353-365` (two `moveaxis` copies, a reshape and a `take` with an index list).

| n                             | 10      | 50      | 100     | 200    | 400     |
| ----------------------------- | ------- | ------- | ------- | ------ | ------- |
| `diagonal(A)`                 | 3.1 us  | 24 us   | 95 us   | 363 us | 1479 us |
| direct loop over the diagonal | 0.06 us | 0.31 us | 0.60 us | 1.2 us | 2.4 us  |

Everything built on `diagPart` pays it: `choleskyLogdet` is 95 us at n = 100 (the Cholesky itself is 241 us; the whole logdet of a given factor costs 184 us), `trace`, the batched solves'
`diagEmbed` round trips. Fix: skip the `moveaxis` when the axes are the last two (`reshape` is free), and read with a stride instead of `take`.

### F33 `solveTridiagonal`, `solveBanded`, `solveToeplitz` build the dense matrix and run LU

Severity: performance. `numerics/linalg/structured.ts:150-215`.

| n                                      | 2       | 10      | 20      | 50     | 100    | 200     |
| -------------------------------------- | ------- | ------- | ------- | ------ | ------ | ------- |
| `solveTridiagonal`                     | 4.3 us  | 13.3 us | 21.9 us | 120 us | 638 us | 3989 us |
| Thomas algorithm, plain loop (scratch) | 0.03 us | 0.8 us  | 0.9 us  | 1.5 us | 1.8 us | 3.2 us  |
| ratio                                  | 140     | 17      | 24      | 80     | 350    | 1250    |

The answer is right (LU with partial pivoting is stable where Thomas without pivoting is not, so the dense route is safe but O(n^3) and O(n^2) memory). `solveToeplitz` is the same (`solve(toeplitz(c, r), b)`; Levinson is O(n^2)). `kroneckerSolve` is the one that exploits its structure (two small solves instead of one of size `mn`).
Fix: a banded LU with partial pivoting (LAPACK `gbsv`: O(n bw^2)), differentiable through the same custom rules as `solve` (the adjoint of a banded solve is a banded solve of the transpose).

### F34 `matmul(A, v)` is 4 times slower than the `dgemv` kernel, and slower than `matmul(A, v[:, None])`

Severity: performance. `tensor/ops/linear.ts` (`matmul`), `_cpu` matmul kernel.

| n                          | 20     | 50      | 100                           | 200     |
| -------------------------- | ------ | ------- | ----------------------------- | ------- |
| `matmul(A [n,n], v [n])`   | 2.3 us | 11.1 us | 41.4 us (62.5 in another run) | 161 us  |
| `matmul(A, v as [n,1])`    |        |         | 40.3 us                       |         |
| `matmul(v as [1,n], A)`    |        |         | 12.5 us                       |         |
| `dgemv` kernel (`blas.ts`) | 0.7 us | 2.8 us  | 10.4 us                       | 40.6 us |

`[n,n] @ [n,n]` runs at the same speed as `dgemm` (1.7 Gflop/s), so the matrix route is as good as a scalar JS loop gets; the vector route is not. A row-dot loop (as `dgemv` does) is 4 times faster, and `[1,n] @ [n,n]` being 3 times faster than `[n,n] @ [n,1]` says the kernel walks A by columns for a single right-hand side.
Fix: in the CPU backend, dispatch `[.., n, k] @ [k]` and `[.., n, k] @ [k, 1]` to the row-dot loop.

### F35 `choleskyUpdate` and `choleskyDowndate` do not validate shapes

Severity: API. `numerics/linalg/cholesky.ts:205-225` (`rankOne`).

```ts
choleskyUpdate(
  [
    [2, 0],
    [1, 1],
  ],
  [1],
) // [[2.236, 0], [0.894, 1]]   a length-1 x is padded with 0 (`?? 0`)
choleskyUpdate(
  [
    [2, 0],
    [1, 1],
  ],
  [1, 1, 1],
) // the third entry is ignored
```

Also `n = factor.shape[0]` is read without checking squareness, and `x * x` overflows for `|x| > 1e154`. Fix: `squareSize` on `l`, throw `shape` when `x.length !== n`.

### F36 `cond(A, 1)`, `cond(A, Infinity)` throw for a singular matrix

Severity: API. `numerics/linalg/basics.ts:213-223`.

```ts
cond(
  [
    [1, 2],
    [2, 4],
  ],
  2,
) // Infinity
cond(
  [
    [1, 2],
    [2, 4],
  ],
  1,
) // THROWS "solve: matrix is singular"   (numpy returns inf)
```

Fix: catch the singular error and return `Infinity`.

### F37 Missing validation in the plain-array helpers

Severity: API.
- `blas.ts`: `ddot([1,2,3],[1,2])` is 5 (no length check), `daxpy` ditto; documented "same length" but not checked.
- `interpolate/grid.ts` `interp([1.5], [3, 1, 2], [30, 10, 20])` gives 30 with no error (numpy does not check either; `cubicSpline` does, and says "strictly increasing"). Also `interp([0.5e308], [-1e308, 1e308], [0, 1])` is 0, true 0.75 (`xp[i+1] - xp[i]` overflows).
- `expm(zeros([0, 0]))` throws the internal "max: cannot reduce a zero-length axis" instead of returning the empty matrix (`inv`, `eigh`, `svd`, `det` all handle the empty matrix).
- `quantileOf`, `varianceOf`, `kahanSum` etc. read missing entries as 0 (`?? 0`) rather than failing, which hides a length mismatch.

### F38 `xlogy(0, NaN)` is 0 and `grad(norm)(0)` is NaN

Severity: API. `numerics/special/logistic.ts:165-182`, `linalg/basics.ts` (euclidean norm).

`xlogy(0, NaN)` returns 0; scipy returns NaN (a NaN y should not be swallowed). The gradient of `norm` at the zero vector is `[NaN, NaN]`; a subgradient 0 is the usual choice (PyTorch, JAX return 0). The derivative rules of `eigh` and `svd` give NaN at repeated eigenvalues (documented).

---

## 3. What is solid

Worst relative error measured per function family (grid sizes in brackets). "abs" means the error scaled by the function's scale where relative error is meaningless.

| Family                                                                      | Worst error                                                                                                                                        | Grid and notes                                                                                                                         |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `erf`                                                                       | 7.6e-16                                                                                                                                            | [-6, 6], tiny arguments 1e-300 to 1 (310 pts)                                                                                          |
| `erfc`                                                                      | 5.3e-15                                                                                                                                            | [-6, 27] including the underflow edge, `                                                                                               | x                                                                                                                                    | < 1.5` series switch at 0.5 (364) |
| `erfcx`                                                                     | 2.2e-15                                                                                                                                            | [-26, 26] and 1 to 1e150 (252)                                                                                                         |
| `ndtr`                                                                      | 2.0e-15                                                                                                                                            | [-39, 10] and to -1e10 (255)                                                                                                           |
| `logNdtr`                                                                   | 2.2e-15                                                                                                                                            | [-40, 40], -1e3 to -1e100, 1e-20 (338; first run's 1e241 was my reference losing digits at 80 digits, not the code)                    |
| `erfinv`                                                                    | 3.3e-15                                                                                                                                            | `                                                                                                                                      | y                                                                                                                                    | `from 1e-300 to`1 - 2^-53` (182)  |
| `erfcinv`                                                                   | 3.2e-15 away from 1; 1.8e-11 at `1 + 1e-6` (F22)                                                                                                   | (139)                                                                                                                                  |
| `ndtri`                                                                     | 1.5e-16 beyond 0.1 from 1/2, tails to 1e-320 fine; near 1/2 see F22                                                                                | (239)                                                                                                                                  |
| `lgamma`                                                                    | 1.6e-14 on [0.5, 10); 2e-16 on [30, 1e300]                                                                                                         | abs 2e-15 at the negative zeros; F16 for subnormals (748)                                                                              |
| `gamma`                                                                     | 5.7e-15 on [0.5, 30]; 4e-14 on [-30, 0.5]; 1e-13 on (60, 171.5)                                                                                    | exact at integers (815)                                                                                                                |
| `digamma`                                                                   | 4e-14 relative (3.8e-16 abs at the root 1.4616...)                                                                                                 | [-30, 30] and to 1e300 (725)                                                                                                           |
| `polygamma` n = 1                                                           | 4.7e-16                                                                                                                                            | x from 1e-300 to 1e150; n = 2, 3, 5 at 6e-16 for x <= 1e100 and positive x (285 each)                                                  |
| `hurwitzZeta`, `zeta`                                                       | 8.8e-16, 1.7e-16                                                                                                                                   | s from 1 + 1e-15 to 1e10, q from 1e-10 to 1e10 (121, 12)                                                                               |
| `expn`                                                                      | 5e-15                                                                                                                                              | n = 1 to 50, x 1e-300 to 800 (108)                                                                                                     |
| `expi`                                                                      | 1.2e-16                                                                                                                                            | to 700; F17 above (31)                                                                                                                 |
| `lbeta`                                                                     | 1.5e-14                                                                                                                                            | a from 1e-300 to 1e300, b to 1e200 (154)                                                                                               |
| `lbinom`                                                                    | 4e-15 abs                                                                                                                                          | exact 0 at k = 0 is off by 1e-15                                                                                                       |
| `gammainc`, `gammaincc`                                                     | 1.4e-12 for a in [100, 1000), 2e-13 for a >= 1000, 1e-13 below; F26 for tiny a                                                                     | (268, 272), tails to 1e-300                                                                                                            |
| `logGammainc(c)`                                                            | same; finite where the value underflows                                                                                                            | (268, 272)                                                                                                                             |
| `betainc`                                                                   | 9.3e-11 apart from F27; 3.5e-10 worst                                                                                                              | a, b from 1e-5 to 1e4 (928)                                                                                                            |
| `gammaincinv`, `gammainccinv`                                               | 5e-13 implied relative error except F08                                                                                                            | a 1e-3 to 1e5, p 1e-300 to 1 - 1e-15 (252)                                                                                             |
| `betaincinv`                                                                | 1e-11 except F02                                                                                                                                   | 686 points                                                                                                                             |
| `stdtr`                                                                     | 2.8e-13                                                                                                                                            | df 0.1 to 1e8, t to 1e10 (63)                                                                                                          |
| `kv`, `kve`                                                                 | 9.4e-15                                                                                                                                            | v to 100, x 1e-8 to 1e5 (530, 570)                                                                                                     |
| `jv`, `yv`                                                                  | 1e-12 amplitude-relative for x <= 1e3; negative orders 1.3e-14                                                                                     | F28 above 3e3 at v = 100 (1260 each)                                                                                                   |
| `ellipk`, `ellipe`, `ellipkinc`, `ellipeinc`                                | 1.1e-15                                                                                                                                            | m from -1e10 to `1 - 2^-53` (125 total)                                                                                                |
| `dawsn`                                                                     | 8e-16; `sici`, `fresnel` 3e-16; `kolmogorov` 2e-16                                                                                                 | to 1e300 / 1e10                                                                                                                        |
| logistic family                                                             | at 1e-16                                                                                                                                           | `log1mexp`, `softplus`, `logSigmoid`, `logaddexp`, `expit`, `logit` at `+-1000`, `-745`, `1e-300`; entropy terms; `T.expm1`, `T.log1p` |
| derivative rules                                                            | 1e-15                                                                                                                                              | `lgamma`, `digamma`, `ndtri`, `erfcx`, `erfinv`, `softplus`, `log1mexp`, `expit` against closed forms; F25 is the exception            |
| Gauss rules                                                                 | nodes 2e-16; weights 2e-14 (Legendre n = 40), 3e-13 (Hermite n = 80), 4e-13 (Laguerre n = 80)                                                      | against mpmath `gauss_quadrature`; weight sums to 3e-15 up to n = 1000                                                                 |
| LU `solve`, `inv`                                                           | backward error 3e-16 on every family; forward error below `cond x 5e-18` on Hilbert (inv 8.2e-9 at cond 1.5e10), Vandermonde 12 (5.7e-9 at 8.8e8)  | graded matrix cond 2.9e25: 6.8e-15                                                                                                     |
| `cholesky`                                                                  | reconstruction 1e-16; forward error 3e-13 on Hilbert 8, 7.7e-11 on Hilbert 10 (cond 1.6e13), exact on Pascal                                       | `choleskyJitter` returned jitter 0 on every PD case                                                                                    |
| `svd`, Jacobi                                                               | reconstruction 3.1e-15, orthogonality 4.4e-16, relative accuracy of small singular values 4.5e-14 on the graded matrix (GK 1e3 there, as expected) | scaled 1e-300 to 1e300 as well; 6 x 6 to 20 x 20                                                                                       |
| `svd`, Golub-Kahan                                                          | reconstruction 2.9e-15, orthogonality 2.9e-15                                                                                                      |                                                                                                                                        |
| `eigh` QL, Jacobi                                                           | absolute error 3.3e-16 `                                                                                                                           | A                                                                                                                                      | ` and 5.5e-15; relative accuracy of tiny eigenvalues is not promised by QL (6.4 relative on the graded matrix, 2.3e-1 on Hilbert 12) | Wilkinson 21 at 1.1e-14 relative  |
| `qr`, `lstsq`, `pinv`, `nullSpace`                                          | rank-deficient and underdetermined cases return the minimum norm solution (`[1, 1]` for `[[1,1],[1,1],[1,1]]`)                                     |                                                                                                                                        |
| `expm`                                                                      | 2.7e-15 at norm 100 (diag), 2.2e-14 absolute on a rotation of angle 1000, exact on a nilpotent with 1e8 entries                                    |                                                                                                                                        |
| `solveTridiagonal` (pivoting cases), `solveToeplitz` (zero leading element) | correct                                                                                                                                            | through dense LU                                                                                                                       |
| FFT                                                                         | 6e-16 relative to `                                                                                                                                | X                                                                                                                                      | ` at n = 997 (Bluestein), 1e5 points in 8 ms                                                                                         |                                   |
| `quad` (smooth, infinite ranges)                                            | 1e-15                                                                                                                                              | `tanhSinh` on endpoint singularities 1e-15                                                                                             |
| `bisect`, `brentq`, `toms748`                                               | robust on sign errors, NaN, swapped and infinite brackets, endpoint roots, discontinuities, `(x - 1)^3`                                            | see F29 for tolerances                                                                                                                 |
| `kahanSum`, `pairwiseSum`                                                   | exact on `1e7 x 0.1` where the tensor sum is 1.6e-10 off                                                                                           |                                                                                                                                        |
| `norm` (p = 2, fro)                                                         | scaled, correct at 1e-200 and 1e200                                                                                                                | F12 for other p                                                                                                                        |
| performance                                                                 | `inv(400)` 165 ms, `eigh(400)` 0.5 s, `svd(400)` 1.6 s, `cholesky(400)` 14 ms, `fft(65536)` 8 ms                                                   |                                                                                                                                        |

---

## 4. Test gaps

- **Tests that pin scipy's value where scipy is wrong.** `special/limits.test.ts` has `['lgamma', [5e-324], INF]` (the true value is 744.44). The suite is parity-driven, which is the owner's stated target, but a comment on those rows ("scipy bug, kept for parity") would stop a future fixer from "fixing" the test.
- **No relative-error map over the tails for the inverses.** `betaincinv`, `gammaincinv`, `stdtrit` have grids of ordinary p; none of p = `1 - 1e-10`, `1 - 1e-15`, `1e-300` with skewed parameters, which is where F02, F08, F13 sit.
- **No test of the same input scaled** for the Jacobi `eigh` method (the SVD and default QL are tested at 1e-310 to 1e300 in `degenerate.test.ts`), `householderReflector`, `norm(x, p)` for `p != 2`, `cholesky` with entries above 1e154, or `powerToOrtho` below 1e-14.
- **`isPositiveDefinite`/`isSymmetric` are tested at unit scale only** (`edge.test.ts` 738-743).
- **`quad` is tested to its default tolerance** on smooth and mildly singular integrands; no test with `epsabs = 1e-12` on an endpoint singularity, with a peak narrower than the first node spacing, or one that checks `converged` against the true error.
- **`fsolve` has no test with a rescaled problem**, and the bracketing root finders none with a root below 1e-11.
- **`quantileOf`** is tested with finite data; no `Infinity`, `-0`, or one-element case.
- **Special functions at subnormal and near-overflow arguments** beyond `limits.test.ts` (`lambertW(5e307)`, `expi(710)`, `hurwitzZeta(2, 1e200)`, `beta(170, 1e-5)`, `polygamma(n >= 8, x < 0)` are absent).
- **Derivative rules** are checked by `checkPrimitive` at moderate arguments; none in the far tail (F25) or at the arguments where an overflow could occur.
- **Bit-level hashes**: I found no test in `numerics`, `tensor` or `base` that hashes raw bits (a search for `createHash`, `fnv`, `BigUint64Array`), so the x64/arm64 last-bit differences of `Math.pow`, `exp`, `sin` should not break a bit-exact assertion there; functions that go through `q ** -s` (`hurwitzZeta`), `t ** half` (`gamma`) and the FFT twiddles (`Math.cos(2 pi k / n)`) will differ in the last bit across platforms, so any `toBe(<exact double>)` on them is at risk. I did not audit the other 28 domains for that.

---

## 5. Improvements

Beyond the bugs:

**Special functions.** Riemann zeta for `s < 1` (and complex `s`) by the functional equation (`zeta(0.5)`, `zeta(-1)` are NaN, scipy returns values); `hyp2f1`, `hyp1f1`, `hyp0f1` (the `hypergeometric` TODO in `structure.md` is the largest missing family); `erfi`, `wofz` (Faddeeva), `gammasgn`, `loggamma` for complex, `poch`, `comb(exact)`, `airy`, spherical Bessel, Struve, the `-1` branch of `lambertW`, `ellipkm1(1 - m)` (for m near 1 the argument `1 - m` is where the information is), `expm1c`/`exprel`, `boxcox`. Lower `STIRLING_GAMMA` (1000) and `STIRLING_BETA` (10000) to about 30 and 100: the prefix by `log1pmx` is accurate and the direct form loses `a eps` (1e-12 at a = 1000). Give `digamma` a Taylor series about its root. Make `iv` use its power series for small x (F28). Add a `special.accuracy.test.ts` that carries a table of mpmath values for each family above on a log grid with a stated relative tolerance (the grids in this review are 3 to 15 minutes of mpmath each and can be generated once and committed as fixtures; the oracle's `uv` groups already include sympy, which brings mpmath).

**Linear algebra.** A reciprocal condition estimate for `solve`, `inv`, `cholesky` (LAPACK `gecon`/`pocon`): `inv([[1,1],[1,1+2.2e-16]])` returns entries of 4.5e15 with no warning, where numpy/scipy warn (`LinAlgWarning`). Return rank, residuals and singular values from `lstsq` (numpy does). A pivoted Cholesky (rank revealing, for kernel and covariance matrices) and column-pivoted QR; `ldl` for symmetric indefinite; generalised `eigh(A, B)`; balancing in `eig` (scipy balances first); `eigvalsh` without vectors should be O(n^2) on the tridiagonal (it runs the vector version). `sqrtm`/`logm` of symmetric input through `eigh`. `choleskyJitter`: also accept an `absolute` mode (the current rung is relative to the mean diagonal and so is 1e-10 times a subnormal for a subnormal matrix; harmless but surprising) and report each rung tried.

**About the interior-point NaN with a worth of 2.7e-310** (the report that started this): `choleskyJitter` itself behaved on every subnormal case I ran (`diag(2.7e-310, 1)` factors with jitter 0 and `l11 = 1.64e-155`; the rank-1 subnormal matrix takes rung 2.7e-320 and gives a finite factor). The `Infinity` appears one step later: `choSolve(L, b)` divides by `l11` twice, `1 / 2.7e-310 = 3.7e309`, which overflows (`choSolve(cholesky(diag(2.7e-310, 1)), [1, 1])` is `[Infinity, 1]`), and `Infinity * 0` downstream is NaN. A pivot below `sqrt(realmin)` is an effectively singular matrix; the jitter ladder could treat `d < eps * scale` as a failure (it now treats only `d <= 0`).

**Quadrature.** qags-style extrapolation, `qawc` (Cauchy principal value), `qawo`/`qawf` (oscillatory and Fourier), Clenshaw-Curtis and Gauss-Lobatto/Radau rules, Gauss-Legendre by Bogaert (F31), a `nquad` that reports the error per level.

**Roots.** A relative-only mode and a `bracket` search (`scipy.optimize.root_scalar(bracket=...)`/`bracket_root`), Aitken-accelerated `fixedPoint` (it has `xtol = 1e-8` absolute, `systems.ts:465`), a convergence flag that distinguishes "step small" from "residual small".

**Structure and naming.** Local copies of generic numerics exist outside `numerics`, against the standing rule: `explain/valuation.ts:487 logBeta`, `trees/hoeffding.ts:105 normalCdf` (A&S 26.2.17, 1e-7, documented for ranking splits), `text/subword/unigram.ts:318 digamma` (HF's, 1e-9, for parity), `probprog/inference/ep-multistart.ts:251 logSumExp` (`Math.max(...xs)`, NaN for all `-Infinity`, spread crashes at about 1e5 elements), `message-passing/operators/links/_multiclass-scores.ts:26 logSumExp` (a NaN is silently skipped), `pgm/learning/gmm-hmm.ts:82 logsumexp`, `pgm/learning/io-hmm.ts:46 softmax`, `probprog/validation/references/special.ts` (kept for independence, documented). Fold the first, fourth, fifth and sixth into `logSumExpOf`/`lbeta`; the others have a reason on record.
`numerics/special/index.ts` exports tensor-level wrappers and `_kernels.ts` the scalar kernels; a public `omai-engine/numerics/special/scalar` namespace would let the `message-passing` and `stats` code call kernels without a tensor round trip (about 0.5 us) and would put the scalar functions under the TSDoc check.
Several partial derivatives are central finite differences (`special()` with `null`: the order derivatives of `iv`, `kv`, `jv`, `yv`, the `ellip*` modulus partials, the `*Da`/`*Db` second-derivative kernels, `kolmogorovPdf`, `smirnov`; step `1e-6 max(1, |x|)`, 1e-8 to 1e-10 accuracy): fine as stated, but a function whose argument crosses a domain edge inside the step (`iv` order near 0, `ellipkinc` near `m = 1`) returns garbage; clamp the step to the domain.

---

## 6. Structure-aware routes and typed matrices

The owner's questions: can linear algebra exploit structure transparently, and should vectors and matrices be identifiable in the type system (thin `Tensor1D`/`Tensor2D` wrappers, or a `structure` tag: diagonal, symmetric, triangular, orthogonal)?

### 6.1 Today

**Routines that accept or exploit structure**

| Structure                                                        | Route                                                                                              | Notes                                                                                                                                                                                                                                                                        |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| triangular                                                       | `solveTriangular`, `invTriangular`, `triangularSolve` (the primitive)                              | substitution, O(n^2) per right-hand side; only the chosen triangle is read (junk above is ignored: `solveTriangular([[2, 99], [1, 1]], [2, 3], {lower: true})` is `[1, 2]`); an exact zero on the diagonal throws, a tiny one does not; transposed and unit-diagonal options |
| SPD                                                              | `cholesky`, `choSolve`, `choFactor`, `choleskyLogdet`, `choleskyUpdate/Downdate`, `choleskyJitter` | the caller factors once and keeps `L`; there is no `solveSpd`, no `assume` option on `solve`/`inv`/`slogdet`; `inv(A)` is `solve(A, I)` through LU, `det`/`slogdet` always through LU; `isPositiveDefinite` tests symmetry then tries a Cholesky                             |
| symmetric                                                        | `eigh`, `eigvalsh`, `funmSymmetric`, `sym()`                                                       | tridiagonalisation + QL (or Jacobi); the whole `eigh` family reads the symmetric part                                                                                                                                                                                        |
| orthogonal                                                       | none                                                                                               | no `Q^T` instead of `inv(Q)`; `qr` returns Q dense; `haarOrthogonal`, `orth` return dense                                                                                                                                                                                    |
| diagonal                                                         | none                                                                                               | `diagEmbed` builds a dense matrix; `solve(diag, b)` runs a full LU (measured 490 us at n = 100 against 0.7 us for `b / d`)                                                                                                                                                   |
| banded, tridiagonal, Toeplitz, circulant, Hankel, block diagonal | helpers that build the dense matrix                                                                | `solveTridiagonal`, `solveBanded`, `solveToeplitz` build dense and call `solve` (F33); `circulant` could use the FFT                                                                                                                                                         |
| Kronecker                                                        | `kroneckerSolve`                                                                                   | real structure route: `(A kron B) x = c` by two small solves                                                                                                                                                                                                                 |
| sparse                                                           | `numerics/sparse` (CSR, CG, GMRES, ...)                                                            | a separate representation; not reached from `solve`                                                                                                                                                                                                                          |
| low rank                                                         | `lowRankApproximation`, `randomizedSvd`                                                            | produce dense output                                                                                                                                                                                                                                                         |

**Is symmetric input checked, symmetrised or trusted?** `cholesky` and `eigh` symmetrise silently (copy and `0.5 (a + a^T)`, 90 us at n = 200, 5% of a Cholesky). They answer for the symmetric part, not for the lower triangle as numpy and LAPACK do:

```ts
cholesky([
  [4, 2],
  [0, 3],
]) // [[2, 0], [0.5, 1.658]]   factor of [[4, 1], [1, 3]]; numpy reads the lower triangle: [[2, 0], [0, 1.732]]
eigh([
  [1, 2],
  [0, 1],
]).eigenvalues // [2.2e-16, 2]            (symmetric part [[1, 1], [1, 1]]); the eigenvalues of the matrix are [1, 1]
cholesky([
  [2, 1],
  [5, 2],
]) // THROWS "not positive definite" (the symmetric part [[2, 3], [3, 2]] is not; the message does not say the input was asymmetric)
```

`solve`, `slogdet`, `inv` read the matrix as a general one. `choSolve` trusts that `l` is lower triangular and reads only the lower triangle. Nothing warns about asymmetry, and the documented behaviour ("of its symmetric part") is consistent but is a different contract from numpy's and is silent on, say, a `Sigma` that has drifted by 1e-3.

**Vectors versus matrices.** `blas.ts` (`ddot`, `dnrm2`, `daxpy`, `dgemv`, `dgemm`, `dscal`, `idamax`, `dasum`) works on plain `ArrayLike<number>`/row-major arrays with explicit dimensions and no length checks (F37); the Krylov, Lanczos and root-finding code uses it. The tensor ops (`matmul`, `solve`) treat rank to mean vector or matrix: a 1-D right-hand side is a vector, `norm` of a 1-D tensor is a vector norm and of a 2-D tensor a matrix norm (a `[n, 1]` column therefore gets `fro` by default, and `norm(col, 1)` is the maximum column sum, not the sum of absolute values). This is workable, but note F34: the 1-D route through `matmul` is the slow one.

**Where a dense general route is used for structured input.** `inv(spd)` and `solve(spd, b)` use LU although Cholesky is half the work at the kernel level; `slogdet(spd)` uses LU; every banded, tridiagonal and Toeplitz solver; `solve(diagonal)`; `cond(A, 1)` forms the inverse; `eigvalsh` computes vectors. Callers already choose: at least 20 files outside `numerics` call `choSolve`/`solveTriangular`, and at least 30 call `solve`, 20 `inv`, 15 `slogdet` (some of those matrices are SPD covariances; I did not audit each).

### 6.2 Measurements

arm64, Node 24, tensor API (so including the validation, the copies and the autodiff wrapper), microseconds per call, median of five. "kernel" is the bare Float64Array kernel (`_kernels.ts`) without the wrapper.

_Solve, one right-hand side_

| n   | LU `solve` (general) | LU `solve` (SPD input) | `cholesky` + `choSolve` (factor each time) | `choSolve` with `L` given | `solveTriangular` | diagonal (`b / d`) |
| --- | -------------------- | ---------------------- | ------------------------------------------ | ------------------------- | ----------------- | ------------------ |
| 2   | 1.8                  | 1.7                    | 3.2                                        | 2.4                       | 1.3               | 0.1                |
| 5   | 3.0                  | 3.0                    | 6.2                                        | 3.7                       | 1.7               | 0.1                |
| 10  | 6.6                  | 6.1                    | 9.5                                        | 6.4                       | 3.4               | 0.6                |
| 20  | 11.8                 | 11.2                   | 12.5                                       | 6.4                       | 3.5               | 0.6                |
| 50  | 79.6                 | 77.4                   | 69.0                                       | 16.3                      | 8.4               | 0.6                |
| 100 | 504                  | 490                    | 364                                        | 55.4                      | 26.6              | 0.7                |
| 200 | 3584                 | 3515                   | 2171                                       | 185                       | 91                | 0.9                |

Ratios against general LU: Cholesky including the factorisation is 0.56 x at n = 2 (slower), 1.0 x at n = 20, 1.15 x at 50, 1.4 x at 100, 1.65 x at 200; with a reusable factor 9 x at n = 100 and 19 x at 200; triangular 19 x at 100 and 39 x at 200 (and 1.4 x at n = 2); diagonal 700 x at n = 100 and 18 x at n = 2. At kernel level Cholesky (35 / 241 / 1749 us at n = 50 / 100 / 200) is about 2 x cheaper than LU (69 / 477 / 3444 us), as the flop counts say; the tensor wrapper takes some of it back.

_Log-determinant_

| n   | `slogdet` (LU) | `slogdet` on SPD | `cholesky` + `choleskyLogdet` | `choleskyLogdet(L)` | diagonal (`sum log d`) |
| --- | -------------- | ---------------- | ----------------------------- | ------------------- | ---------------------- |
| 2   | 0.9            | 0.9              | 2.5                           | 1.7                 | 0.6                    |
| 10  | 2.8            | 2.9              | 8.8                           | 5.0                 | 1.2                    |
| 20  | 8.0            | 7.0              | 17.4                          | 10.2                | 1.0                    |
| 50  | 66             | 64               | 102                           | 47                  | 1.3                    |
| 100 | 466            | 447              | 496                           | 184                 | 1.7                    |
| 200 | 3393           | 3347             | 2652                          | 694                 | 2.4                    |

Cholesky + logdet is slower than LU `slogdet` up to n = 100 (0.94 x at 100, 1.28 x at 200) because `choleskyLogdet` is dominated by `diagPart`, which is O(n^2) (F32: 95 us at n = 100 for a 0.6 us job). With F32 fixed the SPD route would be about 1.9 x at n >= 100. The diagonal route is 270 x at n = 100.

_Inverse and several right-hand sides (n right-hand sides)_

| n   | `inv` (LU) | `inv` of SPD via `choSolve(L, I)` | `invTriangular` | LU, n rhs | `choSolve`, n rhs | `solveTriangular`, n rhs |
| --- | ---------- | --------------------------------- | --------------- | --------- | ----------------- | ------------------------ |
| 20  | 34.9       | 29.7                              | 15.0            | 32.1      | 27.5              | 14.0                     |
| 50  | 367        | 324                               | 164             | 362       | 329               | 164                      |
| 100 | 2708       | 2464                              | 1210            | 2705      | 2430              | 1218                     |
| 200 |            |                                   |                 | 20523     | 18265             | 9170                     |

Inverse and many right-hand sides gain 1.1 x from Cholesky and 2.2 x from triangular structure: the structured wins are in the vector solve and in the factorisation, not in the matrix-matrix products.

_Matrix-vector versus matrix-matrix_

| n   | `matmul(A, v)` | `matmul(A, V)` (n columns) | `dgemv` kernel | `dgemm` kernel | diagonal`d * v` | `matmul(diag(d), v)` |
| --- | -------------- | -------------------------- | -------------- | -------------- | --------------- | -------------------- |
| 5   | 0.6            | 0.9                        | 0.1            | 1.1            | 0.1             | 0.6                  |
| 20  | 2.3            | 11.1                       | 0.7            | 11.3           | 0.5             | 2.3                  |
| 50  | 11.1           | 160                        | 2.8            | 161            | 0.6             | 11.1                 |
| 100 | 41.4           | 1242                       | 10.4           | 1249           | 0.7             | 41.1                 |
| 200 | 161            | 9602                       | 40.6           | 9663           | 0.8             | 160                  |

The tensor matrix-matrix product matches the `dgemm` kernel (no wrapper cost above 5%); the vector product is 4 x slower than `dgemv` (F34); a diagonal times a vector as a dense `matmul` costs 59 x the elementwise product at n = 100 and 200 x at n = 200.

_Validation and copying (n = 100, 200)_

|                                     | n = 100            | n = 200      |
| ----------------------------------- | ------------------ | ------------ |
| finite scan of the input            | 18 us              | 71 us        |
| `Float64Array.from` copy            | 11 us              | 40 us        |
| symmetrise `0.5 (a + a^T)`          | 24 us              | 90 us        |
| tensor `cholesky` minus bare kernel | 64 us (21% of 305) | 205 us (12%) |
| tensor `solve` minus bare kernel    | 40 us (8% of 504)  | 137 us (4%)  |

Per-call overhead (scan, copy back into a tensor, primitive dispatch) is 4% to 21% at n >= 100, and dominates below n = 10 (`solve` n = 5: 3.0 us against 1.3 us for the kernel; `cholesky` n = 5: 2.9 against 1.3). Detecting structure by a scan costs less than the saving it enables at n >= 20: a lower-triangular check is O(n^2) reads, 18 us at n = 100, against 504 - 27 = 477 us saved; an SPD attempt (symmetry check 24 us plus a Cholesky) at n = 100 is 265 us against 477 us for LU, but when the attempt fails after most of the factorisation the cost is 1.5 x LU, so "try Cholesky, fall back to LU" needs the failure to be cheap or rare.

_Banded_: F33, a tridiagonal solve is 17 x slower than O(n) at n = 10, 80 x at 50, 350 x at 100 and 1250 x at 200.

### 6.3 Design

Three increasingly invasive designs, and a recommendation.

**A. Explicit routes and an `assume` option (no type changes).** Add `solveSpd(a, b)`, `solveTriangular` already exists, `solveDiagonal(d, b)`, `logdetSpd(a)`, `invSpd(a)`, and an `assume` option on `solve`, `inv`, `slogdet`, `det` (`'general' | 'symmetric' | 'spd' | 'lower' | 'upper' | 'diagonal'`; scipy's `assume_a`, which people know). Fully backward compatible (default `'general'`), no new concepts, the speed-ups of 6.2 are immediate, and the derivative rules are written once per route (the Cholesky and triangular primitives already have them; the solve vjp for SPD returns a symmetric gradient).

**B. A structure tag on the tensor.** An optional, immutable, readonly property on the tensor object, `structure?: 'diagonal' | 'lower' | 'upper' | 'symmetric' | 'spd' | 'orthogonal'` (with `bandwidths` for banded), set only by:
- constructors that know it (`cholesky` returns `lower`, `qr`'s `Q` is `orthogonal` and `R` `upper`, `eigh` vectors `orthogonal`, `diagEmbed`/`eye` `diagonal`, `A A^T` of a `Gram` form `spd`-if-full-rank is not knowable so no), and
- an explicit promise: `asStructured(a, 'spd', { check: 'none' | 'symmetry' | 'full' })`, default `'symmetry'` (a relative-tolerance symmetry scan, O(n^2), 24 us at n = 100) so that a wrong tag is caught where it is made, not where it is used.
  Every op that builds a new tensor drops the tag (safe by default); a small whitelist propagates it where it is exact (transpose of lower is upper, `lower @ lower` is lower, scaling by a scalar, inverse and Cholesky factor of a tagged matrix). `solve`/`inv`/`slogdet`/`det`/`eigh` read the tag and pick the route; an untagged tensor behaves as today. Errors: a tag consumed by a routine that can detect a violation cheaply raises `OmaiError` with a new code `structure` ("solve: the matrix is tagged `spd` but the Cholesky pivot at row 17 is -3.2e-9; pass `assume: 'general'` or re-tag with `asStructured(..., { check: 'full' })`"); never a silent fallback unless the caller asked (`onViolation: 'fallback'`). The tag is part of `Tensor`, so autodiff tracers (`traced.ts`) must carry or drop it: drop on every traced op, keep on the primal values, and let the vjp of `asStructured` project the gradient (symmetrise for `symmetric`/`spd`, `tril` for lower, `diag` for diagonal) so gradients stay in the structure.

**C. Branded types / wrapper classes** (`Tensor1D`, `Tensor2D`, `Spd<T>`): a TypeScript brand alone costs nothing at run time but cannot change the route (the type is erased), so it only helps if it is paired with the runtime tag of B; wrapper classes (`class Matrix { data: Tensor }`) would put a second value kind next to `Tensor` and `Traced` throughout `lib/` (hundreds of signatures take `Value`/`TensorLike`; `promoteFloat`, `bind`, `grad`, `jit` and the pytree code would all need to see through the wrapper). `Tensor1D`/`Tensor2D` additionally have to be reconciled with batching (`[..., m, n]` everywhere) and with the rank-polymorphic ops.

**Recommendation.** Do A first, B only if A's call sites show a pattern, never C as wrappers; use C only as a type-level alias of B's tag if wanted for documentation (`type Spd = Value & { readonly structure: 'spd' }`).

_Incremental plan_
1. Fix the things that make any structured route pay: F32 (`diagonal`/`trace` O(n)), F34 (vector `matmul`), and the wrapper overhead of `cholesky`/`solve` below n = 10 (a scalar and small-matrix fast path: 2 x 2 and 3 x 3 closed forms).
2. Real O(n) and O(n bw) banded and tridiagonal solves, `solveToeplitz` by Levinson, `circulant` solves by FFT (F33). The largest ratios (up to 1250 x) for the least API.
3. `solveSpd`/`invSpd`/`logdetSpd` and `assume` on `solve`, `inv`, `slogdet`, `det` (route A), with the error `structure` raised on a failed Cholesky pivot or a failed symmetry test (relative tolerance, F05 fixed first), plus `solveDiagonal`. Migrate the callers that already hold SPD matrices (GP, kernel methods, covariance, probprog gaussian engine: the `slogdet` and `inv` users above); the measured gain is 1.4 x to 1.65 x per solve and per logdet at n = 100 to 200, 2 x at kernel level, with a reusable factor 9 to 19 x.
4. Decide on the tag (B) after step 3 has run for a release, by counting how often callers re-derive structure they already know (they will pass `assume: 'spd'` in many places; then a tag set once is less error prone). Prototype on `cholesky`, `qr`, `eigh`, `eye` outputs.

_Risks_
- A **wrong tag is a silent wrong answer** unless checked; the check (symmetry scan) is O(n^2) and the SPD check is the factorisation itself, so `check: 'none'` has to be opt-in, and the property tests should run every structured route against the dense route on random and near-violating input (asymmetry 1e-12, pivots near 0).
- **Rounding differs between routes** (Cholesky and LU give different last bits), so golden tests and the "bit-identical" claims of `reduce.ts`, `ep` fixtures and digests change when callers migrate; do the migration behind fixtures regenerated once.
- **Autodiff**: each route needs its jvp/vjp rule and a test with `checkPrimitive`; the structured rule must project onto the structure (a gradient of an SPD solve with respect to A should be symmetric), or the symmetry silently drifts.
- **The tag must not survive transformations** that break it (a `+ 1e-3 * noise`, `A[i,j] = ...` scatter, broadcasting, `vmap` slicing): a whitelist, not a blacklist.
- **Semantics of `eigh`**: today it answers for the symmetric part; with a tag it could finally throw on an untagged asymmetric input (numpy reads the lower triangle). Changing that is a behaviour change and should be its own decision.
- **Surface area**: every new route doubles the test matrix (batching, dtype, traced/untraced, NaN rule, empty matrix).

---

## 7. What I could not examine

- **Sparse** (CSR, CG, GMRES, MINRES, Lanczos, `eigsh`, `svds`, multigrid, stationary solvers), **geometry**, **spatial**, **convolution** (beyond a timing of `fft`), **inverse problems**, **matrix completion**, **randomized** methods, **NUFFT/CZT/DCT/DST**, **scattered and smoothing interpolation**, **Remez, Chebfun, Pade, acceleration** (only the floating-point helpers were read and run), **finite-difference stencils** and `finiteDifferenceWeights`, **Riccati and Lyapunov accuracy** (only smoke-tested). They were skimmed for the patterns found elsewhere (absolute tolerances, unscaled norms: the grep of `1e-N` literals is in section 2, F04 and F06) but not measured against a reference.
- **The x64 emulator and the arm64/x64 last-bit differences of V8's `Math.pow`, `exp`, `sin`, `cos`**: no x64 build was available; the statements in F31 and section 4 are from reading the code and searching the tests.
- **The Python oracle** (`oracle/`) was not run; mpmath came from the main checkout's `.venv` directly and the reference scripts are in the scratchpad, not in `oracle/cases`.
- **The derivative rules** were checked at about 40 points for 9 families (section 3) and not by `checkPrimitive` over the whole special-function table.
- **Reduced precision inputs** (`float32` tensors through the special functions and factorisations): everything above is `float64`.
- **The EP numerics** (`message-passing/numerics`, `probprog`) are outside `numerics` and were not reviewed, apart from the local helper copies listed in section 5.
