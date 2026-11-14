# Autodiff review

A read-only correctness review of `packages/engine/src/lib/autodiff/` and of the derivative rules that live with the
primitives (`lib/tensor/primitive.ts`, the `jvp`/`vjp` rules of every op under `lib/tensor/ops/`, and the
`checkPrimitive` helper and its tests). Date 2026-11-14, base commit `c0d668fe`. No source, test or fixture was changed.

The short verdict: the first- and second-order rules are in very good shape. About 950 finite-difference and
adjoint checks over 150 primitives and the families built on them turned up no wrong first-order rule. The problems are
at the edges: user callbacks that close over differentiated values (`customVjp`, `customJvp`, `checkpoint`,
`implicitRoot`), `checkpoint` with a saving policy at second order, `aux` values, a few degenerate points
(zeros in `cumprod` and `prod`, `norm` at zero, singular determinants), and several unchecked contracts (the shape and
dtype of a returned cotangent).

## How this was done

- An enumeration of every primitive: a load hook patched `definePrimitive` in memory (no file changed) and the whole
  library was imported. 152 primitives register at load time (dynamic families such as `polygamma<n>` register on first
  use and were not enumerated).
- A scratch harness (not committed) that, for a function `f` at random inputs, compares: `vjp` against a
  per-element central difference of `<g, f>` with Richardson extrapolation (step `1e-3 max(1, |x|)` and half of it);
  `jvp` against a Richardson difference along a random direction; the dot-product identity
  `<g, J t> = <J^T g, t>`; and, with `order2`, the Hessian-vector product by forward-over-reverse and by
  reverse-over-forward against a Richardson difference of the gradient. It also checks that the gradient has the input's
  shape and dtype. Everything is float64 unless stated.
- Separate scripts for edge cases, transform semantics (nesting, perturbation confusion, exceptions, mutation, memory),
  float32, performance and `checkPrimitive` itself. Every finding below was run; the ones marked "suspected" were not.
- The pass line used for "ok" is vjp and jvp error below 1e-5 (relative, `1 + |ref|` in the denominator) and the dot
  product below 1e-9; failures were each looked at by hand, and most were artefacts of the test (a finite difference
  straddling a kink, or the harness's own random draw inside `f`). The list of those artefacts is not repeated below.

## Summary

31 findings: 5 silent wrong result, 4 wrong gradient, 5 crash or NaN, 7 fragile, 6 performance, 4 API. F29 to F31 and the
section "Shapes, specialised behaviours and typed tensors" (after "Improvements") came from the owner's later question on
shapes and structure.

Top ten, most severe first:
1. F01: `customVjp`, `customJvp`, `checkpoint` (and `implicitRoot`) whose function closes over a differentiated value give
   a wrong result: `grad` returns an escaped tracer, a zero gradient, or silently skips the custom rule.
2. F02: `checkpoint` with policy `everything`, `matmuls` or a predicate gives a wrong Hessian (`hessian`, `hvp`, grad of
   grad); only the default policy `nothing` is right at second order.
3. F03: the `aux` of `valueAndGrad`/`gradAndAux` is returned as an escaped tracer when it depends on the input, and
   differentiating through it from an outer transform gives a silent zero.
4. F04: the gradient and jvp of `cumprod` are NaN as soon as one input is zero.
5. F05: a derivative rule that returns a cotangent of the wrong shape or dtype is not caught anywhere (`grad` returns a
   scalar for a vector input), and `checkPrimitive` does not catch it either.
6. F06: the Hessian of `prod` is wrong (and asymmetric) at a point with exactly one zero.
7. F07: `norm` and `std` in `tensor/ops/reduce.ts` overflow and underflow: the gradient is 0 for entries beyond
   1e154 or below 1e-154 in float64 (beyond 1e19 in float32), where `linalg.norm` is correct.
8. F08: `jacfwd` (and so `hessian`) returns the wrong shape for an input with a zero-length axis.
9. F09: the gradient of `det`, `slogdet` and `inv` throws at a singular matrix, though the cofactor gradient exists; one
   singular matrix poisons a whole batch.
10. F10: `norm(x, p)` for `p` other than 1, 2 and infinity has a NaN gradient at the zero vector; `linalg.norm(a, 'fro')`
    does too, while `tensor.norm` returns 0.

## Findings

Severity labels: silent wrong result, wrong gradient, crash or NaN, fragile, performance, API. Every code block uses the
public entry points (`omai-engine/autodiff`, `omai-engine/tensor`); where a repro needs another module it says so.

### F01. A callback that closes over a differentiated value breaks `customVjp`, `customJvp`, `checkpoint` and `implicitRoot` (silent wrong result)

Files: `autodiff/custom.ts:63-69` (`customVjp` impl), `:142-149` (`customJvp` impl), `:277-290` (`checkpoint`),
`tensor/primitive.ts:112-120` (`bind` looks at the inputs only), `optim/implicit.ts:133-143` (`implicitRoot`).

`bind` decides which trace handles an operation from its inputs. These primitives run user code (`forward`, the
checkpointed `f`, `F`) inside `impl`, and that code can touch a tracer of a live outer transform that was captured by
closure. The tracer is then used inside a kernel context that expects concrete tensors. Three outcomes were reproduced.

```ts
import { grad, customVjp, checkpoint } from 'omai-engine/autodiff'
import { mul, sum, tensor, type Value } from 'omai-engine/tensor'
const w = tensor([3, 4])
// (a) the closure captures w and w is also an argument: grad returns an escaped tracer
const g = grad((w: Value) => sum(checkpoint((x) => mul(x, w))(w)))(w)
// g.kind === 'traced'; reading it throws "toFlat needs a concrete tensor, not a traced value". Expected [6, 8].
// the same with customVjp({ forward: (x) => mul(x, w), vjp: (g) => [mul(g, w)] })(w), and with customJvp.
// (b) the closure captures w and the argument is a constant: the result is right, but the custom rule is silently
//     bypassed (autodiff goes through the forward's own operations), and checkpoint rematerialises nothing.
// (c) implicitRoot whose residual F closes over w: the derivative with respect to w is silently dropped.
```

For (c): `implicitRoot((x, th) => sub(mul(x, x), mul(w, th)), (th) => sqrt(mul(w, th)))(tensor([1]))`, with `w = 4`, gives
`d/dw = 0`; the closed form is `sqrt(theta) / (2 sqrt(w)) = 0.25`. A realistic way to hit (a): a two-layer network written
as `checkpoint((x) => tanh(matmul(x, p.W1)))` where the parameters are captured and the input of the second layer
depends on the first. In that program `grad` returned a traced `W1` gradient and an all-zero `W2` gradient with no error.

Expected values: closed form (6, 8 for sum(w*w)); the same function written without the wrapper gives them.

Fix: in these three impls, if any output of the user function is traced, throw `OmaiError('not-differentiable', ...)` naming
the primitive and saying to pass the value as an input (a one-line guard, no silent garbage). The proper fix is JAX's
closure conversion: run the callback once under a probe trace that records the foreign tracers it lifts, and turn them
into extra inputs of the primitive.

### F02. `checkpoint` with a saving policy gives a wrong Hessian (wrong gradient, second order)

File: `autodiff/custom.ts:281-289` (jvp returns `null` tangents for the saved residuals), `:291-` (vjp reads only `gs[0]`).

```ts
import { checkpoint, hessian } from 'omai-engine/autodiff'
import { mul, sin, sum, tensor, type Value } from 'omai-engine/tensor'
const cp = checkpoint((v) => sin(mul(v, v)), { policy: 'everything' })
hessian((v: Value) => sum(cp(v)))(tensor([0.5, 1.5]))
// observed diag: 1.937825, -1.256347   expected: 1.690421, -8.259006
```

Expected: the closed form `2 cos(x^2) - 4 x^2 sin(x^2)`, and the same function without `checkpoint` or with the default
policy `nothing` (both agree with it). The wrong value is the same by forward-over-reverse (`hessian`) and by
reverse-over-reverse, and also shows for policies `matmuls` and a predicate whenever the saved primitive feeds the
result (a two-matmul network under `checkpoint(..., { policy: 'matmuls' })` fails the second-order check at 0.24 to 0.58
relative; the first-order gradient is right in every policy).

Cause: the checkpoint primitive has the residuals as extra outputs. Under an outer forward trace the jvp rule returns a
zero tangent for them; under an outer reverse trace the cotangents sent to them are ignored. The saved values are then
treated as constants when the gradient itself is differentiated.

Fix: in the jvp rule differentiate `record` (all outputs) instead of `f`, so every residual gets its tangent, and in the
vjp rule add the cotangents of the residual outputs; or, simpler, decide at call time that a checkpoint whose inputs are
traced by a higher-level trace saves nothing (policy `nothing`), since second-order use is what makes saving unsafe.

### F03. The `aux` of `valueAndGrad` and `gradAndAux` is an escaped tracer (silent wrong result)

File: `autodiff/transforms.ts:111-125` (`aux` is stored from inside `f` and returned as it is).

```ts
import { gradAndAux, grad } from 'omai-engine/autodiff'
import { mul, sum, tensor, toArray, type Value } from 'omai-engine/tensor'
const { aux } = gradAndAux((x: Value) => [sum(mul(x, x)), { pred: mul(x, 3) }] as const)(tensor([1, 2]))
toArray((aux as { pred: Value }).pred) // throws: toFlat needs a concrete tensor, not a traced value
// nested: the aux depends on an outer variable y
grad((y: Value) => {
  const { aux } = gradAndAux((x: Value) => [sum(mul(x, y)), mul(x, y)] as const)(tensor([3, 4]))
  return sum(aux as Value)
})(tensor([1, 2]))
// observed [0, 0]; expected [3, 4] (d sum(x*y) / dy = x)
```

`vjp` unwraps its output to the primal (`reverseTrace`'s `o.primal`), but `aux` skips that step. The library's own callers
work around it with `primalOf(aux)` (`agents/_common.ts:90`, the tests in `transforms.test.ts:46`), which is why it has not
surfaced; the doc example uses an `aux` that does not depend on `x`. The nested case is the dangerous one: no error, a zero.

Fix: unwrap the `aux` leaves exactly as `out` is (give `vjp` a `hasAux` that returns the primal tree), so `aux` is
concrete at the top level and still carries the outer trace in a nested transform.

### F04. `cumprod` gradient and jvp are NaN with a zero input (wrong gradient)

File: `tensor/ops/reduce.ts:155-170` (jvp divides the tangent by `x`; vjp divides the reverse scan by `x`).

```ts
grad((x: Value) => sum(cumprod(x)))(tensor([1, 0, 3])) // observed [1, NaN, 0]   expected [1, 4, 0]
grad((x: Value) => sum(cumprod(x)))(tensor([0, 2, 3])) // observed [NaN, 0, 0]   expected [9, 0, 0]
jvp(cumprod, tensor([1, 0, 3]), tensor([0, 1, 0])).tangent // observed [0, NaN, NaN]   expected [0, 1, 3]
```

Expected: closed form. `sum(cumprod) = x0 + x0 x1 + x0 x1 x2`, so the gradient at `[1, 0, 3]` is `[1 + 0 + 0, 1 + 3, 0]`. `prod` already
handles zeros (`prodOfOthers`); `cumprod` was left with the division.

Fix: the adjoint of the recurrence `out_k = out_{k-1} x_k` needs no division: `gx_k = c_k out_{k-1}` with the reverse
recurrence `c_k = g_k + x_{k+1} c_{k+1}` (and the forward tangent recurrence `dout_k = dout_{k-1} x_k + out_{k-1} t_k`). These are
two scans with a multiplier, which can be one small linear-recurrence kernel (the library already has one in `lfilter`/`iir`).
The property tests draw from `[0.5, 2]` (`structural.property.test.ts:87`), so they never see a zero.

### F05. A wrong-shaped or wrong-dtype cotangent is never detected (silent wrong result)

Files: `autodiff/reverse.ts:150-160` (`rule(...)` result goes straight to `accumulate`), `autodiff/custom.ts:63-69`
(no check of the user's `vjp` output), `autodiff/check.ts:302-307` (`checkPrimitive` compares flat values only).

```ts
const bad = customVjp({ name: 'bad', forward: (x) => mul(x, x), vjp: (g) => [sum(g)] }) // scalar for a vector input
grad((x: Value) => sum(bad(x)))(tensor([1, 2, 3])) // observed: a tensor of shape [] (value 3). Input shape is [3].
const wrongDtype = customVjp({ name: 'wd', forward: (x) => mul(x, 2), vjp: (g) => [cast(mul(g, 2), 'float32')] })
grad((x: Value) => sum(wrongDtype(x)))(tensor([1, 2])).dtype // 'float32' for a float64 input
```

`checkPrimitive` passes a primitive whose gradient has shape `[2, 1]` for an input of shape `[2]`, and one whose gradient is
float32 for a float64 input (reproduced with `definePrimitive`). In the first case the loop runs over `fd.length`, so extra
elements are never read.

Fix: in `backward`, after each rule call check `g.shape` against the input's shape and cast or reject the dtype, with an
`OmaiError` that names the primitive and the input index; do the same for tangents in `forwardTrace.process`. In
`checkPrimitive` compare shapes and dtypes before the values.

### F06. The Hessian of `prod` is wrong at a point with exactly one zero (wrong gradient, second order)

File: `tensor/ops/reduce.ts:45-52` (`prodOfOthers`: the branch `where(zeros == 1, nonZeroProduct, 0)` is a constant where it should depend on the other entries).

```ts
hessian((x: Value) => prod(x))(tensor([0, 2, 3]))
// observed  [[0,3,2],[0,0,0],[0,0,0]]   expected [[0,3,2],[3,0,0],[2,0,0]] (written out as x0*x1*x2 gives this)
```

The gradient itself is right (`[6, 0, 0]`). The entries for the non-zero coordinates are the product of the others, which
is 0 at `x0 = 0` through a branch that has no dependence on `x0`; its derivative with respect to `x0` (3 and 2) is lost. The
result is also not symmetric. `degenerate.test.ts:190-203` tests the first derivative only.

Fix: write the one-zero branch with an expression that differentiates correctly (for example the product with the zero entry
replaced by 1, selected by a mask, but with the mask applied to the result's cotangent rather than to the value), or document
that second derivatives of `prod` at a zero are not supported.

### F07. `norm` and `std` overflow and underflow, so the gradient is 0 (silent wrong result)

File: `tensor/ops/reduce.ts:507-514` (`norm` ord 2 is `sqrt(sum(square(x)))`; `std` through `variance`).

```ts
grad((x: Value) => norm(x))(tensor([1e-200, 1e-200])) // observed [0, 0]     expected [0.7071, 0.7071]
grad((x: Value) => norm(x))(tensor([1e200, 1e200])) // observed [0, 0]     expected [0.7071, 0.7071]
grad((x: Value) => norm(x))(tensor([1e20, 1e20], { dtype: 'float32' })) // observed [0, 0]
```

`linalg.norm` for the same inputs gives `[0.7071, 0.7071]` (its doc says it does not overflow). The value is `inf`
(overflow) or `0` (underflow) and the gradient is flattened to 0 without a NaN, so nothing flags it. `std` has the same
fault. In float32 the bound is 1e19, which is reachable.

Expected: closed form `x / |x|`.

Fix: scale by `stopGradient(max |x|)` as `linalg.norm` does (the gradient is unchanged), or make `tensor.norm` call it.

### F08. `jacfwd` on an input with a zero-length axis has the wrong shape (silent wrong result)

File: `autodiff/transforms.ts:267` (`outShape = n === 0 ? [0] : ...`).

```ts
jacfwd((x: Value) => sum(x))(zeros([0, 3])).shape // observed [0, 0, 3]  expected [0, 3]  (scalar output, input [0, 3])
jacfwd((x: Value) => sum(x))(zeros([0])).shape // observed [0, 0]     expected [0]
```

`jacrev` is right in both. `hessian` goes through `jacfwd`, so a Hessian of an empty parameter vector has the wrong shape.

Fix: for `n === 0` obtain the output shape with one abstract evaluation of `f` on the input instead of the constant `[0]`.

### F09. `det`, `slogdet` and `inv` gradients throw at a singular matrix (crash)

Files: `numerics/linalg/basics.ts:76-84` (`slogdet` rules use `inv(a)`), `:127` (`det = sign * exp(logabsdet)`).

```ts
import { det } from 'omai-engine/numerics/linalg'
det(
  tensor([
    [1, 2],
    [2, 4],
  ]),
) // 0 (fine)
grad((a: Value) => det(a))(
  tensor([
    [1, 2],
    [2, 4],
  ]),
) // throws "solve: matrix is singular". Expected [[4, -2], [-2, 1]] (the cofactors).
```

A rank n-1 matrix has a non-zero cofactor gradient and a rank below n-1 has a zero one; neither is NaN-prone in the
mathematics. In a batch, one singular matrix makes the whole batch throw (reproduced with `[2, 2, 2]`). `inv` and `solve`
at a singular matrix are an ordinary error (the value does not exist), so only `det` is a defect. The doc says "differentiable
for non-singular A", so this is a documented limit; it is listed because determinants of rank-deficient matrices do occur
(degenerate covariance, Jacobian determinants at a fold).

Fix: give `det` its own rule using the adjugate computed from the SVD (or from the LU with the zero pivot handled; PyTorch's
`det` backward also handles singular input), and keep `slogdet`'s rule (`A^-T`) for `logabsdet`.

### F10. `norm(x, p)` has a NaN gradient at zero; `linalg.norm(a, 'fro')` too (crash or NaN)

Files: `tensor/ops/reduce.ts:514`, `numerics/linalg/basics.ts:154-` (`'fro'`).

```ts
grad((x: Value) => norm(x, 3))(tensor([0, 0])) // observed [NaN, NaN]   expected [0, 0] (the p-norm is C1 for p > 1)
grad((x: Value) => norm(x, 1.5))(tensor([0, 0])) // observed [NaN, NaN]
grad((x: Value) => norm(x, 3))(tensor([0, 2])) // [0, 1]: fine, only the all-zero case fails (0 * Infinity)
import { norm as laNorm } from 'omai-engine/numerics/linalg'
grad((a: Value) => laNorm(a, 'fro'))(zeros([2, 2])) // [NaN, ...]   while tensor norm(a) at zero gives [0, ...]
```

`norm(x, 2)` returns the subgradient 0 at zero through `sqrtZeroGradient`; the other orders do not use it. The two
Frobenius paths disagree.

Fix: apply the `sqrtZeroGradient`-style guard to the outer `pow(sum(..), 1/p)` of the general p-norm, and use the same code for
`'fro'`.

### F11. `hessian`, `jacfwd` and `hvp` throw for any function that contains a `customVjp` without a jvp (crash or API)

Files: `autodiff/transforms.ts:309-310` (`hessian = jacfwd(grad(f))`), `autodiff/custom.ts:63-69`.

```ts
const cv = customVjp({ name: 'cv', forward: (x) => mul(x, x), vjp: (g, [x]) => [mul(g, mul(x, 2))] })
hessian((x: Value) => sum(cv(x)))(tensor([3])) // throws "primitive cv has no derivative rule"
grad((x: Value) => grad((y: Value) => cv(y))(x))(tensor(3)) // 2: reverse over reverse works
```

Ten library sites use `customVjp` (`learn/metric-learning.ts` twice, `timeseries/_ml.ts`, `nn/quantise.ts`,
`nn/blocks/continuous.ts`, `nn/additive/heads.ts`, `nn/additive/bspline.ts`, `optim/transport.ts`, `agents/_distributional.ts`,
`numerics/roots/scalar.ts`), so a Hessian of a model that uses one of them fails with a message about a missing rule that the
caller never wrote. (JAX has the same limit for `custom_vjp`; the difference is that here the message does not say what to do.)

Fix: when the vjp rule is written with operations it is linear in the cotangent, so a jvp can be derived by transposing it
(`vjp(g => rule(g))` applied to the tangent), the mirror of how `customJvp` gets its vjp; offer that as the default. Also let
`hessian` take `mode: 'rev'` (reverse over reverse, as `vhp` does) and name the primitive in the error.

### F12. `eigh` and `svd` derivatives are NaN at repeated eigenvalues and singular values, also for smooth spectral functions (crash or NaN)

Files: `numerics/linalg/eigh.ts:88-105`, `numerics/linalg/svd.ts:100-130` (the eigenvector terms divide by eigenvalue gaps).

```ts
// f(A) = sum(W * V diag(exp(w)) V^T): an analytic matrix function, so finite everywhere
grad(matfun)(diag([1, 1, 2])) // observed all NaN;  reference grad of sum(W * expm(sym A)) is finite: [0.815, -0.136, 1.635, ...]
// same with svd at the identity (repeated singular values)
```

Eigenvalues alone are fine (`grad(sum(eigvalsh))` at the identity is `I`, `svdvals` at 0 gives a finite subgradient). The
eigenvectors' derivative is undefined at a repeated eigenvalue, but a function of the eigendecomposition that is smooth
(a matrix function) has a finite derivative, so the NaN is a loss of information that other libraries (JAX, PyTorch)
share. Worth listing because `eigh` is the usual way to write a spectral function.

Fix: expose spectral-function helpers (`matrixFunction(A, f)` through `eigh` with divided differences `(f(w_i) - f(w_j)) / (w_i - w_j)`
and `f'(w_i)` on the diagonal) that have a finite derivative; at minimum document the limitation in `eigh` and `svd`.

### F13. The `logNdtr` gradient loses accuracy beyond |x| = 1e5 (wrong gradient, numerics)

File: `numerics/special/normal.ts:30-32` (the rule is `exp(logphi(x) - out)`).

```text
x          gradient            closed form (-x - 1/x + 2/x^3)   relative error
-1e3       1000.001000         1000.001000                      1.6e-10
-1e5       99999.87294         100000.0000                      1.3e-6
-1e7       9990922.613         10000000.00                      9.1e-4
-1e8       24154952.75         100000000.0                      7.6e-1
```

The two logarithms are each about `-x^2 / 2` and are subtracted, so the error grows as `x^2 eps`. The same ratio through
`sqrt(2 / pi) / erfcx(-x / sqrt 2)` is exact at both `-1e5` and `-1e8` (checked). The range is extreme and the value is not wrong,
so this is low impact; it does touch `normal.logCdf` (and `logSf`) gradients in far tails.

Fix: `logNdtr' = sqrt(2 / pi) / erfcx(-x / sqrt 2)` for `x < -5` (the library has an accurate `erfcx`).

### F14. `logsumexp` gradient is NaN when an entry is +Infinity (crash or NaN)

File: `tensor/ops/reduce.ts:437-455` (the shift is `where(isfinite(m), m, 0)`, so `exp(x - 0)` is `inf`).

```ts
grad((x: Value) => logsumexp(x))(tensor([Infinity, 0])) // observed [NaN, 0]   expected [1, 0] (softmax of [inf, 0])
```

The value is right (`inf`). All `-inf` gives `[NaN, NaN]`, which is acceptable (the softmax is undefined there). `[-inf, 0]`
is exact: `[0, 1]`.

Fix: shift by the maximum even when it is infinite after replacing `inf - inf` terms, or special-case a `+inf` row with a
one-hot gradient. Low priority.

### F15. Stale tracers are not detected because levels are reused (fragile)

Files: `autodiff/_level.ts:5-12`, `tensor/primitive.ts:112-120`, `tensor/traced.ts` (`lift`).

A transform takes `depth + 1` and gives it back on exit, and a trace has no identity beyond its level number. A tracer
that escaped a finished transform has the same level as the next transform's trace, so `bind` treats it as a constant of the
new trace and the result is a nested tracer or garbage rather than an error.

```ts
let leaked: Value
grad((x: Value) => {
  leaked = x
  return sum(x)
})(tensor([1, 2]))
const r = grad((y: Value) => sum(mul(y, leaked)))(tensor([3, 4])) // no error; r is a traced value
toArray(r) // throws "toFlat needs a concrete tensor, not a traced value"
```

Result: the failure is far from the cause and the message does not mention escaping. (JAX raises `UnexpectedTracerError`.)
F01 and F03 are two ways to reach the same state.

Fix: give each trace an `active` flag set false in the `finally` of `withLevel`, and have `bind` and `lift` throw
`OmaiError('not-differentiable', 'a value from a finished transform was used (escaped tracer)')` for a traced input whose trace
is inactive. The exception path already restores `depth` correctly (checked: after a throw inside `grad`, `jvp`, `vmap` and nested
`grad`, later calls are right).

### F16. In-place mutation between the forward pass and the pullback silently changes the gradient (fragile; by contract)

File: `tensor/tensor.ts:19` (tensors are immutable by contract; nothing enforces it), `autodiff/reverse.ts` (the tape keeps references, not copies).

```ts
const x = tensor([1, 2, 3])
const { pullback } = vjp((v: Value) => mul(v, v), x)
;(x as any).data[0] = 100
pullback(tensor([1, 1, 1])) // observed [200, 4, 6]   expected [2, 4, 6]
```

The same for a captured constant (`[1, 50, 3]` instead of `[1, 2, 3]`) and for the saved output of `exp` (`[7, 1]` instead of `[1, 1]`).
This is a contract violation by the caller, not a library bug, but it is silent. Fix (optional): `Object.freeze` the typed
array in development builds, or document it in `vjp`.

### F17. Special-function partials by finite difference are inaccurate in float32 (fragile)

File: `numerics/special/_elementwise.ts:62-70` (`fd` uses a step `1e-6 max(1, |x|)` whatever the dtype).

Gradient with respect to the order `v` of `iv(v, x)` in float32 against the same gradient in float64 at the same points: relative
difference 2.4e-2 (all analytic rules agree to 1e-7 or better; `logNdtr` 7e-7). Cause: the up and down evaluations differ by
about 2e-6 relative and are rounded to float32 (about 6e-8), so the quotient has about 3% noise. The same holds for the other
partials marked `null` in `special(...)` (`gammaincDa`, `betaincDa`, `betaincDb`, `hurwitzZeta` in the order, Bessel orders).
Fix: evaluate the stencil on float64 copies and cast the result, or scale the step with `eps^(1/3)` of the dtype.

### F18. The `tanh` derivative flushes to exactly 0 for |x| above about 19 (fragile)

File: `tensor/ops/math.ts:61` (`1 - out^2`).

`grad(tanh)(20)` is `0`; the true value is `1.7e-17` (`4 e^-40`). The rule for `sigmoid` already avoids this cancellation
(`sigmoid(x) sigmoid(-x)`); `tanh'(x) = 4 sigmoid(2x) sigmoid(-2x)` would do the same. The effect is a saturated unit that has
no gradient at all, where the true gradient is tiny but non-zero (matters for second-order or relative-tolerance uses).

### F19. NaN leaks through `where` from the unselected branch (fragile; same as JAX)

```ts
grad((x: Value) => sum(where(greater(x, 0), sqrt(x), 0)))(tensor([0, 4])) // observed [NaN, 0.25]  expected [0, 0.25]
grad((x: Value) => sum(where(greater(x, 0), div(1, x), 0)))(tensor([0, 4])) // observed [NaN, -0.0625]
```

The `where` rule is right (the unselected branch gets cotangent 0); the NaN comes from `0 * Infinity` in the branch's own rule.
JAX behaves identically. Listed because the library's own code relies on `where` guards in places (for example `prodOfOthers` and
`sqrtZeroGradient` use the "double where" so they are safe), and nothing in the docs tells a user to do the same.
Fix: document the double-where idiom in `where`'s TSDoc, or offer `safeWhere(cond, f, g, x)`.

### F20. `vmap` runs `f` again after a concrete-value failure (fragile)

File: `autodiff/vmap.ts` (the `catch` around `withLevel`, then the per-example loop).

A function that needs a concrete value (data-dependent control flow) is first run as a batch trace until it throws, then run
once per example. A counting `f` over a batch of 4 was called 5 times. Side effects (logging, counters, a random draw from
an external generator) happen twice; and any other `not-differentiable` error without a `primitive` detail is swallowed the
same way. Fix: say so in the TSDoc, or record the failure and decide the fallback once.

### F21. `mod` derivative uses `floor(a / b)`, the kernel uses the exact remainder (fragile; suspected)

File: `tensor/ops/arithmetic.ts:117-124` (`floor(div(a, b))`).

Not reproduced as a wrong answer: it can differ from the kernel's exact quotient only within one ulp of a jump of `mod`
(`mod(1, 0.1)` is `0.0999...95 = 1 - 9 * 0.1`, so `d/db` there is `-9`, while `floor(1 / 0.1) = floor(10) = 10` gives `-10`), a
point where the function is discontinuous anyway. Mention only.

### F22. The reverse sweep keeps every cotangent until it returns (performance)

File: `autodiff/reverse.ts:128-162` (the map `cts` is never pruned).

A chain of 50 elementwise steps on 1e6-element arrays: after the forward pass the tape retains 400 MB (the 50 intermediates, as
it must); at the last vjp rule of the sweep 808 MB is live, so peak memory doubles. Each node's result cotangents are dead
once its rule has run.

Fix: `cts.delete(r)` for each result of a node after its rule is applied (leaves and requested outputs are not node results,
so they stay), and null out `order[i]` so the node's references can go.

### F23. Several vjp rules compute cotangents that nothing needs (performance)

Files: `numerics/special/_elementwise.ts:83-90` (`special`'s vjp ignores `needs` and evaluates every partial), 122 of the 132
vjp rules are declared without the `needs` argument, `numerics/linalg/lu.ts:75-80` (`solve`'s vjp solves with `A^T`, which
factors the matrix again, and always forms `dA = -gb x^T` even when `A` is a constant).

Measured at N = 20000: `betainc` forward 23 ms; gradient with respect to `x` only (a, b constant) 73 ms, the same as the gradient with
respect to `a` only, because the finite-difference partials in `a` and `b` are always computed. `iv`: forward 9 ms, gradient 44 ms.
`solve` of a 300 x 300 system: forward 18 ms, gradient with respect to `b` alone 41 ms (the LU is factored again).
The cheap elementwise rules are fine (they use `needs` in the binary factory).

Fix: have `special` skip partials whose `needs[i]` is false; in `solve` skip `dA` when `needs[0]` is false and reuse the
LU factors of the forward pass (keep them in the primitive's outputs).

### F24. Jacobians and Hessians are loops of single transforms (performance)

File: `autodiff/transforms.ts:238-270, 295-310, 372-380`.

`jacfwd` runs `f` `n + 1` times (one more for the output shape), `jacobian` evaluates `f(x)` once before choosing a mode,
`jacrev` runs one pullback per output element, `hessian` is `n` reverse passes, and `linearize` re-runs the forward pass on each
`tangentAt` instead of keeping a linear map. None batches the `n` tangents or cotangents through `vmap` (the batch rules exist for
nearly every primitive). Measured: `hessian` of a 80-dimensional function 15 ms, `jacrev(grad)` 15 ms, `hvp` under 1 ms; the
asymptotics are the same as JAX's, the constants are about a batched-matmul factor worse.

### F25. `jvp` and `vjp` do not validate tangents and cotangents (API)

Files: `autodiff/transforms.ts:69-75` (`cts[i] ?? null`), `:197-201` (`tleaves[i] ?? null`).

```ts
jvp((x: Value) => mul(x, x), tensor([1, 2]), tensor(1)).tangent // [2, 4]: a scalar tangent broadcasts, no error
jvp((x: Value) => mul(x, x), tensor([1, 2]), tensor([1, 1], { dtype: 'float32' })).tangent // accepted
vjp((x: Value) => [mul(x, x), sum(x)], tensor([1, 2])).pullback([tensor([1, 1])] as any) // accepted: the missing cotangent is zero
```

A tangent of the wrong shape that does not broadcast fails later with a message about broadcasting, not about tangents. JAX
raises a clear error for each. Fix: check structure, shape and dtype of the tangent and cotangent trees against the primal (the
same check that F05 asks for inside rules).

### F26. A function that returns a non-value gives an unclear error or none (API)

File: `autodiff/transforms.ts:121` (`sizeOf(out.shape)`).

`grad(async (x) => ...)` throws `TypeError: shape is not iterable`; `vjp` of an async function returns `out = {}` (a `Promise`
is a record with no keys, so it is an empty pytree) without an error. Fix: in `valueAndGrad` and `vjp` check that the output
leaves are values and say "the function must return a value (or a pytree of values), got a Promise".

### F27. Pytree and argument limits (API)

- `jacfwd`, `jacrev`, `jacobian`, `hessian`, `hvp`, `vhp` and `linearize` take one `Value` (`(x: TensorLike)`); only `vjp`, `jvp`,
  `grad` and `valueAndGrad` accept pytrees. There is no `argnums` on any transform, so a function of several arguments is
  differentiated by packing them into an array.
- Leaves must be tensors: a record with a `null` or a number leaf throws `pytree leaves must be tensors`, and an int32 leaf
  throws `can only differentiate with respect to float values` for the whole tree (JAX allows `None`, and int leaves with
  `allow_int` and a `float0` tangent).
- `ravel` / `unravel` (`tensor/pytree.ts:253`) rebuild every leaf as float64, so a float32 or int32 tree does not round-trip
  (checked: `float32 -> float64`, `int32 -> float64`).

### F28. `einsum` has no ellipsis and no implicit output, and the error is misleading (API)

`einsum('...ij,...jk->...ik', a, b)` with rank-3 operands throws `'...ij' does not match rank 3`; `einsum('ii', a)` throws
`need an explicit output`. Both are supported by numpy. Gradients of the supported forms are right (18 specs checked).

### F29. `solveTridiagonal`, `solveBanded` and `solveToeplitz` build the dense matrix and run the dense LU (performance)

File: `numerics/linalg/structured.ts:143-165` (`solveTridiagonal` builds `n x n` from three bands and calls `solve`; `solveBanded` and
`solveToeplitz` do the same; `kroneckerSolve` does two dense solves).

```ts
solveTridiagonal(lower, diagonal, upper, y) // n = 300: 12.6 ms; dense solve of the same matrix: 11.4 ms; a Thomas sweep is about 1500 flops
```

Observed: the "structured" solver is 1.1x slower than the dense one at n = 300 (it first forms the dense matrix), and it is O(n^3) in time and
O(n^2) in memory where scipy's `solve_banded` and `solve_toeplitz` are O(n) and O(n^2). The names and the file summary
("solvers, scipy.linalg style") suggest the cheaper complexity. The derivatives are right (they come from `solve`); only the cost is
wrong. Expected: closed form of the operation counts (Thomas algorithm: 8n flops).

Fix: give the three solvers their own primitives (Thomas / banded LU with the same jvp and vjp structure as `solve`, taking the bands as
inputs so the cotangent is a band, not an `n x n` matrix), or say in the TSDoc that they are dense convenience wrappers.

### F30. Vector products and `norm` go through the general routes (performance)

Files: `tensor/ops/linear.ts` (`matmul` pads a vector to a matrix, `dot` is `matmul`, `outer` is a broadcast `mul`),
`tensor/_cpu/structure.ts:8-40` (the matmul loop is `i, p, j`, so for `n = 1` the inner loop runs once per element),
`tensor/ops/reduce.ts:507-514` (`norm` is `sqrt(sum(square(x)))`, two kernels and an intermediate array).

Measured against a plain typed-array loop with the same summation order (so the specialised result would be bit-identical):
`dot` n = 1e5 3.7x, gemv `[2000,500] @ [500]` 3.7x, `norm` n = 1e6 2.8x, and per call on tiny inputs `dot [3].[3]` 0.69 us against 0.01 us
(three primitive binds for 3 multiplications). Full table in the next section. `matmul` itself (rank 2 and batched) is at parity with a plain
`ikj` loop (1.00x), which is the point of the finding: the kernel is fine, the routing of vector shapes is not.

Fix: dispatch on rank before the generic kernel (vector.vector, matrix.vector, vector.matrix, fused sum of squares); no type or API change.

### F31. `transpose` and a reduction over non-adjacent axes use slow generic loops (performance)

Files: `tensor/_cpu/structure.ts:43-59` (`transpose` is a `walkStrided` copy), `tensor/_cpu/reduce.ts` (lanes for adjacent axes).

`transpose` of `[1000,1000]` takes 8.5 ms, 4.4x an add of the same size (a blocked transpose is a memory-bound copy); `sum` over axes `[0,2]` of
`[100,100,100]` takes 8.0 ms, 4.1x an add and 8x `sum` over one axis of 1e6 elements; a broadcast that needs more than four merged axes
(`[10]^6 + [10,1,10,1,10,1]`) takes 3.9x the same-shape add (documented as the general path). Because `swapaxes(b)` in the matmul vjp is a copy, the
gradient of `sum(A @ x)` with respect to `x` costs 4.3x the forward gemv (`[500,500]`), and `matmul(transpose(A), x)` costs 3.1x `A @ x`.

Fix: a blocked transpose; a stride-aware matmul (flags for a transposed operand) so the vjp does not copy; a lane plan for any axis set in reduce.

## What is solid

Worst errors measured over random inputs of several shapes (scalar, 1-D, 2-D, `[3,1]` with `[1,4]`, `[2,1,3]` with `[1,4,1]`,
`[1,3]`, size-1 axes, negative axes, zero-size where it is meaningful). "vjp" and "jvp" are against Richardson-extrapolated
central differences, "dot" is the adjoint identity, "hvp" is the Hessian-vector product by both orders against a difference of
the gradient. The gradient had the input's shape and dtype in every case.

| Family                                                                                                                                                                                                                                          | Checks |   vjp |   jvp |   dot |                               hvp |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -----: | ----: | ----: | ----: | --------------------------------: |
| Unary elementwise (exp, expm1, log, log1p, log2, log10, sqrt, trig and inverse trig, hyperbolic and inverse, sigmoid, softplus, relu, abs, square, reciprocal, clip; the float32 round trip `cast` is excluded, its finite difference is noise) |    174 | 8e-11 | 3e-11 | 3e-16 |                             2e-10 |
| Binary elementwise with broadcasting (add, sub, mul, div, pow, atan2, maximum, minimum, mod; 7 shape pairs each; the checks of `maximum`, `minimum` and `mod` are first order)                                                                  |     70 | 3e-11 | 1e-10 | 4e-16 |  3e-10 (second-order checks only) |
| Reductions with axis and keepdims, scans, softmax and friends (sum, mean, prod, max, min, logsumexp, variance, std, norms, cumsum, cumprod, softmax, logSoftmax)                                                                                |    123 | 4e-10 |  2e-9 | 4e-16 |                              3e-8 |
| matmul (batch, broadcast batch, vector, transposed), dot, vdot, outer, inner, tensordot, einsum (18 specs), kron, trace, diagonal                                                                                                               |     38 | 3e-13 | 9e-13 | 1e-15 |                             6e-13 |
| Shape ops (reshape, transpose, swapaxes, moveaxis, squeeze, broadcastTo, sumToShape, concat, stack, slice with steps and negative steps, split, flip, roll, tile, repeat, pad, slidingWindowView)                                               |     23 | 3e-13 | 2e-13 | 4e-16 |                             1e-13 |
| Indexing, scatter in 5 modes, segmentSum, maskedSelect, sort, topk, oneHot, bincount                                                                                                                                                            |     18 | 3e-13 | 2e-13 | 2e-16 |                             2e-13 |
| Special functions (lgamma, digamma, polygamma, erf family, ndtr, logNdtr, ndtri, Bessel, elliptic, gammainc, betainc and their shape parameters, hurwitzZeta, owensT, stdtr, lambertW, others)                                                  |    127 |  1e-8 |  3e-8 | 9e-16 | 1e-4 (order of a Bessel function) |
| Linear algebra (cholesky, solve, inv, det, slogdet, triangular solves, eigh, eigvalsh, svd, svdvals, qr, lu, pinv, lstsq, expm, sqrtm, logm, matrixPower, norms, cond, polar, batched)                                                          |     50 | 1e-10 | 6e-11 | 6e-16 |                             8e-10 |
| Distributions (logProb, cdf, ppf, entropy, mean, variance of 25 continuous families, in all parameters and in x)                                                                                                                                |    170 | 6e-10 |  2e-9 | 1e-15 |                             8e-11 |
| nn: conv1d and conv2d (stride, dilation, groups, padding modes), transposed conv, depthwise, pooling, layerNorm, rmsNorm, groupNorm, batchNorm, attention, crossEntropy, fft, rfft, irfft, fft2, convolve, correlate, fftConvolve               |     37 | 1e-12 | 1e-12 | 1e-15 |                             6e-12 |
| Activations (22; those with kinks are first order, at points away from the kink) and losses (17), including logits of 800 and logCosh at 900                                                                                                    |     40 | 4e-12 | 8e-12 | 3e-16 |                             1e-11 |
| iir (in b, a and x), charpoly, proxTv1d, squaredDistances                                                                                                                                                                                       |      7 | 2e-12 | 3e-13 | 7e-16 |                             5e-13 |

Beyond the first derivative:
- Taylor mode: `taylorCoefficients` to order 5 agrees with five nested `jvp`s to 2e-15 for 20 functions, including functions
  that go through the generic jvp fallback (`lgamma`, `erf`), `det`, `solve`, `cholesky`, `cumprod`, `logsumexp`.
- Nesting and perturbation confusion: grad of grad of grad of `x^3`; the classic `x * d/dy(x y)` in all four mixes of
  forward and reverse (all give 6); a derivative of a captured outer value is 0; `jvp` of a `vjp` pullback; a pullback called
  later or twice; `vmap` of `grad`, `grad` of `vmap`, `vmap` of `jvp`, `vmap` of `hessian`, nested `vmap`.
- Higher-order derivatives: every primitive family above passes the second-order check, which exercises the rules as operations
  (a rule that used a kernel would have failed it). The special-function partials that are finite differences (Bessel orders,
  `gammainc` in `a`, `betainc` in `a` and `b`) are accurate to 1e-4 at second order and 1e-8 at first.
- State after errors: an exception thrown inside `grad`, `jvp`, `vmap` and a nested `grad` leaves later calls correct (the
  level counter is restored by `finally`; there is no global tape). Gradient accumulation for a variable used 3000 times,
  the same tensor passed twice in a pytree, and a variable that is both input and output are all right.
- `vmap`: about 48 primitives and families at the batch axis in position 0, 1 and last (per example loop against batched call)
  agree exactly; `in_axes` of `[0, 1]`, `[0, null]`, unbatched outputs, zero-size batches all behave.
- Kinks and singular points (with the answer given): `abs`, `relu`, `floor`, `round`, `sign` give 0 at the kink; `maximum`,
  `minimum` and reduce `max` split ties equally (as JAX); `clip` gives 0.5 exactly on a boundary (`torch` gives 1; this is
  the `maximum`/`minimum` composition and the doc says "1 inside, 0 outside"); `sqrt`, `log`, `div` and `acos` at the pole give the
  signed infinity; `pow(0, 2)` = 0, `pow(0, 1)` = 1, `pow(0, 0)` = 0 and `pow(0, 0.5)` = infinity as expected;
  `norm` order 2, `std` of a constant and `prod` with one or two zeros give finite gradients; `sort` with ties gives a permutation
  of the cotangents; casts to int or bool give a zero gradient and cast chains behave (`x * int(x)` gives `[1, 2]` at
  `[1.5, 2.5]`); an int or bool leaf is rejected with a clear error; NaN in an input propagates to the gradient entries it touches.
- dtype: float32 in, float32 gradient (also with float64 constants in the function); the float32 gradient agrees with the float64
  gradient to 1e-6 or better for 15 of 16 families (the exception is F17); a cast from float64 to float32 inside the function
  returns a float64 gradient for the float64 input.
- Backward stability: `softmax`, `logsumexp`, `sigmoid`, `softplus`, `logSigmoid`, `log1pexp`, `logit`, `log1mexp`, `expm1`,
  `log1p`, `lgamma`, `digamma`, `erfcx`, the normal and Student logpdf gradients at 1e100 and 1e150, `normal.logCdf` and `logSf`
  at -40 and -1e4, all give finite values within 1e-9 of the closed form. (Exceptions: F13, F18.)
- Reparameterised draws: pathwise gradients of `rsample` for 18 of 21 families match finite differences with a fixed key.
  The other three (`studentT`, `inverseGamma`, `inverseGaussian`) draw through a gamma or a rejection step, where the
  pathwise derivative is not the derivative of the sampler for a fixed key, so a fixed-key difference is not a valid
  reference for them; `studentT` was checked statistically instead (below), `inverseGamma` and `inverseGaussian` were not.
  Implicit gamma and beta gradients: `d E[x] / d alpha` for Gamma(alpha, 1) is 0.990 to 1.000 for alpha from 0.05 to 300
  (expected 1) with 4000 draws; Beta(a, b) `d E / d a` is within 0.01 of `b / (a + b)^2` for five settings with 20000 draws,
  including a = 0.05; Student `d E[t^2] / d df` is -0.2251 against -0.2222 with 200000 draws; Dirichlet agrees within
  sampling noise; Gamma(0.001), where 47% of the draws underflow to 0, still gives a finite gradient.
- Memory: 300 `grad` calls on a 200 x 200 matmul chain end with the heap where it started; no tape or retained graph after a
  call (apart from F22's peak). A chain of 100 000 scalar operations takes 0.34 s with no stack problem (the topological sort
  is iterative).
- `computationGraph` gradients per node match a direct gradient.
- Performance of the transforms is sound: `grad` is about 4x the forward pass on a 100 x 100 matmul chain (4 ms against 1 ms),
  nested `grad` to order 10 is instant, Hessians of 80 variables take 15 ms. The cost of one backward sweep is linear in the
  size of the tape (a 100 000-node chain takes 0.34 s).

## Test gaps

- `cumprod`, `prod`, `norm(x, p)`, `logsumexp`, `atan2`, `pow` have no test at an exact zero, a tie or an infinity except the
  table in `tensor/degenerate.test.ts:190-203` (first derivative of `prod`, `norm` order 2, `std`, `pow`); the property
  tests (`elementwise.property.test.ts`, `structural.property.test.ts`) draw from continuous ranges that avoid them (F04, F06, F10, F14 live there).
- No test differentiates `checkpoint` with a policy other than the default at second order (F02), or closes a checkpoint, a
  `customVjp`, a `customJvp` or an `implicitRoot` over a differentiated value (F01), or reads the `aux` of `gradAndAux` when it
  depends on the input (F03). `custom.test.ts` has 11 tests; none has a closure over a traced value.
- `checkPrimitive` (`autodiff/check.ts`):
  - does not compare the shape or the dtype of the gradient to the input's (F05); a `[2, 1]` gradient for a `[2]` input and a
    float32 gradient for a float64 input pass;
  - throws `primitive ... has no derivative rule` instead of reporting a failure when a rule is missing (checked with a
    primitive with no `jvp` and one with no `vjp`);
  - perturbs in float64 (`perturb`, `check.ts:35-39`), so a float32 input is checked by comparing a float32 rule with a float64
    difference, and no float32 kernel path is exercised against a float32 reference;
  - the forward-mode difference uses one step `eps * max(1, max |x|)` for the whole input (`check.ts:312`) while the reverse
    check scales it per element, so a mixed-scale input (`log` at `[1e-3, 1e3]`) fails the forward check at its own step;
    `eps` is a fixed 1e-6 with a two-point (Richardson-free) difference, and the tolerance default is `rtol 1e-5`, `atol 1e-7`
    (58 of the call sites state `1e-5`, 12 `1e-4`, one `1e-2`, and 47 turn off the `vmap` check with `vmap: false`);
  - checks one random cotangent and one random direction, so a rule that is wrong only on a measure-zero set (a branch at one
    value) is found only when the input is chosen on it (it is, when the rule is wrong at the given point: checked);
  - an empty output is reported ("nothing was checked"), which is good.
- Order 2 is opt-in (`order: 2`): 38 test lines use it against 487 uses of `checkPrimitive`, `expectConformant` and `gradCheck`; the
  property tests for tensor ops use it; the `nn`, `losses`, `dists` and most of `numerics` do not, so a vjp that calls a kernel
  would pass there. This review ran second-order checks for all of them; they passed.
- No test for the transform level state: nothing checks that a pullback called outside its transform, or a stale tracer, behaves
  (F15), or that mutation is caught (F16).
- No test of `jacfwd`, `jacrev`, `hessian` on zero-size inputs (F08).
- `vmap.test.ts` has 24 tests; the per-primitive batch rules are covered by `checkPrimitive` at batch axes 0 and last only, so a
  batch rule that mishandles a middle axis (position 1 of 3) would be missed (this review ran position 1 over 47 families: all pass).
- No performance or memory test for the sweep (F22).

## Improvements

Ideas beyond the findings, in rough order of value.
1. Closure conversion for `checkpoint`, `customVjp`, `customJvp` and the implicit-function and ODE wrappers (F01); with it
   the library has the full JAX behaviour for "functions that close over parameters", which is how neural-network code
   is usually written.
2. A `vjp(f, x, { hasAux })` and `jvp(f, x, t, { hasAux })`, and `aux` that is a primal tree (F03).
3. `argnums` (and pytree support) for `jacfwd`, `jacrev`, `hessian`, `hvp`, `vhp`, `linearize`; `grad(f, { argnums: [0, 2] })`.
4. Batched Jacobians: `jacfwd` as `vmap(jvp)` over the identity basis and `jacrev` as `vmap(vjp)`, and `hessian` as
   `jacfwd(jacrev)` with a choice (F24). A real `linearize` that stores the residuals once.
5. A derived `jvp` for `customVjp` and the option `hessian(f, { mode: 'rev' })` (F11).
6. Spectral-function helpers with finite derivatives at repeated eigenvalues (F12), and an adjugate rule for `det` (F09).
7. Development-mode checks, switched on by an option or an environment variable: an escaped-tracer check (F15), frozen tensor
   storage (F16), a NaN check that names the first primitive whose output or cotangent is NaN (the "anomaly mode" of PyTorch),
   and shape and dtype validation of every cotangent (F05). The cost is small and the failures above would all have a clear
   message.
8. `where`'s double-where idiom as a helper, and a short section in the autodiff docs on the cases where the answer is a subgradient
   or a limit: ties in `max`, `clip` on its boundary, `sort`, `norm` at zero (so the behaviour listed under "What is solid" is
   written down rather than discovered).
9. Pytree leaves of `null` (an empty subtree) and of integer dtype with a zero tangent (`allow_int`), and `ravel` that keeps
   dtypes (F27).
10. `einsum` with ellipsis and implicit output (F28); `qr` derivatives for wide matrices (currently `derivatives need m >= n`).
11. The ten primitives without a batch rule (`convolve`, `spmv`, `implicitSolution`, `proxTv1d`, `charpoly`, `gammaSample`,
    `discreteSample`, `squaredDistance`, `lfilter`, `odeSolve`) run `vmap` as a per-example loop; correct, but slow. The
    first four have natural batch rules.
12. A single public list of primitives (a registry that `definePrimitive` fills) so a conformance test can enumerate them: this
    review had to patch the module loader to count them, and a test that fails when a new primitive has no `checkPrimitive`
    entry would keep the coverage from drifting.
13. `primalOf(` appears 998 times outside the tests. It is a deliberate cut in the derivative (and in the documented cases
    right), but each use on a differentiable path is a place where a gradient is silently zero; a lint that lists them per
    file, or a typed wrapper (`detach`) that is greppable, would make an audit possible. This was not audited (see below).

## Shapes, specialised behaviours and typed tensors

The owner's question: how are shapes and special cases handled today, and should the library say so in the type so that
specialised behaviour and transparent speed-ups can be applied? Part (a) is what the code does, part (b) is measured, part
(c) is the options with a recommendation. Benchmarks are in the scratchpad (`b1.ts` to `b4.ts`, not committed), run niced, one
at a time, on float64 on the CPU backend, times are the mean of repeated calls on one machine; read the ratios, not the
microseconds. The reference loops are plain `Float64Array` loops in the same summation order as the library kernel, so a
specialised kernel written that way gives bit-identical results.

### (a) Today

**What a tensor is.** `Tensor<D, S>` is a dtype, a `shape: S` (`S extends Shape = readonly number[]`), contiguous row-major
`data`, and a backend (`tensor/tensor.ts:26-31`). There are no strides, offsets or flags: every tensor is contiguous. The second type
parameter exists but is used by about 65 signatures only (`Tensor<'float64', [number]>` in `optim/_vector.ts` and `losses/physics.ts`,
`[number, number]` in `optim/analytic.ts`); no operation computes it, so everything returns the default shape, and `Value` (the union with
the traced value) is the type of every result. There is no `Vector`, `Matrix` or rank type. The `Vec2`, `Vec3` and `Vec4` of `base/vectors.ts`
are plain `readonly [x, y, z, w]` tuples of numbers for geometry, not tensors and not branded. The one brand in the library is
`Phased` in `probprog/variational/params/spec.ts` (`T & { readonly [phaseOf]: P }` with a `declare const ... unique symbol`): a type-only
tag with no runtime property, which is a working precedent for phantom types here.

**Ranks.**

| Case                           | What happens                                                                                                                                                                                                                                                                                 |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| rank 0 (scalar)                | elementwise ops and reductions work; a number operand is a weak scalar of the other operand's dtype (`coerce2`); `matmul` and `dot` of a scalar throw (`dot` multiplies, `matmul` rejects)                                                                                                   |
| vector . vector                | `dot`/`matmul`: both are padded with `expandDims` to `[1,k]` and `[k,1]`, one `matmul` primitive, then `squeeze` (3 to 4 primitive binds, the general matmul loop with `m = n = 1`)                                                                                                          |
| matrix . vector                | `matmul` pads the vector to `[k,1]`, runs the general loop with `n = 1` (inner loop of length 1 per element), squeezes                                                                                                                                                                       |
| vector . matrix                | padded to `[1,k]`; the loop is the efficient case (`j` runs over the row)                                                                                                                                                                                                                    |
| matrix . matrix                | one `matmul` primitive, loop order `i, p, j`, accumulating into the output row; no blocking; 1.00x a plain `ikj` loop                                                                                                                                                                        |
| batched, batch-broadcast       | the batch axes broadcast through a `broadcastIndex` table (allocated even when the batch is empty); same kernel per batch                                                                                                                                                                    |
| `outer`                        | `reshape`, two `expandDims`, then a broadcast `mul`; no matmul                                                                                                                                                                                                                               |
| `tensordot`, `inner`, `einsum` | transposes to put the contracted axes together (copies), reshape (view), one `matmul`; `einsum` contracts pairwise left to right through `matmul` when every output letter is present, else a broadcast product and a `sum`; no contraction-order search; repeated letters take a `diagonal` |
| rank 3 and above               | elementwise ops: general broadcasting; matmul: leading axes are batch axes                                                                                                                                                                                                                   |

**Views and copies.** `reshape` is a view: the impl wraps the same `data` buffer in a new shape (`tensor/ops/shape.ts:25`), safe because
tensors are immutable by contract. `transpose`, `swapaxes`, `moveaxis`, `slice`, `flip`, `roll`, `pad`, `concat`, `take`, `broadcastTo` and
`sumToShape` all copy; `broadcastTo` materialises the full result. So the kernels never see non-contiguous input: there is no such thing. The cost
of that is the transposes in derivative rules (the vjp of `matmul` is `matmul(g, swapaxes(b))` and `matmul(swapaxes(a), g)`, two copies).

**The 2026-11-12 fast paths (`tensor/_cpu/`).** `broadcast.ts` plans a broadcast onto at most four merged axes (outer sums, a row or a column against a
matrix, a trailing-axis operand against a full tensor, leading-axis operands, rank-2 and rank-3 grids) and runs row loops without an index map;
the property tests compare them bit-for-bit with the general path. Scalars and same-shape operands take a stride 0 or 1 path
(`elementwise.ts:165-250`). Reductions use lanes (`reduce.ts`), `take` and `takeAlongAxis` have loops without index maps, and `logsumexp` has a fused
two-pass kernel for concrete values. Measured at 1e6 elements (same-shape add = 1.0x): row broadcast 1.17x, column 1.01x, scalar 0.88x, outer sum 0.99x, rank-3
with a size-1 axis 1.19x, `take` 0.96x, `sum` over one axis 0.51x; the cases that still fall off the fast path are a broadcast needing more than four
merged axes (3.9x), `sum` over non-adjacent axes (4.1x) and `transpose` (4.4x) (F31). Per op on tiny inputs: `add` of two `[3]` tensors 0.11 us (a
raw loop 0.03 us; the shape handling and one allocation are the whole difference), `reshape` 0.07 us, `transpose [2,2]` 0.21 us, `sum [3]` 0.39 us,
`matmul [2,2]@[2,2]` 0.23 us (raw 0.04 us), `dot [3].[3]` 0.69 us (raw 0.01 us). Under `grad` a chain of 1000 `mul`+`add` on `[3]` costs 1.06 us per pair against
0.36 us forward (2.9x for recording and the reverse sweep).

**Structure-aware paths today: none by detection, several by name.**
- Diagonal: `diag`, `eye`, `diagEmbed` build dense `n x n` arrays. `diag(d) @ y` is a dense matmul; nothing turns it into `d * y`.
  `solve` and `inv` of a diagonal matrix run the full LU.
- Triangular: `solveTriangular`, `invTriangular`, `triangularSolve` (`numerics/linalg/triangular.ts`) exist as a separate primitive with its own
  jvp and vjp, and `choSolve` does two of them; the caller must choose them. `solve` never checks for a triangular matrix. `tril` and `triu` return dense arrays.
- Symmetric positive definite: `cholesky`, `choSolve`, `choleskyLogdet` exist by name, `eigh` is for symmetric input (it reads the symmetric part), `sym()` symmetrises
  the cotangent in the `eigh` and `cholesky` rules. `solve`, `inv`, `det` do not check for symmetry or definiteness.
- Banded and Toeplitz: `solveTridiagonal`, `solveBanded`, `solveToeplitz` are dense LU in disguise (F29).
- `isSymmetric`, `isPositiveDefinite` exist as predicates for the caller; nothing in the tensor layer calls them.

**Where the derivative rules use the dense formula for such cases.** The `solve` vjp forms `dA = -gb x^T` in full even if `A` was built from a
diagonal or from three bands (so an `n x n` cotangent, then reduced by the constructor's own rule), and it is not symmetrised when `A` is symmetric (the
caller gets a non-symmetric gradient for a symmetric input, as in JAX and PyTorch). `det` and `inv` use `A^-T`. `matmul`'s vjp copies the transposes. The
`diag`-from-vector gradient is the diagonal of a dense `n x n` cotangent. None of this is wrong, it is the dense route: a gradient with respect to the
free parameters of a structured matrix costs the dense price unless the structured matrix is built from them by differentiable operations that are cheap
themselves (`d * y`).

### (b) What a specialised route would save

Ratios, library over reference (larger means more to gain). n is the matrix size.

| Case                               | Size                         |              Library |                            Reference |                                                        Ratio |
| ---------------------------------- | ---------------------------- | -------------------: | -----------------------------------: | -----------------------------------------------------------: |
| `dot`                              | n = 100 / 1e3 / 1e5          |  1.04 / 4.3 / 365 us |      0.11 / 1.0 / 99 us (plain loop) |                                           9.6x / 4.3x / 3.7x |
| `dot`                              | n = 3                        |              0.69 us |                              0.01 us |                          87x (call overhead, not arithmetic) |
| gemv `A @ x`                       | 100x100 / 500x500 / 2000x500 |   38 / 928 / 3712 us |     7.1 / 253 / 1006 us (plain loop) |                                           5.3x / 3.7x / 3.7x |
| `matmul`                           | 32 / 128 / 256               | 43 / 2574 / 20162 us |   43 / 2566 / 20070 us (plain `ikj`) |                                        1.01x / 1.00x / 1.00x |
| batched `[64,32,32]@[64,32,32]`    |                              |              2830 us |                 2760 us (loop of 64) |                                                        1.03x |
| 64 tiny `[4,4]` products           | one batched call vs 64 calls |               9.8 us |                                53 us |                                   0.18x (batching wins 5.4x) |
| `outer`                            | 1000 x 1000 / 3000 x 3000    |      1972 / 16958 us |                      2084 / 18517 us |                                                0.95x / 0.92x |
| `norm` (2)                         | n = 100 / 1e5 / 1e6          |  2.2 / 281 / 2833 us |      0.07 / 99 / 997 us (fused loop) |                                            30x / 2.8x / 2.8x |
| `sum`                              | n = 1e5 / 1e6                |        99.5 / 994 us |                          98 / 999 us |                                                         1.0x |
| `A^T y`                            | 300x300                      |              1128 us |                       361 us (`A y`) |                                    3.1x (the transpose copy) |
| `grad` of `sum(A @ x)` wrt `x`     | 500x500                      |              4242 us |                     998 us (forward) |                                                         4.3x |
| `A^T B` as transpose copy + matmul | 32 / 128 / 256               | 48 / 2669 / 20537 us | 42 / 2871 / 20474 us (stride kernel) | 1.1x / 0.93x / 1.0x (the copy is O(n^2), the product O(n^3)) |

Structured against dense, same machine, `n x n` with `n x n` right-hand side `Y` and vector right-hand side `y`:

| Case                                 |     n = 100 |     n = 300 | Specialised route                                                                                                         |
| ------------------------------------ | ----------: | ----------: | ------------------------------------------------------------------------------------------------------------------------- |
| `diag(d) @ Y`                        |         46x |        183x | `d[:, None] * Y`                                                                                                          |
| `diag(d) @ y`                        |         62x |        366x | `d * y`                                                                                                                   |
| `solve(diag(d), y)`                  |        779x |     11 950x | `y / d`                                                                                                                   |
| `inv(diag(d))`                       |      3 409x |     61 500x | `1 / d`                                                                                                                   |
| `solve(L, y)`, `L` lower triangular  |         18x |         57x | `solveTriangular`                                                                                                         |
| `solve(L, Y)`                        |        2.2x |        2.0x | `solveTriangular` (n^3 against 2 n^3 / 3 + 2 n^3 for LU and two sweeps)                                                   |
| `tril(A) @ B`                        |  up to 2.0x |        2.0x | a triangular kernel (half the flops; not implemented, 2.0x is the flop ratio, measured as dense against half of dense)    |
| `A^T A`                              |  up to 2.1x |        2.1x | a symmetric rank-k kernel (half the flops; same caveat)                                                                   |
| `solve(S, Y)`, `S` SPD               |        1.0x |        0.9x | `cholesky` + `choSolve`: no gain, `choSolve` is two unblocked triangular sweeps at about 1 GFLOP/s                        |
| `inv(S)`, `det(S)`                   | 1.0x / 1.0x | 0.9x / 1.4x | Cholesky route                                                                                                            |
| `grad` of `sum(solve(S, Y))` wrt `S` |        0.5x |        0.5x | the Cholesky route is twice as slow under `grad` (its vjp does more work)                                                 |
| `solve` of a tridiagonal as dense    |        0.8x |        0.9x | `solveTridiagonal` is the same dense solve plus building the matrix (F29); an O(n) kernel would be about 10^4x at n = 300 |

Reading of the tables:
1. The biggest wins are exact-structure cases that a user would normally write another way: a diagonal (two to four orders of magnitude, because the
   dense route is O(n^3) or O(n^2) against O(n)) and a triangular solve with a vector right-hand side (57x at n = 300). These are worth having.
2. The vector routes (`dot`, gemv, `norm`) are 2.8x to 3.7x off a plain loop at large sizes and 10x to 90x at tiny sizes. That is a rank dispatch, not structure.
3. Nothing in the dense matrix-matrix path (the `matmul` kernel) leaves a measurable factor on the table relative to a plain loop; a blocked or register-tiled
   kernel would be a separate project with a different yardstick (not measured here; the gain over a plain `ikj` loop in JS is likely a small multiple).
4. SPD detection is not worth it today: the Cholesky route is no faster because `choSolve` is slow; improving the triangular kernels would come first.
5. Detecting structure at call time is cheap. An exact-zero scan with early exit costs 0.01 us on a dense matrix (it stops at the first violation) and,
   when the structure is present, a full pass: diagonal / lower / symmetric at n = 300 is 205 / 68 / 103 us, which is 1.8% of one LU solve at n = 300
   (0.4% at n = 1000, 2.3% at n = 30). The saving when it hits is 2x to 12 000x. (Exact zeros and exact symmetry only; a matrix that is triangular up to rounding is dense, as it should be.)

### (c) Design options

**Option 1: phantom types only (`Vector<D>`, `Matrix<D>`, `Tensor1D`, `Tensor2D`).** The same runtime tensor with a type-level shape or rank:
`Tensor<D, [number]>` already is that, so the aliases are free (`type Vector<D> = Tensor<D, [number]>`). What it buys: overloads chosen by the compiler
(`matmul(Matrix, Vector): Vector`), early errors for a vector passed as a matrix. What it does not buy: speed, because the runtime already knows the rank
(`shape.length`) and can dispatch on it for nothing; the specialisations in the table need that dispatch, not a type. And it is unsound unless results are typed:
no operation returns a computed shape today, results are `Value`, any input may arrive as nested arrays (`TensorLike`), and `reshape` with `-1` has a data-dependent
shape, so a `Matrix` is a claim the compiler cannot check. Cost: overload sets on about 150 ops, `isolatedDeclarations` forces each exported
function to spell its return type, so every overload is written out; `Value<D, S>` must carry `S` through the traced union. Verdict: useful for documentation and for a few constructors and
linalg entry points (`cholesky(a: Matrix)`), not a basis for performance.

**Option 2: a runtime tag in the tensor's metadata (`structure: 'diagonal' | 'symmetric' | 'lowerTriangular' | 'upperTriangular' | 'orthogonal'`).** An optional
readonly field next to `dtype` and `shape`; constructors (`eye`, `diag`, `tril`, `cholesky`, `eigh`'s `V`) set it, ops propagate it (`transpose` of lower is upper,
the product of two diagonals is diagonal, `add` of two symmetrics is symmetric), consumers read it (`solve`, `inv`, `det`, `matmul`, `choSolve`). Properties:
- The default is dense, so an op that does not know a tag drops it and stays correct; that is what makes it incremental.
- A tag is a claim. Because tensors are immutable by contract and constructors set it, it is as safe as the immutability contract (F16 shows that contract is not enforced); a wrong tag gives a wrong result rather than an error, so a checking mode (verify in development builds) is needed.
- Autodiff: primal tensors inside `impl` are concrete, so a consumer can read the tag there (the forward is specialised under `grad` too). A `Traced` value has an `Aval` (shape and dtype); to let rules and abstract evaluation see tags the `Aval` would need the field and every `lift`, `make` and batch rule would have to carry it. The derivative itself needs no structure-preserving rule: the gradient with respect to a tagged matrix is the ordinary dense gradient (the value of the function is the same), and a gradient with respect to the free parameters comes out of the constructor's own rule (`diag(d)`'s vjp is the diagonal of the cotangent). The thing to decide would be whether `grad` with respect to a tagged symmetric input should return a symmetrised cotangent; JAX and PyTorch do not, and `eigh`/`cholesky` here already do inside their own rules.
- `vmap`: the tag describes the trailing two axes, so batch axes do not change it; `batchLeading` and `alignBatched` pass it through when they keep the trailing axes, and a batch rule that moves an axis into the matrix part has to drop it.
- Broadcasting: a tag survives broadcasting of the batch axes and is dropped by anything that changes the trailing two axes (`broadcastTo` to a larger matrix, `reshape`, `slice`).
- Serialisation: tensors reach disk through `toArray` and the trace event schemas (`trace/events.ts`); a tag is not data and would not need to be stored (a reloaded tensor is dense, which is correct), unless stored tensors are meant to round-trip structure, in which case the zod schemas gain an optional field and older files still load.
- Cost and noise: one optional field on the interface (non-breaking for readers, breaking for any code that builds a `Tensor` literal rather than through `wrap`/`fromStorage`; the backend contract has one `wrap`), a table of propagation rules per op, and an "unknown tag falls back to dense" convention in each rule. Moderate.
- The memory side is not solved: a tagged diagonal still stores `n x n` numbers.

**Option 3: detection at call time, no tag.** The consumers (`solve`, `inv`, `det`, `matmul` for a small set of cases) scan the concrete operand once with early exit,
and call the specialised kernel when it hits. Properties:
- No type change, no API change, no serialisation change, no autodiff change (the function value is the same; the rules differentiate the same function, results can differ from the LU route in the last bits and stay deterministic).
- Cost measured above: negligible when the matrix is dense, 0.4% to 2.3% of one LU solve when the structure is present, and it pays when it hits (2x to 12 000x).
- It works for structure that arises by accident (a zero-padded matrix, `tril(A)` the user did not tag) and for operands that come from outside the library.
- Limits: exact zeros and exact symmetry only; it cannot save memory; it adds a scan to every call of the consumer (negligible against an O(n^2) or O(n^3) operation, visible against an O(n) one, which is why it belongs in `solve`/`inv`/`det`/`matmul` and not in elementwise ops); it needs a switch for tests that compare the two routes.

**Option 4: explicit structured wrappers (a `LinearOperator`-style layer in `numerics/linalg`).** A small set of values (`DiagonalMatrix(d)`, `LowerTriangular(L)`,
`CholeskyFactor(L)`, `LowRankPlusDiagonal(U, d)`, `Banded(...)`) with methods `matvec`, `matmul`, `solve`, `logdet`, `inverse`, `transpose`, and a `toDense()`. Not a tensor: a different
object that the user chooses, as in lineax or `scipy.sparse.linalg.LinearOperator`. Properties: it fixes the memory side (store `d`, not `diag(d)`), it fixes F29
(the banded and Toeplitz solvers become honest), it gives autodiff the right gradients for free (the operator holds its free parameters as tensors, the rules
are operations on them), it composes with `vmap` through the parameters, serialisation is the parameters. Cost: new surface (a few types and about a dozen functions), not an
automatic speed-up for existing code, the caller has to use it. This is where GP and EP code that builds `K + diag(noise)` would benefit.

**Option 5: rank or full shape in the type (`Tensor<D, [A, B]>` with dimension tuples, or just the rank as a literal parameter).** Full shapes: `matmul<A extends Shape, B extends Shape>` returns
`MatMulShape<A, B>`, `reshape` needs a type-level product, `sum` with an axis argument needs a type-level removal, negative axes and `-1` need arithmetic on literals, and
every function over an unknown shape needs a generic parameter. Rank only: simpler, but still a generic parameter on every signature that handles a `Value`, and
reductions with `axis` arrays need tuple surgery. Consequences for this codebase: about 760 000 lines of non-test source, 4 350 uses of `.shape`, `isolatedDeclarations` (every exported function declares its return type
explicitly, so the type-level shape computations are written out per function, not inferred), `Value` a union of `Tensor` and `Traced`, 123 files naming `Tensor<`. Type-check time was not measured (the gate was running); my expectation is that conditional
types over tuples at every call of every op would be the dominant cost of `make typecheck`, and every user-facing signature would gain a generic parameter, which is API noise for a
benefit (compile-time shape errors) that this library mostly gets at run time with clear `OmaiError('shape', ...)` messages. Breaking: yes, for every signature. Verdict: do not.

**How the options relate to what exists.** `Vec2`/`Vec3`/`Vec4` are number tuples for geometry and stay as they are; a `Vector` tensor type would be a different thing (variable
length), and the two should not share a name or be converted implicitly (`fromVector`/`toVector` exist). `Phased` (type-only tag) shows the repo already accepts phantom brands where the
meaning is a contract, not a computation. `Value` and `TensorLike` stay the input type of every op under every option, so nested arrays and traced values keep working.

### Recommendation

Do the runtime work first and keep the type system as it is; add structure by detection and by explicit operators, and do not add a tag to `Tensor` until a use case needs it.
1. **Rank dispatch inside the existing ops (no type, no API change, bit-identical results).** `dot` and `vdot` (plain loop, no padding binds), `matmul` with a vector operand (gemv and
   vector-matrix kernels), a fused sum of squares for `norm`/`std`/`variance`, a blocked `transpose`, and a stride-aware `matmul` flag so the vjp's `swapaxes` is not a copy. Measure with
   `b1.ts`-style benchmarks: targets are `dot` 3.7x, gemv 3.7x, `norm` 2.8x, tiny `dot` 10x to 90x, `A^T y` 3x, the matvec gradient 4x. The existing property tests compare against the
   general route, and since the summation order is kept the comparison can be exact. (This also lets F30 and F31 close.)
2. **Detection in `solve`, `inv`, `det` (and `matmul` for diagonal operands), behind an option that tests can turn off.** Exact diagonal and exact triangular first (the measured wins are 57x and 12 000x;
   the scan is 2% of one LU or less); not SPD (no gain until the triangular sweeps are faster, and the Cholesky vjp is 2x slower). Test: the result of the detected route against the dense route to 1e-12 on
   random and on adversarial matrices (zero rows, near-triangular with one `1e-300` entry, negative diagonal), the derivatives with `checkPrimitive`, and the property that a dense matrix pays under 1% (the scan exits at
   the first element).
3. **Fix F29 with real banded, tridiagonal and Toeplitz kernels** (taking the bands as inputs so the cotangent is a band), then add the structured operators of option 4 only for the structures the library already
   builds (`toeplitz`, `circulant`, `blockDiag`, the Cholesky factor, low-rank plus diagonal for GP), starting where the dense `n x n` is the memory problem (kernel methods, GP, EP). Each operator is its own
   small file with the full test standard; nothing existing changes.
4. **Types: aliases for documentation and return types only.** `Vector<D>` and `Matrix<D>` as aliases of `Tensor<D, [number]>` and `Tensor<D, [number, number]>`, used where a function always returns that rank (`eye`, `diag`, `outer`, `cholesky`'s result when the input is a plain matrix). Do not use them as parameter types: an ordinary `Tensor` or `Value` has shape type `readonly number[]`, which is not assignable to a tuple, so a `Matrix` parameter would reject every existing call site (that would be a breaking change). Exported signatures with aliases satisfy `isolatedDeclarations` (the alias is written out).
5. **Do not add a `structure` tag to `Tensor` and do not put rank or dimensions in the type.** Revisit the tag only if step 2's detection shows a case it cannot cover (structure that is known by construction and
   must survive transforms, such as a Cholesky factor flowing through a long `vmap`ed computation) and then add it as an optional field with "unknown means dense", propagation for a handful of ops, a development-mode checker, and an `Aval` field.

What would be a breaking change: a tag that changes what `grad` returns for a tagged input (a symmetrised cotangent); a mandatory rank or shape parameter on `Tensor`/`Value`; making `solve`'s result depend on a tag without an
off switch. Everything in steps 1 to 4 is non-breaking.

Risks:
- Step 1: a kernel that is faster but changes summation order (unrolling, pairwise sums) breaks bit-identity with the reference backend and with saved fixtures; keep the order, or accept the new order once and regenerate.
- Step 2: results differ from the LU route in the last bits (a triangular solve against a pivoted LU), so golden fixtures and the digests that pin numbers may move; mitigate with the off switch and by running the comparison first. Silent differences in
  exactly-singular behaviour: the LU route throws on a zero pivot, the triangular route divides by a zero diagonal: the detection has to keep the same error (check the diagonal for zeros and throw the same `OmaiError`).
- Step 2 under autodiff: none by itself, but the jvp and vjp of `solve` call `solve` again with `A^T` and with matrix operands; they will detect structure too (an upper-triangular transpose of a lower-triangular input is detected as such), which is a benefit and must be covered by `checkPrimitive` at order 2.
- Step 3: operators are new public surface to maintain; keep the number small and each tied to an existing consumer.
- Step 4: an alias with a fixed shape parameter in a parameter position rejects ordinary `Value` arguments (see step 4); as a return type it can make code that assigns the result to a `Tensor<D, Shape>` variable still compile, but code that then reassigns a different rank to it will not; try on one file and run `tsc` before applying it widely.
- Measured on one machine and one JS engine, with plain-loop references; absolute numbers will differ, the ratios between algorithms (O(n) against O(n^3)) will not, and ratios of 2x to 4x against a plain loop depend on the engine's bounds-check elimination (the library kernels read `data[i] ?? 0`, the references do not).

What to measure next: the real type-check time of an `Option 1` alias on one linalg file and of an `Option 5` experiment on the 20 most-used ops (not done); the share of real workloads (GP, EP, `nn`) that call `solve`, `inv` or
`det` on a diagonal or triangular matrix (a count of call sites with `eye`/`tril`/`triu`/`diag` upstream would estimate it); and the per-op overhead of `bind` and the reverse trace at 0.3 us, which dominates models made of thousands of tiny
operations (the 1000-op chain above spends 1.06 us per op pair under `grad`).

## What was not examined

- The `primalOf` uses (998) and the other domains' own differentiable code beyond the families listed (the losses were
  sampled at 20 of about 150; the `nn` blocks, `agents`, `fields`, `probprog`, `dynamics` and `gam` code were not walked; ODE
  adjoint and `implicitRoot`/`implicitArgmin` were read and spot-checked (`implicitRoot` only for F01), not run through the full harness).
- Dynamic special-function families (`polygamma<n>`, `expn<n>`, `smirnov<n>`) and the Owen's T, Kolmogorov and
  `studentisedRange` code paths beyond what the harness hit.
- The distributions that are multivariate or discrete (`multivariateNormal`, `dirichlet` only through its `rsample`
  mean, copulas, matrix families); their `logProb` gradients are exercised by their own tests, not by this review.
- Concurrency across workers (the level counter is module state, per copy, as `docs/structure.md` says) and any use of the
  transforms from a worker with transferred tensors.
- float32 beyond the 15 families in the table above; bool and int paths beyond casts and indexing.
- The `jet` rules for every primitive (20 functions checked to order 5, not all 150).
- A scratch-directory collision happened during the review: `run.sh` and `s1.ts` in the shared scratchpad were overwritten by
  this agent's own files before the review's own subdirectory was set up. Nothing in the repository was affected.
