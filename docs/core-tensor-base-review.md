# Core review: `base` and `tensor` (2026-11-14)

A read-only correctness review of `packages/engine/src/lib/base` (numbers, errors, json, results, registry, heap, options,
complex, vectors, version) and `packages/engine/src/lib/tensor` (dtypes, shapes, creation, the primitive-backed ops, the CPU
backend `_cpu/` with its broadcast, reduce and gather fast paths). Nothing in the source, tests or fixtures was changed. Every
finding below was reproduced by running it unless the text says "suspected" or "derived". The numerics review
(`docs/numerics-review.md`) and the autodiff review (`docs/autodiff-review.md`, including its section "Shapes, specialised
behaviours and typed tensors") are not repeated; where a finding touches them the id is cited (numerics F07 is the known
`quantileOf` Infinity bug, autodiff F05 and F27 and F28 are the cotangent check, the pytree limits and the einsum limits, autodiff
F30 and F31 are the vector-product and transpose speed).

## How this was measured

- Reference: numpy 2.5.4 and scipy 1.18.1 from the oracle environment (`.venv/bin/python`, nothing installed). numpy follows
  NEP 50 (a Python scalar is weak) and int64 is its default integer, so "numpy int64, library int32" appears below as a policy
  difference and is not counted as a mismatch unless the values differ.
- Differential grid (scripts in the scratchpad, `scratchpad/coretensor/`, not committed): a Python generator writes cases and the
  numpy answer, a TypeScript runner calls the library, a comparer checks value, SHAPE and DTYPE (floats: bit equality, NaN equals
  NaN, a difference of at most 2 ulp is accepted for transcendental functions, a looser bound for sums, matmul and logsumexp where
  the summation order differs and the ulp spread is reported). 18,627 cases in three batches:
  - batch 1, 8,360 cases: 16 binary ops x 4 x 4 dtype pairs x 24 shape pairs (rank 0 to 7, size-1, zero-size, more than four
    merged axes, two shapes that do not broadcast), the same ops against Python scalars (int-valued and float-valued, 3e9, 1e10),
    33 unary ops x 4 dtypes, a special-value sweep of 33 unary ops (NaN, +-Infinity, +-0, 5e-324, 1e308, half-way cases), logical
    ops, 18 cast pairs plus float-to-int and float-to-float32 edge vectors, `where` over 48 dtype triples and shape cases, `clip`;
  - batch 2, 9,136 cases: sum, prod, max, min, mean, any, all, var and std (ddof 0, 1, 2), argmax, argmin, cumsum, cumprod
    (forward and reverse), logsumexp over ten shapes (including `[]`, `[0]`, `[2,0,3]`) with axis `None`, `[]`, every single axis
    positive and negative, tuples (adjacent and not), keepdims on and off, 4 dtypes; reshape, transpose, swapaxes, moveaxis,
    expand_dims, squeeze, concat (also mixed dtypes), stack, split, tile, repeat, pad, flip, roll, broadcast_to, diagonal, tril,
    triu, trace with valid and invalid arguments;
  - batch 3, 1,131 cases: matmul (17 shape pairs including batch broadcast, vector cases and zero-length contraction, 16 dtype
    pairs), dot, vdot, outer, inner, kron, tensordot (axes as number and as pairs), 28 einsum specs, sort and argsort (ascending,
    descending, ties, NaN, axes, zero-size), topk, searchsorted, unique, nonzero, maskedSelect, bincount, take, takeAlongAxis,
    slice (25 start, stop, step triples including negative, out-of-range, zero and fractional), creation (zeros, ones, full,
    arange (24 triples), linspace, logspace, geomspace, eye, tri, diag, meshgrid, indices).
- Fast paths: the backend has no switch to force the generic route, but `_cpu/elementwise.ts` exports `map2Indexed`,
  `whereIndexed`, `binaryKernels` and `compareKernels`, and `_cpu/structure.ts` exports `broadcastToIndexed`; those are the generic
  routes. Reductions and gathers were compared with hand-written reference loops that visit the input in ascending storage order
  (the order the kernels claim). See "What is solid".
- About 230 single probes (`probe.ts`, `probe2.ts`, `probe3.ts`) for semantics, argument validation and `base`.
- The base commit was `5d5c1e37` (main at the start). Main moved during the session (overflow-safe `norm`, `variance`, `std`, `meanOf`, `kahanSum`, `pairwiseSum`, `quantileOf` next to an Infinity, the `tanh` slope, a float64 matrix-vector path in `matmul`, new reduce tests); the branch was merged with it (`22440620`) and all three differential batches, the probes and the fast-path checks were run again on the merged tree. Only the already-known fixes changed an answer (numerics F07, autodiff F07); every finding below still reproduces, and the line numbers are those of the merged tree. The new float64 `n == 1` matmul path is bit-identical to the general loop (1,200 cases, `fast3.ts`); it does not apply to float32, so F04 stands.
- Timing and accuracy runs were niced and one at a time; the machine was heavily loaded (load average 11 to 120 during the
  session), so every timing below is a rough ratio and not a measurement.

## Contents

1. Summary and top ten
2. Findings, ranked
3. What is solid
4. Test gaps
5. Improvements
6. What I could not examine

---

## 1. Summary

32 findings. The two domains are in good shape where it counts: every elementwise, comparison, reduction, structure and sort op
that was compared agrees with numpy to the bit (or to 2 ulp for transcendental functions) on 16,923 of 18,627 cases, and the
remaining 1,704 are dtype-policy differences (414 dtype mismatches and the cases of F29), arguments the library accepts and numpy
rejects (203), the `variance` and `std` rule for `n - ddof <= 0` (680 cases that throw, F29), signs of zero (145, F27), and 26 `std` cases where the library is now the finite one (see section 3). The fast
paths are bit-identical to their generic routes on 55,900 comparisons and the fused `logsumexp` is bit-identical to the
composition on 1,500. The real defects are at the edges: integer arithmetic past 2^53, float32 accumulation, arguments that are
coerced instead of rejected, NaN swallowed by `relu`, and a few zero-size and invalid-size paths that crash.

| Severity                                                        | Count |
| --------------------------------------------------------------- | ----- |
| wrong result                                                    | 11    |
| silent inaccuracy                                               | 5     |
| crash or NaN (thrown, hung or NaN where a finite answer exists) | 4     |
| fragile                                                         | 6     |
| API                                                             | 5     |
| performance                                                     | 1     |

### Top ten

1. **F01** `relu(NaN)` is 0: NaN is swallowed (its own TSDoc says `max(x, 0)`, and `maximum(NaN, 0)` is NaN in this library).
2. **F02** int32 `mul`, `prod`, `cumprod` and `matmul` lose the low bits once a product passes 2^53 (`mul(2147483647, 2147483647)` is 0, numpy 1).
3. **F03** `base.range(0, 1, 0.1)` has 11 elements and ends at 0.9999999999999999 (numpy `arange` has 10); the tensor `arange` is right.
4. **F04** float32 `matmul` and `dot` accumulate in float32: relative error 3.7e-6 at k = 1e6 (numpy 1.2e-7), and 1% on a dot of 1e6 values of 0.1 with ones.
5. **F05** `softmax` is `exp(x - logsumexp)`: relative error 2e-4 in float32 at logits of 1e4 and 1e-9 in float64 at 1e8 (scipy divides by the sum).
6. **F06** float to int32 (`cast`, `full`, `tensor`) wraps modulo 2^32 and maps +-Infinity to 0; numpy on this machine and JAX saturate.
7. **F07** `take` (and every index argument that goes through `indexTensor`) truncates 1.7 to 1, maps NaN to 0 and wraps 4294967297 to 1, where numpy raises.
8. **F08** `slice` with a fractional start or step returns zeros or skipped elements (`slice(x, [0.5])` of six values is `[0,0,0,0,0,0]`).
9. **F09** `chunk(x, n)` with n <= -1 or Infinity never terminates and exhausts memory.
10. **F10** `base.argmaxOf` and `argminOf` skip a NaN that is not first, so `xs[argmaxOf(xs)] !== maxOf(xs)` (used by 67 other files).

---

## 2. Findings, ranked

Format: id, title, severity, location, minimal reproduction (observed against numpy's expected value), suggested fix. `I(...)` in
the reproductions is `tensor([...], { dtype: 'int32' })`; `t(...)` is a float64 `tensor`.

### F01 `relu` swallows NaN (wrong result)

`tensor/ops/math.ts:438`: `where(greater(v, 0), v, 0)`; `greater(NaN, 0)` is false, so the zero branch is taken.

```ts
relu(t([NaN, -1, 2])) // observed [0, 0, 2]; numpy np.maximum(x, 0) = [nan, 0, 2]
maximum(t([NaN]), t([0])) // NaN, so the TSDoc "returns max(x, 0)" is not what relu computes
```

Why it matters: a diverged network or a NaN input flows through every ReLU as a clean zero, so the NaN guard further down never
fires; torch, JAX and numpy all propagate it. (`step(NaN)` is 0, which matches `x > 0`; that one is fine.) Found by the
33-function special-value sweep (2 of 2 relu sweeps differ) and the unary grid (2 of 20).

Fix: `where(lessEqual(v, 0), 0, v)` (NaN fails the comparison and is kept) or `maximum(v, 0)` (keeps the dtype for ints and propagates NaN). Add a NaN case to `dtype.test.ts` row `['relu', ...]`.

### F02 int32 multiplication loses low bits past 2^53 (wrong result)

`tensor/_cpu/elementwise.ts:234` (`fieldLoops.mul`), `tensor/_cpu/broadcast.ts:196` (`arithmeticRows.mul`), `tensor/_cpu/structure.ts:48`
(matmul), `tensor/_cpu/reduce.ts` (prod accumulator `acc *= x`, and `scan` for cumprod). The product of two int32 is computed in a
double and stored through an `Int32Array`, which wraps modulo 2^32 correctly only while the double is exact (below 2^53).

```ts
mul(I([2147483647]), I([2147483647])) // observed [0]; numpy int32 [1]  (4611686014132420609 rounds to ...608 in a double)
mul(I([46341]), I([46341])) // [-2147479015] correct (the product is below 2^53)
prod(I([2147483647, 2147483647])) // [0]; numpy [1]
cumprod(I([2147483647, 2147483647])) // [2147483647, 0]; numpy [2147483647, 1]
matmul(I([[2147483647]]), I([[2147483647]])) // [[0]]; numpy [[1]]
// batch 1: 2 of the 25 `int32 * int32` cases (INT_MAX-sized operands in broadcast shapes) differ
```

Fix: for int32 use `Math.imul(a, b)` in the mul loops, the matmul inner loop (`out[...] = (out[...] + Math.imul(a, b)) | 0`) and the prod and cumprod accumulators; add and subtract are exact already.

### F03 `base.range` with a fractional step accumulates error and returns one element too many (wrong result)

`base/numbers.ts:359`: `for (let i = lo; i < hi; i += step)`.

```ts
range(0, 1, 0.1).length // 11; numpy arange(0, 1, 0.1) has 10 elements
range(0, 1, 0.1).slice(-2) // [0.8999999999999999, 0.9999999999999999]; the last value is below 1 only by rounding
range(1, 0, -0.1).length // 11 (numpy 10)
range(0, 0.3, 0.1).length // 3 (correct by luck of rounding)
range(NaN) // [] silently; numpy raises
```

The tensor `arange` uses `ceil((hi - lo) / step)` and `lo + i * step` and is right (23 of 24 batch-3 cases bit-equal, the 24th is a sign of zero). A loop that
adds the step also never ends for an infinite bound.

Fix: compute the count as `Math.ceil((hi - lo) / step)` (reject non-finite arguments) and fill `lo + i * step`, the way `arange` does.

### F04 float32 `matmul`, `dot` and the contractions built on them accumulate in float32 (silent inaccuracy)

`tensor/_cpu/structure.ts:48`: `out[rowC + j] = out[rowC + j] + aip * b` where `out` is a `Float32Array`, so every partial sum
is rounded to float32. `sum`, `mean`, `cumsum` and `scan` accumulate in a double and are accurate in the same dtype.

```ts
// k terms of N(0.5, 1), float32; relative error against math.fsum of the float32 products:
//            k = 1e3      k = 1e5      k = 1e6
// library    2.5e-7       6.0e-8       3.7e-6      (matmul and dot give the same)
// numpy      6.0e-8       6.0e-8       1.2e-7      (np.dot and @)
// float32 sum, library:  3e-8 at every k (double accumulator)
matmul(full([1, 1e6], 0.1, f32), ones([1e6, 1], f32)) // observed 100958.34; exact 100000.0015 (error 0.96%)
```

The second case is the worst kind: once the partial sum passes 2^24 / 10 the increments are smaller than half an ulp of the sum.
float64 matmul is fine (1.6e-15 at k = 1e5, numpy 1.3e-15). Float32 is not the default dtype, but any float32 network head, kernel
matrix or covariance goes through this kernel.

Fix: for float32 (and int32, see F02) accumulate each output row in a `Float64Array` row buffer and round once; the loop order stays `i, p, j`.

### F05 `softmax` loses accuracy for large logits (silent inaccuracy)

`tensor/ops/reduce.ts:687`: `exp(sub(v, logsumexp(v, axis, true)))`; the TSDoc says "computed stably", which it is against overflow but not against rounding, because `logsumexp = max + log(sum)` is rounded at the size of the max.

```ts
softmax(t([1000, 1000])) // [0.5000000000000275, ...] (exact 0.5), relative error 5.5e-14
softmax(t([1e5, 1e5])) // 0.5000000000008233, 1.6e-12
softmax(t([1e8, 1e8, 1e8 - 1])) // 0.4223187987187879; exact 0.4223187982515182, relative error 1.1e-9
softmax(t([1e4, 1e4], f32)) // 0.4998939; exact 0.5, relative error 2.1e-4
```

scipy's `softmax` is `exp(x - max) / sum(exp(x - max))` and gives 0.5 exactly in all four. `logSoftmax` is `x - lse`, whose absolute error is inherent and fine.

Fix: `const e = exp(x - stopGradient(max)); return e / sum(e)` (the derivative rules compose from `exp`, `sum` and `div`, so no new primitive is needed), keeping the fused path for the log form.

### F06 float to int32 conversion wraps modulo 2^32, and +-Infinity becomes 0 (wrong result)

`tensor/_cpu/elementwise.ts:310-312` (`cast`: `Math.trunc` then a store into an `Int32Array`), `tensor/create.ts:53` (`full`), `tensor/tensor.ts` (`tensor(..., { dtype: 'int32' })`), `tensor/ops/_coerce.ts:14-18` (`scalar`). The TSDoc says "floats truncate towards zero".

```ts
cast(t([3e9, Infinity, -Infinity, 2147483648, NaN, 1e10]), 'int32')
// observed [-1294967296, 0, 0, -2147483648, 0, 1410065408]
// numpy 2.5 (arm64): [2147483647, 2147483647, -2147483648, 2147483647, 0, 2147483647]  (saturating; x86 gives INT_MIN, platform-defined)
full([3], 3e9, { dtype: 'int32' }) // [-1294967296, ...]
tensor([2 ** 31, 2 ** 32 + 5], { dtype: 'int32' }) // [-2147483648, 5]
```

A value that overflows is turned into an unrelated number, and Infinity (which always means "too big") becomes 0, the smallest possible answer. JAX and XLA saturate; C and numpy leave it undefined. Whichever is chosen it should be the same everywhere and written down. The same wrap applies to `Int32Array.from` in `indexTensor` (F07). `linspace` and `arange` with `dtype: 'int32'` truncate where numpy floors (`linspace(-1, 1, 4, int32)` is `[-1, 0, 0, 1]`, numpy `[-1, -1, 0, 1]`).

Fix: one `toInt32(v)` helper in `dtype.ts` (saturate, NaN to 0) used by cast, full, scalar, tensor and indices; state the rule in the `cast` TSDoc.

### F07 Index arguments are coerced, not validated (wrong result)

`tensor/ops/indexing.ts:294` (`indexTensor`: `Int32Array.from(indices)` or `asDtype(..., 'int32')`), used by `take`, `segmentSum`, `bincount`, `oneHot`, `scatterAdd` and `gather`.

```ts
take(t([1, 2, 3]), [1.7]) // [2]       numpy: IndexError (indices must be integers)
take(t([1, 2, 3]), [NaN]) // [1]       index 0
take(t([1, 2, 3]), [4294967297]) // [2]       4294967297 wraps to 1 in an Int32Array; numpy: error
take(t([1, 2, 3]), t([true, false, true], bool)) // [2, 1, 2]  the mask is read as the indices 1, 0, 1 (numpy `np.take` does the same; numpy indexing `x[mask]` would select)
take(t([1, 2, 3]), [-5]) // message says "index -2 out of range": the wrapped index, not the one the caller wrote
bincount(t([1.7, 2.2])) // [0, 1, 1]   numpy: TypeError
oneHot(I([5, -1, 1]), 3) // out-of-range labels give an all-zero row (documented?), float label 1.7 gives class 1
```

Batch 3: 3 of the 15 `take` cases per dtype (float 1.7, NaN, 2^32 + 1) are accepted where numpy raises. A gather index that is off by a rounding error silently reads a neighbour.

Fix: one `toIndexTensor` that accepts int32 and bool-as-int only when asked, rejects non-integers, NaN and values outside int32 with `OmaiError('value', ...)`, and reports the original index in the message.

### F08 `slice` with a non-integer start, stop or step returns zeros or the wrong elements (wrong result)

`tensor/ops/indexing.ts:255` (`normaliseSlice` clamps but never rounds or checks) and the kernel `tensor/_cpu/structure.ts` (`slice`: the fractional offset reads `data[1.5]`, which is `undefined`, and `?? 0` turns it into 0).

```ts
slice(t([1, 2, 3, 4, 5, 6]), [0.5]) // [0, 0, 0, 0, 0, 0]; numpy: TypeError
slice(x, [1], [5], [1.5]) // 3 elements, one of them 0 (values at fractional offsets are read as 0)
slice(x, [NaN]) // OmaiError "data of length 0 does not fill shape [NaN]" (right outcome, wrong message)
```

Fix: validate `Number.isInteger` for start, stop and step in `normaliseSlice` (throw `OmaiError('value', 'slice: ...')`). The `?? 0` fallback in the kernels hides this whole class of bug (see Improvements).

### F09 `chunk` never terminates for n <= -1 or n = Infinity (crash or NaN)

`tensor/ops/shape.ts:485-491`: `size = Math.ceil(len / n)` is negative or 0 and `for (c = size; c < len; c += size)` never reaches `len`.

```ts
chunk(t([1, 2, 3, 4, 5]), -1) // Node out-of-memory abort (the loop pushes forever; run with a 300 MB heap cap and a 6 s timeout)
chunk(t([1, 2, 3, 4, 5]), Infinity) // same
chunk(t([1, 2, 3, 4, 5]), 0) // [one chunk of 5]; numpy array_split raises
chunk(t([1, 2, 3, 4, 5]), 2.5) // 3 chunks [2, 2, 1]
```

Fix: require an integer n >= 1 (`OmaiError('value')`), and in the loop guard `size >= 1`.

### F10 `base.argmaxOf` and `argminOf` ignore a NaN that is not the first element (wrong result)

`base/numbers.ts:236` (and `argminOf` at 260): `x > m` is false for NaN, so a NaN after the first element never wins, while a NaN at index 0 is never replaced.

```ts
argmaxOf([1, NaN, 3]) // 2   numpy argmax: 1 (the first NaN); maxOf([1, NaN, 3]) is NaN, so xs[argmaxOf(xs)] !== maxOf(xs)
argmaxOf([NaN, 1, 3]) // 0   (right, but only because it is first)
argminOf([3, NaN, 1]) // 2   numpy 1
```

The tensor `argmax`/`argmin` follow numpy (first NaN wins; 284 of the 312 batch-2 cases per op are bit-equal, the other 28 are F30), so the scalar helper and the tensor op disagree. 67 non-base, non-test files import one of the two. The TSDoc does not mention NaN.

Fix: return the first NaN index (the tensor kernel's rule), or document that NaN is skipped and make `maxOf` skip it too.

### F11 `searchsorted` with a NaN needle returns 0 (wrong result)

`tensor/ops/indexing.ts:592-602`: `m < x` (or `m <= x`) is false for every `m` when `x` is NaN, so the search collapses to 0.

```ts
searchsorted(t([1, 2, 3]), t([NaN])) // [0]; numpy [3] (NaN sorts last, same as sort and argsort here)
searchsorted(t([1, 2, NaN]), t([5, NaN]), 'right') // [2, 0]; numpy [2, 3]
searchsorted(
  t([
    [1, 2],
    [3, 4],
  ]),
  t([2.5]),
) // [2]: a 2-D `sorted` is flattened, numpy raises
searchsorted(t([1, 2]), t([1.5]), 'middle') // [1]: an invalid `side` is accepted as 'right'
```

`sort`, `argsort` and `topk` here put NaN last, so the order `searchsorted` assumes (NaN greatest) is consistent with them; only the NaN needle is wrong. 1 of 24 random batch-3 cases failed (the one with a NaN).

Fix: treat a NaN needle as greater than every number (`isNaN(x) ? (left ? firstNaNIndex : length) : ...`), reject a non-vector `sorted` and an unknown `side`.

### F12 int32 reductions and scans wrap where numpy widens to int64 (API)

`tensor/_cpu/reduce.ts` (the accumulator is a double, the result is stored through an `Int32Array`), same for `scan`.

```ts
sum(I([2 ** 30, 2 ** 30, 2 ** 30])) // int32 [-1073741824]; numpy int64 3221225472
mean(I([2 ** 30, 2 ** 30, 2 ** 30])) // float64 1073741824 (correct, because mean goes through float64)
cumsum(I([2 ** 30, 2 ** 30, 2 ** 30])) // [1073741824, -2147483648, -1073741824]; numpy int64 [..., 2147483648, 3221225472]
```

Batch 2: 14 of 184 int32 `sum`, 22 of 184 `prod`, 8 of 78 `cumsum`, 5 of 78 `cumprod` differ in value (all overflow cases; the 1,495 int64-versus-int32 dtype differences are counted as policy). There is no int64 dtype, so this is a design limit; the finding is that nothing warns. Fix: document that int32 sums wrap (the `sum` TSDoc), or return float64 for int32 `sum`/`prod`/`cumsum` as `mean` does.

### F13 `roll` on a zero-length axis throws, and a fractional shift returns garbage (crash or NaN)

`tensor/ops/shape.ts:535-540`: `((shift % n) + n) % n` with `n = 0` is NaN, which then reaches `sliceAxis`.

```ts
roll(zeros([0]), 1, 0) // OmaiError "data of length 0 does not fill shape [NaN]"; numpy returns an empty array
roll(t([1, 2, 3, 4, 5]), 1.5, 0) // float64[6] [0, 0, 1, 2, 3, 4]: six elements from five, one of them a made-up 0; numpy: TypeError
```

Batch 2: 8 of 44 roll cases throw, 4 return the wrong shape. Fix: return `v` when `n === 0` and require an integer shift.

### F14 `tensordot` over a zero-length contracted axis throws (crash or NaN)

`tensor/ops/linear.ts:187`: `reshape(ma, [-1, k])` with `k = 0` has an unresolvable `-1` (0 / 0).

```ts
tensordot(zeros([2, 0]), zeros([0, 3]), 1) // OmaiError "reshape: cannot view [2, 0] as [-1, 0]"; numpy zeros([2, 3])
matmul(zeros([2, 0]), zeros([0, 3])) // zeros [2, 3] (right), so `tensordot`, `inner`, `dot` of this shape are inconsistent with `matmul`
```

An empty batch or an empty feature set in a contraction therefore crashes. Fix: compute the free sizes explicitly (`sizeOf(freeA shape)`) instead of `-1`.

### F15 `transpose(x, perm)` with a short permutation that starts with the identity returns `x` (wrong result)

`tensor/ops/shape.ts:218-222`: `p.every((a, i) => a === i)` only looks at the entries given.

```ts
transpose(zeros([2, 3]), [0]).shape // [2, 3]; numpy: ValueError "axes don't match array"
transpose(zeros([2, 3]), [0, 0]) // throws correctly (the kernel checks)
```

Fix: check `p.length === rank` before the identity shortcut.

### F16 `topk` with a negative k returns n + k elements (wrong result)

`tensor/ops/indexing.ts:484`: k goes to `slice` as a stop, and a negative stop counts from the end.

```ts
topk(t([1, 3, 2]), -1).values // [3, 2]; numpy and torch: error
topk(t([1, 3, 2]), 10).values // [3, 2, 1]: k above the length returns everything (this one is documented and tested, indexing.test.ts:73)
topk(t([1, NaN, 2]), 2).values // [2, 1]: NaN is never "largest" (it sorts last in both directions); torch ranks NaN largest
```

Fix: reject k < 0 and non-integer k; document the NaN placement.

### F17 `pad` can store a value other than 0 or 1 in a bool tensor (fragile)

`tensor/_cpu/structure.ts:169`: `out.fill(value)` on a `Uint8Array`; the rest of the library keeps bool storage at exactly 0 or 1.

```ts
pad(t([true], bool), [[1, 1]], 5) // bool [5, 1, 5]  numpy [True, True, True]
pad(t([true], bool), [[1, 1]], NaN) // bool [0, 1, 0]  numpy True (NaN is truthy there, here and in cast)
sum(pad(t([true], bool), [[1, 1]], 5)) // 11, not 3
```

Batch 2: 4 of 44 pad cases differ for bool (all of them this). Fix: normalise `value` per dtype once in `pad` (the helper from F06 and `x !== 0` for bool).

### F18 `full(..., NaN, { dtype: 'bool' })` is false, `cast(NaN, 'bool')` is true (wrong result)

`tensor/create.ts:53` and `tensor/ops/_coerce.ts:16-18`: `value ? 1 : 0` is false for NaN; `cast` and `tensor()` use `x !== 0`.

```ts
full([3], NaN, { dtype: 'bool' }) // [0, 0, 0]; numpy [True, True, True]; cast(t([NaN]), 'bool') is [1] here
```

Fix: `value !== 0` in both places (this is also the `scalar` helper behind every weak Python scalar).

### F19 `repeat` accepts counts that numpy rejects (fragile)

`tensor/ops/shape.ts:584`:

```ts
repeat(t([1, 2, 3]), [1, 2]) // [1, 2, 2]: a counts list of the wrong length is truncated; numpy ValueError
repeat(t([1, 2]), [1, 1, 1]) // OmaiError from take ("index 2 out of range"), an indirect message
repeat(t([1, 2]), -1) // empty; numpy ValueError (repeats may not contain negative values)
repeat(t([1, 2]), 1.5) // [1, 1, 2, 2]; numpy casts to 1
```

Fix: require `counts.length === n`, integer counts >= 0.

### F20 `segmentSum`, `scatterAdd` and `bincount` with weights do not check the length of the data (crash or NaN)

`tensor/ops/indexing.ts:429` (segmentSum), `scatterAdd` just above it, `bincount` at 656 (through segmentSum); kernels `tensor/_cpu/structure.ts:225` and `:294`.

```ts
segmentSum(t([1, 2]), I([0, 1, 1]), 2) // [1, NaN]   (the third id reads data[2], which is undefined)
scatterAdd([3], I([0, 1, 2]), t([1, 2]), 0) // [1, 2, NaN]
bincount(I([0, 1, 1]), 0, t([1, 2])) // [1, NaN]
```

NaN appears silently with no error. Fix: check `updates.shape` against the index shape in the ops (the kernels assume it).

### F21 `estimate()` confidence intervals use a 1e-9 approximation of the normal quantile (silent inaccuracy)

`base/results.ts:93,137-160`: a private copy of Acklam's rational approximation (relative error up to 1.15e-9). `numerics` has an accurate `ndtri` (the "no local copies of generic helpers" rule).

```ts
estimate(0, 1, 0.95).interval[1] // 1.959963986120195; exact 1.959963984540054, relative error 8.1e-10
estimate(0, 1, 0.99).interval[1] // 2.5758293064439264; exact 2.5758293035489004, 1.1e-9
estimate(1, -1) // interval [2.96, -0.96]: a negative standard error gives a reversed interval, not an error
estimate(1, NaN) // interval [NaN, NaN]
```

Harmless for practical use, wrong for a test that compares an interval to scipy at 1e-12 (the repository's own tolerance tiers). `base` cannot import `numerics` (layer order), so the fix is to move a short, accurate `ndtri` (or one Newton step on `erfc`) into `base/numbers.ts` and have `numerics` re-export it.

### F22 float64 `sum` is a plain left-to-right sum (silent inaccuracy)

`tensor/_cpu/reduce.ts` (every sum loop): error grows linearly with n.

```ts
// 1e6 values of N(0.5, 1), relative error against math.fsum: library 2.55e-14, numpy (pairwise) 0.0
// 1e5 values: library 6.1e-15, numpy 0.0.  dot (float64): 1.6e-15 at 1e5, numpy 1.3e-15 (BLAS is blocked)
```

Not a bug, but `base` ships `pairwiseSum` and `kahanSum` and the tensor sum uses neither; for large means and variances (`variance` is two-pass on top of `sum`) pairwise accumulation is cheap and matches numpy's rounding behaviour better. Batch 2 spread against numpy for `sum`, `mean`, `var`, `std`: at most 2 ulp (float64) and 7 ulp (float32 mean) on arrays of up to 120 elements.

### F23 Invalid sizes: negative dimensions are accepted and typed-array errors escape as `RangeError` (fragile)

`tensor/_cpu/_util.ts:8` (`wrap` only compares `data.length` with `sizeOf(shape)`), `tensor/create.ts`.

```ts
fromStorage(new Float64Array(5), [-1, -5], 'float64').shape // [-1, -5]: a tensor with negative dimensions
eye(-1) // float64[-1, -1] with one element
zeros([-1]) // RangeError "Invalid typed array length: -1" (not an OmaiError)
zeros([1e16]), arange(0, Infinity) // RangeError; arange(NaN) -> OmaiError "data of length 0 does not fill shape [NaN]"
oneHot(I([0]), -1) // RangeError
zeros([2.5]) // OmaiError "data of length 2 does not fill shape [2.5]" (right outcome, odd message)
```

Fix: one `checkShape(shape)` in `wrap` and in the creation functions: every dimension a non-negative safe integer, else `OmaiError('shape', 'invalid shape [..]')`.

### F24 The gather-scatter kernels have no bounds checks (fragile)

`tensor/_cpu/structure.ts:225` (`takeScatter`) and `:294` (`putAlongAxisAdd`): the ops validate the indices (`wrapIndices` with an op name) but the backend interface is public (`cpu.takeScatter`), and in the last-axis loop an index equal to `size` or -1 writes into the neighbouring row.

```ts
cpu.takeScatter(
  t([
    [1, 2],
    [3, 4],
  ]),
  Int32Array.from([3, 0]),
  1,
  3,
) // [[2,0,0],[5,0,0]]: the 1 landed in row 1 (flat position 3), the 3 was dropped
cpu.takeScatter(
  t([
    [1, 2],
    [3, 4],
  ]),
  Int32Array.from([-1, 5]),
  1,
  3,
) // [[0,0,3],[0,0,2]]: 1 and 4 dropped, 3 and 2 moved to the other row
```

`take`, `takeAlongAxis` and the fast `take` loop do check. Fix: check in the kernels (one comparison per index, as `take` does with `>>> 0`).

### F25 `sumToShape` silently reshapes when the shapes are not broadcast-compatible (fragile)

`tensor/ops/shape.ts:357`: it only reduces axes that are 1 in the target; anything else falls through to `reshape`.

```ts
sumToShape(
  t([
    [1, 2, 3],
    [4, 5, 6],
  ]),
  [3, 2],
) // [[1,2],[3,4],[5,6]]: a reshape, no error
```

It is an internal helper of the derivative rules (autodiff F05 covers a wrong-shape cotangent) but it is exported. Fix: verify that `broadcastShapes(shape, v.shape)` equals `v.shape`.

### F26 Several functions accept invalid arguments that numpy rejects (fragile)

Each was reproduced (203 of the 18,627 cases are "the library returns a value where numpy raises"; 88 of them are the F29 integer-power, bool-subtract and 3e9 cases, the rest are these and F07, F08, F11, F17, F19):
- `diagonal(x, 0, 1, 1)` (axis1 = axis2) returns the diagonal `[1, 4]` of `[[1,2],[3,4]]`; numpy raises.
- `split(x, -1)` returns the whole array; `split(x, 0)` throws correctly. `squeeze(x, [0, 0])` and `flip(x, [0, 0])` accept repeated axes.
- `pad` with a width that crops (`[[-1, 0]]`) works as a crop; `[[-2, -2]]` on 3 elements is a `RangeError`.
- `asTensor(new Int16Array(3))` (and a `BigInt64Array`) throws "ragged nested array: expected a number", a misleading message.

Fix: validate once at the op boundary; these are one-line checks.

### F27 The sign of a zero result differs from numpy in `mod`, `sign` and `sum` (silent inaccuracy)

`tensor/_cpu/elementwise.ts:45` (`pyMod`), `unaryKernels.sign`, `tensor/_cpu/reduce.ts` (identity 0).

```ts
mod(t([-1, 0]), t([1, -5])) // [-0, 0]; numpy [0, -0]  (a zero result takes the sign of the divisor)
sign(t([-0])) // [-0]; numpy sign(-0.0) is 0.0
sum(t([-0])) // 0; numpy -0.0
```

137 batch-1 cases and 5 batch-2 cases differ only by the sign of a zero. It matters for `1 / x` and `atan2`, nowhere else. Low.

### F28 `base`: error, json and numeric helper contracts (API)

- `OmaiError` (`base/errors.ts:43`) takes `(code, message, details)` only: there is no `cause`, so wrapped errors lose the original (`new OmaiError('value', 'm', {}, { cause: e }).cause` is `undefined`).
- `fromJson({ $bigint: 'abc' })` throws a `SyntaxError` ("Cannot convert abc to a BigInt"), not an `OmaiError('schema')` (`base/json.ts:200`). `toJson` of a cyclic object is a `RangeError` (stack overflow).
- `decodeNumber` (`base/json.ts:60`) maps any unknown string to NaN: `decodeNumber('Infinity')` and `('INF')` are NaN, only `'inf'` is Infinity.
- `toJson(tensor)` throws "cannot encode a function" (the `backend` field); there is no tensor serialiser in `tensor`, so dtype and shape round trips exist only through `toJson({ dtype, shape, data })`, which does preserve -0, NaN, Infinity, float32 values and `Float32Array`/`Int32Array` types (checked) and encodes bigint beyond 2^53 as `$bigint`.
- `clamp(5, 10, 1)` is 10 (`base/numbers.ts:88`): with `lo > hi` the order of the comparisons decides; numpy `clip` gives 1. No validation.
- `isClose(0, 1e-300)` is false and `isClose(1e-20, 2e-20)` is false with the defaults `rtol = 1e-9, atol = 0` (`base/numbers.ts:49`): the relative tolerance is measured against `b` only, so a comparison against zero is an exact comparison; the tolerance does not scale to a near-zero reference. The asymmetry is documented in "second list (the reference)" of `allClose`.
- `popcount` is a 32-bit operation (documented): `popcount(2 ** 32 + 1)` is 1, `popcount(2 ** 40 + 3)` is 2.
- `linspaceNumbers(0, 1, 2.5)` is `[0, 0.667]`; `n = 0` gives `[]` while the tensor `linspace` throws for `num = 0` (numpy returns an empty array).
- `register(base, entries)` replaces an entry of the same name without complaint, `registry(entries)` throws on a duplicate (`base/registry.ts`): one name rule, two behaviours.
- `factorialOf` is a running product and not correctly rounded above 22!: relative error up to 7.7e-16 (n = 147), 6.9e-16 at 170.

### F29 Dtype and API policy differences from numpy (API)

Measured; none is a defect on its own, but they are the source of nearly all remaining batch-1 differences and should be one table in the tensor docs.

| Case                                                                                                                                 | Library                                                                  | numpy 2.5                                                               |
| ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| bool op bool (`add`, `mul`, `maximum`, `minimum`, `floorDiv`, `mod`, `square`, `matmul`, `clip`)                                     | int32                                                                    | bool or int8                                                            |
| `sub(bool, bool)`, `neg(bool)`, `sign(bool)`                                                                                         | accepted (int32 result)                                                  | TypeError                                                               |
| `pow(int, int)`                                                                                                                      | float64, negative exponents allowed (`pow(I([0]), I([-4]))` is Infinity) | int dtype, ValueError for a negative exponent                           |
| `floor`, `ceil`, `round`, `trunc` of int32 or bool                                                                                   | float64                                                                  | same dtype (2.1 and later)                                              |
| `add(int32, 2.0)`                                                                                                                    | int32 (a JavaScript 2.0 is the integer 2)                                | float64 (Python float)                                                  |
| `add(int32, 3e9)`                                                                                                                    | float64                                                                  | OverflowError                                                           |
| `where(c, 1, 0)`                                                                                                                     | float64                                                                  | int64                                                                   |
| `meshgrid` of int32 inputs                                                                                                           | float64                                                                  | int32                                                                   |
| `arange`, `linspace`, `logspace`, `eye`, `tri`                                                                                       | float64 unless `dtype` is given                                          | int64 for int arguments                                                 |
| `tril`, `triu` of a vector                                                                                                           | shape `[1, n]`                                                           | `[n, n]`                                                                |
| `variance`, `std` with `n - ddof <= 0`                                                                                               | `OmaiError`                                                              | NaN with a warning (340 of 1,104 batch-2 cases for each of var and std) |
| `argmax(x, undefined, true)`                                                                                                         | keepDims ignored, shape `[]`                                             | shape `[1, ...]` (28 cases in each of argmax and argmin)                |
| `linspace(.., num = 0)`, `geomspace(0, 1, n)`                                                                                        | OmaiError                                                                | empty array, nan values                                                 |
| `diag` of a matrix, `kron` of non-matrices, `dot` above 2-D, `inner` of a scalar, `einsum` without `->` or with `...` (autodiff F28) | OmaiError                                                                | supported                                                               |
| `takeAlongAxis` with a negative index                                                                                                | OmaiError                                                                | wraps (and `take` here does wrap)                                       |

### F30 `argmax`/`argmin` ignore `keepDims` when the axis is undefined (API)

`tensor/ops/reduce.ts:529`: `bind1(argmaxPrimitive, [reshape(v, [-1])], { axis: 0, keepDims: false })`. `argmax(zeros([2,3]), undefined, true).shape` is `[]`; numpy gives `[1, 1]`. One of the rows of F29, listed separately because the argument is accepted and then ignored.

### F31 Mutation, aliasing and identity (API; all behave as documented, written down here because the contract is by convention)

Reproduced; these are the ops that return their input unchanged or share its buffer:
- Same object returned (each checked with `===`): `reshape` to the same shape, `cast` to the same dtype, `concat` of one tensor, `sum(x, [])` (and any reduction with an empty axis list), `transpose` that is the identity, `broadcastTo` to the same shape, `asTensor(tensor)`, `stopGradient`, `roll(x, 0, axis)`, `squeeze(x, [])`.
- Shared buffer: `reshape` (a view, documented: "tensors are immutable, so sharing storage is safe"), and `fromStorage(typed, shape, dtype)` keeps the typed array you pass (`new Float64Array([1,2,3])` then `typed[0] = 7` changes the tensor; `fromVector`, `asTensor(Float64Array)` and `clone` copy). `slice`, `flip`, `take`, `transpose` (non-identity), `broadcastTo` (non-trivial) and `concat` of two or more copy (checked by mutating the input); `pad` copies (from the kernel).
- The tensor object is not frozen (`Object.isFrozen` is false) and `tensor.data[i] = v` works, so the immutability promise (`tensor/tensor.ts:19`) is by contract only; `toFlat` and `toArray` return copies; `reshape` copies the shape array (a later change of the caller's array does not alter it).
- There is no in-place API anywhere in the domain (searched the exports).
- `toArray` of a bool tensor returns the numbers 0 and 1, not booleans; `toArray` of a 0-d tensor returns a number; of shape `[2, 0]` returns `[[], []]`; `item` of a one-element tensor of any rank works and of an empty tensor throws `OmaiError('shape')`.

### F32 Sort, unique and searchsorted are several times slower than a typed-array sort (performance, noisy)

`tensor/_cpu/sort.ts`: the sort is `Array.prototype.sort` with a comparator over index arrays. On 2e5 float64 values (machine at load 37, so read the ratio only): `Float64Array.sort` 16 ms, `sort` 82 ms, `argsort` 80 ms, `unique` of 2e5 distinct values 168 ms (a `Map`), `searchsorted` of 2e5 needles in 2e5 values 119 ms. Rows and columns of a 400 x 500 matrix 37 ms each. Not a correctness problem; a typed-array radix or merge sort on `(value, index)` pairs would be 3 to 5 times faster. Everything else that was timed (`diagonal` 13 ms for 1000 x 1000, `nonzero`, `repeat`, `meshgrid`, `oneHot`, `bincount`, `tril` all under 15 ms for 1e5 to 1e6 elements) is fine.

---

## 3. What is solid

Compared with numpy (value, shape and dtype; counts are cases, "match" includes int64-versus-int32 as a policy):

| Area                                                                                                                                                                                                                                                                                          | Cases               | Result                                                                                                                                                                                                                                                                                                                                                    |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `add`, `sub`, `mul`, `div`, `maximum`, `minimum`, `floorDiv`, `mod`, `pow`, `arctan2`: all 16 dtype pairs, 24 shape pairs each, specials (NaN, +-Infinity, +-0, 1e308, 5e-324, INT_MIN, INT_MAX)                                                                                              | 4,000               | identical, including floor-division and modulo with negative operands, mixed int/float promotion (`int32 + float32` is float64 in both), NaN propagation, 0 / 0, Infinity / Infinity, `pow(1, NaN)`; the only differences are F02, F27, F29                                                                                                               |
| the six comparisons and `logicalAnd`/`Or`/`Xor` (all dtype pairs and shapes)                                                                                                                                                                                                                  | 2,448               | identical (NaN compares false, -0 equals 0)                                                                                                                                                                                                                                                                                                               |
| weak Python scalars (`x + 2`, `x * 0.5`, `x // 3`, `2 ** x`, 3e9, 1e10, -3, 0)                                                                                                                                                                                                                | 896                 | identical apart from F29 (`2.0`, 3e9)                                                                                                                                                                                                                                                                                                                     |
| 33 unary functions: `exp`, `log`, `sqrt`, trig, hyperbolic, inverse, `floor`, `ceil`, `trunc`, `round` (half to even), `abs`, `neg`, `sign`, `square`, `reciprocal`, `relu`, `isnan`, `isfinite`, `isinf`, `logicalNot` on random data (4 dtypes) and the special sweep (float64 and float32) | 726 (660 + 66)      | float64 within 2 ulp (and mostly 0); float32 within 2 ulp; round half to even right at 0.5, 1.5, 2.5, -0.5 (`-0`), 0.49999999999999994, 4503599627370497; no mismatch except F01, F27                                                                                                                                                                     |
| `cast` among float64, float32, int32, bool                                                                                                                                                                                                                                                    | 36 + 2 edge vectors | identical apart from F06 (overflow, NaN and Infinity to int); float to float32 overflow gives Infinity, subnormals survive, -0 survives                                                                                                                                                                                                                   |
| `where` (3 condition dtypes x 4 x 4, five shape combinations including zero-size)                                                                                                                                                                                                             | 240                 | identical                                                                                                                                                                                                                                                                                                                                                 |
| `sum`, `prod`, `max`, `min`, `mean`, `any`, `all` over every axis, negative axes, tuples, `[]`, keepdims, ten shapes including `[]`, `[0]`, `[2,0,3]`                                                                                                                                         | 4,416               | identical (floats within 2 ulp for sum and mean on at most 120 elements); `max` of an empty axis raises on both sides; `mean` of an empty array is NaN on both                                                                                                                                                                                            |
| `variance`, `std` (ddof 0, 1, 2)                                                                                                                                                                                                                                                              | 2,208               | of the 1,528 cases with `n - ddof > 0`, 1,502 agree (float64 within 2 ulp, float32 within 3 ulp); the other 26 are `std` of data containing +-1e308, where the library now returns a finite value and numpy overflows to Infinity (the scaled `variance` and `norm` that main gained from the autodiff review); the 680 remaining cases are the F29 throw |
| `argmax`, `argmin` (ties, NaN, all dtypes, keepdims)                                                                                                                                                                                                                                          | 624                 | identical (first extreme, first NaN) apart from F30                                                                                                                                                                                                                                                                                                       |
| `cumsum`, `cumprod`, forward and reverse                                                                                                                                                                                                                                                      | 624                 | identical up to the F12 overflow cases                                                                                                                                                                                                                                                                                                                    |
| `logsumexp` against scipy over the same axes grid                                                                                                                                                                                                                                             | 552                 | within 3 ulp where the result is not near zero (the 3,200 ulp figure is a result of about 1e-3 with an absolute error of 1e-16 from the shift, not a defect)                                                                                                                                                                                              |
| `reshape` (including `-1`), `transpose`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`, `concat` (also mixed dtypes), `stack`, `tile`, `broadcast_to`, `flip`, `trace`                                                                                                                     | 404                 | identical, errors agree except F15, F26                                                                                                                                                                                                                                                                                                                   |
| `matmul` (17 shape pairs, 16 dtype pairs, batch broadcast, vector cases, zero-length contraction), `dot`, `vdot`, `outer`, `inner`, `kron`, `tensordot`, `einsum` (28 specs)                                                                                                                  | 434                 | identical up to summation order (float64 within 5 ulp; mixed float32/float64 within 18 ulp, because of the float32 accumulation of F04); errors agree except F14 and the F29 limits                                                                                                                                                                       |
| `sort`, `argsort` (ascending and descending, stable ties, NaN last, 0-size)                                                                                                                                                                                                                   | 208                 | identical                                                                                                                                                                                                                                                                                                                                                 |
| `searchsorted`, `unique`, `nonzero`, `maskedSelect`, `bincount`, `slice` (integer arguments, negative and out-of-range bounds and steps), `take`, `takeAlongAxis` (valid indices)                                                                                                             | 238                 | identical (every failure is F07, F08, F11 or F29)                                                                                                                                                                                                                                                                                                         |
| `zeros`, `ones`, `full` (finite values), `arange` (24 triples), `linspace` (13 of 14), `logspace`, `geomspace`, `eye`, `tri`, `diag`, `indices`, `meshgrid` (float)                                                                                                                           | 203                 | identical (`arange` differs from numpy by 1 to 4 ulp because numpy computes `start + i * ((start + step) - start)`; the library's `lo + i * step` is the more accurate one)                                                                                                                                                                               |

Fast paths against the generic routes, 55,900 comparisons in the runs with the structured shape generator (an earlier run of 12,900 with unstructured shapes also had none; bit for bit, `Object.is` with any NaN equal, shapes of rank 0 to 8 with size-1 axes, zero-size axes, patterns that need more than four merged axes (39 of the 1,500 (shape pair, dtype) evaluations in the larger run had no plan and took the general path), float64, float32 and int32, NaN, +-Infinity, +-0, 1e308, 5e-324):

| Fast path                                                                                                                                   | Comparisons           | Mismatches |
| ------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- | ---------- |
| `binary` (10 ops) against `map2Indexed` with the scalar kernels                                                                             | 3 x 10 x 650 = 19,500 | 0          |
| `compare` (6 ops) against `map2Indexed`                                                                                                     | 11,700                | 0          |
| `where` against `whereIndexed`                                                                                                              | 1,950                 | 0          |
| `broadcastTo` against `broadcastToIndexed`                                                                                                  | 1,950                 | 0          |
| `reduce` (sum, prod, max, min; random axis subsets, keepdims on and off) against an ascending-order reference loop                          | 15,600                | 0          |
| `take`, `takeAlongAxis`, `takeScatter`, `putAlongAxisAdd` (float64 and int32) against naive loops                                           | 5,200                 | 0          |
| fused `logsumexp` against the composition (a backend without the fused kernel), random float64 cases with NaN and infinities, adjacent axes | 1,500                 | 0          |

The fast paths are not bit-identical to numpy for sums (nor claimed to be): the summation order is the storage order. Measured spread against numpy for sums is in F22 and the table above.

`base`: `roundHalfEven` (every half-way case, `-0.5` to `-0`, NaN, Infinity, 2^52 + 1), `kahanSum` (the Neumaier form: `[1e16, 1, -1e16, 1]` gives 2; infinities propagate and an intermediate overflow gives Infinity, as a naive sum does), `pairwiseSum`, `maxOf`/`minOf` (NaN propagates), `logSumExpOf` (empty, `-Infinity`, `Infinity`), `logAddExp` (NaN, `-Infinity`, `Infinity`, 1000 + 1000), `sigmoidOf(+-800)`, `gcdOf`, `varianceOf`/`meanOf` (empty, ddof larger than n), `quantileOf` (apart from numerics F07), `heap` (300 random runs against `sort`, 0 mismatches), `JsonSchema`/`toJson`/`fromJson` round trips (NaN, +-Infinity, -0, bigint beyond 2^53, `Float32Array`, `Int32Array`, `Uint8Array`, key `__proto__`, user keys that start with `$`), `OmaiError` (`code`, `details`, `isOmaiError` with a code, `assertFinite`, `assertShape` with `-1` wildcards, `invariant`), `VERSION` equal to the package version. `Vec2`, `Vec3`, `Vec4` and `Complex` in `base/vectors.ts` are type aliases only: there are no helper functions to test. There is no ids or hashing module in `base` (hash functions live in `text/hashing.ts` and `sketches/hashing.ts`, not examined here).

Shape validation: broadcast, matmul, reshape, concat, stack, squeeze, transpose (full length), expand_dims, sum and argmax axes all throw `OmaiError` with code `shape` (or `value` for argument values) and a message that names both shapes; axis NaN, 0.5 and 3 of rank 2 are rejected with "axis ... is out of range for rank 2"; repeated axes (`[0, -2]` of rank 2) are rejected.

---

## 4. Test gaps

The domain has 29 source files and 17 test files (about 3,100 lines of test, mostly `degenerate.test.ts`, `kernels.test.ts`, `indexing.test.ts`, the golden test and five property tests). Behaviour with no test, by file:
- `tensor/tensor.ts` (no test file): `tensor()` of nested arrays (ragged errors, bool coercion, int32 wrap, `[]` and `[[], []]`), `fromStorage` aliasing, `asTensor` of other typed arrays, `toArray` of a bool and a 0-d tensor, `item`.
- `tensor/shape.ts` (no test file): `normaliseAxes` with negative, repeated and NaN axes, `broadcastShapes` with zero-size dimensions.
- `tensor/ops/arithmetic.ts`: int32 overflow of add, mul, neg and abs; integer division and modulo by zero (they give 0, as numpy does); weak-scalar typing (`add(int32, 2.0)`); `mod` and `floorDiv` signs of zero; bool arithmetic dtypes.
- `tensor/ops/math.ts`: NaN through `relu`, `softplus` and `step`; the dtype returned by `floor`, `ceil`, `round` and `trunc` for integer input.
- `tensor/ops/reduce.ts`: `softmax` and `logSoftmax` at large logits and in float32; `logsumexp` in float32 (only float64 takes the fused path, and the two paths are not compared); `variance` and `std` with `n - ddof <= 0`; int32 sums past 2^31; `argmax` with `keepDims` and no axis; `norm` with `ord` 0, 1, Infinity, -Infinity and fractional.
- `tensor/ops/indexing.ts`: `searchsorted` with NaN, Infinity and a 2-D `sorted`; `slice` with a non-integer, NaN or huge bound; `take` with a float, NaN, bool or beyond-int32 index; `topk` with k negative and with NaN; `segmentSum`, `scatterAdd` and `bincount` with mismatched lengths; `oneHot` out of range and with n < 0; `unique` of -0 and NaN; `nonzero` of 0-d.
- `tensor/ops/shape.ts`: `roll` on a zero-length axis and with a fractional shift; `chunk` with n <= 0, Infinity and NaN (only the torch size table is tested); `repeat` with a wrong-length, negative or fractional count; `pad` of a bool tensor and with a negative width; `split` with invalid sections; `transpose` with a short permutation; `sumToShape` with incompatible shapes; `tile` with a zero or negative repeat.
- `tensor/ops/linear.ts`: `tensordot`, `inner` and `dot` over a zero-length axis; `einsum` with a zero-size operand; `diagonal` with repeated axes; `kron` and `dot` rank limits.
- `tensor/ops/compare.ts` (no test file of its own): `allclose` with Infinity, NaN, float32, broadcasting and tolerance on the second argument only.
- `tensor/create.ts`: `arange` with NaN, Infinity and a huge count; `full` with NaN into bool and an out-of-range value into int32; negative or fractional sizes; `meshgrid` dtype; `eye` negative.
- `tensor/_cpu/structure.ts`: bounds of `takeScatter` and `putAlongAxisAdd` (the property tests only use valid indices); float32 matmul accuracy at large k.
- `tensor/_cpu/reduce.ts` and `_cpu/elementwise.ts`: int32 `prod` and `mul` past 2^53; `cast` of out-of-range floats.
- `tensor/_cpu/sort.ts` (no test file): descending order of ties and NaN is asserted nowhere except through `topk`.
- `base/numbers.ts` (258 test lines): `range` with a fractional step (and its element count), `argmaxOf` with NaN, `clamp` with `lo > hi`, `isClose` with a zero reference, `factorialOf` accuracy against exact values, `popcount` at 32 bits, `linspaceNumbers` with a non-integer n.
- `base/json.ts`: invalid `$bigint`, cyclic input, `decodeNumber` with an unknown string.
- `base/errors.ts`: no `cause`.
- `base/results.ts`, `base/options.ts`, `base/complex.ts` (no test files): the quantile accuracy of `estimate`, a negative or NaN standard error, `formatResult` with `digits` 0, `numberOr`, the complex helpers (`cdiv` by zero, overflow in `cabs`).

## 5. Improvements

1. One shared integer-argument validator (`toIndex` / `checkInt`) for slice bounds, take indices, shifts, repeats, chunk counts, sizes and axes; it closes F07, F08, F09, F13, F16, F19, F23 and part of F26 in one place, and the `?? 0` fallbacks in the kernels (`data[i] ?? 0`) then never hide a bad index.
2. One `toInt32` conversion (saturating, NaN to 0) and one `toBool` (`x !== 0`) in `dtype.ts`, used by `cast`, `full`, `scalar`, `tensor`, `pad` and `indexTensor` (F06, F17, F18).
3. int32 arithmetic through `Math.imul` and a float64 row accumulator for float32 matmul (F02, F04); no change of loop order.
4. `softmax` as `exp(x - max) / sum` (F05).
5. Make `_cpu/reduce.ts`'s generic strided path an export (like `map2Indexed`) so the reduce property test can compare against the library's own generic route and not against a reference written in the test.
6. A tensor serialiser pair (`tensorToJson`, `tensorFromJson`) next to `toJson`, with dtype and shape, so a tape and a fixture can carry tensors (today only `{ dtype, shape, data }` by hand).
7. Document in `tensor.ts` that `data` is writable, that `fromStorage` keeps the buffer, and which ops return their input (F31); optionally `Object.freeze` the tensor object and its shape in development builds.
8. One "dtype policy" page in the tensor docs (F29), generated from the table in the tests (`dtype.test.ts` has the rows).
9. Replace the private Acklam quantile in `base/results.ts` with an accurate `ndtri` (F21); add `cause` to `OmaiError`; make `fromJson` throw `OmaiError('schema')` for a bad `$bigint`.
10. `base.range`, `argmaxOf` and `argminOf` to follow the tensor semantics (F03, F10).
11. Use `pairwiseSum` (or a blocked loop with several accumulators) in the float64 sum loops (F22); it is the same cost.
12. Add the tests listed in section 4; the differential harness could become an oracle case set (`oracle/cases/tensor/`) for the families that passed, since all of them are cheap and deterministic.

## 6. What I could not examine

- `tensor/complex.ts` (288 lines), `tensor/format.ts`, and the transformation layer (`primitive.ts`, `traced.ts`, `batching.ts`, `pytree.ts`): the derivative rules, vmap batching rules and pytree limits are the autodiff review's; complex tensors were not exercised.
- Platform: arm64 and Node 24 only. The numpy references for float to int conversion are platform-defined (x86 differs), and `Math.exp`, `Math.sin` and the like are V8's; an x64 run might differ in the last ulp of the transcendental functions.
- int64 and uint dtypes do not exist; the large-integer round trip beyond 2^53 was therefore checked only for `base.toJson` bigint.
- Timing and memory: the machine load (up to 121) made every timing a rough ratio; the memory behaviour of allocation failure was seen only through the typed-array errors and the `chunk` abort.
- A GPU or WASM backend: none exists; the `Backend` interface was read but its contract for a second implementation was not tested.
- `text/hashing.ts` and `sketches/hashing.ts` (hash functions and collisions): not part of `base` or `tensor`.
- The fixtures and the oracle: read only; the differential cases use numpy directly and were not added to `oracle/cases`.
