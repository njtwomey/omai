# Core review: tensor and base, efficiency (2026-11-28)

Where `packages/engine/src/lib/tensor` (the CPU kernels in `_cpu/`, the primitives and their derivative rules in `ops/`, storage
and dtypes) and `packages/engine/src/lib/base` spend time or memory they do not need to, and where their design makes the code
built on them slower. All paths are relative to `packages/engine/src/lib/`. It builds on `docs/perf/small-tensor-overhead.md`
(the cost of one operation on a small tensor) and `docs/perf/core-efficiency-audit.md` (the engine-wide audit) and does not
repeat them; the correctness reviews of the same area (`docs/core-tensor-base-review.md`,
`docs/code-review/findings/foundations.md`) are cited where an open item of theirs still matters for speed (section 7). No
source was changed.

## How it was measured

Node 24.22.1 on macOS (Apple silicon), the engine source run directly (`node --conditions=source
--experimental-transform-types`), source at fc06f39bb. Timings are medians of batches after a warm-up of a quarter of the
budget, one process per measurement, `nice -n 15`. Profiles were taken with `node --cpu-prof` (100 µs interval) and
aggregated by self time. The machine was shared with other agents (load average 12 to 17), so single figures carry 20 to 30%
noise; every before-and-after figure below was measured back to back, and the ones that matter were repeated.

Fixes were prototyped in a scratch copy of `lib/` (outside the repository), each behind an environment switch, so the same
workload ran with and without it. Prototypes described as bit-identical were checked element by element with `Object.is`
against the library's output (signed zeros, NaN, infinities, ties included). The realistic workloads were:

| Workload          | What it runs                                                                          | Time today    |
| ----------------- | ------------------------------------------------------------------------------------- | ------------- |
| MLP step          | `grad` of a 10-32-32-3 ReLU network with cross-entropy on 64 rows, then an SGD update | 540 µs        |
| tanh MLP step     | 10-32-1 tanh network, squared error, 64 rows                                          | 160 µs        |
| attention         | `grad` of `sum(softmax(Q K^T / 4) V)`, 32 tokens x 16                                 | 150 µs        |
| logistic NLL      | value and gradient of `mean(softplus(X w) - y X w)`, 300 x 6                          | 72 to 76 µs   |
| BCE with logits   | value and gradient of `binaryCrossEntropyWithLogits` (`losses`), 1,000 logits         | 310 to 334 µs |
| cross-entropy     | value and gradient of `crossEntropy` (`losses`), 256 x 10 logits, integer labels      | 130 to 148 µs |
| normal likelihood | value and gradient of a normal log-likelihood of 1,000 points in (mean, log sd)       | 50 to 56 µs   |
| quadratic form    | `grad` of `0.5 x^T A x`, d = 10 (the shape of an HMC target)                          | 11 to 15 µs   |

## 1. Summary

The area is in good shape where the earlier work went: the elementwise kernels run the common broadcast layouts as plain row
loops (bit-identical to the general path), the hot unary kernels have loops of their own, plain numbers skip the 0-d tensor,
`toFlat` is a loop, `logsumexp` of a concrete tensor is fused, reverse mode releases cotangents as it goes and skips the
cotangents of constants in the binary and matmul rules, and every tensor primitive has a batching rule (no loop fallback in
`vmap` from this domain). An `exp` of 100,000 values runs at the speed of a hand-written loop.

What matters most now:
1. **The matrix product is a naive loop and is the largest single cost of every neural workload.** `matmul` is 45% of an MLP
   step. A 4 x 4 register-tiled kernel that adds the same terms in the same order is bit-identical and 3 to 4 times faster (256^3:
   21 ms to 5.2 ms); the MLP step drops from 540 to 290 µs and attention from 150 to 85 µs (TB-1). The backward pass also
   transposes both operands into fresh arrays before each product; kernels that read the transposed operand directly are
   bit-identical and remove those copies (TB-9).
2. **Composite operations pay for every intermediate array.** `softplus` is ten primitives (seven times the cost of `exp`
   forward and ten times backward); it sits under binary cross-entropy with logits, Bernoulli logits, the softplus bijector,
   SVGP and the VI guides. A fused primitive halves the logistic NLL (76 to 38 µs) and makes BCE with logits 2.1 to 2.7 times
   faster (TB-4). `relu`, `softmax` and `logsumexp` under a transform have the same shape of problem on a smaller scale (TB-11,
   TB-13, TB-21).
3. **Small kernel habits that cost a constant factor everywhere**: comparisons written as `c ? 1 : 0` compile to a branch that
   mispredicts on real data (4.4 times slower than a branch-free form, TB-2); derivative rules probe the whole input with
   `TypedArray.prototype.some(closure)` (20 times slower than `indexOf`, 9% of a cross-entropy step) and, inside `vmap`,
   throw and catch an error on every call (TB-3); the copies and strided reductions call a closure per element (transpose 4
   times slower than a loop, TB-10). All of these are bit-identical fixes.
4. **Two correctness defects in the same probes**: the slope of `tanh` is chosen for the whole tensor from a concrete look at
   its values, so an element's gradient changes in its last bits with the other elements, and under `vmap` the accurate form for
   large |x| is skipped (relative error 1.6e-9 at x = 9.5, exactly 0 beyond about 19) (TB-5); `vmap(grad(logsumexp))` gives NaN
   on a lane that holds +Infinity, where the unbatched gradient is [0, 1, 0] (TB-6). Both will be hit more often once Hessians and
   Jacobians run through `vmap` (the agent on `autodiff/transforms.ts` is doing that now).
5. **Allocation is the floor for tensors of 9 to a few thousand elements.** V8 keeps typed arrays of at most 64 bytes on the
   heap (25 ns) and gives anything larger an off-heap backing store: 350 ns for 9 to 16 float64 values, 0.85 µs for 400, 1.8 µs
   for 1,000, against 20 ns for a view on a shared buffer. Allocation is 20 to 34% of the profile of the gradient workloads on
   10 to 1,000 elements. A slab allocator makes them 1.2 to 1.8 times faster but, used naively, keeps 634 MB alive where 9 MB
   is needed when small results are retained; this is a design decision for the owner (TB-23).

With the bit-identical fixes TB-1, TB-2, TB-3, TB-7, TB-8 and TB-11 prototyped together, the MLP step went from 540 to 250 µs, attention
from 154 to 87 µs, the tanh MLP from 164 to 122 µs; with the fused `softplus` as well, BCE with logits from 311 to 151 µs and the
logistic NLL from 73 to 36 µs.

## 2. Findings, ranked

Ranked by the gain on a realistic caller times the ease of the fix. "Bit-identical" means the prototype matched the library
with `Object.is` on every element. Effort: small (under a day with tests), medium (one to three days), large (a design change).

| ID    | Finding                                                                    | Where                                                                                     | Measurement                                                                      | Gain                                     | Risk                            | Effort |
| ----- | -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ---------------------------------------- | ------------------------------- | ------ |
| TB-1  | `matmul` is an unblocked i-p-j loop                                        | `tensor/_cpu/structure.ts:62-70`                                                          | 256^3 21 ms, tiled 5.2 ms; MLP step 540 to 290 µs                                | 3-4x on products, 1.8x on NN steps       | none                            | small  |
| TB-2  | Comparisons and the bool cast branch per element                           | `tensor/_cpu/broadcast.ts:227-264`, `_cpu/elementwise.ts:85-92,319`                       | `lessEqual` of 1e5 581 to 131 µs                                                 | 4x on masks; `relu` 1.8x                 | none                            | small  |
| TB-3  | Derivative rules scan with `.some(closure)` and throw inside `vmap`        | `tensor/ops/reduce.ts:42-50,624-630`, `ops/math.ts:48-58`                                 | 19 µs of a 130 µs cross-entropy step; 3.8 µs a throw                             | 10-15% on softmax losses                 | none                            | small  |
| TB-4  | `softplus` is ten primitives                                               | `tensor/ops/math.ts:419-425`                                                              | BCE with logits 334 to 124 µs; logistic NLL 76 to 38 µs                          | 2-2.7x on its callers                    | gradient last bits (avoidable)  | small  |
| TB-5  | `tanh` slope chosen for the whole tensor; wrong under `vmap` (correctness) | `tensor/ops/math.ts:48-58`                                                                | 1,866 of 1,999 gradients change bits with a neighbour; 1.6e-9 error under `vmap` | correct, reproducible gradients          | last bits                       | small  |
| TB-6  | `logsumexp` under `vmap`: NaN gradient on a +Infinity lane (correctness)   | `tensor/ops/reduce.ts:624-690`                                                            | `vmap(grad)` [0, NaN, 0], loop [0, 1, 0]                                         | correct result                           | none                            | small  |
| TB-7  | A reduction allocates its result twice                                     | `tensor/_cpu/reduce.ts:115,161-163`                                                       | `sum(10x10, 0)` 1.85 to 1.07 µs                                                  | 0.4-0.8 µs a reduction                   | none                            | small  |
| TB-8  | `where` ignores `needs`                                                    | `tensor/ops/compare.ts:71-76` (also `ops/shape.ts:103-113`)                               | `relu` gradient of 1e5 2.24 to 1.56 ms                                           | 30% on masked gradients                  | none                            | small  |
| TB-9  | The matmul rule transposes both operands into copies                       | `tensor/ops/linear.ts:40-48`                                                              | A^T B 32x64x32 98 to 24 µs; 256^3 21.2 to 5.7 ms                                 | removes ~30% of a tiled backward product | none                            | medium |
| TB-10 | Strided copies and reductions call a closure per element                   | `tensor/_cpu/_util.ts:45-74` and its users                                                | transpose 500^2 2.43 to 0.56 ms; non-adjacent sum 8x the adjacent one            | 2-5x on layout ops                       | none                            | small  |
| TB-11 | `relu` is a comparison and a `where`                                       | `tensor/ops/math.ts:440-444`                                                              | forward 1e5 1.35 to 0.19 ms; gradient 2.69 to 1.15 ms                            | 2-7x at large widths                     | none                            | small  |
| TB-12 | Sorting is a comparator sort; `topk` sorts everything                      | `tensor/_cpu/sort.ts:12-29`, `ops/indexing.ts:535-704`                                    | argsort 1e5 36 to 13.4 ms, 1e3 204 to 42 µs                                      | 2.7-5x; `topk` far more                  | none                            | medium |
| TB-13 | `softmax` of a concrete tensor is not fused                                | `tensor/ops/reduce.ts:709-718`                                                            | 8.4 µs at 300 against 3.2 µs for the fused `logsumexp`                           | about 2x on inference                    | none                            | small  |
| TB-14 | `quantileOf` sorts a copy on every call                                    | `base/numbers.ts:504-524`                                                                 | five quantiles of 1e4: 3.3 ms, one sort 0.66 ms                                  | 3-5x on summaries                        | none                            | small  |
| TB-15 | `toRows` builds rows with nested `Array.from` closures                     | `base/numbers.ts:560-562`                                                                 | 1000 x 10: 572 µs, a loop 12 µs                                                  | 47x                                      | none                            | small  |
| TB-16 | `tensor()` flattens through a `number[]`                                   | `tensor/tensor.ts:58-108`                                                                 | flat list of 1,000: 16.8 to 4.3 µs                                               | 1.4-4x                                   | none                            | small  |
| TB-17 | `cumsum` and `cumprod` branch per element and walk columns                 | `tensor/_cpu/reduce.ts:285-302`                                                           | 1000 x 100: 380 to 200-220 µs                                                    | 1.8x                                     | none                            | small  |
| TB-18 | The shared loops are polymorphic over four storage types                   | `tensor/_cpu/elementwise.ts:109-249`, `_cpu/broadcast.ts:185-264`, `_cpu/reduce.ts:27-91` | float64 `add` of 1e5 191 to 284 µs once other dtypes have run                    | 1.3-1.5x on float64 kernels              | none                            | medium |
| TB-19 | Narrow broadcast rows cost a megamorphic call each                         | `tensor/_cpu/broadcast.ts:104-174`                                                        | `add([10000, 3], [3])` 149 µs, same shape 66 µs                                  | 2.2x on narrow rows                      | none                            | small  |
| TB-20 | Costly rules for `maximum`/`minimum`/`clip`, `pow(x, 2)`, `sigmoid`        | `tensor/ops/arithmetic.ts:75-105,253-255,412-414`, `ops/math.ts:82`                       | `clip` gradient 3.9 ms against 1.5 ms for `abs`; `pow(x, 2)` 3x `square`         | 1.5-3x on those ops                      | gradient bits for `pow` (check) | small  |
| TB-21 | `logsumexp`, `logSoftmax`, `softmax` under a transform are 8-10 primitives | `tensor/ops/reduce.ts:637-735`                                                            | gradient of 2,560: 82 to 54 µs; cross-entropy a further 10%                      | 1.3-1.5x                                 | gradient last bits              | medium |
| TB-22 | Sums use one accumulator; `pairwiseSum` recurses with a closure            | `tensor/_cpu/reduce.ts:27-91,131-152`, `base/numbers.ts:138-150`                          | 1e6: 1.03 to 0.57 ms; `pairwiseSum` 4x a plain loop                              | 1.8x on sums, 4x on `meanOf`             | last bits of every sum          | medium |
| TB-23 | Typed arrays above 64 bytes cost 0.35-1.8 µs to allocate                   | `tensor/dtype.ts:40-63` (and direct `new Float64Array` sites)                             | 20-34% of small gradient workloads; slab 1.2-1.8x faster                         | 1.2-1.8x on small tensors                | memory retention                | large  |

### TB-1. `matmul` is an unblocked i-p-j loop

- Where. `tensor/_cpu/structure.ts:62-70` (float64), `:42-60` (float32 and int32 with a float64 row buffer).
- Evidence. The loop reads one element of A, then streams a row of B into a row of C, re-reading C on every step: about 1.3 ns
  a multiply-add. A kernel that keeps a 4 x 4 block of C in sixteen locals over the whole p loop (rows of A and four columns of B
  at a time), with a plain i-p-j tail for the edges, adds the terms of every output in the same order from zero, so it is
  bit-identical; checked on ten shapes from 300 x 6 x 1 to 256^3:

  | m x k x n       | today   | 4 x 4 tiled |
  | --------------- | ------- | ----------- |
  | 64 x 10 x 32    | 29.0 µs | 9.3 µs      |
  | 64 x 32 x 32    | 88.7 µs | 22.5 µs     |
  | 128 x 64 x 64   | 678 µs  | 170 µs      |
  | 500 x 50 x 50   | 1.64 ms | 0.47 ms     |
  | 256 x 256 x 256 | 21.0 ms | 5.2 ms      |

  End to end in the prototype: MLP step 536 to 294 µs, attention 147 to 84 µs, tanh MLP 162 to 138 µs. In the MLP profile
  `matmul` is 45% of the samples today and 29% after.
- Who pays. Every `Linear` layer, attention and einsum contraction (`nn`, 790 `matmul` calls in 237 files), the derivative
  rules of `numerics/linalg` (`lu.ts`, `eigh.ts`, `equations.ts` multiply matrices with `matmul`), kernel matrices, `tensordot`
  and `einsum` (which reduce to `matmul`). The factorisations in `numerics/linalg/_kernels.ts` have their own loops (another
  agent's work).
- Fix. The tiled kernel for float64; the float32 and int32 paths take the same tiling with float64 accumulators (rounded once at
  the store, as now) and `Math.imul` with `| 0` for int32. A property test compares the kernel with the plain loop with
  `Object.is`.
- Gain. 3 to 4x on products above about 8 x 8; 1.8x on an MLP step. Risk: none (same additions in the same order). Effort: small.

### TB-2. Comparisons and the bool cast branch per element

- Where. `tensor/_cpu/broadcast.ts:227-264` (`compareRows`), `tensor/_cpu/elementwise.ts:85-92` (`compareKernels`, the
  general path), `:319` (`cast` to bool).
- Evidence. `out[j] = a <= b ? 1 : 0` compiles to a conditional branch, which mispredicts on data whose outcome is not
  predictable: a raw loop takes 535 µs on 100,000 random values and 93 µs on the same values sorted. `Number(a <= b)` (or
  `+(a <= b)`) is branch-free: 62 µs. In the library prototype `lessEqual(x, 0)` of 100,000 values went from 581 to 131 µs and
  the forward `relu` from 1.35 to 0.74 ms. The values written are the same 0 and 1.
- Who pays. Every mask: `relu`, `step`, the `where` conditions of `softplus`, `clip` and the `maximum`/`minimum` rules, the
  `equal(x, out)` of the `max`/`min` reduction rules, `any`, `all`, the logical operations (built from comparisons),
  `allclose`, and masks built by callers (658 `where` calls in 161 files).
- Fix. `Number(...)` in the eighteen row loops and the six scalar kernels; `Number(x !== 0)` in `cast` to bool. The `where`
  row loops stay branchy (a numeric select is not branch-free in JavaScript); TB-11 removes the `where` from `relu`.
- Gain. 4 to 8x on comparisons of unpredictable data. Risk: none. Effort: small.

### TB-3. Derivative rules scan with `.some(closure)` and throw inside `vmap`

- Where. `hasPositiveInfinity` (`tensor/ops/reduce.ts:624-630`, every `logsumexp`, `logSoftmax` and `softmax` under a
  transform), `containsZero` (`:42-50`, the `prod` and `cumprod` rules), `tanhSlope` (`tensor/ops/math.ts:48-58`).
- Evidence. `Float64Array.prototype.some` with a callback costs 7.5 ns an element: 19 µs on 2,560 values and 737 µs on
  100,000, against 0.9 µs and 34 µs for `indexOf(Infinity)`. `hasPositiveInfinity` and its callback are 9% of the samples of
  a `crossEntropy` value-and-gradient step on 256 x 10 logits; replacing it with `indexOf` took the step from 148 to 123 µs
  (medians of three back-to-back pairs). Inside `vmap` the concrete value cannot be read, so each probe constructs and catches
  an `OmaiError`: 3.8 µs a call (`vmap(grad(sum(tanh)))` on 64 x 8 takes 30 µs, the same with `sigmoid` 19 µs).
- Who pays. Every softmax-based loss, policy and mixture under `grad` (`logsumexp` and `logSoftmax` appear in 59 files), tanh
  networks, and every `vmap` over these rules (per-example gradients, and Hessians once `jacfwd` runs through `vmap`).
- Fix. `indexOf(Infinity) !== -1` and `indexOf(0) !== -1` (strict equality, so -0 counts as zero, as `e === 0` does); a plain loop
  for the `tanh` bound; and an exception-free probe: `concreteData` (`ops/reduce.ts:124`) already walks the primals without
  throwing and should replace the `primalOf` + `try`/`catch` pairs. TB-5 and TB-6 change what the probes are used for.
- Gain. 10 to 15% on softmax losses; 4 µs per rule call inside `vmap`. Risk: none (a choice of formula only). Effort: small.

### TB-4. `softplus` is ten primitives

- Where. `tensor/ops/math.ts:419-425`: `greater`, three `where`, `neg`, two `exp`, two `log1p`, `add`. Both branches are
  computed for every element.
- Evidence. Forward on 300 values 17.7 µs (`exp` 2.4 µs); on 100,000 values 7.0 ms (`exp` 1.27 ms); gradient on 100,000 values
  13 to 17.6 ms (`exp` 1.8 ms). A primitive with one kernel (`x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))`, the same operations as
  each branch of the composite, so the forward values are bit-identical, NaN included) and the rule `g * sigmoid(x)`: forward
  2.1 ms and gradient 5.3 ms on 100,000; `binaryCrossEntropyWithLogits` on 1,000 logits 334 to 124 µs; the logistic NLL on
  300 x 6 76 to 38 µs.
- Who pays. 95 calls in 39 files: `losses` (binary cross-entropy with logits through `logSigmoid`, margin, ranking, regression,
  generative), `dists` (Bernoulli and binomial logits, the softplus bijector, exponential families, relaxed distributions),
  `gp/svgp-likelihood.ts`, the variational guides, `nn` activations and blocks, `rl/policies.ts`, `survival/aft.ts`,
  `message-passing/numerics`.
- Fix. A unary primitive with its kernel, the `sigmoid` rule for `jvp` and `vjp`, and a batching rule from the factory; the
  composite stays as the reference in the conformance test.
- Gain. 2 to 2.7x on its callers. Risk: the gradient differs from the composite's in the last bit (measured: one ulp at 0.3),
  because the composite's derivative is `1 - e / (1 + e)` for x > 0. A derivative kernel that evaluates the composite's own
  formulas per branch would keep the bits; which one is an owner decision (section 4). Effort: small.

### TB-5. The `tanh` slope is chosen for the whole tensor, and is wrong under `vmap` (correctness)

- Where. `tensor/ops/math.ts:48-58`.
- Evidence. The rule reads the concrete input and, if any element exceeds 8 in magnitude (4 in float32), uses
  `4 sigmoid(2x) sigmoid(-2x)` for every element; otherwise `1 - tanh^2`. So the gradient of an element depends on its
  neighbours: for 1,999 values of x between 0.004 and 7.4, the gradient of `sum(tanh([x]))` and of `sum(tanh([x, 12]))` at x
  differ in the last bits for 1,866. Inside `vmap` the input cannot be read, the probe fails (TB-3) and the cancelling form is used
  for every element: `vmap(grad)` gives 2.2411185462978267e-8 at x = 9.5 where the batched gradient gives 2.2411185499018447e-8
  (relative error 1.6e-9), and the slope is exactly 0 beyond about 19 where the true value is 4 e^-2|x|. Per-example gradients
  and `vmap`-based Hessians of tanh networks therefore lose the accuracy the rule was written for, and batched and per-example
  gradients disagree.
- Fix. Choose per element: a fused `tanh`-slope unary kernel (one pass: `|x| > bound ? 4 s(2x) s(-2x) : 1 - t^2`, with
  `t = tanh(x)` from the output) used by the `jvp` and `vjp` rules; no concrete probe at all.
- Gain. Correct and reproducible gradients; one pass instead of three operations and a scan. Risk: the last bits of gradients
  of tensors that today take the global saturated branch change (towards the per-element value). Effort: small.
- Overlap. The agent moving `jacfwd` and `hessian` onto `vmap` (`autodiff/transforms.ts`) will route more derivatives
  through this path; this fix should land with or before theirs.

### TB-6. `logsumexp` under `vmap`: NaN gradient on a lane holding +Infinity (correctness)

- Where. `tensor/ops/reduce.ts:624-690` (`hasPositiveInfinity`, `logsumexpWithInfinity`, `logsumexp`).
- Evidence. `grad(logsumexp)` of `[1, Infinity, 2]` is `[0, 1, 0]`, as documented; `vmap(grad(logsumexp))` of
  `[[1, Infinity, 2], [0, 1, 2]]` gives `[0, NaN, 0]` for the first row. The probe cannot read the batched value, returns
  `false`, and the shifted form computes `exp(Infinity - Infinity)`.
- Fix. When the value cannot be read, take the per-lane form (the `where(lane, limit, usual)` of `logsumexpWithInfinity`
  already handles both kinds of lane) instead of assuming there is no infinity; or decide per lane inside a fused rule (TB-21).
- Gain. A correct result. Risk: none for finite inputs (the usual lanes keep their formula). Effort: small.

### TB-7. A reduction allocates its result twice

- Where. `tensor/_cpu/reduce.ts:115` allocates the float64 accumulator, `:161-163` allocates the output and copies into it.
- Evidence. For a float64 input the two arrays hold the same numbers. Returning the accumulator: `sum` of 10 x 10 over axis 0
  1.85 to 1.07 µs, of 64 x 32 over axis 0 4.0 to 3.3 µs (each array of more than eight values is an off-heap allocation, TB-23).
- Who pays. Every float64 `sum`, `mean`, `max`, `min`, `prod`, and every `sumToShape` (the bias gradient of every dense layer,
  every broadcast in a backward pass).
- Fix. `if (x.dtype === 'float64') return wrap(x.dtype, outShape, acc)`. Risk: none. Effort: small.

### TB-8. `where` ignores `needs`

- Where. `tensor/ops/compare.ts:71-76`; the same in the `concat` rule (`tensor/ops/shape.ts:103-113`), which slices a cotangent
  for every piece, constants included.
- Evidence. `relu(x)` is `where(x <= 0, 0, x)`: its backward pass computes `where(c, g, 0)` for the constant 0 and sums it to a
  scalar, a full-size select and a full reduction that are discarded. Honouring `needs`: the `relu` gradient of 100,000 values
  2.24 to 1.56 ms (with TB-2). The same waste is in `softplus` (two constant branches), `step`, masked losses and any
  `where(mask, x, constant)`.
- Fix. Return `null` for inputs with `needs[j] === false`, as `binaryPrimitive` and `matmul` do; the same in `concat`.
- Gain. About 30% of masked gradients. Risk: none. Effort: small.

### TB-9. The matmul rule transposes both operands into copies

- Where. `tensor/ops/linear.ts:40-48` (`swapaxes(b, -1, -2)` and `swapaxes(a, -1, -2)`); the same pattern in the linear-algebra
  rules (`mT(...)` products in `numerics/linalg/lu.ts`, `eigh.ts`, `equations.ts`) and in `einsum`'s `arrange`.
- Evidence. Today a transpose of 128 x 64 costs 70 µs (TB-10) against 578 µs for the 128 x 64 x 64 product, about 12%; after
  TB-1 the product costs 170 µs and the transposes become about 30% of it. Tiled kernels that read the transposed operand
  directly (A^T B walks rows of both; A B^T walks rows of both) add the same terms in the same order as "transpose, then
  multiply", so they are bit-identical; against transpose plus the plain loop: A^T B at 32 x 64 x 32 98 to 24 µs, 256^3 21.2 to
  5.7 ms; A B^T 95 to 22 µs and 21.6 to 5.3 ms.
- Who pays. The backward pass of every dense layer and attention block, and the derivative rules of the factorisations.
- Fix. Give the backend's `matmul` optional `transposeA`/`transposeB` flags (a backend without them keeps the copy), and use
  them in the `matmul` rule; `mT` products in `numerics/linalg` can follow in their own batch.
- Gain. 2.3-4x on the backward products (with TB-1 the copies are what remains). Risk: none to results; an optional addition
  to the `Backend` interface. Effort: medium.

### TB-10. Strided copies and reductions call a closure per element

- Where. `walkStrided` (`tensor/_cpu/_util.ts:45-74`) takes a `visit(i, offset)` callback, used by `transpose`
  (`_cpu/structure.ts:75-91`), `slice` (`:121-140`), `sliceScatter` (`:142-160`), `pad` (`:182-203`), the strided and int32
  `prod` paths of `reduce` (`_cpu/reduce.ts:122-127,153-160`) and `broadcastIndex` (`_util.ts:20-39`).
- Evidence. Bit-identical prototypes: `transpose` of 500 x 500 2.43 ms to 0.56 ms (a closure-free strided copy; a 32 x 32
  blocked copy 0.60 ms), of 128 x 64 70 to 13 µs; `sliceAxis` of 100 rows of a 1000 x 100 matrix 48 to 21 µs (a raw copy is
  13 µs). Unprototyped: `pad` of 1000 x 100 by one 905 µs; `sum` over axes [0, 2] of 50^3 1.11 ms against 0.13 ms over the
  adjacent axes [1, 2], `max` 2.52 ms.
- Who pays. `sliceAxis` (820 calls in 253 files: minibatches, `split`, `chunk`, `roll`, the `concat` rule), `transpose` and
  `swapaxes` (430 calls), `pad` (convolutions, 46 calls), reductions over non-adjacent axes (batch norm over [0, 2, 3]).
- Fix. A closure-free strided copy (the walk with the copy inlined, a plain inner loop, and `set(subarray)` for long contiguous
  runs); a 2-D blocked transpose; for the strided reduction, reduce over the trailing kept axis in an inner loop.
- Gain. 2 to 5x on those operations. Risk: none (the copies are exact; the reduction keeps the per-output order). Effort: small.

### TB-11. `relu` is a comparison and a `where`

- Where. `tensor/ops/math.ts:440-444`.
- Evidence. `Math.max(x, 0)` gives the same bits as `where(x <= 0, 0, x)` for every input (+0 for -0, NaN for NaN, the input
  for positives), branch-free. As a primitive with that kernel and the rule `where(x <= 0, 0, g)` (which passes the cotangent of
  a NaN input through, as today): forward on 100,000 values 1.35 ms to 0.19 ms, gradient 2.69 to 1.15 ms (with TB-2 and TB-8). In
  the MLP at 64 x 32 the change is inside the noise; it matters for wide activations (convolutions, 1e5 values and more).
- Who pays. 61 calls in 28 files (`nn` activations and blocks, KAN, the models in `learn`).
- Fix. A unary primitive (forward kernel, the rule above, batching from the factory). Risk: none. Effort: small.

### TB-12. Sorting is a comparator sort; `topk` sorts everything

- Where. `argsort` (`tensor/_cpu/sort.ts:12-29`: `Array.prototype.sort` on index arrays with a closure that checks NaN on every
  comparison), `topk` (`tensor/ops/indexing.ts:535-551`: a full `argsort`, then a slice), `searchsorted` (`:645-671`: a closure
  per comparison, `forEach`), `unique` (`:684-704`: a `Map` of counts, then a comparator sort of the keys).
- Evidence. A stable bottom-up merge sort of an `Int32Array` of indices (NaN moved to the end first, insertion-sorted runs of
  16, ties take the left element) gives the same permutation as today, ascending and descending, with NaN, ties and +-0: 1e5
  values 36 ms to 13.4 ms, 1e3 values 204 to 42 µs. `topk(x, 10)` of 1e5 values takes 46 ms (the full sort); `searchsorted` of
  1e5 needles in 1e5 values 18 ms; `unique` of 1e5 distinct values 69 ms (`Float64Array.sort` of the same values: 7.8 ms).
- Who pays. Ranking losses, detection metrics, credible intervals, relabelling of mixtures (`argsort`, 9 files); top-k
  attention, calibration metrics, changepoint detectors, two-sample tests, smoothing bases (`topk`, 11 files); quantile and rank
  statistics through `sort`.
- Fix. The merge-sort argsort; `topk` by a bounded selection (a heap of k, ties by index) when k is small against n; a
  closure-free binary search in `searchsorted`; `unique` as sort-then-run-length.
- Gain. 2.7 to 5x on argsort and sort; `topk` with k much smaller than n by an order of magnitude. Risk: none if the order of ties
  and NaN is kept (the prototype was checked for both). Effort: medium.
- Overlap. The agent on neighbour searches replaces the per-row sort in `learn/neighbours.ts` with a bounded heap; a tensor
  `topk` with partial selection is the shared version of that (no shared files).

### TB-13. `softmax` of a concrete tensor is not fused

- Where. `tensor/ops/reduce.ts:709-718`: `max`, `stopGradient`, `isfinite`, `where`, `sub`, `exp`, `sum`, `div`.
- Evidence. Rows of 10, 300 values: 8.4 µs, where the fused `logsumexp` takes 3.2 µs; 1e5 values: 1.83 ms against 1.11 ms.
- Who pays. 82 calls in 52 files: `predict_proba` paths, attention forward passes, policies, responsibilities of mixtures.
- Fix. An optional fused backend kernel for concrete inputs, as `logsumexp` has: the same shift (the maximum where finite,
  else 0), `exp(x - shift)`, the sum in storage order from zero and the division, so it is bit-identical to the composition.
- Gain. About 2x at small sizes, 1.5x at large. Risk: none. Effort: small.

### TB-14. `quantileOf` sorts a copy on every call

- Where. `base/numbers.ts:504-524`.
- Evidence. 0.66 ms per call on 1e4 values; five quantiles of the same values 3.3 ms. Callers ask for several quantiles of the
  same data: `data/tensors.ts:435-439` (five), `explain/inspection.ts:961` (one per bin, on data it has already sorted),
  `probprog/engines/abc.ts:122` (three), `timeseries/features.ts:120-121` (three, on sorted data), `sampling/diagnostics` and
  `rl/evaluation.ts` (two each), `probprog/models/bayesian-gam.ts:698-699` (two per point).
- Fix. `quantilesOf(xs, qs)` sorting once (and a variant that trusts sorted input); then the callers in their own files.
- Gain. 3 to 5x on summaries; bins x on the inspection grid. Risk: none. Effort: small.

### TB-15. `toRows` builds rows with nested `Array.from` closures

- Where. `base/numbers.ts:560-562`.
- Evidence. 1000 x 10: 572 µs (57 ns a value); two plain loops into sized arrays: 12 µs, the same numbers.
- Who pays. 51 calls in 31 files, several per iteration: `cluster/kmeans.ts:183` (each Lloyd step), `cluster/kmeans-variants.ts`,
  `decomposition/lda.ts` (each batch), `rl/mdp.ts:202` (each backup), the metrics' confusion matrices.
- Fix. The loops. Risk: none. Effort: small.
- Overlap. The agent on small copies in `cluster/kmeans.ts` works on the caller; this change is in `base` only.

### TB-16. `tensor()` flattens through a `number[]`

- Where. `tensor/tensor.ts:58-108`.
- Evidence. The nested input is pushed into a plain array element by element and then copied into the typed array with a dtype
  test per element: 1,000 numbers 16.8 µs (`Float64Array.from` 1.4 µs); 2000 x 2 nested 58 µs. Filling the typed array directly
  from the inferred shape: 4.3 µs and 42 µs. This is the `flatten` the core efficiency audit measured at 21 to 31% of the
  dataset generators (its item 15), not yet assigned.
- Fix. Size from the inferred shape, recursive fill into the storage, one loop per dtype. Risk: none (the same values and errors).
  Effort: small.

### TB-17. `cumsum` and `cumprod` branch per element and walk columns

- Where. `tensor/_cpu/reduce.ts:285-302`.
- Evidence. Each element tests the operation and the dtype, and for an inner extent above 1 the walk goes down a column with
  stride `inner`. Row-ordered loops per operation (each column's running sum read back from the previous output row, which holds it
  exactly in float64): 1000 x 100 along axis 0 380 to 219 µs, along axis 1 392 to 200 µs; bit-identical.
- Who pays. 37 `cumsum` calls (categorical sampling, ECDFs, survival curves, prefix sums) and the `cumprod` rule.
- Fix. As above; float32 and int32 keep a float64 accumulator row (the output is rounded, the running value is not).
  Risk: none. Effort: small.

### TB-18. The shared loops are polymorphic over four storage types

- Where. `fieldLoops` and `unaryLoops` (`tensor/_cpu/elementwise.ts:109-249`), `arithmeticRows` and `compareRows`
  (`_cpu/broadcast.ts:185-264`), `reduceLanes` (`_cpu/reduce.ts:27-91`).
- Evidence. One loop serves `Float64Array`, `Float32Array`, `Int32Array` and `Uint8Array`, so once a process has used int32
  labels, bool masks or float32 anywhere, the element accesses of the float64 path become polymorphic. After 300 calls on the
  other dtypes: `add` of 1e5 float64 values 191 to 284 µs, a row-broadcast `mul` 262 to 347 µs, `sum` over rows 116 to 148 µs.
  The site and every non-trivial program mix dtypes.
- Fix. Float64-only copies of the hottest loops, chosen once per call by `instanceof Float64Array`.
- Gain. 1.3 to 1.5x on float64 elementwise and reduction kernels in mixed programs. Risk: none. Effort: medium (more code).

### TB-19. Narrow broadcast rows cost a megamorphic call each

- Where. `runRows2`, `runRows3` and `runFn2` (`tensor/_cpu/broadcast.ts:104-174`) call the row function once per output row,
  and that call site is shared by every operation.
- Evidence. `add` of [10000, 3] and [3]: 149 µs; of two [10000, 3]: 66 µs; a raw loop 59 µs. About 9 ns per row of overhead.
- Who pays. Bias additions with a few outputs ([n, k] logits), standardising [n, d] data with small d, class-score arithmetic.
- Fix. Let each operation's row function loop over a block of rows itself (pass the outer extent and strides), so the call is once
  per operation. Bit-identical. Effort: small.

### TB-20. Costly rules for `maximum`/`minimum`/`clip`, `pow(x, 2)` and `sigmoid`

- Where. `maxShare` (`tensor/ops/arithmetic.ts:75-105`: two `where` with scalars, `equal`, `greater`, `add`, `cast`, then the
  products, per rule); `clip` as `minimum(maximum(...))` (`:412-414`); `pow` (`:253-255`); the `sigmoid` rule
  (`ops/math.ts:82`, four operations).
- Evidence. Gradients of 1e5 values: `clip` 3.9 ms, `maximum(x, 0)` 2.4 ms, `abs` 1.5 ms. `pow(x, 2)` forward 6.8 ms against
  `square` 2.3 ms on 1e6 values, gradient 3.6 against 1.0 ms on 1e5; `x ** 2` and `x * x` agreed on 1e6 values and the special
  values in V8 (fdlibm's `pow` returns `x * x` for an exponent of 2).
- Fix. A `clip` primitive whose rule keeps today's tie convention (half the cotangent where x equals a bound); `pow` with a
  plain scalar exponent 2 as `square`; the `sigmoid` slope as one fused unary kernel.
- Gain. 1.5 to 3x on these operations. Risk: forward values unchanged; check the `pow` gradient bits (2 x g against the current
  `2 * pow(x, 1) * g`). Effort: small.

### TB-21. `logsumexp`, `logSoftmax` and `softmax` under a transform are 8 to 10 primitives

- Where. `tensor/ops/reduce.ts:637-735`.
- Evidence. Under `grad` the fused kernel cannot be used and the composite builds five full-size temporaries and their
  cotangents. A primitive with the fused forward and a one-pass rule (`g * exp(x - out)` with `g` and `out` broadcast inside the
  kernel): the gradient of `sum(logsumexp)` over rows of 10 went from 82 to 54 µs at 2,560 values and from 2.8 to 2.1 ms at 1e5;
  the cross-entropy step a further 10% after TB-3. A naive rule built from operations (`expandBack`, `sub`, `exp`, `mul`) was
  slower than the composite: the gain is only in the fused rule.
- Fix. As above, with the +Infinity lanes decided per lane (TB-6) and a `softmax` rule `y (g - sum(g y))`.
- Gain. 1.3 to 1.5x on softmax losses and policies. Risk: gradient last bits (measured: 1.0000000000000007 where the composite
  gives 1). Owner decision. Effort: medium.

### TB-22. Sums use one accumulator; `pairwiseSum` recurses with a closure

- Where. The float64 sum loops of `reduce` (`tensor/_cpu/reduce.ts:27-91,131-152`), `pairwiseSum` (`base/numbers.ts:138-150`,
  used by `meanOf` and `varianceOf`, 350 calls).
- Evidence. A single running sum is latency-bound: 1e6 values 1.03 ms. numpy's pairwise scheme (blocks of 128 with eight
  accumulators, blocks combined pairwise) 0.57 ms, and more accurate (the correctness review measured the plain sum at 2.6e-14
  relative error on 1e6 values where numpy's is 0, its F22). `pairwiseSum` recurses through a closure down to blocks of 8:
  41 µs for 1e4 values against 10 µs for a plain loop.
- Fix. One blocked pairwise kernel in `base` (numpy's), used by `pairwiseSum` and by the tensor `sum`; the fused `logsumexp`
  (documented as bit-identical to the composition) must use the same summation.
- Gain. 1.8x on tensor sums, about 4x on `meanOf` and `varianceOf`; better agreement with numpy. Risk: the last bits of every
  sum, mean and variance change, and fixtures at 1e-12 could move. Owner decision. Effort: medium.

### TB-23. Typed arrays above 64 bytes cost 0.35 to 1.8 µs to allocate (design)

- Where. `allocate` (`tensor/dtype.ts:40-63`) and the direct `new Float64Array` sites (`ops/arithmetic.ts:163`,
  `_cpu/reduce.ts:115,179`, `_cpu/structure.ts:47`).
- Evidence. V8 keeps a typed array of at most 64 bytes on the heap; a larger one gets an off-heap backing store:

  | float64 values        | 1 to 8   | 9 to 16    | 64     | 100    | 400    | 1,000   | 10,000  |
  | --------------------- | -------- | ---------- | ------ | ------ | ------ | ------- | ------- |
  | `new Float64Array(n)` | 22-25 ns | 355-430 ns | 512 ns | 569 ns | 844 ns | 1.77 µs | 16.7 µs |

  A view on a shared `ArrayBuffer` costs 19 to 21 ns, 86 ns with zeroing at 400 values. `allocate` is 20 to 34% of the profile of
  the logistic NLL, the normal likelihood and the quadratic form, 11% of the MLP step after TB-1; the gradient workloads allocate
  14 to 82 arrays a step, most of them above 64 bytes. A slab allocator (views carved from 256 KB buffers for 65 bytes to 16 KB)
  prototyped in `allocate`: quadratic form 12.0 to 6.7 µs, logistic NLL 72 to 56 µs, normal likelihood 52 to 42 µs, a loop of
  800,000 small operations 602 to 248 ms. But a slab lives as long as any view into it: keeping one 10-value result per step of
  that loop (a history) held 634 MB of array buffers where the plain allocator held 9 MB. Structured cloning (worker messages)
  also copies a view's whole buffer.
- Options for the owner. (a) Leave allocation alone and cut temporaries (TB-4, TB-11, TB-13, TB-21 remove most of the
  allocations on their paths). (b) An arena scoped to a transform: `grad`, `valueAndGrad`, `vjp` and `vmap` allocate from a
  private slab and copy their outputs (value, gradients, aux) into exact-size storage on return, so nothing a caller keeps pins a
  slab; temporaries die with the arena. (c) A global slab with an exact-size copy at every boundary that retains tensors
  (records, histories, caches): not enforceable, not recommended.
- Gain. (b): 1.2 to 1.8x on gradient workloads of 10 to 2,000-element tensors (the upper bound measured with the global slab).
  Risk: memory retention if a user function leaks a temporary out of the transform (by closure or side effect); `.buffer` users
  see a larger buffer. Effort: large (it touches `autodiff`).

## 3. Fix batches

Each batch touches files no other batch touches (E and F follow the batches they share a file with). A to F touch none of the
files of the agents at work (`numerics/geometry/distances.ts`, `distances/`, `learn/neighbours.ts`, `numerics/spatial/trees.ts`,
`autodiff/transforms.ts` and the HMC/NUTS helpers, `numerics/linalg/_kernels.ts`, `numerics/spatial/quantisation.ts`,
`cluster/kmeans.ts`, `base/json.ts`); G changes `autodiff/transforms.ts` and so waits for the Jacobian agent. Every change in A to D is
bit-identical except where marked.

| Batch                                      | Findings                                          | Files                                                                                                                              | Expected gain                                                                                      | Owner decision                                                                          |
| ------------------------------------------ | ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| A. Products and layout copies              | TB-1, TB-9, TB-10                                 | `tensor/_cpu/structure.ts`, `tensor/_cpu/_util.ts`, `tensor/backend.ts`, `tensor/cpu.ts`, `tensor/ops/linear.ts`                   | products 3-4x; NN steps 1.8-2.1x; transposes, slices, pads 2-5x                                    | the optional `Backend.matmul` flags (TB-9)                                              |
| B. Elementwise, reduction and sort kernels | TB-2, TB-7, TB-12, TB-17, TB-18, TB-19            | `tensor/_cpu/broadcast.ts`, `tensor/_cpu/elementwise.ts`, `tensor/_cpu/reduce.ts`, `tensor/_cpu/sort.ts`, `tensor/ops/indexing.ts` | masks 4-8x; reductions 0.4-0.8 µs each; sorts 2.7-5x; float64 kernels 1.3-1.5x in mixed programs   | none                                                                                    |
| C. Derivative rules and composites         | TB-3, TB-5, TB-6, TB-8, TB-11, TB-13, TB-4, TB-20 | `tensor/ops/math.ts`, `tensor/ops/compare.ts`, `tensor/ops/reduce.ts`, `tensor/ops/arithmetic.ts`, `tensor/ops/shape.ts`           | softmax losses 10-15%; softplus callers 2-2.7x; `relu` 2-7x at large widths; two correctness fixes | whether fused rules may change gradient bits (TB-4, TB-20); TB-5 changes bits by design |
| D. Base helpers and construction           | TB-14, TB-15, TB-16                               | `base/numbers.ts`, `tensor/tensor.ts`                                                                                              | `toRows` 47x; quantile summaries 3-5x; `tensor()` 1.4-4x                                           | none                                                                                    |
| E. Fused softmax family under transforms   | TB-21                                             | `tensor/ops/reduce.ts` (after C), with a kernel in `tensor/_cpu/reduce.ts` (after B)                                               | 1.3-1.5x on softmax losses                                                                         | gradient bits                                                                           |
| F. Summation                               | TB-22                                             | `base/numbers.ts` (after D), `tensor/_cpu/reduce.ts` (after B)                                                                     | sums 1.8x, `meanOf` 4x                                                                             | last bits of every sum                                                                  |
| G. Allocation                              | TB-23                                             | `tensor/dtype.ts`, `autodiff/transforms.ts`, `autodiff/vmap.ts` (after the Jacobian agent)                                         | 1.2-1.8x on small gradient workloads                                                               | the design (section 4)                                                                  |

Order by value: A, C, B, D, then the decided ones (E, F, G). A and C can run in parallel; C's TB-5 should merge with or before the
agent moving Hessians onto `vmap`. TB-13 needs a backend hook: done in C as an op-level fast path for concrete float64 CPU tensors
(the way `withNumber` works in `ops/arithmetic.ts`), or in A's `backend.ts` if C waits for A. TB-14 changes `base` first; the
callers (`data`, `explain`, `probprog`, `timeseries`, `sampling`, `rl`) adopt `quantilesOf` in a follow-up in their own files.

## 4. Decisions for the owner

1. **Gradient bits of fused rules (TB-4, TB-20, TB-21).** Recommendation: allow the standard derivative formulas (`sigmoid` for
   `softplus`, `exp(x - lse)` for `logsumexp`), which change gradients in the last bit or two, with the composites kept as
   conformance references at 1e-12. Against: fixtures or pinned trajectories that compare gradients bit for bit would move; the
   alternative (derivative kernels that evaluate the composite's own formulas) keeps the bits at the price of odd-looking rules.
2. **Summation order (TB-22).** Recommendation: numpy's blocked pairwise sum for the tensor `sum` and `pairwiseSum`. For: 1.8x
   faster, more accurate, closer to the references the fixtures come from. Against: the last bits of every sum change, and the
   pinned EP trajectories and some 1e-12 fixtures would need regenerating.
3. **Allocation (TB-23).** Recommendation: option (b), an arena scoped to the transforms, after batches A to C (which remove
   many temporaries) and after the Jacobian agent's work, decided on a re-measurement then. For: the largest remaining cost of
   small-tensor gradients. Against: a new kind of memory hazard (a temporary leaked out of a transform pins its slab), and a
   change in `autodiff`.
4. **The `Backend` interface (TB-9).** Recommendation: optional `transposeA`/`transposeB` on `matmul` (a backend without them
   gets the copy). For: removes the copies with no change for other backends. Against: one more parameter in the contract.

## 5. Looked at and found fine

- Dispatch: `bind` with no trace, `coerce2`, `wrap`'s shape check and copy, `withNumber` (measured and decided in
  `small-tensor-overhead.md`; nothing new): `add` of two 0-d tensors 95 to 104 ns, `item` 7 ns, `toFlat` of 10 values 17 ns,
  `reshape` 92 ns.
- The broadcast plans (`_cpu/broadcast.ts`): row loops for every layout of up to four merged axes, 0.6 to 2 ns an element.
- Unary kernels: `exp` of 1e5 values 0.99 ms against 0.96 ms for a raw loop; the eight loops of their own avoid the megamorphic
  kernel call; the others (`sin`, `cos`, ...) cost a call per element but are dominated by the function itself.
- `reduceLanes` (adjacent axes, four running maxima), the fused `logsumexp` of concrete tensors, `argReduce` along the last
  axis, the `take` and `takeScatter` fast paths with one bounds check per index, `concat` by `set(subarray)`, `oneHot` of
  concrete labels.
- The float32 and int32 `matmul` paths (float64 accumulators, `Math.imul`), and the `n === 1` matrix-vector path.
- Reverse mode as used by the tensor rules: `needs` in the binary and matmul rules, cotangents released node by node, no node for
  constants or zero-derivative primitives; the tape holds each primal once (`outputs` and `results[].primal` are the same objects).
- Every tensor primitive has a `batch` rule (checked over every `definePrimitive` in the domain and the factories), so `vmap` never falls back to the loop because of
  this domain; `batchElementwise` does not materialise unbatched operands.
- `pytree` flatten and unflatten per transform call, `ravel` and `unravel`: a few objects per leaf, negligible next to the ops.
- `base`: `heap` (110 ns a push or pop with a comparator, fine for its callers), `registry` (linear `find` over registries of
  tens of entries, called at configuration time), `kahanSum` (1.3x a plain loop), `logSumExpOf` (dominated by `exp`), `argTopKOf`
  (O(n k), called with small k), `errors`, `results`, `options` (not on hot paths). `base/json.ts` was not reviewed: another
  agent is changing it.
- `fromVector` (`Float64Array.from` of a plain array is as fast as the constructor), `stack` and `concat` of 1,000 pieces (0.23 µs
  and 0.08 µs a piece), `gather` and `scatter` (few callers, none in a loop).

## 6. Overlaps with the agents at work

- Distances and neighbour searches: TB-12 (`topk` by partial selection) is the shared form of the bounded heap that agent is
  writing in `learn/neighbours.ts`; no shared files.
- Batched `jacfwd` and `hessian` with `vmap`: TB-5 and TB-6 are defects that path will hit more often, and TB-3 removes a
  thrown error per rule call inside `vmap`; TB-1 and TB-9 speed the batched products. Batch C should merge with or before theirs.
- Column walks in `numerics/linalg/_kernels.ts` and small copies in `quantisation.ts`, `kmeans.ts`, `base/json.ts`: TB-15 speeds
  a call that `cluster/kmeans.ts` makes every Lloyd step; TB-9's flags would also serve the `mT` products of the linear-algebra
  rules in `lu.ts`, `eigh.ts` and `equations.ts` (not `_kernels.ts`).

## 7. Open items of the earlier reviews that still matter for speed

- `core-tensor-base-review.md` F32 (sort, unique and searchsorted several times slower than a typed sort): open, now TB-12.
- `core-tensor-base-review.md` F22 (float64 `sum` is a plain left-to-right sum): open; TB-22 makes it a speed fix as well.
- `foundations.md` F13 (softmax, log-softmax, logsumexp and softplus as fused primitives): the concrete `logsumexp` is fused;
  the rest is open, now TB-4, TB-13 and TB-21.
- `foundations.md` F12 (cotangents of inputs that need none): done for the binary and matmul rules; `where` and `concat` remain
  (TB-8).
- `foundations.md` F14 (kernels pay for generality): done for the elementwise kernels and `concat`; the per-element closure of
  `walkStrided` remains (TB-10).
- `small-tensor-overhead.md` D4 (no pool of typed arrays): stands for a pool with release calls; TB-23 measures the different
  option of slabs without release and finds the retention problem D4 anticipated.
- `core-efficiency-audit.md` item 15 (`tensor()` flattening in the generators): TB-16.
