# Core review: autodiff and trace, efficiency

Where `packages/engine/src/lib/autodiff` (jvp, vjp, grad, vmap, the primitive rules, custom rules, checkpointing, the
reverse sweep) and `packages/engine/src/lib/trace` (the algorithm driver, the tape, observers, sessions, checkpoints,
serialisation) spend time or memory they do not need to, and where their design makes the code built on them slower.
Source at fc06f39bb. Nothing in the source was changed. Paths below are relative to `packages/engine/src/lib/` unless
they start with `packages/`.

It builds on `docs/autodiff-review.md` and `docs/core-trace-space-review.md` (correctness, mostly fixed),
`docs/code-review/findings/foundations.md` (FD-12 `needs`, FD-13 fused softplus, FD-14 kernels, FD-37 tape reads),
`docs/perf/small-tensor-overhead.md` and `docs/perf/core-efficiency-audit.md`. Their findings are not repeated; where an
open item of theirs still matters for speed it is named, with a new measurement. Three agents were at work in the engine
during this review (distances and neighbours; batched `hessian`/`jacfwd` with `vmap` in `autodiff/transforms.ts` and the
HMC/NUTS helpers; `numerics/linalg/_kernels.ts`, `numerics/spatial/quantisation.ts`, `cluster/kmeans.ts`,
`base/json.ts`); the findings that touch their files say so.

## How it was measured

Node 24.22 on macOS (Apple silicon), the engine source run directly
(`node --conditions=source --experimental-transform-types`), every script niced, one process at a time, a second or two
each. Each figure is the median of 20 ms batches after a warm-up. The machine was shared with other agents (load average
12 to 17), so single figures carry 20 to 30% noise; comparisons were run back to back in one process, most of them two
or three times, and the ranges below are what those repeats gave. Prototypes of fixes were written in the scratchpad
(copies of `reverse.ts`, primitives redefined with `definePrimitive`) and their outputs compared with the library's with
`Object.is` on every element. Profiles: `node --cpu-prof` at 100 µs, samples counted under the workload's own call.

## 1. Summary

The area is in good shape for correctness and for large tensors: on 400-element operands the reverse sweep's own
bookkeeping is about 6% of a gradient, the rest is kernels and allocation, and the earlier reviews' memory and `needs`
fixes are in. The costs are at three places: derivative rules that copy or compute what nothing reads, the bookkeeping
of the sweep on small graphs (which is what optimisers and samplers on small problems run thousands of times), and on
the trace side, work done on every step for channels nobody records.

What matters most:
1. **`matmul`'s vjp copies a transpose of the other operand** (AT-1). For a design matrix `X` (constant data) every
   gradient transposes it again. The gradient of `sum(X w)` with `X` 500 x 50 takes 193 µs, of which the transpose is
   120 µs; `X^T g` computed without the copy takes 19 µs against 146 µs, with identical bits. It is 10.6% of a NUTS run
   on a logistic-regression target and about 40% of a logistic-regression gradient.
2. **Rules that ignore `needs`** (AT-2, AT-8). FD-12 gave `vjp` its `needs` argument, and the binary operations and
   `matmul` use it; `where` does not, so every constant branch (the 0 of `relu`, the three `where`s of `softplus`,
   `clip`, loss masks) gets a full cotangent and a reduction: a `relu` gradient takes 11.1 µs where 8.7 would do. The
   special-function and `solve` rules (autodiff-review F23) are still open: a gradient of `betainc` in `x` alone costs
   3.3 times the forward pass.
3. **Sessions observe every step whatever the subscription** (AT-3). A session's policy schedule is "every step", and
   the per-path schedules are applied after the observation is built. A method whose `observe` costs as much as its
   step, subscribed to one path every 100 steps, runs 3.8 times slower than without observing (2001 observations, 21
   kept). The audit's finding 2 is the `logs: 'off'` case of the same thing.
4. **The reverse sweep's bookkeeping** (AT-4): a topological sort per pullback with a `Set` and an object per push, and
   cotangents in a `Map`. The same order of nodes computed with a visited mark on the node and the cotangents in integer
   slots makes a 125-operation scalar gradient 1.4 to 1.5 times faster, bit for bit. It is 8 to 11% of L-BFGS on a 20-d
   problem and of NUTS on a 5-d target.
5. **Slices in reverse mode are O(k n)** (AT-5): each slice's cotangent is a full-size scatter into zeros. A
   `flatObjective` gradient over 2048 parameters costs 75 µs in one leaf and 267 µs in sixteen.

Across the area boundary, the largest cost of small-vector autodiff is not autodiff at all: a `Float64Array` of more
than 8 elements (64 bytes) is allocated off the V8 heap and costs 430 to 680 ns against 50 to 60 ns for 8 elements
(X-1). In L-BFGS on a 20-d problem, allocation is 26.5% of the profile plus 16% in `daxpy`'s output; this is the tensor
review's to rank.

Already good: forward mode, `vmap` and `vmap(grad)` cost 2 to 6 times an eager operation, which is mostly the derivative
rules' own operations; cotangents are released during the sweep (autodiff-review F22 is fixed); the tangent and
cotangent checks cost nothing measurable; tensors have one object shape, so the dispatch in `bind` stays polymorphic,
not megamorphic, in a `grad` or a Hessian; the algorithm driver costs 0.13 to 0.27 µs a step; JSON checkpoints take no
more memory than the raw data.

## 2. Findings

Ranked by the gain on a realistic caller times the ease of the fix. Risk says whether a number a caller gets could
change.

| ID    | Finding                                                                                     | Where                                                                                                | Measurement                                                                | Gain                                                                      | Effort                          | Risk                                |
| ----- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------- | ----------------------------------- |
| AT-1  | `matmul`'s vjp transposes the other operand by copy                                         | `tensor/ops/linear.ts:45-46`                                                                         | `X^T g` 146 µs with the copy, 19 µs without; 10.6% of NUTS on a GLM target | GLM-shaped gradients 1.5 to 3x, NUTS on GLM targets 10 to 13%             | medium                          | none                                |
| AT-2  | `where`'s vjp ignores `needs`                                                               | `tensor/ops/compare.ts:71-76`                                                                        | `relu` gradient 11.1 to 8.7 µs, `softplus` 55 to 49 µs (400 elements)      | 10 to 25% on those gradients                                              | small                           | none                                |
| AT-3  | sessions observe every step whatever the subscription                                       | `trace/contract.ts:587`, `trace/algorithm.ts:245`, `trace/logging.ts:323-327`                        | toy: 6.69 ms against 1.72 ms, 2001 observations for 21 recorded            | the observe share of every sparse session (3.8x on the toy, 30-50% on EP) | small-medium                    | none                                |
| AT-4  | the reverse sweep sorts with a `Set` and keeps cotangents in a `Map`                        | `autodiff/reverse.ts:85-175`                                                                         | 125 scalar ops 76-94 µs to 55-57 µs, bit-identical                         | 1.4-1.5x on small graphs, 5-8% on L-BFGS and NUTS                         | medium                          | none                                |
| AT-5  | a slice's cotangent is a full-size scatter                                                  | `tensor/ops/indexing.ts:48-55`, `tensor/ops/shape.ts:474-488`, `optim/minimize/objective.ts:164-170` | `flatObjective` 2048 params: 75 µs (1 leaf), 121 (4), 267 (16)             | multi-leaf objectives up to 3.5x; O(n) instead of O(k n)                  | medium                          | signed zeros                        |
| AT-6  | checkpoints are encoded in three walks and an iterator copy                                 | `trace/serialise.ts:58-79`, `base/json.ts:143`                                                       | `stateToJson` of 1000 doubles 22 µs, one-pass loop 3.9 µs (same JSON)      | 5.6x on checkpoint encoding; 6-10x with structured copies                 | small (b: medium)               | none (b: interface)                 |
| AT-7  | full-detail tensor events copy through `Array.from`                                         | `trace/tracer.ts:272`                                                                                | 1000 doubles 35 µs against 1.6 µs                                          | 20x on that copy, every logged step                                       | small                           | none                                |
| AT-8  | special-function and `solve` rules compute partials nobody needs (F23, open)                | `numerics/special/_elementwise.ts:83-88`, `numerics/linalg/lu.ts:77-81`                              | `betainc` gradient in `x` 11.3 ms against 3.4 ms forward (2000 points)     | about 3x on those gradients                                               | small (special), medium (solve) | none; last bits if the LU is reused |
| AT-9  | `vmap` loops per example over primitives without a batch rule, every `customVjp` among them | `autodiff/vmap.ts:54-80`, `autodiff/custom.ts:113-135`                                               | 256 rows: 396 µs against 47 µs for the same function in plain operations   | 8x on `vmap` of those functions                                           | small each                      | none                                |
| AT-10 | tape reads copy and scan the whole tape (FD-37's open design item)                          | `trace/session.ts:359`, `trace/query.ts:46-73`                                                       | 20,000 steps: `run()` 56 µs, `metricSeries` 337 µs per path                | per frame O(points) instead of O(tape)                                    | medium-large                    | none                                |
| AT-11 | a Hessian-vector product redoes the forward and reverse passes for every vector (F24, open) | `autodiff/transforms.ts:423-425, 467-473`                                                            | logistic 500 x 50: `hvp` 878 µs, 1.5 times `grad`, per CG iteration        | estimated 2x per HVP in Newton-CG and trust-region Krylov                 | large                           | last bits                           |
| AT-12 | the tape keeps every intermediate, not the residuals the rules read                         | `autodiff/reverse.ts:23-39`                                                                          | two-layer tanh MLP: 3.15 MB held, 2.1 MB (67%) never read                  | memory only                                                               | large                           | none                                |

Cross-area items measured on the way (for the tensor and numerics reviews to rank): X-1 the allocation cliff at 64
bytes, X-2 `softplus` as a chain of eight primitives (FD-13, 21% of NUTS on a logistic target), X-3 the transpose kernel
(autodiff-review F31, FD-14: 120 µs for 500 x 50, 4.8 ns an element).

### AT-1. `matmul`'s vjp transposes the other operand by copy

- Where. `tensor/ops/linear.ts:45-46`: `ga = matmul(g, swapaxes(b))` and `gb = matmul(swapaxes(a), g)`. `swapaxes` is
  `transpose`, a copy through `walkStrided` (`tensor/_cpu/structure.ts`, `tensor/_cpu/_util.ts`). A matrix-vector
  product `matmul(X, w)` is padded to `[k, 1]`, so its vjp is `matmul(X^T, g)` with `X^T` copied.
- Evidence. `X` 500 x 50, `w` 50: forward `matmul(X, w)` 31 µs; `grad` of `sum(X w)` 193 µs; `transpose(X)` alone 120 µs
  (63% of the gradient); `matmul(X^T, g)` 26 µs; `X^T g` by a loop that reads `X` row by row and accumulates over the
  rows in order, 18.7 µs, identical bits to `matmul(transpose(X), g)` (`Object.is` on every element, also for an
  8-column `G`). The logistic-regression loss on 500 x 50 (two products with `X`): `grad` 583 µs against 115 µs forward,
  two transposes of 120 µs inside it. NUTS on a 5-d logistic target (200 rows, 100 warm-up and 100 draws, 107 ms):
  `walkStrided` 10.6% of the samples, all of it under `transpose` under the vjp of `matmul`, and 12% of the run's
  allocations.
- Who pays. Every gradient through a product with a constant matrix: GLM and survival objectives through
  `flatObjective`, Bayesian regression targets for HMC, NUTS, MALA and VI, kernel and GP objectives written with
  `matmul`, attention. In a matrix-vector product the copy costs more than the product itself (both are O(n k)); in a
  network layer (`[batch, in] @ [in, out]`) the two copies are O(n^2) against an O(n^3) product, 2 to 4%.
- Fix. A product that reads one operand transposed: `matmul` parameters `{ transA, transB }` (or two backend entry
  points, A^T B and A B^T), used by the vjp, with the kernel accumulating over the contracted axis in the same order, so
  the bits do not change. This is the stride-aware `matmul` of autodiff-review F31 (open); the measurement here is why
  it matters. The batch rule passes the flags through.
- Gain. About 3x on the gradient of a matrix-vector likelihood, 1.5 to 1.8x on the logistic gradient, 10 to 13% on NUTS
  with a GLM target; two copies fewer per layer of a network.
- Risk. None (same order of accumulation; checked on two shapes).
- Effort. Medium: `tensor/ops/linear.ts`, the CPU kernel in `tensor/_cpu/structure.ts`, `tensor/backend.ts`. The tensor
  review may report the transpose kernel itself (X-3); the two fixes are independent.

### AT-2. `where`'s vjp ignores `needs`

- Where. `tensor/ops/compare.ts:71-76`: the rule returns `sumToShape(where(c, g, 0), a.shape)` and
  `sumToShape(where(c, 0, g), b.shape)` for both branches. FD-12 added `needs` and adopted it in `add`, `sub`, `mul`,
  `div`, `pow`, `maximum`, `minimum`, `mod`, `arctan2` and `matmul`; the other multi-input rules ignore it. `concat`
  (`tensor/ops/shape.ts:103-113`) slices a cotangent for constant parts too (cheap: slices).
- Evidence. A copy of `where` with `needs` honoured (scratchpad, same `impl`): gradient of `sum(relu(x))` on 400
  elements 11.0-11.2 µs to 8.4-9.0 µs; `sum(softplus(x))` 53-57 µs to 47-51 µs; gradients identical bit for bit. In the
  NUTS profile above, `where` makes 26% of all allocations (through `softplus`).
- Who pays. `relu` networks, `softplus`, `logSigmoid` and Bernoulli likelihoods, `clip`, Huber and smooth-L1 losses,
  every `where(c, x, constant)`.
- Fix. Return `null` where `needs[i] === false`, as the binary factory does; the same in `concat` (batch it with AT-5,
  which edits the same file).
- Gain. 10 to 25% on those gradients. Risk: none. Effort: small.

### AT-3. Sessions observe every step whatever the subscription

- Where. `trace/contract.ts:587` gives every resolved policy `schedule: { every: 1 }`; the stepper observes when
  `run.due(t + 1)` (`trace/algorithm.ts:245`), which reads that schedule (`trace/tracer.ts:227`); the per-path schedules
  (`Log({ every })`, log-spaced, on an event) are applied afterwards by `gated` (`trace/logging.ts:323-327`), which
  drops the events that are not due. So the observation is built at every step, and with a subscription that holds no
  observed channel at all it is built and thrown away entirely.
- Evidence. A toy method whose `observe` costs about as much as its step (a reduction over 1000 values), 2000 steps in
  eager mode: `logs: 'off', past: false` 1.72 ms (no observation); subscribed to `toy/norm` (fed by `observe`) every 100
  steps: 6.69 ms, 2001 observations, 21 recorded; subscribed to `toy/step` (a `ctx.log` path) only: 6.64 ms, 2001
  observations, none recorded; `logs: 'all'` 7.26 ms. Part of each figure is the checkpoints (AT-6).
- Who pays. Every session whose subscription is sparser than every step or does not include the observed channels: 657
  `observe` definitions in 444 files, many of them building tensors (`cluster/kmeans.ts:194-200` flattens the centres
  and copies the labels in every observation). The audit's finding 2 (`logs: 'off'`, EP 30 to 50%) is the extreme case.
- Fix. In `session`, give the stepper a `due(t)` that asks the scheduler whether any subscribed path an observation can
  feed (a native channel mapped by `from`, or a plain name) is due at `t`, instead of the policy's every-step schedule;
  never with `off` (the audit's fix); the last state is still observed once for the `end` summary (`close`). The
  scheduler already knows each path's schedule (`trace/logging.ts:94-102`).
- Gain. The observe share of those sessions: 3.8x on the toy, 30 to 50% for EP.
- Risk. None: the events not due are dropped today, so the tape is the same. An event-scheduled path is due after the
  step's `emit`s, which run before the observation, as now.
- Effort. Small to medium. The same files as the audit's batch A (findings 1 and 2): fix them together.

### AT-4. The reverse sweep sorts with a `Set` and keeps cotangents in a `Map`

- Where. `autodiff/reverse.ts:85-104` (`topological`: a `Set` of nodes and an object `{ node, expanded }` per push, at
  every pullback), `:132-136` (cotangents in a `Map` keyed by traced values), `:145`, `:154`, `:157` (arrays per node).
  `jacrev` calls the pullback once per output element (`autodiff/transforms.ts:324`), and each call sorts the graph
  again.
- Evidence. Profiles: gradient of a 10-operation scalar function: `backward` 13.5% self, `topological` 8.7%,
  `accumulate` (the `Map`) 7.7%. L-BFGS on the 20-d Rosenbrock function (135 evaluations, 4.25 ms): `reverse.ts` 10.5%
  self. NUTS above: 8.5%. Prototype (scratchpad copy of `reverse.ts`): the same depth-first order with a visited epoch
  stored on the node, two parallel stacks instead of pair objects, and an integer slot per traced value (given by
  `make`) indexing an array of cotangents: a 125-operation scalar gradient 76-94 µs to 55-57 µs, a 10-operation one
  6.6-7.1 µs to 4.5-4.6 µs, the gradient identical bit for bit. Sweeping the nodes in creation order instead (no sort)
  gives 52-55 µs, no better, and could change the last bit where a value has three or more consumers, so it is not
  recommended. On 20-element vectors the prototype gains 6% (allocation dominates there, X-1); on 400 elements 6 to 15%.
  The tangent and cotangent messages built on every call (`_validate.ts`) were measured and cost nothing (V8 sinks
  them).
- Who pays. Every gradient of a small graph: optimisers on small problems (each `valueAndGrad` of `flatObjective`),
  sampler targets at every leapfrog step, per-example gradients, `jacrev`'s rows, `customJvp`'s transposition.
- Fix. As prototyped; keep the order a pullback computed so that `jacrev` (or any repeated pullback) sorts once.
- Gain. 1.4 to 1.5x on scalar graphs; 5 to 8% on L-BFGS and NUTS of small dimension.
- Risk. None with the same order (an epoch counter must be fresh per sweep; sweeps of one trace are never nested).
- Effort. Medium (`autodiff/reverse.ts`; `transforms.ts` only for the cached order). The batched-Jacobians agent edits
  `transforms.ts` now: merge after it.

### AT-5. A slice's cotangent is a full-size scatter

- Where. The vjp of `slice` is `sliceScatter` into zeros of the input's shape (`tensor/ops/indexing.ts:48-55`), and the
  sweep adds the k scattered arrays. `split` and `chunk` are k slices (`tensor/ops/shape.ts:474-488`); `flatObjective`
  cuts the flat vector into its leaves with one slice each (`optim/minimize/objective.ts:164-170`); per-coordinate code
  reads components as `sum(sliceAxis(y, 0, i, i + 1))` (`dynamics/named-systems.ts:14`).
- Evidence. `flatObjective(...).valueAndGrad` with 2048 parameters and a sum of squares: 75 µs in one leaf, 121 µs in 4,
  267 µs in 16. The gradient of a sum over k slices of a 4096-vector: 154, 283 and 718 µs for k = 2, 8, 32. A
  per-component function of n coordinates: gradient over forward 4.3 at n = 30 and 5.5 at n = 300 (the scatters grow as
  n^2 and dominate beyond a few hundred).
- Who pays. Optimisers on parameter trees with several leaves (weights and bias, GAM smooths, networks in an L-BFGS
  phase), `split`, `chunk` and `unstack` under `grad`, hand-written per-coordinate densities and right-hand sides in
  reverse mode. Forward mode is not affected (the tangent of a slice is a slice).
- Fix. A `split` primitive with k outputs: kernel k slices, vjp one `concat` of the cotangents (zeros for the null
  ones), jvp a split of the tangent, batch rule a split on the shifted axis. `split`, `chunk`, `unstack` and
  `flatObjective`'s `toTree` use it. JAX added `lax.split` for the same reason.
- Gain. O(n) instead of O(k n): multi-leaf objectives up to 3.5x (to the one-leaf cost).
- Risk. Signed zeros: today a `-0` in a piece's cotangent becomes `+0` when the scatters are summed; with `concat` it
  stays `-0`.
- Effort. Medium: `tensor/ops/shape.ts`, `optim/minimize/objective.ts`, `checkPrimitive` coverage.

### AT-6. Checkpoints are encoded in three walks and an iterator copy

- Where. `stateToJson` (`trace/serialise.ts:58-60`) walks the state to look for tensors (`holds`, which allocates an
  array per object through `Object.values`), copies it with the tensors tagged (`tensorsToTags`), then encodes it
  (`toJson`), whose typed-array branch is `Array.from(v, encodeTagged)` (`base/json.ts:143`); `stateFromJson` walks four
  times (`hasLegacy`, `fromJson`, `holds`, `tagsToTensors`).
- Evidence. `{ x: Float64Array(1000), t }`: `stateToJson` 21.8-23.8 µs; one pass writing the typed array with a sized
  loop 3.9 µs and the same JSON text; `structuredClone` 3.7 µs; a typed copy 2.4 µs; `stateFromJson` 30 µs. A state of
  two tensors (1000 and 10 values): 33 µs. Memory is not the issue: 200 JSON checkpoints of 10,000 doubles hold 17.9 MB
  for 16 MB of data (V8 keeps the number arrays packed).
- Who pays. Every session that keeps a past (the default: pages, `stateAt`, `fork`, `probe`), every `fit` until the
  audit's finding 1 lands (101 checkpoints a run), `exportRun`.
- Fix. (a) One encoder pass in `serialise.ts` that writes tensors and typed arrays with a sized loop, the same JSON; the
  same loop in `base/json.ts:143` (the audit's finding 15, in the running agent's list: coordinate). (b) Keep
  checkpoints in memory as structured copies (typed arrays copied, tensors as tensors) and encode JSON only in
  `exportRun`; this changes what `serialise` returns and the type of `CheckpointEvent.state`, so it is the owner's
  decision.
- Gain. (a) 5.6x on encoding; (b) 6 to 10x, and decoding becomes a copy.
- Risk. (a) none; (b) an interface change. Effort: (a) small, (b) medium.

### AT-7. Full-detail tensor events copy through `Array.from`

- Where. `trace/tracer.ts:272`: `values: Array.from(data)` on a typed array walks its iterator (the cost
  small-tensor-overhead D1 removed from `toFlat`). When one path asks for full values and another only for summaries,
  the run handle builds the full array and `gated` drops it (`trace/logging.ts:373-374`).
- Evidence. 1000 doubles: 35.3 µs; a loop into a sized array 1.56 µs (22x).
- Who pays. Every tensor logged at full detail at every scheduled step: the `teaching` and `debug` policies,
  `Log({ detail: 'full' })`, the tensor panels of the render layer.
- Fix. `numbersFrom` (`tensor/tensor.ts`) or a loop. Gain: 20x on that copy. Risk: none. Effort: small.

### AT-8. Special-function and `solve` rules compute partials nobody needs (autodiff-review F23, open)

- Where. `numerics/special/_elementwise.ts:83-88` evaluates every partial (finite differences in `a` and `b` for
  `betainc`, `gammainc`, Bessel orders) whatever `needs` says. `numerics/linalg/lu.ts:77-81` solves again with `A^T` (a
  second LU) and forms `dA = -gb x^T` even when `A` is constant.
- Evidence. `grad` in `x` of `sum(betainc(2.5, 3.5, x))` on 2000 points: 11.3 ms against 3.4 ms forward. F23 measured
  `solve` 300 x 300: forward 18 ms, gradient in `b` alone 41 ms.
- Who pays. Incomplete-beta and incomplete-gamma likelihoods, truncated distributions, Student-t and Beta CDF terms;
  every gradient through `solve` with a constant matrix (linear models, filters).
- Fix. Honour `needs` in both; let `solve` keep its LU factors as outputs and reuse them for `A^T`.
- Gain. About 3x on special-function gradients in `x` alone; about 2x on `solve` in `b` alone.
- Risk. None for `needs`; reusing the factors changes the last bits of the cotangent of `b` (a different pivoting
  route), so that part is the owner's call.
- Effort. Small (special), medium (solve). The numerics review covers these files.

### AT-9. `vmap` loops per example over primitives without a batch rule

- Where. `autodiff/vmap.ts:54-80` (slice and squeeze every batched input per example, one `bind` each, then `stack`). No
  batch rule: `customVjp`, `customJvp` and `checkpoint` (`autodiff/custom.ts:113-135, 197-231, 344-399`; the spec has no
  way to give one), and `convolve`, `spmv`, `squaredDistance`, `lfilter`, `odeSolve`, `proxTv1d`, `implicitSolution`,
  the two primitives of `optim/analytic.ts` and the two samplers of `dists/_sampling.ts` (autodiff-review improvement
  11, open).
- Evidence. `vmap` over 256 rows of `sum(softplus(row))` written with `customVjp`: 396 µs; the same function in plain
  operations: 47 µs.
- Who pays. `vmap` of the 13 `customVjp` functions of the library (quantisation, B-spline bases of additive networks,
  NCA and LMNN losses, quantile Huber, entropic transport, root finders), and of kernels through `squaredDistance`.
- Fix. An optional `batch` in `CustomVjpSpec` and `CustomJvpSpec`; batch rules for `convolve`, `spmv`,
  `implicitSolution` and `proxTv1d`. `squaredDistance` is the distances agent's (its pairwise primitive).
- Gain. 8x on `vmap` of such a function. Risk: none. Effort: small each.

### AT-10. Tape reads copy and scan the whole tape (FD-37's open design item)

- Where. `session.run()` copies the recorder's events (`trace/session.ts:359`, `trace/tracer.ts:77`); `metricSeries` and
  `tensorSeries` scan every event (`trace/query.ts:46-73`); `seek` scans for the last checkpoint
  (`trace/checkpoint.ts:92-98`). The render layer calls `session.run()` on every `version`
  (`packages/render/src/react/session/RowsPanel.tsx:187`, `TapeView.tsx:92`, `Multiples.tsx:33`,
  `SessionPanels.tsx:401`) and reads a series per panel.
- Evidence. A session of 20,000 steps logging two scalars (40,104 events): `run()` 56 µs, `metricSeries` 337 µs per path
  (8.4 ns an event: events of six shapes make the scan megamorphic), `stateAt(15003)` 112 µs. A page with three charts
  spends about 1.1 ms a frame at 20,000 steps, growing with the tape, so a live run's total is quadratic in its length.
- Fix. FD-37 left it on purpose as a session and render design: a recorder that keeps an index per path as it records
  (`forget` updates it), a `Run` view that is not copied, queries that read the index, and `seek` from an index of
  checkpoints. Owner's decision (it is a render change as much as a trace one).
- Gain. Per frame O(points shown) instead of O(tape). Risk: none. Effort: medium to large.

### AT-11. A Hessian-vector product redoes everything for every vector (autodiff-review F24, open)

- Where. `hvp` is `jvp(grad(f), x, v)` (`autodiff/transforms.ts:423-425`): the primal forward pass, the reverse sweep
  and the tangent pass run again for each `v`; `linearize` (`:467-473`) re-runs `jvp` at every `tangentAt`.
- Evidence. Logistic loss on 500 x 50: `grad` 583 µs, `hvp` 878 µs. Newton-CG (`optim/minimize/newton.ts:339`) and the
  trust-region Krylov step (`optim/minimize/trust-region.ts:78`) call it once per CG iteration at the same `x`.
- Fix. A real `linearize`: record the linear map `v -> H v` once (the tangent operations with the primal values as
  constants) and replay it, as `jax.linearize` does. That needs a staging trace the library does not have.
- Gain. Estimated, not measured: about 2x per HVP after the first (the replay runs the tangent operations only).
- Risk. Last bits of the products may change. Effort: large; the owner's decision whether it is worth new machinery.

### AT-12. The tape keeps every intermediate, not the residuals the rules read

- Where. A tape node holds its inputs and outputs (`autodiff/reverse.ts:23-39`), and each traced value holds its primal,
  so every intermediate lives until the pullback is released, whatever its rule reads.
- Evidence. Two `tanh(x W + b)` layers on 256 x 256: 3.15 MB held after the forward pass (six intermediates of 0.52 MB).
  The rules read only the two `tanh` outputs (`matmul` reads its inputs, `add` nothing, `tanh` its output): 2.1 MB (67%)
  is held and never read.
- Who pays. The memory peak of training larger networks, long unrolled computations.
- Fix. Each rule declares what it reads (`saves`: input indices, outputs), default all; nodes keep only those primals
  and the shapes of the rest.
- Gain. Memory only (up to two thirds of an activation tape). Risk: none. Effort: large (every rule, incrementally).

### Cross-area items measured on the way

- X-1. The allocation cliff. `new Float64Array(8)` 50 to 63 ns, `(9)` 435 to 680 ns, `(32)` 589 ns, `(128)` 567 ns,
  `(400)` 990 ns; `Float32Array` 16 against 17 elements the same (V8 keeps typed arrays of up to 64 bytes on its heap
  and allocates larger ones off it; the threshold is fixed at build time and cannot be set from node or a browser). A
  `Float64Array` view on a 64 KB slab costs 57 ns. Every operation on a tensor of more than 8 float64 values pays it:
  L-BFGS on the 20-d Rosenbrock function spends 26.5% of its profile in `allocate` and 16% in `daxpy`'s output array;
  125 operations on 20-element vectors cost three times the same operations on scalars. small-tensor-overhead D4 decided
  against a pool (buffers are shared, so none can be released); a bump allocator of views on slabs needs no release (a
  slab is collected when no view is left) but a long-lived small tensor keeps its whole slab alive. The tensor review's
  to rank, and the owner's to decide.
- X-2. `softplus` is eight primitives (FD-13, left as a design item): 21% of the NUTS run on a logistic target,
  inclusive.
- X-3. The transpose kernel: `transpose` of 500 x 50 takes 120 µs (4.8 ns an element, through `walkStrided`); a plain
  two-loop copy 80 µs. AT-1 removes the transposes of the `matmul` vjp; the kernel is the tensor review's.

## 3. Fix batches

Batches 1 to 6 touch files no other of them touches, in order of value; batch 7 gathers the design items.

| Batch                                          | Findings                        | Files                                                                                                                            | Expected gain                                                                                        | Decision needed                                                                                                                  |
| ---------------------------------------------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| 1. Product and selection rules                 | AT-1, AT-2 (`where`)            | `tensor/ops/linear.ts`, `tensor/_cpu/structure.ts`, `tensor/backend.ts`, `tensor/ops/compare.ts`                                 | GLM-shaped gradients 1.5 to 3x, `relu`/`softplus` gradients 10 to 25%, NUTS on GLM targets 12 to 16% | none                                                                                                                             |
| 2. Session overhead (join the audit's batch A) | AT-3, AT-6a, AT-7               | `trace/session.ts`, `trace/algorithm.ts`, `trace/logging.ts`, `trace/serialise.ts`, `trace/tracer.ts`                            | sparse sessions up to 3.8x, checkpoint encoding 5.6x, full tensor logs 20x                           | none (AT-6b is batch 7)                                                                                                          |
| 3. Reverse sweep                               | AT-4                            | `autodiff/reverse.ts`, `autodiff/transforms.ts` (the cached order only)                                                          | small graphs 1.4 to 1.5x, small optimisers and samplers 5 to 8%                                      | none; merge after the batched-Jacobians agent                                                                                    |
| 4. Split primitive                             | AT-5, AT-2 (`concat`)           | `tensor/ops/shape.ts`, `optim/minimize/objective.ts`                                                                             | multi-leaf objectives up to 3.5x                                                                     | signed zeros of cotangents (a `-0` stays `-0`)                                                                                   |
| 5. Numerics rules                              | AT-8                            | `numerics/special/_elementwise.ts`, `numerics/linalg/lu.ts`                                                                      | special-function gradients about 3x, `solve` in `b` about 2x                                         | reusing the LU changes last bits                                                                                                 |
| 6. Batch rules                                 | AT-9                            | `autodiff/custom.ts`, `numerics/convolution/one-d.ts`, `numerics/sparse/csr.ts`, `optim/implicit.ts`, `optim/total-variation.ts` | `vmap` of those functions about 8x                                                                   | none (the convolution and sparse files are the numerics review's)                                                                |
| 7. Design items                                | AT-6b, AT-10, AT-11, AT-12, X-1 | `trace/events.ts`, `trace/replay.ts`, `trace/tracer.ts`, `trace/query.ts`, render's session layer; `autodiff`; `tensor/dtype.ts` | see each                                                                                             | all of them: interfaces (checkpoint payload, `Run` views, `Primitive.saves`), new machinery (`linearize`), memory policy (slabs) |

Notes on order and neighbours:
- Batch 1 can go first; it touches no file of the running agents. If the tensor review proposes a faster transpose
  kernel (X-3) in `tensor/_cpu/structure.ts`, give both to one agent.
- Batch 2 shares its files with the audit's batch A (findings 1 and 2); one agent should do all five. The `base/json.ts`
  half of AT-6a is in the running agent's list (the audit's finding 15).
- Batch 3 waits for the batched-Jacobians agent's merge (`autodiff/transforms.ts`).
- Batch 5 is the numerics review's area; agree with it before starting.
- Batches 2 and 7 both touch `trace/tracer.ts`; 7 is not ready to start before the owner decides.

Decisions for the owner:
1. Batch 4: accept that a `-0` in a cotangent is no longer turned into `+0` when a vector is split.
2. Batch 5: reuse `solve`'s LU factors in its vjp (last bits of the cotangent change).
3. AT-6b: keep checkpoints as structured copies and encode JSON only at export (changes `serialise` and
   `CheckpointEvent.state`).
4. AT-10: a stable live run (indexed recorder, uncopied `Run` view), a session and render design.
5. AT-11 and AT-12: whether a staging `linearize` and per-rule residuals are worth new machinery.
6. X-1: a slab allocator for small tensors (faster allocation against slabs pinned by long-lived small tensors).

## 4. Looked at and found fine

- Forward mode: `jvp` of a scalar chain costs 0.59 µs an operation against 0.10 µs eager; the difference is the tangent
  rules' own operations.
- `vmap`: 1.31 µs an operation over a batch of 20 against 0.65 µs eager on a 20-vector; `vmap(grad)` 3 µs a forward
  operation; batch rules exist for every core primitive (the exceptions are AT-9).
- Large operands: on 400-element chains the sweep's bookkeeping is about 6% of a gradient (the kernels, `sin`/`cos` and
  allocation are the rest).
- Memory of the sweep: a node's cotangents are released once its rule has run (`autodiff/reverse.ts:170-172`,
  autodiff-review F22 fixed). `vjp`'s pullback keeps the tape until it is dropped, as it must.
- `needs` (FD-12): honoured by the binary operations and `matmul`.
- The checks of tangents and cotangents (`autodiff/_validate.ts`): 34 ns with the message built per call, 36 ns with a
  constant one: no cost.
- Shapes for the JIT: tensors are one object literal (`tensor/_cpu/_util.ts:16`), each trace kind makes values of one
  shape, so `bind` sees two or three shapes in a `grad` or a Hessian; deeper nesting (a `vmap` of a Hessian) can reach
  five, not measured as a cost.
- Fixed cost of a transform: `grad` of one operation 1.0 to 1.2 µs, of which the sweep's fixed part is the larger (AT-4
  removes most of it); `withLevel` and `claimTrace` one small array per call.
- `customVjp`'s and `checkpoint`'s `abstractEval` run the forward function, but only for `vmap` of an empty batch and in
  `checkpoint`'s replay; `checkpoint` (rematerialisation) has no caller in the library.
- Taylor mode: the per-primitive fallback through the jvp rule is off the library's hot paths.
- `solveBanded`, `solveTridiagonal` and `solveToeplitz` are primitives with their own kernels now (autodiff-review F29
  fixed).
- The driver: 0.13 to 0.27 µs a step (the audit), including the log contexts a session builds per step (two, plus the
  driver's default one it replaces).
- `summarise` is one pass without a copy (FD-37); the scheduler's `fired` appends (FD-1); `recorder.forget` searches
  from the end; `seek` reads the live events; the per-event `JSON.stringify` happens only with a finite byte budget,
  which no caller in the library sets.
- `subRun` (three callers) and taps: no cost when nothing records.
- JSON checkpoints in memory: the same size as the data.
