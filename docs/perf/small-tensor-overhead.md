# Small-tensor overhead

What a tensor operation costs when the tensor is small (a scalar, a few hundred elements), where that time goes, and
what was changed. This answers the slow rows P-7, P-1 and P-2 of the ml-concepts engine gaps (`docs/aifn/gaps-review.md`,
change 3: speed at the root, no scalar twins of public APIs).

## How it was measured

Node 24.22 on macOS (Apple silicon), the engine source run directly (`node --experimental-transform-types`), each loop
warmed up first and timed with `performance.now()`. The machine was shared with other agents (load average 12 to 23), so
single figures carry about 20% noise; each was taken at least twice. The scripts were short (seconds), small sizes only.

## Measurements

Before is `main` at 463bae601; after is with the three changes of the decisions below.

| Path | Before | After |
| --- | --- | --- |
| `add(s, s)`, two 0-d tensors | 0.20 µs | 0.17 to 0.19 µs |
| `mul(s, 2)`, a 0-d tensor and a number | 0.22 µs | 0.07 µs |
| `sub(1, s)` | 0.13 µs | 0.05 µs |
| `item(s)` | 0.016 µs | 0.016 µs |
| `add(v, v)`, 400 elements | 1.6 µs | 1.1 to 1.4 µs |
| `mul(v, 2)`, 400 elements | 1.7 µs | 1.2 to 1.4 µs |
| `toFlat(v)`, 400 elements | 7.2 µs | 0.68 µs |
| `item(beta(2, 3).prob(x))`, one point | 11 µs | 11 to 12 µs |
| `beta(2, 3).prob(grid)`, 400 points at once | 80 µs (0.2 µs a point) | 80 µs |
| one step of the tensor-valued logistic map `r x (1 - x)` | 0.58 µs | 0.40 µs |
| the same step in plain JavaScript | 0.009 µs | 0.009 µs |
| `orbit(logisticMap(3.9), [0.3], { n: 5000 })` | 9.1 ms | 9.6 ms |
| `lyapunovExponents(logisticMap(3.9), [0.3], { n: 5000 })` | 53 ms | 52 ms |
| `cubicSpline` on 128 knots, build | 21 ms | 2.2 ms |
| `cubicSpline` on 1,024 knots, build | 3,135 ms | 2.9 ms |
| `cubicSpline`, evaluate at 1,024 points | 1.2 ms | 0.8 ms |

Where the 90 ns of a scalar `add` go, warmed up at one call site:

| Layer | Time | Share |
| --- | --- | --- |
| the CPU kernel: a new `Float64Array(1)` (25 ns), the tensor object with a copied and checked shape (17 ns), the broadcast of the shapes and the loop | 53 ns | 58% |
| the primitive's `impl` | 5 ns | 5% |
| `bind`: looking for a traced input among the operands, dispatch | 21 ns | 23% |
| `add` itself: `coerce2` (dtype promotion of the operands) | 12 ns | 13% |

A plain number operand added about 30 ns more: `coerce2` turned it into a 0-d tensor (a second typed array and tensor
object) before the kernel read it back.

Allocation is the floor. A `Float64Array` of one element costs 25 ns (it lives on the heap); one of 400 elements costs
0.74 µs (an off-heap backing store, zeroed), so an operation on 400 elements costs about 1.2 µs whatever it computes: the
loop itself takes 0.35 µs.

## Findings

1. **Reading a tensor back cost more than computing it.** `toFlat`, `toVector` and `toArray` used `Array.from` on the
   typed array, which walks its iterator: about 20 ns an element, and 200 ns for a single element. `toFlat` of 400
   elements took 7.2 µs, five times the operation that produced them, and `toFlat` is how most of the library reads
   results (about 3,000 call sites in the library).
2. **Tracing costs about a fifth of a scalar operation when nothing is traced.** `bind` checks each operand for a trace
   and finds none; the dtype and shape checks are a few nanoseconds each. No single check dominates.
3. **Plain numbers were turned into tensors.** Every `mul(x, r)` or `sub(1, x)` allocated a 0-d tensor for the number.
   Hand-written maps and densities are mostly made of such operations.
4. **The spline was not slow for overhead.** `cubicSpline` built two dense n x n matrices and solved A s = B y by a dense
   solve of A^-1 B: O(n^3) time and O(n^2) memory (3.1 s and 16 MB at n = 1,024; at n = 10,000 the two matrices alone would
   be 1.6 GB). The system is tridiagonal (corner entries for periodic ends), and scipy solves it banded.
5. **A Beta density per point is slow for its number of operations.** One call runs about 50 operations (the support
   test, the safe argument, two logarithms, the log-beta function), each at 0.2 µs. On a grid the same call costs 0.2 µs
   a point.
6. **The dynamics maps stay far slower than plain loops.** After the changes a step of the tensor-valued logistic map
   costs 0.40 µs against 0.009 µs in plain JavaScript (about 45 times); an orbit adds 0.2 µs a step for the algorithm
   driver (half of it the key of the step) and the copy of the point. `lyapunovExponents` takes a forward-mode Jacobian
   and a QR factorisation per step, about 10 µs a step, 360 times the 0.14 ms of the closed-form loop the figures used.
   As the brief says, the numbers are reported here and no scalar path was added.

## Decisions

**D1. Read storage out by a loop into a sized array.**
Recommendation: `toFlat`, `toVector` and the last axis of `toArray` copy with a loop into `new Array(n)` (one helper,
`numbersFrom` in `tensor/tensor.ts`).
For: 10 times faster at 400 elements and 20 times for one element; the same numbers in the same order; every caller of
`toFlat` gains without a change.
Against: the array is allocated with its length and then filled, so V8 tracks it as holey (no hole remains); one more
helper in the tensor module.

**D2. A float64 CPU tensor with a plain number takes a direct loop in `add`, `sub`, `mul` and `div`.**
Recommendation: when exactly one operand is a JavaScript number and the other a concrete float64 tensor on the CPU, the
operation computes the elementwise loop itself; anything else (a traced value, another dtype or backend, two tensors)
goes through `bind` as before.
For: two to three times faster for the commonest form in hand-written maps and densities (`mul(s, 2)` from 0.22 to
0.07 µs); the loop is the CPU kernel's loop for a 0-d operand, the same IEEE operation in the same order, so the
results are bit-identical (tested with `Object.is` over signed zeros, NaN, infinities and subnormals on both sides);
derivatives are unaffected because a traced operand never takes it.
Against: a second loop for four primitives that must stay in step with the kernel's; it bypasses `bind`, so a hook added
to `bind` later would not see these calls (there is none today).

**D3. `cubicSpline` solves its system banded.**
Recommendation: the matrix of the knot slopes is kept in band storage and solved by `solveBanded` (`numerics/linalg`),
the right-hand side B y + e is formed from the secant slopes with tensor operations (still linear in y, so the spline
stays differentiable in the data); periodic ends, whose matrix has corner entries, keep the dense solve.
For: O(n) time and memory, 1,000 times faster at 1,024 knots; it is scipy's own method; the envelopes of EMD and the
natural splines of the smoothing spline use it.
Against: not bit-identical with the dense path: the slopes differ in the last bits (the scipy fixtures, the exactness
on cubics with 2,000 knots and the gradient tests pass at their tolerances); periodic splines stay O(n^3).

**D4. No pool of typed arrays.**
Recommendation: keep allocating; do not pool storage.
For pooling: allocation is most of the cost of an operation on a few hundred elements (0.74 of 1.2 µs).
Against: tensors share buffers by contract (`reshape` is a view, `fromStorage` keeps the array it is given), so a pool
cannot know when a buffer is free without a release call in every caller.

**D5. Keep the shape copy and check in `wrap`.**
Recommendation: leave `wrap` as it is.
For changing it: about 7 ns, 8% of a scalar operation.
Against: every kernel would have to be audited for shapes it does not own; the gain is small next to D1 to D3.

**D6. No scalar twins of the dynamics maps or the spline.**
Recommendation: as the review decided, no `ScalarMap` or `cubicSplineValues`; the remaining gaps (about 45 times for a
map step, 360 times for Lyapunov exponents) are reported to the owner.
For: one API; every caller gains from D1 to D3.
Against: the figures that iterate a map on every slider drag stay slower than their closed-form loops; a figure that needs
the speed keeps its own loop in the site.

**D7. Densities on a grid, not per point.**
Recommendation: a figure evaluates `prob` once on the grid (0.2 µs a point) instead of once per point (11 µs a point);
no engine change.
For: 50 times faster with the API as it is.
Against: the site code changes its loops.
