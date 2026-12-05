# An arena for small tensors

Allocation is the floor under small tensors: a typed array of more than 64 bytes costs 0.35 to 1.8 µs to allocate (V8
keeps up to 64 bytes on its heap and gives anything larger an off-heap backing store), 20 to 34% of the profile of small
gradient workloads. This note designs the owner's decision (`docs/code-review/decisions.md`, "Design items"; tensor
review TB-23, autodiff review X-1): an arena scoped to `grad`, `vjp` and `vmap` that copies its outputs out on return, not a
global slab. It reports a prototype measured on an MLP gradient, L-BFGS on a 20-dimensional problem and NUTS on a small
target, says where an arena would break, and proposes the safe API.

## Status

Built on 2026-12-04, in the safe variant, with chunks of 4 KB and a window of 65 to 1,024 bytes where the first version of this
note said 32 KB and 65 to 4,096 (the re-measurement below explains why; the owner decided it). The code is `tensor/_arena.ts` (the
chunks), `tensor/arena.ts` (`inArena`, `retain`, `configureArena`) and `autodiff/_scope.ts`; the figures and tables below that
speak of 32 KB are the first measurements and stay as the record. The vitest configuration does not turn the poison setting on
(see the controls); how to run the suites under it is at the end of the re-measurement.

## Recommendation

1. Build the arena, in the safe variant, after the tensor batch of composites (TB-4, 11, 13, 21) has merged and the
   figures below are taken again; build it only if L-BFGS and NUTS still gain 1.1 times or more and the MLP gradient does not
   slow down. Today (main after tensor batches A, B and D, before C) the safe variants gain 1.1 to 1.4 times on L-BFGS and
   NUTS, which compute on vectors of 6 to 20 numbers, and between 0.92 and 1.1 times on an MLP gradient, whose arrays are
   larger.
2. The safe variant gives every outermost call of a transform a fresh slab chain and never reuses one: only arrays of 65
   to 4,096 bytes come from it (larger ones are allocated as now, where the slab's own cost would exceed the saving), in
   chunks of 32 KB, at most 4 MB a call (built as chunks of 4 KB and arrays of 65 to 1,024 bytes; see the status above). A tensor that outlives the call keeps its chunk alive and is never overwritten, so the
   worst a leak does is hold memory. Do not build the variant that reuses one slab and zeroes it on allocation: it is
   about 10% faster again and turns a leaked tensor into silently wrong numbers.
3. Scope it to the calls that finish before they return: `valueAndGrad`, `grad`, `gradAndAux`, `jvp`, `jacrev`, `jacfwd`,
   `hessian`, `hvp` and `vmap`. Not `vjp`: its pullback runs after it returns and reads the primals. A scope nested in another
   joins it, and only the outermost call copies out.
4. On return, copy every tensor or typed array of the result (value, gradient, aux, the output of `vmap`) whose buffer is one
   of the call's slabs into exact-size storage. Give a function a way to keep a temporary: `retain(x)` (public) copies out
   what is arena-backed and returns the rest as it is. Add `arena: false` to the options of the transforms, and an
   environment switch (`OMAI_ARENA=off`) for bisecting.
5. In the test suite, poison the slabs at the end of every call (fill them with NaN), so a tensor that escaped shows NaN where
   it is used and the test fails loudly. This is what turns a hazard into a test failure.

## What there is

Every kernel allocates its output with `allocate` (`tensor/dtype.ts:40-63`), a switch over the four dtypes that calls the
typed-array constructor, and about ten kernels allocate directly with `new Float64Array(n)` (`ops/arithmetic.ts:163`,
`_cpu/reduce.ts:182,227,250-251,352`, `_cpu/elementwise.ts:358,367,378`, `_cpu/structure.ts:52`). A tensor is `{ kind, dtype,
shape, data, backend }` with `data` a typed array of exactly `sizeOf(shape)` elements (`tensor/tensor.ts:28-34`; `wrap`
checks the length), so a view on a larger buffer is a valid tensor. No engine code reads a tensor's `data.buffer` (the only
`.buffer` readers decode bytes with a `DataView`).

`small-tensor-overhead.md` D4 decided against a pool of typed arrays: buffers are shared (`reshape` is a view, `fromStorage`
keeps the array it is given), so none can be released. An arena needs no release: a slab is garbage collected when no view
is left, and the problem it has is the reverse one, that one long-lived small tensor keeps its whole slab alive. TB-23
measured it with a global slab: keeping one 10-value result for each of 800,000 steps held 634 MB of array buffers where
the plain allocator held 9 MB, and a structured clone (a worker message) of a view copies its whole buffer.

The transforms are in `autodiff/transforms.ts`: `vjp` (`:105-158`) returns the output and a pullback that the caller runs
later; `valueAndGrad` (`:186-204`) runs both inside one closure; `grad`, `gradAndAux` follow it; `jvp` (`:272`), the Jacobians
(`:338-400`), `hessian` and `hvp` (`:434-476`) return values; `vmap` is `autodiff/vmap.ts:173-242`. Every one takes a level
with `withLevel` (`autodiff/_level.ts:12-23`), which already marks the traces of a call finished when it returns, "so a value
that escapes ... is recognised later by its trace". A traced value that a function stores outside it therefore raises an
error when it is used (`toArray`: "needs a concrete tensor, not a traced value"). What the guard does not see are concrete
tensors: constants, results of operations on data the function closes over, the `aux` of `gradAndAux`.

The optimisers and samplers reach the transforms through two choke points that already turn the result into numbers:
`flatObjective(...).valueAndGrad` (`optim/minimize/objective.ts:139-142`: `item(r.value)` and `flatOf(r.grad)`) and
`target(...).valueAndGrad` (`sampling/target.ts:129-132`: `item(r.value)` and `Float64Array.from(toFlat(r.grad))`).

## Measurements

Node 24.22 on macOS, the engine source run directly. The machine was shared with other agents (load average 8 to 30), so the
variants were interleaved block by block in one process (nine rounds) and each figure is a ratio against the plain
allocator in the same process; the ratios still move by about 10% between runs. Main is at `e8d0b6d79`: tensor batches A
(blocked `matmul`), B (kernels) and D are in; batch C (composites) is not, so there are more temporaries than there will
be.

Allocation, by itself (median of seven rounds):

|                                 | 8 values | 9 to 16       | 64     | 256    | 1,024   |
| ------------------------------- | -------- | ------------- | ------ | ------ | ------- |
| `new Float64Array(n)`           | 28 ns    | 471 to 496 ns | 533 ns | 571 ns | 1.30 µs |
| a view on a slab                | 24 ns    | 24 to 26 ns   | 26 ns  | 26 ns  | 26 ns   |
| the view, zeroed with `fill(0)` | 39 ns    | 39 to 41 ns   | 49 ns  | 75 ns  | 160 ns  |

A slab itself: `new ArrayBuffer(32 KB)` 3.1 µs, `new ArrayBuffer(256 KB)` 29.5 µs.

So a view saves about 450 ns of an allocation of 9 to 256 numbers, and the slab it comes from costs 3 µs for 32 KB: the arena
pays when a call allocates ten or more such arrays, and a slab of 300 KB (the size an MLP of 64 x 64 asks for) costs more
than it saves.

Where the time goes now (profile, sampler overhead excluded): L-BFGS on the 20-dimensional Rosenbrock function spends 10.6%
in `allocate`, 11% in garbage collection and 12% in `daxpy` and 3% in `dscal` (the optimiser's own vector arithmetic,
which allocates outside any transform and which an arena does not reach); the X-1 review measured 26.5% and 16% before
batches A and B. NUTS on a logistic target spends 17.7% in `allocate`.

The prototype, in the session's scratchpad (nothing in the repository changed): a Node loader hook rewrites the four
allocations of `allocate` and the `new Float64Array` and `new Uint8Array` of `_cpu/elementwise.ts`, `_cpu/reduce.ts` and
`ops/arithmetic.ts` to call an arena, and wraps the closure of `valueAndGrad` in a scope that copies the arena-backed
tensors of its result out. Three variants, switched at run time:
- `fresh`: a new slab for each outermost call, sized from the last call's use plus 25%; arrays above 64 bytes; never reused.
- `small`: chunks of 32 KB taken as needed; only arrays of 65 to 4,096 bytes; never reused. This is the recommendation.
- `reset`: one slab reused and zeroed on allocation. Unsafe; measured as the upper bound.

The ratios are speed against the plain allocator in the same process (above 1 is faster); the range is over three runs, at load
averages of 9 to 20. `small` was in the last two runs only.

| workload                                         | plain               | arena allocations a call | `fresh`      | `small`      | `reset`      |
| ------------------------------------------------ | ------------------- | ------------------------ | ------------ | ------------ | ------------ |
| MLP gradient, 16 x 8 x 16 (batch, inputs, width) | 25 µs a call        | 18                       | 0.99 to 1.10 | 1.04 to 1.11 | 1.15 to 1.22 |
| MLP gradient, 32 x 20 x 32                       | 61 to 65 µs         | 17                       | 0.96 to 0.97 | 0.95         | 1.09 to 1.12 |
| MLP gradient, 64 x 20 x 64                       | 224 to 240 µs       | 16                       | 0.92 to 0.95 | 1.04 to 1.06 | 1.13 to 1.19 |
| L-BFGS, 20-d Rosenbrock, 60 steps                | 4.4 to 5.5 ms a run | 26 a gradient            | 1.15 to 1.42 | 1.18 to 1.44 | 1.30 to 1.58 |
| NUTS, logistic 40 x 6, 60 warm-up and 60 draws   | 17 to 22 ms a run   | 28 a gradient            | 1.09 to 1.20 | 1.11 to 1.28 | 1.25 to 1.43 |

The L-BFGS minimiser, the NUTS chain, an 11 x 11 Hessian (`hessian`), a `vmap` and a gradient give the same bits in all three
variants (401 values compared with `Object.is`).

The result is as the allocation costs say: the gain is on small arrays and many of them. The MLP gradient makes 16 to 18
arena allocations of a few KB (32 KB at the widest) in a 25 to 240 µs call; L-BFGS makes 26 arena allocations a gradient,
mostly of 20 numbers (160 bytes), in about 36 µs of work a step. Wide tensors gain nothing because zeroing a slab costs
what allocating costs. The review's "1.2 to 1.8 times" was the upper bound with a global slab; with the safe variants it
is 0.92 to 1.44.

An earlier version of the prototype showed one more hazard. It scoped `grad` inside a `jvp` that was not scoped, and copied a
traced gradient out as a plain object, which lost its tangent: the Hessian of a sum of fourth powers came out 0 where it
is 12. The scope therefore opens only when no transform is active (`_level.ts`'s depth is 0), and the copy-out does not
enter traced values; the figures above are after that fix.

Hazards, in the prototype:

| a function that ...                                                                              | plain                           | `fresh` and `small`           | `reset`                                                    |
| ------------------------------------------------------------------------------------------------ | ------------------------------- | ----------------------------- | ---------------------------------------------------------- |
| stores a concrete temporary it computed from closed-over data, and the transform is called again | the value stays                 | the value stays               | the value is overwritten at the next call (0.3 became 0.7) |
| does it 2,000 times with a 64-value temporary each time                                          | +1.0 to 2.1 MB of array buffers | +61.7 MB (a 32 KB chunk each) | not measured                                               |
| stores a traced temporary                                                                        | an error when it is used        | the same                      | the same                                                   |

## Re-measurement after the tensor batches (2026-12-04)

The note's rule was to build the arena only if L-BFGS and NUTS still gain 1.1 times or more once the composites (TB-4, 11, 13, 21)
had merged. They have, together with the kernel and follow-up batches (`main` at `edaec6986`). A prototype of the safe
variant exactly as specified (fresh 32 KB chunks per outermost call, never reused, arrays of 65 to 4,096 bytes, 4 MB at most
a call, `valueAndGrad` scoped and copying out) was built in a worktree and switched on and off at run time, so both arms run in
one process, alternating block by block (15 to 31 rounds a run, the order swapped every round). The machine was shared (load
average 7 to 30), so every figure is a ratio, plain allocator time over arena time (above 1 is faster), as the median over
the rounds. Four runs of the exact variant, one of them on CPU time instead of wall time.

| workload                                       | arena allocations a gradient | exact safe variant, range of the run medians | the note's figure |
| ---------------------------------------------- | ---------------------------- | -------------------------------------------- | ----------------- |
| L-BFGS, 20-d Rosenbrock, 60 steps              | 26                           | 1.12 to 1.34 (CPU time 1.31)                 | 1.18 to 1.44      |
| NUTS, logistic 40 x 6, 60 warm-up and 60 draws | 10 (28 in the note)          | 0.97 to 1.06                                 | 1.11 to 1.28      |
| the logistic gradient alone                    | 10, 320 bytes each           | 0.97 to 1.06                                 | not taken         |
| MLP gradient, 16 x 8 x 16                      | not counted                  | 0.87 to 1.04                                 | 1.04 to 1.11      |

The L-BFGS gain is as before. NUTS does not clear 1.1: the composites removed most of the temporaries of a logistic gradient (28
arena allocations became 10), and the fixed price of a chunk is now about what the ten views save. A 32 KB chunk costs about
3 us however little of it a call uses, and a call that uses 3.2 KB pays for 32 KB: ten views save about 4.5 us, the chunk takes 3
us, and the scope and the copy-out add a little more, against a gradient of 13 us.

The cost of the chunk is the lever. The same prototype with chunks of 4 KB (arrays of up to 4,096 bytes then take a chunk of their
own; one run on wall time and one on CPU time, medians, with the ratio of the fastest blocks in brackets):

| workload                    | 4 KB chunks, wall time | 4 KB chunks, CPU time |
| --------------------------- | ---------------------- | --------------------- |
| L-BFGS                      | 1.47 (1.43)            | 1.41 (1.28)           |
| NUTS                        | 1.18 (1.11)            | 1.22 (1.29)           |
| the logistic gradient alone | 1.18 (1.13)            | 1.25 (1.19)           |
| MLP gradient                | 0.99 (0.99)            | 1.02 (0.98)           |

Chunks of 8 KB were in between (NUTS 1.13, with its fastest blocks at 1.03). These are uniform chunk sizes in a prototype; a first
chunk of 4 KB followed by larger ones was not measured. L-BFGS, a NUTS chain and a Hessian gave the same bits with and without the
arena in the prototype (compared as JSON text).

Outcome of the first measurement: the exact variant did not clear the bar on NUTS, and the chunk size was the lever. The owner decided to
build the arena with small chunks: 4 KB uniform chunks, arrays of 65 to 1,024 bytes (a quarter of a chunk, so at most a quarter of a chunk
is left over when an array does not fit), 4 MB at most a call (1,024 chunks). A 2 KB first chunk growing to 8 KB, and 2 KB uniform chunks, were
tried and were not clearly better (under a load of 25 to 30 the three differ by less than the noise), so the chunk is 4 KB.

### The built arena, measured

The benchmark is `scripts/perf/arena-workloads.ts` (`--only`, `--rounds`; wall and CPU time in one table). `valueAndGrad`, `grad`, `gradAndAux`, `jvp`, the Jacobians, `hessian`, `hvp`, `vhp` and `vmap` are scoped; the same benchmark as above, the arena on or off
at run time in one process, alternating block by block (31 rounds, three runs on wall time and three on CPU time, the machine at a load
of 22 to 30). Plain allocator time over arena time (above 1 is faster); the range is over the medians of the three runs, and in brackets
the ratio of the fastest blocks.

| workload                                                            | wall time                   | CPU time                    |
| ------------------------------------------------------------------- | --------------------------- | --------------------------- |
| L-BFGS, 20-d Rosenbrock, 60 steps (26 arena allocations a gradient) | 1.34 to 1.43 (1.22 to 1.45) | 1.28 to 1.33 (1.35 to 1.38) |
| NUTS, logistic 40 x 6, 60 warm-up and 60 draws                      | 1.13 to 1.21 (1.15 to 1.20) | 1.18 to 1.25 (1.22 to 1.23) |
| the logistic gradient alone (10 arena allocations)                  | 1.07 to 1.29 (1.15 to 1.18) | 1.22 to 1.29 (1.17 to 1.26) |
| MLP gradient, 16 x 8 x 16                                           | 1.01 to 1.07 (1.04)         | 0.99 to 1.00 (1.00 to 1.01) |
| MLP gradient, 64 x 20 x 64 (arrays above 1 KB stay on the heap)     | 0.97 to 1.00 (0.94 to 0.97) | not taken                   |

The MLP, whose arrays are mostly wider than the window, does not change within the noise, and a gradient in which no array reaches the window
pays only the scope: a gradient of 4 values took 3.0 us with the arena off and 3.2 us on at the median (2.8 and 2.75 us at the fastest). Every state and every tape entry of L-BFGS, BFGS,
Newton, Newton-CG and the trust-region method, every transition of HMC and NUTS, a NUTS run with window adaptation and two Laplace fits are
the same bits with the arena on and off (`optim/minimize/arena.test.ts`, `sampling/hamiltonian/arena.test.ts`,
`probprog/variational/engines/laplace.arena.test.ts`), and the pinned and golden tests of 157 files of the autodiff, optimiser, sampler and
tensor folders pass with the arena on, with `OMAI_ARENA=off` and with `OMAI_ARENA_POISON=1`, except one pinned case that fails the same way on
`main` without the arena code (`autodiff/reverse.test.ts`, "jacrev inside grad: the same bits as before", whose pin the traced-Jacobian merge
left stale) and two tests that timed out once under the load with the arena off and passed alone.

Running the suites under the poison setting, from `packages/engine`: `OMAI_ARENA_POISON=1 vitest run <files>` (any list of test files; the
variable is read when the module loads). A test that fails only under it keeps an array past its call: the array shows NaN (a float), -1 (an
int32) or 255 (a bool), and `retain` in the function that keeps it is the fix. Turning it on for the whole suite is one line in the engine
project of `vitest.config.ts` (`env: { OMAI_ARENA_POISON: '1' }`); it is left off until the full suite has been run under it once.

## Design

### Scope and the slab

As built: `tensor/_arena.ts` (private; the state and `arenaFloat64`, `arenaFloat32`, `arenaInt32`, `arenaUint8`, which `allocate` asks first) and
`tensor/arena.ts` (public: `inArena(fn, options)`, `retain`, `configureArena`, `ArenaOptions`; the copy-out lives here because it needs `isTensor`, and
`_arena.ts` must not import the tensor module that imports it). The sketch of the first version of this note, kept for the record:

```ts
/** Run a call that finishes before it returns. The outermost call opens the arena; a nested one joins it. */
export function inArena<T>(fn: () => T, detach: (result: T) => T): T
/** For `allocate`: arrays of 65 to 4,096 bytes come from the open arena, the rest from the heap. */
export function arenaArray(
  kind: 'f64' | 'f32' | 'i32' | 'u8',
  length: number,
): Float64Array | Float32Array | Int32Array | Uint8Array | undefined
```

`allocate` asks `arenaArray` first; it returns `undefined` outside an arena or for a size the arena does not serve, and the
constructor runs as it does now. The ten direct `new Float64Array` sites of the kernels go through `allocate` or the same
function. An allocation rounds its offset to 8 bytes; the chunk is a fresh zeroed `ArrayBuffer`, so no zeroing is needed.
The arena holds a chain of chunks and a byte count; at 4 MB it stops and the heap serves the rest, so a long loop inside one
call cannot hold more than it would have held plus 4 MB.

The state is one module-level variable, as `_level.ts`'s depth is ("the one piece of internal bookkeeping state in the tensor
machinery"); it is balanced by `try/finally`, so an exception closes the arena.

### Copy-out

`detach` walks the result (plain objects, arrays, tensors, typed arrays; the same domain as `unwrapOwn` in
`transforms.ts:60-70`) and copies each tensor or typed array whose buffer is one of this call's chunks into exact-size
storage (0.5 µs for 256 numbers). It leaves everything else as it is. A class instance or a function in `aux` is not
entered: a tensor held by it is not copied and keeps its chunk alive (retention, not corruption). `retain(x)` is the same walk,
callable inside the function: it copies out what is arena-backed, and is the identity outside an arena.

### Which transforms, and how they nest

| Transform                                                                            | Scoped                                              | Why                                                                                 |
| ------------------------------------------------------------------------------------ | --------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `valueAndGrad`, `grad`, `gradAndAux` (`transforms.ts:186-254`)                       | yes, the whole closure, so the pullback runs inside | forward and backward both allocate                                                  |
| `vjp` (`:105-158`)                                                                   | no                                                  | the pullback is called after it returns, any number of times, and reads the primals |
| `jvp` (`:272`), `jacrev`, `jacfwd`, `jacobian`, `hessian`, `hvp`, `vhp` (`:338-476`) | yes                                                 | they return values; a Jacobian's pullbacks run inside                               |
| `linearize` (`:498`)                                                                 | no                                                  | it returns a function that runs later                                               |
| `vmap` (`vmap.ts:173-242`)                                                           | yes, around `withLevel` and the loop fallback       | it returns values                                                                   |
| `customVjp`, `customJvp`, `checkpoint` (`autodiff/custom.ts`)                        | inside their caller                                 | their residuals live as long as the call                                            |

A scope inside a scope joins it: `hessian` is `jvp` of `grad`, `vmap(grad(f))` is two; the inner results are arena-backed until
the outermost call copies them out. An arena opens only when no transform is active (the depth of `_level.ts` is 0): a
`grad` called under a `vjp`, which is not scoped, runs on the heap, because its result flows on into a trace that is still running.
`linearize` runs its function once, outside any trace, so a `grad` inside it opens its own arena as at the top level; its tangent
function runs a `jvp`, which is scoped.

### Controls

`GradOptions` and the options of the other transforms gain `arena?: boolean` (default true); `OMAI_ARENA=off` turns every
arena off, and `OMAI_ARENA_POISON=1` fills each chunk with 0xFF bytes when its call ends (NaN as a float64 or float32, -1 as an int32,
255 as a bool), so any array used after its call shows wrong numbers and the test of the code that did it fails. Both are read when
`_arena.ts` loads (`globalThis.process.env`, so a browser has neither) and can be changed at run time with `configureArena({ enabled,
poison })`, which returns the settings from before. The arena's own tests set the poison; `vitest.config.ts` does not (see the status).

## Where it would break

- A function that keeps a concrete temporary (writes it to an outer variable, pushes it on a history, returns it inside an
  object that `detach` does not enter). With the safe variant the value is correct and its chunk is kept alive: 4 KB a call
  in the built arena (32 KB in the first measurement's hazard above). Poisoning finds it in tests; `retain` fixes it.
- A traced temporary kept outside: already an error, unchanged.
- A transform called while an unscoped one is running (`grad` under a `vjp`): by the depth rule it runs on the heap. The first prototype opened an arena there and copied a traced gradient out as a plain object; a Hessian that is 12
  came out 0.
- A pullback from `vjp` used later: `vjp` is not scoped, so nothing changes. If `vjp` were scoped the arena would have to live as
  long as the pullback, which is the same as not scoping it.
- A custom rule that stashes a tensor in a module-level cache or an object the caller keeps. A cache keyed by data, filled
  from inside a transform, would hold chunks: audit the caches of `numerics` and `kernels` (Gram matrices, factorisation
  memos) when the work is done.
- Nested transforms: covered, one arena for the outermost call. A function that calls `grad` for each of 10,000 inner steps
  inside one outer call keeps up to 4 MB of small arrays until the outer call returns, where the plain allocator would have
  freed them as it went; the cap is what bounds it.
- A function that never returns (an exception): the arena closes in `finally`. An async function cannot be transformed
  (`flattenOutput` rejects a promise), so there is no interleaving.
- Workers: an arena is module state of one realm; a worker has its own. Returned values are copied out, so a tensor
  posted to or from a worker never carries a slab (a structured clone of a view copies its whole buffer).
- Alignment and dtype: offsets are multiples of 8 bytes, so every typed array is aligned; `Uint8Array` masks of 65 bytes or
  more are served too.
- Memory: the arena holds every small temporary of a call until it ends. For the call that holds them anyway (the reverse tape
  keeps every intermediate, autodiff review AT-12) nothing changes; for temporaries that die early it adds up to the cap.
- Users of `tensor.data` who keep a typed array (`toFlat` returns one): a view of a chunk that escapes keeps the chunk alive;
  the copy-out covers returned typed arrays only.

## Migration

1. `tensor/arena.ts` and `allocate`, with tests: a view is valid, aligned, zeroed; a nested call joins; the cap; an exception
   closes; poison; `retain`; a result with arena-backed leaves has none after `detach`.
2. `valueAndGrad` and the one-closure transforms, then `vmap` and the Jacobians; tests that results are bit-identical with
   and without the arena (`checkPrimitive` on the primitives, the golden fixtures of the optimisers and samplers, which must not
   move), and that the test configuration's poison catches a deliberate leak.
3. Re-measure on the three workloads and on the quadratic form, the logistic and normal likelihoods of TB-23, after batch C.
   If they do not clear 1.1 on the small-vector workloads, do not merge. (Done: see the re-measurement; L-BFGS, NUTS and the logistic gradient clear it
   with 4 KB chunks, and the MLP does not move.)
4. Document `retain` and `arena` in the autodiff and tensor folder summaries; add `tensor/arena.ts` to `docs/structure.md`.

## Decisions

**D1. Build an arena at all.**
Recommendation: yes, scoped to the transforms, safe variant, conditional on the re-measurement after batch C.
For: 1.1 to 1.4 times on the workloads where small arrays dominate (L-BFGS and NUTS on vectors of 6 to 20 numbers, the
optimisers and samplers of the engine); results bit-identical; no change to any signature but two optional ones; the
alternative, cutting temporaries (TB-4, 11, 13, 21), is happening anyway and the arena adds to it.
Against: no gain on matrix-sized gradients (0.92 to 1.1 times on the MLP); a new memory hazard in a library whose tensors
are otherwise freely shared; the gain shrinks as the composites remove temporaries, and may fall under what is worth the
machinery. Leave allocation alone is a respectable choice and the first one to take if the re-measurement disappoints.

**D2. A fresh slab for each call, never reused (not the reset variant).**
Recommendation: never reuse.
For: a leak costs memory and never a wrong number; no zeroing; a leak can be found by poisoning.
Against: about 10% slower than the reset variant (MLP 16 x 8 x 16: 1.15 to 1.22 against 1.04 to 1.11; L-BFGS 1.30 to 1.58
against 1.18 to 1.44; NUTS 1.25 to 1.43 against 1.11 to 1.28), because a chunk costs 3 µs to allocate.

**D3. Only arrays of 65 to 1,024 bytes, in chunks of 4 KB, 4 MB at most.**
Decided 2026-12-04 (the first version said 4,096 bytes and 32 KB: a chunk costs the same however little of it a call uses, 3 us for 32 KB
against 0.4 us for 4 KB, and the re-measurement showed NUTS gaining nothing with the 32 KB chunk). A chunk holds a few arrays of the
window; a leak pins 4 KB, not 32 KB.
Recommendation: as stated.
For: the gain is on small arrays; a large slab costs more than it saves (29.5 µs for a 256 KB slab, where a 32 KB chunk costs
3 µs and saves 0.45 µs on each array it serves); the cap bounds what an arena can hold.
Against: three constants to tune; a graph with many arrays of 5 to 20 KB gets no help.

**D4. `vjp` is not scoped.**
Recommendation: not scoped.
For: its pullback outlives it.
Against: callers of `vjp` (a Jacobian built by hand, a custom training loop) get nothing; a documented pattern, `valueAndGrad`,
covers most of them.

**D5. Copy-out by buffer identity over the result, with `retain` for a function that keeps a temporary.**
Recommendation: as stated.
For: no tracking of values, only a set of the call's chunks; correct for any pytree of plain objects and arrays.
Against: a temporary inside a class instance or a closure is not found; the tests' poisoning is the net.

**D6. Poison in tests.**
Recommendation: a setting that the arena's own tests turn on; not on in `vitest.config.ts` until the full suite has been run under it once
(decided 2026-12-04; the first version said on in the test configuration).
For: turns the one hazard into a failed test, at the cost of one fill a call in tests.
Against: it finds a leak only where a test runs the leaking code; a leak in a path no test exercises stays a retention.

### Needing the owner

1. D1: whether 1.1 to 1.4 times on small-vector gradients and nothing on matrices is worth a new, bounded memory hazard; the
   re-measurement after the composites decides it, and the owner can leave it there.
2. D2: whether the reset variant's extra 10% is ever worth silently wrong numbers on a leak (the recommendation is no).
3. Whether the transforms' options may gain `arena`, and the surface may gain `retain`.
