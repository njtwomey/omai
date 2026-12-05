# Core efficiency audit

Where the core (`packages/engine/src/lib`) spends time and memory it does not need to, measured on about sixty small
workloads and ranked by the gain on a realistic call and the ease of the fix. It follows `small-tensor-overhead.md` (the
cost of one operation on a small tensor, fixed this morning) and leaves out what other agents are fixing now: the
message-passing engine's verdict, its residual schedule and TrueSkill through time; the Bayesian optimisation loop,
`choleskyJitter`'s copies, Philox's allocations, the L-BFGS phase of `fit`, self-training's confidence and
`attentionReach`.

## How it was measured

Node 24.22 on macOS (Apple silicon), the engine source run directly (`node --conditions=source
--experimental-transform-types`), source at 6c46d97b2. Each workload was warmed up for a quarter of its budget, then run
for one second; the figure is the median. Profiles were taken with `node --cpu-prof` (250 µs interval), one process per
workload, and only the samples under the workload's own call were counted. The machine was shared with other agents (load
average 5 to 17), so single figures carry 20 to 30% noise; every before-and-after pair below was measured back to back, and
the prototypes of the fixes were checked against the library's own output with `Object.is` on every element. Sizes were
kept small (one second a workload, at most 100 MB a process). Profiles under `--experimental-transform-types` report shifted
line numbers, so the lines below were read from the source.

## Ranked findings

Impact is the gain on the realistic call in the measurement column; ease is the size of the change; risk says whether the
numbers a caller gets could change.

| #   | Finding                                                                                                                                                                  | Where                                                                                                                             | Measurement                                                                                                                                                                                                               | Impact                 | Ease               | Risk                            |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | ------------------ | ------------------------------- |
| 1   | Estimator fits record checkpoints although they ask for none                                                                                                             | `trace/session.ts:238-250`, `learn/bases/iterative.ts:347,359`, `learn/bases/trainer.ts:475,482`                                  | random forest, 100 trees, 500 x 10: 934 ms, 320 ms with `explain: false`; 101 checkpoints holding 34.8 MB of JSON                                                                                                         | high                   | easy               | none to results                 |
| 2   | `observe` runs when the policy records only checkpoints                                                                                                                  | `trace/algorithm.ts:220-245` (its costly consumer: `message-passing/engine/run.ts:170`)                                           | EP on the radon model with `logs: 'off'`: 2.2 to 2.7 s, 1.55 s with `past: false`; 29% of the run is the evidence computed and thrown away (51% for logistic regression)                                                  | high (EP)              | easy               | none to results                 |
| 3   | Pairwise distances go through an `[m, n, d]` broadcast                                                                                                                   | `numerics/geometry/distances.ts:178,279-290`, `distances/evaluate.ts:129-172`                                                     | `cdist` 500 x 500 x 8: 23 ms (35 to 39 ms before the one-line fix below), a direct loop 3.5 ms, bit-identical; `distanceMatrix` of 600 points in 10 dimensions: 203 ms and 91 MB more resident memory for a 2.9 MB result | high                   | medium             | none (forward values identical) |
| 4   | Tree records keep every candidate split and every row list                                                                                                               | `trees/criteria.ts:289,447`, `trees/grow.ts:278-349`, `trees/decision-tree.ts:207`, `exposition/_check.ts:39-82`                  | decision tree 1000 x 10, depth 8: record 9.9 MB (21 MB at 2000 rows); `explain: false` 64 ms against 20 ms with `record: 0`                                                                                               | high (trees)           | easy, owner's call | the record's content            |
| 5   | Forward Jacobians and Hessians make one `jvp` pass per input                                                                                                             | `autodiff/transforms.ts:342-353,403-406`                                                                                          | Newton on logistic regression (300 x 6): 17 ms, 85% in the Hessian; a 30-d Hessian 1.96 ms, 0.19 ms as one `vmap` over the basis                                                                                          | medium-high            | medium             | signed zeros only               |
| 6   | HMC and NUTS vector helpers allocate through `Float64Array.from({ length })` and typed `map`                                                                             | `sampling/hamiltonian/integrators.ts:74-98,190-210`, `sampling/hamiltonian/nuts.ts:48`                                            | NUTS on a 10-d target with a plain-JavaScript gradient: 16 ms for 200 iterations, about two thirds in those helpers                                                                                                       | medium                 | easy               | none                            |
| 7   | Linear-algebra kernels walk row-major storage by columns                                                                                                                 | `numerics/linalg/_kernels.ts:61-103,222-271,380-519`                                                                              | eigh 300: 141 ms, 95 ms with the rotations on the transpose; QR 300 x 210: 45 ms to 32.5 ms; a triangular solve with 200 right-hand sides 7.3 to 4.8 ms; all bit-identical                                                | medium                 | easy               | none                            |
| 8   | The split search builds an object and closures for every threshold                                                                                                       | `trees/criteria.ts:289,317-350,413-433`                                                                                           | gradient boosting 500 x 10, 20 stages: 96 ms, 74% in the search, its closures and `evaluate`                                                                                                                              | medium                 | medium             | none if the sort order is kept  |
| 9   | Histogram boosting keeps one array per feature and per statistic                                                                                                         | `ensembles/histogram-boosting.ts:142-160,247-248`                                                                                 | 1000 x 10, 20 iterations: 96 to 106 ms, about half in building histograms                                                                                                                                                 | medium                 | easy               | none                            |
| 10  | `erf` by a series and a continued fraction                                                                                                                               | `numerics/special/_kernels.ts:16-75`                                                                                              | 140 ns a value (`erf` of 10,000 values 1.4 ms, `ndtr` 0.83 ms)                                                                                                                                                            | medium                 | medium             | last bits                       |
| 11  | The SVD of a tall matrix runs Jacobi on the whole matrix                                                                                                                 | `numerics/linalg/_kernels.ts:592-656`                                                                                             | `pca` 500 x 50: 17.5 ms, 78% in the Jacobi sweeps                                                                                                                                                                         | medium (PCA)           | medium             | last bits                       |
| 12  | Kernel ridge inverts an SPD matrix by LU                                                                                                                                 | `kernel-methods/kernel-ridge.ts:106-114`                                                                                          | n = 300: 67 ms, 87% in `inv`                                                                                                                                                                                              | low-medium             | easy               | last bits                       |
| 13  | Brute-force neighbours sort every row with a comparator                                                                                                                  | `learn/neighbours.ts:140-170`                                                                                                     | 500 queries against 1000 x 8: brute 224 ms, KD tree 23 ms                                                                                                                                                                 | medium (brute metrics) | easy               | none                            |
| 14  | The spatial-tree query allocates at every node                                                                                                                           | `numerics/spatial/trees.ts:242-320`                                                                                               | k-NN predict, 500 queries against 1000 x 8: 19.6 ms, 78% in the recursion                                                                                                                                                 | low-medium             | easy               | none                            |
| 15  | Smaller copies: k-means copies the data every Lloyd step, generators build nested arrays, `toJson` maps typed arrays through their iterator, state arrays grow by spread | `numerics/spatial/quantisation.ts:58`, `cluster/kmeans.ts:182-185`, `tensor/tensor.ts` (`flatten`), `base/json.ts:143`, 338 sites | 2 to 30% of their calls, under 3 ms on the realistic call                                                                                                                                                                 | low                    | easy               | none                            |

## Findings

### 1. Estimator fits record checkpoints although they ask for none

- Measurement. Every estimator on the iterative base (`fit`) checkpoints its whole state about a hundred times. Decision
  tree 1000 x 10, depth 8: 151 to 190 ms; 56% of the profile is `stateToJson` of four checkpoints of 8.5 MB of JSON each.
  Random forest, 100 trees, 500 x 10: 934 ms against 320 ms with `explain: false`, 101 checkpoints holding 34.8 MB of JSON
  (6.1 MB at 40 trees, 0.5 MB at 10: each checkpoint holds every tree grown so far, so the total grows with the square of the
  number of trees). Gradient boosting, 100 stages: 781 ms against 645 ms (7.9 MB). `mlpClassifier` on the trainer base:
  1557 ms against 1380 ms (8.7 MB). Histogram boosting 7%, k-means 1.5%.
- Cause. `fit` passes `past: false` (`iterative.ts:359`, `trainer.ts:482`, `sweep.ts:371`), but `session` reads `past`
  only when `logs` is `'off'` (`session.ts:248`); with the default `logs` it always gives `resolve` a
  `checkpointInterval` (`session.ts:244`), and `resolve` turns checkpoints on whenever an interval is given
  (`contract.ts:585`).
- Fix. In `session`, with `past: false` pass no `checkpointInterval` whatever the log mode.
- Gain. Decision tree about 2x; random forest about 2x (checkpoints are 47% of the profile of a 100-tree fit) and 35 MB
  less held at 100 trees (hundreds of MB at 500 trees on larger data); boosting and trainers 10 to 20%.
- Risk. No result changes. A fitted value's `run` keeps its metrics, messages and records but no checkpoints, so
  `seek` on a fitted tape would no longer work (the docs promise checkpoints only to sessions; grep the site and render for
  `seek` on `fitted.run` before merging).

### 2. `observe` runs when the policy records only checkpoints

- Measurement. A session with `logs: 'off'` keeps checkpoints by default, so its run is "enabled" and the stepper calls
  `observe` at every scheduled step (`algorithm.ts:245`). The EP algorithm's `observe` computes the log evidence over
  every factor, the marginals, the verdict and a message per edge (`run.ts:170-200`); none of it is recorded, because the
  policy has `metrics: false` and records no messages. Radon: 2.2 to 2.7 s with `logs: 'off'`, 1.55 s with `past: false`
  (the checkpoints themselves are 0.5%); logistic regression 23 to 36 ms against 10 to 12 ms.
- Who pays. Every EP or VMP session with `logs: 'off'`: the probprog EP runner (`probprog/ep/run.ts:190`), the coverage
  runs (`probprog/ep/ep-coverage.ts:185`), the digests and `scripts/ep-perf.ts`.
- Fix. In the stepper, observe only when the policy records metrics, tensors, messages or frames (decided once per run), and
  observe the last state once at the end for the summary of the `end` event.
- Gain. 30 to 50% of every logs-off EP run.
- Risk. No result changes; the change is in `trace` only, but the EP agent works next door (its `observe` calls the
  verdict), so the two should not merge blind.

### 3. Pairwise distances go through an `[m, n, d]` broadcast

- Measurement. `cdist` and `pairwiseDistances` reshape to `[m, 1, d]` and `[1, n, d]` and compose tensor operations:
  three temporaries of m n d doubles (48 MB at 500 x 500 x 8; 320 MB each for 2000 points in 10 dimensions). `cdist` 500 x
  500 x 8: 35 to 39 ms before the fix below, 23 ms after it, 3.5 ms as a direct loop (1000 x 200 x 3: 22.6, 8.9, 1.6 ms;
  200 x 200 x 50: 17.6, 12.3, 2.8 ms). `distanceMatrix` of 600 points in 10 dimensions: 203 ms and 91 MB more resident
  memory for a 2.9 MB result; of 1000 points in 3 dimensions: 486 ms. DBSCAN on 500 points spends 66% in `distanceMatrix`.
- Who pays. Everything built on `distanceMatrix` or `pairwiseDistances` (about 30 call sites): DBSCAN, HDBSCAN, OPTICS,
  agglomerative clustering, k-medoids, affinity propagation, t-SNE, MDS, spectral embedding, the neighbour-based anomaly
  detectors, brute-force neighbours, swarm search.
- Fix. A pairwise primitive for the Minkowski family (euclidean, squared euclidean, cityblock, chebyshev, minkowski, with
  weights and variances) whose kernel loops rows against rows and accumulates over the coordinates in order, with `jvp` and
  `vjp` rules (checked by `checkPrimitive`); `cdist`, `pairwiseDistances` and `distanceMatrix` use it, and the other
  metrics keep the broadcast but in row blocks so no temporary passes a few MB. One owner: `numerics/geometry` holds the
  kernel, `distances` calls it.
- Gain. 6 to 14x on the distances, memory from O(m n d) to O(m n); DBSCAN-like methods 2 to 3x.
- Risk. The forward values are bit-identical (the prototype matched with `Object.is` on every element); the derivative
  rules are new code.

### 4. Tree records keep every candidate split and every row list

- Measurement. The standalone tree records every candidate split it evaluated (`record` defaults to all) and every node
  keeps its row indices, in the state and in the exposition record. At 10 features and depth 8 the record is 4.2 MB at 500
  rows, 9.9 MB at 1000 and 21.3 MB at 2000. Fit time with `explain: false`: 64 ms, and 20 ms with `record: 0` as well
  (1000 rows); 128 ms and 44 ms at 2000 rows. In the default fit, `seal` copies the record with a check per number (21% of
  the profile) and the checkpoints of finding 1 serialise the same lists.
- Fix. Default `record` to the best few candidates per feature (say three) for the standalone tree (the ensembles already
  pass `record: 0`); keep the rows in one partitioned index array with a `[start, end)` per node and give the slice when a
  record asks.
- Gain. 2 to 3x on a tree fit and a record ten times smaller.
- Risk. The record's content: a view that shows every candidate would ask for `record: undefined`. Owner decision.

### 5. Forward Jacobians and Hessians make one `jvp` pass per input

- Measurement. `jacfwd` runs `jvp` once per basis vector (`transforms.ts:346`), and `hessian` is `jacfwd(grad(f))`.
  Newton on logistic regression (300 x 6): 17 ms, 85% in the Hessian. A prototype `vmap` over the identity basis: 30-d
  Hessian 1.96 ms to 0.19 ms, 6-d 0.17 to 0.06 ms; the values are equal (largest difference 0), only zeros may change sign.
- Fix. `jacfwd` as `vmap` of `jvp` over the basis (JAX's form), `jacrev` as `vmap` of the pullback, with the present
  loop as the fallback for a function whose primitives lack a batching rule.
- Gain. 3 to 10x on Hessians and Jacobians (Newton, trust-region and Laplace methods).
- Risk. Signed zeros; a batching rule that is wrong would now be exercised by every Hessian.

### 6. HMC and NUTS vector helpers allocate through `Float64Array.from({ length })`

- Measurement. The leapfrog builds each position with `Float64Array.from({ length: dim }, fn)` (`integrators.ts:198`), the
  momentum with a typed `map` (`:195`, `:206`), the diagonal velocity the same way (`:76`), the U-turn test builds three
  arrays (`:88-98`) and NUTS adds momentum sums with a typed `map` (`nuts.ts:48`). NUTS on a 10-d target with a plain
  gradient: 16 ms for 200 iterations; `velocity` 37%, `turning` 14%, the leapfrog 11%, `addVectors` 7.5%. In isolation,
  `Float64Array.from({ length }, fn)` costs 1.7 times a sized loop at 10 elements, 5.6 times at 100 and 14 times at 1000.
- Fix. The blas helpers: `daxpy(eps * c, v, x)` is `x + (eps c) v`, the same expression in the same order; a diagonal
  product helper beside `dscal` for the velocity; the U-turn dot products without the `rho` array.
- Gain. 2 to 3x on HMC and NUTS steps when the gradient is cheap; about 1.3x with a tensor target (autodiff dominates there).
- Risk. None if the expressions keep their order.
- The pattern is wider: the library has 506 `Float64Array.from({ length` and 3,667 `Array.from({ length` outside tests;
  most are setup, and only the per-step ones matter.

### 7. Linear-algebra kernels walk row-major storage by columns

- Measurement, prototypes with bit-identical output:
  - `triangularKernel` solves column by column, reading the right-hand side with a stride of k (`_kernels.ts:83`). Rows
    outermost: 100 right-hand sides 0.99 to 0.67 ms, 200 7.3 to 4.8 ms, 300 transposed 25.9 to 17.9 ms. A single right-hand
    side gets two times slower that way, so the column loop stays for k below about 4.
  - `qrKernel` applies each reflector column by column (`:250`, `:264`); as w = v^T A then A -= 2 v w^T by rows: 100 x 70
    1.79 to 1.52 ms, 200 x 140 13.2 to 10.4 ms, 300 x 210 45 to 32.5 ms.
  - `eighQlKernel` reads through the closures `at` and `set` (`:391`) and its QL rotations walk columns (`:499-503`); the
    rotations on a transposed copy: 100 5.6 to 3.9 ms, 200 40.6 to 30.5 ms, 300 141 to 95 ms (the tridiagonal reduction
    still walks columns and would gain the same way).
  - `svdTall` (one-sided Jacobi) on transposed copies: only 1.06 to 1.15x; see finding 11.
- Who pays. `inv` (76% of a 150 x 150 inverse is the triangular solve), kernel ridge (70%), the Gaussian-process marginal
  likelihood (54%, through `choSolve(L, eye(n))` at `gp/likelihood.ts:99`), GAM fitting (24% triangular, 15% eigh), the
  multivariate normal's density (15%), every `eigh`.
- Gain. 1.2 to 1.5x on those calls on this machine.
- Risk. None.

### 8. The split search builds an object and closures for every threshold

- Measurement. For every threshold `evaluate` builds a candidate object by spread (`criteria.ts:289`), even with
  `record: 0`; every threshold also makes two closures for the row lists (`:425-431`), which only the absolute-error
  impurity reads; each node and feature sorts its rows with a closure comparator (`:413`) and splits them into new
  `present` and `missing` arrays (`:341`). Gradient boosting 500 x 10, 20 stages of depth 3: 96 ms, `searchSplits` 53%
  self, the `consider` closure 13%, `evaluate` 8%.
- Fix. Build a candidate only when it is kept or best; pass the row ranges, not closures, where the impurity needs rows;
  sort the rows of each feature once per tree and keep that order by a stable partition at each split.
- Gain. About 2x on growing trees (gradient boosting, forests, AdaBoost, bagging, isolation forests).
- Risk. Bit-identical only if equal values keep the order they have today (row order); the presort must be stable.

### 9. Histogram boosting keeps one array per feature and per statistic

- Measurement. A histogram is three arrays of per-feature `Float64Array`s, re-allocated per node (`:142`), filled by
  `(hist.g[j])[b] += ...` for every row and feature (`:152-160`); child rows come from two `filter` passes (`:247-248`).
  1000 x 10, 20 iterations: 96 to 106 ms, about half in the fill.
- Fix. One flat array per statistic with per-feature offsets, reused across nodes, and rows as a partitioned `Int32Array`.
- Gain. 1.5 to 2x. Risk: none (the sums per bin keep their order).

### 10. `erf` by a series and a continued fraction

- Measurement. `erf` sums a series below 1.5 and runs a continued fraction above (`_kernels.ts:16-75`): about 140 ns a
  value, where a rational approximation costs 10 to 20. `ndtr` (the normal CDF) inherits it.
- Fix. Cephes' rational approximations for `erf` and `erfc` (scipy's own), keeping `expMinusSquare` for the tail.
- Gain. 5 to 10x on `erf`, `erfc` and `ndtr` over vectors (probit links, truncated normals, normal CDFs).
- Risk. Last bits change; the special-function tier (1e-10) holds.

### 11. The SVD of a tall matrix runs Jacobi on the whole matrix

- Measurement. `pca` 500 x 50: 17.5 ms, 78% in `svdTall` (the default `svd` method is Jacobi; Golub-Kahan measured no
  faster here). Each sweep costs about 5 m n^2 / 2 flops over the tall matrix.
- Fix. Factor A = Q R first and run Jacobi on R (n x n), then U = Q U_R: LAPACK's preconditioned Jacobi (`gejsv`).
- Gain. About 4x on tall matrices (from about 25 to 6 million flops at 500 x 50); none on square ones.
- Risk. Last bits change.

### 12. Kernel ridge inverts an SPD matrix by LU

- Measurement. `gramSystem` takes `inv(K + alpha I)` (`kernel-ridge.ts:114`) for the dual weights and the
  leave-one-out diagonal; n = 300: 67 ms, 87% in the LU solve against the identity.
- Fix. The Cholesky inverse (factor, invert the triangle, form L^-T L^-1): about a third of the work.
- Gain. About 2x on the fit. Risk: last bits change.

### 13. Brute-force neighbours sort every row with a comparator

- Measurement. The brute path (`neighbours.ts:140-170`) builds the distances through finding 3's broadcast, then sorts all
  n candidates of every query with a closure comparator: 500 queries against 1000 x 8 take 224 ms, against 23 ms through
  the KD tree. Brute force is what `auto` picks for metrics the trees do not support, for d above 15 and for fewer than four leaves'
  worth of rows.
- Fix. The pairwise kernel of finding 3, and a partial selection of the k nearest (a bounded heap), ties by index as now.
- Gain. About 10x on the brute path. Risk: none (the order of ties is kept by the index).

### 14. The spatial-tree query allocates at every node

- Measurement. At each internal node `recurse` builds an array of children, maps it to pairs and sorts it (`trees.ts:278`);
  the k best are kept by `splice` (`:312`). k-NN predict, 500 queries against 1000 x 8: 19.6 ms, 78% in the recursion;
  a KD tree of 2000 x 3 queried 500 times: 4 to 5 ms.
- Fix. Compare the two children directly, nearer first; a bounded heap for the k best.
- Gain. 1.5 to 2x. Risk: none.

### 15. Smaller copies

- k-means: each Lloyd step calls `kmeansCodebook` for one iteration (`cluster/kmeans.ts:182`), which copies the data with
  `toFlat` (`quantisation.ts:58`); with the `Array.from` and row conversions after it, about 10% of a k-means fit (2000 x 2,
  k = 5: 18 ms for about 300 Lloyd iterations, as many as scikit-learn's tolerance gives on that data).
- Generators build nested `number[][]` and `tensor()` flattens them: `flatten` is 21 to 31% of `moons`, `circles` and
  `pinwheel` (2 to 3 ms for 2000 points).
- `toJson` encodes typed arrays with `Array.from(v, encodeTagged)` (`base/json.ts:143`): a quarter of a checkpoint round
  trip of tensor states; `base` cannot use `toFlat`, so it wants a loop of its own.
- State arrays grown by spread (`[...s.history, x]`) appear 338 times outside tests. Each is quadratic in the number of
  steps, but in the cases measured (solver histories, merges, the forest's tree list) the step's own work dominates; a
  sweep that grows in place where the algorithm declares `snapshot` is a later, low-priority batch.

## Batches

Each batch touches files no other batch touches. None touches the files of the other agents named at the top
(`message-passing/engine`, `tune/bayesian-loop.ts`, `numerics/linalg/cholesky.ts`, `random/philox.ts`,
`nn/training/fit.ts`, `learn/semi-supervised.ts`).

| Batch                   | Findings  | Files                                                                                                                                   | Expected gain                                                                          | Owner decision needed                   |
| ----------------------- | --------- | --------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | --------------------------------------- |
| A. Tape overhead        | 1, 2      | `trace/session.ts`, `trace/algorithm.ts`, `learn/bases/iterative.ts`, `learn/bases/trainer.ts`, `learn/bases/sweep.ts`                  | tree and forest fits 2x and tens of MB, logs-off EP 30 to 50%                          | whether a fitted tape keeps checkpoints |
| B. Pairwise distances   | 3, 13, 14 | `numerics/geometry/distances.ts`, `distances/evaluate.ts`, `distances/distances.ts`, `learn/neighbours.ts`, `numerics/spatial/trees.ts` | distances 6 to 14x and O(m n) memory, density clustering 2 to 3x, brute neighbours 10x | none                                    |
| C. Dense linear algebra | 7, 11, 12 | `numerics/linalg/_kernels.ts`, `kernel-methods/kernel-ridge.ts`                                                                         | 1.2 to 1.5x on solves and `eigh`, PCA 4x, kernel ridge 2x                              | last bits for 11 and 12                 |
| D. Trees and boosting   | 4, 8, 9   | `trees/criteria.ts`, `trees/grow.ts`, `trees/decision-tree.ts`, `exposition/trees.ts`, `ensembles/histogram-boosting.ts`                | tree fits 2 to 3x, boosting 1.5 to 2x                                                  | the default `record`                    |
| E. Batched Jacobians    | 5         | `autodiff/transforms.ts`                                                                                                                | Hessians 3 to 10x                                                                      | none                                    |
| F. Sampler vectors      | 6         | `sampling/hamiltonian/integrators.ts`, `sampling/hamiltonian/nuts.ts`                                                                   | 2 to 3x with cheap gradients                                                           | none                                    |
| G. Error function       | 10        | `numerics/special/_kernels.ts`                                                                                                          | `erf` and `ndtr` 5 to 10x                                                              | last bits                               |
| H. Small copies         | 15        | `numerics/spatial/quantisation.ts`, `cluster/kmeans.ts`, `base/json.ts`, the dataset generators                                         | 10 to 30% of those calls                                                               | none                                    |

Order by value: A, B, D, E, F, C, G, H. Batch A sits next to two agents at work: the EP agent's `observe` and verdict
(`message-passing/engine/run.ts`) and the agent on the L-BFGS phase of `fit`, whose `mlpClassifier` runs on the trainer
base; batch A changes neither file, but its merge should follow theirs or be rebased on them.

## Changed in this audit

Two changes of one line each, with bit-identical outputs (commit 5f45479f0); the distance and serialisation tests pass.

| Change                                                                                                                                                               | Before                                                                                                           | After                               |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------- |
| `zeroMask` (`numerics/geometry/distances.ts:74`) maps a plain array before building its `Uint8Array` (`Uint8Array.from` with a callback cost about 60 ns an element) | `distanceMatrix` 500 x 3: 25.5 to 28.4 ms; DBSCAN on 500 points: 69 to 73 ms; `cdist` 500 x 500 x 8: 35 to 39 ms | 14.5 to 14.8 ms; 48 to 52 ms; 23 ms |
| `tensorToJson` (`tensor/format.ts:87`) reads the storage with `toFlat` and maps it (`Array.from` over a typed array walks its iterator)                              | checkpoint round trip of an MLP's parameters and Adam state: 0.69 to 0.70 ms                                     | 0.56 to 0.59 ms                     |

## Looked at and found fine

- The algorithm driver: an empty step costs 0.13 µs with no tracer (half of it the step's key), 0.27 µs with a recorder and
  an observation, 0.2 µs with a `ctx.log`. A k-means session with `stateAt` from a checkpoint: 3.4 ms.
- Tensor reductions along an axis of 300 x 300 (sum, max, mean, logsumexp): 1 ms together, the exponentials of logsumexp
  most of it; `take`, `slice` and `argsort`: 0.26 ms.
- Autodiff: the gradient of a small MLP (8-32-32-1, 64 rows) 0.5 ms, mostly matmul; `vmap(grad)` over 256 rows 0.1 ms; a
  gradient of a four-operation scalar function 3 µs.
- Cholesky (1 ms at 150) and the LU solve (1.6 ms at 150): row-oriented already.
- Optimisers: L-BFGS and BFGS on a 20-d Rosenbrock 3 to 3.5 ms (the objective's tensor operations are most of it); logistic
  regression 1000 x 10 through `linearModel` 4.5 ms; Adam training of an MLP, matmul-bound.
- Distributions: normal `logProb` and `sample` on 50 x 100 0.5 ms; multivariate normal 500 x 20 1.2 ms. The samplers of
  gamma, beta, Dirichlet, Poisson and Student-t spend 48 to 57% in `philox4x32` (the Philox agent's work; to re-measure after
  it lands), the rest in the variate kernels.
- Special functions: `lgamma`, `digamma` and `gammainc` 35 to 175 ns a value; `betainc` about 1 µs a value is the
  continued fraction itself (a direct three-argument loop measured the same as the general evaluator).
- SVC with an RBF kernel (300 rows) 13 ms: the kernel matrix is computed directly; GAM with two smooths (500 rows) 17 to
  20 ms, mostly the REML search; the Gaussian process (200 rows) 0.5 s, its cost the marginal likelihood's inverse (finding
  7 helps it).
- FFT of 4096 points 0.12 ms; KD tree build; `blobs`, `makeRegression`, `friedman1` and `swissRoll` under 1 ms.
- A deep tree with `record: 0` and `explain: false` scales close to linearly (1000, 2000, 4000 rows: 13, 25, 58 ms): the
  node list copied at every step (`trees/grow.ts:278-279`) does not show at these sizes.
