# Optimisers and learners: efficiency review

Read-only review for speed of `packages/engine/src/lib/optim`, `learn`, `linear`, `trees`, `ensembles`, `kernel-methods`, `svm`,
`cluster`, `gp` and `gam` (about 125,000 lines), at commit c6b45c572 of `main`. It builds on `docs/perf/core-efficiency-audit.md`,
the three `core-*-efficiency.md` reviews and `optim-losses.md`, and leaves out what they hold. Paths are relative to
`packages/engine/src/lib/`. No source file was changed.

## How it was measured

Node 24.22.1 on macOS, the engine source run directly (`node --experimental-transform-types`). About 150 workloads were run
in one process each, with warm-up, then repeated for 0.3 to 1.5 s, at sizes a caller would use (1000 to 5000 rows, 10 to 50
features, 100 to 500 points for the cubic methods). **The machine was shared with other agents (load average 14 to 19), so
wall-clock times scatter by a factor of 2 to 4 between runs**; every figure below is the minimum of the repeats or the CPU
time of the minimum run, and every before-and-after pair was run back to back. Profiles are `node --cpu-prof` (250 us
interval), one workload per process, with the start-up of the process (about 1.5 s of module loading) not counted in the
shares quoted. Where a fix was prototyped, the prototype is a patched copy of the source outside the repository, never a
change to it; the five prototypes are listed at the end of section 2 so that the fixing agent can repeat them. The scripts
and the copy are in the scratchpad (`/private/tmp/claude-501/s/270216840478/scratchpad/optimlearn/`: `s-*.mts` surveys, `p-*.mts`
profiles and probes, `eng/` the patched copy), which a reboot clears.

## 1. Summary

**State of the area.** Where the earlier audit's batches landed (the tape, the tree split search, distances, interpolation, the Gram form of
the group lasso) the common fits are fast: ordinary least squares, ridge, lasso and elastic net on 1000 x 10 take 0.3 to 0.9 ms and a
100-point lasso path 1.6 ms; a 5-fold cross-validation of a ridge fit 3.2 ms; k-means 0.7 ms; a decision-tree classifier
20 ms, gradient boosting of 100 stages 260 ms (1000 x 10); a linear program of 60 x 120 12 ms; L-BFGS on a logistic loss
carries about one `valueAndGrad` per evaluation and nothing else. Asking for an explanation costs at most 1.3 times a lean
fit (table in section 4), with one exception, the regression tree (1.6 times at 1000 rows, 3.8 times at 5000 rows). The area is not healthy at its edges: a handful of paths are
quadratic or cubic in a way the algorithm does not need, and they turn a 100-ms fit into seconds (or minutes) at sizes that
are still small.

**What matters most**, in the order of the ranking below:
1. **Quadratic work hidden inside a fit** (OL-1 to OL-5, OL-10, OL-14). Bagging encodes the labels once per row (the bagging classifier
   of 10 trees on 5000 rows: 6.1 s to 0.72 s CPU when hoisted); OPTICS and HDBSCAN sort a whole row of the distance matrix to
   find one k-th value (OPTICS of 1000 points 819 to 54 ms); AdaBoost builds a new split index at every stage and its regressor
   predicts every earlier member at every stage (2.5 times and 3.7 times); the standalone decision tree logs, records and
   prunes in time quadratic in its node count (a regression tree on 5000 x 10, 9,999 nodes: 3.2 s, of which the tree is 0.13 s);
   agglomerative clustering copies the whole distance matrix at every merge (3.3 times at 500 points, cubic memory traffic).
2. **Fits that go cubic where they need not** (OL-5, OL-9, OL-12, OL-13). The relevance vector machine forms its posterior twice per step
   and the Gram product from scratch (n = 300: 19.6 s; the second posterior alone is half); quantile regression solves a
   dense linear program with 2n + d columns (n = 300: 11.8 s, n = 1000 did not finish in a minute; the kernel version is the
   same program with n features); kernel ridge inverts `K + alpha I` by LU (n = 1500: 8.2 s), where a Cholesky route needs a third of the flops; non-negative
   least squares solves each active-set step by an SVD (57% of its time).
3. **The SVM family** (OL-8): each SMO pair update costs 11 us and the estimator's step adds 93 us of bookkeeping to it
   (state fields `live` and `margins`, copied into plain arrays at every step), the n x n matrix is copied at least four times at
   setup (memory after the fit 11 times n^2 for SVC, 20 times for SVR) and `Float64Array.from(toFlat(t))` is 14 times slower than a copy of the storage.
4. **Gaussian-process predict refactorises** (OL-6): `predict` rebuilds the n x n Gram matrix, its Cholesky factor, a triangular
   solve and the variance on every call (n = 300: 29 ms for a mean that is one matrix-vector product),
   and the marginal likelihood's gradient spends 67% of an evaluation in `choSolve(L, eye(n))` (the inverse; `choInverse` is on its way
   from the factors agent).
5. **Mechanisms that are 3 to 20 times off a plain implementation** (OL-7, OL-11, OL-16): L-BFGS-B's step costs 5 to 8 times L-BFGS's
   (the compact matrix is inverted by k separate LU factorisations: one change, 3 times at n = 20, identical result); spectral
   clustering takes all n eigenvectors for k (19 times at n = 300, `eigsh` exists); Adam, RMSprop and momentum are chains of
   11 or more allocating tensor operations (31 ms per step per million parameters).

**What is already good.** The vector minimisers and the line searches (one `valueAndGrad` per evaluation), `linprog` and
`quadprog` at the sizes tried, OMP, the elastic-net path (Gram form), `crossValidate`, `gridSearchCV`, `pipeline`, the scalers and
encoders, k-means and its variants, DBSCAN and k-medoids after the distance work, histogram boosting, the forests'
growing and prediction, the sparse and variational GPs, the SMO core (11 us a step), and the cost of explanation everywhere
except the trees. Section 4 lists what was measured and left alone.

## 2. Findings, ranked

Ranked by the gain on a realistic call times the ease of the fix. "Risk" says whether a result could change, even in the last
bit. "Effort" is small (under a day), medium (a few days) or large. Gains are measured unless marked "estimate".

### OL-1. Bagging encodes the labels once per row

- Where: `ensembles/bagging.ts:190` (`Array.from(y, (code) => classesOf(data)[code] ?? code)`; `classesOf` is `encodeLabels`: a `Set`, a sort, a `Map`
  and a closure per call, `learn/validation.ts:270`).
- Evidence: 4,014 `encodeLabels` calls for a 5-tree bagging classifier on 2000 rows (one per row, twice). Profile of a bagging fit
  on 2000 rows: `encodeLabels` 33% self, its closure 9.6%, `targetVector` 7%. The random forest on the same data makes 3 calls.
- Who pays: every `baggingClassifier` fit; the cost is quadratic in the number of rows and independent of the base learner.
- Fix: `const classes = classesOf(data)` before the `Array.from`.
- Gain, measured with the hoist in a patched copy: bagging classifier of 10 trees, 1000 rows 363 to 106 ms CPU, 5000 rows 6106 to 722 ms CPU (8.5 times).
- Risk: none. Effort: small.

### OL-2. OPTICS and HDBSCAN sort a whole distance row to find a k-th value

- Where: `cluster/_support.ts:28` (`kthInRow`: `Array.from({ length: n }, closure).sort((a, b) => a - b)` for every row); callers
  `cluster/density.ts:233` (OPTICS core distances), `:926` and `:1207` (HDBSCAN).
- Evidence: OPTICS profile at n = 1000: `kthInRow` 29.4% self plus its closure 6.4%. Replacing it with a sorted insertion buffer of
  the k smallest (k is `minSamples`, 5 here): OPTICS 500 points 175 to 13 ms CPU, 1000 points 819 to 54 ms (15 times); HDBSCAN 500 points 209 to 92 ms.
- Who pays: OPTICS, HDBSCAN and the other readers of core distances (grep `kthInRow`; `learn/representation.ts:147` and
  `learn/preprocessing/resampling.ts:631` sort a row the same way).
- Fix: a k-selection (insertion buffer for small k, `nearestColumns` from `numerics/spatial` or a bounded heap for large k). Ties give the same value.
- Risk: none (the k-th smallest value is the same number). Effort: small.

### OL-3. AdaBoost: the split index is rebuilt at every stage, and the regressor predicts every earlier member at every stage

- Where: (a) `trees/criteria.ts:289` keys the shared feature orders by the `MatrixView` object, `learn/validation.ts:86` makes a new view
  for every `fit`, so AdaBoost's stage fits (`ensembles/adaboost.ts:361` onward, each a `fit` on the same tensor with new weights) never
  share it; gradient boosting builds one view and does. (b) `ensembles/adaboost.ts:448`: `members.map((m) => outputsOf(m))` revives and
  predicts all members on all rows at each stage.
- Evidence: (a) AdaBoost classifier, 30 stumps: profile 35% in `sortByValue` (a comparator sort of every feature at every stage) plus
  9.7% in its closure. Keying the cache by the matrix's `Float64Array` (the hash check stays): 1000 rows 87 to 35 ms, 5000 rows 560 to 298 ms CPU.
  (b) AdaBoost regressor, 20, 40 and 80 stages on 1000 rows: 140, 392 and 1254 ms, a fit of 4.2 ms a stage plus 0.28 ms a stage squared; at 80 stages 73% of the fit is the repeated predictions.
- Who pays: `adaBoostClassifier` and `adaBoostRegressor`; (a) also any caller that fits several estimators on one matrix by repeated `fit` (bagging members have their own bootstrap matrix and do not gain).
- Fix: (a) key `BY_MATRIX` by `x.data`; (b) keep each member's training-row outputs in the state (the classifier already keeps the running decision) and update the weighted median incrementally or from the cached outputs.
- Risk: none for (a); (b) bit-identical if the median is taken over the same numbers. Effort: small.

### OL-4. The standalone decision tree logs, records and prunes in time quadratic in its node count

- Where: `trees/grow.ts:254` (`trainingScore`: every leaf's rows, every step), `:292` (`[...s.nodes]`, `nodes.filter` for `tree/leaves`, `maxOf` for
  `tree/depth`, a sum over all nodes for `tree/impurity`, `:355`, all per step), `trees/decision-tree.ts:231` (the default `logs` subscribe `tree/leaves`, `tree/impurity` and `eval/r2`
  or `eval/accuracy`), `:228` (`costComplexityPath(grown)` in every default fit) with `trees/prune.ts:88` (`weakest` scans every candidate at every pruning step).
- Evidence: decision-tree regressor, 5000 x 10, fully grown (9,999 nodes): default fit 3181 ms; `explain: false` 846 ms; `explain: false` with `record: 0` 134 ms. Profile of the
  default fit: `trainingScore` 35%, the grower's step 18%, the pruning path 10% (alone: 72 ms at 3,999 nodes, 547 ms at 9,999). The classifier has far fewer nodes: 149 against 129 ms.
  At 1000 rows the default fit is 1.6 times the lean one (179 against 111 ms CPU); the extra cost grows with the square of the node count.
- Who pays: `decisionTreeRegressor` (and any caller fitting a deep tree with the default `fit`), `pruneTree` and `costComplexityPath` on large trees. The ensembles pass `record: 0` and `explain: false` and are not affected.
- Fix: keep the running sums the score and the logs need in the state and update them at the split (leaf count, depth maximum, impurity sum, the sum of squared errors of the two new leaves, which needs the children's SSE and not a rescan); cap or window the candidates recorded; take the weakest link from a heap (as scikit-learn); compute the cost-complexity path when an exposition record asks for it, not at fit.
- Gain: 3.2 s to about 0.2 s for the regressor at 5000 x 10 (estimate from the 134 ms lean fit plus the cost of the candidates), nothing for ensembles.
- Risk: the logged `eval/r2` and `tree/impurity` come from running sums, so their last bits can move; the record's content (which candidates, the path) is unchanged if the same defaults are kept. Effort: medium. Owner decision D1.

### OL-5. The relevance vector machine forms its posterior twice per step, from scratch, at n^3

- Where: `gp/relevance-vector.ts:335` (`posterior` at the start of the step) and `:364` (`evidence(next)`, which calls `posterior` again, every step, for a state field nobody
  may read); `:138` (`posterior`: `P` built by a closure per element, `transpose(Pm) x Pm` for the kept columns at n k^2, `choSolve(L, eye(k))` for the inverse, all rebuilt).
- Evidence: n = 100: 255 to 275 ms, n = 200: 4.5 s, n = 300: 19.6 s (cubic per step, 300 steps, and pruning is mild: 193 of 200 columns stay). Profile (n = 150): triangular solves 26.7%, `posterior` 14.8%, the product 7.7%.
  Computing the evidence only when asked (patched copy): n = 100 271 to 137 ms, n = 200 4.5 to 2.2 s, the same 93 and 193 relevance vectors.
- Who pays: `relevanceVectorMachine` users beyond 100 points.
- Fix: (1) evidence in `observe` (or from the factorisation the step already holds); (2) form `Phi' Phi` once (n x n) and take its kept rows and columns, O(k^2) a step; (3) `choInverse` when it lands (OL-12); (4) the incremental updates of Tipping's fast algorithm are the large change.
- Gain: 2 times measured for (1); (2) and (3) together should give about 4 to 5 times (estimate). Risk: none for (1); (2) and (3) move the last bits. Effort: small for (1), medium for the rest.

### OL-6. Gaussian-process predict refactorises on every call

- Where: `gp/regression.ts:158` (`conditional`: the noise matrix by a closure per element, `kernel.k(p.xs)`, `choleskyJitter`, `choSolve`, `kernel.k(xs, p.xs)`, `solveTriangular` for the variance) called by `predict` (`:204`), `predictWithStd`, `predictDistribution`. The classifier already caches its factor (`gp/classification.ts:241`) and is not affected (its predict, 18 ms at n = 300, is the variance solve the logistic integral needs).
- Evidence: `gpRegression` predict of 300 points against 300: 28.9 ms (1.5 ms at n = 100); the mean alone is `Ks a`, 90,000 kernel values and a matrix-vector product (about 0.3 ms). The variance is computed and thrown away when only the mean is asked.
- Who pays: every consumer of a fitted `gpRegression`: cross-validation of GPs, plots, `score` and the predictive distributions (the `tune` surrogate has its own posterior and is not affected).
- Fix: in `verbsOf` compute `L` (with its jitter) and `a = K^-1 y` once, lazily, and keep them in the closure; `predict` is `Ks a`; the variance needs `solveTriangular(L, Ks')` only when asked.
- Gain: about 30 times per predict at n = 300 (estimate from the stages), no change to fit. Risk: none (same operations, once). Effort: small.
- Also (needs `choInverse`, section 5): the marginal likelihood at n = 200 takes 14.4 ms, of which `choSolve(L, eye(n))` (`gp/likelihood.ts:99`) is 9.7 (67%), the Cholesky 1.7, `gramGradient` 1.8; a Cholesky inverse is about half the flops of two multi-right-hand-side solves.

### OL-7. L-BFGS-B: the compact matrix is inverted by k separate factorisations

- Where: `optim/minimize/lbfgsb.ts:112` (`compact`: `dgesv(K, e, k)` once per unit vector, `:140`, so k LU factorisations of the same 2m x 2m matrix, k up to 20); `:257` (`subspaceMin`: the `A = W_free' W_free` product by a triple loop with `?? 0` at O(n k^2) per step, `:280`), `:529` (`[...st.s, s].slice(-memory)`), and `W` rebuilt at n x 2m every step.
- Evidence: per step, L-BFGS-B against L-BFGS on Rosenbrock: n = 20 0.42 against 0.055 ms (8 times), n = 200 0.49 against 0.066, n = 1000 1.65 against 0.34 ms; profile at n = 20: `luKernel` 20.7%, `subspaceMin` 6.4%, `compact` 2.4%. One factorisation with k right-hand sides (`dgesv(K, I, k, k)`, patched copy): 60 steps at n = 20 16 to 5.4 ms (CPU 24 to 7.2), at n = 200 31 to 23.5 ms CPU, **the same final objective to the last digit** (4.157408340653261).
- Who pays: the Gaussian-process hyperparameter search (`gp/_search.ts`, default solver of `boundedSolvers`), `tune/bayesian.ts` and `surrogate.ts`, the augmented-Lagrangian inner solver (`optim/minimize/penalty.ts:61`), the global methods' local polish (`_local.ts`), trajectory optimisation, `online-experts.ts`.
- Fix: the one-line change above; then `W` appended and shifted instead of rebuilt, and `A` accumulated with `daxpy`/the blas helper (OL-17).
- Gain: 3 times at n = 20, 1.3 times at n = 200 for the first change; the rest is about 2 times at n = 1000 (estimate). Risk: none observed for the first change. Effort: small.

### OL-8. The SVM family: bookkeeping per step, copies of the Gram matrix, and a 4n x n regression matrix

- Where: `svm/classifier.ts:574-575` (every step: `toLive(dual.expansion(smo))` makes a `Float64Array` map and then `Array.from`; `Array.from(dual.margins(smo))` makes a closure-built `Float64Array` and then `Array.from`), `svm/_dual.ts:25,111,155`, the same in `regressor.ts`, `one-class.ts`, `_squared.ts`; `observe` (dual, gap, support count at every step under the default logs);
  setup: `optim/_smo-problems.ts:11` (`matrixOf`: a closure call per element, 5.2 ms against 1.4 for a plain loop at n = 1000), `optim/_programming.ts:48` (`Float64Array.from(toFlat(t))`: 3.6 ms against 0.25 ms for a copy of the storage per million doubles, and a `findIndex` with a closure for the finite check, 7 ms), `svm/_dual.ts:33` (`submatrix`), `optim/smo.ts:255,269` (alpha and grad copied per step); `_smo-problems.ts:23` (`regressionGram`: the 2n x 2n matrix `[K -K; -K K]` stored in full).
- Evidence: SVC with an RBF kernel on 1000 x 8: `svc.fit` 235 ms against 61.5 ms for `svcDual` run to the end on the same Gram matrix (937 steps in both). Per step at n = 1000: the SMO update 11 us, `expansion` plus `toLive` 40 us, `margins` 53 us, the logged dual 7 us and gap 5 us. Profile: `margins`, `toLive`, the estimator's step, `expansion` and `gap` together about 30% of the fit, the SMO step and selection 13%; in `svcDual` alone 34% is the setup copies. SVR on 1000 x 8: 734 ms. Resident memory after the fit above the 285 MB of the loaded modules, n = 1500 (n^2 doubles = 17 MB): SVC +185 MB (11 times), SVR +345 MB (20 times), kernel ridge +181 MB (11 times); at n = 5000 (200 MB a matrix) that is about 2 GB for SVC and 4 GB for SVR.
- Who pays: `svc`, `nuSvc`, `svr`, `nuSvr`, `oneClassSvm`, `svdd`, the Platt cross-validation inside `probability: true` (5 more fits, 573 against 258 ms), and the run-to-the-end `smo`, `svcDual`, `svrDual` of `optim`.
- Fix: drop `live` and `margins` from the state and derive them in the `model/support-vectors` path and `paramsOf` from `smo` when asked (`solved` keeps the finished pairs); `flatOf`/the storage instead of `toFlat` + `from`, a loop instead of a closure in `matrixOf`, one finite scan; build `Q` in place from `K` once; let the SVR dual read `K` with an index modulo n and a sign (libsvm's way) instead of a 4n^2 matrix; `submatrix` only when the pair does not hold every row.
- Gain: 1.9 times on `svc.fit` at n = 1000 from the bookkeeping alone (bound: 235 to about 120 ms; the setup copies are another 10 to 15%), memory from 11 to about 4 times n^2 for SVC and from 20 to about 4 for SVR (estimate). Risk: none to results; the state shape changes (the `live` and `margins` fields leave the serialised state; nothing outside `svm/` reads them: checked in `packages/render` and `apps`). Effort: medium. Owner decision D2.

### OL-9. Quantile regression is a dense linear program with 2n + d columns

- Where: `linear/robust.ts:591-620` (`quantileRegression`: variables beta+, beta-, b+, b-, u, v with `X beta + b + u - v = y`: an n x (2n + 2d + 2) dense matrix to `linprog`), and `kernel-methods/kernel-quantile.ts:309`, which calls it with the Gram matrix as the design (d = n).
- Evidence (d = 5): n = 50 22 ms, 100 274 ms, 200 2.7 s, 300 11.8 s, about n^3.7; n = 1000 with d = 20 had not finished after 60 s (a tableau of 1000 x 2042 doubles and thousands of pivots); `kernelQuantileRegression` at n = 300 also exceeded 60 s. scikit-learn's `QuantileRegressor` with HiGHS solves problems of this size in milliseconds (from memory; Python was not run).
- Who pays: `quantileRegression`, `quantileRegressor`, `kernelQuantileRegression`, and anything built on them.
- Fix: solve the dual (Koenker and Bassett): `max y'a` subject to `X'a = (1 - tau) X'1` and `0 <= a <= 1`, with d + 1 equalities and n bounded variables; the coefficients are the multipliers of the equalities. The interior-point route of `optim/lp-interior-point.ts` forms a (d + 1) x (d + 1) normal matrix and handles the bounds directly; the simplex would need bounded variables. The L1 penalty (`alpha`) makes the primal form necessary again for `alpha > 0` (split coefficients, still n rows but half the columns without `u, v`), or a proximal method.
- Gain: minutes to milliseconds at n = 1000 (estimate: 15 iterations of an O(n d^2) step). Risk: a non-unique optimum can land on a different vertex; `status` semantics. Effort: medium. Owner decision D4.

### OL-10. Agglomerative clustering copies the n x n distance matrix at every merge

- Where: `cluster/hierarchical.ts:155` (`dist = s.dist.slice()`, `ids`, `sizes` and `labels` copied, `:175` `[...s.merges, ...]`, once per step, n - 1 steps) and the pair search above it (a scan of the upper triangle per step).
- Evidence: 500 points: 196 ms (profile: 51% in the step); a loop with the same scan and the same copy 192 ms, with the scan alone 58 ms; at 1000 points 1623 against 568 ms. The copies move 2 MB (500) or 8 MB (1000) per merge: cubic memory traffic.
- Who pays: `agglomerativeClustering` and `linkageMatrix` (nothing else in `lib/` calls `agglomerativeAlgorithm`).
- Fix: two steps. (a) Keep the matrix as mutable working storage of the algorithm and give the immutable state a view built from the merges (the `dist` field serialises today); 3.3 times. (b) The nearest-neighbour chain (scipy's algorithm for single, complete, average, weighted and Ward) or a heap of row minima: O(n^2) instead of O(n^3), the generic loop kept for centroid and median.
- Gain: 3.3 times for (a), about 30 times at 1000 points for (b) (estimate: the scan is 568 ms there). Risk: ties between equal distances may merge in a different order than the present scan (the dendrogram is the same up to ties); (a) none. Effort: small for (a), medium for (b). Owner decision D7.

### OL-11. Spectral clustering and the spectral relaxation take every eigenvector for k of them

- Where: `cluster/spectral.ts:87` calls `spectralEmbedding` (`graph/spectral.ts:559`: `eigh(l).eigenvectors` of the dense normalised Laplacian, `k` columns sliced; that function is differentiable through `eigh` on purpose), and `cluster/kmeans-variants.ts:548` (`spectralRelaxation`: `eigh` of the whole Gram matrix, `k` columns used). The library already has the other routes: `spectralEmbeddingAlgorithm` (`graph/spectral.ts:593`, subspace iteration) and `eigsh` (`numerics/sparse`).
- Evidence: `spectralClustering` on 500 x 4: 1.75 s, of which `eighQlKernel` is 64% of the profile; dense `eigh` of a 300 x 300 symmetric matrix with five dominant eigenvalues takes 75 ms, `eigsh(S, 5, { which: 'LA' })` (Lanczos, in `numerics/sparse`) 3.9 ms (19 times; a probe on a synthetic matrix, not on a Laplacian). The largest eigenvalues of a normalised affinity are the easy end of the spectrum for Lanczos.
- Who pays: `spectralClustering` and `kernelKMeans` with the spectral start; `manifold/spectral.ts:139`, `manifold/lle.ts:101` and `manifold/mds.ts:41` take every eigenvector of an n x n matrix the same way (out of this review's folders, not measured).
- Fix: in the concrete (non-traced) call of `cluster/spectral.ts` use `eigsh` on the operator `2I - L` (whose largest eigenvalues are the Laplacian's smallest, all in [0, 2]; `which: 'SA'` on a clustered spectrum failed to converge in the probe, 'LA' did not), or `spectralEmbeddingAlgorithm`; keep the dense differentiable `spectralEmbedding` for traced callers and for small n. The eigenvalue work in `numerics/linalg` is being changed by the spectral agent; this is a consumer change and does not touch it.
- Gain: 10 to 20 times on the eigen step at n = 300 to 500. Risk: eigenvectors agree up to sign and rotation inside a degenerate eigenspace, so labels can differ on pinned cases. Effort: small. Owner decision D6.

### OL-12. Kernel ridge (and the GP likelihood) invert with the general routine

- Where: `kernel-methods/kernel-ridge.ts:106-114` (`gramSystem`: `inv(K + alpha I)` by LU, whose full result is multiplied by `y` for the dual weights; the state keeps the inverse's diagonal, `params` hold `effectiveDf`, `looPress` and `residualStd` derived from it); `gp/likelihood.ts:99` (`choSolve(L, eye(n))`); `gp/relevance-vector.ts:156` (OL-5).
- Evidence: kernel ridge fit, RBF, 5 features: n = 300 52 ms, n = 1000 1.72 s, n = 1500 8.2 s (+181 MB after the fit, 11 times n^2); prediction 2.3 and 26 ms. The audit's finding 12 already asks for the Cholesky inverse.
- Fix: once `choInverse` (numerics NE-6, the factors agent) is merged: factor `K + alpha I` by Cholesky, get the dual weights from two triangular solves with `y` (O(n^2) and no product with an inverse), and the diagonal of the inverse from the squared column norms of `L^-1` (n^3/3 for the triangle inverse, no full product); the GP likelihood and the RVM call `choInverse`. If `effectiveDf`, `looPress` and `residualStd` became lazy verbs (they are derived from the dual weights and that diagonal; `KernelRidgeVerbs` already has `hatDiagonal`, `looPredictions` and `looPress`), a fit that asks for none of them would need the factorisation and the solves only (n^3/3); that is a change of `params` (owner decision D5).
- Gain: about 3 times on a kernel ridge fit (flops: 2 n^3/3 against the LU inverse's 2 n^3; estimate), about 6 times with the lazy fields; 1.5 to 2 times on the GP likelihood. Risk: last bits (already decided, D-2026-11-28); D5 changes `params`. Effort: small once `choInverse` exists.

### OL-13. Non-negative and bounded least squares solve each active-set step by an SVD

- Where: `optim/minimize/least-squares-linear.ts:27` (`subsolve` calls `lstsqSvd` of the m x |P| passive submatrix at every iteration).
- Evidence: `nnls` on 500 x 50: 53 ms for 28 iterations; `svdTall` is 57% of the profile (`orthogonaliseKept` another 4%). scipy's `nnls` on the same is of the order of a millisecond (from memory; Python was not run).
- Who pays: `nnls`, `lsqLinear` (BVLS), non-negative decompositions and mixtures that use them.
- Fix: the Lawson-Hanson implementation's own device: a QR factorisation of the passive columns updated when a column enters or leaves (Givens), or the Cholesky factor of `G_PP` for `G = A'A` formed once. The QR update keeps the conditioning of the SVD route.
- Gain: 10 to 25 times at 500 x 50 (estimate). Risk: last bits; the active set can differ for degenerate problems. Effort: medium.

### OL-14. Mini-batch k-means assigns every point at every step

- Where: `cluster/kmeans.ts:263` (`nearestCentres(data, centres)` over all n rows for `labels` and `inertia` in each step; the batch itself is built as `Array.from(...)` row arrays and the centres copied as `number[][]`).
- Evidence: `miniBatchKMeans` on 500 x 4: 27 ms; `kMeans` on the same data 0.69 ms. Profile (n = 1000): the step and its closure 33%, `pairwiseRows` 5%, `subsample` 4.4%.
- Who pays: `miniBatchKMeans` (its purpose is large n; it costs O(n k d) a step where the batch costs O(b k d)).
- Fix: compute `labels` and `inertia` in `observe` and at the end (the state keeps the centres and counts), and keep the batch as a typed gather.
- Gain: about n/b per step; 10 to 40 times at n = 5000, b = 100 (estimate). Risk: none if the same final assignment is made. Effort: small.

### OL-15. GAM: the Gram matrix is formed several times per evaluation, the penalty determinant by eigendecomposition, and the outer iteration refits at tight tolerance

- Where: `gam/outer.ts:148` (`innerFit`: a `gram` per PIRLS iteration, at least two per evaluation), `:258` and `:400` (more at the converged fit), `gam/penalised.ts:138` (`gram`), `:434-448` (`penaltyLogDet`: `dsyev` of every term's penalty at every evaluation, though a term with one penalty has `log |lambda S|_+ = rank log lambda + const`; `outer.ts:205` `logDetDerivative` the same with eigenvectors), `penalised.ts:244` (`finish`: the diagonal of the influence matrix by p single-right-hand-side `dpotrs` calls), `outer.ts:435` (`outerHessian`: 2m extra evaluations, each a warm-started PIRLS to tolerance 1e-12).
- Evidence: Gaussian fit with two smooths (n = 500, p = 19): 305 penalised solves, 59 ms; per evaluation the Gram product is 133 us of about 200, `solvePenalised` 42 us, `penaltyLogDet` 24 us, p `dpotrs` calls 24 us against 18 us for one multi-right-hand-side solve. With a tensor term (p about 40): 973 solves, 382 ms; profile: triangular solves 31%, `eigh` 13%. Binomial `gamClassifier`, two smooths, n = 500: 14,410 penalised solves and 1.3 to 1.6 s, where n = 2000 takes 121 ms: the outer iteration is not converging quickly on that sample.
- Who pays: `gam` and `gamClassifier`; the extended families and GAMLSS call `penaltyLogDet` at every evaluation too (`gam/extended.ts:664,707`, `gam/gamlss.ts:143,272`), and the backfitting and performance-iteration paths use `gram` and `solvePenalised` (`backfitting.ts:107`, `pirls.ts:244,432`).
- Fix: for a Gaussian-identity model with fixed prior weights the Gram is the same at every `lambda`: form it once per problem (estimate 2 times at n = 500, 4 to 5 times at n = 2000); closed-form pseudo-determinant for single-penalty terms; a `dpotrs` with several right-hand sides (the API lacks `nrhs`, `dgesv` has it; core item, section 5); for the binomial case investigate the outer iteration (a looser inner tolerance for the finite-difference Hessian, or the analytic Hessian of Wood 2011) before changing anything.
- Gain: 2 times on Gaussian fits for the first two changes (estimate from the stage costs); the binomial case could be 10 times. Risk: none for the Gram cache; results can move in the last bits for the others, and a different outer path for the last. Effort: small for the cache, medium to large for the outer iteration.

### OL-16. Optimiser steps are chains of allocating tensor operations

- Where: `optim/transform.ts:268` (`scaleByAdam`: 11 elementwise operations and as many intermediate tensors per leaf), `:230` (`traceMomentum`), `optim/adaptive.ts`, `first-order.ts` (RMSprop, Adagrad, Adadelta), `applyUpdates`.
- Evidence (one step with the gradients given, including `applyUpdates`): 4 tensors of 2.5k parameters: SGD 0.013 ms, Adam 0.073; 6 tensors of 200k: SGD 0.44, momentum 0.81, Adam 5.5, RMSprop 4.3; 1 tensor of 1M: SGD 2.7, momentum 5.9, Adam 31.6, AdamW 35.3, RMSprop 22.9 ms. A fused loop reads `g, m, v` and writes `m, v, update` once: about 4 ns a parameter, 8 times less at 1M.
- Who pays: every training run on the optimiser table (the `nn` trainers, `learn/bases/trainer.ts` and the MLP, `dp-sgd`): at 200k parameters Adam is about 5.5 ms of a step whose forward and backward are of the order of 15 ms at batch 64 (77 Mflop of products; an estimate, not measured here).
- Fix: fused kernels for the common transformations on concrete tensors (Adam, AdamW, RMSprop, momentum, Adagrad), keeping the exact order of the elementwise operations, with the present chain as the fallback inside a transform (`vmap`, `grad` through the optimiser). The kernels belong in `tensor` (a primitive with no derivative rule, or an internal fused op, as `softmax` was fused); the rule for each transformation stays in `optim`.
- Gain: 5 to 8 times on the optimiser part of a step at 200k to 1M parameters, none at 2.5k. Risk: none if the operation order is kept (every operation is an IEEE double operation, in the same order, so the result is bit-identical). Effort: medium; the tensor owners should agree the primitive (overlap, section 5).

### OL-17. GLM fits: seven local weighted-Gram loops, the Wald table at every fit, a Newton mode that differentiates, an IRLS default for wide designs

- Where: the loop `X' diag(w) X` (or plain `X'X`) is written out in `optim/glm.ts:370` (`solveNormal`, lower triangle), `linear/inference.ts:25` (`bread`, the full square, then `inv`), `gam/penalised.ts:138`, `linear/bayesian.ts:202`, `linear/gls.ts:55`, `linear/mixed.ts:136`, `linear/subset.ts` (all plain JavaScript triple loops with `?? 0`); `linear/model.ts:196` builds the covariance for the coefficient table at every fit; `optim/glm.ts` supplies no Hessian to the `newton` and trust-region modes; `linear/solvers.ts:chooseSolver` picks IRLS for every non-Gaussian family.
- Evidence: weighted Gram of 5000 x 51: the full loop (as `bread`) 17.1 ms, the lower triangle (as `solveNormal`) 7.5, tensor `transpose` + `matmul` on the wasm kernels 6.1 ms. OLS on 5000 x 50: 31 ms, `bread` 21% of it; logistic regression 5000 x 50: 95 ms (`solveNormal` 18%, `bread` 9.5%). `fitGlm` on a logistic problem, 5000 x 50: IRLS 57.8 ms (5 steps), Newton 156 (3 steps, 52 ms a step, the Hessian by autodiff), L-BFGS 12.5 ms (6 steps), BFGS 22.9; 2000 x 20: IRLS 7.5, Newton 18.0, L-BFGS 3.5.
- Who pays: `linearModel` with any family, `fitGlm`, the GAM (OL-15), Bayesian and generalised least squares, `olsSummary`.
- Fix: one weighted symmetric rank-k helper in `numerics/linalg/blas.ts` (`dsyrk`-style, lower triangle, on a wasm kernel if the tensor owners add one: 7.5 to 6.1 ms is all the tensor route gives today, a blocked symmetric kernel should give 3 times) used by the seven; `bread` takes the triangle and a Cholesky inverse; the Wald table built when `exposition` is read; `glmSmoothProblem` provides `hessian` (`X' W_obs X + penalty`) so Newton costs an IRLS step; and the `auto` rule picks L-BFGS or IRLS by `p` (the break-even here is near p = 10).
- Gain: 1.3 to 2 times on GLM fits from the shared kernel and the lazy table, 3 times on the Newton mode, 4.6 times for logistic at 5000 x 50 if `auto` prefers L-BFGS. Risk: the Gram changes in the last bits only if the summation order changes (keep the row order); a different default solver changes the coefficients to the solver tolerance. Effort: small to medium. Owner decision D3 for the default.

### OL-18. Conversions between tensors and JavaScript arrays at 376 sites

- Where: `Float64Array.from(toFlat(x))` appears 376 times in `lib/` (the area's biggest: `optim/_programming.ts:48`, `linear/solvers.ts`, `kernel-methods/kernel-ridge.ts`, `feature-ridge.ts`, `learn/validation.ts:239` `targetVector`, `gp/*`); `toFlat` builds a `number[]` element by element (17 ns a value), `Float64Array.from` then copies it again; `flatOf` (`optim/_vector.ts:43`) does it in one copy of the storage. `learn/validation.ts:270` `encodeLabels` builds a `Set`, sorts, builds a `Map` and maps with a closure.
- Evidence: one million doubles: `Float64Array.from(toFlat(t))` 3.6 ms, `Float64Array.from(t.data)` 0.25 ms, `t.data.slice()` 0.35 ms; a `findIndex` finite check with a closure 7 ms for the same matrix.
- Who pays: every estimator on entry; the share is large only for n^2 matrices (SVM, kernel ridge, GP: OL-8) and is a few tens of microseconds on small inputs.
- Fix: one reader in `tensor` or `base` (`float64Of`: a copy of the storage for a float64 tensor, a loop for other dtypes, a view when the caller will not write), and a mechanical sweep in the area's files, matrix-sized sites first. The core review (TB-16) asks for the same for `tensor()`.
- Gain: 14 times per conversion; 5 to 10% of the SVM and kernel-ridge setup. Risk: none (values equal). Effort: small per site, medium for the sweep. Do after the batches that rewrite the same files (section 3).

### OL-19. Tree split search: each node sorts its ranks per feature

- Where: `trees/criteria.ts:336` (`sortedPresent`: gathers the node's ranks and sorts them, O(m log m) per node and feature).
- Evidence: gradient boosting of 50 stages on 5000 x 10: `sortedPresent` 20.7% and `searchSplits` 20.8% self, `consider` 7.8%; forests 9% (the trees agent's figure).
- Fix: keep each feature's sorted order through the splits by a stable partition (the presort of the core audit's finding 8; the sort once per matrix is done).
- Gain: about 1.2 times on boosting and forests. Risk: none if equal values keep their row order. Effort: medium. Lowest priority of the tree items.

### OL-20. The ADMM basis pursuit never meets its default tolerance

- Where: `optim/sparse.ts:606-635` (`absTol` and `relTol` both `1e-10`, 20,000 iterations).
- Evidence: `basisPursuit` of a random 100 x 400 system: 20,000 iterations, 3.9 s, `converged: false` (190 us an iteration: two matrix-vector products, a `choSolve` through the tensor API and a `Float64Array.from` soft threshold). The message already says to use `method: 'linprog'`.
- Fix: tolerances of 1e-6 relative (what scikit-learn-style ADMM solvers use) or the over-relaxation and adaptive penalty of Boyd's section 3.4.1; the `choSolve` through a tensor wrapper replaced by `dpotrs` on the factor. Risk: the stopping iterate changes; the documented behaviour "may stop at the cap" becomes rarer. Effort: small. Owner decision D8 (a default).

### Prototypes behind the measured gains

All were run as patched copies, with outputs compared where stated, none in the repository:

| Finding | Change in the copy                                                                          | File of the copy           |
| ------- | ------------------------------------------------------------------------------------------- | -------------------------- |
| OL-1    | `const cls = classesOf(data)` before the `Array.from`                                       | `ensembles/bagging.ts`     |
| OL-2    | `kthInRow` with a sorted insertion buffer                                                   | `cluster/_support.ts`      |
| OL-3    | `BY_MATRIX` as `WeakMap<Float64Array, ...>` keyed by `x.data`                               | `trees/criteria.ts`        |
| OL-5    | `logEvidence: Number.NEGATIVE_INFINITY` in place of `evidence(next)` (the second posterior) | `gp/relevance-vector.ts`   |
| OL-7    | `m = dgesv(K, eye, k, k)` in place of the k unit-vector solves                              | `optim/minimize/lbfgsb.ts` |

## 3. Fix batches

Each batch touches files no other batch touches. Order by value; the first three are the cheapest and the safest.

| Batch                                            | Findings                                       | Files                                                                                                                                                                                               | Expected gain                                                                                       | Owner decision                                             |
| ------------------------------------------------ | ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| A. Small quadratic repeats                       | OL-1, OL-2, OL-3(b), OL-14                     | `ensembles/bagging.ts`, `ensembles/adaboost.ts`, `cluster/_support.ts`, `cluster/density.ts`, `cluster/kmeans.ts`                                                                                   | bagging 8 times, OPTICS 15 times, AdaBoost regressor 3.7 times, mini-batch k-means 10 times or more | none                                                       |
| B. Trees                                         | OL-4, OL-3(a), OL-19                           | `trees/grow.ts`, `trees/criteria.ts`, `trees/prune.ts`, `trees/decision-tree.ts` (and `exposition/trees.ts` if the record moves)                                                                    | regression tree 3.2 s to about 0.2 s at 5000 rows, AdaBoost 2.5 times, boosting 1.2 times           | D1                                                         |
| C. SVM family                                    | OL-8 (and the setup copies of OL-18 inside it) | `svm/*`, `optim/smo.ts`, `optim/smo-nu.ts`, `optim/_smo-problems.ts`, `optim/_programming.ts`, `optim/dual-cd*.ts` if they share the readers                                                        | SVC 1.9 times, memory 11 to 4 times n^2 (SVR 20 to 4)                                               | D2                                                         |
| D. Gaussian processes and kernel ridge           | OL-6, OL-5, OL-12                              | `gp/regression.ts`, `gp/likelihood.ts`, `gp/relevance-vector.ts`, `kernel-methods/kernel-ridge.ts`                                                                                                  | predict 30 times; RVM 2 to 5 times; kernel ridge 3 times (after `choInverse`; 6 with D5)            | D5 for the lazy fields; the rest none (last bits decided)  |
| E. L-BFGS-B and the optimiser table              | OL-7, OL-16                                    | `optim/minimize/lbfgsb.ts`, `optim/transform.ts`, `optim/adaptive.ts`, `optim/first-order.ts`; with the tensor owners for the fused primitive                                                       | L-BFGS-B 3 times at small n; Adam and RMSprop 5 to 8 times at 200k+ parameters                      | none                                                       |
| F. Linear programs and least squares             | OL-9, OL-13, OL-20                             | `linear/robust.ts`, `kernel-methods/kernel-quantile.ts`, `optim/lp-interior-point.ts` or `linear-programming.ts`, `optim/minimize/least-squares-linear.ts`, `optim/sparse.ts`                       | quantile regression minutes to milliseconds; nnls 10 to 25 times                                    | D4, D8                                                     |
| G. Clustering with eigenproblems and hierarchies | OL-10, OL-11                                   | `cluster/hierarchical.ts`, `cluster/spectral.ts`, `cluster/kmeans-variants.ts` (the `graph/spectral.ts` and `manifold` callers belong to their domains)                                             | agglomerative 3.3 times, then 30 times; spectral 10 to 20 times                                     | D6, D7                                                     |
| H. GAM                                           | OL-15                                          | `gam/penalised.ts`, `gam/outer.ts`, `gam/pirls.ts`                                                                                                                                                  | Gaussian fits 2 times; binomial outer iteration to investigate                                      | none for the cache; the outer iteration needs a look first |
| I. GLM and the shared Gram kernel                | OL-17                                          | `optim/glm.ts`, `linear/inference.ts`, `linear/solvers.ts`, `linear/model.ts`, `linear/gls.ts`, `linear/mixed.ts`, `linear/bayesian.ts`, `linear/subset.ts`, `numerics/linalg/blas.ts` (new helper) | GLM fits 1.3 to 2 times; Newton 3 times                                                             | D3                                                         |
| J. Conversions                                   | OL-18                                          | many files; after C, D, I                                                                                                                                                                           | 5 to 10% of matrix-sized setups                                                                     | none                                                       |

Batch I depends on the numerics owners for the helper, D on `choInverse` for its last part (section 5), and J should follow the others so that
the sweep does not collide with them. A, B, C, E and F can run in parallel.

### Decisions for the owner

- **D1 (trees).** Keep `tree/leaves`, `tree/impurity` and `eval/r2` logged by default for a standalone tree if they come from running sums that can differ from today's in the last bits? And compute the cost-complexity path lazily (an interface change: `exposition` of a fit returns it eagerly today)? Recommendation: yes to both.
- **D2 (SVM state).** Remove `live` and `margins` from `SvcState`, `SvrState` and `NoveltyState` and derive them where read (the serialised state and the shape of old tapes change). Recommendation: yes.
- **D3 (GLM default solver).** Let `linearModel`'s `auto` choose L-BFGS above a column count for non-Gaussian families without an L1 penalty, instead of always IRLS (coefficients agree to the solver tolerance, 1e-6 or so, not to the last bit). Recommendation: yes, with IRLS kept by name and for ill-conditioned or small problems.
- **D4 (quantile regression).** Solve through the dual with the interior point (a different vertex when the optimum is not unique; the `status` vocabulary of the interior point). Recommendation: yes for `alpha = 0`; keep the primal for the L1 penalty until it is reformulated.
- **D5 (kernel ridge params).** Make `effectiveDf`, `looPress` and `residualStd` lazy verbs instead of fields of `params`, so a fit that does not ask for them skips the inverse's diagonal. Recommendation: yes, after the Cholesky route has landed; measure first whether the 3 times is enough.
- **D6 (spectral clustering).** Compute the leading eigenvectors by Lanczos (labels can differ from the dense route on pinned examples, within the eigenvector's sign and rotation freedom). Recommendation: yes above a size threshold, dense below it.
- **D7 (agglomerative).** Move the working matrix out of `AgglomerationState` (the `dist` field is serialised and shown) and take merges in nearest-neighbour-chain order (ties may reorder). Recommendation: yes; the merge heights and the cut partitions are unchanged.
- **D8 (ADMM defaults).** Loosen the basis-pursuit ADMM tolerance from 1e-10 to 1e-6. Recommendation: yes.

## 4. Looked at and found fine

Measured and left alone (sizes in the text; times are minimum of repeats):
- **Linear models.** `linearModel` OLS, ridge, lasso, elastic net on 1000 x 10: 0.3 to 0.9 ms; 5000 x 50: 7 to 31 ms; 20000 x 20: 10 to 25 ms; `enetPath` and `lassoPath` over 100 alphas 1.6 ms, `larsPath` 3 ms, `cvPath` 5-fold 16 ms, `ardRegression` 5 ms. Logistic and Poisson regression 3 to 5 ms at 1000 x 10 (IRLS, Gram dominated: OL-17).
- **Minimisers.** `bfgs`, `lbfgs`, `newtonCg`, `conjugateGradient` on a logistic loss (1000 x 20) cost about one `valueAndGrad` (0.093 ms) per evaluation; Rosenbrock in 20 dimensions: L-BFGS 4.4 ms, BFGS 6.8, Newton 8.2 (its Hessian by autodiff dominates), trust region 56, Powell 224 ms for 20,000 evaluations (0.011 ms each), Nelder-Mead 2.4 ms for 200 iterations.
- **Programming.** `linprog` 20 x 40 0.7 ms, 40 x 80 3.7, 60 x 120 11.8 ms (the slowness optim-losses F4 reported for the pivot rule is not reproduced at these sizes); the simplex and the interior point agree within a factor of 2 on time; `quadprog` with equalities 0.2 to 0.7 ms and with 60 inequalities 15.6 ms; `linearSumAssignment` 300 x 300 12.8 ms, `emd` 300 x 300 1.6 ms, `sinkhorn` 300 x 300 58 ms; OMP 100 x 400 with 20 atoms 4.2 ms and with 60 atoms 19 ms (optim-losses F9's 7 s for 100 atoms is not reproduced), CoSaMP 2.7 ms, IHT 8.5 ms, lasso CD 100 x 400 68 ms for 1000 sweeps (a flop-bound 0.09 ms a sweep).
- **Learn plumbing.** `crossValidate` 5-fold ridge 3.2 ms (5 fits plus 0.6 ms), with training scores 4.4 ms, 10-fold `crossValScore` 7.1 ms; `gridSearchCV` of 10 alphas 5-fold 33.6 ms; `learningCurve` 14 ms; pipeline of scaler and ridge 2.3 ms; `standardScaler` 0.11 ms, `oneHotEncoder` 0.9 ms, `simpleImputer` 1.2 ms, `knnImputer` (500 rows) 46 ms, `polynomialFeatures` degree 2 3.6 ms; k-nearest-neighbour fit and predict 2000 x 10 92 ms.
- **Explanation cost.** Default fit against `explain: false`, same data: OLS 1.05, ridge 0.73 (noise), logistic 1.16, lasso 0.99, SVC 1.26, GAM 1.32, GP 1.04, random forest 1.27, gradient boosting 0.96, k-means 1.03, DBSCAN 1.19, decision-tree classifier 1.31 (1000 x 10), kernel ridge 0.98. Only the regression tree grows (OL-4).
- **Trees and ensembles.** Classifier 1000 x 10 20 ms; random forest of 50 trees 292 ms (classifier) and 623 ms (regressor); extra trees 321 ms; gradient boosting of 100 stages 262 to 283 ms; histogram boosting 128 ms; the forests' prediction 7.7 ms for 1000 rows of 50 trees; stacking 31 ms; Hoeffding tree 0.9 ms; C4.5 2.3 ms. After the trees agent's changes the `record` and the presort are not the issue they were.
- **Clustering.** k-means 0.7 ms (500 x 4), Elkan 0.4, bisecting 0.9, fuzzy c-means 3.2, DBSCAN 22 ms, k-medoids 71 ms, spectral co-clustering 30, affinity propagation 575 ms (500 points: O(n^2) per iteration, 200 iterations, as expected).
- **Kernels, GP and SVM cores.** SVC prediction 2 ms for 300 rows (20.6 ms for 1000 rows against 694 support vectors), kernel ridge prediction 2.3 ms, KRLS 40 ms for 300 online steps, sparse GP with 30 inducing points 36 ms at n = 100 and 107 ms at n = 300 (predict 0.2 ms), the GP likelihood's gradient (one `n^2 x p` product from the trace form: it is the inverse that costs), the SMO update itself (11 us at n = 1000).
- **Optimisers' small steps.** SGD with and without momentum at every size; Adam at 2.5k parameters 0.073 ms.
- **An earlier finding that is fixed.** `Math.hypot(...grad)` is gone from the solver logging paths (optim-losses F1; no match in `solvers.ts` or `slot.ts`).

## 5. Overlaps with the work in progress, and items that belong to the core

- **`choInverse` and the SPD routes (agent factors, `numerics/linalg/cholesky.ts`).** OL-5, OL-6 (likelihood) and OL-12 consume it; they should land after it and not add a local inverse.
- **Tensor reductions and products (agent tensorfollow).** OL-17's weighted Gram and OL-16's fused optimiser kernels are asks of that area (a blocked symmetric product and fused elementwise primitives); nothing above reviews their changes.
- **Spectral and matrix-equation routines in `numerics/linalg` (agents spectral, matrixeq).** OL-11 uses `eigsh` as it is and avoids the dense routines; OL-13's SVD cost (`svdTall` 57% of `nnls`) will move with their SVD work, but the structural fix (an updated QR in the active set) stands independently.
- **Traced pairwise distances and the reverse-mode Jacobians (agent tracedjac).** Not touched; `kthInRow` (OL-2) works on a concrete matrix.
- **Core items found on the way** (for the core owners, not repeated in the batches): (1) `dpotrs` has no right-hand-side count (`dgesv` has `nrhs`), so callers loop (`gam/penalised.ts:244`: p calls); (2) `numerics/linalg/blas.ts` has no weighted symmetric rank-k kernel, and its `dgemm` and `dgemv` are plain loops with a nullish check per element over `ArrayLike<number>`; (3) `toFlat` returns a `number[]` built element by element and 376 call sites immediately copy it into a typed array (TB-16 mentions `tensor()`; a typed reader is the cure); (4) `matrixView` returns a new object per call, which defeats any cache keyed by the view (OL-3).
