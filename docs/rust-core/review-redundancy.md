# Redundancy audit of `packages/engine/src/lib`, for the Rust port

Read-only audit, 2026-11-14. Method: `rg`, `wc`, `diff`, `sed`, reading both sides of each suspected pair. No test, tsc,
make or pnpm was run. Every claim is marked `verified` (both sides read) or `suspected` (found by name or signature only).
Paths are relative to `packages/engine/src/lib/` unless they start with `docs/` or `scripts/`.

---

## 1. Summary

### How big is it

The owner's feeling is right, but the shape is not what one would guess.
- The big engines are NOT duplicated. MCMC, Adam and every other optimiser, GLM/IRLS, GMM/EM, max-flow, MST, shortest
  paths, heaps, distribution samplers, conjugacy table and line searches each have one owner (section 1.3).
- The redundancy is of two kinds:
  1. **Leaf helpers copied many times** (solve/inverse/logdet, normal CDF, sigmoid, quantile, binning, ACF,
     squared distances, bootstrap loops). Small each, about 40 families, hundreds of copies.
  2. **A few subsystems built twice or more** (quadrature core inside message passing, four EP implementations,
     five Gaussian representations, particle resampling, hand-written optimiser loops).

Count: 33 findings (X01 to X33). Estimated lines that exist only because of duplication:

| kind                                                                                           | lines (estimate)                                   |
| ---------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| directly duplicated leaf code (verified)                                                       | 8,000 to 10,000 (1.0 to 1.3 percent of about 777k) |
| overlapping subsystems (need a design decision, not a delete)                                  | 3,000 to 4,000                                     |
| tensor to array adapters and local `vec`/`rowsOf` glue (TypeScript artefact; vanishes in Rust) | 3,000 to 5,000                                     |

The line figures are by-eye sums of the files named in each finding, not a tool measurement.

For the Rust port the leaf helpers matter most: each one is a place where a crate would otherwise grow its own copy.

### Prior audits already in the repo

- `docs/algorithm-gaps.md` section (a), D1 to D14: near-duplicate pairs. D1 (`exactBocpd` now calls `bocpd`) and D11
  (`huffmanCoding` calls `information.huffmanTree`) are fixed. The others still exist (re-checked by grep, X22).
- `docs/probprog/review-rules.md` section 2: the quadrature core in message passing, "about 1,650 lines in 17 places".
  Partly consolidated since (`message-passing/numerics/_windows.ts` now exists); still four integrators (X05).
- `docs/probprog/review-suite.md` F3 (eight "posterior on a grid" references) and F4 (small helpers copied): the grids are
  independent oracles by design (see section 4, testkit).

### Top ten, ranked by how much they would hurt a Rust port

| #   | id            | finding                                                                                                         | lines                          |
| --- | ------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| 1   | X05           | Quadrature / tilted-moment core written four times inside `message-passing`, plus per-operator grid constants   | about 2,100 + 6 operator files |
| 2   | X01           | Dense solve / inverse / logdet / matvec / Cholesky helpers private to about 25 files                            | about 1,000                    |
| 3   | X27, X28      | No single matrix or vector type: 5 "dense matrix" records, 50 local `vec` makers, 23 `rowsOf`                   | about 2,500 glue               |
| 4   | X18           | Gaussian algebra in five representations, Kalman smoother and GP posterior each 3 to 4 times                    | about 1,200                    |
| 5   | X19           | EP implemented four times (pgm, gp, message-passing engine, probprog atoms)                                     | about 1,700 outside the engine |
| 6   | X03, X09      | Scalar special functions and logistic/softplus/logsumexp wrapped or re-derived in about 45 files                | about 600                      |
| 7   | X08, X17      | Line searches and optimiser loops outside `optim` (6 backtracking copies, 19 hand loops, 1 copy of `minimizer`) | about 900                      |
| 8   | X10, X11, X12 | Quantile / median / rank / binning / ACF / squared-distance helpers (about 60 definitions)                      | about 900                      |
| 9   | X15, X16      | Resampling schemes twice; bootstrap and permutation loops 5 times                                               | about 450                      |
| 10  | X22           | D3 to D14 pairs: alphaBeta, minHash/LSH, maximalCliques, convexHull, sinkhorn, policyEvaluation, maze, remez    | about 1,500                    |

### Where the suspicion is NOT borne out (checked, one owner)

| capability                       | owner                                              | who reuses it                                                                                      | evidence                                                                      |
| -------------------------------- | -------------------------------------------------- | -------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| NUTS, HMC, kernels               | `sampling/hamiltonian`                             | `probprog/engines/nuts.ts:9`, `probprog/inference/*-method.ts`                                     | imports `hmc`, `nuts` from `sampling`                                         |
| Adam and all gradient transforms | `optim/first-order.ts`, `optim/optimiser-table.ts` | agents, explain, fields, gp, nn, pgm, probprog                                                     | no second Adam found; `explain/sae.ts:238`, `explain/lens.ts:249` call `adam` |
| GLM IRLS and solver slot         | `optim/glm.ts` (`fitGlm`)                          | `gam/pirls.ts:13`, `causal/nuisance.ts:46`, `linear`                                               | `smoothSolvers` used by 16 domains                                            |
| Gaussian-mixture EM              | `mixture/gaussian.ts`                              | `vision/grabcut.ts:10`                                                                             | reuses `gaussianEmAlgorithm`                                                  |
| max-flow, min-cut                | `graph/flow-algorithms.ts`                         | `pgm/inference/_binary-cut.ts:4`, `explain/internal.ts:10`                                         | no second max-flow                                                            |
| shortest paths, MST              | `graph/paths.ts`, `graph/spanning-trees.ts`        | `search/informed.ts:8`                                                                             | `worlds/analysis.ts` has a grid-specific one (justified)                      |
| heap                             | `base/heap.ts`                                     | 13 files                                                                                           | two private heaps are justified (X21)                                         |
| random samplers                  | `random/`                                          | `dists/_sampling.ts:62` wraps `gammaVariates` and adds the reparam rule                            | no duplicate sampler                                                          |
| conjugate pairs                  | `dists/conjugacy.ts` (`CONJUGATES`, 17 pairs)      | `probprog/collapse.ts:114`, `probprog/analysis.ts:343`, `probprog/model/analysis-conjugacy.ts:181` | one table                                                                     |
| Kalman step arithmetic           | `dynamics/filtering/kalman.ts`                     | `probprog/engines/gaussian.ts` header says it uses `kalmanUpdate` and `rtsStep`                    | but see X18 for the driver                                                    |
| splitters                        | `learn/model-selection/splitters.ts`               | `causal/nuisance.ts:265`                                                                           | reused                                                                        |
| one error type                   | `base/errors.ts`                                   | everywhere                                                                                         | 4,156 `value`, 1,182 `shape`, 17 plain `Error`                                |
| run status vocabulary            | `trace/events.ts:28` (`RunStatus`)                 | documented rule with a translation table                                                           | legacy words remain (X30)                                                     |

---

## 2. Findings

Format: id, what, where, difference, owner, status. "Lines" are rough.

### Numerical building blocks

**X01. Dense linear-algebra helpers private to each domain.** `verified`

Where (each wraps or re-codes solve / inverse / logdet / Cholesky / matvec on its own row layout):
- `pgm/_dense.ts:10-76` (76 lines; `number[][]` in and out)
- `timeseries/_matrix.ts:16-116` (116; `number[][]`)
- `stats/_linear.ts:21-185` (185; row-major `Float64Array` with `n, p` arguments)
- `causal/_dense.ts:106-231` (`invert`, `wls`, `covariance`; `dgesv` on an identity)
- `survival/_util.ts:14` (35 lines; `inverseSpd`)
- `optim/_programming.ts:92-118` (`solveSpd` with a jitter ladder, `matVec`)
- `message-passing/numerics/_dense.ts:28` and `_bartlett.ts:19-70` (an in-place Cholesky, `choleskySolveInPlace`, `choleskyInverse`; justified by "no allocation in order 2 to 6")
- `dynamics/ode/_newton.ts:93,104`, `vision/_refine.ts` (89), `linear/bayesian-online.ts:190` (hand Cholesky with a `1e-300` floor), `linear/mixed.ts:176`, `gam/extended.ts:466` (`invertSafely`), `kernel-methods/kernel-ridge.ts:132`, `dynamics/control/predictive.ts:28`, `kernel-methods/online-kernel.ts:141`, `decomposition/cross-decomposition.ts:31`

Scale: 27 files outside `numerics/linalg` call `dpotrf`/`dpotrs` directly; 173 files call `solve`, `inv` or `cholesky`.

Difference: all end in `numerics/linalg` (LAPACK-style `dpotrf`, `dgesv`). What differs is the failure rule (throw, `undefined`,
jitter ladder, eigen clip, `1e-300` floor) and the layout. `message-passing/numerics/_dense.ts:28` and
`gam/extended.ts:466` are the two with a defined "not positive definite" behaviour; the rest silently diverge.

Owner: `omai-linalg`. One `Spd` type (factor, logdet, solve, inverse, status) with an explicit
`Policy { Fail, Jitter(ladder), EigenClip }`. Lines removed: about 1,000.

**X02. Least squares, weighted least squares and ridge solved at least nine times.** `verified` (read 6)
- canonical candidate: `linear/solvers.ts:227` `leastSquaresSolve` (Cholesky, QR and SVD paths, weights, ridge, intercept)
- `numerics/linalg/qr.ts:180` `lstsq` (the low-level one)
- copies: `stats/_linear.ts:21` `ols` (Householder QR plus `(X'X)^-1` and standard errors, 45 lines), `causal/_dense.ts:128` `wls`,
  `linear/gls.ts:48` `leastSquares` (calls `leastSquaresSolve`, then rebuilds the Gram matrix by hand), `explain/surrogates.ts:36` `weightedRidge` (hand Gram plus `pinv`),
  `timeseries/_ml.ts:96`, `optim/sparse.ts:34`, `kernel-methods/feature-ridge.ts:82`, `learn/preprocessing/imputation.ts:395`, `timeseries/arma-fit.ts:81`, `numerics/polynomial/power.ts:119` (`polyfit`), `signal/filters/apply.ts:576`

Difference: features. `ols` and `wls` carry covariance (classical, HC0, HC1, cluster); `leastSquaresSolve` does not.
`weightedRidge` centres with weights; the others do not.

Owner: `omai-linalg::lstsq` (weights, ridge, method) plus `omai-linear::ols_fit` (covariances). Lines removed: about 350.

**X03. Scalar special functions: wrapped in 9 files, re-derived in 8.** `verified`

The scalar kernels already exist but are private: `numerics/special/_kernels.ts:71 erf`, `:112 ndtr`, `:149 ndtri`, `:267 lgamma`,
`:333 digamma`, `:510 polygamma`. The public API is tensor-only, so callers write `item(ndtr(x))`: 149 call sites of
`item(special(...))` plus 31 of `toFlat(special(...))`.

Local wrappers (same 4 to 6 lines each): `stats/_util.ts:86-97`, `causal/_dense.ts:14-24`, `survival/_util.ts:8-11`,
`learn/model-selection/compare.ts:23-25`, `metrics/foundations.ts:29`, `learn/selective-inference.ts:20`,
`message-passing/numerics/_scalar.ts:9-27`, `gp/classification.ts:216`, `mixture/variational.ts:57-58`, `decomposition/lda.ts:52`.

Private re-derivations with their own accuracy:
- `base/results.ts:132-183` normal quantile (AS241; `base` cannot import `numerics`, so a layering reason)
- `random/_unit.ts:28` `lgamma` (Lanczos; `random` is below `numerics`, layering reason)
- `trees/hoeffding.ts:104` normal CDF (A&S 26.2.17, 1e-7)
- `trees/classic.ts:516-521` erf (A&S 7.1.26) and a bisection quantile
- `learn/privacy.ts:81` own `(1 + erf(v/sqrt 2))/2`
- `numerics/special/_misc.ts:172` own 48-point Gauss-Legendre, next to the library's `gaussLegendre` (see X06)
- `explain/valuation.ts:487` `logBeta`, `information/mdl.ts:28` `logFactorials`, `dists/families/extended.ts:370`

Owner: `omai-special` exports `f64` functions (`ndtr`, `ndtri`, `lgamma`, `lbeta`, `erf`, ...); vectorised and AD
forms are thin layers over them. Lines removed: about 250, and 180 call sites become direct calls.

**X04. Gauss-Hermite to N(0,1) rescale and Gaussian expectation wrappers.** `verified`

`gaussHermite(n)` (`numerics/quadrature/gauss.ts:161`) is for weight `exp(-x^2)`. Everyone who wants `E_{N(0,1)}[f]` rescales by hand
(nodes times `sqrt 2`, weights over `sqrt pi`):

`message-passing/numerics/_quadrature.ts:11-60` (`gaussianNodes`, `gaussianExpectation`, `tiltedGaussian`), `gp/classification.ts:281-288`,
`probprog/model/dists/families.ts:89-91`, `probprog/ep/_atoms/likelihoods.ts:472-474`, `pgm/irt.ts:139`, `pgm/inference/ep.ts:406`,
`dists/multivariate/simplex.ts:281-294`, `datasets/regression-real.ts:394-399`, `gp/svgp-likelihood.ts:99`.
The library already has `numerics/quadrature/gauss.ts:327` `normalExpectation` (tensor form) and `orthogauss('hermite_e')`
(`numerics/polynomial/orthogonal.ts:178`), which these do not use.

Owner: `omai-quad` with a probabilists' rule `gauss_hermite_normal(n)` and `normal_expectation(f, mean, sd, n)` for `f64`. Lines removed: about 120.

**X05. Quadrature and tilted-moment core inside `message-passing`.** `verified` (read `_quadrature.ts`, `_windows.ts` head, grep of constants)

Four integrators for "moments of a Gaussian or gamma cavity times a site":

| file                                                             | lines | does                                                                    |
| ---------------------------------------------------------------- | ----- | ----------------------------------------------------------------------- |
| `message-passing/numerics/_grid.ts`                              | 490   | panelled Gauss-Legendre grids, zoom, 1 to 3 axes                        |
| `_windows.ts`                                                    | 314   | windows (reach, clamp) and uniform tilt grids                           |
| `_tilted.ts`                                                     | 201   | 1-D tilted moments, kink-split panels                                   |
| `_quadrature.ts`                                                 | 199   | Hermite and panelled rules                                              |
| `numeric-rules.ts`                                               | 412   | the `TiltedRule` slot (quadrature, Hermite, unscented, sample, Laplace) |
| `_product.ts`, `_node-grid.ts`, `_vector-site.ts`, `_moments.ts` | 471   | product rules, node grids, moments                                      |

Total about 2,090 lines. Per-operator constants still differ: `scales/concentration.ts:27` (241 points),
`scales/gamma-scale.ts:20` (241), `gaussian/gaussian.ts:156` (801), `gaussian/chain.ts:83` (161), `links/links.ts:30` (64),
`likelihoods/gplvm-row.ts:35`. `message-passing/algorithms/clutter.ts:169` has its own trapezoid.

Against this, `numerics/quadrature` (2,182 lines) already has adaptive Gauss-Kronrod `quad`, the tanh-sinh
`doubleExponentialRule` (used by `dists/_numeric.ts:223`), Gauss rules and multi-dimensional rules. Message passing uses
`gaussHermite` and `gaussLegendre` from it as rule generators only.

Also in this family, independent by design: `probprog/validation/grid.ts` (406), `references/grid.ts` (280), `grid3.ts` (291),
`marginal.ts` (273): oracles for tests; `probprog/inference/ep-grid.ts` (747): EP inside a grid.

Owner: `omai-quad::tilted` (window profile, panelled rule, zoom, moments) used by `omai-mp`. The oracles go to `omai-testkit`.
Lines removed from production: 800 to 1,200 once the constants become window profiles.

**X06. Trapezoid and Gauss-Legendre private copies.** `verified`

`numerics/quadrature/newton-cotes.ts:64` `trapezoid` is the owner. Copies: `explain/evaluation.ts:35`, `information/divergences.ts:67-85`
(`gridWeights`, `integrate`), `probprog/validation/grid.ts:101`, `message-passing/algorithms/clutter.ts:169`,
`metrics/curves.ts:117` (`auc`: sklearn parity, justified). Also `numerics/special/_misc.ts:172-196` (own 48-point rule, 25 lines).
Owner: `omai-quad`. Lines removed: about 80.

**X07. Root finding and 1-D minimisers re-coded.** `verified` for the first two, `suspected` for the rest
- `signal/lomb-scargle.ts:298-306`: 200-step scalar bisection (15 lines), where `numerics/roots/scalar.ts:37` `bisect` exists. `verified`
- `dists/bijectors/flows.ts:70-80`: 80-step tensor bisection for the planar-flow inverse. Justified: vectorised and
  AD-aware. Not a duplicate in Rust if `omai-roots` offers a batched bisection. `verified`
- `dynamics/control/compensators.ts:212` `bracketRoot`, `optim/minimize/least-squares-trf.ts:128` `minimize1d`,
  `optim/minimize/least-squares-bounded.ts:68` `minimizeQuadratic1d`, `optim/minimize/powell.ts:45` `bracketBrent` (a Brent line minimiser next to `optim/scalar.ts:633 brent`). `suspected`
- Good example of the right pattern: `signal/filters/_numeric.ts:87-100` (`fminbound`, `secant`) delegate to the library.

Owner: `omai-roots` (root finders) and `omai-opt::scalar` (1-D minimisers). Lines removed: about 100.

**X08. Backtracking and step-halving outside `optim`.** `verified` for 4, `suspected` for 2
- `numerics/roots/systems.ts:171-196`: Armijo on `||F||` (shared by Newton and Broyden). `verified`
- `pgm/causal/discovery.ts:692-720`: projected gradient with Armijo-type test and step doubling, 30 lines. `verified`
- `gam/extended.ts:1000-1020`: 12 halvings of a Newton step. `verified`
- `pgm/_descent.ts:1-54`: `gradientDescent(name, config, start, objective, method, gradTol)` is a copy of
  `optim/minimize/minimizer.ts:51` `minimizer` (both: optimiser state, `applyUpdates`, objective and gradient-norm channels). `verified`
- `explain/counterfactuals.ts:135-172` (FISTA with backtracked step), `learn/weak-supervision.ts:435` (GLAD M-step), `message-passing/numerics/numeric-rules.ts:285` (Laplace rule). `suspected`

The owner exists: `optim/line-search.ts:121` `backtracking`, `:195` `strongWolfe`, `optim/line-search-interval.ts:145` `moreThuente`.
Not a duplicate: `dynamics/control/trajectory.ts:214` (a batched rollout over many alphas; a different thing).
Owner: `omai-opt::linesearch` and `omai-opt::minimizer`. Lines removed: about 250.

**X09. Sigmoid, softplus, logit, softmax and logsumexp scalar copies.** `verified`

Owner in TS: `base/numbers.ts:208 logSumExpOf`, `:334 sigmoidOf`, `:420 softmaxOf`, `:477 logAddExp`. The formula
`1 / (1 + Math.exp(-` appears in 38 files.
- logsumexp / logaddexp copies (7): `losses/sequence.ts:163`, `learn/privacy.ts:337`, `pgm/learning/gmm-hmm.ts:82`, `sampling/nested.ts:99`,
  `message-passing/operators/links/_multiclass-scores.ts:26`, `probprog/inference/ep-multistart.ts:251`, `text/subword/_lattice.ts:130`
- sigmoid / softplus / logit copies (about 20): `kernel-methods/_classifier.ts:76`, `logic/mln-learning.ts:39-40`, `ensembles/_boosting.ts:111`,
  `learn/weak-supervision.ts:333-334`, `optim/bounded-solvers.ts:38`, `linear/zero-inflated.ts:113`, `embedding/word2vec.ts:309`,
  `dists/families/extended.ts:292`, `pgm/irt.ts:54`, `timeseries/smoothing.ts:352-353`, `fields/fit-splats.ts:382-383`,
  `datasets/trajectories.ts:14`, `search/swarm.ts:318`, `causal/_dense.ts:229-231`, `message-passing/operators/kernel/variational-numeric.ts:45`
- softmax copies: `kernel-methods/multiple-kernel.ts:282`, `pgm/learning/io-hmm.ts:46`, `learn/calibration.ts:389`, `causal/balancing.ts:48`

Difference: some copies are the unstable form (`1/(1+exp(-z))` overflows for large negative `z`), others branch on the sign.
Logsumexp is mostly deduplicated: the copy count is 7, not hundreds.
Owner: `omai-special` (`sigmoid`, `log1p_exp`, `logit`, `logsumexp`, `softmax`). Lines removed: about 160.

**X10. Quantile, median, rank and binning helpers.** `verified` (read 8, names for the rest)
- quantile / median / weighted percentile (about 18 definitions). Canonical: `stats/quantiles.ts:135` `quantile`, `:157` `median`.
  Copies: `base/numbers.ts:441` (`quantileOf`, base tier: justified), `metrics/metric.ts:260` `weightedPercentile`, `learn/dummy.ts:221`,
  `trees/criteria.ts:94`, `timeseries/features.ts:36`, `timeseries/ets-intervals.ts:147`, `metrics/foundations.ts:49`,
  `metrics/segmentation.ts:180`, `signal/image/features.ts:225`, `exposition/posterior-pairs.ts:204`, `covariance/spectral.ts:72`,
  `explain/counterfactuals.ts:72`, `signal/audio/rhythm.ts:33`, `sampling/diagnostics/_draws.ts:69`,
  `probprog/variational/engines/_monitor.ts:102`, `learn/preprocessing/oversampling.ts:262`
- ranks: `stats/ranks.ts:30 ranksOf` against `sampling/diagnostics/_draws.ts:46 averageRanks`, `explain/evaluation.ts:475`, `tune/wrappers.ts:127`.
  `sampling` is above `stats` in the tiers, so there is no layering excuse.
- binning / discretisation (10): `stats/histograms.ts:255`, `explain/inspection.ts:658`, `fairness/data-bias.ts:208`, `learn/mrmr.ts:44`,
  `rules/sets.ts:225`, `learn/preprocessing/features.ts:404`, `ensembles/histogram-boosting.ts:60` and `cyclic-binning.ts:53`,
  `learn/calibration.ts:498`, `metrics/probabilistic.ts:187`

Owner: `omai-stats` (`quantile` with the 9 Hyndman-Fan methods and optional weights, `rank`, `bin_edges`, `digitize`).
Lines removed: about 450.

**X11. Autocovariance, ACF and integrated autocorrelation time.** `verified`
- `timeseries/acf.ts:39` (O(n x lags), statsmodels parity)
- `sampling/diagnostics/_draws.ts:93` and `autocorrelation.ts:24` (FFT, ArviZ parity)
- `stats/tests/timeseries.ts:16` (private `acf`)
- `exposition/chain-diagnostics.ts:189` (its comment says "as `autocorrelation` of `omai-engine/sampling`": a declared copy)
- `pgm/inference/cluster-updates.ts:327` (own integrated autocorrelation time with a different window rule from the ESS code in `sampling`)
- `signal/audio/pitch.ts:36`

Owner: `omai-stats::acf` (direct and FFT paths, biased and adjusted variants). Lines removed: about 130.

**X12. Squared distances, pairwise distances, Gram builders.** `verified`

Eight implementations with different accuracy and speed:
`kernels/_distance.ts:50,150` (fused loop, "to the bit" equal to `cdist`, measured faster than the matrix-product form up to 50 dims),
`learn/_shared.ts:99` (`|a|^2 + |b|^2 - 2ab` through `dgemm`, clamped), `numerics/geometry/distances.ts:194` and `:392`
(tensor switch and scalar switch of the same metrics), `manifold/tsne.ts:74`, `cluster/kmeans.ts:62`, `explain/examples.ts:25`,
`kernel-methods/online-learners.ts:65`, `fairness/individual.ts:13`, `losses/divergence.ts:179`, `losses/contrastive.ts:602`.
`distances/` is a registry over `numerics/geometry` (not a copy: good). `learn/_shared.ts:119` `rbfGram` duplicates `kernels` `gram(rbfKernel)`.
The `probprog/ep/_atoms/kernels.ts:45` and `probprog/models/gaussian-process.ts:47` Gram builders do call `kernels` (not duplicates).

Owner: `omai-geometry::pairwise` (with the squared-Euclidean fast path) and `omai-kernel::gram`. Lines removed: about 150.

**X13. KDE bandwidth factors.** `verified`

`information/estimators.ts:119-141` hard-codes Scott's and Silverman's factors (`n^(-1/(d+4))`,
`(n(d+2)/4)^(-1/(d+4))`), the same formulas as `stats/density.ts:40,56`. Layering cause: `stats` imports `information`
(`stats/tests/independence.ts:9`). In one Rust workspace the factor lives in the lower crate. Also: `tune/parzen.ts` (Optuna's
truncated Parzen estimator: a different object, justified), `cluster/density.ts:1203` (sklearn's bandwidth heuristic, justified).
Owner: `omai-stats::kde` below `omai-info`. Lines removed: about 30.

### Random, hashing, resampling

**X14. Private random-number code and five hash mixers.** `verified`
- `linear/bayesian-online.ts:349-362`: its own integer generator plus Box-Muller for "fixed" normal draws
- `pgm/irt.ts:560-565`: Box-Muller on library uniforms (the library has `random/continuous.ts:148 normal`)
- two RNG interfaces: immutable `Key` (`random/key.ts`) and a mutable `Generator` (`optim/nsga2.ts:8,66`)
- hashing: `text/hashing.ts:41,92` (MurmurHash3, FNV-1a), `sketches/hashing.ts:32` (`fmix32`, FNV), `random/key.ts:138`,
  `learn/compose.ts:92`, `dynamics/automata/_core.ts:40`, `agents/approximation.ts:148`, `nn/functional/coordinate-encodings.ts:257`
- `sampling/exact.ts` (`boxMuller`, `marsagliaPolar`) re-implements normal generation as a teaching version that records
  steps. Intentional; it reuses `aliasSample`.

Owner: `omai-rand` (counter-based `Key`, Philox, normal/gamma/etc., `hash::{fnv1a, murmur3, fmix32}`). Lines removed: about 100.

**X15. Particle resampling written twice.** `verified`

`dynamics/filtering/particle.ts:77-110` `resampleIndices` (multinomial, stratified, systematic, residual; takes uniforms)
and `sampling/smc.ts:82-210` (`systematicResample`, `stratifiedResample`, `multinomialResample`, `residualResample`, with
`inverseCdf` at `:41`). Both read as filterpy/BlackJAX ports with the uniforms passed in. A third inverse-CDF lookup is
`random/discrete.ts:82` and `rl/evaluation.ts:276` `resampleIndices` is a different thing (bootstrap indices).
Also `pgm/inference/sampling.ts:338` `effectiveSampleSize` next to `sampling` `importanceEss`.
Owner: `omai-mc::resample`. Lines removed: about 70.

**X16. Bootstrap and permutation loops.** `verified`

Canonical: `stats/resampling.ts:415,470` (`bootstrap`, algorithm form, percentile / BCa).
Copies: `fairness/inference.ts:73,137,196` (three loops with their own percentile intervals), `rl/evaluation.ts:276-360`
(stratified bootstrap, "replications"), `causal/estimation.ts:221` `bootstrapEffect` ("resamples", swallows `OmaiError`),
`kernel-methods/mean-embedding.ts:464`. Knob names differ: `nResamples` (stats, fairness), `resamples` (causal), `replications` (rl).
Note: `explain/inspection.ts:183` and `tune/importance.ts:121` are both called `permutationImportance` but are different
objects (a model on data; a GP surrogate on trials): same name, not a duplicate.
Owner: `omai-stats::resampling` (a generic `resample(n, key, statistic)`; `fairness`, `rl`, `causal` pass closures). Lines removed: about 280.

### Optimisers and loops

**X17. Hand-written optimiser loops.** `verified` (list from `applyUpdates` callers)

19 files drive a `GradientTransformation` by hand: `agents/_common.ts`, `agents/approximation.ts`, `nn/adversarial.ts`,
`nn/training/alternating.ts`, `fields/fit-field.ts`, `fit-nerf.ts`, `fit-splats.ts`, `gp/svgp.ts`, `pgm/_descent.ts`, `pgm/causal/discovery.ts`,
`explain/lens.ts`, `explain/sae.ts`, `explain/visualisation.ts`, `learn/privacy-attacks.ts`, `probprog/variational/engines/svi.ts`, `svgd.ts`.
Meanwhile `nn/training/fit.ts` (`fitAlgorithm`, 376 lines) and `learn/bases/trainer.ts` (487) are the shared loop, used by
`learn/kan-progressive.ts`, `decomposition/dictionary-learning*.ts`. The per-step pattern (state, loss and grads, clip, update,
log) is the same in all.
Dead abstractions: `docs/algorithm-gaps.md` B0 reports zero adopters of `defineTrainer`, `defineAgentMethod`, `sweepMethod`
outside `learn/bases`; `defineMethod` has 9 call sites.
Owner: `omai-opt::minimizer` plus one `omai-nn::train_loop`. Lines removed: about 500. Do not port the unused bases.

**X18. Gaussian algebra in five representations.** `verified` (read headers and bodies of 4)

| where                                                                           | representation                                                                                                                                                       | size        |
| ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| `pgm/gaussian-factor.ts` (canonical form, product, divide, marginalise, reduce) | named-variable canonical (information) form                                                                                                                          | 336         |
| `message-passing/core/families.ts`, `families-vector.ts`, `families-matrix.ts`  | natural parameters of messages, row-major `Float64Array`                                                                                                             | about 1,060 |
| `dynamics/filtering/kalman.ts`                                                  | tensor moments, differentiable                                                                                                                                       | 551         |
| `probprog/engines/gaussian.ts`                                                  | tensor, dense conditioning plus `kalmanSmoother` (:295, about 109 lines; calls `kalmanUpdate` and `rtsStep` of `dynamics` for the arithmetic but has its own driver) | 639         |
| `pgm/models/linear-gaussian.ts`, `state-space.ts`                               | `number[][]`, `linearGaussianPosterior` by elimination, `ldsPosterior` (:397) via a network of T x n nodes                                                           | 400         |

Also Gaussian conditioning: `stochastic/gaussian-processes.ts:234`, `probprog/models/gaussian-process.ts:105`
(`gpPosteriorGivenLengthScale`), `explain/shapley.ts:890`, `gp/regression.ts`. Diagonal-Gaussian KL: five copies (X20).
Docs: `docs/probprog/inventory.md:66` and `verification.md:81` name "duplicate Kalman code".
Owner: `omai-gauss` (canonical and moment forms with conversions, product, divide, marginalise, condition, KL, log density,
Kalman predict, update, RTS, information-form versions). `omai-mp`, `omai-ssm`, `omai-gp`, `omai-pgm` call it.
Lines removed: about 800, and it removes the risk of five slightly different jitter and symmetrisation rules.

**X19. Expectation propagation implemented four times.** `verified` (heads and sites read)
- `pgm/inference/ep.ts` (527): discrete EP and Gaussian EP with quadrature sites (`gaussHermite(64)` at :406)
- `gp/approximations.ts:366-470` (EP for GP probit classification, Algorithm 3.5; file 597)
- `pgm/ratings.ts` (457): TrueSkill by moment matching
- `message-passing/` (the general engine, 23.6k lines) and `probprog/ep/_atoms` (atoms and references)
- probit tilted moments (Mills ratio) re-derived in `gp/approximations.ts`, `message-passing/operators/links`, `probprog/ep/_atoms/ordinal.ts`, `metrics/foundations.ts`

`docs/probprog/inventory.md:83-101` already describes `pgm` BP, Gaussian BP and EP as "special cases the general engine has
to reproduce". Owner: `omai-mp` (engine, sites, tilted moments); `pgm` and `gp` become configurations. Lines removed
once consolidated: about 1,000. Treat as a design decision for the port, not a mechanical delete.

### Statistics, information, metrics

**X20. Entropy, mutual information, KL, Wasserstein, Tweedie deviance as scalar copies.** `verified`
- entropy of counts or probabilities (10): `information/_shared.ts:82`, `trees/classic.ts:100`, `trees/hoeffding.ts:92`, `trees/criteria.ts:80`,
  `agents/bandits.ts:115`, `timeseries/shapelets.ts:84`, `pgm/causal/discovery.ts:281`, `dynamics/pde/fokker-planck.ts:179`,
  `fairness/intersectional.ts:281`, `learn/naive-bayes.ts:647` (conditional MI)
- mutual information from counts: `information/discrete.ts:275` (owner; `stats/tests/independence.ts:148` delegates, good) against
  `pgm/learning/structure.ts:121,768`
- diagonal-Gaussian KL (5): `dists/divergences.ts:65,93`, `agents/_dreamer.ts:115`, `losses/generative.ts:209` (log-variance form),
  `learn/theory.ts:894` (sd form, same name `gaussianKl`), `rl/bandits.ts:87,107`; Bernoulli KL also at `explain/surrogates.ts:343`
- 1-D Wasserstein: `stats/tests/two-sample.ts:348` (scipy parity, numbers) and `optim/wasserstein.ts:109` (tensor, order p)
- Tweedie unit deviance: `metrics/deviance.ts:33`, `losses/regression.ts`, `dists/families/dispersion.ts`
- metrics with declared "counterparts" in `losses` (`metrics/regression.ts:193,222`; `metrics/deviance.ts` pinball): intentional

Owner: `omai-info` (entropy, KL, MI, Wasserstein-1D) and `omai-dist::deviance`. One generic kernel over a `Real` trait
serves both the metric (f64) and the loss (AD). Lines removed: about 250.

**X21. Small data structures: union-find, Viterbi, heaps.** `verified`
- union-find: `graph/structures.ts:120` (owner) against `worlds/_carving.ts:126`, `pgm/learning/structure.ts:192` (string-keyed `find`),
  `signal/image/segmentation.ts:533`, `pgm/triangulation.ts:553` (`suspected`)
- Viterbi over a log trellis: `pgm/inference/chain.ts:329` (owner), `signal/audio/pitch.ts:205` (own, librosa-compatible),
  `information/convolutional.ts:141`, `text/subword/_lattice.ts:52`, `text/pcfg.ts:135` (lattice and parse structures differ)
- heaps: `base/heap.ts` (13 users) against `signal/image/segmentation.ts:158` (serialisable multi-array heap, justified) and
  `numerics/spatial/brute.ts:62` (fixed-size top-k, justified)

Owner: `omai-graph::{UnionFind, ...}`, `omai-pgm::viterbi`. Lines removed: about 150.

**X22. D3 to D14 pairs of `docs/algorithm-gaps.md`, still present.** `verified` present by grep; bodies compared only for `convexHull`, `huffman` and `alphaBeta` heads

| pair                       | files                                                                                      | note                                                                                                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `alphaBeta`                | `search/adversarial.ts:442`, `agents/planning.ts:411`                                      | agents' is a 56-line hand loop on `AecEnv`                                                                                                                   |
| `minHash`, `lshIndex`      | `numerics/spatial/hashing.ts:181,333`, `sketches/similarity.ts:86,216`                     | `sketches` docs say "a different tool with the same name"; both are 32-bit hash minhash with LSH banding (sketches uses `bandingProbability` from the other) |
| `maximalCliques`           | `pgm/triangulation.ts:421`, `graph/colouring.ts:106`                                       | string vs integer graphs                                                                                                                                     |
| `convexHull`               | `numerics/geometry/polygons.ts:44`, `vision/hull.ts:104`                                   | monotone chain vs OpenCV-style index hull                                                                                                                    |
| `sinkhorn`                 | `losses/divergence.ts:329` (unrolled, differentiable), `optim/transport.ts:491`            |                                                                                                                                                              |
| `policyEvaluation`         | `rl/mdp.ts:492`, `datasets/trajectories.ts:152`                                            |                                                                                                                                                              |
| `generateMaze`, `deadEnds` | `worlds/generators.ts:199`, `worlds/analysis.ts:229`, `environments/procedural.ts:110,139` | `procedural` imports from `worlds`; the two `deadEnds` and `generateMaze` names remain                                                                       |
| `remez`                    | `numerics/approximation/best.ts:254`, `signal/filters/fir.ts:264`                          |                                                                                                                                                              |
| point processes            | `datasets/events.ts:35,84,246` against `stochastic/point-processes.ts:207,274,482`         | `datasets` docs: generator with truth vs process as an algorithm                                                                                             |

Owner: the lower-level crate in each pair. Lines removed: about 1,000 to 1,500.

**X23. Global optimisers and metaheuristics split across `optim` and `search`.** `suspected`

`optim/minimize/particle-swarm.ts` (279), `differential-evolution.ts` (462), `global.ts` (462, annealing),
`dual-annealing.ts` (369), `cmaes.ts` against `search/swarm.ts` (435; ACO and binary PSO), `search/evolutionary/genetic.ts` (563; GA and a
self-adaptive ES), `search/local.ts:486` (simulated annealing, 958 lines). Different representations (real vectors against
bit strings, permutations, trees) but the same loops (population, selection, cooling, restarts, stall rules).
Owner: `omai-opt::global` over a `Genome` trait. Do not decide before the code is read; lines possibly removed: 600.

**X24. B-spline bases.** `verified`

`numerics/interpolate/splines.ts:306` `bspline` and `:438` `bsplineBasisElement` are used by `stats/smoothing/bases.ts:9` and
`basis-derivatives.ts:31` (good). `nn/additive/bspline.ts:128,149` (533 lines) is a second Cox-de Boor, written over tensor
ops so that gradients flow to the knots (free-knot layers). Justified as the AD form. Difference penalties: `stats/smoothing/penalties.ts:38`,
`numerics/differentiate/finite-differences.ts:425`, `numerics/inverse/tikhonov.ts:178` (three 5 to 15 line copies).
Owner: `omai-interp::bspline` with an AD path by the Rust AD design. Not removable by itself.

**X25. Loss and metric twins.** `verified`, intentional

`metrics/regression.ts:193,222` say "the metric counterpart of `losses.logCosh`/`huber`"; `metrics/deviance.ts` pinball, Tweedie.
Also `agents/offline-actor-critic.ts:112` `expectileLoss`, `agents/_distributional.ts:55` quantile Huber, `svm/_squared.ts`,
`svm/_linear.ts:126` squared hinge. With a scalar `Real` kernel the twin disappears.

**X26. Test data builders.** `verified`

At least six private `blobs(...)` makers (`learn/shift.test.ts:10`, `svm/classifier.test.ts:7`, `svm/linear.test.ts:17`,
`svm/solver-slot.test.ts:14`, `optim/dual-cd.test.ts:8`, `explain/examples.test.ts:16`), private LCGs
(`numerics/linalg/_schur.test.ts:6`, `numerics/geometry/postconditions.test.ts:8`), and about 40 private `noise`/`normals` helpers; 2,075 test
files. `datasets/` already has generators with truth (`make-classification.ts`, `clustering.ts`). Owner: `omai-testkit`.

### Representation and interface glue

**X27. Tensor to array adapters.** `verified`
- 50 top-level definitions named `vec`, `vector`, `vectorOf`, `matrixOf`, `vectorTensor`, `matrixTensor`, ... in about 30 domains
- 23 files define their own `rowsOf` with different meanings (`stats/_util.ts:49`, `optim/_vector.ts:26`, `numerics/sparse/_rows.ts:20`,
  `timeseries/_matrix.ts:23`, `signal/_shared.ts:61`, `agents/_distributional.ts:168`, ...)
- the same name with opposite meaning: `matrixOf(data, rows, cols)` builds a tensor in `numerics/_vector.ts:51`;
  `matrixOf(x, name)` reads one in `optim/_vector.ts:65` (and `information/_matrices.ts:13` is a third)
- 1,064 of 2,439 non-test files mention `Float64Array`; 627 mention `number[][]`; 447 hand-build arrays (`fill`, `new Array`)
  despite the rule in CLAUDE.md; 829 call `toFlat`

Owner: none; in Rust the core takes `ArrayView` / `MatRef` and bindings convert. About 3,000 to 5,000 lines disappear.

**X28. Five "dense matrix" records.** `verified`

`optim/_programming.ts:10` `Dense {data, rows, cols}`, `optim/_vector.ts:12` `DenseMatrix` (same fields), `learn/validation.ts:12`
`MatrixView {n, d, data}`, `stats/_util.ts:42` `Rows {rows, cols, data}`, `numerics/sparse/_rows.ts:12` `Rows` (a CSR record: a
different thing with the same name), plus `pgm/_dense.ts:9` and `agents/control.ts:17` `Rows = number[][]`, and local
`Dense` in `optim/admm.ts:96` and `nn/blocks/hippo.ts:29`. `scripts/type-definitions.ts` retires the name `Matrix` but `Rows` is
still reused for three meanings. Owner: `omai-core::Mat`.

**X29. Logistic fit outside `optim/glm`.** `verified`

`learn/calibration.ts:171-200` `logisticNewton` (weighted logistic by Newton with a `1e-12` ridge, 30 lines, used for Platt
scaling) duplicates binomial IRLS of `optim/glm.ts:589` `fitGlm`. `kernel-methods/kernel-classifiers.ts:112` `logisticIrls` is a dual IRLS (justified).
`pgm/learning/io-hmm.ts:164` correctly builds a `SmoothProblem` for `smoothSolvers`.
Owner: `omai-linear::glm`. Lines removed: about 40.

**X30. Status vocabulary, legacy forms.** `verified`

The rule exists (`trace/events.ts:5-26`): `status: RunStatus`, `converged` true exactly when the status is `converged`,
no throw on failure to converge. Remaining deviations: `RootResult.flag` (`numerics/roots/scalar-algorithms.ts:74`),
`QpSolution.status` with `'optimal' | 'infeasible' | ...` (`optim/quadratic.ts:70`), ODE `status` (`dynamics/ode/problem.ts:239`), 148
result records with `readonly converged: boolean` as a field, 64 `OmaiError('convergence')` throws (11 in `numerics`, 11 in
`dynamics`), `optim/sparse.ts:70` an inline `{status: 'converged'|'stopped'|'failed', message}`, `probprog/variational/engines/svi.ts:531`
`SviReason`, `message-passing/algorithms/anytime.ts:36` `AnytimeStatus`. Mapping table: `trace/events.ts:44-60`.
Owner: `omai-core::Status`.

**X31. Three factor-graph data structures, two graph key schemes.** `verified` for the types, `suspected` for deletable overlap

`pgm/models/factor-graph.ts:18` `FactorGraph` over `pgm/factor.ts` (593, log-space tables); `message-passing/core/graph.ts:95`
`CompiledGraph`; `probprog/model/factor-graph/` (about 9,400 lines, builder and spec). `graph/graph.ts:51` `Graph` is
integer-indexed; `pgm/graphs.ts:12` `UndirectedGraph` is `Map<string, Set<string>>` (a builder over `graph`).
Owner: `omai-graph` for structure; `omai-mp` for the factor graph with one table-factor type shared with `omai-pgm`.

**X32. Two trace-schema styles.** `verified` counts

`schema: channels(...)` (older): 424 uses; `defineContract(...)` (typed paths): 270 uses; 913 functions return `Algorithm<...>`.
`docs/probprog/inventory.md:121` notes only some engines use contracts. Owner: one `Channels` declaration derived
from the state type in Rust.

**X33. Same function name, different meaning.** `verified`

`gaussianKl` (`losses/generative.ts:209` log-variance; `learn/theory.ts:894` sd form), `autocovariance` (`timeseries/acf.ts:39`,
`sampling/diagnostics/autocorrelation.ts:24`), `mutualInformation` (`stats/tests/independence.ts:148` from samples;
`information/discrete.ts:275` from a joint table), `permutationImportance` (X16), `policyEvaluation`, `sinkhorn`, `minHash`,
`convexHull`, `remez`, `alphaBeta`. The convention says same name across entry points is fine; for Rust, one crate means
one `use` namespace, so these need a naming policy (section 5).

---

## 3. Interface and convention inconsistencies

Counts are matches of `readonly name?:` property declarations in non-test lib files (an `rg` count; approximate).

| concept                                 | variants found (examples)                                                                                                                                                                                                                                                                                                                                                                    | proposed single convention for the Rust core                                                                                                                                                                                                   |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| iteration budget                        | `maxIterations` 119, `maxIter` 199, `maxSteps` 318, `iterations` 320, `steps` 403, `nIter` 18, `numIterations` 5, `nSteps` 18, `numSteps` 29, `sweeps` 65, `maxSweeps` 25, `epochs` 35, `maxEvaluations` 19. Same domain, three names: `cluster/fuzzy.ts:145 maxIter` and `:189 maxSteps`; `linear/ard.ts:260 iterations` and `:380 maxSteps`                                                | `max_iter` for the outer loop of a method; `max_evals` for function evaluations; `max_sweeps` only for coordinate or message sweeps; `max_steps` only a parameter of the runner, never of an algorithm config; `epochs` only in training loops |
| tolerance                               | `tol` 359, `tolerance` 161, `rtol` 47, `atol` 34, `xtol` 12, `ftol` 25, `gradTol` 45, `eps` 77, `epsilon` 112, `threshold` 171, `stepTol` 2, `xatol`, `epsabs`, `epsrel`. Meaning differs: `cluster/kmeans.ts:158` `tol` is relative to the data variance, `mixture/gaussian.ts:228` `tol` is on the lower bound change                                                                      | `Tol { abs, rel }` struct; solver structs may add `x_tol`, `f_tol`, `g_tol` that mirror scipy and say so; `eps` only for floor constants; each default states what it is relative to                                                           |
| randomness                              | `key` 805, `seed` 101, `ctx` 41, `rng` 7, `random`, `generator`. Both at once: `rl/rollout.ts:283` `{ key?: Key; seed?: number }`; `fairness/inference.ts:~150` `options.key ?? makeKey(options.seed ?? 0)` (15 such lines); `optim/nsga2.ts:66` takes a mutable `Generator`                                                                                                                 | `Key` (immutable, counter-based) in every core API; `seed: u64` only in bindings, converted at the edge                                                                                                                                        |
| step size / damping / learning rate     | `damping` 59, `stepSize` 88, `learningRate` 157, `lr` 20, `eta` 71, `rate` 72, `alpha` 453 (L1/L2 penalty and step and significance)                                                                                                                                                                                                                                                         | `learning_rate` (gradient optimisers), `step_size` (samplers, integrators), `damping` in [0,1) (message and fixed-point relaxation), `penalty`/`l1_ratio` for regularisers, `significance` for tests; never `alpha` bare                       |
| optimiser option name                   | `optimiser` and `optimizer` both accepted at `probprog/variational/engines/svi.ts:362`; `pgm/structured/sequence-tagger.ts:346` `optimizer`; `pgm/structured/crf.ts:601` `method`; `embedding/knowledge-graph.ts:421` `solver`; `learn/kan.ts:125` `optimiser`                                                                                                                               | `solver` for a `SmoothProblem` solver slot; `optimiser` for a gradient transformation; one spelling (UK, the library's)                                                                                                                        |
| gradient clipping                       | `clipNorm` in `nn/training/fit.ts:53`, `learn/bases/trainer.ts:75`, `learn/kan-progressive.ts:90`, `svi.ts:363`; `maxGradNorm` in `agents/_on-policy-agent.ts:52`, `agents/value-based.ts:259`, `agents/policy-gradient.ts:266`, `agents/offline.ts:268`; three local `withClip` / `chainClip` wrappers (`agents/_common.ts:102`, `agents/_on-policy-agent.ts:75`, `nn/training/fit.ts:115`) | `clip_grad_norm`; one wrapper in `omai-opt`                                                                                                                                                                                                    |
| early stopping and convergence tests    | `nn/training/callbacks.ts:225` `earlyStopping` (patience over epochs), `optim/schedules.ts:623` `reduceOnPlateau`, `probprog/variational/engines/_monitor.ts` (moving average, `tol`, `patience`, `minSteps`), `optim/minimize/particle-swarm.ts:102` `patience`, `tune/pruners.ts` (10 uses)                                                                                                | one `StopRule` enum (`GradNorm`, `RelChange`, `Plateau{patience,min_delta}`, `Budget`) in `omai-opt`                                                                                                                                           |
| how a config is declared                | `Space` / `dict(...)` hyper-spaces (`linear/model.ts:283`); a plain `options` object (`mixture/gaussian.ts:228`); positional (`cluster/kmeans.ts:158` `lloydAlgorithm(x, init, {tol})`); `Partial<Hyper>` (`linear/model.ts:276`); slot values as `SpaceValue` (`optim/glm.ts:591 config: SpaceValue`)                                                                                       | one `struct` with `Default`, a builder, and a derive that emits the knob metadata (`Space`) for bindings and UIs; positional only for the mathematically primary inputs                                                                        |
| function of arrays against an estimator | `fit`/`predict` objects on the iterative base (152 `iterative` calls), functions of arrays (`kmeans`, `lars`), `*Algorithm` factories (772 exported), `defineEstimator` 44                                                                                                                                                                                                                   | one trait pair: `Stepper` (init, step, done) and `Estimator::fit -> Fitted`; a plain function is `run(stepper)`                                                                                                                                |
| two styles of iterative method          | registered `Algorithm` run by the trace runner (about 913 typed returns) against plain loops with options: about 55 files with `maxIter`-style options and no `Algorithm` (probprog 5, vision 4, optim 4, numerics 4, stats 3, sampling 3, pgm 3, learn 3, dynamics 3)                                                                                                                       | one style; loops are `run(stepper, budget)`; the trace is an optional observer                                                                                                                                                                 |
| result shape                            | `MinimizeResult` (`optim/minimize/objective.ts:314`, `status: RunStatus`), `RootResult` with `flag` strings (`numerics/roots`), `QpSolution.status` words (`optim/quadratic.ts:70`), `converged: boolean` (148), `SviReason`                                                                                                                                                                 | `Outcome<T> { value, status, iterations, evals, message }`; `converged()` a method                                                                                                                                                             |
| status vocabulary                       | `RunStatus` (`trace/events.ts:28`: completed, converged, diverged, stopped, failed) beside `OutcomeWord` (13 legacy words, `trace/events.ts:36-50`), ODE `success/event/failed`, `AnytimeStatus`, `SearchStatus` (solved, failure, cutoff, budget, `search/problem.ts:47`), `LocalStatus` (goal, local-optimum, frozen, budget, `search/local.ts:32`)                                        | `RunStatus` for numeric routines; domain verdicts (`SearchStatus`, `LpStatus`) allowed but must map to it by a `From` impl                                                                                                                     |
| errors                                  | one `OmaiError` with 9 codes (good); but 64 `convergence` throws against the documented rule (`trace/events.ts:8-10`: only bare-value routines may throw it), 17 plain `Error`/`TypeError`; `message-passing/core/errors.ts` own `ImproperMessageError`, `ParameterError`                                                                                                                    | one `Error` enum; `Err` only for invalid input or a bare-value routine; solvers return `Ok(Outcome)` with a status                                                                                                                             |
| intervals                               | `interval: [lo, hi]` (22), `lower`/`upper` (54, 53), `low`/`high` (28, 19), `ci`, `band`, `intervals`; `rl/evaluation.ts:45` `BootstrapEstimate extends Estimate` with a required `interval`                                                                                                                                                                                                 | `Interval { lo, hi }`; `Estimate { value, se, interval, level, method }` in `omai-core`                                                                                                                                                        |
| matrices                                | `Rows` (3 meanings), `Dense`, `DenseMatrix`, `MatrixView`, `number[][]` in 627 files, `Float64Array` plus `(n, p)` arguments (`stats/_linear.ts:21`), `Tensor`                                                                                                                                                                                                                               | `Mat<f64>` row-major owner plus `MatRef`; no `Vec<Vec<f64>>` in any public core signature                                                                                                                                                      |
| `number[]` or tensor                    | both accepted via `TensorLike`; migration notes "D-009: `eta` was a `Float64Array`" in `stats/fit.ts:246`; internal kernels on typed arrays; return types mixed                                                                                                                                                                                                                              | slices and views in, owned `Array` out; no `Tensor` type in core crates unless the AD design needs one                                                                                                                                         |
| scalar against vectorised kernels       | `numerics/geometry/distances.ts:194` (tensor switch) and `:392` (scalar switch) of the same metrics; `numerics/special` scalar kernels private beside tensor primitives                                                                                                                                                                                                                      | scalar `f64` function first; vector and AD layers generated or thin                                                                                                                                                                            |
| naming collisions                       | see X33                                                                                                                                                                                                                                                                                                                                                                                      | prefix by crate, never re-export two `sinkhorn`s at one level                                                                                                                                                                                  |
| tests                                   | 2,075 test files; golden fixtures from Python oracle; `foo.test.ts`, `foo.golden.test.ts`, `foo.property.test.ts`                                                                                                                                                                                                                                                                            | keep: unit, golden and property per module; shared fixtures in `omai-testkit`                                                                                                                                                                  |

---

## 4. Ownership map for the Rust workspace

One crate per capability. "Must not" lists what the other crates must NOT implement. Crate names are a proposal (prefix `omai-`).

| capability                                                                                                                                                    | owner crate                             | other crates must NOT implement                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | ----------------------------------------------------------------------------------------- |
| errors, status, `Tol`, `Interval`, `Estimate`, `Outcome`, constants (`LOG_2PI`, `EPS`)                                                                        | `core`                                  | their own status enums, error types, `1e-12` floors, `ln(2 pi)`                           |
| dense and sparse matrix types, BLAS-like kernels, Cholesky, LU, QR, SVD, eigen, solve, inverse, logdet, `lstsq`, ridge, pinv, SPD policy                      | `linalg`                                | local `solve`/`inv`/`logdet`/`matvec`/`transpose`, hand Cholesky, normal-equation solvers |
| scalar special functions (`erf`, `ndtr`, `ndtri`, `lgamma`, `digamma`, `lbeta`, incomplete gamma and beta, `sigmoid`, `log1p_exp`, `logsumexp`, `softmax`)    | `special`                               | `norm_cdf`, `sigmoid`, `logsumexp`, `lgamma` copies; A&S approximations                   |
| quadrature: Gauss rules (incl. probabilists' Hermite), adaptive GK, tanh-sinh, trapezoid and Simpson, tilted-moment integrator with window profiles, cubature | `quad`                                  | any `gauss_hermite` rescale, trapezoid, panelled grid, zoom loop                          |
| root finding, scalar and system                                                                                                                               | `roots`                                 | bisection, secant, Brent, damped Newton loops                                             |
| optimisers, line searches, schedules, clipping, stop rules, `SmoothProblem` solver slot, `minimizer`, QP, LP, global optimisers                               | `opt`                                   | backtracking, Armijo, step halving, Adam loops, patience counters, `clip_grad_norm`       |
| random keys, Philox, normal/gamma/beta/categorical/permutation samplers, hash functions                                                                       | `rand`                                  | Box-Muller, own LCG or xorshift, FNV/murmur mixers, alias tables                          |
| distributions, exponential family, conjugacy table, divergences (closed forms), bijectors, deviance                                                           | `dist`                                  | per-model log densities, KL of Gaussians, conjugate updates, deviance formulas            |
| Gaussian algebra (canonical and moment forms), Kalman predict/update/RTS, Gaussian conditioning                                                               | `gauss`                                 | any second Gaussian factor type, Kalman step, conditioning by `inv(K)`                    |
| message passing, EP, VMP, BP, tilted moments, factor graph                                                                                                    | `mp`                                    | a second EP; own probit tilt; own cavity or damping loops                                 |
| descriptive statistics, quantile, median, rank, histogram and binning, KDE, ACF, resampling (bootstrap, permutation, jackknife), tests, effect sizes          | `stats`                                 | `quantile`, `median`, `rank`, `bin`, `acf`, bootstrap loops                               |
| information measures (entropy, MI, KL from tables, Wasserstein-1D, estimators)                                                                                | `info`                                  | entropy of counts, MI from counts                                                         |
| distances and kernels (pairwise, Gram, kernel algebra)                                                                                                        | `geometry` (distances), `kernel` (Gram) | squared-distance loops, RBF Gram builders                                                 |
| interpolation, splines, B-spline bases, difference penalties, FFT, convolution, polynomials                                                                   | `interp`, `fourier`                     | Cox-de Boor, difference matrices, `fft` wrappers                                          |
| graphs, union-find, heaps, shortest paths, MST, max-flow, matching, cliques, hull (geometry)                                                                  | `graph`, `geometry`                     | `find/union`, priority queues, Dijkstra, Kruskal, Viterbi (in `pgm`)                      |
| MCMC, SMC, resampling, importance sampling, diagnostics (ESS, R-hat)                                                                                          | `mc`                                    | resampling schemes, HMC/NUTS, ESS formulas                                                |
| state-space models: HMM (forward-backward, Viterbi, Baum-Welch), particle filters, changepoint                                                                | `ssm` (uses `gauss`, `mc`)              | own forward-backward, own Viterbi, own particle resampler                                 |
| linear models, GLM family and link, GAM, penalised regression, survival                                                                                       | `linear`                                | IRLS and logistic Newton loops                                                            |
| trees, ensembles, rules                                                                                                                                       | `trees`                                 | impurity functions, split search                                                          |
| mixtures and EM, clustering, decomposition (PCA, FA, ICA, NMF)                                                                                                | `mixture`, `cluster`, `decomp`          | GMM EM; k-means; SVD-based PCA                                                            |
| neural networks and AD                                                                                                                                        | `nn`, `ad`                              | training loops (use `opt`), optimiser state handling                                      |
| search, logic, symbolic, games                                                                                                                                | `search`, `logic`, `symbolic`, `games`  | graph algorithms, heaps, quadrature                                                       |
| test oracles, reference grids, data builders, golden loaders                                                                                                  | `testkit` (dev-dependency only)         | nothing in production may import it                                                       |
| Python and WASM bindings                                                                                                                                      | `py`, `wasm`                            | any numerics; only marshalling and the knob metadata                                      |

---

## 5. Rules that keep a Rust workspace free of redundancy

**5.1 Dependency rules**
1. The crate graph is a DAG enforced by `cargo-deny` plus a layers file (port of `scripts/layers-rules.ts`: foundation, machinery,
   constructed tiers; exceptions listed with a reason and only allowed to shrink, like `FILE_CYCLE_ALLOWLIST`).
2. The shared-kernel list is closed: `core`, `special`, `linalg`, `quad`, `roots`, `rand`, `stats`, `dist`, `gauss`, `opt`,
   `graph`, `geometry`. A crate above them may depend on any of them; they may not depend upward. This removes the
   layering excuses seen in X03 (`random`, `base`), X13 (`information` under `stats`).
3. Bindings crates depend only on one `api` crate (config structs and the knob metadata derive). No numerics in `py` or `wasm`.
4. `testkit` is a `dev-dependency` only; independent oracles (the probprog grids, X05) live there and may duplicate production code on purpose.

**5.2 A registry: `ownership.toml`**

```toml
[capability.gaussian_expectation]
owner  = "quad"
names  = ["gauss_hermite_normal", "normal_expectation", "tilted_moments"]
deny   = ["gauss_hermite\\(.*sqrt\\(2", "fn (trapezoid|trapz)\\b"]

[capability.spd_solve]
owner  = "linalg"
names  = ["spd_solve", "spd_inverse", "spd_logdet", "cholesky"]
deny   = ["fn (inv_spd|inverse_spd|solve_spd|choleskyLower|chol_in_place)\\b"]

[capability.logistic]
owner  = "special"
names  = ["sigmoid", "log1p_exp", "logit", "logsumexp", "softmax"]
deny   = ["1\\.0 / \\(1\\.0 \\+ \\(-.*\\)\\.exp\\(\\)\\)"]
```

CI check (`cargo xtask check-ownership`): fails when a `deny` pattern matches outside the owner crate, when a public item in
an owner crate has no entry in a capability, or when a capability lists a name that does not exist. It is the Rust version
of `scripts/banned.ts` and `scripts/type-definitions.ts`, which already work in this repo (both reject by pattern and keep a
table with one home per name). No exemption comments: an exception is a line in `ownership.toml` with an expiry date.

**5.3 One lint or CI check per rule**

| rule                                   | check                                                                                                                                                                                                               |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| no second copy of a kernel             | `xtask check-ownership` as above; plus a clone detector (token-based, for example `jscpd` with a 50-token threshold across crates) run in CI, reported not blocking at first                                        |
| no `Vec<Vec<f64>>` in public core APIs | scan `cargo public-api` output of the core crates and fail on `Vec<Vec<f64>>`, `Vec<f64>` returns from kernels that have a matrix or view type                                                                      |
| one name per knob                      | a derive macro `Knobs` for all option structs; a test reflects every struct and fails on a field named outside the allow-list (`max_iter`, `max_evals`, `tol`, `key`, `learning_rate`, `step_size`, `damping`, ...) |
| one status vocabulary                  | functions returning `Outcome` only; a clippy-style lint on `-> Result<_, Error::Convergence>` from kernels that have an `Outcome`                                                                                   |
| one iterative style                    | solvers implement `Stepper`; a test enumerates registered steppers and checks the runner reproduces them (as `session` does in this repo)                                                                           |
| no hidden randomness                   | `deny(clippy::disallowed_methods)` for `rand::thread_rng`, `SystemTime`, `Instant` in kernel crates (already in `scripts/banned.ts` for TS)                                                                         |
| no local helpers                       | `clippy.toml` `disallowed-names` and the `ownership.toml` `deny` list; helper modules named `_util`, `_dense`, `_linear` are forbidden in non-kernel crates by a file-name rule                                     |
| bindings are thin                      | a lint that bindings crates have no `fn` with a loop over data (heuristic) or dependencies other than `api`                                                                                                         |

**5.4 Where new code goes (decision flow)**
1. Search first: `rg` the capability in `ownership.toml`; if present, use it and extend the owner if a feature is missing (add the feature to the owner in the same change, never beside the caller).
2. If it is a scalar formula used in two crates or more, it goes to `special`, `stats` or `core`.
3. If it is a linear-algebra step that takes a matrix, it goes to `linalg`.
4. If it integrates, finds a root, minimises along a line, or tests convergence, it goes to `quad`, `roots` or `opt`.
5. If it is a model-specific closed form (one distribution, one estimator), it stays in that model's crate and calls the kernels.
6. If it is an independent reference for a test, it goes to `testkit` and is never imported by production code.
7. A new capability needs a new `ownership.toml` entry in the same change, and the review checks it (as `docs/structure.md` requires: "if something has no home, update the document in the same change").

**5.5 Process**
- Port in the order of the kernel list, so every later crate finds the owner already present (the repo's own order in `docs/structure.md` section 12 does the same).
- Port a copy-family by first writing the owner with the union of the copies' features (X02: weights, ridge, three methods, covariances), then the golden tests of each former copy as tests of the owner.
- Do not port the unused abstractions (X17), the legacy status words (X30), or the tensor-to-array adapters (X27).
- Keep the intentional twins explicit in one table in `docs` (scalar and AD form, X24, X25) and generate the second form from the first where possible.

---

## 6. What could not be examined

- Not read in full: about 2,400 non-test source files and 777k lines. Findings come from name, signature and pattern searches
  over all files, plus a read of both sides for the items marked `verified`. Domains not audited for internal duplicates:
  `logic`, `symbolic`, `text`, `vision`, `signal`, `foundations`, `graphics`, `games`, `agents` (beyond the loops in X17),
  `fields`, `environments`, `embedding`, `patterns`, `rules`, `anomaly`.
- `suspected` items: X07 (partly), X08 (two), X21 (`pgm/triangulation.ts:553`), X23, parts of X31.
- Numerical equivalence of the copies was not tested (accuracy, tails, tie handling). Several copies differ on purpose (sklearn,
  statsmodels, scipy parity; AD forms). Before deleting a copy in the port, run both against the golden fixtures.
- Line estimates are `wc -l` sums and judgement, not a clone-detector measurement. A token-based clone detector would give a
  better figure for X01, X09, X10 and the `rowsOf` family.
- `render`, `meta`, `apps/*`, the Python oracle (`oracle/`) and `examples/` were not examined. The oracle's own redundancy
  (copied reference code between cases) could matter for the port's fixtures.
- The AD design is the largest open question for the ownership map: the TypeScript library makes every numeric routine
  differentiable, which is why scalar and tensor forms coexist (`numerics/special`, `numerics/geometry/distances.ts`,
  `nn/additive/bspline.ts`). The map above assumes the Rust core is scalar-first with generic `Real` types; if the port keeps
  a tensor-with-tape design, `special`, `geometry` and `interp` keep two layers.
- `docs/algorithm-gaps.md` and `docs/probprog/review-*.md` were read only in the sections on duplicates. Items D2, D8 and D14 were
  not re-checked beyond the existence of both names.
- Not duplicated although the owner might expect it: see the table at the end of section 1.
