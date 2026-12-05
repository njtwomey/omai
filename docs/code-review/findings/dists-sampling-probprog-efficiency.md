# Review: distributions, samplers and the inference engines, efficiency

Where the distributions (`dists`, `random`), the statistics (`stats`), the samplers (`sampling`), the probabilistic programs and their
engines (`probprog`, `message-passing`) and the graphical models (`pgm`) spend time or memory they do not need to, and where
their design makes the code built on them slower than it should be. Read-only: no source changed. It builds on
`docs/perf/core-efficiency-audit.md`, the three core reviews in `docs/code-review/findings/core-*-efficiency.md` and the decisions of
2026-11-28 in `docs/code-review/decisions.md`, and does not repeat them; the earlier correctness reviews
(`docs/core-random-dists-review.md`, `docs/code-review/findings/dists-stats-metrics.md`) and the EP performance baseline
(`docs/probprog/ep-perf.md`, `ep-perf-tensor-study.md`) are cited where one of their items still costs time.

Scope. The first paragraph of the brief named the optimisers and learners by a template slip; the area is the one in its title:
`dists` (distributions, families, bijectors, divergences), `random`, `stats`, `sampling`, `probprog`, `message-passing` and `pgm`. The
optimisers and learners are another agent's review.

## How it was measured

Node 24.22 on macOS (Apple silicon), the engine source run directly (`node --conditions=source --experimental-transform-types`),
source at f97e5fcdf (main after the matrix-equation merge). Each figure is the median of single calls after a warm-up of a
quarter of the budget (0.3 to 2.5 s a workload); profiles with `node --cpu-prof` at 250 us, counting only the samples under the
workload's own call. The machine was shared (load average 11 to 17 throughout), so single figures carry 20 to 40% noise;
before-and-after pairs were measured back to back in one process, and ratios are quoted where a figure is the point. The EP runs
went through the shared lock. Prototypes of fixes were written in the scratchpad and compared with the library's own output
(largest absolute or relative difference given where the fix is expected to move the last bits); where a gain is stated for a fix
that was not prototyped it is reasoned from the profile or from a measured neighbour, and says so. Sizes were kept small; no process
above about 800 MB resident, most below 300 MB. Profiles under `--experimental-transform-types` report shifted line numbers; the lines
below were read from the source.

## 1. Summary

The sampling and distribution layers are in better shape than the older reviews left them. The large items of
`dists-stats-metrics.md` and of the audit are gone: drawing from the gamma family is 25 times faster (F12: 1,040 ms to 41 ms for 1e5
gamma draws; beta 81 ms, Poisson 51 ms, binomial 72 ms), HMC and NUTS on a plain-number target take 1.8 us a leapfrog step (the audit
measured 16 ms for 200 NUTS iterations and finds 3.3 ms now), the autocovariance behind R-hat and ESS is an FFT, the discrete
graphical-model routines (variable elimination, belief propagation, junction tree, Gibbs, structure learning, Baum-Welch) run in
microseconds to milliseconds at the sizes that matter, and the construction of a model for expectation propagation is cheap (worst of
the 27 benchmark models: 29 ms). What remains is of three kinds: algorithms with a bad exponent that few callers meet but that
cannot be used when they do, a fixed per-call cost in the distribution layer that every model density pays, and a handful of
kernels that are 5 to 10 times slower than a direct form.

The five things that matter most:
1. **Four algorithms scale with the wrong exponent.** `ldsPosterior` (the linear dynamical system's smoothing posterior) builds the dense
   joint of all time steps: T = 100 takes 282 ms, T = 200 1.9 s, T = 400 15.5 s and 790 MB, where the Kalman filter and RTS smoother
   already in `dynamics/filtering` do T = 400 in 49 ms (DS-1). The default smoothing spline (`stats`, over `numerics/interpolate`) solves a
   dense n x n system for each of about 35 penalties: n = 200 takes 0.95 s, n = 500 9.6 s (DS-2). The EP engine forms the belief of a
   variable by summing all its messages, twice per update, so a variable with N observation factors costs N^2 per sweep: 6 us an
   update at 250 factors, 114 us at 8,000 (DS-3). Hoeffding's D test does an O(n^2) pass per permutation: 2.05 s at n = 500 (DS-9).
2. **Every distribution's `logProb`, `cdf` and `ppf` wraps the family's formula in NaN and infinity guards** (four extra tensor
   operations on the five of the normal density): `normal.logProb` costs 10.7 us against 2.3 us for its own expression on a scalar,
   61 against 15 us on 1,000 values (DS-4). Every model density, gradient and sampler step pays this, and it is the same on
   every observed value, where the guard can never fire.
3. **The posterior summary draws 4,000 joint samples of every site as soon as one site has no quantile function** (a Dirichlet
   marginal: 51 sites, 44 ms against 1.5 ms), and the quantiles it reports for that site are then Monte Carlo ones (DS-6).
4. **`trigamma` goes through the general Hurwitz zeta code**: 204 ns against 19 ns for a dedicated kernel that agrees to 6e-16. The
   Dirichlet, beta and gamma projections of EP call it in a Newton loop for every message; on the changepoint program 22% of the run is
   in it (DS-5).
5. **Ranking and sorting are done with comparator sorts of index arrays in about 10 places of this area** (R-hat and ESS, Pareto k,
   the rank-based tests), 2 to 4 times slower than the library's own stable argsort, and `summary` rank-normalises the same split
   draws three times per parameter (DS-7).

Already good (details in section 4): the kernels of `sampling`, the discrete `pgm` inference, Gaussian Markov random fields,
the closed-form families' sampling and log densities per element, the FFT diagnostics, the EP operator timings recorded in
`ep-perf.md`, the Gauss rules (cached since the special-functions merge), the model compiler.

## 2. Findings

Ranked by the gain on realistic callers times the ease of the fix. IDs are `DS-` (distributions, sampling, probabilistic programs,
efficiency). "Last bits" means results can change in the last digits, at the tolerances of the fixtures; the decision of
2026-11-28 accepts that class where the tiers hold. "Core underneath" marks a finding whose file is in the core.

| #   | ID    | Finding                                                                                                                                            | Where                                                                                                                         | Measured                                                                                 | Effort          | Risk                                      |
| --- | ----- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | --------------- | ----------------------------------------- |
| 1   | DS-1  | The LDS smoothing posterior conditions the dense unrolled joint: O((T m)^3) time, O(T^2) memory                                                    | `pgm/models/state-space.ts:397-419`, `pgm/models/linear-gaussian.ts:161-173`                                                  | T = 400: 15.5 s and 790 MB; existing Kalman + RTS: 49 ms                                 | small           | last bits; a convention to map            |
| 2   | DS-2  | Smoothing spline: dense penalty matrix and a dense solve for each of about 35 penalties (core underneath)                                          | `numerics/interpolate/smoothing.ts:98-150`; `stats/smoothing/smoothers.ts:419-437`                                            | n = 500: 9.6 s; n = 200: 0.95 s; fixed penalty n = 500: 0.59 s                           | medium          | last bits                                 |
| 3   | DS-3  | EP belief of a variable summed over all its edges twice per update                                                                                 | `message-passing/engine/cavity.ts:7-27`, `_cavities.ts:16-33`, `_arguments.ts:86`, `_update.ts:144`                           | N factors on one variable: 6 us an update at 250, 114 us at 8,000; 100% of the run       | medium          | none (one pass) / last bits (running sum) |
| 4   | DS-4  | NaN and infinity guards around every `logProb`, `cdf`, `ppf`: four extra operations                                                                | `dists/distribution.ts:176-215`                                                                                               | normal `logProb` 4.1 to 4.7x its expression; SVI step 28% in `maskedLogProb`             | small           | none                                      |
| 5   | DS-5  | `trigamma` by the general Hurwitz code (core underneath)                                                                                           | `numerics/special/_kernels.ts:486-640`, `message-passing/numerics/_scalar.ts:28`                                              | 204 ns against 19 ns; 22% of the changepoint EP run                                      | small           | last bits (6e-16)                         |
| 6   | DS-6  | Posterior summaries fall back to 4,000 joint draws of every site                                                                                   | `probprog/posterior.ts:202-265`                                                                                               | 44 ms against 1.5 ms; 636 ms of a 3.3 s EP run                                           | small           | the reported quantiles                    |
| 7   | DS-7  | Comparator sorts of index arrays for ranks; the same rank-normalisation three times in `summary`; Pareto k sorts all n                             | `stats/_ranks.ts:9`, `sampling/diagnostics/_draws.ts:46-69`, `sampling/importance.ts:285-306`, `convergence.ts:86-95,237-239` | ranks 2 to 3.7x; `paretoKHat` 1e5: 95 ms; ranks and `ndtri` 35% of the `summary` profile | small to medium | none                                      |
| 8   | DS-8  | A distribution used as a prior costs 7 to 22 us a point in the single-point samplers                                                               | `sampling/target.ts:403-419`; callers `nested.ts:332`, `smc.ts:367`, `evidence.ts:139,280`                                    | nested sampling 5.3 us an evaluation, 68% the prior                                      | medium          | an interface addition                     |
| 9   | DS-9  | Hoeffding's D: O(n^2) per permutation and a re-ranking of y each time                                                                              | `stats/tests/independence.ts:71-112`                                                                                          | n = 500, 999 permutations: 2.05 s                                                        | medium          | none                                      |
| 10  | DS-10 | Gaussian KDE evaluation allocates an array and takes a logarithm per pair                                                                          | `stats/density.ts:281-332`                                                                                                    | 40 ns a pair; 5,000 x 5,000 1.08 s                                                       | small           | none to last bits                         |
| 11  | DS-11 | Bootstrap indices through `categorical` (cumulative sum and binary search per draw); `choice` without replacement is O(n)                          | `random/permutation.ts:81-126`, `random/discrete.ts:105-125`                                                                  | bootstrap n = 1,000: 66% in index drawing                                                | small           | the draw streams (likely none)            |
| 12  | DS-12 | `forwardFilter` takes K^2 logarithms a step; `forwardBackward` always builds the T x K x K pairwise array; the `log` method is 4.4x the scaled one | `pgm/inference/chain.ts:136-312`                                                                                              | filter T = 1,000, K = 20: 14.5 to 25 ms, 10 to 13 hoisted                                | small           | none (hoist) / last bits (scaled)         |
| 13  | DS-13 | The SVI divergence monitor sorts tensors every step                                                                                                | `probprog/variational/engines/_monitor.ts:102-130`                                                                            | 4.7% of a step                                                                           | small           | none                                      |
| 14  | DS-14 | `median` and `quantile` sort the whole sample; bandwidth cross-validation builds n x n tensors 80 times; `runningMedian` sorts each window         | `stats/quantiles.ts:135-157`, `stats/density.ts:127-176`, `stats/smoothing/smoothers.ts:400`                                  | median 1e5: 10.7 ms; CV n = 500: 0.5 s                                                   | small           | none                                      |
| 15  | DS-15 | Compound count families draw one scalar tensor per element                                                                                         | `dists/discrete/counts.ts:203,265`, `dists/_sampling.ts`                                                                      | beta-binomial 3.0 us a draw; negative binomial 1.2 us                                    | small           | the draw streams                          |

### DS-1. The linear dynamical system's smoothing posterior is cubic in the length

- **Where.** `ldsPosterior` (`pgm/models/state-space.ts:397-419`) unrolls the system into a linear-Gaussian network and calls
  `linearGaussianPosterior` (`pgm/models/linear-gaussian.ts:161-173`), which multiplies every conditional into one dense joint
  (`gaussianProduct` in a loop, growing every time), conditions on the observations and marginalises the rest. The doc comment calls
  it "what the Kalman smoother computes recursively".
- **Evidence.** A two-state system observed in one dimension: T = 25: 24 ms; 50: 82 ms; 100: 282 ms; 200: 1.92 s; 400: 15.5 s, with
  the resident size 331 MB at T = 200 and 788 MB at 400 (270 MB before the first call). The filter and smoother that exist in `dynamics/filtering/kalman.ts`
  (`kalmanFilter` at :310, `rtsSmoother` at :358) take 35 ms at T = 100, 49 ms at 400 and 167 ms at 2,000 on the same system.
- **Who pays.** Any use of `ldsPosterior` beyond a few dozen steps; `pgm/causal/interventions.ts:182` uses the same joint for
  linear-Gaussian networks (dense by nature, but also without an elimination order).
- **Fix.** Compute the smoothing posterior with the existing filter and RTS smoother (map the initial-state convention: here x_0 has
  the prior and y_0 observes it; the filter's x0 is the state before the first step) and keep the dense route as the oracle that the
  test compares against at small T. Whether `pgm` may import `dynamics` is a `make layers` question; if not, a chain Gaussian
  elimination in time order inside `pgm` is the same work (O(T n^3)). A general fix for `linearGaussianPosterior` is Gaussian variable
  elimination in a min-fill order, which is what the discrete `elimination.ts` already does.
- **Gain.** 300x at T = 400 (15.5 s to 49 ms), linear instead of cubic, no 790 MB. **Risk.** Last bits (another algorithm; the
  covariances agree to rounding). **Effort.** Small to medium.

### DS-2. The default smoothing spline solves a dense system per candidate penalty (core underneath)

- **Where.** `makeSmoothingSpline` (`numerics/interpolate/smoothing.ts:68-150`) forms Q R^-1 Q^T as an n x n matrix (:98), and `score`
  (:111) calls `smoother` (:99), which builds W + lam K and solves it against the n x n matrix W, for each of about 35 golden-section
  steps (:125-150); `smoothingSpline` with a target `df` (`stats/smoothing/smoothers.ts:419-437`) repeats the whole function in a Brent
  loop. Reinsch's method is banded: the system is pentadiagonal.
- **Evidence.** `smoothingSpline` (GCV): n = 200: 954 ms; n = 500: 9.58 s. With a fixed penalty: n = 200: 43 ms; n = 500: 591 ms
  (forming K, one solve and the fit; the search makes about 38 evaluations of the solve, 250 ms each, which is the 9.6 s; the profile is `triangularKernel` 20%, `luKernel` 7%, the matrix products). Neither the
  numerics review nor the audit mentions it (`numerics.md` lists only its argument type).
- **Who pays.** `stats.smoothing.smoothingSpline`; the 'GCV' default is what a caller who gives no penalty gets.
- **Fix.** O(n) per penalty by a banded Cholesky of W + lam Q R^-1 Q^T written as the pentadiagonal system of Reinsch (scipy's
  `make_smoothing_spline` does this), with the trace of the smoother from the banded inverse elements (Hutchinson and de Hoog) for the
  GCV score and the degrees of freedom; the spline is then interpolated from the fitted values as now. The interp agent has a banded
  collocation item open in the same folder; coordinate the file.
- **Gain.** At n = 500 from 9.6 s to a few ms (three orders of magnitude); the exponent goes from 3 to 1. **Risk.** Last bits (the
  fixtures compare with scipy within the direct-linear-algebra tier). **Effort.** Medium.

### DS-3. The EP belief of a variable is summed over all its edges, twice per update

- **Where.** For every factor update `argsOf` (`message-passing/engine/_arguments.ts:86`) calls `beliefOf` (`cavity.ts:7-27`) for each
  port, which adds the messages of every edge of the variable; `resolve` (`_update.ts:144`) then calls `beliefWithout`
  (`_cavities.ts:16-33`), a second pass over the same edges, to check that the new belief is proper. The comments say the loop is
  written to keep "the same additions in the same order" as the fold of `product`: results are bit-for-bit what they were, and the
  cost is O(degree) per update, so O(degree^2) per sweep for one variable.
- **Evidence.** A variable with N Gaussian observation factors (a star: one shared mean, built with `gaussianPrior` and the `gaussian`
  operator as the Gaussian tree of `engine/engine.test.ts` is), two serial sweeps, best of three: N = 250: 3.1 ms (6.2 us an update); 500: 10.6 ms; 1,000: 67.7 ms; 2,000: 170 ms; 4,000: 530 ms; 8,000:
  1.82 s (114 us an update). A profile at N = 4,000: `beliefOf` 172 ms and `beliefWithout` 166 ms of 350 ms, nothing else above 2 ms.
  In the changepoint program `beliefOf` is 7.0% of the profile (the largest single self time of the engine).
- **Who pays.** Every EP and VMP run in which one variable has many factors: hierarchical models with a shared hyperparameter and
  scalar observation sites (radon, eight schools at scale, the item-response and rating programs), and the plate programs of the site.
  The operator costs recorded in `ep-perf.md` do not show it because those items have degrees of tens.
- **Fix.** Two steps. (a) Bit-identical: one loop over the edges that builds the belief and the belief without the factor's own
  edge together (each accumulator keeps its own order), half the cost. (b) A running sum per additive variable, kept in the state and
  updated when a message is written (the cavity is then the belief minus the message, O(1)): the standard EP implementation. It
  changes the last bits (a sum in another association) and needs the state to carry the sums, which interacts with the open design
  note on the EP message store with structural sharing (`docs/design`, agent d2n7o4); the checkpoint format would hold or recompute them.
- **Gain.** (a) 2x at every degree above about 100. (b) The exponent goes from 2 to 1: at N = 8,000 about 100x (1.8 s to about 20 ms
  for the sums' share). **Risk.** (a) none; (b) last bits of every EP result, the bit-level digest moves and is re-baselined (the
  tolerant level, 1e-9, holds). **Effort.** (a) small; (b) medium.

### DS-4. Every distribution function pays four guard operations

- **Where.** `defineDistribution` (`dists/distribution.ts:176-215`) wraps the family's expression: `logProb` is
  `keep(x, where(isfinite(x), spec.logProb(x), -inf))`, with `keep` = `where(isnan(x), NaN, out)` (an extra `any` reduction for event
  distributions); `cdf`, `sf`, `logCdf`, `logSf`, `ppf` and `isf` do the same through `keep` and `limit`. For the normal density the family's
  own expression is five tensor operations (`sub`, `div`, `normalLogPdf`, `log`, `sub`); the wrapper adds `isfinite`, `where`, `isnan`, `where`.
- **Evidence.** Against an exact replica of the normal's expression (checked equal, difference 0): scalar 10.7 us against 2.3 us
  (4.7x), 1,000 values 61.2 against 14.8 us (4.1x), a gradient in the location over 1,000 values (construction inside) 100 against
  47 us (2.1x). The two guard pairs alone cost 14 us each at 1,000 values (`isnan` and `where` measured separately). In an SVI step on
  a 200-row logistic regression, `maskedLogProb` is 28% of the step and `where` 12.5%. In a nested-sampling run `keep` (with its `nanIn`) is
  23% of the time.
- **Who pays.** Every model density: the `probprog` sites (so NUTS, SVI, Laplace, importance and EP's grid routes), the samplers that
  take a distribution as a target or a prior (DS-8), the divergences, the GLM families.
- **Fix.** The guards act only on non-finite inputs, and for an observed value the input is concrete: when `concreteFlat(x)` (already
  imported in this file) shows every entry finite, call the family's expression directly; for a traced or non-finite input keep
  the present path (so NaN in gives NaN out, and the gradient is unchanged: the `where` passes the cotangent to the finite branch).
  Optionally a fused guard primitive for the traced case, and the parameter-only terms (`log(sigma)` of the normal, similar in other
  families) memoised once per distribution object.
- **Gain.** `logProb` of observed data 2 to 4x; about 10 to 15% on an SVI or NUTS step whose density is mostly `observe` sites.
  **Risk.** None for finite inputs (the guards are the identity there; the contract tests for NaN keep covering the slow path).
  **Effort.** Small.

### DS-5. `trigamma` runs the general Hurwitz zeta code (core underneath)

- **Where.** `trigammaOf` (`message-passing/numerics/_scalar.ts:28`) is `polygamma(1, x)`, which recurs to x >= 1 and then evaluates
  `hurwitzParts(2, x)` (`numerics/special/_kernels.ts:486` and :617-640), an Euler-Maclaurin sum with a power per term. The tensor
  `digamma`'s derivative rule (`numerics/special/gamma.ts:14`) and every Hessian through `lgamma` call the same code.
- **Evidence.** 1,000 values from 0.3 to 70: `polygamma(1, x)` 204 us (204 ns a value); a prototype with the recurrence to y >= 10 and
  the asymptotic series (the structure of the kernel's own `digamma`) 19 us, the same as `digamma`; largest relative difference over
  the 1,000 values 5.9e-16. `dirichletShapesFromLogMeans` (`message-passing/core/families.ts:257-295`) takes 11.6 us for two entries
  and 17.8 us for three; it makes up to 60 Newton steps with three or four `trigamma` calls each. On the changepoint EP program
  (3.3 s) `dirichletShapesFromLogMeans` is 868 ms inclusive (22%), of which `polygamma` 729 ms. The gamma shape Newton loop
  (`families.ts:191`) and the window profiles (`message-passing/numerics/_windows.ts:66,84,128,147`) call it too.
- **Who pays.** Every EP run with beta, gamma or Dirichlet messages: the discrete-gate and mixture programs, stick-breaking, the
  Student-t and negative-binomial atoms; and the autodiff of every gamma-family density.
- **Fix.** A dedicated `trigamma` kernel in `numerics/special/_kernels.ts` (recurrence, then 1/y + 1/(2 y^2) + sum B_2k / y^(2k+1)),
  with `polygamma(1, x)` routed to it; reflection for negative x as `digamma` has.
- **Gain.** 10x on the call; about 1.2x on EP runs with Dirichlet projections (the changepoint run: 729 ms to about 70).
  **Risk.** Last bits (6e-16); EP digests with probit or Dirichlet items move at the bit level only. **Effort.** Small.

### DS-6. A posterior summary draws 4,000 joint samples of every site when one lacks a quantile function

- **Where.** `definePosterior` (`probprog/posterior.ts:177`): `quantiles` (:237) uses the marginal's `ppf` and falls back to draws when
  it throws; `drawsOf` (:206) then calls `monteCarlo()` (:202), which draws `monteCarloDraws` (default 4,000) of **every** site, by
  `foldIn(key, i)` per marginal. A Dirichlet marginal has no `ppf` ("ppf is not available"), although each coordinate is a beta.
  `covered` (:259) can trigger the same draw.
- **Evidence.** A posterior of 50 normal marginals and one Dirichlet: `summary()` 44.4 ms; without the Dirichlet 1.5 ms (30x). On the
  changepoint program the summary is 636 ms (8.4%) of a run whose EP session takes 3.3 s, 512 ms of it in `Distribution.sample`.
- **Who pays.** The posterior JSON a page plots while a method runs (`probprog/inference/_support.ts:118`), `Posterior.summary` of every
  EP and VI posterior with a Dirichlet or categorical site, and any large vector site next to one.
- **Fix.** Draw per site, lazily, with the same key per site (`foldIn(key, i)` with i the site's index: the draws are the ones drawn
  today); give Dirichlet marginals exact per-coordinate quantiles through the beta marginals.
- **Gain.** 30x on the example; the summary no longer scales with the other sites. **Risk.** The lazy draw changes no number; the
  exact Dirichlet quantiles replace Monte Carlo ones (the reported lower, median and upper of those coordinates move by the Monte
  Carlo error, about 1.6% of the spread at 4,000 draws): a change of results, so a decision. **Effort.** Small.

### DS-7. Ranks and tail fits sort index arrays with a comparator; `summary` ranks the same draws three times

- **Where.** The pattern `Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a] - x[b])` is in `stats/_ranks.ts:9` (every rank test,
  Spearman, Kendall, Mann-Whitney, Kruskal), `sampling/diagnostics/_draws.ts:46` (`averageRanks`, behind R-hat and bulk ESS),
  `sampling/importance.ts:285` (`order`, `paretoTail`), `stats/tests/two-sample.ts`, `multiple.ts`, `smoothing/smoothers.ts`, `bases.ts`,
  `robust.ts` and `correlation.ts`. The library has a stable merge argsort of an `Int32Array` (`tensor/_cpu/sort.ts:16-62`: "1e5 values
  35 ms, now about 10 ms"), which only the tensor `argsort` reaches. In `summary` (`diagnostics/reports.ts:67`) each parameter calls
  `rhat` (rank-normalises the split draws and their fold: two `zScale`, :86-88) and `ess` with the bulk method (a third `zScale` of the
  same split draws as the first, `convergence.ts:237-239`); `paretoKHat` (`importance.ts:416`) sorts all n values to fit a tail of about
  3 sqrt(n).
- **Evidence.** `ranksOf`: n = 1,000: 228 us, the tensor argsort alone 61 us; 1e4: 2.76 ms against 1.24; 1e5: 35 ms against 16.9
  (a typed-array value sort is 7.4 ms). A profile of `summary` over 4 x 1,000 x 10: `averageRanks` and its comparator 24%, `ndtri` 11%
  (68 ms a call); `rhat` on 4 x 25,000 draws 97 ms, `ess` 48 ms; `paretoKHat` on 1e5 weights 95 ms, 70 of it the comparator sort.
- **Who pays.** Every convergence report (`diagnose`, `summary`), the importance-sampling diagnostics, all rank-based tests and
  correlations, rank-normalised plots.
- **Fix.** A plain-array stable argsort in `base/numbers.ts` next to `argTopKOf` (move `sortIds` there; the tensor kernel imports it),
  used by the ten sites; in `summary` compute the rank-normalised split draws of a parameter once for `rhat` and bulk `ess`; in the Pareto
  tail fit take the largest m values by partial selection instead of sorting all n.
- **Gain.** Ranks 2 to 3x; `summary` and `diagnose` about 1.4x; `paretoKHat` at 1e5 about 20x. **Risk.** None (stable order with the
  index tie-break is the order the comparator gives). **Effort.** Small to medium (ten call sites).

### DS-8. A distribution used as a prior costs 7 to 22 us a point in the single-point samplers

- **Where.** `proposalFromDistribution` (`sampling/target.ts:403-419`) turns a distribution into a `ChainProposal`: `logProb` builds a
  tensor for one point and reads the result back; `logProbMany` is batched. Callers that evaluate one point at a time: `nested.ts:332`
  (every inner evaluation), `smc.ts:367` (every rejuvenation step), `evidence.ts:139` and :280 (bridge sampling, the Gaussian mixture
  proposal).
- **Evidence.** `logProb` of a five-dimensional MVN proposal 21.6 us; a scalar normal 7.4 us against 0.5 us for a closed form over five
  coordinates. Nested sampling (two dimensions, 100 live points, 36,656 evaluations): 5.3 us an evaluation, 68% of the run in the
  prior's `logProb` (the guards of DS-4 23%, the MVN's `mahalanobis` 37%). SMC with 500 particles in five dimensions: 76 ms a run.
- **Who pays.** `nestedSampler`, `smcSampler` and `annealedImportanceSampling` with a distribution prior, `bridgeSampling`, independence
  Metropolis.
- **Fix.** After DS-4, an optional flat log-density kernel on `Distribution` (set by the common families: independent normals and
  uniforms, the MVN through its Cholesky factor, built at construction), which `proposalFromDistribution` uses when present; or build
  these priors as `numericTarget`s in the samplers' own helpers.
- **Gain.** About 3x on nested sampling and the SMC moves with a distribution prior. **Risk.** An interface addition; values equal
  the tensor ones to the last bits. **Effort.** Medium.

### DS-9. Hoeffding's D is O(n^2) per permutation and ranks y again each time

- **Where.** `hoeffdingStatistic` (`stats/tests/independence.ts:71-97`) counts, for every i, the points below it in both coordinates
  with an inner loop over j, and calls `rankKernel` on both samples; `hoeffdingD` (:114) runs it for each of 999 permutations of y.
- **Evidence.** n = 500, 999 resamples: 2.05 s (2 ms a statistic). The distance-correlation test next to it precomputes its centred
  matrices and permutes indices: 2.9 ms at n = 500.
- **Fix.** The bivariate rank q_i is a dominance count: sort by x once, then for each permutation count with a Fenwick tree
  (O(n log n)) with the half weights for ties; the ranks of the permuted y are the permutation of the ranks of y (no re-sort).
- **Gain.** About 40x at n = 500 (250,000 pair visits to about 5,000 Fenwick steps a permutation). **Risk.** None (the counts are
  integers and halves, exact). **Effort.** Medium.

### DS-10. Gaussian KDE evaluation allocates per pair

- **Where.** `gaussianKde` (`stats/density.ts:281-332`): `mahalanobis` allocates a `Float64Array(d)` for each (point, observation) pair,
  `raw` (:293) allocates a `terms` array per point and takes `Math.log(w[i])` per pair, then a two-pass log-sum-exp.
- **Evidence.** 1,000 observations at 1,000 points: 41.9 ms (42 ns a pair); 5,000 x 5,000: 1.08 s. A profile attributes 29%
  to `raw` and 23% to `mahalanobis` themselves (the allocations show as time in these frames).
- **Fix.** Precompute the log weights once; a one-dimensional path with the scalar z = (x - x_i) / L and no allocation; fuse the
  maximum and the sum. **Gain.** About 3 to 4x. **Risk.** None to last bits (keep the summation order). **Effort.** Small.

### DS-11. Bootstrap indices go through `categorical`; `choice` without replacement is O(n)

- **Where.** `bootstrapIndices` (`random/permutation.ts:124`) is `choice(k, n, n)`, which with no weights builds `new Array(n).fill(1)`
  (:93) and calls `categorical` (`random/discrete.ts:105-125`): a cumulative sum of n ones, one uniform block and a binary search per
  draw through `ints`. `choice` with `replace: false` permutes all n and slices (R05 of the earlier review, still open).
- **Evidence.** `bootstrapIndices(1e4)` 1.33 ms against `randint` 0.35 ms; `choice(1e5, 10)` 3.1 ms (with or without replacement). A
  bootstrap of n = 1,000 with 2,000 resamples: 623 ms, 395 ms (66%) in `bootstrapIndices` (`ints` 184, `unitDoubles` 95, `cumulative` 90).
  Permutation, bootstrap, jackknife-after-bootstrap and the metrics' `bootstrapInterval` all draw this way.
- **Fix.** Uniform weights: index = floor(u n) from the same uniform block (the cumulative sum of ones is exact, so the binary search
  returns floor(u n) and the stream should be identical; confirm with a test over a few million draws); a partial Fisher-Yates (or
  Floyd's algorithm) for `size << n` without replacement.
- **Gain.** Bootstrap about 1.9x at n = 1,000; `choice` with a small size O(size). **Risk.** None expected for the bootstrap; the
  partial shuffle changes the streams of `choice` without replacement (a decision). **Effort.** Small.

### DS-12. The forward filter takes K^2 logarithms a step; forward-backward always builds the pairwise array

- **Where.** `forwardFilter` (`pgm/inference/chain.ts:275-312`) computes `prev.map(p => Math.log(p) + A[i][j])` inside the loop over j,
  so K^2 logarithms and K^2 exponentials a step and an array per cell. `scaledRecursions` (:136-211) builds `pairwise`, [T-1][K][K], and
  nested number arrays although most callers (the posteriors and the likelihood) never read it; `logRecursions` (:213-262) maps and
  reduces a fresh array per cell.
- **Evidence.** T = 1,000, K = 20: `forwardFilter` 14.5 to 25 ms against 14 to 15 ms for `forwardBackward` (scaled), which does more; a prototype
  that takes the logarithms once per step gives the same numbers (difference 0) in 10.3 to 13.3 ms against 14.5 to 25.4 ms for the library in
  three runs back to back (1.4 to 2.3x; the machine was loaded). `forwardBackward` with `method: 'log'`
  61 ms against 14 ms scaled (4.4x); K = 50, T = 200: filter 21 ms, F-B 14.6 ms. A 1,000 x 20 pairwise array is 400,000 numbers.
- **Fix.** Hoist the logarithms (bit-identical, 1.4 to 2.3x); run the filter in the scaled form as `forwardBackward` does (about 4 to 6x, reasoned from the
  forward pass being a third of the scaled forward-backward's work, not prototyped; last bits); an option to skip `pairwise` (a flag that
  Baum-Welch sets, since it needs the pairwise posteriors); typed arrays for the recursions.
- **Gain.** 1.4 to 2.3x on the filter by the hoist, 4 to 6x by the scaled form; forward-backward about 1.5x without `pairwise` (reasoned). **Risk.** None (hoist) / last bits (scaled filter).
  **Effort.** Small.

### DS-13. The SVI monitor sorts tensors every step

- **Where.** `blowsUp` (`variational/engines/_monitor.ts:130`) reads `recentCentre` (:114), whose `medianOf` (:102) is `sort` of a
  31-element tensor twice (the median and the median absolute deviation, with a `sub` and an `abs`), at every step of `svi` and
  `svi-natural` (`svi.ts:222`).
- **Evidence.** 94 ms of a 1,986 ms profile of 12,000 SVI steps (4.7%): the tensor `argsort` and its wrappers.
- **Fix.** Keep the window as a plain array and take the median by sorting a copy of 31 numbers once (or an incremental order).
  **Gain.** About 4% of a step. **Risk.** None. **Effort.** Small.

### DS-14. Smaller kernels in `stats`

- `median` and `quantile` (`stats/quantiles.ts:135-157`, `_util.ts:68`) sort a copy of the whole sample: 1e5 values 10.7 ms (7.4 of
  it the sort), where a selection is about 1 ms for a single level (several levels sort once, which is right). Callers: the
  summaries, MAD, trimmed statistics, `bandwidthSilverman`, the ESS tail method.
- `bandwidthCrossValidation` (`stats/density.ts:127-176`) evaluates its criterion and its derivative, 80 times each, through n x n tensor
  operations (about ten with allocations per evaluation): n = 500 takes 496 ms. A fused loop (one exponential per pair) and the
  golden-section's value-only path: about 5x.
- `runningMedian` (`stats/smoothing/smoothers.ts:400`) sorts each window: n = 10,000, window 51: 29 ms (2.9 us a window); an
  incremental sorted window is about 5x.
- Gain 5 to 10x each, risk none, effort small each.

### DS-15. Compound count families draw one scalar tensor per element

- `elementwiseSample` (`dists/_sampling.ts`) with a scalar draw per element remains for the families built from two draws:
  `betaBinomial` 3.0 us a draw (298 ms per 1e5), `negativeBinomial` 1.2 us (120 ms per 1e5), against 0.4 to 0.5 us for the Poisson and
  binomial after the F12 fix. Drawing the gammas and the Poissons (or the betas and the binomials) in two batch calls, as the
  earlier review proposed, would bring them to 0.5 to 1 us. The streams change for a fixed key (seed-pinned tests): a decision.
  Gain 3x, effort small.

## 3. Fix batches

Each batch is one agent's work and touches files no other batch touches, except where a dependency is stated. Order by value.

| Order | Batch                                        | Findings                                       | Files                                                                                                                                                                                                       | Expected gain                                                                    | Owner decision                                                                          |
| ----- | -------------------------------------------- | ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| 1     | A. Distribution guards                       | DS-4                                           | `dists/distribution.ts` (and its contract test)                                                                                                                                                             | `logProb` of observed data 2 to 4x; SVI and NUTS steps 10 to 15%                 | none                                                                                    |
| 2     | B. Exact chains                              | DS-1, DS-12                                    | `pgm/models/state-space.ts` (and `linear-gaussian.ts` if the elimination is generalised), `pgm/inference/chain.ts`                                                                                          | LDS posterior 300x at T = 400, linear in T; filter 1.4 to 10x                    | last bits; the pgm to dynamics import (layers), or a chain elimination inside pgm       |
| 3     | C. Trigamma                                  | DS-5                                           | `numerics/special/_kernels.ts` (a new kernel), `message-passing/numerics/_scalar.ts`                                                                                                                        | the call 10x; EP runs with Dirichlet or beta messages about 1.2x                 | last bits (6e-16)                                                                       |
| 4     | D. EP cavity sums                            | DS-3                                           | `message-passing/engine/cavity.ts`, `_cavities.ts`, `_arguments.ts`, `_update.ts` (step (b) also `state.ts`)                                                                                                | (a) 2x at degree above 100; (b) quadratic to linear, about 100x at 8,000 factors | (b) last bits and a digest re-baseline; interacts with the EP message-store design note |
| 5     | E. Posterior summaries and the SVI monitor   | DS-6, DS-13                                    | `probprog/posterior.ts`, `dists/multivariate/simplex.ts` (Dirichlet marginal quantiles), `probprog/variational/engines/_monitor.ts`                                                                         | summaries with a Dirichlet site 30x; SVI step 4%                                 | exact Dirichlet quantiles instead of Monte Carlo ones                                   |
| 6     | F. Smoothing spline                          | DS-2                                           | `numerics/interpolate/smoothing.ts` (core; coordinate with the interp agent)                                                                                                                                | n = 500: 9.6 s to milliseconds                                                   | last bits                                                                               |
| 7     | G. Ranks and diagnostics                     | DS-7, DS-14 (quantile)                         | `base/numbers.ts` (the argsort), `tensor/_cpu/sort.ts` (imports it), `stats/_ranks.ts`, `stats/quantiles.ts`, `stats/_util.ts`, `sampling/diagnostics/*`, `sampling/importance.ts` and the other rank sites | ranks 2 to 3x; `summary` 1.4x; `paretoKHat` 20x; `median` 10x                    | none                                                                                    |
| 8     | H. Stats kernels                             | DS-9, DS-10, DS-14 (bandwidth, running median) | `stats/tests/independence.ts`, `stats/density.ts`, `stats/smoothing/smoothers.ts`                                                                                                                           | Hoeffding 40x; KDE 3 to 4x; CV 5x                                                | none                                                                                    |
| 9     | I. Distribution priors in samplers (after A) | DS-8                                           | `sampling/target.ts`, a kernel hook in `dists/distribution.ts`, the common families                                                                                                                         | nested and SMC with a distribution prior about 3x                                | an optional method on `Distribution`                                                    |
| 10    | J. Resampling indices and counts             | DS-11, DS-15                                   | `random/permutation.ts`, `random/discrete.ts`, `dists/discrete/counts.ts`, `dists/_sampling.ts`                                                                                                             | bootstrap 1.9x; compound count draws 3x                                          | streams of `choice` without replacement and of the compound families                    |

**Overlaps with the agents at work.** Batch G puts a kernel in `base` and changes one import in the tensor sort file; the tensor
agent's reductions and products (`_cpu/reduce.ts`, the matmul kernels) do not touch that file, but batch G should not run at the
same time as a change to `tensor/_cpu/sort.ts` (the split agent's work is on the `split` primitive, not on sorting). Batch F
sits next to the interp agent's banded collocation (`numerics/interpolate/`): one agent should own the folder at a time. Batch C
puts a kernel in `numerics/special/_kernels.ts`, which the merged special-functions agent changed (`erf` and `ndtr`); its pins for the
probit items are already retaken, and the Dirichlet items of the EP digest move at the bit level. Batch D (b) and the open design
note on the EP message store with structural sharing both change where the per-variable belief lives; one decision should settle both.
The traced pairwise distances and the reverse-mode Jacobians (`autodiff/transforms.ts`) touch nothing here; the Hessians they make
cheaper are the ones the Laplace, Newton and Riemannian routes use.

**Decisions for the owner.**
1. DS-3 (b): accept last-bit changes in every EP result (a running belief sum) and re-baseline the bit-level EP digest. Step (a) needs
   no decision and gives 2x; the owner can stop there.
2. DS-6: report exact per-coordinate Dirichlet quantiles in posterior summaries instead of 4,000-draw Monte Carlo ones.
3. DS-8: an optional flat log-density method on `Distribution` (an interface addition).
4. DS-1: whether `pgm` may import `dynamics` (a `make layers` check) or the elimination is written inside `pgm`; the result changes in the
   last bits either way.
5. DS-11 and DS-15: the draw streams of `choice` without replacement and of the compound count families change for a fixed key
   (seed-pinned tests move); the bootstrap's indices should not change (to be confirmed by the test).
6. DS-2, DS-5, DS-12 (scaled filter): last-bit changes, covered by the decision of 2026-11-28 where the fixtures' tiers hold.

## 4. Looked at and found fine

- **Distribution objects.** Construction costs 1 to 12 us (normal 2.5, gamma 2.0, beta 2.6, Poisson 1.1, categorical 9.5, Dirichlet 11.6):
  the work is lazy. Vector `logProb` per element: normal 43 ns, studentT 53, gamma 76, beta 133, Poisson 117 (these include the DS-4
  guards). `ppf` of 1,000 values: normal 146 us, gamma 1.85 ms, Poisson 1.3 ms, beta 4.1 ms, binomial 8.9 ms (bisection or root finds,
  1 to 9 us a value, fine).
- **Sampling of the main families.** For 1e5 draws: normal 5 ms, uniform 4.4, exponential 7.2, Bernoulli 4.0, categorical (8) 5.2, gamma
  41, Student-t 47, beta 81, geometric 30, Poisson 51, binomial 72, chi-square 49, Dirichlet (5, 2e4 rows) 11.3, MVN (20-d, 1e4 rows)
  11.5. At the random layer: normal 1e6 in 65 ms, uniform 1e6 in 31 ms, Poisson(200) 1e5 13 ms. F12 of the dists review (gamma family and
  count families 100x slower than the normal) is resolved; the compound families are DS-15.
- **Multivariate families.** MVN (20-d): construction from a covariance 34 us, `logProb` of 1,000 rows 0.65 ms, 1,000 draws 1.3 ms;
  Wishart (5-d): 200 draws 0.77 ms, 200 densities 0.69 ms; LKJ (5-d) 200 draws 1.4 ms.
- **MCMC kernels on numeric targets (10-d standard normal).** Random-walk Metropolis 3 us a draw; HMC (10 leapfrog steps) 18 us a draw
  (1.8 us a step); NUTS 17 us a draw; MALA 5 us; slice (all coordinates) 20 us; NUTS with dual-averaging warm-up (200 + 200) 20 ms.
  The audit's finding 6 (vector helpers) is fixed. On an autodiff target a gradient costs 6.5 us (the autodiff of a handful of tensor
  operations: the core's). Stretch-move, SMC (76 ms for 500 particles, 5-d, adaptive tempering) and nested sampling (194 ms for a run
  of 36,656 evaluations) cost what their likelihood and prior calls cost (DS-8).
- **MCMC diagnostics.** The autocovariance is an FFT (4 x 1,000 draws in 0.26 ms); `ess` bulk 1.7 ms and tail 0.9 ms, `rhat` 3.4 ms,
  `hdi` 0.2 ms for 4 x 1,000; `ess` of 4 x 25,000 48 ms. The costs are in the ranks (DS-7). `importanceEss` of 1e5 weights 4.5 ms,
  `paretoSmoothedWeights` 10 ms, `systematicResample` 7.9 ms.
- **Probabilistic programs on autodiff targets.** A logistic regression program (200 rows, 5 coefficients): density 91 us, 100 + 100 NUTS
  iterations 119 ms; eight schools (centred) density 54 us; Laplace of the logistic program 5.9 ms; SVI 165 us a step (466 us in a
  loaded run), of which the model density and its gradient are about 80%. The profile is the tensor library's (bind, allocate,
  broadcast: the core agents' work) plus DS-4 and DS-13. Building a benchmark model costs 0.4 ms and an EP method for it 29 ms at worst.
- **Expectation propagation.** The operator costs and the end-to-end times are in `ep-perf.md`; the shared grid integrator is at the
  speed its design allows (27 to 180 ns an integrand call), and the tensor study's verdict stands. `student-t-full-learned` ran in 1.85
  s (3.9 s in the 2026-11-12 baseline), 82% of it `integrateGrid` and `shiftedSum`; `changepoint-extended` in 3.65 s (5.1 s). Their
  remaining engine-level costs are DS-3, DS-5 and DS-6. TrueSkill through time and the residual schedule are the passing agent's merged work.
- **Discrete graphical models.** Variable elimination on an Ising lattice: 4 x 4 0.18 ms, 6 x 6 0.69 ms, 8 x 8 2.6 ms; loopy belief
  propagation (flooding) 0.10, 0.16, 0.28 and 0.40 ms for 4 x 4 to 10 x 10, residual schedule about twice that; junction tree 0.59 ms
  (4 x 4) and 2.5 ms (6 x 6); Gibbs 200 sweeps of 10 x 10 in 19 ms; a 30-variable chain network: elimination 0.22 ms, tree BP 0.15 ms,
  junction tree 0.96 ms, 1,000 ancestral samples 4.7 ms. Chow-Liu on 8 variables 0.9 ms (1,000 rows) and 3.5 ms (5,000), hill climbing
  2.9 ms, PC 21 ms, Baum-Welch (3 states, T = 500, 30 iterations) 11 ms and (6 states, T = 2,000, 20 iterations) 79 ms. Viterbi 3.3 ms for
  T = 1,000, K = 20. The discrete factor kernel is a row-major log table with an odometer, with no per-assignment allocation.
- **Gaussian Markov random fields.** n = 400 tridiagonal: Gaussian belief propagation 8.1 ms, 5 samples 16 ms, the covariance 109 ms,
  conditioning on ten values 28 ms.
- **Statistics.** Pearson 27 us (n = 1,000), Spearman 0.46 ms, Kendall tau 0.5 ms (n = 1,000) and 3.0 ms (n = 5,000: O(n log n)),
  distance correlation 2.9 ms (n = 500), energy and Wasserstein distances 0.9 ms (n = 1,000), Mann-Whitney 1.6 ms, Shapiro-Wilk
  0.48 ms and Anderson-Darling 0.49 ms (n = 2,000), Ledoit-Wolf 2.0 ms (500 x 20), a GEV fit 12 ms, Box-Cox 7 ms, lowess 13 ms
  (n = 1,000), loess 44 ms (n = 500), Nadaraya-Watson 14 ms (1,000 x 1,000), a histogram of 1e5 values 3.5 ms; a permutation test
  of a mean difference (200 vs 200, 999 resamples) 50 ms; a percentile bootstrap (n = 200, 999 resamples) 34 ms (the draws of DS-11
  are the larger share once n grows). `ks2samp` with the exact distribution costs 31 ms at 2,000 (the earlier review's figure).
  The kernel two-sample statistics (`mmd2`, `hsic`) cost 45 and 33 ms at n = 300; they are an n x n Gram matrix each and no worse
  than the other n^2 routines here.
- **The two quadratic-offset loops** the kernels report lists (`probprog/inference/hybrid.ts:313` and `pgm/learning/factorial-hmm.ts:341`)
  run over the number of sites and chains (tens at most): not material.
- **Not reviewed in depth:** `dists/bijectors/flows.ts` (cost is the tensor operations of the networks), `dists/families` beyond the sampling
  check, `stats/design.ts`, `power.ts`, `experiments.ts`, `periodic.ts`, `probprog/validation` (simulation campaigns, heavy by design),
  the structured-prediction models of `pgm/structured` and `pgm/causal`, the variational guides other than the mean-field default, the
  GP and GAM benchmark models, and the aifn-style training programs.
