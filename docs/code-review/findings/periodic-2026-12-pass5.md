# Periodic engine review, December 2026: pass 5, the new parts of probprog

Worktree agent-rv5-probprog (main at f5c347142), read and probed in place on 2026-12-19. Nothing in any repository was
changed. Probes and their outputs are in /private/tmp/claude-501/s/270216840478/scratchpad/review/probes/pass5/. They
ran with nice -n 19 and node --no-maglev, one at a time, plus one niced vitest run of two test files with one worker.
Python references come from the repository's .venv, run with `python -I`: scipy 1.18.1, numpy 2.5.4, arviz_stats
1.3.3 and mpmath 1.3. Paths are relative to packages/engine/src/lib. Earlier findings are cited as P2-xx (pass 2),
P3-xx (review/pass3.md) and P4-xx (review/pass4.md); the design review's issues are D1 to D9; the fix notes are F-xx.

## 1. Summary

**The scope is 5,400 lines of new code. The numbers are right almost everywhere: the 43 distributions match scipy, and
often beat it in the tails.**
- Since v0.1.17, probprog and dists changed by 201 files (+13,792/-4,086). The new code under review:
  - sbi: 1,270 lines.
  - validation: 1,048 lines.
  - The new distribution files: 3,125 lines.
- Distributions:
  - Log density, cdf, sf, ppf, isf, moments and entropy of all 43 new families were compared with scipy at 60 to 100
    points per family.
  - Where the two differ, ours is the correct one, checked against mpmath:
    - the tails of levyStable, zipf, skellam and rice;
    - the entropy of logSeries(0.999) (ours 5.0860, scipy 3.22);
    - scipy's logpdf of the stable law at alpha=1 with a scale, which forgets the location shift.
  - The gradient of every log density (35 settings, every parameter) and of 8 cdfs agrees with central differences.
  - Every sampler passes a KS test (n=4000, two keys) except one: zipf near a=1.
- Validation:
  - LOO-PIT with Pareto k, power-scaling sensitivity and both R² match arviz to 1e-13 or better, ties included.
  - Leave-future-out in approx mode gives -30.4388 against the analytic -30.4397.
- SBI:
  - NPE is exactly repeatable: same seed, seek, fork, and a fork on a new seed.
  - It passes SBC on its own problem. Laplace F18, HMC jitter F10 and svi-cubo's default (initScale 1) hold here as well.

**Nine defects with numbers, four of them bugs.**
1. betaNegativeBinomial has a wrong far tail. Its entropy is 113,120 where the truth is 3.346.
2. The zipf sampler is biased near a=1: KS z = 8.5 and 10.1.
3. sbcMethod keeps the ranks of the replications it lost, so a calibration with 5 of 30 failed fits still passes.
4. Exact leave-future-out always raises its warning.
5. Four numeric entropies are 2e-3 to 2e-2 off at extreme shapes.
6. tukeyLambda is wrong for |lambda| < 1e-11: at 1e-15 its cdf is 0.584 where the truth is 0.574.

**Design: the new methods are well-built sessions, but they show little on the tape and sit beside, not inside, the
stage-6 estimator contract.**
- NPE:
  - It is single-round amortised NPE.
  - The tape shows only the training and validation losses.
  - The simulation bank lives in a closure.
  - The posterior at the observation is recorded only on request.
  - The task's question, "does SBI log its simulations, rounds and posterior per round", has the answer no, no, and
    only on request.
- sbcMethod logs nothing by default (its observability floor is all zeros). expectedCoverage repeats SBC's loop as a
  plain for-loop.
- None of the three new methods checks option names: `simulatons` (NPE) and `horizn` (LFO) were accepted silently; sbcMethod has the same gap.
  The fx2 check lives only in defineInferenceMethod. This is the same gap as P4-05 in a third area.
- The distribution API keeps one shape (logProb, sample(key, shape), support, moments, cdf/ppf, differentiable
  densities). It drifts in:
  - parameter checks: closed intervals where the law needs open ones;
  - one support kind;
  - randomUnitary's signature;
  - two sampler copies: the Haar QR is also numerics/linalg haarOrthogonal; the CMS sampler is also stochastic/levy.

**Counts.** 5 design issues and 18 defects:

| Severity | Count | Defects        |
| -------- | ----- | -------------- |
| bug      | 4     | P5-01 to P5-04 |
| risk     | 7     | P5-05 to P5-11 |
| nit      | 7     | P5-12 to P5-18 |

17 defects are CONFIRMED by a probe; 1 is PLAUSIBLE (P5-17, the O(N) samplers: read, not timed). Six decisions for the owner are in section 7.

## 2. The map

### 2.1 What the scope holds

| Area                      | Files (lines)                                                                                         | Items                                                                                                                                                                 |
| ------------------------- | ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| probprog/sbi              | npe.ts 651, problem.ts 285, heads.ts 187, calibration.ts 147                                          | neuralPosteriorMethod, neuralPosterior, simulatorProblem, programSimulator, simulatePairs, posteriorHeads (gaussian, mixture, flow), sbcOfPosterior, expectedCoverage |
| probprog/validation (new) | lfo.ts 324, power-scaling.ts 283, loo-pit.ts 135, r-squared.ts 130, _weights.ts 24, sbc-method.ts 152 | looPit, leaveFutureOut(+Method), powerScaleSensitivity, bayesianR2, residualR2, sbcMethod                                                                             |
| dists/continuous          | lifetime.ts 680 (12), shapes.ts 750 (12), stable.ts 127 (1), _location-scale.ts 109                   | rayleigh to powerLaw; arcsine to continuousBernoulli; levyStable (S1)                                                                                                 |
| dists/discrete            | tails.ts 763 (9)                                                                                      | logSeries, planck, discreteLaplace, yuleSimon, zipf, zipfian, skellam, betaNegativeBinomial, poissonBinomial                                                          |
| dists/multivariate        | joint.ts 179 (2), random-matrices.ts 285 (5), student-t.ts 232 (2)                                    | multivariateHypergeometric, normalInverseGamma, randomOrthogonal, randomRotation, randomUnitary, randomCorrelation, randomTable, multivariateStudentT, matrixStudentT |
- Commits:
  - 2d5ad5184: the 43 distributions and the multivariate t fitted by ECME.
  - 8f417632b: validation.
  - e13475e52: sbi.
  - 397e65735, 230d252f0 and 201131f62 later ran the tensor and key passes over them.
- In the design-stage methods:
  - Laplace's stall rule (engines/laplace.ts, F18).
  - hmcKernel stepSizeJitter (F10).
  - cuboSpec.initScale 1 (svi-cubo).

### 2.2 Dependencies and references

- No app, example or page uses sbi or the new validation. Their users are:
  - their own tests;
  - probprog/examples.test.ts;
  - the observability cases;
  - the meta module list.
- The new distributions are used outside dists only by:
  - covariance/student-t.ts;
  - tune/portfolio.test.ts;
  - a test in numerics/linalg.
- Reference fixtures:

  | Item                           | Fixtures                                                                                                                                                                   |
  | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | Distributions                  | continuous, discrete and joint goldens against scipy: quantile levels 0.01 to 0.99, q up to 0.999, moderate parameters. contract.test.ts tests the sampler at 5 quantiles. |
  | Validation                     | model_checks.json against arviz (LOO-PIT, ties, three R², psense, LFO exact and approx).                                                                                   |
  | sbi                            | None: statistical tests only (moments within 0.1/0.06, SBC passes, coverage within 4 standard errors).                                                                     |
  | sbcMethod and expectedCoverage | Tests only.                                                                                                                                                                |

### 2.3 What the tape shows

| Method                                              | Default channels                       | On request                                  | Not on the tape                                                        |
| --------------------------------------------------- | -------------------------------------- | ------------------------------------------- | ---------------------------------------------------------------------- |
| neuralPosteriorMethod                               | npe/loss, npe/validation               | npe/observed/mean, npe/observed/sd (tensor) | the simulated pairs, the network, the best step, the head's parameters |
| leaveFutureOutMethod                                | the elpd per origin, refits (3 floors) | -                                           | the Pareto k per origin                                                |
| sbcMethod                                           | nothing                                | sbc/replications                            | the ranks, the lost replications                                       |
| looPit, powerScaleSensitivity, R², expectedCoverage | one-call functions, no tape            | -                                           | -                                                                      |

## 3. What works and should be kept

1. **The distributions are accurate past the reference.**
   - Where scipy and ours differ, mpmath sides with ours:
     - levyStable tails: alpha 1.5 cdf(-180) = 4.13e-5 against the asymptotic tail; scipy's levy_stable tail
       cdf/ppf is broken;
     - zipf(10) sf(1e4) = 1.1e-37 (scipy 2.2e-16);
     - skellam(500,400) sf(310) = 1.54595e-12;
     - rice(30) sf;
     - leftLevy ppf(1e-12);
     - tukeyLambda tails, checked against 1/Q'(p);
     - the entropies of logSeries(0.999) and zipf(1.5).
   - levyStable(0.05) and levyStable(0.3, 0.9) match scipy's density to 1e-15.
   - levyStable(2) is normal(0, sqrt 2).
2. **The special cases reduce to the right laws.** rice(0) is rayleigh; tukeyLambda(0) is logistic; wrappedCauchy(0) is
   uniform; powerLaw(1) is uniform; continuousBernoulli at 0.5 and 0.5+1e-9 is correct; poissonBinomial with 0/1
   probabilities and with no trials is correct; zipfian(n=1) is correct.
3. **Gradients.** Every log density is written in traced operations. Its gradient agrees with finite differences in
   every parameter of 35 settings, and the cdf in 8 families (rel < 1e-5). levyStable and normalInverseGaussian are
   among them.
4. **The multivariate laws match scipy:**
   - multivariateStudentT logProb (df 0.5, 3, 1e6) and entropy to 3e-12;
   - matrixStudentT;
   - the multivariate hypergeometric (logpmf, mean, var);
   - normalInverseGamma (logpdf, mean, var);
   - randomTable.
   - The Haar samplers have the right trace moments: E tr = 0, E tr² near 1, E|tr|² near 1.
   - randomCorrelation keeps its spectrum and its unit diagonal, zero eigenvalues included.
   - multivariateStudentT.condition gives df + k.
5. **The validation functions are arviz, to rounding.**
   - looPit and its Pareto k: 2e-15, continuous and discrete data, ties shared at 0.5 or by key.
   - powerScaleSensitivity: 1e-13, with the same diagnoses.
   - bayesianR2 (sigma, variance, Bernoulli) and residualR2: exact.
   - The kThreshold default min(1 - 1/log10 S, 0.7) is arviz's.
6. **NPE is a proper session.**
   - The same seed gives the same loss tape; another seed differs.
   - seek(20) equals a fresh 20-step run; fork(20) continues exactly; fork(20, seed 99) branches.
   - It stops 'converged' on its own patience rule, with a reason, which is the end-status rule.
   - A NaN simulator ends diverged at t=1.
   - It normalises a bounded prior (mass 0.99999999973). With 4,000 simulations it recovers the exact Gaussian
     posterior: mean within 0.1, sd ratio 0.95 to 1.14 over two seeds and two heads.
   - programSimulator reads a program as a simulator, parameter subsets too.
7. **sbcMethod and leaveFutureOutMethod repeat.** Same seed, same ranks or elpd; another seed, other ranks; seek and
   fork equal the straight run. A failed fit no longer ends the calibration; it ends diverged with a reason.
8. **The design-stage fixes hold in this worktree:**
   - laplace-method.test.ts and npe.test.ts pass (15 tests).
   - svi-cubo with its defaults on normal-mean gives mean 0.446, 0.505 and 0.417 over seeds 1 to 3. The exact
     posterior has mean 0.438 and sd 0.702.
   - HMC with the default jitter at L = 7, 10 and 15 gives mean 0.50 to 0.55 and sd 0.70 to 0.73, against a target of
     0.5 and 0.707.

## 4. Design issues, ranked

### 4.1 SBI is one round, and its simulations are not on the tape

**What.**
- neuralPosteriorMethod is single-round amortised NPE.
- It draws its pairs once, in a `once()` closure inside make (sbi/npe.ts:480).
- Its tape is the training and validation loss (npe.ts:138-171). The posterior at the observation (npe/observed/mean,
  sd) is logged only when the caller asks for it, and the one-call neuralPosterior(problem, {observed}) records
  nothing about the observation.
- There are no rounds, no proposal and no sequential NPE (SNPE-C/APT, TSNPE).

**Evidence.**
- A default run has only npe/loss and npe/validation (probe obs.mts).
- With logs 'all', the observed channels work and sharpen step by step.
- The observability floors of neuralPosteriorMethod are (3, 0, 2, 0).

**Consequence.**
- A page cannot show what SBI is about without code of its own: the simulated (theta, x) cloud, and the posterior at
  the observation narrowing as the network learns.
- The bank is not in the state either. A resumed session rebuilds it from make, which is right for forks but means
  the tape is not a record of the data.
- Without rounds, simulation budgets spent near the observation (the point of sequential SBI) cannot be shown or
  compared.

**Options.**
- (a) Log a summary of the bank once at step 0 (npe/simulations: theta and x as tensor events, or a thinned subset).
  Turn the observed channels on by default whenever `observed` is given.
- (b) Add sequential NPE as a separate method: rounds as an outer loop that runs an NPE session per round, with the
  truncated prior (TSNPE) as the proposal, so no density-ratio correction is needed.
- (c) Leave as is.

**Recommendation.** (a) now, (b) as a planned item.
- For (a): it is small, it fits "log richly, show selectively", and the bank is bounded (simulations x dims).
- Against (a): it adds a tensor event of the full bank (4,000 x 6 numbers in the test problem) to every tape.
  Thinning to a few hundred pairs answers that.
- For (b): it is the method most users mean by SBI today.
- Against (b): it is a new estimator, which design decision D1-D4 gates.

### 4.2 Validation is half sessions, half functions, and the sessions show little

**What.**
- sbcMethod and leaveFutureOutMethod are methods:
  - sbcMethod has one channel (sbc/replications) and no defaults, so a default tape is empty (floor 0,0,0,0).
  - The ranks are only in the state.
- expectedCoverage (sbi/calibration.ts:134-146) runs the same simulate-fit-locate loop as SBC as a plain for-loop
  with `ranks.push`. It cannot be stepped, seen or stopped.
- looPit, powerScaleSensitivity and the R² are one-call functions. That is fine: they are not iterative.

**Evidence.**
- The sbcMethod probe in misc.mts:
  - Its default tape is empty.
  - Its result(state) is the only way to see the histogram.
- calibration.ts:137-142 is a loop with push.

**Consequence.**
- The SBC histogram, the most visual check in the library, cannot be played from the tape.
- Coverage, its twin, is not a method.
- Two loops do the same thing.

**Options.**
- (a) Give sbcMethod default channels: the rank of each quantity per replication, and lost. Make expected coverage a
  reading of the same state (the position of the truth among the draws gives both a rank and a coverage at every
  level).
- (b) A separate coverageMethod.

**Recommendation.** (a).
- For: one loop, one state, two readings, and the tape then holds what the histogram is drawn from.
- Against: sbcOfPosterior's fit returns draws, and coverage at a level needs the highest-density region. For a
  one-dimensional quantity the rank gives the central interval coverage exactly, and that is what expectedCoverage
  computes now.

### 4.3 The new methods sit beside the stage-6 estimator contract

**What.**
- neuralPosteriorMethod (npe.ts:440), leaveFutureOutMethod and sbcMethod are built with defineMethod.
- checkOptionNames is called only in defineInferenceMethod (probprog/inference/method.ts:174). Misspelt options are
  therefore dropped silently: `simulatons` in NPE, `horizn` in LFO.
- The fitted NPE's `at(x)` posterior has status 'completed' hard-coded (npe.ts:346), whatever the run's status was.

**Consequence.**
- A typo trains with the default and says nothing. This is the third area with the gap: P4-05 for agents,
  stage 6's own exemption for estimators, and here.
- A posterior from a diverged NPE run reports itself as completed.

**Options.**
- (a) Check option names in defineMethod itself, against the space's keys, with an opt-out for methods whose config
  is free-form.
- (b) Wrap each of the three new methods.

**Recommendation.** (a).
- For: one change covers every method in every area and closes the class of defect.
- Against: it may break a caller that passes extra keys on purpose. The full gate shows them, and the opt-out
  handles them.

### 4.4 The distribution API: one shape, small drifts and two copies

**What holds.**
- Every family is built with defineDistribution and has the same parts: logProb, sample(key, shape), support,
  mean/variance/entropy, and cdf/sf/ppf/isf where closed forms exist (numeric otherwise).
- Densities are written in traced operations, so they differentiate.

**Drifts.**
- Parameter validation uses the closed 'unitInterval' for parameters that need an open interval. logSeries(1),
  wrappedCauchy(1) and continuousBernoulli(1) are accepted and give NaN, while continuousBernoulli(0) is refused
  (P5-08).
- normalInverseGamma declares `support: {kind: 'real'}` for (x, sigma²) with sigma² > 0 (P5-09).
- The random-matrix generators are plain functions returning Values, with no logProb. Only randomTable is a
  Distribution, and randomUnitary alone has no `shape` argument (P5-14).
- Numeric entropies integrate over a fixed bulk (halfLine with scale 1 for burr and burr12, scale v+1 for rice,
  centre rate and scale sd for the exponentially modified normal). That is the source of P5-05.

**Two copies.**
- dists/multivariate/random-matrices.ts:59 `haar` is the same algorithm as numerics/linalg/randomized.ts:166
  `haarOrthogonal`: QR of a Gaussian matrix with Q's columns signed by R's diagonal.
- dists/continuous/stable.ts draws by its own Chambers-Mallows-Stuck. stochastic/levy.ts:175 `stableSample` is the
  same method, also in S1.
- A third, private poissonBinomial DP sits in probprog/variational/engines/collapsed.ts:265.

**Consequence.**
- Silent NaNs at parameter bounds.
- A program with a normalInverseGamma latent is given the identity bijector for sigma².
- Two places to fix in each copied sampler.

**Recommendation.**
- Open-interval kinds in validateParams.
- A support kind for (real, positive).
- randomOrthogonal and levyStable's sampler should call the existing kernels (search before building).
- Map numeric entropy through the ppf where one exists (P5-05).
- For: each is local. Against: none worth noting.

### 4.5 Reference coverage stops where the defects start

**What.**
- The distribution goldens stop at q = 0.999 and moderate parameters.
- The sampler test checks 5 quantiles.
- There is no fixture for an entropy at an extreme shape, for a far tail of a discrete law, or for a sampler near a
  parameter bound.
- sbi has no reference at all, only statistical tests.

**Evidence.** Each of P5-01, P5-02, P5-05 and P5-06 sits in that gap. The pass found them against mpmath in a few
lines each.

**Recommendation.**
- Add an edge-parameter oracle case per group with mpmath references: entropies at extreme shapes, logpmf at
  k = 1e6 to 1e20, tukeyLambda at lambda = 1e-12.
- Add a KS test of zipf and yuleSimon near their bounds.
- For SBI, a fixture of the analytic Gaussian posterior at fixed observations is enough. The test already has the
  formula.
- For: cheap, and catches regressions where the code is most fragile.
- Against: the owner's rule of scipy parity, not tail chasing. These are mid-range parameters (bnb 0.5/0.5/2,
  zipf 1.05), not tails for their own sake.

### Note on parked rule debt (no hand-built arrays)

Loops with push or nested number arrays remain in the new code:
- random-matrices.ts:141-157 and 191-217 (Givens rotations over number[][] in randomCorrelation, Gram-Schmidt in
  randomUnitary);
- power-scaling.ts:181-189 and 269-280;
- calibration.ts:137-142;
- problem.ts:231-258 (the joint built per pair);
- lfo state arrays grown by spread.

The tensor pass (tn1) did not reach them. They are listed for the ratchet, not as defects.

## 5. Defects, ranked

### P5-01. betaNegativeBinomial's far tail and entropy are wrong (bug, CONFIRMED)

- **Where.** dists/discrete/tails.ts:589:
  `choose = lgamma(r + k) - lgamma(k + 1) - lgamma(r)`.
  It loses all precision once k is large, and the entropy at tails.ts:699 integrates that tail.
- **Input and output.**
  - betaNegativeBinomial(0.5, 0.5, 2).entropy() = 113,119.65; mpmath gives 3.34643.
  - logProb(1e20) = -46.91, truth -69.94.
  - logProb(1e50) = -115.99, truth -163.99.
  - The cdf is right, and other parameter sets give plausible entropies ([1, 0.8, 1] 2.426; [3, 4, 2] 1.890).
- **Reference.** mpmath (probes/pass5/tail_lp.py and mp_ref.py).
- **Fix.** Write the ratio as lgamma(r) - lbeta(r, k + 1) - log(r + k), with a betaln that uses the large-argument
  correction (as scipy's betaln does). Or switch to the Stirling difference when k >> r.

### P5-02. The zipf sampler is biased near a = 1 (bug, CONFIRMED)

- **Where.** tails.ts:417, Devroye's rejection: `t = (1 + 1 / x) ** (e - 1)`. For x >= 2^53, 1 + 1/x is 1, so
  t = 1 and every huge candidate is accepted.
- **Input and output.** zipf(1.05), n = 4000:
  - KS z = 8.5 (key 3) and 10.1 (key 4).
  - The empirical cdf is 0.69 and 0.68 where the cdf is 0.75 at x = 6.2e11.
  - zipf(1.5) and above pass.
- **Reference.** The law's own cdf, which matches scipy and mpmath.
- **Fix.** `t = exp((e - 1) * log1p(1 / x))`, and `b` and the acceptance test in the same log form.

### P5-03. sbcMethod keeps the ranks of the replications it lost (bug, CONFIRMED)

- **Where.** validation/sbc-method.ts:110-127. A replication with a non-finite truth or draw counts as lost, but its
  ranks are still appended at :124, and result(state) summarises them at :95.
- **Input and output.** 30 replications with NaN fits in 5:
  - status diverged, lost = 5;
  - state.ranks holds 6 zeros from the lost ones;
  - result(state).passes = true.
- **Consequence.** The status says the run is broken while the result says it calibrates. Ranks of NaN comparisons
  are 0, which pushes the histogram's left edge.
- **Fix.** Skip the ranks of a lost replication (the doc at :29 already says "their ranks mean nothing"). Have result
  report `lost` beside the tests.

### P5-04. Exact leave-future-out always raises its warning (bug, CONFIRMED)

- **Where.** validation/lfo.ts:174: `warning: state.refits.length > n / 2`. Exact mode refits at every origin, so
  the warning is always true.
- **Input and output.** T = 30, minObservations 10, method 'exact': warning true.
- **Reference.** arviz lfo_cv warns only in approx mode, when Pareto k forces too many refits.
- **Fix.** `warning: method === 'approx' && refits > n / 2`.

### P5-05. Numeric entropies are 2e-3 to 2e-2 off at extreme shapes (risk, CONFIRMED)

- **Where.** lifetime.ts:304 (rice), :493 (burr), :567 (burr12); shapes.ts:354 (exponentiallyModifiedNormal). Each
  is numericEntropy over a fixed bulk.
- **Input and output** (ours against mpmath):

  | Family                          | Ours     | mpmath                                                      |
  | ------------------------------- | -------- | ----------------------------------------------------------- |
  | rice(30)                        | 1.42074  | 1.41866 (ours is above the Gaussian bound for its variance) |
  | burr(0.5, 0.3)                  | -2.48612 | -2.54547                                                    |
  | burr12(0.5, 0.3)                | 9.06896  | 9.15576                                                     |
  | exponentiallyModifiedNormal(50) | 4.95371  | 4.93001                                                     |

- **Fix.** All four have a ppf. Integrate -log p(ppf(u)) over u in (0, 1) with Gauss-Legendre in a logit
  substitution, or scale the bulk by the 1e-12 and 1 - 1e-12 quantiles.

### P5-06. tukeyLambda loses its precision for |lambda| below 1e-11 (risk, CONFIRMED)

- **Where.** dists/continuous/shapes.ts, the quantile (p^lambda - (1-p)^lambda) / lambda and its derivative. Both
  cancel catastrophically as lambda goes to 0. Only lambda = 0 exactly is special-cased.
- **Input and output** (the limit is the logistic: logProb(-3) = -3.097175, cdf(0.3) = 0.574443):

  | lambda | logProb(-3) | cdf(0.3) |
  | ------ | ----------- | -------- |
  | 1e-12  | -3.097262   | 0.574427 |
  | 1e-15  | -3.103772   | 0.584144 |

  scipy at 1e-10 is right to 1e-9.
- **Fix.** Q(p) = (expm1(lambda log p) - expm1(lambda log1p(-p))) / lambda, which is exact for every lambda. Or
  switch to the logistic below |lambda| = 1e-8.

### P5-07. The new methods accept misspelt options (risk, CONFIRMED)

- **Where.** sbi/npe.ts:440, validation/lfo.ts and validation/sbc-method.ts use defineMethod without
  checkOptionNames (design 4.3).
- **Input and output.**
  - neuralPosterior(problem, {config: {simulatons: 50}}) trains on the default number of simulations.
  - leaveFutureOutMethod with `horizn: 3` uses horizon 1.
- **Fix.** Check names in defineMethod (4.3a).

### P5-08. Parameters at a closed bound are accepted and give NaN (risk, CONFIRMED)

- **Where.**
  - tails.ts:78-81: `unit` validates with 'unitInterval', closed.
  - shapes.ts:637 (wrappedCauchy) and :700 (continuousBernoulli).
  - generalisedGamma accepts c = 0.
- **Input and output.**
  - logSeries(1).mean() = NaN.
  - wrappedCauchy(1).logProb(1) = NaN.
  - continuousBernoulli(1).logProb([0.5, 1]) = [NaN, NaN], while continuousBernoulli(0) is refused.
  - generalisedGamma(2, 0).logProb([1, 2]) = [NaN, NaN]; scipy requires c != 0.
- **Fix.** An open-interval kind in validateParams ('openUnitInterval'). For continuousBernoulli, the symmetric
  treatment of 0 and 1. For generalisedGamma, a nonzero check.

### P5-09. normalInverseGamma declares a real support for a positive variance (risk, CONFIRMED)

- **Where.** dists/multivariate/joint.ts:143: `support: {kind: 'real'}`.
- **Input and output.**
  - logProb([0, -1]) = NaN; it should be -Infinity.
  - A probprog latent with this law is given the identity bijector, so HMC proposes negative variances.
- **Fix.** A support kind for a (real, positive) pair, or the existing product form if there is one. Return -Infinity
  outside the support.

### P5-10. NPE's defaults stop early and are off by up to 30% in sd at some observations (risk, CONFIRMED)

- **Where.** The default config of neuralPosteriorMethod: patience against the default number of simulations.
- **Input and output.** The five-observation Gaussian problem with default config, three seeds:
  - The runs stop 'converged' at steps 675 to 800, with best steps 175 to 300.
  - Seed 1 gives sd ratios 0.85 and 1.32 and a mean error of 0.15 (0.37 posterior sd) at two of four observations.
  - At x = [1, 1.5, 0.5, 2, 1] the sd is 0.333 against 0.408, and expected coverage at 0.9 is 0.86 (se 0.021).
  - The test file trains on 4,000 simulations, and there the sd ratios are 0.95 to 1.14.
- **Fix.**
  - Raise the default simulations and patience to what the tests use.
  - Or report coverage in result.
  - At least, say in the TSDoc that the defaults are for speed.

### P5-11. svi-cubo still runs away off its default, and ends 'completed' (risk, CONFIRMED; the known gap)

- **Where.** cuboSpec (variational/methods), the open gap mass-covering-fits-unstable.
- **Input and output.** normal-mean, 1,000 steps:
  - initScale 0.1 ends with mean -15.4, sd 0.000 and loss -272.
  - learningRate 0.05 ends with mean 25.2 or 79.8, sd 0.000 and loss -628 or -6409.
  - All end 'completed'.
- **Consequence.** The fix to the default holds, but the end-status rule is broken here. A bound estimate that falls
  by three orders of magnitude, with a collapsed scale, is a divergence.
- **Fix.** A diverged test on the CUBO objective: scale below a floor, or loss below the ELBO bound. Keep the gap
  open.

### P5-12. NeuralPosterior.at() reports 'completed' whatever the run did (nit, CONFIRMED)

- npe.ts:346 hard-codes the status. A posterior from a diverged or stopped run reports 'completed'.
- **Fix.** Pass the run's status through.

### P5-13. The fitted NPE records nothing about the observation by default (nit, CONFIRMED)

- npe.ts:161-171, 568. See 4.1(a).

### P5-14. The random-matrix functions do not share one signature (nit, CONFIRMED)

- random-matrices.ts:136: randomUnitary(key, d) has no `shape`; randomOrthogonal and randomRotation have one
  (:82, :104).
- randomCorrelation(key, eigenvalues) has none either.
- **Fix.** Add `shape` to both.

### P5-15. looPit's errors on NaN and empty input point elsewhere (nit, CONFIRMED)

- A NaN in logLik throws "all tail values are the same" from the Pareto fit.
- n = 0 throws "concat: need at least one value".
- **Fix.** Check finiteness and n >= 1 at loo-pit.ts:101, beside the shape check.

### P5-16. Leave-future-out's refits ignore a fork's new seed (nit, CONFIRMED)

- lfo.ts:219-227 folds the refit key from the key make received, not from the step key.
- fork(6, {seed: 9}) gives the parent's elpd exactly, while NPE's fork on a new seed branches.
- The option's doc (lfo.ts:64, "default `key(0)`") predates D1.
- **Fix.** Draw each refit from the step's key (D1, F2), and update the doc.

### P5-17. Two samplers cost O(n) a draw (nit, PLAUSIBLE)

- zipfian recomputes its cumulative sum per draw (tails.ts:446-481).
- multivariateHypergeometric permutes all N balls per draw.
- **Fix.** One cumsum and searchsorted for zipfian. Sequential hypergeometric draws for the urn.

### P5-18. Small tail and entropy inaccuracies (nit, CONFIRMED)

- rice(30).isf(1e-12) has sf 1.0012e-12 (1.2e-3 relative).
- exponentiallyModifiedNormal(50).isf(1e-12) is 1.2e-5 off in relative terms.
- yuleSimon(0.1).entropy() = 12.8124 against 12.8080 (3.5e-4).
- All are within the parity rule's spirit but outside the 1e-10 tier the special functions claim.
- **Fix.** Low priority. A Newton polish of isf on sf.

## 6. Looked at, nothing found

**Distributions.**
- The cdf/sf/ppf/isf round trips of all 43 families at 0.01 to 0.99 and in the tails.
- discreteLaplace, planck, skellam, poissonBinomial and logSeries moments and entropies.
- levyStable at alpha 0.05, 0.3, 1, 1.5 and 2, symmetric and skewed.
- normalInverseGaussian.
- The KS tests of every continuous and every other discrete sampler.
- The trace moments of the Haar samplers.
- randomCorrelation with zero eigenvalues.
- poissonBinomial with probabilities 0 and 1 and with no trials.
- multivariateStudentT at df 1e6.

**Validation.**
- Ties in looPit.
- The flat-prior case of power-scaling: sensitivity 0, 'ok'.
- residualR2 on constant data: NaN, as arviz.
- Fewer than 25 draws: a clear error.
- An NaN log-likelihood in LFO: diverged.
- LFO approx with zero refits.

**SBI.**
- seek, fork and repeatability.
- A NaN simulator.
- A validation fraction of 0 (the current parameters are used).
- A bounded prior.
- programSimulator with a parameter subset.
- halfNormal's support 'nonNegative'.
- SBC of the trained posterior.

**Design-stage fixes.**
- F18: laplace-method.test.ts passes.
- F10: HMC jitter is on by default, and at L = 10 it gives the target.
- svi-cubo's default: three seeds within Monte Carlo error.

## 7. Decisions for the owner

1. **Option-name checks in defineMethod** (4.3, P5-07). Recommended: check names once in defineMethod against the
   space, with an opt-out. It closes P4-05, stage 6's exemption and this pass's three methods in one change.
2. **What the SBI tape shows** (4.1). Recommended: log a thinned bank at step 0, and turn the observed channels on
   whenever `observed` is given. Sequential NPE (TSNPE) is a new estimator: say whether it waits for D1-D4.
3. **SBC and coverage as one method with a tape** (4.2). Recommended: default rank channels in sbcMethod, with
   expected coverage as a reading of the same state, and the for-loop in calibration.ts removed.
4. **Edge-parameter fixtures for distributions** (4.5). Recommended: one mpmath case per group at extreme shapes and
   far tails, and KS tests of zipf and yuleSimon near their bounds. The four bugs and risks of this pass sit exactly
   there.
5. **The duplicated samplers** (4.4). Recommended: randomOrthogonal calls numerics/linalg haarOrthogonal, and
   levyStable's sampler calls stochastic stableSample. The private poissonBinomial in collapsed.ts uses the
   distribution.
6. **svi-cubo's end status** (P5-11). Recommended: a diverged rule on the CUBO objective now, so runaways are no
   longer 'completed', while mass-covering-fits-unstable stays open.
