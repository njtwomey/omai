# Changelog

Versions are released in lockstep for omai-engine, omai-render and omai-meta. Up to 0.1.3 the packages were published as
mdml-engine, mdml-render and mdml-meta.

## 0.1.14

Not yet released. The variational inference build-up: the programme is `docs/probprog/svi.md`, the survey `docs/probprog/svi-survey.md` and
the audit of what omai had `docs/probprog/svi-audit.md`. Each wave of the programme adds its entries here.

- The suite of the variational programme (wave 2a): `probprog/variational/suite` with 32 targets in 12 difficulties (conjugate, correlated,
  funnel, heavy tails, multimodal, discrete latent, non-conjugate, constrained, high-dimensional, hierarchical, nonparametric,
  identifiability), each a model with a reference that is not a variational fit (closed forms, quadratures, analytic marginals, two stored
  NUTS runs with their provenance), a named tolerance rung with its reason and the settings declared to differ from it (`defineViTarget`,
  `viTargets`, `viTolerance`); settings read from the registry by rules (`viSettings`: the default grid of 33 and the `all` grid of 97, every
  guide and estimator pair); the matrix `viMatrix` and `viCoverage` (a verdict per cell: agrees, differs as declared, refused with the
  registry's reason, diverged, unconverged, wrong, and the mean error, sd ratio, ELBO gap and drift behind it); `vi-gaps.ts` (the thirty
  gaps of the audit and four found by the suite, each with the cells it claims, `viGapsRefusing`, `unclaimedFailures`); `make vi-digest` and
  `make vi-digest-check` against `docs/probprog/vi-digest.json` (1,056 cells, bit-identical across processes), `make vi-report` and `make vi-report-check` for the generated
  `docs/probprog/vi-status.md`; `scripts/digest-common.ts` holds what the EP digest and the VI digest share.
- Wave 2b, gap 1: the objective of `autoMixtureNormal` is now the ELBO of the mixture. The guide scored the joint density of
  component and latent, log pi_c + log q_c(z), which leaves out the entropy of the component given the latent, so with K
  components the ELBO ended above the log evidence by about ln K on a unimodal posterior (normal-normal: +0.670, +1.075, +1.363
  for K = 2, 3, 4, with the components lying on each other). The latent now scores log q(z) = log sum_c pi_c q_c(z), through
  the component site, so the objective is an unbiased estimate of E_q[log p(z, x) - log q(z)] with the same enumeration and
  gradients: at the optimum it is below the evidence for every K (-0.022 at K = 2, 3, 4) and a skewed two-mode target still gets
  its weights and modes. The registry declares `bound: 'lower'` for the guide, without the note. Values of every other
  guide and estimator are unchanged; the mixture guide's numbers change by design. The guide's own log density is now the marginal
  one, so `guideRatios` (the diagnostics of wave 2d) reads it directly and no longer sums the component out itself, and the
  diagnostics find the bound of the mixture guide valid where they found it violated.
- Wave 2b, gap 2: `traceMeanFieldElbo` sums out the model's finite discrete latents. It traced the model without enumeration, so
  the assignments of a mixture were drawn from the prior and the objective was wrong (ordered mixture: mean error 8.04 reference
  sd, ELBO gap -87.3; clutter problem gap -22.6). It now runs the particle of `traceElbo` (the model under enumeration, its joint
  contracted) and keeps the closed-form KL for each continuous site whose model density does not vary with a discrete latent:
  ordered mixture 0.09 and -0.6, clutter -1.3, the numbers of the plain estimator. A model with no discrete latent takes the old
  code path and its values are bit-identical. The registry declares `discrete: 'enumerate'` and `reparameterised: true` for the
  entry (the gradient is pathwise only), and its `check` no longer refuses a model with a discrete latent.
- Wave 2b, gap 10: the over-dispersion of `importanceWeightedElbo` is explained and documented, not changed (no defect in the
  bound or its gradient). Two causes, measured: the pathwise gradient keeps a score term with mean zero and a signal-to-noise
  ratio that falls with K, so a constant-step fit is wider than the optimum of its own bound (normal-normal, whose optimum is the
  posterior: sd ratio 1.12 at K = 5, 1.26 at 20, 1.94 at 50, against 1.013 for `dregElbo` at 5 and 20 and for sticking the
  landing; logistic regression 1.09 to 1.48 against 0.98 to 1.03), and the guide that maximises the K-sample bound is wider than the
  ELBO's where the posterior is not Gaussian (ordered mixture: up to 2.2 at K = 5 with DReG too; Bayesian network 3.0). The
  TSDoc of the estimator, the registry notes of `importanceWeighted`, `renyi` and `dreg`, and the description of the `numParticles`
  knob of `svi` say that the number is the K-sample bound (tighter than the ELBO of the same guide), and that `dregElbo` (the
  `svi-stl` method with `estimator: 'dreg'`) is the way to the tight gradient of the same bound.
- Wave 2b, gaps 11 and 16: the tape of the variational methods says what its numbers are. The description of `svi/elbo` is built
  from the `bound` of the registry entries the configuration is made of: for `autoDelta` and `autoLaplace` it is the log joint at the
  mode and not a bound on the log evidence (it was +25.5 nats on the centred eight schools, +18.9 on radon), otherwise the estimator's
  own bound with its note (the K-sample bound for `importanceWeighted`, `renyi` and `dreg`). `svi/loss` is declared as minus `svi/elbo`,
  which is what it always logged, and no longer as the surrogate; the surrogate's own value is a new path, `svi/surrogate` (logged
  when asked for: it equals `svi/loss` for the plain estimators and sticking the landing, and differs for `dreg`, and for the graph
  and enumerating estimators with a guide site that is sampled). No existing path or series changed.
- Diagnostics of a fitted guide (programme wave 2d; gaps 8, 9 and 15 of the audit; omai-engine, `probprog/variational/diagnostics` and the posterior
  builder of `variational/methods`): `psisKhat` (the Pareto k-hat of the importance ratios p(x, z) / q(z) at draws of the guide, Yao et al. 2018, with the
  importance ESS and the importance-corrected means and standard deviations next to the guide's), `importanceBound` (the importance-weighted log evidence
  with its standard error, the ELBO from the same draws and the gap between them), `diagnoseGuide` (both from one set of draws, with a one-line verdict
  in plain language, `flagged` for k-hat above 0.7 and `warned` for the band between and for a guide the correction finds too narrow, too wide or off in a mean),
  `guideRatios` (the draws and the ratios, with q the marginal over the mixture guide's enumerated component) and `variationalSbc` (variational SBC after
  Yao et al.: the ranks of the truth among draws of the guide fitted to each simulated data set, tested for uniformity by `sbc` of `probprog/validation` and for
  symmetry by a randomisation test, with a verdict per marginal: calibrated, biased, too narrow, too wide). Checked against the closed-form posterior and
  evidence of a normal model (exact guide: k-hat 0, no gap; ELBO below the evidence by the closed-form KL; corrected moments recover N(1, 1/2) from a wide
  guide), against `paretoSmoothedWeights` on the same ratios, against Pareto-tailed ratios of known shape, and against the closed-form mixture density.
  The posterior of every variational method now says what happened: `status` is the run's (`converged` when the tolerance is met, `diverged` on a
  non-finite bound or parameter, `completed` at the budget; `fitStatus` is the one mapping, and takes the driver's own signals where it gives them),
  `diagnostics.finalElbo`, `diagnostics.bound` (what the number is, from the registry: `lower`, `upper`, `surrogate`, `none`) and `diagnostics.statusReason`,
  and `logEvidence` is the averaged bound for an objective that is a bound, its kind stated in its `method` (never for a point mass or the mixture guide).
  New knobs `diagnose` (default off: nothing else changes) and `diagnoseDraws` run the importance checks on the posterior (`diagnostics.fit`: k-hat, ESS,
  evidence, gap, the verdict, and whether the reported bound exceeds the importance-weighted evidence, which it does for the mixture guide, audit gap 1),
  and set `logEvidence` to the importance-weighted estimate; `diagnoseFit(posterior)` does the same for a posterior already built. Existing runs are
  unchanged: the baseline of 205 method runs and 68 `svi()` runs differs only in the new fields, the two new knobs and one status (`converged` for a run whose
  `tol` was met).
- Variational Bayesian neural networks (programme wave 3d, built early): `nn/variational` with `BayesLinear` (mean-field Gaussian
  weights and biases, a Gaussian prior, KL to the prior in closed form), the three forward estimators of its pass (weight
  sampling, local reparameterisation, flipout; the `bayesEstimators` table), `bayesianMlp`, `networkKl`, `GaussianNoiseHead`, the
  ELBO of Bayes by Backprop (`bayesianElbo`, `meanNll`, `klPenalty`, `klWarmup`, Gaussian and categorical likelihoods), the Monte
  Carlo predictive (`mcPredictive`) and a last-layer Laplace approximation of a trained network (`lastLayerLaplace`); the
  estimators `bayesByBackpropRegressor` and `bayesByBackpropClassifier` on the trainer base; the `penalty` of `fit` and of the
  trainer base now receives the training step. Verified against Bayesian linear regression (exact posterior mean and diagonal
  precision standard deviations, exact Laplace predictive and evidence), with gradient checks and sampling checks of the
  three estimators.

Stochastic variational Gaussian processes (omai-engine, `gp`, wave 3c of the programme built ahead of the restructuring; gap 27 of the audit): `svgp`
(an estimator on the iterative base) and `svgpAlgorithm` fit q(u) = N(m, S) over the values at M inducing inputs, whitened or not, by minibatches of
the bound scaled by N / B, with the optimiser slot (`optimisers`, `schedules`; Adam by default) on the inducing inputs, the kernel's hyperparameters,
the likelihood's parameters and the Cholesky factor of S, or with natural-gradient steps on (m, S) (Salimbeni et al. 2018; the step is
`naturalStepFullRank`). `svgpLikelihoods` is the table of likelihoods: Gaussian (closed-form expectation), Bernoulli (probit or logit), Poisson,
Student-t and ordinal probit, the others by Gauss-Hermite quadrature over each point's marginal. `svgpElbo`, `svgpTerms`, `svgpFullBound`,
`svgpMarginals` and `svgpOptimalQ` (Titsias's closed-form optimum) expose the bound; the tape logs `svgp/elbo`, `svgp/expectedLogLik`, `svgp/kl`,
`svgp/hyper`, `svgp/likelihood` and `svgp/inducing`. Checked against the exact GP (the bound at the optimal q is the exact log marginal likelihood to
1e-8 for Z = X, the predictions agree to 1e-6), the sparse VFE bound, the unbiasedness of the minibatch bound, EP and NUTS on a Bernoulli problem, and
finite differences of the bound in every parameter.

Wave 1, the structure (omai-engine, `probprog/variational`, new; no change of behaviour, proved by a baseline of 205 method runs, 68 runs of `svi()`, an
amortised guide, VMP and the check verdicts of every kind on the 27 benchmark models, identical to the last bit before and after): the variational code is one
folder, `omai-engine/probprog/variational` (`registry/`, `estimators/`, `guides/`, `engines/`, `methods/`, and `diagnostics/`, `params/`, `suite/` empty for
the next waves), moved with `git mv`; `omai-engine/probprog` and `omai-engine/probprog/inference` export every name they exported. New: a registry of three
tables, `estimators` (8 entries), `guides` (10) and `inits` (2), built with `defineEstimator`, `defineGuide` and `defineInit`, each entry declaring its summary,
a `check` verdict, its knobs as a `Space`, `bound` (`lower`, `upper`, `surrogate`, `none`), `discrete` and `reparameterised`; the guide choice, the guide knobs,
the estimator choice and the Laplace start of every method are reads of the tables, not of lists kept in five places. One factory, `variationalMethod`, builds
`svi`, `svi-trace-graph`, `svi-trace-enum`, `svi-stl`, `svi-renyi`, `svi-structured`, `svi-mixture` and the amortised method from a `VariationalSpec`, with one
posterior builder (`variationalPosterior`); `variationalMethod`, `guideMakers`, `guideKnobs` and `optimiserKnobs` are public. The plain `svi` method gains
what the family has (the low-rank, flow and Laplace guides, `schedule`, the gradient variance, `svi/gradNorm`, a hand-written guide through its options)
with defaults that reproduce its old runs; `autoLaplace` is reachable from a method; `optimiser` is accepted by `SviOptions` (`optimizer` stays as an alias) and
`svi-natural` takes `guide` as well as `family`.

Wave 2c, the driver and its safety (omai-engine, `probprog/variational/engines` and `methods`; gaps 3, 4, 5, 6, 7, 17, 19 and 25 of the audit; every number
it quotes was measured before and after, the audit's 666 runs being the starting point). A run of `svi` that goes wrong now ends `diverged`, with the state rolled
back to the last parameters whose ELBO estimate was healthy, instead of ending `completed` or throwing from a distribution constructor: a non-finite estimate
or gradient, an estimate far below the running median of the last 31 (`blowUp`, default 100 scales), a step that would take a parameter beyond `maxParam` (1e6
on the unconstrained scale), and an estimator that throws once the run has started (five runs of the audit threw "scale must be positive"; the RealNVP flow that
reached an ELBO of -2.4e17, an sd ratio of 9e29 and a mean error of 9e9 is flagged at step 384 to 977 with its reason). The `tol` rule reads a moving average of the
ELBO (time scale `window`, 50 steps), checks every `window` steps, needs `patience` quiet checks (3) and `minSteps` (100): it stopped at step 2 with sd ratios of 0.007
and mean errors up to 7.7 before, and stops at 350 to 450 steps with errors up to 0.3 at `tol` 1e-2. A run that used its budget is judged by a trend test on block
means of the whole ELBO trace: `completed` when it is no longer rising significantly, `stopped` (reason `budget`) when it was (Poisson regression at the default
learning rate, mean error 1.42, and the Gaussian process at 9.5 and 8.4 now say so; `svi()` of 25 to 40 steps says `stopped`). `restarts` runs independent starts for a
pilot of `restartSteps` and continues the best by the median of its last 31 estimates (the Gaussian-process regression at seed 3, 244 nats under the evidence from one
start, is within 8 with eight; the tape logs `svi/start`). `clipNorm`, `warmup`, `average` (a running average of the parameters read by the posterior), `initScale`
and an `init` strategy (`median`, `mean`, `prior` beside `random` and `laplace`) are knobs, all defaulting to the old behaviour. `sviSignals` and `sviParams` give
a state's status, reason, whether it settled, the restarts, the winning start and the final smoothed ELBO. `svi-natural` takes its step by a line search on the
sampled ELBO (`lineSearch`, 8 halvings) and no longer diverges silently on models that are not conjugate to a Gaussian guide (mean errors of 1e16 on gamma-Poisson,
3e5 on the ordered mixture, 253 on Poisson regression, 2.5e4 on radon, 4e6 on the network and 1.5e7 on the Gaussian process became 0.02, 0.03, 2.0, 0.31, 1.4 and 3.1 at
400 steps); its check is unchanged. The index draw of a subsampled plate is `random.subsample`, in time proportional to the batch (0.97 ms per step at n = 20,000
with batches of 200 became 0.14 ms; seeded runs of subsampled plates draw other batches), and `subsample` is a knob of the variational methods. `svi()` refuses a model
with no continuous latent site with the method's sentence.

- Wave 3b, forward-KL family (gap 27, part): four estimators in the `estimators` table and four method kinds. `forwardKl` (`forwardKlElbo`,
  kind `svi-forward-kl`) is the wake-phi step of reweighted wake-sleep (Bornschein and Bengio 2015): the guide is fitted to the forward KL
  by self-normalised importance weighting of its own held draws, so it needs no reparameterised sampler and works for discrete guide sites;
  `bound: 'none'`, and the reported number is the importance estimate of the log evidence; `modelStep: 'wake'` adds the wake-theta gradient of
  the model's own parameters. A Gaussian guide fitted this way matches the posterior moments (conjugate normal: mean 0.9955 and sd 0.7043
  against 1 and 0.7071), and on a bimodal posterior it covers both modes (mean -0.006, sd 1.99, the grid's moments 0 and about 2.0) where the
  ELBO fit from the same start picks one (mean 1.91, sd 0.17). `cubo` (`cuboElbo`, `svi-cubo`) is the chi upper bound of Dieng et al. 2017 in
  the log-sum-exp form, `bound: 'upper'` (`svi/elbo` is minus the estimate, so `svi/loss` is the bound); `chiUpperBound` evaluates it on the draws
  of a fitted guide, next to `importanceBound`'s lower estimate. `fDivergence` (`fDivergenceElbo`, `svi-f-divergence`) is the f-VI objective of
  Wan, Li and Hovakimyan 2020 with the generator table `fDivergences` (reverse and forward KL, Hellinger, chi-square, Jensen-Shannon, total
  variation, alpha): the reverse-KL generator has the gradient of `traceElbo` at a fixed key to 1e-10, the forward-KL generator the closed-form
  gradient of KL(posterior || q) in expectation; `bound: 'none'`. `tailAdaptive` (`tailAdaptiveElbo`, `svi-tail-adaptive`) is the tail-adaptive
  gradient of Wang, Liu and Liu 2018 with the paper's rank weights or Pareto-smoothed weights of a tail-limited power (k-hat from
  `paretoSmoothedWeights`); `bound: 'surrogate'`. The mass-covering objectives are estimated from the guide's own draws and have no signal where
  the guide has no mass: from a narrow start far from the posterior the f-divergence and CUBO fits ran away, from a broad one (`initScale` 1)
  they recover the posterior, and the entries and the methods say so. No existing number changed.
- Wave 3b, deterministic ADVI and linear-response covariances (gap 27, part): `dadvi` (kind `svi-deterministic`, `deterministicSviMethod`) fits
  a mean-field or full-rank Gaussian on the unconstrained scale by maximising the sample-average ELBO over S base draws held fixed
  (Giordano, Ingram and Broderick 2024) with the library's L-BFGS: a smooth deterministic objective, no step size, a gradient at rounding
  level at the end (a correlated Gaussian: 13 to 18 iterations, 0.1 s). The knobs are `guide` (the Gaussian guides of the registry), `draws`
  (S, default 30), `matchMoments` (centre and whiten the draws, which makes the objective exact for a Gaussian target), `seed`, `optimiser`
  (`lbfgs`), `maxIterations`, `gradTol`, `initScale`, `init`, `checkDraws` and `linearResponse`. The fit record reports the objective at the
  solution, its standard error (sd / sqrt(S) of the S terms), the ELBO of the same Gaussian on fresh draws and the finite-S bias, the
  optimism of the optimum on its own draws (Poisson-normal target against a quadrature ELBO: 0.13 nats on average at S = 6, 0.02 at S = 100).
  Against closed forms: the mean-field sd of a correlated Gaussian is sqrt(1 - rho^2) and the full-rank factor the Cholesky factor of the target, to
  1e-8. `linearResponseCovariance(model, fit)` (Giordano, Broderick and Jordan 2018, and its deterministic-ADVI form) corrects the covariance
  by the mean block of the inverse of minus the Hessian of the objective over all variational parameters: the exact covariance of a Gaussian
  target to 1e-6 (rho = 0.95 and a three-dimensional case with unequal variances, for both families, even from the parameters of a stochastic
  `svi` fit through `gaussianFitOf`), and on the logistic regression benchmark standard deviations within 1.5% of the grid quadrature
  (0.3423, 0.3729, 0.3114 against 0.3454, 0.3723, 0.3157; the mean-field fit has 0.3298, 0.3786, 0.3076). A point that is not a
  maximum of the objective is refused with the reason. `svi/elbo` of the method is the sample-average ELBO, described on the contract as not a
  bound; the paths of its own are `dadvi/*`. No existing number changed.
- Wave 3a, gaps 21 and 22: typed parameters of a guide and the tensor sweep of the variational files; no number moves. The wave-1 baseline
  script (205 method runs, 68 plain `svi()` runs, the amortised guide and VMP; 143,708 values) and an extra baseline for what it does not reach
  (the loop's knobs, restarts, averaging, a serialised and resumed state, the natural-gradient algorithm, a simplex point mass, a subsampled
  plate, the structured guide's 25 structures, the learned baseline with a parent; 8,790 values) give the same numbers, tape paths and
  refusal sentences before and after, compared with `Object.is`; the plain `svi` runs take within -1.6 to +2.8 percent of the time (minimum of
  three runs of 31, six cases). New: `omai-engine/probprog/variational/params` (`GuideSpec`, `GuideParams`, `guideSpec`, `fromRecord`,
  `toRecord`, `constrain`, `unconstrain`, `OptimiserState`, `typedOptimiser`, `checkDraw`, `Constrained` and `Unconstrained`). A guide's parameters
  are declared once as a spec (a family per site: `meanField`, `delta`, `fullRank`, `lowRank`, `laplace`, `structured`, `flow`, `mixture`,
  `encoder`, `discrete`, `count`, or `free`; its support, its shape, the key of each tensor) and held as one typed record per site; a tensor that is not floating
  point, or whose shape disagrees with its family or with the site the guide declares, is an `OmaiError` with code `shape` that names the site
  when the run starts (`initParams` of the wrong shape included), where it used to surface in an operation or not at all. `SviState.params`,
  `.good` and `.averaged` are `GuideParams<'unconstrained'>` and `GaussianNaturalState.params` is `GuideParams<'constrained'>`; `SviState.optState`
  is `OptimiserState`; `SviResult.params`, `sviParams`, the tape (`svi/params/*`) and the serialised state keep the string-keyed form, so a stored
  state restores; `sviGuideParams` and `guideSpecOf` are new. The guides declare `paramsKind` and the registry entries `params`. `particle`
  checks each draw of the guide against the event shape and the plates of the model site that takes it, and when the model fails on a draw it
  names the draw that does not fit. The methods read the constrained parameters of a state from the spec, not from a second run of the guide.
  The sweep: the hand-built numeric arrays of the variational files became tensor operations where they were data (the diagonal natural step,
  the digits of an enumerated cell, the learned baseline's recursive least squares, the masks and initial parameters of the structured guide,
  the marginals of the Laplace fit, the draws of a hand-written guide, the Pathfinder weights, the argmax of the mixture guide) and the rest is
  classified in the report of the wave. API: `naturalStepDiagonal`, `laplaceFit`, `laplaceAt`, `renyiBound` and the Gaussian of
  `structuredInitialParams` take tensor-likes; `GaussianStep` and the `mean` and `variance` of `gradientMoments` are tensors, not typed arrays.

- Wave 3b-ii, gap 18: an automatic guide for discrete latents, and the ways to fit it. `autoDiscrete` (registry guide, group `discrete`,
  `discrete: 'score'`, `bound: 'lower'`) is mean field over every latent site: a normal on the unconstrained scale for each continuous
  site, and for each discrete one a Bernoulli, a categorical (any finite integer range, shifted to its lowest value), a one-hot
  categorical or a Poisson (the integers from some value up, which `guideSites` refused) with learned logits or rate per element of the
  site's plates, so a subsampled plate subsamples them. `traceDiscrete` (`discreteElbo`) sums over the joint states of the guide's discrete
  sites when they fit in `maxCells` and otherwise scores them with the Rao-Blackwellised score function and a baseline, the choice made once
  from the cells of the guide (`svi/diag/enumerated`). `relaxed` (`relaxedElbo`) is the Concrete / Gumbel-softmax relaxation (Maddison et
  al. and Jang et al. 2017) of the Bernoulli and one-hot sites of the guide and of the model, with a temperature and an annealing schedule
  (`temperature`, `temperatureEnd`, `annealSteps`, `anneal`): the model is evaluated on the relaxed values, its prior at the site replaced by
  the Concrete one, and the objective is the ELBO of the relaxed model, so the entry declares `discrete: 'relaxed'` and `bound: 'none'`.
  `straightThrough` (`straightThroughElbo`) draws exactly hard values and passes the gradient of the relaxed draw, the model scoring the
  hard value under its own discrete density, so its number is the ELBO of the discrete guide (`bound: 'lower'`, with a biased gradient).
  Validity: a relaxed value stands for a discrete one only where the model reads it through a smooth function (a `oneHotCategorical`
  contracted with a matrix, a `bernoulli` used as a number). `relaxationReport` runs the program with a tagged interior value at each site
  and records the operations that read it as an index (`take`, a cast to an integer) or through a step (a comparison): the methods
  `svi-relaxed` and `svi-straight-through` refuse an integer `categorical` site, an index use (both) and a step use (the Concrete one), naming the
  site and the operation, where the straight-through form evaluates only the hard values and accepts the step. The kinds are `svi-discrete`
  (`estimator`: `auto`, `score`, `enumerate`), `svi-relaxed` and `svi-straight-through`, on a `VariationalSpec.check` hook (a method for
  discrete latents has no use for a continuous one: the other SVI methods still refuse a model with none), and `svi()` accepts `autoDiscrete`
  on a model with only discrete latents. Verified against references that do not use the code: on a mixture of three rows and three components
  (27 joint states) the exact ELBO and its gradient by enumeration, which the score-function estimators match (the plain one, the
  Rao-Blackwellised one with each baseline: every coordinate within 2 standard errors), and the fit by enumeration recovers the exact
  posterior marginals to 0.02 with an ELBO within 0.01 of the log evidence; a coupled model whose mean-field optimum, from coordinate ascent
  written in plain numbers, is reached to 0.01 with an ELBO 0.026 below the evidence; the best Poisson on an unbounded site found by search; the
  Concrete ELBO of one binary site by quadrature (its estimates average to the integral, its fit reaches the integral's optimum, whose
  logit error against the exact posterior falls 0.395, 0.275, 0.215, 0.175 over temperatures 2, 1, 0.5, 0.25) and the reparameterised
  gradient against finite differences (1.3e-9); the straight-through value is the exact ELBO in expectation. On the ordered mixture benchmark
  `svi-discrete` gives the means -1.83 and 2.28 of `svi` (-1.86 and 2.29). The suite's `viFamilyOfGuide` has
  `autoDiscrete: 'mean-field'` (the one line of the suite this change needed), and the default grid has five settings more (33 to 38:
  `autoNormal/traceDiscrete`, `autoNormal/vimco`, `autoNormal/relaxed`, `autoNormal/straightThrough`, `autoDiscrete/trace`), so
  `make vi-digest-check` lists their cells as new until the digest is accepted.
- Wave 3b-ii: VIMCO (Mnih and Rezende 2016). `vimcoElbo` (registry `vimco`, `bound: 'lower'`, `discrete: 'score'`; method `svi-vimco`) is the
  importance-weighted bound of K draws with the score function for the guide's non-reparameterised sites and, for each draw, the bound
  recomputed with that draw's weight replaced by the geometric mean of the others' as its baseline (`vimcoBaselines`), the reparameterised sites
  keeping their pathwise gradient. Against the exact bound of the 27-state guide (the sum over all 27^K tuples of states) its gradient is
  unbiased at K = 2 and 3, with and without the baseline; the baseline cuts the total variance 13.9-fold at K = 3 (34.7 against 481.5), and
  it is below the plain score-function ELBO averaging the same three draws (124). The same point measured for the library's other control
  variates (total variance of the gradient, one draw): plain 370, moving average 72, Rao-Blackwellised 50, with a moving average 16, learned
  linear 16. REBAR and RELAX are not built, nor the input-dependent network baseline of NVIL; the learned linear baseline of `traceGraphElbo`
  regresses on the site's parents only.
- Wave 2e, gap `laplace-degenerate-mode`: the Laplace method says when there is no mode. The log density of a centred hierarchy grows without
  bound as a scale goes to 0 (into a spike of vanishing width for Neal's funnel), so MAP and Laplace are ill-posed there, and the method
  ended `completed` with a normal of covariance 1e-30. It now reads `diagnoseMode` at the Hessian and ends `diverged` with a posterior that has
  no draws, the reason (`degenerateReason`: the density is unbounded towards a scale of 0, use the non-centred parameterisation or a sampler),
  the findings and the mode it reached (`degeneratePosterior`, exported with the reason); the one-call `laplaceApproximation` keeps its report
  in the diagnostics. The suite's targets declare it with a new expectation field, `ends: 'diverged'` (the centred eight schools, Neal's funnel
  and radon under Laplace, the point-mass guide on the centred eight schools), and the matrix gives the cell the library's reason; the
  non-centred forms are unchanged. The Laplace setting's budget was 50 steps, which left fifty coordinates and the volatility model with the
  point estimate of an optimiser still climbing (sd 0): it is now 1002 (the method's own cap and the Hessian; it ends when the optimiser
  converges), and a partial posterior is read as `stopped`, so such a run is `unconverged`. The six cells that are a mode against a mean (a
  joint mode is not the mode of a marginal, a hump is not the posterior) are declared by their targets with the reason.
- Wave 2e, gap `optimiser-sensitivity`: decided, not defaulted. Plain SGD at 0.01, 0.003, 0.001, 3e-4 and 1e-4 on the Poisson regression, the
  network, the ordered mixture and the Gaussian process: 0.01 is flagged diverged within two to four steps where the gradient is large, 3e-4
  converges on the Poisson regression only, and none of the rates settles the others, so a per-optimiser default would diverge on one target
  or not settle on another (and Adam's numbers must not move). The `learningRate` knob's description says so, and the four SGD cells are
  declared by their targets (`optimisers` is a new field of a setting selector). RMSprop, Adagrad and ADVI at fixed rates stay open.
- Wave 2e, gap `pathfinder-quality`: the default history of Pathfinder's L-BFGS paths is the larger of 10 and the number of coordinates (at
  most 100; `memory: 0` is that rule, in `pathfinderAlgorithm` and the method). A history of 10 cannot describe the dependence of fifty
  coordinates: the sds of the fifty-dimensional correlated Gaussian were 0.30 to 0.85 of the target's after 150 iterations, and are 0.89 to 1.19
  with the new default (mean error 0.22 against 0.29). With at most 10 coordinates the draws are bit for bit what they were.
- Wave 2e, gap `high-dimension-budget`: the budget of the thirty- and fifty-coordinate targets from measurement. Three times the steps of the
  default grid gives the thirty-feature logistic regression five agreeing cells more (`budget: 3`), twice the steps gives the volatility model the
  low-rank and structured guides (`budget: 2`), and the fifty-dimensional Gaussian gains none (the full-rank and structured fits with sticking the
  landing get wider as they run, on all three targets). The digest of the default grid (1,344 cells) takes 1,261 s against 1,101 s before. Over the grid the four gaps moved 88 cells and left 1,256
  identical: wrong 123 to 107, diverged 13 to 10, unconverged 142 to 135, agrees 639 to 649, differs as declared 323 to 339, refused 104 to 104; the
  moved cells are the gaps' own, the budget of the two targets (57 cells with the same verdict and different numbers) and the new history of
  Pathfinder on the 12-coordinate state-space target (one cell, sd ratio 1.02 to 1.03) and the reason of Laplace on the centred eight schools
  (one cell, same verdict). The digest baseline is not accepted.
- Wave 4b, gap 26 and the flow findings of the audit: two flow guides built on the library's bijectors, both numerically safe, as entries
  of the `guides` table (group `structured`, `bound: 'lower'`, reparameterised, parameters of family `flow`) and so offered by `svi-structured`.
  `autoMafNormal` is the masked autoregressive flow (Papamakarios, Pavlakou and Murray 2017): a standard normal pushed through layers
  z_i = u_i exp(s_i(z_<i)) + m_i(z_<i) with a MADE conditioner, the coordinates reversed between layers; a draw takes D passes of the
  conditioner and the log-determinant is read from the last of them (`mafLayer`, half the cost of `bijectors.autoregressive`).
  `autoSplineFlowNormal` is the neural spline flow (Durkan et al. 2019): rational-quadratic spline coupling layers
  (`bijectors.rationalQuadraticCoupling`) on [-bound, bound] with identity tails, an unconditional spline for a one-dimensional latent. What
  makes them safe where the RealNVP `coupling` flow of `autoFlowNormal` was not (ELBO -2.4e17 on the non-centred funnel): every layer
  starts at the identity (zero output weights; the spline's output bias at equal bins and slope one), the log-scale of a MAF layer is
  `bound tanh(raw / bound)` so a layer scales a coordinate by at most exp(3), a spline layer maps its interval onto itself with floors on
  bin sizes and slopes so its output cannot grow, the conditioner's output is divided by its width (without it a width of 32 at learning
  rate 0.02 sent the scale of a spline guide to 0.005 in 200 steps), and the log-determinant is a sum of the logarithms of bounded or
  positive quantities. Checked against the Jacobian of the forward map: the log-determinant of every layer (random parameters, random
  inputs, inside and beyond the spline's interval) equals the log absolute determinant of the autodiff Jacobian to 1e-11 and of a
  five-point finite-difference Jacobian to 1e-8, and the inverse recovers the input to 1e-8; at parameters a thousand times too large both
  stay finite while an affine coupling layer overflows. On Haario's banana (a normalised density, log evidence 0, 3,000 steps, 4,000 fresh
  draws for the bound): full-rank Gaussian -0.568 nats, MAF -0.336, spline flow -0.182 (seeds 2 and 3: -0.142 and -0.247), and the
  correlation of x0^2 with x1, 0.943 by quadrature, is -0.01 for the Gaussian, 0.71 for MAF and 0.70 for the spline flow. The spline flow
  is slow (about eight times an inverse autoregressive flow per step) and needs a few thousand steps on a curved ridge.
- Wave 4b, gap 27 (the semi-implicit family): `autoSemiImplicit`, semi-implicit variational inference (Yin and Zhou 2018, arXiv:1805.11183), a
  guide whose density is q(z) = E over psi ~ q(psi) of N(z; mu(psi), Sigma) with psi a learned map of noise (`mixing`: `mlp`, one tanh hidden
  layer, or `linear`, which makes q a Gaussian with a full-rank covariance), as an entry of the `guides` table (group `semiImplicit`,
  `bound: 'lower'`, reparameterised, family `flow`) and the method kind `svi-semi-implicit` (the guide, the plain `trace` estimator, not
  sticking the landing, whose dropped term is not zero in mean for a mixture). The guide scores the K-sample surrogate: the draw z comes from
  psi_0 and its log density is the log of the mean of the Gaussian densities of psi_0 and `inner` (K) further draws, so the objective
  E[log p - log q_K] is below the ELBO of the guide for every K, rises with K and reaches it as K grows (stated in the registry note and
  on the tape). Checked against closed forms with the linear map, where q is a Gaussian: E log q_K at K = 0, 1, 4, 16, 64, 400 is -1.786, -2.270,
  -2.710, -3.055, -3.178, -3.230, between minus the entropy of the conditional Gaussian (-1.788, K = 0) and of the whole Gaussian (-3.240,
  K -> infinity), and the bound is below the closed-form ELBO at every K. On an even mixture of two Gaussians at -3 and 3 (K = 50, 6,000 steps)
  the guide puts 0.506 of its mass above zero where the grid says 0.5, and a mean-field normal puts 0.000 on one side. Measured limit: on
  a 0.3 / 0.7 mixture the fit also finds both modes but splits the mass about 0.5 / 0.5 (0.506 and 0.509 at two seeds and K = 50 and 300; the
  ELBO of the equal split is 0.09 nats below the exact one, less than the bias of the surrogate); with 20 inner draws, 8 particles and no
  iterate averaging a start of the mixing map at 0.3 (`mixingScale`) ended in one mode, with 50 inner draws and 16 particles it did not.
- Wave 4b (boosted variational inference): `boostedAlgorithm` (`probprog/variational/engines/boosted.ts`) and the method kind `svi-boosted`
  (`boostedSviMethod`; knobs `components`, `stepSchedule`, `inner`, `weight`, `numParticles`, `learningRate`, `candidates`, `elboDraws`; tape
  `boost/elbo`, `boost/weight`, `boost/components`): a mixture of Gaussians over the unconstrained latent vector grown one component per step
  after Guo et al. 2016 (arXiv:1611.05559), Miller, Foti and Adams 2016 (arXiv:1611.06585) and Locatello et al. 2018 (arXiv:1806.02185).
  Each stage is the plain `svi` on the `autoMixtureNormal` guide of t components with the components found so far held fixed (an optimiser
  wrapper zeroes their gradient rows), the components summed out exactly by `traceEnumElbo`, so it fits the new component, and with the
  `learned` schedule its weight, to the ELBO of the grown mixture, whose gradient is the residual log p - log q_{t-1}; `frankWolfe` fixes the
  weight at 2 / (t + 2) and `constant` at a given value. The new component starts at the candidate with the largest residual among those
  plausible under p (the residual alone is largest in the far tail, where q falls faster than p). The ELBO of the mixture after each component
  is estimated at fresh draws and is a lower bound on the log evidence. Checked on an even mixture of N(-3, 0.5^2) and N(3, 0.5^2) (the
  log evidence is 0): ELBO -0.708, -0.014, -0.004 for one, two and three components (the third has nothing to add, and does not lower
  it beyond the noise); two components sit at -3.02 and 2.95 with weights 0.455 and 0.498 against 0.5 and 0.5 from a grid; on a 0.3 / 0.7
  mixture the weights are 0.282 and 0.718 (seed 1) and 0.302 and 0.698 (seed 2) against 0.3 and 0.7; Frank-Wolfe gives weights 1/3 and 2/3 and
  an ELBO of -0.062 against -0.014 for the learned weight; on a Gaussian posterior with a closed-form evidence (-1.949) one component
  is at -1.976 and two more do not change it (-1.979, -1.971).
- Wave 4b (SVGD as a method on programs): `svgdProgramAlgorithm` and `svgdPosterior` (`probprog/variational/engines/svgd.ts`) and the method kind
  `svgd` (`svgdMethod`; knobs `particles`, `kernel`, `bandwidth`, `spread`, `optimiser`, `schedule`, `learningRate`, `tol`; tape `svgd/logDensity`,
  `svgd/bandwidth`, `svgd/change`, `svgd/particles`): Stein variational gradient descent (Liu and Wang 2016, arXiv:1608.04471) with the particles in
  the unconstrained space of the program's continuous latent sites, the Stein direction on tensors (`svgdTensorDirection`, for any stationary
  kernel of `omai-engine/kernels`, here `rbfKernel` and `rationalQuadraticKernel`; the repulsion is the gradient of the Gram matrix's column sums,
  which equals the gradient of the kernel in the sending particle for a stationary kernel) with the median heuristic for the length scale
  (`medianBandwidth` of `omai-engine/sampling`), the step taken by an optimiser of the `optimisers` table (Adam by default, Adagrad as in the paper) and
  the posterior the particles mapped back to the sites' supports as equally weighted draws (form `samples`, no density, no evidence:
  `bound: none`). Checked: the tensor direction equals `svgdDirection` of the sampling domain to 2e-16 (RBF, three bandwidths) and a hand-written
  direction to 1e-12 (rational quadratic); one particle is MAP (1.2 to 1e-5 on the conjugate normal); fifty particles on that posterior (N(1.2, 0.8))
  give mean 1.20 and variance 0.75 (the usual under-dispersion of a finite particle set); on a Gaussian with correlation 0.9 the particles have
  correlation 0.899 and variances 0.906 and 0.907 (exact 1) where the mean-field SVI fit has correlation 0 (asserted below 0.1) and a standard deviation below 0.6 (sqrt(1 - rho^2) = 0.44 in theory); on an
  even mixture at -3 and 3 the particles sit on both modes (62 % on the right one at seed 1, asserted between 30 and 70 %, and at least 95 % within 1.5 of a mode).
- Wave 4b (hierarchical guide): what `autoStructured` already covers of a hierarchy, and `autoHierarchical` for what it does not. On the centred
  eight schools `autoStructured` has the blocks mu, tau (depending on mu, a co-parent of theta) and theta (diagonal, depending on mu and tau), so
  each local mean is a learned linear function of the globals; its conditionals have a constant variance, so it cannot follow a funnel,
  where the spread of the local effects shrinks with the global scale. `autoHierarchical` (`guides/guides-hierarchical.ts`, an entry of the
  `guides` table in the `structured` group with its own verdict, `no hierarchy` for a model without a latent site outside every plate and
  one inside) is a full-rank Gaussian over the global latents (the sites outside every plate) and, for each local coordinate, a Gaussian
  whose mean and log-scale are both learned linear functions of the global deviations, u_i = loc_i + sum_j B_ij z_j + exp(sum_j C_ij z_j) l_i e_i
  (hierarchical variational models, Ranganath, Tran and Blei 2016, arXiv:1511.02386; the conditional guides of Pyro's
  `AutoHierarchicalNormalMessenger` and ASVI, arXiv:2002.00643). The density is exact (a triangular map: `hierarchicalNormal` integrates to one on a
  grid to 1e-3 and its mean log density is minus its closed-form entropy to 0.02), the bound is a lower bound, and the parameters are the
  structured family (`auto_loc`, `auto_dep`, `auto_scale_tril`) plus the free `auto_scale_dep`. Measured on the centred eight schools against the exact
  grid (2,500 steps, sticking the landing, iterate average 300), the sd ratio of tau at seeds 0, 1 and 2: `autoHierarchical` 0.67, 0.68, 0.77;
  `autoStructured` 0.16, 0.32, 0.33; full-rank 0.11, 0.26, 0.37; mean-field 0.43, 0.45, 0.43; on the radon counties the guide is no worse than the structured one (tau
  sd ratio 0.75 against 0.71, mean error 0.01 against 0.11 reference sd). The sd ratios of the eight effects are 0.76 to 0.87 against 0.65 to 0.76.
- Wave 4a, gap 30: the refusal of `svi-conjugate-natural` names its cause. `conjugateNaturalVerdict` (`svi-conjugate-verdict.ts`) is its `check`: it applies
  where every latent is a conjugate prior of observed nodes (the three conjugate benchmark models, as before) and otherwise starts
  "no usable conjugate structure for <the latents>" and goes on with the first one in the model and what breaks it: a likelihood that
  reads it in no conjugate pair ("'y' (bernoulli) reads 'w' (normal) in no conjugate pair of the library" on the logistic regression), a latent built on
  it (a hierarchy: "the latent 'theta' (normal) is built on 'mu' (normal): two levels of latents have no single conjugate step"), a derived node
  (the non-centred eight schools), a recurrence (the state-space models), or, where a pair exists, the condition that fails (a scale
  that depends on a latent, a prior with a latent parameter); the hint says `use svi-natural (any differentiable model, a Gaussian guide) or
svi`. The models with no observed node say so ("observed nodes have no likelihood: ..."). 24 of the 27 benchmark models are refused as before,
  with these sentences; `conjugateMethod`'s own sentence is unchanged.
- Wave 4a, gap 23, structured variational message passing: `structuredVmpAlgorithm` (`omai-engine/message-passing`) keeps groups of Gaussian
  variables together in a mean-field run. The groups are name lists or the blocks of `gaussian-joint` factors (`gaussianBlocks`); each sweep
  sends the variational messages outside the groups and then updates each group at once from the expected logs of its factors, whose cross
  precisions are read from the operators' variational rules by probing (the message to a port is affine in the means of the group's other
  ports, with slope minus the cross precision, checked at three points), so the Gaussian operators need no new rule. A factor that ties two
  variables of a group and reads another random variable outside it is refused by name (its message there needs their covariance). On a
  correlated bivariate Gaussian mean-field message passing has the exact means and sds of `sqrt(1 - rho^2)` times the true ones (rho 0.3, 0.8, -0.95: to
  1e-8), one group recovers the covariance to 1e-8, and on a chain of three the grouping of the first two has the closed-form block variances
  (the inverse of the top-left block of the precision matrix, between the mean-field and the exact ones). There is no bound on its tape: the
  expected log of an operator assumes independent ports.
- Wave 4a, gap 23, stochastic natural-gradient VI over a factor graph: `stochasticVmpAlgorithm` and the method kind `svi-graph` (`graphSviMethod`).
  The variables of a compiled graph are split into globals (the sites without the chosen plate's dimension) and rows (the connected components
  of the rest; with every latent global, the observations are the rows); each step updates the local messages of a minibatch of rows by their
  variational rules and takes a natural-gradient step of the globals, `lambda <- (1 - rho) lambda + rho (prior messages + N / B row messages)`,
  `rho = (t + tau)^(-kappa)` (Hoffman et al. 2013). Knobs `plate`, `batch`, `tau`, `kappa`, `schedule`, `localSweeps`, `start`, `elboEvery`, `tol`.
  With the whole data as the batch, rate one and one local sweep a step equals one sweep of batch `vmpAlgorithm` in the same order bit for bit
  (a Gaussian hierarchy, tested with `toEqual`). Against batch variational message passing: the hierarchy's global mean (12 groups) is within 1.1%
  in its information vector and exact in its precision on minibatches of 3 after 4,000 steps at kappa 0.75 (0.3% at kappa 1); a Dirichlet,
  categorical, Gaussian mixture of 60 points from the same random start reaches the batch coordinate-ascent fixed point within 0.9% in every global
  natural parameter (minibatches of 12, kappa 0.8, 3,000 steps; 0.4% at kappa 1); on LDA-lite whole-data steps equal batch VB to 1e-6 in the topics,
  the mixtures and the labels, and minibatches of one document are within 0.009 in the topic and mixture means with the bound -25.170 against batch
  -25.167 (the exact log evidence is -22.653). `check` accepts 11 of the 27 benchmark models (the three conjugate ones, the logistic and probit
  regressions, the Gaussian mixture, TrueSkill, LDA-lite, item response, stick-breaking and clutter) and refuses the rest by name: a factor with only a numeric variational
  rule ("the factor factor:tau#0 (prior-site) has only a numeric variational rule ..."), with none (`greater-than`), a graph that does not compile, a
  recurrence, or no observed node. Mixtures need the random start (`start: 'random'`, `randomLocalStart`): from flat messages they stay on the symmetric point.
- Wave 4a, gap 23, collapsed variational inference: `collapsedMixtureAlgorithm` (CVB0, Teh, Newman and Welling 2006; Asuncion et al. 2009) and
  `meanFieldMixtureAlgorithm` (the uncollapsed reference) for a Dirichlet-categorical latent (a mixture, a topic model) with a categorical
  or a known-variance Gaussian emission, `mixtureBounds` (the mean-field, weights-collapsed and fully collapsed bounds of one set of label
  probabilities, with exact expectations: the counts are Poisson-binomial, checked against the sum over all 2^15 labellings to 1e-9),
  `mixtureExactPosterior` (the labels by enumeration, with the probability that two tokens share a component) and `mixtureLogJoint`, and the method
  kind `svi-collapsed` (`collapsedSviMethod`), which reads a spec's compiled graph for the structure and accepts LDA-lite alone of the 27 models.
  On LDA-lite (15 tokens, 2^15 labellings) the mean absolute error of the probability of topic 1 against the exact posterior is 0.230 for
  coordinate-ascent VB, 0.190 with the weights collapsed and 0.113 with everything collapsed, and of the probability that two tokens share
  a topic 0.312, 0.229 and 0.104; on a Gaussian mixture of ten points the last is 0.088, 0.070 and 0.028. The bounds are ordered for every label
  probability tried, mean field <= weights collapsed <= collapsed <= the log evidence (-22.653 on LDA-lite): at the VB labels -25.167 <= -25.097 <= -24.822,
  and at the CVB0 labels the collapsed bound is -23.675. The spec method's posterior has the labels, the Dirichlet posteriors of the weights
  and of the topics in the spec's shapes, and the collapsed bound as its log evidence.
- The sign of the upper bounds (found by the waves of 3b, checked against closed forms). `Bound: 'upper'` now means what the loop does with it:
  the fit LOWERS an upper bound, `svi/loss` is the estimate and `svi/elbo` is minus it; the description of `svi/elbo` says so for every
  estimator with it, and the posterior of `svi-cubo` carries as `logEvidence` the bound itself (minus the averaged `svi/elbo`; it was the
  averaged `svi/elbo` with the sign it has on the tape, about +7.6 against an evidence of -7.6 on the normal-mean model). `renyi` for a negative
  alpha is declared `none` instead of `upper`: against the closed form of the exact bound of a normal guide on the normal-mean model, the
  exact L_alpha is an upper bound that the posterior minimises (alpha = -1: -7.5276 at a guide 1.4 times as wide and 0.3 sds off, against the
  evidence -7.6116; infinite at 0.7 times as wide), the library's loss is minus the K-sample estimate for every alpha as in Li and Turner 2016
  and NumPyro, which maximises it, and the estimate is below the evidence at small K (K = 2: -7.6954, 0.08 nats below, where the exact bound is
  infinite) and rises towards the exact bound as K grows (K = 50: -7.5282 against -7.5276); its maximum is near the posterior at K = 2 and moves
  to wider guides at K = 20. So the loss is not inverted (it follows the paper), but the number is not a bound; the doc of `renyiElbo` says so
  and `cuboElbo` is the upper bound that is minimised. New test `estimators/elbo-renyi.test.ts`.
- Wave 2e-i, the suite follows the library (gaps 19, 7, 18, 24, 28 and the gap table). **Settings** by rules from the registry: the default grid
  is 72 settings (the `all` grid 231): 33 pairs, twelve variants that turn on a knob of the loop (`~restarts` four more starts of 40 steps,
  `~average` over 100 steps, `~clip` at 10, `~warmup` over 50) on mean-field/trace, full-rank/trace and structured/stl, 25 method rows (one
  for every variational kind of `variationalKinds`, so a kind added to it appears without a line, as `svi-graph` and `svi-collapsed` of wave 4a did; deterministic ADVI with and without linear
  response, forward KL, CUBO, f-divergence, tail-adaptive, discrete, VIMCO, relaxed and straight-through among them) and two rows for the methods
  that are not programs (`svgp`, `bayes-by-backprop`, `viExternalMethods`). The mass-covering estimators (`forwardKl`, `cubo`, `fDivergence`,
  `viBroadStart`) start from a guide of scale one, as their entries say. **Targets**: 35 in 13 difficulties (a new one, `subsampled`):
  `linear-regression-large-data` (two thousand rows, batches of a hundred by `ViTarget.subsample`, the reference the exact posterior of all of
  them), `gaussian-process-fixed-kernel` (the exact GP posterior is the reference of the program fits and of `svgp`), `mixture-labels` (six
  observations, the label probabilities by quadrature are the reference of `autoDiscrete`) and `bayesian-neural-network` now carries the data of
  Bayes by Backprop. **The minimum extension for methods that are not programs**: `ViTarget.external` (the kinds a target carries data for),
  `viApplies` (an external setting has a cell only there) and `ViMatrixOptions.fitters`, the function of each kind from the target's data to normal
  marginals (`svgpViFitter` in `gp`, `bayesByBackpropViFitter` in `learn`, `scripts/vi-fitters.ts`), because `gp` and `learn` import `probprog`; the
  matrix builds the posterior and gives the verdict as for any cell. **What the matrix shows**: 2,452 cells (from 1,056): 1,148 agree, 511 differ as
  declared, 240 refused, 238 unconverged, 273 wrong, 42 diverged, none unclaimed. Averaging brings the radon model for the mean-field guide (mean
  error 0.6 to 0.3 reference sds) and the subsampled regression for all three guides (1.1 to 1.2 to 0.1 to 0.3) inside the tolerance, restarts bring the
  centred GP regression from 8.3 to 2.3 (not inside it), clipping and warm-up gain nothing; `svi-deterministic` with the linear-response covariance
  agrees on 26 of 35 targets (21 without it); CUBO, and in part the f-divergences, the forward KL and the tail-adaptive weights, are unstable (the
  CUBO fit collapses on 31 of 35 targets through the method kind). **The gaps**: `ViGapStatus` has `partly`; of the 30 of the audit 19 are closed,
  10 partly and 1 being investigated; 18 rows of `vi-gaps-found.ts` record what the waves left (REBAR and RELAX, the NVIL baseline, the sleep phase
  of wake-sleep, deterministic ADVI on a subsampled plate and on a smooth GP prior, VOGN and Vadam, full-network and Kronecker Laplace, Bayesian
  convolutions, DAIS guides, the multi-output variational GP, the second variational calibration check, the tape path of the k-hat, the silent
  `initParams`, the pgm mean-field arrays, the Laplace start on a subsampled plate, the mass-covering objectives, `svi-graph` on a model with no local edge, no target for collapsed VI). `algorithms.md` section C,
  `inventory.md` and `svi.md` section 7 (now a status table) are brought up to date.
- The VI digest in two sizes. `make vi-digest-check ARGS="--fast"` runs every setting on twelve cheap targets (`fastTargetNames`: one of almost every
  difficulty, the batch and the two external methods) and compares the registry, a quarter of the time of the full grid (the 2,382 cells measured first took 30 minutes
  on a shared machine; stochastic volatility 317 s, the fifty-dimensional Gaussian 146 s, the subsampled regression 115 s); `make vi-report
ARGS="--digest <file>"` writes the status page from a digest that is not yet accepted. The baseline `vi-digest.json` is not changed: it lists the cells of
  the new settings and targets as new until the main session accepts it after the last merge.
- The failing cells of the matrix are claimed again (`make vi-report-check` is green). `svi-graph` on the five conjugate models whose latents are all global
  (the normal mean, the gamma rate, the Dirichlet, the coin, the collinear regression) threw "the graph has no local edge" when the posterior was read
  and the matrix read it as diverged: `stochasticVmpLocals` now returns the state when there is no local variable (nothing to settle), and the five cells
  agree (mean errors of 0.002 to 0.03 reference sds). Stein variational gradient descent on the non-centred eight schools (the particles sit around the
  joint mode in log tau; 300 particles come much closer) and on the centred funnel (the median-heuristic bandwidth shrinks with the particles that run into
  the neck) is declared by those targets with the measured reasons, and the semi-implicit guide's divergence on the centred Gaussian process regression is a
  gap of its own (`semi-implicit-blowup-singular-kernel`). Seven cells of `vi-digest.json` changed (five diverged to agrees, two wrong to differs as declared);
  the registry section of it carries the two new declarations.

The engine side of moving the AI Field Notes from the aifn engine to omai (the review is `docs/aifn/gaps-review.md`; the request list it reviews is
`OMAI_ENGINE_GAPS.md` in the ml-concepts repository):

- **Changes of behaviour.**
  - `norm(x, ord?, axis?)` follows numpy: a tensor of rank above 2 with no `ord` gives the flat 2-norm, not one norm per matrix, and an `ord` on such a tensor without an axis throws; `cond` passes `[-2, -1]`.
  - The rule-quality measure `'accuracy'` is renamed `'precision'` (it was p / (p + n)); `'rule-accuracy'` is (p + N - n) / (P + N), as in Fürnkranz and Flach. No alias is kept.
  - `kstest` and `ks2samp` return `KsResult`, a `TestResult` with scipy's `statisticLocation` and `statisticSign`.
  - The binomial `linearModel` reports `classes: [0, 1]` and gains `predictProba`.
  - Classifiers on the trainer base map any labels to the sorted training labels (other labels than 0 to k - 1 crashed).
  - `FitOptions` loss, optimizer and epochs are optional (an objective or phases can stand in for them), with a runtime check.
- **Fixes**:
  - `groupDelay` evaluates the numerator and the denominator separately (a Chebyshev type II filter of order 10 at cutoff 0.05 pi: 22.54 samples, it gave 1.28).
  - `dirichletEnergy` is the edge sum, accurate at any scale, with `normalisation: 'gcn'`.
  - `splineFeatures` extrapolates constantly at every degree.
  - `versionSpaceMembers` keeps the empty hypothesis.
  - `pca` and `incrementalPca` accept their `null` defaults.
  - `basisPursuit` takes `method: 'admm' | 'linprog'` and says in `message` which residuals are still above tolerance.
- **Speed**:
  - `rademacherAlgorithm`, `degreesOfFreedomAlgorithm` and `vmdAlgorithm` grow their state in place (20,000 Rademacher draws: 797 to 92 ms; VMD gains `serialise`).
  - `toFlat`, `toVector` and `toArray` copy by a loop (10x); `add`, `sub`, `mul` and `div` of a float64 tensor and a number skip the 0-d tensor (both bit-identical).
  - `cubicSpline` solves banded (1,024 knots: 3.1 s to 2.9 ms; the last bits differ from the dense solve).
  - `enetPath` solves on the Gram matrix for tall data (`precompute`, `lassoCoordinateDescentGramAlgorithm`; four diabetes paths 327 to 15 ms), `groupLassoPath` warm-starts each penalty.
  - The Cholesky solve of the LP, QP and conic solvers is 5x faster.
  - The measurements and decisions are `docs/perf/small-tensor-overhead.md`.
- **Datasets**:
  - `makeBlobs` (centre rows, counts and spreads per centre, a polygon layout).
  - `gaussianClasses` (posterior, log-odds and the exact Bayes error for a shared covariance).
  - `moons` spacing, `makeContextualSbm` by edge probabilities and `blockModelProbabilities`, `pinwheel`, `gaussianRing`, `curve` (and a `'gapped'` design on the named curves), `digitFont`, the low fidelity of `forrester`.
  - The label modifiers take any dataset; `base.largestRemainder`.
- **Learning and statistics**:
  - `harmonicLabels` and `spreadLabels` (exact label propagation and spreading).
  - Self-training's `k_best_per_class` and per-round state.
  - `whitening` (ZCA, PCA, Cholesky) and the provenance of SMOTE-family rows.
  - The folds of `nestedCrossValidation`.
  - AdaBoost `stagedDecisionFunction` and `stagedPredict`.
  - `linear.ridgeLoo` (leave-one-out and GCV over a grid from one SVD).
  - `dists.kstwo` (`kolmogn` moved to `numerics/special`).
  - `random.scrambledHalton` and `random.starDiscrepancy`.
  - `probprog.dic` and `pseudoBmaPlusWeights`; a fixed `range` on `ps()`.
  - DTW `cost: 'squared'`; `proxScad`, `proxMcp`, `proxHardThreshold`, `scadPenalty`, `mcpPenalty`; the CMA-ES `population`.
- **Graphs and environments**: `linkPredictionScores` and `splitEdges`, `weisfeilerLehmanJoint`, grid-world traps that return to the start.
- **Neural networks**:
  - `fit` takes an objective of the parameters and a minibatch, readouts at chosen steps and phases (Adam, then L-BFGS); `mlpClassifier`.
  - GATv2 (`gatConv` `variant: 'v2'`, `GATv2Conv`), `pairNorm` and `PairNorm`, `dropEdge`, stochastic rounding and the clipped share in quantisation.
  - `sparseAttentionMask`, `attentionReach` and `maskDensity`; `linearAttention` states.
  - The beam-search tree, decoding distributions and speculative rounds; HMC trajectories.
  - `layerCost` and `networkCost` from a layer description (`docs/aifn/cost-model.md`).
- **Tuning and ratings**:
  - `bayesianOptimisationAlgorithm` (the posterior in every state; EI, PI, LCB with the Srinivas schedule, Thompson, max-value entropy search; batches by kriging believer, constant liars or Thompson draws).
  - `maxValueEntropySearch`, `maxValueSamples`, `multiPointExpectedImprovement`, `expectedHypervolumeImprovement`, `ucbBeta`, `gpSurrogate`.
  - `tpeAlgorithm` and `tpeProposal`; `simulateSchedule` and `nextParallelAssignment`.
  - `trueskillThroughTime` by expectation propagation on the message-passing operators (the oracle gains the `trueskillthroughtime` reference).
- **Traces**: sub-step events (`docs/design/sub-step-events.md`, the reader `subSteps`); unification takes `occursCheck` and records its rules at the step.

## 0.1.13

Released 2026-11-13. This release covers the whole probabilistic-programming increment: the inference methods, the message-passing
engine and expectation propagation with its compiler and test suite, the validation tables, the Bayesian trees, and the fixes from two
review rounds. The plan is `docs/probprog/PLAN.md` (with its status section), the validation tables are in `docs/probprog/results/`,
and the expectation propagation design is `docs/probprog/ep.md`. The showcase and the proofs of concept (`apps/showcase`, `apps/pocs`)
are private apps and are not part of the packages.

Bayesian trees (omai-engine, `trees`, new `bayesian/` folder; design in `docs/probprog/bayesian-trees.md`): one tree with a conjugate posterior in every
leaf (Normal-Gamma, Dirichlet), the exact evidence and prior of a tree, a myopic grower that takes the split with the largest posterior odds one at a time
(`growBayesTree`), a streaming tree whose leaves add rows to their statistics (precision up, step size 1/precision down), the exact posterior over all trees of
depth two (`enumerateTrees`) and a Metropolis-Hastings sampler over structures (`sampleTrees`), checked against each other.

Second review of the probabilistic-programming code, fixes (2026-11-12; the EP ones are in `docs/probprog/ep-changelog.md`): the odds of a split in
the grower and the stream price each new leaf by the rules it really has (`childRules`; a child that cannot split is a leaf for certain), as the
exact and sampled methods do; `dirichletLeaf` refuses a label outside `0..K-1` instead of dropping the row; `probabilityOfCutIn` gives the
posterior probability that a cut lies in a window (the sum of the rules' expected uses over a window counted a tree once for each cut in it);
`ops.pick` refuses a code that names no entry (it answered the last entry, where `at` and the factor-graph compiler refuse it); Gibbs takes a known
parameter that the likelihood broadcasts to the data (a spread per row beside data `[feature, row]`) as a value for each observation; the
showcase pages say plainly when a run did not settle, say that the trees weighed are up to two levels deep (up to three cuts, with the share of the
tree with no cut), quote the chance of a cut near a greedy cut as a probability, and keep their measured claims as named constants.

Expectation propagation, from a few rules to a suite (omai-engine, `message-passing`, `probprog/model`, `probprog/inference`,
`probprog/ep`; the numbers are those of 2026-11-11, and `docs/probprog/ep-status.md` is generated from the code and says what they are
today). EP stopped being a handful of models that happened to compile and became a capability with a design (`docs/probprog/ep.md`),
a measurement and a proof that a change moved nothing. What a user gets:

- **EP on a model spec.** `epSpecMethod(bound)` compiles a bound spec to a factor graph (`toFactorGraph`) and runs EP with the knobs of
  the engine (schedule, granularity, damping, improper policy, tolerance, sweep cap, restarts) and `power` for fractional EP; its
  `check` names the node and the missing rule when it does not apply. EP runs on all 27 benchmark models (25 as they are, 2 inside a
  grid over hyperparameters). The rules are the engine's 66 factor operators (35 with a closed-form EP message, 30 numeric), 19 of which take a
  power; the message families now include `wishart` and `normal-wishart` beside the Gaussian, gamma, beta, Bernoulli, discrete,
  Dirichlet and normal-gamma ones.
- **What the compiler reads** (beyond the first increment's normal, probit, logistic, conjugate and gate forms): a Gaussian with an
  unknown noise level (`gaussian-gamma-precision`, an EP rule for an observed value and a latent one, the moments of the precision from a
  grid in `log lambda`), the normal-inverse-gamma pair (exact), the numeric likelihood registry (Student-t, Laplace, Poisson and negative
  binomial with a log link, Weibull, ordinal probit and logistic, asymmetric Laplace, binomial and the hurdle count), the two-variable
  numeric site (a random scale or shape beside the location), the multiclass site (softmax and multinomial probit), unary functions of a
  random value (`exp`, `square`, `tanh`, ...), exact numeric priors (half-normal, half-Cauchy, uniform, truncated normal, log-normal),
  gates (`ops.pick`, `where`, `at` over known or random components, switches summed out, random transition rows, a gate whose components
  have gamma precisions of their own), spike and slab, dense Gaussian vectors (Gaussian processes, a Kalman chain with a vector state,
  `gaussian-transition`), a random smoothing parameter on a whole coefficient vector (`gaussian-mv-precision-scale`) and the dense
  non-centred form (`gaussian-mv-function-scale`, the Bayesian GAM on all 12 forms), stick-breaking, and the covariance families
  (`mvn-wishart`, `mvn-normal-wishart`, a bivariate normal with sds and a correlation, `mvn-sd-corr`). The explicit `gate` node of the model
  layer is still reserved and not built; the gate atoms run through the lookups above.
- **Two more methods.** `epGridMethod` (EP inside an evidence-weighted grid over the scalar hyperparameters a custom function reads: a
  Gaussian process length scale, a stochastic-volatility persistence) and `epMultiStartMethod` (EP from several starts of the discrete
  messages, with relabelling and a canonical read-out, the distinct fixed points weighted by their EP evidence), both registered in
  `methodKinds`. `epRoute(bound)` says how EP runs a model (plain, in a grid, or refused) and is the one place that chooses; the three
  methods share one declaration of the run knobs (`epRunKnobs`, per-method defaults) and the grid and multi-start methods take
  `schedule`, `improper`, `restarts` and `power` as plain EP does.
- **What EP reports.** An honest verdict (converged only when every update was recomputed, stalled, degenerate), a damped restart of a
  stalled run, one flat-cavity policy for the operators that need a density, the log evidence of every rule (and of a plated factor with an
  improper cavity, from the rows-expanded model, named as such), variational messages for the numeric rules (`vmpSpecMethod` runs 84 of the 92
  atoms), `describeMessage` for a long vector.
- **The suite** (`omai-engine/probprog/ep`): 92 atoms (63 basic, 29 `-learned` twins whose data are simulated from a stated truth and whose
  90% intervals are held to a recovery promise), each a small model with a reference that is not EP (closed form, quadrature or a sampler)
  and a tolerance with its reason; `epCoverage` and `vmpCoverage` (measured, not remembered); `epGaps` and `epDirections` as data, the refusals
  of a gap derived from the verdicts; `atomCalibration` and `recoverySummary`; the typed knobs of an atom (`EpKnobs`: a misspelled knob now
  throws instead of running on the defaults). The atlas of priors (`docs/probprog/ep-priors.md`) and the notes in `docs/probprog/notes/`
  (covariance matrices, the dense non-centred scale, multimodality, power EP on the softmax slopes, stochastic volatility on a grid, the
  evidence of plated factors) record what was measured. The proofs of concept show a page per atom, the programs and a coverage page.
- **The digest** (`make ep-digest`, `make ep-digest-check`, the committed `docs/probprog/ep-digest.json`): the compiled graphs, verdicts, beliefs
  and evidence of every atom, benchmark model and EP program, the operator registry and the knob spaces, compared bit for bit; the proof for
  a refactoring that nothing moved. `make ep-report` writes `docs/probprog/ep-status.md` and `make ep-report-check` fails when it is stale.
- **Known limits** (each is a gap in `ep-gaps.ts`, with its plan): a non-conjugate Wishart beyond dimension 3 and an LKJ prior beyond a
  bivariate correlation, the softmax beyond six classes, random ordinal cut points, a gate over likelihoods of different families
  chosen by a latent the data do not determine, EP on a multimodal posterior (one run commits to one reading: the multi-start method
  is the answer, the calibration shows the rest), loopy overconfidence, and stochastic volatility with unknown parameters.

Chart labels (omai-render): the values on bars and the other series labels are plain token-coloured text with no outline. ECharts gave a label with no colour of its own an automatic contrast colour and a stroke to match, which showed as an embossed, outlined number on a dark page; the theme now sets the colour and no border for the series that carry labels (`echartsTheme`), so every chart is fixed at once, in the page and in SVG export.

Probit classification (omai-engine, `omai-engine/probprog/models`): `probitClassifier(priorScale)` (the probit regression for a design of
any width), `polynomialFeatureMap` (the inputs standardised, every monomial up to a degree, each column standardised, an intercept
first, divided by a `weightScale` so the linear predictor is of order one at the starting weights), `probitPredictive` and
`probitPredictiveGrid` (the posterior predictive from draws of the weights), `heldOutScores`. The `probit` operator of the model
layer now keeps its value in (0, 1) (`1e-300` to `1 - eps/2`): a Bernoulli on it had an infinite logit where the normal CDF rounds
to one, and a gradient method (a variational guide, a leapfrog step) that wandered there ended in a not-a-number gradient. The
proof of concept `probit-lab` (Probit regression lab) runs the methods ticked in Web Workers within a time budget and replays
their frames on one playhead.

Probabilistic programming (omai-engine). The design: a model is written once as a value (a spec), every method is its own
thing with its own knobs and tape, the user chooses (no universal `infer`, no automatic decomposition; the planner `plan`,
`explainPlan` and `infer` is unchanged), and every long-running method gives anytime results.

Model layer (`omai-engine/probprog/model`):

- `defineModel`: a builder with named dimensions (`range`), `data`, `latent` (with constraints), `observe`, `derived`,
  `generated`, `factor`, `param`, `custom` and `include`, producing a JSON-able `ModelSpec` (`Var` handles and `ops`,
  checked as the model is written). A closed registry of 26 operators (`defaultOperators`) and 22 distribution families as
  data (`model/dists`, mapped to the constructors of `omai-engine/dists`). The `gate` node (mixtures) is reserved and not built.
- `scan`, the recurrence node: `m.scan(name, { over, init, step, emit })` writes a time series, a state-space model or a
  hidden Markov chain once (the step reads the previous state, the emissions are observed at each step; one scan is one
  series). It compiles to one `markov` loop (the states are the sites `<scan>[t]`, the emissions `<emission>[t]`), is checked,
  drawn (one node in the plate of its dimension with a `t-1` self-loop), identified (`ids.ts`), analysed (`analyseSpec().scans`,
  `scanLinearGaussian`, a Gaussian chain as one linear-Gaussian block, a structure-report suggestion that names `chain` or the
  particle filter) and read by the chain and particle-filter methods; `unrollScans` writes it out as scalar nodes, which is what
  `toFactorGraph` compiles for message passing.
- Data binding: `bind` (checks arrays against the spec, names the fault), `withData`, `bindDataset`, missing values (NaN in
  an observed node, by policy), batches as subsampled plates, `boundToJSON` and `boundFromJSON`.
- `toProgram` compiles a bound spec to the existing `sample`/`observe` program, so every engine, handler, guide and
  criticism function runs a spec unchanged (the log joint of a spec is `logJoint(toProgram(bound))`; there is no second
  evaluator). `conditionSpec`, `doSpec`, `include` and `fromJSON` compose and carry specs.
- `toStructure` draws a spec in plate notation (or as its factor graph) with ids that name the same nodes in posteriors,
  tapes and factor graphs (`ids.ts`).
- `fromProgram` lifts a `sample`/`observe` program to a spec of its site structure by tracing it (opaque `custom` nodes
  where a parameter moves with other sites; refuses a program whose structure varies).
- Structure analysis, nothing run: `analyseSpec` (dependencies, plates, conjugate pairs, a linear-Gaussian check, nodes
  opaque to message passing), `conjugacyRecords` (through plates, `at` lookups, affine maps, scaled rates, hierarchies
  and joint priors, with the closed form and the conditions), `linearGaussianBlocks`, `graphStructure` (Markov blankets,
  independent components, discrete width, minibatch axes), `structureReport` and `analyseSpec(model).explain()`: advice
  that names the existing method or handler and its knobs, never applied by the library. `collapsePlan` and
  `applyCollapse` (which conjugate sites the `collapse` handler can take out, why not the rest).
- `toFactorGraph` compiles a bound spec to a message-passing factor graph (a regression on a weight vector over a plate is
  one plated factor, other plates are expanded; products, gamma precisions, categorical and Bernoulli gates and maxima map
  to the engine's operators; what cannot be mapped is refused with the node and the reason), and `factorGraphPosterior`
  reads a run back as a `Posterior` by site name.

Inference methods (`omai-engine/probprog/inference`):

- The convention (`defineInferenceMethod`): a `Space` of knobs, a typed tape contract, a steppable, resumable `Algorithm`
  whose state serialises, a capability `check` that says why a method does not apply, an optional `posterior(state)`, and
  the budget and snapshot knobs (`withAnytime`, `runAnytime` with an injected clock; the library reads no clock).
- One method per engine, made from a spec or a program: `nutsMethod` (one iteration of every chain per step),
  `sviMethod`, `gibbsMethod`, `laplaceMethod`, `emMethod`, `importanceMethod`, `temperedSmcMethod`,
  `particleFilterMethod`, `abcSmcMethod`, and one-step methods for the exact engines (`conjugateMethod`,
  `gaussianMethod`, `enumerationMethod`, `chainMethod`, `abcRejectionMethod`). The one-call engines are unchanged.
- EP, VMP and BP on specs (`epSpecMethod`, `vmpSpecMethod`, `bpSpecMethod`).
- The kernels of `omai-engine/sampling` as methods on programs and bound specs, one method each with its own knobs and tape, on
  a shared driver (one transition of every chain per step, warm-up with the library's own adaptation, enumerated discrete sites
  recovered as for NUTS, resumable, published as a posterior): `rwmMethod`, `malaMethod`, `barkerMethod`, `hmcMethod`,
  `sliceMethod`, `ellipticalSliceMethod`, `sgldMethod`, `sghmcMethod`, `mclmcMethod`, the ensemble samplers `aiesMethod` and
  `ensembleSliceMethod`, `cheesMethod` (ChEES-HMC) and `temperingMethod` (parallel tempering over HMC, NUTS, MALA, Barker or a
  random walk, with the ladder, the swap rates and the round trips on the tape); `hybridMethod`, the plan the user writes:
  blocks of latent sites, each with a kernel (`blockKernels`: `hmc`, `nuts`, `mala`, `barker`, `rwm`, `slice`, exact Gibbs
  conditionals, or `custom`), optionally with discrete sites summed out of a block's density. `GibbsOptions.sites` lets the Gibbs
  engine update only the sites it is given. Dense mass matrices take a `lowRank` knob. Not built: MEADS, an adaptive temperature
  ladder, adjusted MCLMC, tempering of the likelihood only, an elliptical slice block in `hybrid`.
- `runAnytimeAsync`: `runAnytime` in slices that hand the thread back to the page between them (the caller supplies the hand-over:
  the library has no timers), so a page keeps painting and answering clicks while runs share the thread within a budget.
- `chainMethod` and `particleFilterMethod` accept a spec with one `scan`, and say why not otherwise.
- A model registry by name for workers (`modelRegistry`, `methodKinds` with 39 kinds, `inferenceMethods` naming each
  method `<kind>/<model>`): a page asks for `nuts/radon` with only knob values.
- Variational methods beyond `sviMethod`, each with its own knobs and tape: `traceGraphSviMethod`, `traceEnumSviMethod`,
  `stickingTheLandingMethod`, `renyiSviMethod`, `structuredSviMethod`, `mixtureSviMethod`, `amortisedSviMethod`,
  `naturalGradientSviMethod`, `conjugateNaturalSviMethod`, `pathfinderMethod`.
- Particle and evidence methods: `pmmhMethod` and `particleGibbsMethod` (particle MCMC; a state-space family, not a spec),
  `stateSpaceFilterMethod` (resampling scheme, ESS threshold and proposal as knobs), `nestedMethod`, and the evidence
  estimators `steppingStoneMethod`, `thermodynamicIntegrationMethod`, `bridgeSamplingMethod`, `importanceEvidenceMethod`
  (`evidenceEstimators` lists what exists and why the harmonic mean is refused).
- `defineKernel`: write a sampler in a few lines on the handlers and trace operations (`resimulationKernel`,
  `randomWalkKernel` as worked examples); it runs as a chain or as an `MCMCKernel` of `sampling`.

Handlers (`omai-engine/probprog`): `reparam` with `locScale` (non-centring), `transformReparam` and `circular`; `collapse`
(delayed sampling of conjugate sites, with `recover`); `lift` (params to latent sites); `scope`; `mean`; `inferConfig` and
`inferHint`; trace operations `assess`, `generate`, `propose`, `regenerate`, `update` (Gen's interface). Not built: Pyro's
`escape` and `equalize`.

SVI breadth (`omai-engine/probprog`): the ELBOs `traceGraphElbo` (Rao-Blackwellised score function with baselines),
`traceEnumElbo` (discrete latents summed out or enumerated), `stlElbo` and `dregElbo`, and `gradientMoments` for the
variance of a gradient estimator; the guides `autoStructured` (follows the model's graph), `laplaceInitialParams`,
`amortisedGuide` (with `amortisationGap`), `autoFlowNormal` (planar, radial and coupling flows) and `autoMixtureNormal`;
natural-gradient SVI (`conjugateNaturalGradientAlgorithm`, `gaussianNaturalGradientAlgorithm`); Pathfinder
(`pathfinderAlgorithm`, a BlackJAX moments fixture); and ADVI's step-size sequence in `omai-engine/optim` (`scaleByAdvi`,
the `advi` optimiser, the `adviDecay` schedule, all three in the option tables).

MCMC kernels (`omai-engine/sampling`): `barkerKernel` (Barker's gradient-skewed proposal), `sghmcKernel` (stochastic-gradient
HMC), `mclmcKernel` with its three-phase tuning `mclmcAdaptationAlgorithm` (microcanonical Langevin Monte Carlo),
`stretchMoveKernel` (the affine-invariant stretch move, or differential evolution) and `ensembleSliceKernel`,
`parallelTemperingKernel` with `temperedTarget` and `temperatureLadder` (swap statistics and round trips in the state),
`cheesKernel` with `cheesAdaptationAlgorithm` (ChEES-HMC), `lowRankInverseMassMatrix` and the `lowRank` option of
`windowAdaptationAlgorithm`, and `chainEssCurves` (the effective sample size by quantile and as the draws accumulate).

SMC, particle MCMC, nested sampling and evidence: `sampling/pmcmc.ts` (`pseudoMarginalMetropolis`), `sampling/nested.ts`
(`nestedAlgorithm`, `nestedSampler`, evidence with an error bar), `sampling/evidence.ts` (`bridgeSampling`,
`thermodynamicIntegration`, `steppingStone`, and `harmonicMeanEvidence`, which refuses by default),
`dynamics/filtering/guided.ts` (`gaussianGuidedModel`, guided proposals through `ParticleModel.guide`, with unbiased
evidence) and `dynamics/filtering/pmcmc.ts` (`pmmhKernel`, `conditionalSmc` with ancestor sampling, `particleGibbs`).

Message passing (`omai-engine/message-passing`, a new domain): a factor-graph engine over exponential-family messages
(Gaussian, gamma, beta, Bernoulli, normal-gamma, multivariate Gaussian, discrete, Dirichlet) with 35 factor operators at its first version (66 by the end of this increment)
(affine, truncation and probit, logistic, conjugate, discrete tables, gates, mixtures, products, `max` and `min`, regression
rows and plates, the spin site), and EP, VMP and BP as named settings of one steppable, resumable algorithm
(`epMethod`, `vmpMethod`, `bpMethod`: projection, schedule and its granularity, damping and the improper-message policy
with counts as slots). Variations, each its own algorithm and method: power and fractional EP, alpha-divergence message
passing, numerical projections (Gauss-Hermite, unscented, Laplace and sample rules, panelled quadrature for numeric
factors), stochastic and averaged EP, region graphs and generalised belief propagation (Bethe, Kikuchi, junction regions),
expectation consistent inference (adaptive TAP) and approximate message passing with its state evolution. Anytime runs
with periodic marginal snapshots. It reproduces the existing `pgm` BP, EP and VMP, the `gp` probit EP, TrueSkill and the
Bayesian Gaussian mixture, matches numerical integration for each operator, and is exact on Gaussian trees.

Validation and benchmarks (`omai-engine/probprog/validation`, `omai-engine/probprog/models`, `make probprog-validate`):

- A validation kernel: `gridPosterior` (evidence and marginals to quadrature), closed-form conjugate oracles, `agree`
  (error in sds and Monte Carlo standard errors, sd ratio, Kolmogorov, Wasserstein and KL against an oracle),
  simulation-based calibration (`sbc`), Geweke's joint distribution test, and a campaign runner.
- Twenty-seven benchmark models as specs with truth, tags, references, a seeded generator and method plans (conjugate
  trio, logistic, probit, Poisson and negative binomial regression, eight schools in both parametrisations, a Gaussian
  mixture with and without label switching, Neal's funnel in both parametrisations, Haario's banana, a two-mode target,
  radon, a three-player TrueSkill, an AR(1) state space as a scan, and nine more: stochastic volatility and a Gaussian
  hidden Markov model as scans, Gaussian process regression centred and non-centred, a small LDA with an exact posterior
  by enumeration, a small Bayesian neural network with a reference run, 2PL item response scoring, a truncated
  stick-breaking mixture and Minka's clutter problem with EP), `benchmarkModels`, `whereBenchmarks`. Simplified from the plan:
  stochastic volatility has known parameters, the IRT items are known, the stick-breaking components are known, the neural
  network has a reference and no closed form. `trueskillTournament` and `trueskillModel` (games added one at a time) and
  `bananaDraws` are generators for the demonstration pages; in `omai-engine/message-passing`, `clutterProblem` (a function,
  not the benchmark model of the same name in `probprog/models`), `clutterGraph`, `clutterPosterior` and `ampProblem` are the
  same for EP and AMP.
- Calibration as a method: `sbcMethod` (one replication per step, the ranks so far as the state, `result(state)` the tests),
  with `sbcReplication` and `sbcSummary` that `sbc` is made of; `posteriorChains` (a posterior's draws regrouped by chain).
- `make probprog-validate` (`scripts/probprog-validate.ts`, not part of `make verify` or `make check`) runs the campaigns and
  writes the committed tables of `docs/probprog/results/`: calibration of NUTS and SVI and of two deliberately wrong guides
  (which must fail), agreement with the grid, the funnel under non-centring, Geweke tests, a campaign per benchmark model,
  the evidence estimators against closed forms, nested sampling's error bar, particle filters and particle MCMC against
  the Kalman filter, the structure report of every model, the variational methods against the truths, the kernel methods
  (`kernels/geweke`; simulation-based calibration of thirteen methods; agreement with the truth on three models; parallel
  tempering against NUTS on the two-mode target) and the later benchmark models with the clutter problem's EP comparison. A
  compiled evaluation plan was measured and not built (`results/eval-overhead.md`).

Engine fixes:

- `potentialEnergy`: a point where the program builds a distribution that refuses its parameter (an overflowing scale or
  rate) has log density -Infinity instead of throwing out of the sampler (`invalidIsImpossible`, default on).
- Gibbs: a site constrained beyond its family's support (`ordered`, a bound on a normal) is updated by slice steps on its
  own scale and starts inside its support (the ordered mixture now agrees with its truth).
- SVI and the guides: a vector support over a plated scalar site (ordered means) is the site's event, so the guides draw it
  outside the plate and SVI runs on the ordered mixture.
- Laplace: `laplaceAt` is the curvature stage, and a mode that is not a point of the posterior (a scale run off to the
  boundary, an ill-conditioned or non-finite curvature) is reported with the coordinates that ran off.
- A posterior summary skips a listed site the posterior holds nothing of; the samplers' and approximations' spec checks
  accept a model with no observed node (a density) and say so.
- `traceView` on a thinned trace places each draw at its own index and marks the divergent transitions at their values
  (`ChainQuantity.atDivergences`), so the markers sit on the line.
- `numerics/special`: `ndtr`, `erf` and `erfc` no longer give NaN at large arguments (0 times Infinity in `expMinusSquare`).

Rendering and exposition (omai-engine, omai-render):

- `modelRun` (beliefs, messages and convergence of inference on a model graph, from a tape or anytime snapshots,
  `modelRunFromTape`) and `chainDiagnostics` (trace, rank and R-hat and ESS data of chains, `chainsFromTape`) exposition
  records, with the views `modelRunScene` and friends, `traceView` and `rankView`, the React `ModelRunPlayer` and
  `ChainDiagnosticsView`, and standard views in the registry.
- Three more records, `sbcRun` (simulation-based calibration: rank histograms with the exact binomial band, the ECDF
  difference with the simultaneous band of Säilynoja et al., the tests and a verdict that says how a method is wrong),
  `elboRun` (a variational fit: the bound, the gradient, the guide's parameters, the beliefs and the final posterior against
  the truth, from the tape of `svi` or Pathfinder or from snapshots, `elboRunFromTape`) and `posteriorComparison` (several
  methods' posteriors against the oracle's as densities, ECDFs or ECDF differences, with the agreement table), which makes 66
  record kinds, with the views `sbcRankView`, `sbcEcdfView`, `elboRunView` and `posteriorComparisonView`, the React `SbcRunView`,
  `ElboRunView` and `PosteriorComparisonView` and standard views in the registry. `chainDiagnostics` gains the charts of ArviZ:
  the ECDF difference with its band (`ecdfBand`), autocorrelation, the effective sample size by quantile and as the draws
  accumulate, the energy with each chain's E-BFMI and the pair plot with the divergent transitions marked (`ecdfView`,
  `autocorrelationView`, `essView`, `energyView`, `pairView`; `ChainDiagnosticsView` offers the charts the record can draw and
  takes an `initial` chart).
- `posteriorPairs` (`omai-engine/exposition`): the corner plot of several methods' posterior draws as a record: each method's
  draws thinned to `maxPoints` (the same points in every pair, with the step each arrived at, the divergent transitions apart),
  the shared axis range and grid of each coordinate, and the density, mean, sd and correlations of the draws up to each of
  `frames` cursor positions, so a view plays the draws arriving with nothing to compute; plain numbers, sized for a Worker
  boundary. The view `posteriorPairsView` (scatter below the diagonal, densities on it, correlations or Gaussian ellipses
  above, the truth marked, divergences in red, a cursor, methods and coordinates to show) and the React `PosteriorPairsView`
  (a switch per method and coordinate, drag to reorder, the upper triangle) and `PosteriorPairsPlayer` (play, pause, scrub, speed;
  the cursor can be the page's: `cursor` and `onCursor`, the hook `usePairsCursor`). `pairView` shares its grid, edge labels
  and thinning with it (`pairGrid`, `pairEdge`, `thinEvenly`).
- Model graphs as plate diagrams: `modelGraph` and `diagram` draw plates that cross (nodes over `[student]`, `[exam]` and
  `[student, exam]`), write sizes as `N = 40`, draw data as dots and unroll vector sites; `StructureNode.groups` and
  `StructureGroup.intersection` in the `Structure` record; `DiagramOptions.decorate` draws a glyph inside each node;
  overlay edges carry a `label`; `StructureView` scales its diagram down to a narrow container. Gallery recipes
  `diagrams/16-model-inference` (extended to the new chain charts), `trust/09-simulation-calibration`,
  `steps/15-variational-run` and `statistical/11-posterior-comparison`.
- `apps/pocs` has groups (`src/groups.ts`, a section per group on the index, a page per group, `groupPocs`); the existing pocs
  joined `probabilistic-programming`, `structured-prediction`, `models` and `graphics-and-fields`. Nine new proofs of concept in
  `probabilistic-programming`: `probit-two-engines`, `ep-alpha-clutter`, `eight-schools-funnel`, `trueskill-messages`,
  `svi-guides`, `tempering-bimodal`, `calibration-sbc`, `evidence-race` and `amp-sparse`, on shared plumbing (`useAnytimeRuns`,
  `RunBar`, `CurveChart`, `useDeferred`) that runs several methods at once within a time budget the user chooses, with a
  snapshot about once a second.

Oracle: `pyro-ppl` joined the `oracle-prob` group (the `lift` and `reparam` goldens use it); new fixtures for `reparam`,
`lift`, Pathfinder (BlackJAX moments), the grid posterior, the exact conjugate oracles and the kernel methods
(`oracle/cases/probprog/inference/kernels.py`: summaries of long chains of NumPyro's AIES and ESS and BlackJAX's MALA, Barker,
MCLMC, SGLD and SGHMC on two programs, compared within the Monte Carlo errors of both).

Docs: `docs/probprog/` (the plan with its status, the inventory, the survey, the algorithm repertoire, the verification
notes and the result tables), `docs/structure.md` sections 4.32 and 4.32a.

Known limits:

- The periodic validation campaigns draw their keys from the campaign's position in the list, so adding or reordering a
  campaign changes every table's draws; a campaign near its tolerance can then flip. The agreement tolerances of the
  slow mixers (`rwm`, `aies`, `ensemble-slice`, and `mala`/`barker` on non-centred eight schools) are therefore `report`
  or carry larger budgets; `rwm` learns its proposal shape from a short warm-up and freezes it, which is the weakness
  behind that.
- The agreement table's mean z uses the sampler's reported ESS, which is overestimated for antithetic chains (HMC on some
  models), so a run with a tiny mean error can still trip `meanZ`; `tempered-smc` shows a mean error larger than its Monte
  Carlo error on item response scoring at 1000 particles (its moves are weak). Both are listed, not fixed.
- EP, VMP and BP are tested against references (the grid for the probit regression, `pgm`, `gp`, TrueSkill, the Bayesian
  mixture; the 92 EP atoms against closed forms, quadratures and samplers). The probprog-validate benchmark campaigns still include
  EP in only two (`benchmark/item-response-scoring`, `benchmark/clutter-ep`) and VMP and BP in none; the whole benchmark suite is
  covered by `epCoverage` instead (EP runs on all 27 models), and the atoms are the accuracy check.
- Region-graph (Kikuchi) belief propagation needs damping and does not converge at strong coupling (the tests cover a moderate
  one).
- VMP has no rule for the hard comparison `greater-than` (and the like), and `max` and `min` are expectation propagation only;
  `check` says so per model. (`gaussian-gamma-precision` has an EP rule for an observed and a latent value: see the EP paragraph.) Region graphs and generalised BP are for discrete
  models; AMP is for linear models with iid priors; expectation consistent inference is for a Gaussian times
  one-dimensional sites.
- The explicit `gate` node is not built (mixtures run through `ops.pick`, `where` and `at`). Particle MCMC takes a `StateSpaceFamily`, not a spec with a scan (PMMH on scans is
  not done). SMC squared, dynamic nested sampling and Chib's estimator are not built.
- `hybridMethod`, particle MCMC, nested sampling, the evidence methods and the state-space filter are not in `methodKinds`
  (they take inputs other than a model).
- MCMC: no MEADS, no adaptive temperature ladder, no adjusted MCLMC, parallel tempering tempers the whole density (the prior
  too), no elliptical slice block in `hybrid`. MCLMC, SGLD and SGHMC are unadjusted and biased by their step size.
- The nine later benchmark models are simplified: stochastic volatility with known parameters, 2PL scoring with known items,
  the stick-breaking mixture with known components, the neural network with a reference run and no closed form. Not in the
  suite: a normal-gamma linear regression, Gaussian process classification, a change-point model, TrueSkill with teams.
- The 2-column small multiples of the chain and calibration views clip at narrow widths, and the new records have no panel in
  `SessionPanels` (a page builds them from snapshots or a tape: the pocs do).
- Statistical limits recorded in the tables: NUTS diverges on the centred funnel and centred eight schools; a Gaussian guide
  misses the banana and the second mode; Laplace has no mode at tau = 0 of a centred hierarchy; on the logistic regression
  the variational plans are reported, not asserted (the structured guide's means are several Monte Carlo standard errors off,
  sticking the landing's sds are 15 to 20 percent small).
- No browser timings (everything measured in Node), so the decision not to build a compiled evaluation plan rests on Node
  measurements; Pyro's MCMC page and some other web claims of the plan are unverified (`docs/probprog/verification.md`).
- No `examples/` programs for probit on two engines, eight schools or the calibration check (the pocs show them).

Fixes (omai-render), from the notes site's 0.1.12 report:

- A `Chart` no longer makes ECharts warn "has been disposed" when it unmounts (its event handlers were unbound after the
  instance had been disposed).
- `points` `symbolRotate` is a clockwise heading as documented (ECharts turns markers counterclockwise, so the angle is negated).
- A real `Worker` is accepted as a `StageWorker` and a `WorkerLike` without a cast.

Fixes (omai-engine, `probprog`), from the author of the Gaussian-mixtures showcase story:

- Gibbs: the closed-form update of mixture components (`mu.at(z)`) failed with a shape error when the likelihood's known
  spread was a value for each row (`sd.at(z)`, a spread for each group): the known parameter was taken for every row and not
  for the group. It is now taken for the group; when it differs between the rows of one group the site is updated by slice
  steps, which are correct, and not by a closed form.
- Gibbs: a latent with a feature axis and a group axis (`dims: [feature, group]`, looked up along the group axis with
  `ops.pick(mu, z)`) failed with "take: index 2 out of range" once there were three groups (and, with two, was silently
  updated by slice steps): the analysis looked every site up along axis 0. The component axis is now the axis along which the
  discrete site's codes reproduce the likelihood's parameter, and the closed-form update works along it.
- Model layer: `ops.pick(a, index)` goes along the last dimension of `a`, so `ops.pick(ops.mul(slope, x), z)` (dimensions
  `[group, row]`, the index over `row`) picked along the wrong axis and gave wrong numbers without an error. The model now
  refuses it when the last dimension of the first operand is also a dimension of the index, with the order that works
  (`ops.mul(x, slope)`), and the TSDoc of `pick` states the rule with an example. Models that put the picked dimension last
  (every one in the library) are unchanged.
- Model layer (2026-11-12): a scalar discrete latent used by a plated observation (a switch time `s` in
  `ops.where(ops.lt(year, s), a, b)` over a `year` dimension) failed under NUTS (and every engine that enumerates) with "batch dimension -3
  ... belongs to no enumerated site". The enumeration handler gives such a latent an axis of its states left of the plates
  (`[K, 1]`), which the compiler's named layout (dimensions first, event axes after) read as event axes, so the rate came out
  as `[year, K, 1]` instead of `[K, year]`. An enumerated latent now carries its states as a dimension of its own
  (`enum:<site>`) that broadcasts like any other, and goes back to its batch dimension where a distribution, a factor or a
  recorded derived value takes it. The marginal posterior of the switch year of the coal-mining counts from NUTS with the
  year summed out agrees with direct summation over it (mode 1892, regression test `engines/enumerated-plate.test.ts`).

## 0.1.12

- `DraggableLine`: the label of a vertical line flips to the left of the line when it would run off the overlay (a line near the
  right edge of the plot, as on a phone).
- `data-omai-state` has a fourth value, `idle`: the run is incomplete and nothing is computing now (a `useLiveRun` that has not
  been played or is paused, a session that is inactive or was halted, a live session never played). `preparing` is work under way
  towards the end, `ready` is the whole run, `failed` is an error. `waitForSettled` treats `idle` like `ready` and `failed`
  (an exporter captures what is shown) and lists the idle roots in its result (`idle`); `live.settled` still resolves only when
  the whole tape exists. A paused live (`'play'`) session stays `preparing`: pausing does not stop its producer, which goes on
  computing the whole run. Before, an unstarted `useLiveRun` read `preparing` for ever, so an exporter waited out its timeout.
- `DraggableRect` and `DraggableLine`: `handleFill` (`'solid'`, `'bg'` or a CSS colour), a visible focus ring drawn in the accent
  colour when focus comes from the keyboard (not from a pointer press), and `keyStep`, the arrow-key step separate from the
  drag snap `step` (default unchanged). `DraggableRect` also takes `drawable` (press outside the rectangle and drag to draw a
  new one, clamped, snapped, `minSize` kept, Escape cancels, a click draws nothing) and `onDrawEnd`.

Structured prediction (omai-engine), all under `pgm/structured/`:

- The CRF family has one home. `crf.ts` and its training moved from `pgm/models` to `pgm/structured` (still exported from
  `omai-engine/pgm`; the golden fixture is now `pgm/structured/crf`). Every model there offers the `StructuredOracle` contract
  (features, expected counts and log Z, an optional `clamped`, cost-augmented `decode`, `loss`), so one table of solvers trains
  them all.
- `structuredSolvers` / `trainStructured`: L-BFGS and every generic smooth solver, `owlqn` (the existing OWL-QN as a CRF
  solver for the L1 penalty, exact zeros, the default when `c1 > 0`; `optim/solvers.ts` gains the reusable `owlqnMode`),
  and the online `perceptron`, `averaged`, `passive-aggressive` and `arow`. `crfSolvers`, `crfSmoothProblem` and `trainCrf` keep
  their signatures and now honour `c1`. Chain data can be compiled once (`compileChainData`, `chainOracle`); `forwardBackward`
  and the CRF attribute lookups are faster.
- Feature extraction reaches the models from all three template languages: `FeatureExtractor` with `crfppExtractor`,
  `wapitiExtractor`, `attributeExtractor` (CRFsuite), `functionExtractor`, `combineExtractors` and `hashedExtractor`,
  `crfModelFor`, and `crfTopFeatures` / `crfTemplateWeights` to read a fitted model back. `text.hashedColumn`, `featureRecord`.
- CRFs beyond the chain: `graphCrf` / `graphOracle` for trees, grids (4 or 8 neighbourhood, directional), skip chains,
  order-k chains and arbitrary graphs with tied weights, exact inference on forests and low-treewidth graphs and loopy or
  tree-reweighted BP otherwise, pseudo-likelihood training, `generalCrfOracle`; `semiMarkovOracle` (semi-Markov CRF);
  `memmSmoothProblem` (the MEMM, with the label-bias example); `partialLabelOracle`, `hiddenStateOracle` (latent-dynamic CRF).
- The CRF estimator in sklearn-crfsuite's shape: `crf(hyper)` / `CRF` (CRFsuite's hyperparameters and feature generation, any solver
  of the slot, a tape of the fit, `predictMarginals`, `stateFeatures`, `constraints` for valid decoding; weights equal
  sklearn-crfsuite's) and `graphCrfEstimator`.
- The neural CRF layer `NeuralCrf` / `neuralCrfLogLikelihood`, `neuralCrfDecode` and `neuralCrfMarginals` (differentiable over tensors,
  masks, start and end transitions; golden-tested against pytorch-crf), and the BiLSTM-CRF `SequenceTagger` with `taggerAlgorithm`
  and `fitTagger`.
- Max-margin: `structuredSvmModes` (subgradient, block-coordinate Frank-Wolfe, one-slack and n-slack cutting planes) and
  `trainStructuredSvm`.
- Decoding: `viterbiKBest`, `constrainedViterbi`, `constrainedPosteriorDecode` and `ChainConstraints` (pgm/inference),
  `allowedTransitions`, `crfDecodeConstrained`, `crfNBest`, `crfPosteriorDecode`, `crfSample`; `sequenceAccuracyScore`.
- MAP: `graphCutMap` (exact binary submodular MAP by min cut, QPBO roof duality for the rest), `alphaExpansion`,
  `alphaBetaSwap`, `ad3Map` and `lpRelaxationMap`; `treeReweighted` also returns `edgeBeliefs`.
- Data: `hyphenationWords` (a 3984-word sample of the public-domain Moby Hyphenator list, one tag per letter),
  `hyphenationTables` and `hyphenationPatternsEnUs` (TeX's US English patterns as the Liang baseline).

From the notes site's last figures (omai-render):

- Fix: `useChartProjection` returns a new projection after a redraw that moved the plotting box, so an overlay held as a stable
  element (`ResponsiveChart`'s `overlay` node) redraws its handles when the chart is resized or its colour bar changes (the
  handles were left 150 to 260 px off after a resize). A test measures `chartProjection` against real ECharts for a heatmap
  with and without a colour bar; a colour bar alone was not found to move the box.
- `DraggablePoints place`: a press on the plot puts the single point (or moves it) and it follows the pointer until release.
  `InteractionOverlay` now keeps one catching rectangle and passes pointer events to every `Backdrop`, so `Probe`, `Brush`,
  `NearestHover` and `DraggablePoints` stack instead of blocking one another.
- `workerStage` and `serveStage` (`omai-render/producer`): a `useJob` stage that runs in a Web Worker with progress and is
  terminated when the job is replaced. `JobContext.onCancel(undo)` runs cleanups when a job is replaced, deactivated or
  unmounted, and a stage still pending then is dropped instead of awaited.
- `image()` takes `Pixels` (RGBA bytes) as well as image data.
- `ControlPanel columns` drops columns on a narrow screen (`minColumnWidth`, default the controls' own minimum).
- The `Player` row wraps its scrubber and stamp onto a second line on a narrow screen instead of clipping the stamp.
- `points` takes `symbol: 'plane'` (new `SYMBOLS` table and `symbolOf`; `cross` moved there from the complex-plane view),
  `symbolRotate` (one angle or one per point) and `labelOffset` (pixels).
- `heatmap cellText(value, row, col, x, y)` gives per-cell hover text.

## 0.1.11

From the notes site's port off its local kit.

- `FigureFrame` can be fluid: `width="fill"` or `height="auto"` makes the content the width of its container and the height its
  content makes, with no fixed box and no clipping, so a figure of several stacked `ResponsiveChart`s, controls and readouts
  fits. It keeps the title and its permalink, purpose, controls, readouts, caption and the export menu; it cannot expand to the
  modal, and it gives no `useFrameSize` (a `ResponsiveChart` inside measures its own container). Numbers behave as before.
- `DraggableLine` with no `span` now runs the plotting box when the projection knows it (`projection.rect`), so the line stops at
  the axes instead of crossing the tick labels; with no known box it still runs the whole overlay.
- `FigureFrame`'s `controls` takes the controls themselves, not a `Controls` row (the frame wraps them): documented.
- Right-angle diagrams, fewer overlaps: `DiagramOptions.separate` (default true) gives a long edge (one that skips a rank) its own
  port and track instead of merging it into a bundle of short edges that share its end and look, and puts runs of different
  edges that end end to end (one reads as the continuation of the other) on separate tracks; `clearance` (pixels, default 18,
  was 6) is the distance a detour or channel track keeps from the nodes, and `trackGap` (default 10, was 8) the spacing of
  parallel tracks. A back edge over a row of nodes now sits clear of their tops, and the scene grows to contain it. Edges
  that share an end and a look and span one rank still merge into one trunk. `separate: false` with `clearance: 6` and
  `trackGap: 8` gives the previous routes exactly; straight routes ignore all three. The gallery entry has controls for them.
- `Player` carries `data-omai-state` from the controller it plays: `useLiveRun`'s controller is `preparing` until the run ends or
  reaches `maxSteps`, then `ready` (`failed` if the run was disposed first); `usePlayback` and `useTimelinePlayback` are `ready` at
  once; a controller with no state gives no attribute. `waitForSettled` on a slide with a player and a chart now waits for the run.
- The control scale (`--omai-control-scale`) also multiplies the default widths of `NumberField`, `Select`, `Choice`, `Toggle`
  and `SeedInput` and the 176 px default of a `Controls` row, so a scaled field is as wide as under CSS zoom. A `width` passed in
  pixels stays literal. Unset, the widths are the same.
- `DraggableRect` (`omai-render/react`): a draggable, resizable rectangle in data coordinates with eight grips (`handles`:
  `all`, `corners` or `edges`), a body that moves it, `min`/`max`, `minSize`, `step`, keyboard nudges (Shift for ten times), Escape
  to cancel a drag, and flipped axes handled. `Handle` is exported and shared with `DraggableLine`.
- `NumberField`'s ladder popup (and `Select` menus of eleven options) no longer clips its last value: the menu was capped at 16 rem,
  and eleven rows need a little more.
- `chartProjection` on ECharts 6: ECharts 6's default `grid.outerBoundsMode: 'auto'` moves the plotting box inside the box a
  chart's option names, by 20 to 40 px, to keep the axis labels and names in the figure; in 0.1.10 the analytic projection assumed
  the box was where the option said, so `project`, `rect` and every overlay on them were that far off. Now a grid that says
  `outerBoundsMode: 'none'` is computed from the option, as before, and any other grid with value axes and numeric limits is
  read from ECharts once per redraw (the pixels of the two corners of the axes, after `finished`) and computed from those, so a
  drag still makes no ECharts call and logs no warning, and `project`, `unproject` and `rect` are where the axes are drawn. The
  charts themselves are unchanged. A test draws real ECharts instances and compares.
- `Chart` takes `ratio` (the magnification: the canvas is made at `devicePixelRatio x ratio`) and `PixelRatioProvider ratio` /
  `usePixelRatio()` set it for every chart below (nestable, the innermost wins); `ResponsiveChart` and `FigureGrid` pass it on. An
  expanded `FigureFrame`'s scale composes with the provider's; an explicit `ratio` wins. Nothing is clamped (the host clamps);
  SVG-rendered charts ignore it.
- Engine, scikit-learn and imbalanced-learn gaps (`docs/completeness/sklearn.md`):
  - Sparse coding and dictionary learning: `sparseCode`/`sparseCoder` (OMP, LARS, lasso-LARS, lasso by coordinate descent,
    thresholding; `positive` where the solver has it), `dictionaryLearning` (batch; the atom update is a slot: coordinate descent,
    MOD or K-SVD; unused atoms are replaced), `miniBatchDictionaryLearning` and `dictLearningOnline` (Mairal et al.), the
    `sparseCodedSignal` generator; all stepped and traced.
  - imbalanced-learn: SMOTEN, SMOTENC, SVM-SMOTE, K-means SMOTE, edited and repeated edited nearest neighbours, AllKNN, condensed
    nearest neighbour, one-sided selection, the neighbourhood cleaning rule, instance hardness threshold, cluster centroids,
    SMOTEENN, SMOTETomek, and the balanced ensembles (balanced bagging, balanced random forest, EasyEnsemble, RUSBoost); the
    deterministic cleaners match imbalanced-learn index for index.
  - Estimators and small items: `kMeans`, `miniBatchKMeans`, `kmeansPlusPlus`, `gaussianMixture`, `bayesianGaussianMixture`,
    `dummyClassifier`, `dummyRegressor`, `fixedThresholdClassifier`, `tunedThresholdClassifierCV`, `truncatedSvd`, `miniBatchNmf`,
    `ardRegression`, `lassoLarsIC`, `classLikelihoodRatios`, `addDummyFeature`, image patches (`extractPatches2d`,
    `reconstructFromPatches2d`, `patchExtractor`, `imgToGraph`), `dictVectorize` and `featureHash`.
  - `latentDirichletAllocation` (batch and online variational Bayes), spectral co-clustering and biclustering with
    `consensusScore`, and `linearSvc` / `linearSvr` (liblinear's model: dual coordinate descent, OWL-QN for L1, the smooth solvers
    for the squared losses).
  - `larsPath` in lasso mode left the optimum on collinear columns and, more rarely, on ordinary designs after a variable left and
    re-entered (30 of 1800 random paths); fixed, and `positive` added.
- Covariance estimation (a new area in `docs/completeness/covariance.md`): the Marchenko-Pastur law (`dists`), spiked-model
  thresholds, `denoiseCorrelation` and `detoneCorrelation`, shrinkage towards diagonal, constant-correlation and single-factor
  targets with analytic intensities and a `shrinkagePath`, Ledoit-Wolf nonlinear shrinkage, `selectCovariance` by held-out
  likelihood, nearest correlation and covariance matrices (Higham with Dykstra; matches statsmodels), `GraphicalLassoCV` with EBIC
  and StARS penalty selection, neighbourhood selection, CLIME, nonparanormal correlations, the adaptive graphical lasso (the
  graphical lasso takes a per-entry penalty matrix and a warm start), and generators with a known covariance or precision graph.
- `Controls` (and so the `controls` of a `FigureFrame`) gives the number fields, selects and choices in it a default width of
  176 pixels (`controlWidth` on `Controls` to change it, a control's own `width` to override), so a row of fields and toggles
  lines up without a `width` on each; a toggle keeps its natural width. Outside a `Controls` row nothing changes.
- `useParams`: values may be nested read-only arrays (a list of points), `set` takes a read-only tuple where the initial value
  was inferred as a mutable array, nested arrays are compared by value, and `reset` can be passed as an event handler
  (`onClick={reset}` resets all).

## 0.1.10

What a notes page needs to use omai directly, with no local kit (the circular statistics page and decksmith).

- `ResponsiveChart` (`omai-render/react`): a chart that fills its container. `build(fig)` makes the option for the measured
  width (rebuilt only when the width changes by a pixel), `narrowAspect` below `narrowBelow` (default 520 px), `square` for a
  square plotting area (`squarePlot` in `omai-render/figure`), and an `overlay` slot that gets `{ projection, size }` so draggable
  handles sit on a fluid chart. An empty (0 by 0, hidden) measurement is ignored and the last size kept. Wrap `build` in
  `useCallback`.
- Colour modes: a layer built with no `mode` is now right in the mode of the chart that draws it. Before, `lines([{ colour: 'fg' }])`
  drawn in a dark `cartesian` had the light foreground (`#0a0a0a`, invisible); every layer builder in `omai-render/charts` (40
  of them) is now redrawn in the chart's mode by `cartesian`, `subplots` and `plotRectOf`. An explicit `mode` on a layer still
  wins, and light output is unchanged. A layer copied or edited as plain data (`{ ...layer, secondary: true }`) keeps the colours
  it had.
- Projection for overlays: `chartProjection` and `useChartProjection` make no ECharts call for a chart whose grid box and value
  axis limits are numbers (the usual omai chart): the map comes from the option. Dragging a handle used to log about 14 ECharts
  warnings ("No coordinate system that supports convertToPixel"); now it logs none. Log, category, time and auto-range axes, a
  `containLabel` grid and any `dataZoom` still use ECharts' converters. `Projection` gained `project(x, y)` and `unproject(px, py)`
  (required members: a hand-built `Projection` needs them), and `useChartProjection` re-renders its host when a redraw moves the box.
- `useJob`: a heavy one-shot computation in named stages with progress (`phase`, `stage`, `stageName`, `progress`, `result`,
  `restart`). Nothing runs until `active`, a change of `inputs` starts a new job and drops the old one's late result, a stage may be
  a generator that yields a fraction and is run in slices of 8 ms so the bar paints. The stage is readable while it runs. A single
  stage that blocks for seconds still blocks the page: only a worker helps.
- `useParams(initial)` (`omai-render/react`): a figure's own knobs as one record (`values`, `set(patch)`, `reset`, `isDefault`).
- Controls: `NumberField`, `Toggle`, `Select` and `Choice` take `size` (`sm`, `md`, `lg`) and `width` (pixels, a CSS length, `fill`
  or `auto`), and their labels wrap instead of truncating (`truncate` brings the old behaviour back). Defaults look as before.
- `FigureFrame`: slots `purpose`, `controls`, `readouts` and `caption`, with small `Readouts` (a label and value list) and `Controls`
  (a wrapping row) components; the title is a permalink (`#id`, copies the address, scrolls to the figure when the page is
  opened at it; `id` and `permalink={false}` to set or turn off). The host-token mapping onto the `--wb-*` variables is documented
  in `react/theme.tsx`.
- Ambient `active`: `ActiveProvider` (`omai-render/react`) says whether everything below it may compute and play; `useSession`,
  `useSessions`, `useLiveRun`, `usePlayback`, `useJob` and `SessionPlayer` read it when their own `active` option is not given
  (an explicit option replaces it). Providers nest: a figure is active only when every provider above it is.
- `ThemeProvider` nests and carries the colour mode, token overrides (`tokens`: a patch, a `{ light, dark }` pair or a function of
  the mode) and the host's CSS variable names (`cssVariables: { fg: '--foreground' }` writes `--wb-fg: var(--foreground)`), so a
  deck can pin a light slide inside a dark deck and stop mapping `--wb-*` by hand. Charts (`Chart`, `ResponsiveChart`), scenes and
  structures follow it; popups in a portal copy its variables. It now renders a `display: contents` wrapper. Colours a builder
  writes from `tokens(mode)` itself stay the mode's (only the ECharts theme follows `tokens`).
- Control scale: one CSS variable `--omai-control-scale` (or `ControlScaleProvider scale={1.3}`) scales the heights, text and
  paddings of the controls and players, popups included, in place of CSS `zoom`; `Player` and `SessionPlayer` take `size`
  (`sm`, `md`, `lg`). Unset, the sizes are the standard ones.
- A settled signal for export: every live figure root carries `data-omai-state` (`preparing`, `ready` or `failed`: `SessionPlayer`,
  `SessionPanels`, `Chart`, `ResponsiveChart`, `SceneView`, `StructureView`); a session handle has `settled`, a promise that never
  rejects and resolves `{ ok: true }` when the whole tape exists, or `{ ok: false, error }` (`'disposed'` when the run was remade or
  dropped first), so an exporter awaits it; `waitForSettled(root, { timeoutMs })` waits for every figure under a root. A run that
  threw on the main thread is now reported (`live.error`, the player's alert) instead of escaping into the page.
- Import safety is tested: every entry point of `omai-engine` and `omai-render` imports in Node with no `window`, `document`,
  `Worker` or similar (`scripts/import-safe.test.ts`).
- Registration is tolerant of a second copy of omai-engine: the same object listed twice in a registry is kept once (two different
  objects under one name still throw), and the default context lives on a `Symbol.for('omai-engine/defaultContext')` holder, so
  a seed set through one copy applies to all.
- `DraggableLine`: `handleShape` (adds `diamond`) and `handleSize`. `NumberField`'s `format`, `parse` and `draftText` are documented
  precisely (format is never applied to a focused draft).

## 0.1.9

Follow-ups from decksmith and from the circular statistics page.

- `useLiveRun`: `stepsPerFrame: 'auto'` times the steps as they run and takes as many per frame as fit in `frameBudgetMs` (default
  8, at most `maxStepsPerFrame`, default 16), so a cheap algorithm plays fast and a dear one does not stall the page; no fixed
  number suits a method whose step cost varies with the data. `catchUpMs` (default 40) bounds the time one tick spends computing
  the steps a slow frame owes: before, a long frame was paid back in one tick of up to half a second of frames' steps (a freeze
  of 500 ms with a 4.7 ms step); past the bound the rest of the debt is dropped and the animation runs a little slow. With cheap
  steps nothing changes. `useLiveRun` is not paced like `useSession` (it computes in the frame that draws), so a step dearer than a
  frame still blocks the main thread: use `useSession` with `workerProducer`.
- `omai-engine/worlds`: `policyPath` follows a policy's own actions from a cell (to the goal, stuck where blocked, round a loop,
  or into a hazard, which ends the path), so a policy that has not learnt yet shows as it is; `greedyPath` follows values and can
  show a full path where the policy is stuck.
- Popups: `Select` takes `container` (as `Popover` does; `menuContainer` is kept), its menu is at least as wide as its trigger, and
  Escape closes the popup before any handler of a surrounding card or dialog sees it (the capture phase).
- Structure diagrams, routing (decksmith round 2): `StructureNode.obstacle` (an invisible node, shape `none` with no label, is now
  crossed by orthogonal edges, and a node can be marked as passable); `StructureEdge.fromSide`, `toSide`, `fromAt` and `toAt`
  (which side an edge leaves and enters by, and where along it); edges that look different (colour, width, dash, kind) get
  ports side by side instead of merging into one port and one colour (`DiagramOptions.merge: false` gives every edge its own);
  a back or skip edge leaves a free side (the autoencoder's dashed edge no longer overdraws the solid one); parallel edges
  entering one wide box are spread; `DiagramOptions.labelPlate` (`'page'`, `'none'` or a paint, for a card that is not the page
  colour), `cornerRadius` (rounded right-angle corners; `cornerRadius` on a scene path), ids for edge labels (`edge:<i>:label`
  with its plate `edge:<i>:plate`) and `origin` for manual layouts (so states of a figure line up). Orthogonal diagrams whose
  edges of different looks met at one port now have shifted ports; straight routes are unchanged.
- Structure diagrams, looks: `fillOpacity` and `strokeOpacity` on scene styles and on node and group looks (pale tinted
  regions); edge `labelColour`, `labelSize` and `labelWeight`; `StructureGroupLook.labelWeight`, `labelPosition` and
  `labelSize`; node shape `'pill'` and `fontWeight` and `fontSize` on the node look; `StructureNode.note` may be a record
  (`position` above, below or beside, a solid or dashed `tie`, colour, size and weight); and TeX labels are sized from their
  typeset width (`texExtent` in `omai-render/maths`), so the boxes around them fit: **existing diagrams with TeX labels come
  out smaller**.
- Docs: `active` keeps a playing run playing when a slide is shown again; pause explicitly to stay paused.

## 0.1.8

Live playback is paced, so a playing session no longer spends its frames building a buffer nobody is watching. Measured on the
main thread with a 5 ms step and a 3000-step run (30 steps a second), the median frame went from 23 ms to 8 ms, the buffer
from about 880 steps ahead of the cursor to 15, and the steps computed in 8 s from 1119 to 249, with the cursor at the same
place.

- `useSession` and `useSessions` (main-thread producer, `'play'` start policy): while playing, computing stops once the head is
  `lookahead` steps ahead of the cursor and goes on when half of that is used. By default that is half a second of playback
  at the player's rate (at least 8 steps); `lookahead` in the hook options sets a number of steps, or `false` for the earlier
  behaviour (the whole run as fast as the frame budget allows). A primed or eager session still computes the whole run, at
  4 ms a frame while it plays (it was 12). The view moves when the head moves, so a resting producer never leaves the player
  waiting on a stale head. `LiveHandle.follow(step, fps?)` takes the rate.
- `SessionPlayer` plays a live run with a preroll: after Play, and whenever the clock catches up with the head, it waits for a
  quarter of a second of steps, or at most 250 ms and one step, then plays; the statistics line shows "buffering" and the steps
  ahead. Pressing Play therefore waits up to about 250 ms before the first motion (it was 40 to 120 ms). A single step
  dearer than a frame on the main thread still blocks the page at the step's rate: use a worker.

## 0.1.7

Fixes and additions from decksmith's work on 0.1.6, including orthogonal edge routing for diagrams. Everything is optional and the defaults draw as before, except the
line height of colour-bar labels.

- Sessions and players: `pause()`, `seek()` and `reset()` now win over a tick already queued, in `useLiveRun`,
  `usePlayback` and `SessionPlayer` (a `seek` after a `pause` could be overwritten by a late tick, so a run parked at the
  start or the end could land a few steps off). Every controller verb reads the current position and playing flag, not the
  values of the render it was made in, so a controller kept from an earlier render acts on the present state.
  `usePlayback` takes `active`, as `useLiveRun` and `useSession` do. `useLiveRun` has `madeWith` (the algorithm, config,
  seed, `maxSteps` and `capacity` the current run was made with; the data a slide draws is not captured, and the TSDoc shows
  how to snapshot it). `LiveHandle.playingNow()` is the synchronous playing flag.
- `chrome={false}` on the panel components (`SessionPanels`, `TapeView`, `RowsPanel`, `FieldPanel`, `ZoomPanel` and the record
  panels), and `FigureChromeProvider` and `PanelFigureProvider chrome` to set it for all panels below; a frame's own `chrome`
  wins. `StructureView` follows the provider.
- Charts: the lines of a multi-line colour-bar label are spaced at 1.3 times the type size (they were one type size apart, so a
  second line touched the value under it); `ticks.fontFamily` and `ticks.fontWeight`; point labels take `labelWeight` and
  `labelFamily`; `maskMatrix`'s `on` may be a function of the row and column, to colour cells by part.
- Controls: `Popover` and `Select appearance="menu"` take `container` (draw into a given element, placed in its coordinates and
  corrected for the scale it is drawn at, for a scaled slide), and `PopoverContainer` sets it for all popups below.
- Worlds: `greedyPath` never steps onto hazardous terrain (holes, lava, cliffs) unless `skip` says otherwise; the path of a world
  scene is the node `path`, the walls one group `walls`, and the explored and frontier overlays of `worldView` the groups
  `explored` and `frontier`, so `tones` and `recolour` reach them.
- Structure diagrams: `route: 'orthogonal'` on `diagram()` (default `'straight'`, unchanged) draws edges with right-angle bends:
  a connector leaves the side or bottom facing its target and enters perpendicular to its side with the arrowhead pointing in;
  straight when the boxes overlap on an axis, else an L or a Z (bend at the middle of the gap) that clears the other nodes with
  the fewest bends, else a detour; parallel segments are spread and edges that share a port merge; labels sit on a plate in the
  middle of the longest segment; bounds come from the routed points. The layered layout routes through its rank channels, the
  manual layout takes `route`, and the other layouts are re-routed (`withOrthogonalRoutes`). New: `StructureEdge.via` (waypoints),
  a multi-line muted `detail`, multi-line and TeX edge labels, `StructureGroup.look` (colours, dashed frame), `StructureNode.note`
  (text under a node), and factor and dot labels that avoid edges and nodes. Known limits: overlapping boxes still fall back to a
  slanted line, and the shapes do not minimise crossings. Existing diagrams are unchanged except where a factor or dot label
  crossed an edge or a node, which now moves.
- Belief propagation: the observation's frame lists `sent`, the messages (by variable and factor name) the last step sent.

## 0.1.6

Convolutional sparse coding and dictionary learning, ported from the AIFN engine. Nothing else in the packages changes.

- `omai-engine/optim`: `convolutionalSynthesis` and its adjoint `convolutionalAnalysis`; `convolutionalSparseCode` (ISTA or
  FISTA, built on `proximalGradientAlgorithm` and `proxL1`) and `convolutionalDictionaryLearning`, each with an
  `Algorithm` form that serialises and resumes and logs on typed `cdl/` paths; `matchFilters` (learnt against known
  filters, up to shift and sign). The signal is a vector or an `[N, 1]` column, so a window of a `TimeSeriesData` works,
  including the `electrocardiogram` dataset (the docs show how). With every code map at zero, the filter update no longer
  divides by zero (the AIFN version returned `NaN`). `initialisation: 'energy'` starts the filters on the most energetic
  stretches and recovers planted pulses for every key; the default stays `'random'`.
- `omai-engine/datasets`: `pulseTrain`, a signal of planted pulses with known filters, sparse maps and positions as its truth.
- `omai-engine/decomposition`: `convolutionalDictionaryMethod` and `convolutionalDictionaryProblem`, a session over
  `pulseTrain` with the probes `cdl/filters`, `cdl/codes`, `cdl/reconstruction`, `cdl/planted` and `cdl/recovery`.

## 0.1.5

Closes the gaps found by decksmith while it moved its slides onto omai 0.1.4, and adds the front page to the repository's
website. Everything new is optional and the defaults draw as before, except where a line below says otherwise.

Packaging and the agent index:

- `omai-render` now ships `dist/react/maths.css`: the build copies stylesheets after `tsc` and fails if a `.css` import in
  `dist/` has no file. (0.1.4 imported a file it did not ship.)
- The diffusion kit (`stochastic`: noise schedules, `forwardSample`, `weightedDiffusionLoss`, `ddimSampler`,
  `diffusionTrainer`, `scoreNetwork`, `networkModel`), the 2-D target densities (`datasets/densities`) and importance
  sampling are in `llms.txt` and `index/*.md`, with `@index` tags. Both `slicedWasserstein` functions (`losses`: returns
  the power unless `root`; `optim`: always the root) are indexed and say which is which.

Render:

- `chrome={false}` on `FigureFrame` and `SceneFrame` draws the figure bare (no expand, export or settings buttons);
  `StructureView` takes `chrome={false}` and `zoomControls`.
- Charts: axis labels follow `figure.fontSize` (`cartesian`, `subplots`); the literal 10 and 12 px sizes in the layers
  are gone, so labels that were 10 px are now the figure's size (11 px at the default); give `fontSize` or `labelSize`
  to pin one. Colour bars take `fontSize` and `width` and reserve room for long labels. `adjustable: 'box'` shrinks the
  plot box for `aspect: 'equal'` instead of widening the ranges. `AxisSpec.ticks` (`interval`, `rotate`, `fontSize`).
  `points` labels take `labelSize`, `labelPosition` and `labelColour` and show with `symbol: 'none'`. `annotations`
  takes `regions` (shaded rectangles and bands); `plotRectOf` and `Projection.rect` give the plot rectangle.
  `vectorField` takes `range` and `ramp`. Matrices take `rowColours`, `colColours` and `marks`, and there is a
  `maskMatrix`.
- `DraggableLine` takes `handle` (`bar`, `square` or `circle`; hollow or solid), `DraggablePoints` takes `shape`.
  `NumberField` takes `parse` and `draftText`, so a value can be shown and typed as words. `Select` takes
  `appearance="menu"` (a library popup in place of the browser's list; `DatasetPicker` passes it on). `Tex`, `Equation`
  and `Derivation` take `align`. `SceneView` and `SceneFrame` take `tones` (draw named nodes in other paints).
- Sessions and players: `useSession` and `useLiveRun` take `active` (nothing computes while false; the tape is kept),
  expose `disposed` and, on a session, `madeWith` (the config and seed the current run was made with). A callback queued
  before `dispose()` no longer throws or advances a disposed run. `SessionPlayer` takes `fps`, `onFpsChange`,
  `eagerToggle` and `statistics`; `SessionPreferencesProvider` and `useSetSessionPreferences` set the defaults (the
  stored value still wins; `storage={false}` keeps nothing); `PanelFigureProvider` and `usePanelFigure` set the size and
  type size of every panel; `SessionPanels` takes `figure`. A finished run reports `progress` 1 against its own length.

Structure diagrams (`omai-engine/scene` `structure` and `omai-render/structures`):

- `StructureNode.position` and `layout: 'manual'`; `look` on nodes and edges (colour, stroke, dash, shape) with the
  shapes `none` (text only) and `stack`; multi-line labels (`\n`); `bidirectional` and `labelAt` on edges; `describe`
  takes `target` (an input to output edge, for an autoencoder).
- Edge labels are drawn above the nodes on a small plate and move off nodes they would cover; group boxes are as wide as
  their labels; the scene grows to hold labels below shapes and notes (so a diagram can be a little larger and a label a
  little off where it was). The tree, bipartite, circular and force layouts honour `rankSep` and `nodeSep`.

Engine:

- Worlds: `valueStyle` for `toScene` and `worldView` values (a paint or a colour ramp, `range`, `maxOpacity`); a `NaN`
  among the values no longer switches all shading off; `greedyPath`. Scenes: `recolour`.
- Belief propagation: `granularity: 'factor' | 'message'` takes smaller steps and ends in the same beliefs; every
  variable's belief is in the observation's frame.
- `inverseSqrtDecay` (and an `inverseSqrt` schedule in the table); `swissRoll` takes `dimension: 2`;
  `importanceEstimate` (unbiased estimate with its standard error).
- Traced states: `Algorithm` documents what a view may read (`observe` and `ctx.log` at emit time; `session.state` is the
  live object; `stateAt` is exact through checkpoints) and takes an optional `snapshot`, which `useLiveRun` uses when it
  keeps a state.

Moving from the earlier library, what changes an answer:

- Random draws come from keys, so a toy example's numbers differ from the old streams.
- `linearModel`'s `alpha` is the penalty on the per-sample deviance: an old `l2` on a summed loss is `alpha = l2 / n`.
  Numbers are rounded half to even.
- A training run's loss is the batch loss before the update, so it is one iteration behind the old figure.
- The diffusion forward process takes continuous times `t`, where the old code drew integer levels 1 to 1000.

## 0.1.4

The project is renamed omai (Observable Methods in Machine Learning); the repository is `njtwomey/omai`. Nothing else
changes in what the code does. The renames are the breaking part:

- The packages are `omai-engine`, `omai-render` and `omai-meta` (were `mdml-*`), so every import path changes:
  `omai-engine/tensor` for `mdml-engine/tensor`.
- `MdmlError` is `OmaiError` and `isMdmlError` is `isOmaiError`.
- The environment variables `MDML_*` are `OMAI_*` (`OMAI_TEST_WORKERS`, `OMAI_SITE_BASE`, ...).
- The schema strings of saved files start with `omai.` (`omai.run/1` for a trace, `omai.fixture/` for fixtures). Tapes saved
  by 0.1.3 and earlier carry the old strings and do not load.
- The Python package of the oracle is `omai_oracle`.

## 0.1.3

A structural review of the core (record: `docs/code-review/`, start at `summary.md`). Much of it is behaviour-preserving, but
the public surface changes in the ways listed here, so read this before upgrading from 0.1.2.

**Numerical results that were wrong are now right.** Rank-deficient `lstsq` and `polyfit` return the minimum-norm solution
(they returned garbage of size 1e15); `matmul` no longer turns 0 x NaN into 0 (so neither does `einsum`); `delaunay` on
cocircular points; `svd`, `norm` and the root finders at extreme scales; empty-axis reductions throw as numpy does; the
samplers validate their parameters; NaN no longer reads as a tie in rank tests or as certainty in `chdtr` and `fdtr`;
`permutationTest` with `pairings` enumerated every permutation n! times; `erfinv`, `betainc`, `gammainc`, `tanhSinh`, the
Cauchy `ppf` tails and `floorDiv(0, -1)` at their edges; `vmap(grad(f))` evaluated `f` twice before reporting a missing rule.

**Speed (results unchanged).** `scheduler.fired`, the gamma and count samplers (about 20x), `einsum` (30x), general `eig`
(n = 200: 15.6 s to 0.26 s), `convolve`, `spmv`, OMP, the stationary kernels' Gram matrices (7x to 20x), the elementwise and
reduction kernels, reverse mode (`grad` of a chain 142 ms to 10 ms) and the decision-surface frame (29 ms to 5 ms).

**Breaking: native arrays become tensors (decision D-009).** Public numeric functions take a `TensorLike` (a tensor, a typed
array or nested arrays, so old calls still compile) and return tensors. Done for `random`, `data`, `stats`, `metrics`,
`numerics`, `optim` and `losses` and their result records (about 180 signatures; the full lists are in `docs/structure.md`,
section 2). Examples: `random.dirichlet`, `categorical`, `multinomial`, `aliasTable` (its fields are tensors), `data.balancedWeights`
and `noiseTransition`, `stats.ranksOf`, `metrics.auc` and the curve and confusion records, the polynomial functions (`polymul`,
`polyroots`, ...), `homography`, `GlmProblem.x` (now the `[n, d]` matrix; `n` and `d` are gone), `constraintNullSpace(C)` (no `k`).
Exposition records stay plain data. New: `tensor.toVector`, `tensor.fromVector`.

**Breaking: one name, one meaning.** 59 generic type names that meant different things in different places were renamed to what
they are: `Matrix` (now `ShapedArray`, `ExprMatrix`, `DenseMatrix`, `Rows`), `Box` (`BoundVectors`, `BoxCoords`, `LayoutBox`, `Aabb`),
`Mat` (`ObservationMatrix`), `Bounds`, `Constraint`, `Schedule`, `Selection`, `Direction`, `Kernel`, `Sampler`, `Tree` and others;
`metrics.matrix` is `shapedArray`. No deprecated aliases. `make lint` now forbids redefining the retired names.

**Breaking: removed.** `Context.backend` and `Context.dtype`, `BackendCapabilities`, `supportsDType`, the `not`, `and`, `or` and
`xor` kernels, `avalOf`, `Tolerance`, `defaultTolerance`, `resolveTolerance`, `data.RowColumn`.

**One failure convention.** Result records carry `status` (the one `RunStatus` vocabulary: `converged`, `completed`, `stopped`,
`diverged`, `failed`) and `converged`; non-convergence does not throw (`fixedPoint` now returns a result at its cap instead of
throwing); invalid arguments throw `MdmlError('value')` (`shape` only for dimensions that disagree, `domain` only for a kernel
hyperparameter range). The factorisations, Krylov solvers and nearest-neighbour queries reject NaN and Infinity input with `value`.
`iterate`, `runAlgorithm` and `runFor` share one stepper and agree on the end status. Tape end statuses of the root finders
and eigen iterations at their cap are `completed`.

**Other additions.** `Kernel.psd`; `Primitive.linear`; `RecordBoundary`, `expositionSamples` and `validateScene`; `useTape(file,
registry, onError)`; optional `label` on `Chart`; opt-in `gradTolRel` on the generic solvers; preconditioned `minres`; optional
`CreateOptions` on `arange`, `linspace`, `eye` and the other constructors; `GroupReport.minSize`; `TestResult.status`.

**Tapes.** Checkpoint states are written with the shared JSON codec (typed arrays as `{ $typed, values }`, non-finite numbers and
-0 survive JSON text). Tapes saved by 0.1.2 still load.

**Tooling.** `make layers` checks the tiers of the core and file-level import cycles; `make api-surface-check` (the digest of every
export's signature) runs in `make verify`, `make check` and CI; the render test helpers are no longer in the published package.

## 0.1.2

- mdml-render: a third start policy for sessions, `start: 'first'` (primed): `useSession`, `useSessions`,
  `useLiveRun` and `SessionPlayer` compute the whole run in the background and park the cursor at step 0, paused,
  until play. `start: 'play'` is today's live (the default) and `start: 'end'` today's eager.
- mdml-render: eager no longer blocks the page. An engine `mode: 'eager'` (and `start: 'end'`) is computed in
  animation-frame slices by the hook, and the cursor jumps to the end when the run is done, instead of computing the
  whole run synchronously when the session is made.
- mdml-render: the live handle has `status` (`preparing`, `ready`, `running`), `progress` (0 to 1), `playing`, `play()`,
  `pause()`, `dispose()` and an `onReady` hook option; `dispose` stops the producer, terminates the worker and
  releases the tape, and unmounting calls it. `useLiveRun` returns `phase`, `progress`, `oldest` and `dispose`, takes
  `start` and `onReady`, and keeps its history in a ring buffer.
- mdml-render: the player's clock no longer slows when drawing is slow (it skips steps instead), and
  `SessionPlayer` takes a `playhead` ref that holds the step the clock has reached.
- mdml-render: hand-made handles need `...STILL_HANDLE` for the new members.
- mdml-engine: the linear-programming solver no longer ends on a singular basis for programs where every ratio ties (a
  nearly tied game's correlated equilibrium): a pivot must be large beside its column (`pivotFloor`, default 1e-7),
  `linprog` retries without that floor before the interior point, and a simplex that reaches its default iteration limit
  falls back too. Measured on a nearly-tied generator: 4 failures in 120,000 solves before, 2 in 240,000 after.
- Tests: five flaky property tests fixed (autocorrelation of denormals, the ray cast at a world's boundary, NMS
  thresholds, the spline's finite-difference step, and the text round trip of a negated sum among them); each was a
  false or too-tight claim, not a library bug.

## 0.1.1

- The agent index covers mdml-render as well as mdml-engine: `packages/render/llms.txt` (with a hand-written
  `llms.header.md`), `packages/render/index/` and `index.json`, published with the package. 161 render entries are
  tagged (67 in `react/`, 94 elsewhere), each with a short call to copy, for example `gridSpec(2, 3)`, `bento(...)` or
  `<SessionPlayer live={live} at={at} onScrub={setAt} />`.
- A generated `llms.txt` at the repository root maps the packages (mdml-engine, mdml-render, and mdml-meta as not
  indexed).
- The collector (`mdml-meta` extract, `scripts/agent-index.ts`) indexes several packages: outputs per package, a check
  of stale files per package and of the root file, the same tag vocabulary for all.
- The headers of the engine's and render's `llms.txt` refer to each other.
- mdml-render: removed exports that nothing in the repository used or that the session layer replaced: `EnvView`,
  `EnvViewProps`, `useEnvStepper`, `EnvStepper`, `EpisodePlayer`, `EpisodePlayerProps`, `MethodControls`,
  `MethodControlsProps`, `SessionControls`, `SessionSettings`, `initialSettings`, `logsOf`, `PlaybackSource`,
  `LiveOptions`, `precomputedSource`, `liveSource`, `EpisodeStep`, `episodeSteps`, `stepCaption`, `episodeTimeline`,
  `SunIcon`, `MoonIcon`, `MonitorIcon`, `MenuIcon`, `SceneFigure`, `bestTrialText` and `isProbePending`.
- mdml-render: the player's buttons are grouped (the run, the playback, the frames).
- mdml-engine: the planar flow's inverse works when `w . u_hat` exceeds 1 (the bisection bracket was too narrow).

## 0.1.0

- First release. mdml-engine and mdml-render were released as separate GitHub releases.
