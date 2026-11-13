# Survey of variational inference and stochastic variational inference, and what omai takes from it

Part of the [probabilistic programming plan](PLAN.md). The earlier deep dive ([survey.md](survey.md), [algorithms.md](algorithms.md)
section C, [inventory.md](inventory.md), PLAN.md work package WP7) was written mostly with expectation propagation (EP) in mind. This
file is the same exercise for variational inference (VI) and stochastic variational inference (SVI): the libraries, the literature,
what omai has, and what a complete toolkit would contain. It is the basis for building VI up the way EP was built up
([ep.md](ep.md), [ep-status.md](ep-status.md)): a compiler, an engine, rules, methods, a suite of small verified problems, and gaps as data.

"VI" here means the whole family: mean-field and structured VI, coordinate ascent (CAVI) and variational message passing (VMP), SVI with
guides and ELBO estimators, natural-gradient and amortised VI, and the neighbours (Laplace, Pathfinder, Stein).

This is a document only. No source code was changed.

## 1. How to read the claims

Each claim carries the source it rests on. The tags are those of [survey.md](survey.md), plus one:

| tag | meaning |
| --- | --- |
| [W] | read on the web on 2026-11-13 (documentation page, GitHub API listing or file, arXiv abstract page). The source is a link or a key from section 12. |
| [I] | read in the source of a package installed in the oracle venv (`.venv/lib/python3.13/site-packages`, read 2026-11-13): NumPyro 0.22.0, BlackJAX 1.7.1, optax 0.2.8, scikit-learn, GPyTorch, torch. |
| [O] | read in this repository (code or documents) on 2026-11-13, at commit 80aa88af. |
| [M] | from memory. Correct in outline, not verified in detail. |

A paper entry whose arXiv page was opened on 2026-11-13 and whose title and authors matched is a link with no tag. A paper without a link, or
marked [M], was not opened. Counts and dates of library releases are from the GitHub API on 2026-11-13 unless a tag says otherwise.
The 2026-11-10 verification pass of [verification.md](verification.md) is cited as [V].

## 2. What the survey finds, in ten points

What a complete toolkit has that omai lacks, in the order of how much each would change what a user can do (details in sections 7, 9 and 10):

1. **Diagnostics of a fitted guide.** omai reports an ELBO trace, and Pathfinder reports a Pareto k-hat. A fitted SVI guide has no k-hat, no
   importance-weighted evaluation, no variational SBC and no gradient-noise report on the tape, although `paretoSmoothedWeights` and `sbcMethod`
   exist. Yao et al. 2018 is the reference for this and no library of the six below packages it as one call.
2. **Objectives other than the ELBO family.** omai has the ELBO, mean-field KL, Renyi, IWAE and DReG. Missing: forward KL and
   (reweighted) wake-sleep, chi-divergence (CUBO), general f-divergences and tail-adaptive weights, SMC-based bounds, Stein and Wasserstein objectives.
3. **Deterministic ADVI and covariance correction.** Fixed draws plus a quasi-Newton solver (DADVI) and linear-response covariances (LRVB)
   remove the stochastic-optimisation noise and the mean-field variance error. omai has fixed-draw ELBO evaluation (`elboAt`) and L-BFGS but not the method.
4. **Variational Gaussian processes.** omai has the VFE sparse GP as a batch fit. Missing: the stochastic (minibatch) whitened SVGP, variational
   strategies, natural-parameter variational distributions and non-Gaussian likelihoods.
5. **Variational Bayesian neural networks.** Missing: Bayes by Backprop layers, local reparameterisation, flipout, variational online Newton (VOGN, Vadam),
   noisy natural gradient with K-FAC, and Laplace-redux (last-layer and linearised). The pieces (K-FAC in `optim/preconditioned.ts`, Laplace on programs) exist separately.
6. **VMP and SVI are not joined.** VMP runs 92 of 102 atoms ([ep-status.md](ep-status.md)); natural-gradient SVI exists only for `conjugateNaturalGradientAlgorithm` and the Gaussian
   guides. A general "local updates by message passing, global natural-gradient step, plate subsampling" on a compiled factor graph, structured VMP and collapsed VI are missing.
7. **Discrete-latent gradient estimators.** Present: score function with baselines (TraceGraph), enumeration (TraceEnum). Missing: VIMCO-style
   leave-one-out baselines for multi-sample bounds, REBAR and RELAX, and relaxed (Gumbel-softmax) sites inside the ELBO estimators (the estimators
   exist as functions in `sampling/gradient-estimators.ts`, and no `elbo*.ts` or `guides*.ts` file refers to them).
8. **Richer guide families.** Present: normal, full-rank, low-rank, Laplace, IAF, coupling and planar flows, structured, mixture, amortised. Missing:
   hierarchical and auxiliary-variable guides (semi-implicit, hierarchical variational models, variational boosting), implicit and adversarial guides, particle guides as a
   program method (SVGD exists as `svgdDirection` in `sampling/langevin.ts` only), annealed guides (DAIS), spline and block-autoregressive flows as guides.
9. **No registry or table for VI.** EP has `defineOperator`, a registry, atoms and a coverage report. VI has estimator objects and guide functions passed
   by hand to `svi`, no table of ELBOs, guides and gradient estimators (the way `smoothSolvers` is a table of solvers), and no suite of small problems with known optima.
10. **Typed guide parameters.** Guide parameters are a string-keyed record (`x_auto_loc`, `x_auto_scale`) of `TensorLike` and the optimiser sees an untyped `ParamTree`.
    A typed parameter spec with shapes and supports would let the unconstraining transform, the initialisation and the serialisation come from one declaration (section 6).

Smaller gaps: INLA and nested Laplace, MAP-based and SVGD inference for programs, stochastic EP linked to minibatches, Stan-style `eta` adaptation (the step-size
sequence `scaleByAdvi` exists, the adaptation search does not), and a convergence rule that reads the ELBO the way Stan's does (relative change and a median test).

## 3. What omai has today

Read from the index (`packages/engine/index/probprog.md`, `message-passing.md`), the source files and [inventory.md](inventory.md) [O]. Work package WP7 of the plan is marked done.

| area | what exists | where |
| --- | --- | --- |
| SVI driver | `sviAlgorithm`, `svi` (a model, a guide, an `ElboEstimator`, an optimiser given as a `GradientTransformation`, steps, tolerance on the smoothed ELBO), `sviPosterior`, `finalElbo`; the method `sviMethod` (steppable, resumable, anytime posteriors) | `probprog/engines/svi.ts`, `probprog/inference/svi-method.ts` |
| ELBO estimators | `traceElbo` (pathwise plus score terms with a baseline), `traceMeanFieldElbo` (analytic KL), `renyiElbo`, `importanceWeightedElbo`, `traceGraphElbo` (Rao-Blackwellised, baselines), `traceEnumElbo` (finite discrete latents summed out), `stlElbo`, `dregElbo`, `elboAt` (fixed draws, for oracles) | `probprog/elbo*.ts` |
| Guides | `autoNormal`, `autoDelta`, `autoMultivariateNormal`, `autoLowRankMultivariateNormal`, `autoLaplace`, `autoIafNormal`, `jointGuide`; `autoFlowNormal` (planar, radial, RealNVP coupling), `autoStructured` (parents, Markov blanket or full), `autoMixtureNormal` (enumerated component), `amortisedGuide` (neural encoder of the local latents), `laplaceInitialParams` | `probprog/guides*.ts` |
| Plates | plates with `subsampleSize` and a log-density multiplier (minibatch scaling); guide sites record the plates and whether any is subsampled | `probprog/primitives.ts`, `guides.ts` |
| Natural gradient | `gaussianNaturalGradientAlgorithm` (mean-field or full-rank Gaussian, step in the mean parameters), `conjugateNaturalGradientAlgorithm` (minibatch conjugate updates, Robbins-Monro rate); `naturalGradientDirection`, K-FAC in `optim/preconditioned.ts` | `probprog/engines/svi-natural.ts`, `optim/preconditioned.ts` |
| Pathfinder, Laplace | `pathfinderAlgorithm` (L-BFGS path, best ELBO, PSIS draws, multi-path, k-hat); `laplaceFit`, `laplaceApproximation`, `laplaceMethod`, `diagnoseMode` | `probprog/engines/pathfinder.ts`, `laplace.ts` |
| Methods (the convention) | `sviMethod`, `traceGraphSviMethod`, `traceEnumSviMethod`, `stickingTheLandingMethod`, `renyiSviMethod`, `structuredSviMethod`, `mixtureSviMethod`, `amortisedSviMethod`, `naturalGradientSviMethod`, `conjugateNaturalSviMethod`, `pathfinderMethod`, `laplaceMethod`; a kind table `sviExtraKinds` | `probprog/inference/svi-*.ts`, `svi-kinds.ts` |
| Optimisers | `GradientTransformation`s in the optax style: `chain`, `scaleByAdam`, `scaleByRms`, `scaleByAdvi` (Stan's adaptive step sequence), momentum, clipping; a `schedules` table | `optim/transform.ts`, `optim/schedule-table.ts` |
| Message-passing VI | `vmpSpecMethod`; the engine runs EP, VMP and BP as settings; 64 operators have a VMP rule (37 exact, 4 bound, 23 numeric); VMP runs 92 of the 102 atoms; `vmpCoverage` | `message-passing/`, `probprog/ep/ep-coverage.ts`, [ep-status.md](ep-status.md) |
| Hand-written CAVI and online VI | `variationalMixtureAlgorithm` (Bayesian Gaussian mixture, Dirichlet or stick-breaking weights, matches scikit-learn), `ldaAlgorithm` (batch and online variational LDA), discrete mean field, VMP and TRW in `pgm/inference/variational.ts`, the VFE sparse GP | `mixture/variational.ts`, `decomposition/lda.ts`, `pgm/`, `gp/sparse.ts` |
| Gradient estimators | `scoreFunctionGradient` (baselines none, mean, leave-one-out), `pathwiseGradient`, `straightThroughGradient`, `gumbelSoftmaxGradient`, `gradientError`; implicit reparameterisation in gamma, beta, chi-square and Dirichlet draws | `sampling/gradient-estimators.ts`, `dists/` |
| Particles and evidence | `svgdDirection` (the SVGD direction with an RBF kernel, no method around it), annealed importance sampling and evidence, `paretoSmoothedWeights`, `importanceEss` | `sampling/langevin.ts`, `sampling/importance.ts`, `sampling/evidence.ts` |
| Diagnostics and validation | `gradientMoments` (gradient mean, variance and signal-to-noise over repeats), `sbcMethod`, `agree`, `elboRun` records with the Pareto k-hat of Pathfinder, `sviCampaigns` against benchmark truths, results `svi-banana.md`, `svi-bimodal.md`, `svi-gamma-poisson.md`, `svi-logistic-regression.md`, `svi-normal-normal.md`, `sbc-svi-normal-guide.md` | `probprog/elbo-diagnostics.ts`, `probprog/validation/`, `probprog/models/svi-plans.ts`, `results/` |
| Oracles installed | NumPyro (ELBO fixtures at fixed draws exist), BlackJAX 1.7.1 with `vi` (mean-field, full-rank, Pathfinder, multi-Pathfinder, SVGD, Schrodinger-Follmer), scikit-learn (BayesianGaussianMixture, LatentDirichletAllocation), GPyTorch (variational strategies), torch. Not installed: Pyro, PyMC, TFP, any Stan interface | [I] |

## 4. The libraries

### 4.1 Versions and what each offers

Dates are the GitHub release dates read on 2026-11-13 [W: gh API, L24] except where a tag says otherwise.

| system | version and date | VI offering (names as in the documentation) |
| --- | --- | --- |
| Pyro | 1.9.2, 2026-10-03 | `SVI` with `step` and `evaluate_loss`; ELBOs `Trace_ELBO`, `TraceMeanField_ELBO`, `TraceGraph_ELBO` (provenance tracking, baselines), `TraceEnum_ELBO`, `TraceEnumSample_ELBO`, `TraceTMC_ELBO` (tensor Monte Carlo), `TraceTailAdaptive_ELBO`, `RenyiELBO`, JIT variants, MMD (`trace_mmd.py`); `ReweightedWakeSleep`; `CSIS` (`csis.py`); `SVGD` (`svgd.py`); `Predictive`, `WeighedPredictive`; autoguides (section 4.2) [L1, L2, L23] |
| NumPyro | 0.22.0, 2026-09-18 | `SVI` as pure `init`, `update`, `run`, `evaluate` over an `SVIState`; ELBOs `Trace_ELBO` (options `num_particles`, `vectorize_particles`, `multi_sample_guide`, `sum_sites`), `TraceMeanField_ELBO`, `TraceGraph_ELBO`, `TraceEnum_ELBO` (experimental), `RenyiELBO`; autoguides including `AutoBNAFNormal`, `AutoDAIS`, `AutoSemiDAIS`, `AutoSurrogateLikelihoodDAIS`; `numpyro.contrib.einstein` (`SteinVI`, `SVGD`, kernels) [L3, L4, L20, I] |
| TensorFlow Probability | 0.25.0 (2024-11-08 [V]); repository still pushed 2026-11-09 | `tfp.vi`: `fit_surrogate_posterior` (and `_stateless`), `monte_carlo_variational_loss`, `GradientEstimators` (score function, reparameterisation, doubly reparameterised, VIMCO), the f-divergence ("Csiszar") functions `kl_forward`, `kl_reverse`, `amari_alpha`, `chi_square`, `jensen_shannon`, `jeffreys`, `pearson`, `squared_hellinger`, `t_power`, `total_variation`, `triangular` and others, `mutual_information`. `tfp.experimental.vi`: surrogate-posterior builders `build_factored_`, `build_affine_`, `build_affine_..._from_base_distribution`, `build_split_flow_`, `build_asvi_surrogate_posterior` (all also `_stateless`). `tfp.layers`: variational dense and convolution layers [L5, L6, L23] |
| Stan (CmdStan) | 2.40.0, 2026-09-16 | `variational` with `algorithm=meanfield` (default) or `fullrank`; options `iter`, `grad_samples` (1), `elbo_samples` (100), `eta`, `adapt` (engaged, 50 iterations), `tol_rel_obj` (0.01), `eval_elbo` (every 100), `output_samples` (1000); labelled experimental in the output. Also `pathfinder` (with PSIS, `psis.hpp`) and `laplace` [L11, L23, V] |
| Turing.jl and AdvancedVI.jl | Turing 0.49.0 (2026-09-13); AdvancedVI 0.7.0 (2026-06-07) | AdvancedVI algorithms `KLMinRepGradDescent` (alias `ADVI`), `KLMinRepGradProxDescent`, `KLMinScoreGradDescent` (alias `BBVI`), `KLMinNaturalGradDescent`, `KLMinSqrtNaturalGradDescent`, `KLMinWassFwdBwd`, `FisherMinBatchMatch`; entropy estimators `ClosedFormEntropy`, `MonteCarloEntropy`, `StickingTheLandingEntropy`; families `MvLocationScale`, `FullRankGaussian`, `MeanFieldGaussian`, `MvLocationScaleLowRank`, `LowRankGaussian`; subsampling objective; tutorials on large data, Stan models, flows and constrained posteriors. Turing wraps it as `vi(model, q, n)` with `q_meanfield_gaussian` and `q_fullrank_gaussian` [L7 to L10, L32, L23] |
| PyMC | 6.4.0, 2026-11-01; pymc-extras 0.16.0 | `pm.fit` with methods `advi`, `fullrank_advi`, `svgd`, `asvgd`; classes `Inference`, `KLqp`, `ImplicitGradient`; approximations `MeanField`, `FullRank`, `Empirical`; operators `KL`, `KSD`; `Minibatch` random variables; update rules `adam`, `adagrad_window`, `rmsprop` and others. In pymc-extras: `fit_dadvi`, `fit_pathfinder`, `fit_laplace`, `fit_INLA`. The `pymc/variational` directory has no flows module [L12, L13, L21, V, L23] |
| Edward and Edward2 | not checked | Edward: inference objects (`KLqp` and others). Edward2: models as functions with intercepted random variables, in TFP. [M] |
| GPyTorch | 1.15.2, 2026-02-28 | `gpytorch.variational`: strategies `VariationalStrategy` (whitened, Hensman 2015), `UnwhitenedVariationalStrategy`, `CiqVariationalStrategy`, `NNVariationalStrategy`, `OrthogonallyDecoupledVariationalStrategy`, `BatchDecoupledVariationalStrategy`, `GridInterpolationVariationalStrategy`, `IndependentMultitaskVariationalStrategy`, `LMCVariationalStrategy`; distributions `CholeskyVariationalDistribution`, `MeanFieldVariationalDistribution`, `DeltaVariationalDistribution`, `NaturalVariationalDistribution`, `TrilNaturalVariationalDistribution`; the `NGD` optimiser; objectives `VariationalELBO`, `PredictiveLogLikelihood`, `GammaRobustVariationalELBO` (named, not described on the page read) [L14, L23] |
| BoTorch | not checked | Uses GPyTorch variational GPs for approximate models. [M] |
| Bean Machine | archived, last release 2022-09 [V] | ADVI (a Gaussian guide per site), MAP (a delta guide per site), a `variational_inference` doc page, tutorials on ADVI, Bayesian neural networks with ADVI and a mixed model [L22] |
| Infer.NET | MIT, NuGet 0.4.2504.701, 2025-04-07 [V] | Variational message passing and EP as algorithms of one compiler. The documentation states that VMP maximises a lower bound on the evidence, converges to some solution, is zero-forcing, depends on the message initialisation and schedule, and needs symmetry breaking in symmetric models [L16] |
| BayesNewton | repository without releases | JAX library for GPs (sparse, Markov) with VI, EP, power EP, Laplace and Newton-style methods as variants of one Newton scheme; Riemannian-gradient updates for positive-definite constraints [L17] |
| BlackJAX | 1.7.1 [I] | `blackjax.vi`: `meanfield_vi`, `fullrank_vi` (objective classes `KL` and `RenyiAlpha`), `pathfinder`, `multipathfinder` (with `psis_weights`), `svgd`, `schrodinger_follmer` [I] |
| scikit-learn | 1.9.1 | `BayesianGaussianMixture` (variational, Dirichlet-process stick-breaking or Dirichlet-distribution weights, `lower_bound_` per iteration); `LatentDirichletAllocation` (batch and online variational Bayes after Hoffman et al. 2010 and 2013; `learning_decay`, `learning_offset`, `batch_size`, `partial_fit`, `perplexity`) [L18, L19] |

Notes on the names the owner asked about:

- "CSIS" is Pyro's compiled sequential importance sampling (`csis.py`, from Le, Baydin and Wood 2016, [arXiv 1610.09900](https://arxiv.org/abs/1610.09900)). TFP has no CSIS. TFP's "Csiszar" functions are f-divergences (Csiszar's name), which is a different thing [L1, L5].
- The Pyro doc for `TraceTailAdaptive_ELBO` says its `loss` method is not implemented: only the gradient is [L1].
- NumPyro's `TraceEnum_ELBO` does not support `AutoContinuous` guides and the page suggests `AutoNormal` [L3].
- A NumPyro developer states on the Pyro forum that SteinVI with one particle is SVI and SVGD is SteinVI with `AutoDelta` (community statement, not documentation) [L20].
- PyMC's DADVI (`fit_dadvi`, 30 fixed draws by default, off-the-shelf scipy optimiser) is in pymc-extras; one open pull request (April 2026) reports a failure of its JAX gradient backend [L21].

### 4.2 Guide families offered

| family | Pyro | NumPyro | TFP | Stan | AdvancedVI | PyMC |
| --- | --- | --- | --- | --- | --- | --- |
| point mass (MAP) | `AutoDelta` | `AutoDelta` | trainable `Deterministic` in a surrogate [M] | (optimisation method) | (not a family) | `MAP` was in PyMC3 [M] |
| mean field | `AutoNormal`, `AutoDiagonalNormal` | `AutoNormal`, `AutoDiagonalNormal` | `build_factored_surrogate_posterior` | `meanfield` | `MeanFieldGaussian` | `MeanField` |
| full rank | `AutoMultivariateNormal` | `AutoMultivariateNormal`, `AutoBatchedMultivariateNormal` [I] | `build_affine_surrogate_posterior` | `fullrank` | `FullRankGaussian` | `FullRank` |
| low rank | `AutoLowRankMultivariateNormal` | `AutoLowRankMultivariateNormal`, batched [I] | none [M] | none | `LowRankGaussian` | none |
| Laplace | `AutoLaplaceApproximation` | `AutoLaplaceApproximation` | none | `laplace` method | none | pymc-extras `fit_laplace` |
| structured, model-following | `AutoStructured`, `AutoGaussian` (sparse precision from the model graph, "statistically equivalent to a full-rank" guide) | none | `build_asvi_surrogate_posterior` (convex mix of prior and mean-field parameters) | none | none | none |
| hierarchical, autoregressive | `AutoHierarchicalNormalMessenger`, `AutoRegressiveMessenger` | none | ASVI | none | none | none |
| discrete | `AutoDiscreteParallel` | (enumeration) | none | none | none | none |
| normalising flow | `AutoNormalizingFlow`, `AutoIAFNormal` | `AutoIAFNormal`, `AutoBNAFNormal` | any bijector, `build_split_flow_surrogate_posterior` | none | flows tutorial (Bijectors) | none in `pymc/variational` |
| annealed (HMC steps) | none | `AutoDAIS`, `AutoSemiDAIS`, `AutoSurrogateLikelihoodDAIS` | none | none | none | none |
| particles | `SVGD` | `SteinVI`, `SVGD` | none | none | none | `Empirical`, `SVGD`, `ASVGD` |
| combination of guides | `AutoGuideList` | `AutoGuideList` | joint distributions | none | none | `Group` (blocks of random variables) |

Sources: [L2, L4, L5, L6, L9, L11, L12, L13, I]. Cells marked [M] in the text above are from memory; the other cells are read from the pages and listings.

### 4.3 Other libraries on the same ground

- BlackJAX and Stan's Pathfinder implement the same algorithm as omai's `pathfinderAlgorithm`: both use PSIS weights and report k-hat-like diagnostics [I, L23].
- PyMC and Stan both let the user see the ELBO trace (`hist` in PyMC; `diagnostic_file` or `eval_elbo` in Stan [M]); neither reports the PSIS k-hat of the fitted guide [M]. Yao et al. 2018 describe the diagnostic and
  its use with Stan and the `loo` package [Yao 2018](https://arxiv.org/abs/1802.02538).

## 5. How the libraries structure VI

The owner asked for the abstraction layers and their names, the registries and tables of options, the extension points, and the testing structure, so that omai's VI can be organised the way its EP was.

### 5.1 The layers, named in each project

| layer | Pyro | NumPyro | TFP | AdvancedVI.jl | Stan | GPyTorch |
| --- | --- | --- | --- | --- | --- | --- |
| model | a Python function with `pyro.sample`, `pyro.plate`, `pyro.param`, run under effect handlers (`poutine`) | the same on JAX | a `JointDistribution` (`...Coroutine`, `...Sequential`, `...Named`) or any `target_log_prob_fn` | any object with the `LogDensityProblems` interface | a `.stan` program compiled to C++ with a log-density and gradient | a `ApproximateGP` with a prior and a likelihood |
| guide, variational family | a second function with the same sample sites (`pyro.sample` with the same names), or an `AutoGuide` that builds one from a prototype run of the model | the same; `AutoGuide` classes built from a prototype run | the "surrogate posterior": a `tfd.Distribution` with trainable variables; builders in `tfp.experimental.vi` | a variational family object (`MvLocationScale` and aliases) whose parameters are found by `Optimisers.destructure` | `normal_meanfield`, `normal_fullrank` (C++ `base_family.hpp`, `families/`) | a `VariationalDistribution` inside a `VariationalStrategy` |
| objective and estimator | an `ELBO` subclass: `Trace_ELBO`, `TraceGraph_ELBO`, ... with `loss`, `differentiable_loss`, `loss_and_grads` | an `ELBO` subclass with `loss` or `loss_with_mutable_state` | `monte_carlo_variational_loss` with a discrepancy function (the f-divergences) and a `GradientEstimators` member | the algorithm bundles the objective: `KLMinRepGradDescent` with an `entropy` estimator (`ClosedFormEntropy`, `MonteCarloEntropy`, `StickingTheLandingEntropy`) | the ELBO inside `advi.hpp`, with `grad_samples` and `elbo_samples` | an `MLL` object: `VariationalELBO`, `PredictiveLogLikelihood` |
| optimiser | `PyroOptim` wrapping a torch optimiser, with a scheduler wrapper | an optax-style `Optimizer` (`numpyro.optim`) [M] | a Keras optimiser passed to `fit_surrogate_posterior` (`optimizer=`) | an `Optimisers.AbstractRule` (default `DoWG`) | the adaptive step-size sequence in `advi.hpp`, controlled by `eta` | any torch optimiser, `NGD` for natural parameters |
| driver | `SVI(model, guide, optim, loss)`; `step`, `evaluate_loss` | `SVI(model, guide, optim, loss)`; `init`, `update`, `run`, `evaluate` over an `SVIState` | `fit_surrogate_posterior` (returns the loss curve) | `optimize(algorithm, max_iter, prob, q_init)`, built on `init`, `step`, `output` of an `AbstractVariationalAlgorithm`, with callbacks, warm-start `state` and `estimate_objective` | `cmdstan variational` | a training loop written by the user |
| use of the fit | `Predictive`; the guide's `median`, `quantiles`, `sample_posterior` | `Predictive`; the guide's `median`, `quantiles`, `sample_posterior` | `surrogate_posterior.sample`, `.log_prob` | `rand(q, n)`, `logpdf` | draws in the output CSV (first row the mean) | the posterior of the `ApproximateGP` |

Sources: [L1 to L5, L7 to L11, L14, L23]; the NumPyro optimiser and GPyTorch row cells marked [M] are from memory.

Observations for omai:

1. Two designs of the algorithm and its parts appear. In Pyro, NumPyro and omai the **estimator is a separate object** (`Trace_ELBO`, `ElboEstimator`) and the driver takes it as an argument. In AdvancedVI the **algorithm is the unit** (`KLMinRepGradDescent`
   contains the objective, the entropy estimator, the optimiser, the averager, the subsampling and an `operator` applied after each step), and a new algorithm implements `init`, `step` and `output`. omai's `ElboEstimator` plus `Algorithm`
   plus `defineInferenceMethod` already has both levels.
2. TFP and AdvancedVI treat the **family as the central object** and make the model a plain log density. Pyro and NumPyro treat the **guide as a program**. omai's guides are programs (`AutoGuide` is a callable with `sites`, `posterior`, `median`), as in NumPyro.
3. Only AdvancedVI states a **minimal interface for a family**: parameters through `Optimisers.destructure` (so the family is a `Functors` object), `rand`, `logpdf`, and `entropy` when the closed form is wanted; the stricter requirement of a differentiable sampling path is
   stated for the reparameterisation algorithms [L10].
4. `AutoGuide` in Pyro and NumPyro is built from a **prototype run of the model** (sites, shapes, supports). omai does the same (`guideSites`, `cachedGuideSites`).
5. NumPyro's `SVIState` and AdvancedVI's `state` mean a resumable fit; omai's `Algorithm` state and `sviMethod` snapshots are that.

### 5.2 Registries, tables of options and extension points

| project | tables or registries of options | how to add a guide | how to add an objective or estimator | how to add a gradient estimator or a family of distributions |
| --- | --- | --- | --- | --- |
| Pyro | the `init_to_*` strategies (`init_to_feasible`, `_sample`, `_median`, `_mean`, `_uniform`, `_value`, `_generated`) [L2]; no registry of ELBOs: a class per estimator in `pyro/infer/` [L23] | subclass `AutoGuide` (implement `forward`), or write a function with the model's site names, or wrap one with `AutoCallable`, or combine with `AutoGuideList`; the messenger-based guides (`AutoMessenger`, `get_posterior`) let a user override one site [L2] | subclass `ELBO` (implement `loss`, `loss_and_grads`); a new estimator is a file in `pyro/infer/` [L1, L23] | a distribution declares `has_rsample` and `rsample`; non-reparameterised sites go through `TraceGraph_ELBO` baselines (`baseline` dictionary on `pyro.sample` in the guide) [L15] |
| NumPyro | `init_to_*` strategies as in Pyro (each autoguide class's `init_loc_fn` default is `init_to_uniform`, `AutoDelta` `init_to_median`) [L4] | subclass `AutoGuide` or `AutoContinuous` (`_get_posterior`), or write a function; `AutoGuideList` [L4, I] | subclass `ELBO` (`loss`, `loss_with_mutable_state`) [L3, I] | a distribution class with a reparameterised `sample`; `numpyro.contrib.einstein.stein_kernels` for SteinVI [L20, L23] |
| TFP | the `ASVI_DEFAULT_PRIOR_SUBSTITUTION_RULES` and `ASVI_DEFAULT_SURROGATE_RULES` tables: lists of `(condition, function)` pairs, "all applicable" for substitutions and "first applicable" for surrogates; a user adds a rule per distribution class [L6, L23] | write any `tfd.Distribution` with trainable variables, or add an ASVI surrogate rule; `build_*` functions return the instance and an `init_fn`, `apply_fn` pair in the stateless form [L5, L6] | pass `discrepancy_fn` (any of the Csiszar functions, or your own convex function in log space) to `monte_carlo_variational_loss`; the `GradientEstimators` enum selects the gradient [L5] | any `tfb.Bijector` becomes a flow through `TransformedDistribution`; implicit gradients are inside the distribution classes [M] |
| AdvancedVI | an interface, not a table: the algorithms listed in the documentation are the menu [L7] | any struct with `rand`, `logpdf`, `entropy`, made a `Functors` functor [L9, L10] | subtype `AbstractVariationalAlgorithm`; implement `init`, `step`, `output` (and `estimate_objective`) [L8]; objectives in `src/algorithms/` and entropy estimators in `entropy.jl` [L23] | the entropy estimator is a field of the algorithm; the gradient estimator is the algorithm itself [L10] |
| Stan | none for VI: two families in C++ (`normal_meanfield`, `normal_fullrank`) | add a C++ class derived from `base_family` [L23, M] | no | no |
| PyMC | the `_select` dictionary of `fit` (`advi`, `fullrank_advi`, `svgd`, `asvgd`) and the update-rule functions (`adam`, ...) [L13] | subclass `Approximation` and `Group` in `opvi.py` [L13] | subclass `Inference` with an `ObjectiveFunction` and an `Operator` (`KL`, `KSD`) [L13] | the operators are the extension point of the OPVI design (operator variational inference, Ranganath et al. 2016 [M]) |
| GPyTorch | none | subclass `_VariationalStrategy` or `_VariationalDistribution` [M] | subclass the `MarginalLogLikelihood` base [M] | not applicable |

What omai does today: `ElboEstimator`, `AutoGuide`, `GradientTransformation` and `Algorithm` are interfaces, and `sviExtraKinds` is a small table of methods. There is no option table for ELBOs, guides, gradient estimators or initialisations
(compare `smoothSolvers`, `schedules`, `annealingLadders`, which are `OptionTable`s in omai [O]). The init strategy is `InitStrategy` in `guides.ts` [O].

### 5.3 Testing and verification structure for VI in each project

| project | what the tests contain for VI | source |
| --- | --- | --- |
| Pyro | `tests/infer/test_inference.py`: classes of conjugate problems (`NormalNormalTests`, `PoissonGammaTests`, `BernoulliBetaTests`) each with `test_elbo_reparameterized`, `test_elbo_nonreparameterized`, `test_elbo_analytic_kl`, `test_elbo_tail_adaptive`, `test_renyi_*`, `test_rws_*`, `test_mmd_*` and vectorised versions: fit by SVI and compare to the exact posterior. `test_gradient.py`: `test_particle_gradient`, `test_subsample_gradient`, `test_plate` across ELBO classes, reparameterised or not (gradients of the estimator against the exact gradient). Further files: `test_compute_downstream_costs.py` (the dependency graph of `TraceGraph_ELBO`), `test_enum.py`, `test_tmc.py`, `test_csis.py`, `test_svgd.py`, `test_jit.py`, `test_multi_sample_elbos.py`, `test_valid_models.py` | [L23] |
| NumPyro | `test/infer/test_svi.py`: `test_renyi_*`, `test_beta_bernoulli` over ELBO and optimiser, `test_elbo_by_site`, `test_tracegraph_normal_normal`, `test_tracegraph_beta_bernoulli`, `test_tracegraph_gamma_exponential`, `test_tracegraph_gaussian_chain` (varying difficulty), `test_svi_discrete_latent`, `test_mutable_state`, `test_stable_run`, `test_multi_sample_guide`, `test_forward_mode_differentiation`; `test_gradient.py` with `test_gradient` and four `test_analytic_kl_*` (the analytic KL against the sampled one); `test_autoguide.py`; `test_calibration.py` | [L23] |
| TFP | `csiszar_divergence_test.py`, `optimization_test.py`, `mutual_information_test.py` in `python/vi/`; `automatic_structured_vi_test.py` and `surrogate_posteriors_test.py` in `experimental/vi/` | [L23] |
| AdvancedVI.jl | `test/algorithms/` has one file per algorithm (`klminrepgraddescent.jl`, `klminscoregraddescent.jl`, `klminnaturalgraddescent.jl`, `klminwassfwdbwd.jl`, `fisherminbatchmatch.jl`, ...) with shared test models `normal.jl` and `subsamplednormals.jl` in `test/models/`; `test/general/` has `ad.jl`, `averaging.jl`, `clip_scale.jl`, `gauss_expected_grad_hess.jl`, `optimize.jl`, `proximal_location_scale_entropy.jl`, `rules.jl`, `subsampledobj.jl`; `test/families/` | [L23] |
| Stan | `src/test/unit/variational/`: ADVI on univariate and multivariate models, with and without constraints (`advi_univar_*`, `advi_multivar_*`), `eta_adapt_*` (small, big, fail, mock models), `gradient_warn_test.cpp`, `stochastic_gradient_ascent_test.cpp`, hierarchical logistic models, and `families/` | [L23] |
| GPyTorch | `test/variational/`: one file per strategy (`test_variational_strategy.py`, `test_unwhitened_variational_strategy.py`, `test_natural_variational_distribution.py`, `test_nearest_neighbor_variational_strategy.py`, `test_lmc_variational_strategy.py`, ...) | [L23] |

The common pattern is: (1) tiny conjugate or Gaussian problems with a closed-form posterior, run once per estimator and per reparameterisation setting; (2) gradient tests against an exact or finite-difference gradient, including under plate subsampling;
(3) one test per non-trivial estimator that checks the structure it exploits (Pyro's downstream-cost computation); (4) algorithm-specific unit tests (Stan's `eta` adaptation). None of these projects has a coverage report, a digest of numbers or a table of known gaps; EP in omai has.
omai's VI already has (1) and part of (2): `elbo.golden.test.ts` compares ELBOs at fixed draws to NumPyro fixtures [O], `elbo-diagnostics.ts` measures gradient variance [O], and the campaigns run the methods against the benchmark truths. What is missing is the systematic matrix
(every estimator by every reparameterisation by every plate setting) and a table of reference problems with known optima (section 11).

## 6. Typing and tensors

### 6.1 How the libraries type shapes and parameters of variational families

| idea | where | what it does | cost |
| --- | --- | --- | --- |
| sample, batch and event shape | TFP: a distribution has `batch_shape` (independent, not identically distributed draws) and `event_shape` (one possibly dependent draw); a call to `sample` or `log_prob` has the `sample_shape`; draws have shape `[sample_shape, batch_shape, event_shape]`; `log_prob` returns `[sample_shape, batch_shape]`; `Independent(reinterpreted_batch_ndims=k)` moves batch dimensions to the event; the `Reshape` bijector changes only the event shape [L25] | the shape contract is a runtime property of the distribution object and is the same for every method | broadcasting rules are "a source of headaches and bugs" in the notebook's own words; a user must track which dimensions are which |
| plates and dimension allocation | Pyro: `plate(name, size, dim=-k)` declares a batch dimension conditionally independent, `subsample_size` draws indices, `.to_event(n)` declares dimensions dependent; enumeration dimensions are allocated to the left of `max_plate_nesting`; `Trace.format_shapes()` prints the shapes of every site [L26] | the model carries its independence structure as plates, so an ELBO can be vectorised and subsampled without extra user code | negative dimension numbers are global state; enumeration needs `max_plate_nesting` set correctly |
| named input of functions | funsor: "functional tensors for probabilistic programming" (named inputs, lazy), the backend of Pyro's experimental `collapse` and the `funsor` backend of `AutoGaussian` [L2, L30] | dimensions are names, so no position bookkeeping | a second tensor algebra to learn; "large constant overhead" in `AutoGaussian`'s funsor backend [L2] |
| shape and dtype annotations | jaxtyping: `Float[Array, "dim1 dim2"]`; axes sharing a name must agree across arguments and returns; runtime checking by typeguard or beartype; works with JAX, PyTorch, NumPy, MLX, TensorFlow [L27]. PyTree annotations exist (`PyTree[...]`) [M] | named axes are checked at call time; a pytree of parameters can be annotated | runtime check, not static; the page read does not describe PyTree syntax |
| parameter pytrees | optax and AdvancedVI: parameters are a nested structure; `GradientTransformation`s act leaf-wise (`init`, `update`) [I, L9]; AdvancedVI requires families to be `Functors` objects so `Optimisers.destructure` can flatten them [L10] | one optimiser works for any family | the structure is typed by convention only |
| named axes | Penzai `NamedArray`: each axis is in the positional shape or the named shape, never both; `tag` binds names, `untag` makes axes positional so an operation can act on them, `nmap` maps over named axes [L28] | operations over named axes are shape-safe by construction | a different programming style (untag, apply, tag) |
| typed index sets | Dex: arrays are functions over typed index sets; integers cannot index directly, conversion to an ordinal is explicit [L29] | a whole class of out-of-range and mismatched-axis errors is a type error | a research language, not a library |
| constraint-typed parameters | Stan: parameters are declared with types (bounds, `simplex`, `ordered`, `cholesky_factor_corr`), and the ADVI family lives on the unconstrained space; Pyro and NumPyro: `pyro.param(name, init, constraint=...)` [M]; TFP: a transformed variable (`TransformedVariable`) [M] | the support is part of the parameter's declaration, the transform is derived | one more concept in the declaration |

### 6.2 What omai has

[O] `Tensor<D extends DType = DType, S extends Shape = Shape>` carries the dtype in the type and the shape in a field `shape: S`, with `Shape = readonly number[]`, so the shape is a runtime value and `S` is available for a literal tuple type
when one wants it (`packages/engine/src/lib/tensor/tensor.ts`, `shape.ts`). Operations check shapes at run time and throw `OmaiError` with code `shape`. A guide site is a record `GuideSite` with `shape`, `unconstrainedShape`, `support`, `bijector`, `eventDim`, `unconstrainedEventDim`, `plates`, `offset`, `size`, `subsampled`
(`probprog/guides.ts`). Guide parameters are `Readonly<Record<string, TensorLike>>` with names built from the site name (`x_auto_loc`, `x_auto_scale`). The optimiser's tree type is `ParamTree = unknown` (`optim/transform.ts`). Model data is a free type `D`.
`Space` and `defineContract` already give typed knobs and typed tape paths for the methods (`Method<S, C, FooPath>`).

### 6.3 What would carry over, and what it would give and cost

This subsection is analysis, not a sourced claim.

| idea | what a typed version would give in omai | what it would cost |
| --- | --- | --- |
| **A typed guide-parameter spec**: `defineGuideFamily({ loc: param(shape, support), scale: param(shape, positive), chol: param(shape, lowerTriangular) })` returning a family with `Params = { loc: Tensor; scale: Tensor; chol: Tensor }` | the parameter names are checked by `tsc` (no string keys); the unconstraining transform, the initialisation (`init_to_*` as a table), the flat vector layout, serialisation of a fit and the exposition record would come from one declaration, as Stan's declared types and TFP's transformed variables do; the optimiser tree would be typed as `Params` instead of `unknown`; resumable states (`SviState`) get a checkable schema | each guide in `guides*.ts` is rewritten once; the generic `ParamTree` helpers (`treeMap`) need a typed form; with `isolatedDeclarations` every exported return type is written out, so the declarations are longer |
| **A shape-carrying site type**: `Site<'loc', EventRank, Support>` or a `GuideSite` whose event rank is a literal type (0, 1, 2) | the contract of TFP (batch, event) becomes visible to the compiler at rank level; `eventDim` and `unconstrainedEventDim` cannot be confused; a family that needs vector sites (full-rank, low-rank, flow) refuses scalar-event sites at compile time instead of at run time | cheap at rank level; at the level of sizes it is not feasible, because sizes come from `bind` and plate sizes at run time and TypeScript has no arithmetic on literal types beyond tuples |
| **Rank in the tensor type**: `Tensor<'float64', [number, number]>` where the tuple length is the rank and the entries are `number` | catches rank errors in matrix code at compile time (a `matmul` result type, a `diagonal`, a `reshape` with a known rank); the `S` parameter already exists in `Tensor` | every function that returns a tensor states its rank; generic code over any rank needs overloads; `isolatedDeclarations` makes each of these explicit |
| **Named dimensions as labels** (a Penzai or jaxtyping style): `Tensor<'float64', ['draw', 'site']>` as a phantom label tuple | the plate and sample axes of the ELBO (particles, plates, enumeration, `enum:<site>` already used by the compiler per [ep.md](ep.md)) are named, not counted from the right; mismatches of two labelled axes are type errors; `format_shapes`-style output (Pyro) is free | labels are a second system beside `shape: number[]`; they must be kept in sync with runtime shapes (jaxtyping checks at run time for the same reason); not worth it in the tensor core, but worth it as a typed layer in the ELBO and the guides only |
| **Runtime shape check from the spec** | the same declaration as above yields a `check(params)` that throws `OmaiError('shape', ...)` with the parameter's name; matches jaxtyping's check on call | a small runtime cost on every step unless disabled in the hot loop |
| **Typed parameter pytree for the optimiser** | `GradientTransformation<S, P>` with `P` the typed params; chains keep the type; `applyUpdates` is typed | the existing transformations (`scaleByAdam`, ...) are generic over trees by `treeMap`; changing the signature touches `optim/` |

A suggested order if only part is done: the typed guide-parameter spec first (largest gain, local to `probprog/guides*.ts` and `optim`), the rank of `GuideSite.eventDim` second, runtime checks from the spec third, and labelled axes only inside the ELBO layer, never in the tensor core.

## 7. The literature, by dimension

For each dimension: the key papers, what each gives, and what omai has [O].

### 7.1 Foundations and reviews

| paper | gives |
| --- | --- |
| [Blei, Kucukelbir, McAuliffe 2016, a review for statisticians](https://arxiv.org/abs/1601.00670) | the standard introduction: ELBO, mean field, CAVI, conjugate-exponential families, SVI |
| [Zhang, Butepage, Kjellstrom, Mandt 2017, Advances in VI](https://arxiv.org/abs/1711.05597) | a survey of scalable, accurate, amortised and generalised VI |
| [Wingate and Weber 2013](https://arxiv.org/abs/1301.1299), [Paisley, Blei, Jordan 2012](https://arxiv.org/abs/1206.6430), [Ranganath, Gerrish, Blei 2013](https://arxiv.org/abs/1401.0118) | automated and black-box VI: the score-function gradient with control variates and Rao-Blackwellisation |
| [Kingma and Welling 2013](https://arxiv.org/abs/1312.6114), [Rezende, Mohamed, Wierstra 2014](https://arxiv.org/abs/1401.4082) | the reparameterisation gradient and amortised inference (the VAE) |
| [Hoffman, Blei, Wang, Paisley 2012/2013, SVI](https://arxiv.org/abs/1206.7051) | natural-gradient SVI for conjugate-exponential models with local and global variables, Robbins-Monro rates, minibatches |
| [Kucukelbir et al. 2015, Automatic Differentiation VI in Stan](https://arxiv.org/abs/1506.03431) ([ADVI journal version, arXiv 1603.00788](https://arxiv.org/pdf/1603.00788)) | transform to unconstrained space, Gaussian guides, the adaptive step-size sequence |
| [Mohamed, Rosca, Figurnov, Mnih 2019, Monte Carlo gradient estimation in ML](https://arxiv.org/abs/1906.10652) | pathwise, score-function and measure-valued estimators in one framework |
| Winn and Bishop 2005, [Variational Message Passing](https://www.jmlr.org/papers/v6/winn05a.html) | VMP on conjugate-exponential graphs |
| Wainwright and Jordan 2008, Graphical models, exponential families and variational inference [M] | the variational view of inference on graphical models |
| Bishop 2006, Pattern Recognition and Machine Learning, chapter 10 [M] | CAVI derivations and the reverse-KL mean-field results used as test oracles |

omai: the SVI driver, estimators, `conjugateNaturalGradientAlgorithm` (Hoffman), `scaleByAdvi` (Kucukelbir), VMP (`vmpSpecMethod`, Winn and Bishop) [O].

### 7.2 Objectives

| objective | papers | omai |
| --- | --- | --- |
| ELBO (reverse KL) | Blei et al. 2016 (above) | have |
| importance-weighted bound | [Burda, Grosse, Salakhutdinov 2015, IWAE](https://arxiv.org/abs/1509.00519) | have (`importanceWeightedElbo`, `dregElbo`) |
| Renyi alpha | [Li and Turner 2016](https://arxiv.org/abs/1602.02311) | have (`renyiElbo`, `renyiSviMethod`) |
| chi-divergence upper bound (CUBO) | [Dieng et al. 2016](https://arxiv.org/abs/1611.00328) | missing |
| alpha-divergence minimisation | [Hernandez-Lobato et al. 2015, black-box alpha-divergence](https://arxiv.org/abs/1511.03243) (links VI and EP) | missing |
| general f-divergences | [Wan, Li, Hovakimyan 2020](https://arxiv.org/abs/2009.13093); TFP's Csiszar functions [L5] | missing |
| tail-adaptive f-divergence | [Wang, Liu, Liu 2018](https://arxiv.org/abs/1810.11943); Pyro `TraceTailAdaptive_ELBO` [L1] | missing |
| forward KL, wake-sleep, reweighted wake-sleep | Hinton et al. 1995, The wake-sleep algorithm [M]; Bornschein and Bengio 2014, Reweighted wake-sleep [M]; [Le et al. 2018, revisiting RWS](https://arxiv.org/abs/1805.10469); Pyro `ReweightedWakeSleep` [L1] | missing |
| compiled inference (CSIS) | [Le, Baydin, Wood 2016](https://arxiv.org/abs/1610.09900); Pyro `CSIS` [L23] | missing |
| SMC-based bounds | [Maddison et al. 2017, FIVO](https://arxiv.org/abs/1705.09279); [Le et al. 2017, AESMC](https://arxiv.org/abs/1705.10306); [Naesseth et al. 2017, variational SMC](https://arxiv.org/abs/1705.11140); [Heng et al. 2017, controlled SMC (twisting)](https://arxiv.org/abs/1708.08396) | missing (the library has particle filters and SMC, not as objectives) |
| Stein discrepancy and SVGD | [Liu and Wang 2016](https://arxiv.org/abs/1608.04471); [Liu, Lee, Jordan 2016, kernelized Stein discrepancy](https://arxiv.org/abs/1602.03253); Pyro `SVGD`, NumPyro `SteinVI`, PyMC `SVGD`, BlackJAX `svgd` [L1, L20, L12, I] | partial (`svgdDirection` only) |
| Wasserstein gradient flows | [Lambert et al. 2022](https://arxiv.org/abs/2205.15902); AdvancedVI `KLMinWassFwdBwd` [L7] | missing |
| score-based and Fisher batch-and-match | AdvancedVI `FisherMinBatchMatch` [L7]; Cai et al. 2024, Batch and match [M] | missing |
| operator VI | Ranganath et al. 2016 [M]; PyMC's `Operator` design [L13] | missing |
| MCMC-assisted bounds (annealing) | [Salimans, Kingma, Welling 2014](https://arxiv.org/abs/1410.6460); [Geffner and Domke 2021, uncorrected Hamiltonian annealing (DAIS)](https://arxiv.org/abs/2107.04150); NumPyro `AutoDAIS` family [L4] | missing (AIS evidence exists) |

### 7.3 Gradient estimators

| estimator | papers | omai |
| --- | --- | --- |
| pathwise (reparameterisation) | Kingma and Welling 2013; Rezende et al. 2014 | have |
| implicit reparameterisation (gamma, beta, Dirichlet, others) | [Figurnov, Mohamed, Mnih 2018](https://arxiv.org/abs/1805.08498) | have in the distributions (gamma, beta, chi-square, Dirichlet [O]); guides that choose those families exist through `autoNormal` with supports, others not |
| score function with baselines | [Mnih and Gregor 2014, NVIL](https://arxiv.org/abs/1402.0030); [Ranganath et al. 2013](https://arxiv.org/abs/1401.0118); Pyro's baseline options (decaying average, neural, explicit) [L15] | have (`traceGraphElbo`, `scoreFunctionGradient`: none, mean, leave-one-out) |
| Rao-Blackwellisation by the dependency graph | Paisley et al. 2012; Pyro `TraceGraph_ELBO` [L15] | have |
| multi-sample baselines (VIMCO) | [Mnih and Rezende 2016](https://arxiv.org/abs/1602.06725); TFP `GradientEstimators.VIMCO` [L23] | missing |
| local reparameterisation | [Kingma, Salimans, Welling 2015](https://arxiv.org/abs/1506.02557) | missing |
| flipout | [Wen et al. 2018](https://arxiv.org/abs/1803.04386) | missing |
| REBAR, RELAX | [Tucker et al. 2017](https://arxiv.org/abs/1703.07370); [Grathwohl et al. 2017](https://arxiv.org/abs/1711.00123) | missing |
| Gumbel-softmax, Concrete, straight-through | [Jang, Gu, Poole 2016](https://arxiv.org/abs/1611.01144); [Maddison, Mnih, Teh 2016](https://arxiv.org/abs/1611.00712); Bengio, Leonard, Courville 2013 [M] | functions only (`gumbelSoftmaxGradient`, `straightThroughGradient`); not wired into the ELBOs |
| sticking the landing | [Roeder, Wu, Duvenaud 2017](https://arxiv.org/abs/1703.09194); AdvancedVI `StickingTheLandingEntropy` [L10] | have (`stlElbo`) |
| doubly reparameterised gradient | [Tucker et al. 2018, DReG](https://arxiv.org/abs/1810.04152); TFP `DOUBLY_REPARAMETERIZED` [L23] | have (`dregElbo`) |
| enumeration of discrete latents | [Obermeyer et al. 2019, tensor variable elimination for plated factor graphs](https://arxiv.org/abs/1902.03210); [Aitchison 2018, tensor Monte Carlo](https://arxiv.org/abs/1806.08593); Pyro `TraceEnum_ELBO`, `TraceTMC_ELBO` [L1] | have (`traceEnumElbo`, finite support) |
| minibatch plate subsampling and its variance | Hoffman et al. 2013; Pyro and NumPyro `plate(subsample_size=...)` with a log-density scale; AdvancedVI subsampling objective [L26, L10] | have (plates with scale); no control variate for the subsampling noise [O] |
| gradient estimator bounds and convergence | [Domke, Garrigos, Gower 2023, provable convergence for BBVI](https://arxiv.org/abs/2306.03638) | not applicable |

### 7.4 Guide families

| family | papers and implementations | omai |
| --- | --- | --- |
| mean field | Blei et al. 2016; every library | have |
| full rank | Kucukelbir et al. 2015 | have |
| low rank plus diagonal | Ong, Nott, Smith 2018, Gaussian variational approximation with a factor covariance structure [M]; Pyro and NumPyro `AutoLowRankMultivariateNormal` [L2, L4] | have |
| structured and hierarchical | Saul and Jordan 1996 [M]; [Hoffman and Blei 2014, structured SVI](https://arxiv.org/abs/1404.4114); [Ambrogioni et al. 2020, ASVI](https://arxiv.org/abs/2002.00643); Pyro `AutoStructured`, `AutoGaussian`, `AutoHierarchicalNormalMessenger` [L2]; TFP `build_asvi_surrogate_posterior` [L6] | have (`autoStructured`) |
| hierarchical variational models | [Ranganath, Tran, Blei 2015](https://arxiv.org/abs/1511.02386) | missing |
| semi-implicit and doubly semi-implicit | [Yin and Zhou 2018](https://arxiv.org/abs/1805.11183); [Molchanov et al. 2018](https://arxiv.org/abs/1810.02789) | missing |
| mixtures and boosting | [Miller, Foti, Adams 2016, variational boosting](https://arxiv.org/abs/1611.06585); [Locatello et al. 2018, boosting black-box VI](https://arxiv.org/abs/1806.02185) | partial (`autoMixtureNormal` with an enumerated component, not boosted) |
| normalising flows | [Rezende and Mohamed 2015](https://arxiv.org/abs/1505.05770); [Kingma et al. 2016, IAF](https://arxiv.org/abs/1606.04934); [Papamakarios et al. 2017, MAF](https://arxiv.org/abs/1705.07057); [Dinh et al. 2016, RealNVP](https://arxiv.org/abs/1605.08803); [Durkan et al. 2019, neural spline flows](https://arxiv.org/abs/1906.04032); [De Cao et al. 2019, BNAF](https://arxiv.org/abs/1904.04676); [Papamakarios et al. 2019, review](https://arxiv.org/abs/1912.02762) | partial (planar, radial, RealNVP coupling, IAF; the bijector library also has splines [O] but `autoFlowNormal` offers three kinds); no BNAF, no MAF guide |
| amortised (VAE style, set encoders) | Kingma and Welling 2013; [Cremer, Li, Duvenaud 2018, inference suboptimality](https://arxiv.org/abs/1801.03558); [Margossian and Blei 2023, amortised VI: when and why](https://arxiv.org/abs/2307.11018); Deep Sets (Zaheer et al. 2017) [M] | have (`amortisedGuide`); no set encoders; the amortisation gap is on the plan (C4 in algorithms.md) |
| implicit and adversarial | [Mescheder, Nowozin, Geiger 2017, adversarial variational Bayes](https://arxiv.org/abs/1701.04722); Huszar 2017 [M] | missing |
| inducing-point and SVGP families | [Hensman, Fusi, Lawrence 2013](https://arxiv.org/abs/1309.6835); [Hensman, Matthews, Ghahramani 2015](https://arxiv.org/abs/1411.2005); [Salimbeni and Deisenroth 2017, deep GPs](https://arxiv.org/abs/1705.08933); Titsias 2009 [M]; GPyTorch strategies [L14] | missing (VFE batch sparse GP only) |
| particle (SVGD) | Liu and Wang 2016 | partial |
| annealed and MCMC-in-the-guide | Salimans et al. 2014; Geffner and Domke 2021 | missing |
| auxiliary-variable guides | Ranganath et al. 2015; Yin and Zhou 2018; [Johnson et al. 2016, structured VAEs](https://arxiv.org/abs/1603.06277) (graphical model prior with neural network likelihood, message passing for the conjugate part) | missing |

### 7.5 Optimisation

| topic | papers and implementations | omai |
| --- | --- | --- |
| Adam and schedules | Kingma and Ba 2014 [M]; optax [I] | have (`scaleByAdam`, `schedules`) |
| ADVI step-size sequence and `eta` adaptation | Kucukelbir et al. 2015; Stan `adapt` [L11] | step sequence have (`scaleByAdvi`, `adviDecay`); `eta` search missing |
| Robbins-Monro rates | Robbins and Monro 1951 [M]; Hoffman et al. 2013 (forgetting rate and delay); scikit-learn `learning_decay` and `learning_offset` [L19] | have in `conjugateNaturalGradientAlgorithm` and `ldaAlgorithm` |
| natural gradient and the Fisher | Amari 1998 [M]; Hoffman et al. 2013; [Khan and Lin 2017, conjugate-computation VI](https://arxiv.org/abs/1703.04265); [Lin, Khan, Schmidt 2019](https://arxiv.org/abs/1906.02914); [Khan and Rue 2021, the Bayesian learning rule](https://arxiv.org/abs/2107.04562); AdvancedVI `KLMinNaturalGradDescent`, `KLMinSqrtNaturalGradDescent` [L7]; GPyTorch `NGD` [L14] | partial (Gaussian guides and conjugate models only) |
| K-FAC and Kronecker structure | [Martens and Grosse 2015](https://arxiv.org/abs/1503.05671); [Zhang et al. 2017, noisy natural gradient as VI](https://arxiv.org/abs/1712.02390) | K-FAC exists as an optimiser; no VI wiring |
| mirror descent, proximal steps | Khan and Rue 2021 (the rule is natural-gradient mirror descent); AdvancedVI `KLMinRepGradProxDescent`, `KLMinWassFwdBwd` [L7] | missing (`optim/online.ts` has mirror descent, not wired) |
| weight perturbation in Adam, online Newton | [Khan et al. 2018, Vadam](https://arxiv.org/abs/1806.04854); [Osawa et al. 2019, VOGN](https://arxiv.org/abs/1906.02506) | missing |
| deterministic objective | [Giordano, Ingram, Broderick 2023, DADVI](https://arxiv.org/abs/2304.05527); PyMC `fit_dadvi` [L21] | missing (the ingredients exist) |
| step-size and robust stopping rules | [Dhaka et al. 2020, robust accurate stochastic optimisation for VI](https://arxiv.org/abs/2009.00666) | partial (smoothed ELBO tolerance) |
| variance reduction | control variates, Rao-Blackwell, STL, DReG (section 7.3); quasi-Monte Carlo for the reparameterisation draws [M] | partial |
| theory of convergence | Domke et al. 2023 | not applicable |

### 7.6 Coordinate and message-passing VI

| topic | papers | omai |
| --- | --- | --- |
| CAVI, conjugate-exponential models | Blei et al. 2016; [Hensman, Rattray, Lawrence 2012, fast VI in the conjugate exponential family](https://arxiv.org/abs/1206.5162) | have, hand-written (mixture, LDA, discrete mean field) and general (`vmpSpecMethod`) |
| variational message passing | [Winn and Bishop 2005](https://www.jmlr.org/papers/v6/winn05a.html); Infer.NET [L16] | have |
| non-conjugate VMP, Jaakkola bounds, Gaussian quadrature messages | Knowles and Minka 2011, Non-conjugate VMP [M]; Jaakkola and Jordan 1997 [M] | partial (4 bound rules, 23 numeric rules per [ep-status.md](ep-status.md)) |
| structured mean field | Saul and Jordan 1996 [M]; Hoffman and Blei 2014 | missing as a message-passing setting |
| collapsed and marginalised VI | Teh, Newman, Welling 2006, collapsed VB for LDA [M]; Pyro `collapse` [V] | missing (the compiler has conjugate marginalisation for MCMC, `collapsePlan`) |
| SVI on message passing graphs | Hoffman et al. 2013; [Johnson et al. 2016](https://arxiv.org/abs/1603.06277); [Bui et al. 2018, partitioned VI](https://arxiv.org/abs/1811.11206) (a framework joining VI, EP and federated or continual learning) | partial |
| black-box VMP | [Khan and Lin 2017](https://arxiv.org/abs/1703.04265) (conjugate-computation VI turns non-conjugate updates into conjugate ones) | missing |
| projection views | VMP and EP differ by the divergence used in the projection (omai's `projection` slot has `moment`, `klqp`, `alpha`, `laplace` [O]); Minka 2005, Divergence measures and message passing [M] | have |

### 7.7 Model-specific VI

| model | papers and implementations | omai |
| --- | --- | --- |
| online LDA | Hoffman, Blei, Bach 2010 [M]; scikit-learn `LatentDirichletAllocation` [L19] | have (`ldaAlgorithm`, online) |
| Bayesian Gaussian mixture, Dirichlet-process stick-breaking | Blei and Jordan 2006, VI for Dirichlet process mixtures [M]; scikit-learn `BayesianGaussianMixture` [L18] | have (`variationalMixtureAlgorithm`) |
| sparse and variational GPs | Titsias 2009 [M]; Hensman et al. 2013, 2015; Salimbeni and Deisenroth 2017; BayesNewton [L17]; GPyTorch [L14] | VFE batch; SVGP missing |
| Bayesian neural networks | [Blundell et al. 2015, Bayes by Backprop](https://arxiv.org/abs/1505.05424); Graves 2011 [M]; [Kingma et al. 2015 local reparameterisation](https://arxiv.org/abs/1506.02557); [Wen et al. 2018, flipout](https://arxiv.org/abs/1803.04386); [Louizos and Welling 2016, matrix Gaussian posteriors](https://arxiv.org/abs/1603.04733); [Khan et al. 2018](https://arxiv.org/abs/1806.04854); [Osawa et al. 2019](https://arxiv.org/abs/1906.02506); [Zhang et al. 2017](https://arxiv.org/abs/1712.02390); TFP variational layers `dense_variational*.py`, `conv_variational.py` [L23]; Pyro `contrib.bnn` `HiddenLayer` [L23] | missing (one small benchmark network with a reference run) |
| Laplace for networks | [Daxberger et al. 2021, Laplace redux](https://arxiv.org/abs/2106.14806); [Immer, Korzepa, Bauer 2020, local linearisation](https://arxiv.org/abs/2008.08400) | missing (Laplace exists on programs) |
| state-space and dynamics | [Archer et al. 2015, black-box VI for state space models](https://arxiv.org/abs/1511.07367); structured VAEs (Johnson et al. 2016) | missing (state-space benchmarks run with other engines) |
| point processes | Lloyd et al. 2015, VI for GP-modulated Poisson processes [M] | missing |
| nonparametrics | Blei and Jordan 2006 [M]; Sethuraman 1994 [M]; stick-breaking in `stochastic/random-measures.ts` [O] | partial (mixture only) |

### 7.8 Automatic guide construction and initialisation

| topic | sources | omai |
| --- | --- | --- |
| a guide from a prototype run of the model | Pyro and NumPyro `AutoGuide` [L2, L4] | have (`guideSites`, `AutoGuide`) |
| structure from the model's graph | Ambrogioni et al. 2020 (ASVI); Pyro `AutoGaussian` [L2] | have (`guideStructure`, `autoStructured`) |
| rules table for substituting distributions | TFP `ASVI_DEFAULT_PRIOR_SUBSTITUTION_RULES` [L6] | missing (the constraint-aware initial scale is in `meanFieldSite`) |
| initialisation strategies | Pyro and NumPyro `init_to_feasible`, `_sample`, `_median`, `_mean`, `_uniform`, `_value`, `_generated` [L2, L4] | partial (`InitStrategy`, `laplaceInitialParams`, `initParams`) |
| initial scale | NumPyro default `init_scale` 0.1; Pathfinder or Laplace start [L4] | have |
| Pathfinder as initialiser | [Zhang et al. 2021](https://arxiv.org/abs/2108.03782) | have as a method; not wired as an initialiser of SVI |

### 7.9 Diagnostics and validation

| topic | sources | omai |
| --- | --- | --- |
| ELBO trace and convergence | Kucukelbir et al. 2015; Stan `tol_rel_obj`, `eval_elbo` and the median rule [L11]; scikit-learn `lower_bounds_` [L18]; Dhaka et al. 2020 | have (trace and smoothed tolerance) |
| PSIS k-hat of the guide | [Vehtari et al. 2015, PSIS](https://arxiv.org/abs/1507.02646); [Yao et al. 2018](https://arxiv.org/abs/1802.02538) | partial (Pathfinder only) |
| variational SBC (VSBC) and the symmetry test of marginals | Yao et al. 2018; [Talts et al. 2018, SBC](https://arxiv.org/abs/1804.06788) | partial (`sbcMethod`, a campaign for the normal guide; no VSBC) |
| importance-weighted evaluation of the fitted guide | Yao et al. 2018 (PSIS-corrected expectations) | partial (`importanceSampling` exists; not tied to a fitted guide) |
| gradient noise | `gradientMoments` [O]; Domke 2023 | have (omai-specific) |
| posterior predictive checks | `criticism.ts` and `predictive.ts` [O] | have |
| KL or distance to a reference | `agree`, `klDivergence`, `wassersteinDistance`, `ks2samp` [O] | have |
| calibration of intervals | `atomCalibration` and coverage in the EP suite [O]; SBC | have for EP, partial for VI |
| consistency theory | [Wang and Blei 2017, frequentist consistency of VB](https://arxiv.org/abs/1705.03439) | not applicable |
| covariance correction | [Giordano, Broderick, Jordan 2017, LRVB](https://arxiv.org/abs/1709.02536) | missing |

## 8. What VI is known to get wrong

Each item is a failure a test problem in the suite should exhibit, and a diagnostic or method that detects or repairs it.

| failure | explanation | detection or repair | omai test problem |
| --- | --- | --- | --- |
| under-dispersion of the reverse KL | the objective `KL(q || p)` penalises mass of `q` where `p` is small more than the reverse, so `q` is narrower than `p`; for a Gaussian target with precision matrix `L` the mean-field optimum has variances `1 / L_ii` (standard result, Bishop 2006 section 10.1.2 [M]) | k-hat, LRVB (Giordano et al. 2017), alpha below 1 (Li and Turner), full-rank or structured guides | `svi-normal-normal` results; a correlated Gaussian pair (to add) |
| mode seeking | the same asymmetry on multimodal targets: `q` covers one mode; the Infer.NET documentation says VMP is "zero-forcing" and "can be over-confident" [L16] | mixture guides, forward KL (RWS), SMC bounds | `svi-bimodal` results [O] |
| loss of correlation by mean field | a factorised `q` has no posterior correlation; the covariance error follows | structured, full-rank, low-rank, flows; LRVB | `svi-banana` results [O] |
| funnels and heavy tails | a Gaussian guide in unconstrained space does not fit a hierarchical funnel | non-centred reparameterisation (`reparam` handler), flows, k-hat | `eight-schools-funnel` poc exists [O] |
| discrete latents | no pathwise gradient; the score function has high variance | enumeration, baselines, Rao-Blackwell, relaxations, VIMCO, REBAR, RELAX | `svi-gamma-poisson` results; Bernoulli-beta gradient tests |
| non-conjugate terms in VMP | the expected log factor has no closed form | bounds (Jaakkola), quadrature, Laplace messages | VMP rows of [ep-status.md](ep-status.md) |
| local optima and initialisation | the ELBO is non-convex; the fixed point depends on message initialisation and schedule (Infer.NET doc [L16]) | multiple starts, Laplace or Pathfinder initialisation | `laplaceInitialParams` |
| stochastic-optimisation failure | step size, noisy ELBO, stopping rule; Stan labels ADVI experimental and says convergence is hard to assess [L11] | DADVI, `eta` adaptation, robust stopping (Dhaka et al.) | `sbc-svi-normal-guide` result |
| amortisation gap | an encoder cannot fit every datum's posterior as well as per-datum optimisation | compare to per-datum SVI | plan C4 |
| ELBO is not a posterior-quality score | a higher ELBO of two guides does not guarantee a better marginal | k-hat, VSBC, comparison to a reference | `agree` |

## 9. The capability matrix

Cells: `yes` the feature is in the library's own code; `part` partly or with a caveat in the note; `no` not found in the pages and listings read; `?` not checked. A `[M]` marks a cell from memory.
For Stan, Turing, PyMC and TFP the model-fit column is about what the library does for its users, not what the user can write by hand. The last column is omai as read in section 3: `have`, `partial` or `missing`, with the file.

| # | capability (plain name, meaning) | Pyro | NumPyro | TFP | Stan | Turing/AdvancedVI | PyMC | omai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | pathwise ELBO (reparameterised draws) | yes (`Trace_ELBO`) | yes (`Trace_ELBO`) | yes (`fit_surrogate_posterior`) | yes (ADVI) | yes (`KLMinRepGradDescent`) | yes (`ADVI`) | have (`probprog/elbo.ts`) |
| 2 | analytic KL for mean field | yes (`TraceMeanField_ELBO`) | yes (`TraceMeanField_ELBO`) | no (Monte Carlo discrepancy) [M] | yes (Gaussian entropy) [M] | yes (`ClosedFormEntropy`) | ? | have (`traceMeanFieldElbo`) |
| 3 | score-function gradient with baselines | yes (`TraceGraph_ELBO`: decaying average, neural, explicit) | part (`TraceGraph_ELBO`) | part (`SCORE_FUNCTION`, no per-site baseline) [M] | no | part (`KLMinScoreGradDescent`; baseline options not read) | no [M] | have (`traceGraphElbo`) |
| 4 | Rao-Blackwellisation by the dependency graph | yes | yes | no | no | no [M] | no | have (`elbo-graph.ts`) |
| 5 | enumeration of finite discrete latents | yes (`TraceEnum_ELBO`) | part (`TraceEnum_ELBO`, experimental, not with `AutoContinuous`) | no [M] | no (no discrete parameters) [M] | no [M] | no | have (`elbo-enum.ts`) |
| 6 | tensor Monte Carlo (plated factor graphs) | yes (`TraceTMC_ELBO`) | no | no | no | no | no | missing |
| 7 | importance-weighted bound (IWAE) | part (via `RenyiELBO`) [M] | part (`RenyiELBO`, default alpha 0) [M] | part (`csiszar_vimco`, deprecated) | no | no | no | have (`importanceWeightedElbo`, `dregElbo`) |
| 8 | Renyi alpha bound | yes (`RenyiELBO`) | yes (`RenyiELBO`) | part (f-divergences include `amari_alpha`) | no | no | no | have (`renyiElbo`) |
| 9 | f-divergence objectives (chi, JS, Hellinger, ...) | part (tail-adaptive) | no | yes (the Csiszar functions) | no | no | no | missing (`information/divergences.ts` has the divergences, not as objectives) |
| 10 | forward KL, wake-sleep, RWS | yes (`ReweightedWakeSleep`) | no | part (`kl_forward`) | no | no | no | missing |
| 11 | compiled inference (CSIS) | yes (`CSIS`) | no | no | no | no | no | missing |
| 12 | sticking the landing | no [M] | no [M] | no [M] | no | yes (`StickingTheLandingEntropy`) | no | have (`stlElbo`) |
| 13 | doubly reparameterised gradient | no [M] | no [M] | yes (`DOUBLY_REPARAMETERIZED`) | no | no | no | have (`dregElbo`) |
| 14 | VIMCO multi-sample baseline | no [M] | no [M] | yes (`VIMCO`) | no | no | no | missing |
| 15 | implicit reparameterisation (gamma, beta, Dirichlet) | yes (torch `rsample`) [M] | yes (JAX gamma gradients) [M] | yes [M] | no | no [M] | no [M] | have (`dists/` gamma, beta, chi-square, Dirichlet) |
| 16 | relaxed discrete sites (Gumbel-softmax) and straight-through | yes (relaxed distributions) [M] | part [M] | yes (relaxed distributions) [M] | no | no | no | partial (`sampling/gradient-estimators.ts`, `dists/relaxed.ts`; not in the ELBOs) |
| 17 | REBAR, RELAX | no [M] | no [M] | no [M] | no | no | no | missing |
| 18 | local reparameterisation, flipout layers | part (`contrib.bnn.HiddenLayer`) | no [M] | yes (`tfp.layers` dense and conv variational) | no | no | no | missing |
| 19 | plate subsampling with correct scaling | yes (`plate(subsample_size)`) | yes (`plate(subsample_size)`) | no (user scales) [M] | no | yes (subsampling objective) | yes (`Minibatch`) | have (`primitives.ts` plates) |
| 20 | mean-field Gaussian guide | yes | yes | yes | yes | yes | yes | have |
| 21 | full-rank Gaussian guide | yes | yes | yes | yes | yes | yes | have |
| 22 | low-rank plus diagonal guide | yes | yes | no [M] | no | yes (`LowRankGaussian`) | no | have |
| 23 | structured guide following the model | yes (`AutoStructured`, `AutoGaussian`) | no | yes (ASVI) | no | no | no | have (`autoStructured`) |
| 24 | hierarchical or autoregressive guide | yes (messenger guides) | no | part (ASVI) | no | no | no | partial (`autoStructured` with parents) |
| 25 | mixture guide, boosting | no | part (SteinVI mixture) | no [M] | no | no | no | partial (`autoMixtureNormal`) |
| 26 | normalising-flow guide | yes (`AutoNormalizingFlow`, `AutoIAFNormal`) | yes (`AutoIAFNormal`, `AutoBNAFNormal`) | yes (bijectors, split flow) | no | yes (flows tutorial) | no | have (`autoFlowNormal`, `autoIafNormal`) |
| 27 | Laplace guide | yes | yes | no | yes (method `laplace`) | no | yes (pymc-extras) | have (`autoLaplace`, `laplaceMethod`) |
| 28 | amortised guide (neural encoder) | yes (`pyro.module`) | yes (flax or haiku modules) [M] | yes (Keras) [M] | no | manual | part (`AEVBInferenceError` exists in the source) | have (`amortisedGuide`) |
| 29 | implicit or adversarial guide | no | no | no | no | no | no | missing |
| 30 | particle VI (SVGD) | yes | yes (`SteinVI`) | no | no | no | yes (`SVGD`, `ASVGD`) | partial (`svgdDirection`) |
| 31 | annealed guide (DAIS) | no | yes (three guides) | no | no | no | no | missing |
| 32 | natural-gradient VI | no [M] | no [M] | no [M] | no | yes (`KLMinNaturalGradDescent`, `KLMinSqrtNaturalGradDescent`) | no | partial (`engines/svi-natural.ts`) |
| 33 | proximal and Wasserstein steps | no | no | no | no | yes (`KLMinRepGradProxDescent`, `KLMinWassFwdBwd`) | no | missing |
| 34 | Stan-style step sequence and `eta` search | no | no | no | yes | no | no | partial (`scaleByAdvi`; no `eta` search) |
| 35 | deterministic ADVI (fixed draws, quasi-Newton) | no | no | no | no | no | yes (pymc-extras `fit_dadvi`) | missing (`elboAt` exists) |
| 36 | Pathfinder | no | no | no | yes | no [M] | yes (pymc-extras) | have (`engines/pathfinder.ts`) |
| 37 | INLA or nested Laplace | no | no | no | part (embedded Laplace in 2.39 [V]) | no | yes (pymc-extras `fit_INLA`) | missing |
| 38 | variational message passing on a model graph | no | no | no | no | no | no | have (`vmpSpecMethod`, 92 of 102 atoms) |
| 39 | online or stochastic CAVI for conjugate models | no | no | no | no | no | no | have (`conjugateNaturalGradientAlgorithm`, `ldaAlgorithm`) |
| 40 | variational GP (SVGP, variational strategies) | part (`pyro.contrib.gp`) [M] | no | part | no | no | no | partial (VFE, `gp/sparse.ts`) |
| 41 | Bayesian NN VI beyond local layers | part | part | yes (layers) | no | no | no | missing |
| 42 | `Predictive` from a fitted guide | yes | yes | yes (sample the surrogate) | yes (draws) | yes (`rand`) | yes | have (`predictive.ts`, `sviPosterior`) |
| 43 | k-hat or PSIS diagnostic of a fitted guide | no | no | no | part (Pathfinder only) | no | no | partial (Pathfinder) |
| 44 | variational SBC, importance-weighted guide check | no | part (`test_calibration.py`, MCMC-oriented [M]) | no | no (SBC separate) | no | no | missing |
| 45 | gradient-variance report | no | no | no | `gradient_warn_test` only | no | no | have (`gradientMoments`) |

Column sources: Pyro [L1, L2, L23]; NumPyro [L3, L4, L20, I, L23]; TFP [L5, L6, L23]; Stan [L11, L23, V]; Turing and AdvancedVI [L7 to L10, L23, L32]; PyMC [L12, L13, L21, V]; omai [O].

## 10. What a complete VI and SVI toolkit means

The minimal coherent set, from core to rare. "Core" means that every library in the matrix has it or a user cannot do VI without it; omai's state is in brackets.

**Level 1: the core (omai has it).**
1. A model with sites and plates, a log density on unconstrained space, supports and bijectors. [have]
2. A guide: a family with parameters, sampling, a log density and an initialiser, with automatic construction for mean field and full rank. [have]
3. The pathwise ELBO with several particles, an analytic-KL variant for mean field, and a driver with an optimiser, a step budget and a convergence test. [have]
4. Plate subsampling with correct scaling. [have]
5. A fitted guide gives a posterior object, predictive draws and a median. [have]

**Level 2: standard in the large libraries.**
6. Score-function gradients with baselines, graph-based Rao-Blackwellisation, enumeration of finite discrete latents. [have]
7. Structured, low-rank, Laplace and flow guides; Laplace and Pathfinder as methods and initialisers. [have]
8. Renyi and importance-weighted bounds, STL and DReG. [have]
9. Natural-gradient SVI for conjugate models (Hoffman et al.) and online LDA. [have]
10. Mean-field VMP on a model graph. [have]
11. A diagnostic of the fitted guide: ELBO trace, PSIS k-hat, importance-weighted evaluation. [partial: only for Pathfinder]
12. A registry or table of ELBOs, guides, gradient estimators and initialisations, with one place to add each. [missing]
13. A suite of small problems with known optima, one per estimator and guide, run under every setting (section 11). [partial: campaigns and a few results, no matrix]

**Level 3: found in a subset of the libraries, or in specialised ones.**
14. Natural-gradient steps for any exponential-family guide, mirror-descent and proximal updates (AdvancedVI, GPyTorch `NGD`, Bayesian learning rule). [partial]
15. Deterministic ADVI with a quasi-Newton solver and linear-response covariances (DADVI, LRVB). [missing]
16. Forward-KL objectives and wake-sleep, f-divergences and tail-adaptive weights, CUBO. [missing]
17. VIMCO-style baselines and relaxed discrete sites inside the ELBOs. [missing]
18. Variational Gaussian processes: whitened SVGP with minibatches, natural-parameter variational distributions. [missing]
19. Variational layers for neural networks (Bayes by Backprop, local reparameterisation, flipout) and Laplace for networks. [missing]
20. SVGD as a method on programs, with kernels from a table. [partial]
21. Structured VMP and collapsed VI; SVI over a compiled factor graph with local message passing and global natural-gradient steps. [missing]
22. INLA and nested Laplace for latent Gaussian models. [missing]

**Level 4: rare.**
23. Hierarchical, semi-implicit, boosted and adversarial guides; DAIS guides. [missing]
24. SMC-based objectives (FIVO, AESMC, twisted bounds), score-based and Wasserstein VI. [missing]
25. State-space, point-process and nonparametric VI as models with dedicated guides. [missing]
26. Variational SBC and a gradient-estimator test matrix as part of the library. [missing]

A suggested programme, in this order, each step small and verified like an EP atom:

1. Level 2 items 11, 12 and 13: the table, the diagnostics and the suite. They change how everything after is added.
2. Level 3 items 15, 16 and 17: the objectives and estimators missing from the ELBO family, as rows of the table.
3. Level 3 items 14 and 21: natural-gradient and message-passing VI joined, since both pieces exist.
4. Level 3 items 18 and 19: the two model families (GPs, networks) where users meet VI most often.
5. Level 4, as requested.

## 11. Building VI up the way EP was built

[ep.md](ep.md) gives EP six parts. The matching parts for VI, and what exists for each:

| EP part | VI counterpart | state |
| --- | --- | --- |
| spec and `bind` | the same model spec (`defineModel`, `bind`) | exists; shared |
| compiler (`toFactorGraph`, refusals as data) | a guide planner: `guideSites`, `guideStructure`, a verdict saying which guides and estimators apply to the model (a discrete latent with unbounded support, a site with no reparameterisation, a subsampled plate) with a reason and a hint | partial (`check` in the methods; the guide builders throw `OmaiError('value', ...)`) |
| engine and rules (`defineOperator`, registry) | the estimator and guide tables: `defineEstimator`, `defineGuide` with a name, the paths on the tape, `check`, TSDoc and an `@example`; a table of gradient estimators and initialisers | missing; today estimators are exported functions |
| methods (`defineInferenceMethod`, `Space`, tape) | the `svi*Method` family | exists |
| suite (atoms with references, tolerance rungs, coverage, digest) | **VI atoms**: small problems with a reference independent of the method under test, run under every estimator and guide that applies, with a tolerance rung and a coverage report; a digest of the numbers | missing |
| gaps as data (`ep-gaps.ts`) | `vi-gaps.ts`: the missing rows of section 9 with kind, status and plan, plus markers from the real refusal texts | missing |

Reference problems with a closed-form or quadrature answer (the independent references), the VI atoms:

| problem | the exact answer | what it checks |
| --- | --- | --- |
| normal-normal, beta-Bernoulli, gamma-Poisson | the conjugate posterior and the log evidence; the ELBO at the exact posterior equals the log evidence | every guide that can represent the posterior; every ELBO estimator's bias; this exists in omai's tests |
| correlated bivariate Gaussian | mean-field optimum has the posterior mean and precision `L_ii` on the diagonal (Bishop 2006 [M]); full-rank recovers the exact posterior | under-dispersion, the structured guide's coverage, LRVB repair |
| Gaussian target, Gaussian guide | the ELBO and its gradient in closed form | unbiasedness of every estimator (as Pyro's `test_gradient.py` does [L23]) and its variance ordering |
| beta-Bernoulli with a non-reparameterised guide | exact gradient by enumeration | baselines, graph Rao-Blackwellisation, VIMCO, REBAR |
| bimodal Gaussian mixture target | grid posterior (`gridPosterior`) | mode seeking, mixture guide, forward KL |
| banana and funnel | exact marginals (`geometry.ts`) | mean-field and Gaussian failures, flows, k-hat |
| conjugate-exponential models (Bayesian linear regression with normal-gamma, mixtures, LDA) | CAVI fixed point; scikit-learn `BayesianGaussianMixture` and `LatentDirichletAllocation` [I] | VMP and online CAVI; ELBO non-decreasing at each update |
| minibatch problems | the full-data ELBO | the expected minibatch ELBO equals the full one for every plate setting; the variance with batch size |
| probit regression | grid for small dimension; EP, Laplace and NUTS references | Laplace, Pathfinder and VI against EP and NUTS |
| eight schools | NUTS reference, non-centred form | hierarchical guides, the funnel |
| GP regression with inducing points | the exact GP (`gp/`) and GPyTorch [I] | VFE, SVGP bound `<=` exact evidence, tightness as inducing points grow |
| small Bayesian network | HMC reference on a tiny net | Bayes by Backprop, mean-field overconfidence |

Third-party oracles installed in the oracle venv and so usable for fixtures now: NumPyro ELBOs and autoguides, BlackJAX `vi` (mean-field, full-rank, Pathfinder, SVGD), scikit-learn, GPyTorch [I]. Pyro (for `TraceGraph_ELBO`, `TraceEnum_ELBO`, RWS), PyMC (DADVI), TFP (Csiszar divergences, ASVI) and AdvancedVI are not installed;
a case that needs one needs a dependency added, which is a decision for the owner.

## 12. Source list

Reads of 2026-11-13 unless stated. Pages summarised by the fetch tool are cited for the facts the summary stated; where the summary said a page did not cover something, the fact is marked [M] or "no" in the matrix.

| key | source | used for |
| --- | --- | --- |
| L1 | https://docs.pyro.ai/en/stable/inference_algos.html (first 100,000 of 109,302 characters read) | Pyro SVI, ELBO classes, RWS, Predictive |
| L2 | https://docs.pyro.ai/en/stable/infer.autoguide.html | Pyro autoguides, init strategies |
| L3 | https://num.pyro.ai/en/stable/svi.html | NumPyro SVI and ELBOs |
| L4 | https://num.pyro.ai/en/stable/autoguide.html | NumPyro autoguides |
| L5 | https://www.tensorflow.org/probability/api_docs/python/tfp/vi | TFP `tfp.vi` listing (v0.25.0) |
| L6 | https://www.tensorflow.org/probability/api_docs/python/tfp/experimental/vi/build_asvi_surrogate_posterior | ASVI |
| L7 | https://turinglang.org/AdvancedVI.jl/stable/ | AdvancedVI algorithms |
| L8 | https://turinglang.org/AdvancedVI.jl/stable/general/ | AdvancedVI interface |
| L9 | https://turinglang.org/AdvancedVI.jl/stable/families/ | AdvancedVI families |
| L10 | https://turinglang.org/AdvancedVI.jl/stable/klminrepgraddescent/ | `KLMinRepGradDescent` arguments, entropy estimators |
| L11 | https://mc-stan.org/docs/cmdstan-guide/variational_config.html | Stan ADVI options and status |
| L12 | https://www.pymc.io/projects/docs/en/stable/api/vi.html | PyMC variational API |
| L13 | https://github.com/pymc-devs/pymc/tree/main/pymc/variational (`approximations.py`, `inference.py`, `opvi.py`, via the GitHub API) | PyMC classes and `fit` methods |
| L14 | https://docs.gpytorch.ai/en/stable/variational.html | GPyTorch variational classes |
| L15 | https://pyro.ai/examples/svi_part_iii.html | Pyro baselines and `TraceGraph_ELBO` |
| L16 | https://dotnet.github.io/infer/userguide/Variational%20Message%20Passing.html | Infer.NET VMP properties |
| L17 | https://github.com/AaltoML/BayesNewton | BayesNewton |
| L18 | https://scikit-learn.org/stable/modules/generated/sklearn.mixture.BayesianGaussianMixture.html | scikit-learn 1.9.1 |
| L19 | https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.LatentDirichletAllocation.html | scikit-learn 1.9.1 |
| L20 | web search, "NumPyro contrib einstein SteinVI SVGD" (num.pyro.ai contrib page, a Pyro forum thread) | SteinVI, SVGD, kernels |
| L21 | web search and pages: https://martiningram.github.io/deterministic-advi-in-pymc, https://github.com/pymc-devs/pymc-extras/pull/579 | `fit_dadvi` |
| L22 | https://beanmachine.org/docs/variational_inference (web search results) | Bean Machine VI |
| L23 | GitHub API directory listings and files (`gh api`): pyro-ppl/pyro (`pyro/infer`, `pyro/infer/autoguide`, `pyro/contrib/bnn`, `tests/infer`), pyro-ppl/numpyro (`numpyro/infer`, `numpyro/contrib/einstein`, `test/infer`), tensorflow/probability (`python/vi`, `python/experimental/vi`, `python/layers`), TuringLang/AdvancedVI.jl (`src`, `src/algorithms`, `test`), stan-dev/stan (`src/stan/variational`, `src/test/unit/variational`, `src/stan/services/pathfinder`), cornellius-gp/gpytorch (`test/variational`) | structure, tests, names |
| L24 | `gh api repos/<owner>/<repo>/releases/latest` for Pyro, NumPyro, PyMC, pymc-extras, Turing.jl, CmdStan, GPyTorch, AdvancedVI.jl | versions and dates |
| L25 | https://www.tensorflow.org/probability/examples/Understanding_TensorFlow_Distributions_Shapes | sample, batch, event shapes |
| L26 | https://pyro.ai/examples/tensor_shapes.html | plates, dims, `format_shapes` |
| L27 | https://docs.kidger.site/jaxtyping/ | jaxtyping |
| L28 | web search, Penzai named axes notebook and API pages (penzai.readthedocs.io) | `tag`, `untag`, `nmap` |
| L29 | web search, Dex papers (https://arxiv.org/abs/2104.05372, "Dex: Array Programming with Typed Indices") | typed index sets |
| L30 | `gh api repos/pyro-ppl/funsor` description ("Functional tensors for probabilistic programming") | funsor |
| L32 | web search, Turing.jl `vi` and AdvancedVI (a Turing.jl pull request, Julia packages pages) | Turing's `vi` wrapper |
| I | `.venv/lib/python3.13/site-packages`: `numpyro/infer/autoguide.py`, `numpyro/infer/elbo.py`, `blackjax/vi/`, `optax` | class lists in the installed versions |
| V | [verification.md](verification.md) and [survey.md](survey.md) of 2026-11-10 | versions of TFP, Bean Machine, Infer.NET, CmdStan, PyMC |

arXiv abstract pages opened on 2026-11-13 (title and authors matched): 1206.7051, 1401.0118, 1509.00519, 1602.02311, 1611.00328, 1810.11943, 1805.10469, 1703.09194, 1810.04152, 1805.08498, 1506.02557, 1703.07370,
1711.00123, 1611.01144, 1611.00712, 1602.06725, 1906.10652, 1902.03210, 1312.6114, 1401.4082, 1506.03431, 1505.05770, 1606.04934, 1705.07057, 1906.04032, 1904.04676, 1605.08803, 1912.02762, 1608.04471, 2205.15902,
2108.03782, 2106.14806, 1802.02538, 1507.02646, 1804.06788, 2304.05527, 1709.02536, 2002.00643, 1601.00670, 1711.05597, 1309.6835, 1411.2005, 1705.08933, 1505.05424, 1803.04386, 1806.04854, 1906.02506, 2107.04562,
1703.04265, 1503.05671, 1712.02390, 2107.04150, 1410.6460, 1705.09279, 1705.10306, 1705.11140, 1511.03243, 1404.4114, 1511.02386, 1805.11183, 1810.02789, 1611.06585, 1806.02185, 1701.04722, 1801.03558, 2307.11018,
2009.00666, 1705.03439, 1603.06277, 1206.5162, 1511.07367, 1603.04733, 2008.08400, 1810.09538, 1912.11554, 1711.10604, 1811.11206, 1806.08593, 1602.03253, 1301.1299, 1206.6430, 1402.0030, 1708.08396, 2306.03638,
2009.13093, 1610.09900, 1906.02914; and https://www.jmlr.org/papers/v6/winn05a.html. Also found by search: 1603.00788 (ADVI journal version).

## 13. What could not be verified

- Library facts marked [M] in sections 4 and 9: per-library cells for relaxed sites, implicit reparameterisation, baselines in TFP and AdvancedVI, `vectorize_particles` equivalents, PyMC's analytic entropy, the existence of `pyro.contrib.gp` variational GPs, NumPyro's optimiser module, `AEVB` support in PyMC beyond the error class, GPyTorch extension points. The pages read did not state them.
- TFP's release is 0.25.0 of 2024-11-08 [V]; the repository was pushed on 2026-11-09 but no maintenance statement was read.
- The Pyro autoguide and inference pages were read through a summarising fetch; the last 9,302 characters of the inference page were not read.
- The AdvancedVI page for the estimators and entropy files was read as a listing only (`src/algorithms/`), not the entropy documentation; the baseline options of `KLMinScoreGradDescent` were not read.
- Papers marked [M] (Hinton 1995, Bornschein and Bengio 2014, Ong et al., Titsias 2009, Blei and Jordan 2006, Teh et al. 2006, Knowles and Minka 2011, Minka 2005, Jaakkola and Jordan 1997, Wainwright and Jordan 2008, Bishop 2006, Hoffman et al. 2010, Lloyd et al. 2015, Cai et al. 2024, Ranganath et al. 2016, Kingma and Ba 2014, Robbins and Monro 1951, Amari 1998, Graves 2011, Zaheer et al. 2017, Bengio et al. 2013, Sethuraman 1994, Huszar 2017, Saul and Jordan 1996) were not opened. A first guess of the arXiv number of Ong, Nott and Smith was wrong (the page opened was a different paper) and is not cited.
- The jaxtyping PyTree annotation page and the Penzai guide page returned 404; Penzai and Dex facts come from search-result summaries.
- Whether omai's `traceElbo` vectorises particles (one pass over a batch) or loops: not read.
- Whether omai's `autoFlowNormal` could take the spline bijectors of `dists/bijectors/` as layer kinds without change: not tested.
