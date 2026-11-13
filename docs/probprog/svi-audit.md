# Variational inference in omai: an audit

This is a dated audit of variational inference (VI) in omai at commit `80aa88af` (2026-11-13): stochastic variational inference (SVI) with its guides and ELBO estimators, variational message passing (VMP), mean field, natural-gradient SVI, amortised guides, and the neighbours Laplace and Pathfinder. It says what exists, how a run is configured, how the code is laid out and uses tensors, what a grid of 666 runs measured against the library's own references, and where the weak points are. It does not propose a programme. It is written to be read next to [`ep.md`](ep.md) and [`ep-status.md`](ep-status.md), which show how expectation propagation (EP) was organised; section 7 compares the two.

Term used throughout: a **guide** is the approximate posterior q, an **ELBO estimator** is the code that turns a draw of q into a loss whose gradient is minus the gradient of the bound, a **method** is a `defineInferenceMethod` entry of the `methodKinds` table, and a **reference sd** is the standard deviation of the library's reference posterior for a quantity (closed form, quadrature, analytic or a stored long run).

## 0. Summary

**What exists.** Eight ELBO estimators (5 files, 28 exported declarations), nine automatic guides and an amortised one (6 files, 38 declarations), 4 engines, 8 method files that give 11 registered kinds (`svi`, `svi-trace-graph`, `svi-trace-enum`, `svi-stl`, `svi-renyi`, `svi-structured`, `svi-mixture`, `svi-natural`, `svi-conjugate-natural`, `pathfinder`, `laplace`) and one more through message passing (`vmp`, with a variational rule on 64 of 74 operators). Elsewhere in the library: discrete mean field and VMP in `pgm`, two hand-written conjugate CAVIs (`mixture/variational.ts`, `decomposition/lda.ts`), sparse GPs by VFE, ELBO losses, a world-model ELBO. Not present: Bayes-by-backprop layers, a stochastic variational GP, variational filters, wake-sleep, automatic discrete guides. One page is about SVI (`svi-guides`); the showcase has none. The validation campaigns cover 5 of the 27 benchmark models and the SBC covers one 1-D model.

**What was measured.** 33 configurations (guide, estimator, optimiser, and the method kinds) on 27 benchmark models, 666 runs at seed 0 and 108 at seeds 1 and 2, each against the model's truth; the largest error of a posterior mean in reference sd, the ratio of standard deviations and the ELBO gap are in section 5. VMP was run over its 102 atoms with the reference (92 run, 86 of 91 within one reference sd). Of the 666 runs, 630 ran to their budget, 3 were flagged `diverged`, 5 threw from a distribution constructor, 1 refused with a poor reason and 27 refused with a correct one. On the seven models where a Gaussian family can do well, the committed `tuned` setting passes on 6; `mvn` (full-rank), `iaf`, `planar` and `structured` pass on 7; `delta` passes on none (it has no spread); the RealNVP `coupling` flow on 2; `svi-natural` on 4 to 5; VMP on 4.

**Which combinations fail** (section 5.4).

- `svi-natural` on non-conjugate models: mean errors from 253 to 1e16 reference sd, status `completed`.
- The `coupling` flow: three flagged divergences, three silent ones (ELBO -2.4e17, sd ratio 9e29, mean error 9e9).
- `traceMeanFieldElbo` on a model with a discrete latent: mean error 8.0 and ELBO gap -87 on the ordered mixture.
- Full-rank with sticking the landing (`mvn-stl`) and a Laplace start on funnel-shaped posteriors.
- The mixture guide's objective exceeds the log evidence by `ln K` on a unimodal posterior.
- Mean-field guides on correlated or funnel posteriors: sd ratios of 0.1 to 0.46, with nothing that reports it.
- The `tol` rule stops at step 2.
- The library defaults leave some models unconverged and say `completed`.

**The ten findings that matter most** (section 6 has 30):

1. The mixture guide's bound is invalid (section 5.5: +0.67 for K = 2 against `ln 2` = 0.69).
2. `traceMeanFieldElbo` ignores discrete model latents (`elbo.ts:226`).
3. `svi-natural` diverges silently and its `check` says it applies.
4. Divergence is detected only for non-finite values; explosions end `completed`, and five runs threw from deep inside.
5. The `tol` stopping rule fires at step 2 and has no patience.
6. The same configuration at two seeds differs by a factor of 3 or more in error (GP regression 7.5, 2.5, 8.9 at seeds 0, 1, 2) and there are no restarts.
7. Nothing on the posterior or the tape says that a mean-field fit is too narrow (no importance check, no evidence bound on the `Posterior`).
8. The family has two method wrappers and four posterior builders, no table of guides or estimators, and `variationalMethod` is not reachable from outside the folder.
9. Validation is thin: one SBC model, plans for 5 of 27 models, nothing that isolates one guide or estimator.
10. Parameters are records of untyped tensors keyed by strings, constrained and unconstrained values have one type, and 144 candidate lines in the 16 files build arrays by hand.

**What could not be measured** (section 5.7): performance at scale, other machines, amortised guides, the gradient variance of each estimator, the natural-gradient and Laplace methods under their best knobs, and the Bayesian neural network beyond five function values.

**Contents.** 1 Inventory. 2 The contract. 3 Structure today. 4 Tensor use today. 5 Measurement. 6 Gaps and weak points. 7 How EP's organisation would translate. 8 Reproduction.

## 1. Inventory

Everything in omai that fits a distribution to a posterior by optimising a bound, or by passing messages that minimise KL(q || p), is listed here. "Tests" names the test files that exercise the item; "reachable" says whether a user can get at it through the common method convention (`defineInferenceMethod`, the `methodKinds` table in `probprog/inference/models.ts`, a `Space` of knobs, a typed tape) or only as a function. All paths are under `packages/engine/src/lib/` unless they start with `apps/`, `docs/` or `scripts/`.

### 1.1 Counts

| group | files | lines | exported declarations |
| --- | --- | --- | --- |
| ELBO estimators and diagnostics (`probprog/elbo*.ts`) | 5 | 1,149 | 28 |
| guides (`probprog/guides*.ts`) | 6 | 1,926 | 38 |
| engines (`probprog/engines/svi.ts`, `svi-natural.ts`, `pathfinder.ts`, `laplace.ts`) | 4 | 1,845 | 39 |
| methods (`probprog/inference/svi-*.ts`, `_variational.ts`, `pathfinder-method.ts`, `laplace-method.ts`) | 8 | 1,890 | 32 |
| validation plans (`probprog/models/svi-plans.ts`) | 1 | 215 | 2 |
| exposition record of a run (`exposition/elbo-run.ts`, `elbo-run-tape.ts`) | 2 | 442 | 10 |
| message passing, variational numeric rules (`message-passing/operators/kernel/variational-numeric.ts`, `links/_multiclass-variational.ts`) | 2 | 611 | 17 |
| discrete mean field and VMP (`pgm/inference/variational.ts`) | 1 | 625 | 12 |
| Bayesian Gaussian mixture by VB (`mixture/variational.ts`) | 1 | 379 | 10 |
| variational LDA (`decomposition/lda.ts`) | 1 | 624 | 10 |
| sparse GPs, VFE and FITC (`gp/sparse.ts`) | 1 | 552 | 8 |

Source of the counts: `wc -l` and a count of `^export ` lines per file, by a script in the author's scratchpad (`count.py`), at commit `80aa88af`. The method layer has 11 registered kinds that are variational or neighbours (`svi`, `svi-trace-graph`, `svi-trace-enum`, `svi-stl`, `svi-renyi`, `svi-structured`, `svi-mixture`, `svi-natural`, `svi-conjugate-natural`, `pathfinder`, `laplace`) and `vmp` from the message-passing layer; `methodKinds` has 41 entries in all (measured by importing it). The optimiser table has 12 optimisers and the schedule table 12 schedules (measured by importing `optimisers.names` and `schedules.names`).

### 1.2 Estimators of the bound (`probprog/`)

| item | file | what it is | tests | knobs as a method | reachable |
| --- | --- | --- | --- | --- | --- |
| `traceElbo` | `elbo.ts:180` | pathwise ELBO plus score-function terms with a moving-average baseline (NumPyro `Trace_ELBO`) | `elbo.golden.test.ts` (elboAt only, not the estimator), `engines/svi.test.ts` | `sviMethod`: `elbo: trace`, `numParticles` (the baseline decay is not a knob) | yes |
| `traceMeanFieldElbo` | `elbo.ts:218` | closed-form KL per site where one exists (NumPyro `TraceMeanField_ELBO`) | `elbo.golden.test.ts` (value at fixed draws vs NumPyro), `engines/svi.test.ts` | `sviMethod`: `elbo: traceMeanField`; `structuredSviMethod`: `estimator: meanField` | yes |
| `renyiElbo` | `elbo.ts:281` | Renyi alpha bound with K particles | `elbo.golden.test.ts` (`renyiBound`), `inference/svi-extra-methods.test.ts` | `svi-renyi`: `alpha`, `numParticles` | yes |
| `importanceWeightedElbo` | `elbo.ts:315` | IWAE, `renyiElbo` at alpha 0, pathwise gradient only | `engines/svi.test.ts` | `sviMethod`: `elbo: importanceWeighted` | yes |
| `traceGraphElbo` | `elbo-graph.ts:241` | Rao-Blackwellised score function: costs per dependency, baselines `none`, `decay`, `leaveOneOut`, `learned` (RLS) | `elbo-graph.test.ts`, `inference/svi-extra-methods.test.ts` | `svi-trace-graph`: `baseline`, `baselineDecay`, `numParticles`, `scoreAll` (the RLS `forgetting` is not a knob) | yes |
| `traceEnumElbo` | `elbo-enum.ts:119` | model discrete sites summed out by plated contraction, guide discrete sites enumerated | `elbo-enum.test.ts`, `engines/enumerated-plate.test.ts`, `inference/svi-guide-methods.test.ts` | `svi-trace-enum`: `enumerateGuide`, `maxCells`, `numParticles` (`baselineDecay` is not a knob) | yes |
| `stlElbo`, `dregElbo` | `elbo-extra.ts:84`, `:126` | sticking the landing; doubly reparameterised IWAE gradient | `elbo-extra.test.ts`, `inference/svi-extra-methods.test.ts` | `svi-stl`: `estimator`, `numParticles` | yes |
| `gradientMoments` | `elbo-diagnostics.ts:79` | mean and variance of an estimator's gradient over repeats | no test file of its own; it is the instrument of the unbiasedness tests in `elbo-enum.test.ts`, `elbo-extra.test.ts` and `elbo-graph.test.ts`, and of `inference/svi-extra-methods.test.ts` | the `varianceEvery`, `varianceRepeats` knobs | yes (as a knob), also a function |
| `particle`, `elboAt`, `scoreTerms`, `renyiBound` | `elbo.ts:93`, `:126`, `:156`, `:333` | the building blocks the estimators share | `elbo.golden.test.ts` (elboAt, renyiBound against NumPyro) | none | functions only |

Only three of the eight estimators are choices of the plain `svi` method; the others are separate methods with their own `Space` (section 3 says why this is a structure issue).

### 1.3 Guides (`probprog/guides*.ts`)

| item | file | what it is | tests | knobs as a method | reachable |
| --- | --- | --- | --- | --- | --- |
| `autoNormal` | `guides.ts:369` | mean-field normal on the unconstrained scale, pushed onto each support (NumPyro `AutoNormal`) | `engines/svi.test.ts`, `guides-init.test.ts` | `guide: autoNormal` | yes (every SVI method) |
| `autoDelta` | `guides.ts:441` | point mass: MAP | `engines/svi.test.ts` | `guide: autoDelta` (not offered by `svi-stl`, `svi-renyi`, `svi-mixture`) | yes |
| `autoMultivariateNormal` | `guides.ts:594` | full-rank normal | `engines/svi.test.ts`, `guides-init.test.ts` | `guide: autoMultivariateNormal` | yes |
| `autoLowRankMultivariateNormal` | `guides.ts:630` | diagonal plus low-rank normal | `guides-init.test.ts` | `rank` | yes (not in plain `svi`) |
| `autoLaplace` | `guides.ts:677` | point mass during the fit, normal with the inverse Hessian after | `engines/svi.test.ts` | none | function only (not in `guideMakers`) |
| `autoIafNormal` | `guides.ts:722` | inverse autoregressive flow | `engines/svi.test.ts` | `numFlows` | yes (not in plain `svi`) |
| `autoFlowNormal` | `guides-flow.ts:67` | planar, radial or coupling (RealNVP) flow layers | `guides-flow.test.ts`, `engines/svi.test.ts` | `flow`, `numFlows` | yes (`svi-structured` only) |
| `autoMixtureNormal` | `guides-mixture.ts:48` | mixture of diagonal normals with an enumerated component site | `guides-mixture.test.ts`, `inference/svi-guide-methods.test.ts` | `components` | yes (`svi-mixture` only) |
| `autoStructured`, `guideStructure` | `guides-structured.ts:279`, `:241` | blocks that follow the model's moral graph | `guides-structured.test.ts`, `inference/svi-guide-methods.test.ts` | `dependencies`, `within` | yes (`svi-structured` only) |
| `amortisedGuide`, `amortisationGap` | `guides-amortised.ts:103`, `:282` | neural encoder for the local latents of a plate | `guides-amortised.test.ts`, `inference/svi-guide-methods.test.ts` | hidden layers, width, activation | `amortisedSviMethod` only; not in `methodKinds` (it needs `sites` and `input`, which are not knobs) |
| `laplaceInitialParams`, `structuredInitialParams` | `guides-init.ts:105`, `guides-structured.ts:360` | start a guide at the Laplace approximation | `guides-init.test.ts` | `init: laplace` | yes (`svi-structured` only) |
| `jointGuide`, `guideSites`, `meanFieldSite`, `meanFieldMarginal` | `guides.ts:521`, `:119`, `:312`, `:345` | the shared base of the joint guides, the site discovery and the mean-field site | `engines/svi.test.ts` | none | functions only |

### 1.4 Engines and algorithms (`probprog/engines/`)

| item | file | what it is | tests | reachable |
| --- | --- | --- | --- | --- |
| `sviAlgorithm`, `svi`, `sviEngine`, `sviPosterior`, `initialParams`, `constrainParams`, `finalElbo` | `engines/svi.ts` | SVI as a traced `Algorithm`, the one-call function and the planner engine | `engines/svi.test.ts` (11 tests) | `svi` is also a method; `sviEngine` is the planner's |
| `conjugateNaturalGradientAlgorithm`, `gaussianNaturalGradientAlgorithm`, `naturalStepDiagonal`, `naturalStepFullRank` | `engines/svi-natural.ts` | natural-gradient SVI: CAVI by natural parameters on a conjugate model, natural steps in the mean parameters of a Gaussian guide | `engines/svi-natural.test.ts`, `inference/svi-natural-method.test.ts` | `svi-natural`, `svi-conjugate-natural` |
| `pathfinderAlgorithm`, `pathfinderPosterior` | `engines/pathfinder.ts` | Pathfinder: L-BFGS path, Gaussians along it, importance weights with PSIS | `engines/pathfinder.test.ts`, `engines/pathfinder.golden.test.ts` (against BlackJAX), `inference/pathfinder-method.test.ts` | `pathfinder` |
| `laplaceApproximation`, `laplaceFit`, `laplaceAt`, `laplacePosterior`, `diagnoseMode`, `laplaceEngine` | `engines/laplace.ts` | Laplace approximation of the unconstrained posterior | `engines/laplace.test.ts`, `engines/laplace.golden.test.ts` | `laplace` |

### 1.5 Methods through the convention (`probprog/inference/`)

| kind | factory | file | its own knobs beyond the shared ones | tests |
| --- | --- | --- | --- | --- |
| `svi` | `sviMethod` | `svi-method.ts` | `guide` (3), `elbo` (3), `numParticles`, `optimiser`, `learningRate`, `tol` | `methods.test.ts` (shared contract tests), `models.test.ts` |
| `svi-trace-graph` | `traceGraphSviMethod` | `svi-extra-methods.ts` | `baseline`, `baselineDecay`, `numParticles`, `scoreAll` | `svi-extra-methods.test.ts` |
| `svi-trace-enum` | `traceEnumSviMethod` | `svi-extra-methods.ts` | `enumerateGuide`, `maxCells`, `numParticles` | `svi-extra-methods.test.ts` |
| `svi-stl` | `stickingTheLandingMethod` | `svi-extra-methods.ts` | `estimator`, `numParticles` | `svi-extra-methods.test.ts` |
| `svi-renyi` | `renyiSviMethod` | `svi-extra-methods.ts` | `alpha`, `numParticles` | `svi-extra-methods.test.ts` |
| `svi-structured` | `structuredSviMethod` | `svi-guide-methods.ts` | `init`, `estimator`, `numParticles` | `svi-guide-methods.test.ts` |
| `svi-mixture` | `mixtureSviMethod` | `svi-guide-methods.ts` | `maxCells`, `numParticles` | `svi-guide-methods.test.ts` |
| not a kind | `amortisedSviMethod` | `svi-guide-methods.ts` | encoder width, depth, activation | `svi-guide-methods.test.ts` |
| `svi-natural` | `naturalGradientSviMethod` | `svi-natural-method.ts` | `family`, `numParticles`, `rate0`, `delay`, `forgetting`, `tol` | `svi-natural-method.test.ts` |
| `svi-conjugate-natural` | `conjugateNaturalSviMethod` | `svi-natural-method.ts` | `rate0`, `delay`, `forgetting`, batch | `svi-natural-method.test.ts` |
| `pathfinder` | `pathfinderMethod` | `pathfinder-method.ts` | `paths`, `maxIterations`, `memory`, `elboDraws`, `numDraws`, `weights` | `pathfinder-method.test.ts` |
| `laplace` | `laplaceMethod` | `laplace-method.ts` | `maxIterations`, `gradTol`, `init` | `engines/laplace.test.ts` |
| `vmp` | `vmpSpecMethod` | `mp.ts` (builds on `message-passing/algorithms/named.ts`) | the engine's: `schedule`, `granularity`, `damping`, `improper`, `tol`, `maxSweeps`, `restarts` | `mp.test.ts`, `ep/ep-coverage.test.ts` |

The shared knobs of the `variationalMethod` family are the guide family (`guide`, `rank`, `numFlows`, `flow`, `dependencies`, `within`, `components`) and the optimiser (`optimiser`, `schedule`, `learningRate`, `tol`, `varianceEvery`, `varianceRepeats`) (`_variational.ts:93-159`). The budget and snapshot knobs (`budgetMs`, `budgetSteps`, `snapshotEveryMs`, `snapshotEverySteps`) are added to every inference method by `method.ts:79`.

### 1.6 Message passing: VMP (`message-passing/`)

| item | file | what it is | tests | reachable |
| --- | --- | --- | --- | --- |
| `vmpAlgorithm`, `vmpMethod`, `vmpContract`, `vmpDefaults` | `message-passing/algorithms/named.ts:127`, `:226`, `:293`, `:475` | VMP as one setting of the message-passing engine (KL(q to p) projection, serial sweeps, improper updates skipped) | `message-passing/engine/reproduce.test.ts` (against `pgm` VMP), `operators/*.test.ts` | `vmp` kind, on a model spec only |
| the `vmp` rule of each operator | `message-passing/operators/**` | 64 of the 74 operators have a variational rule: 37 exact, 4 bound, 23 numeric (`docs/probprog/ep-status.md`) | `operators/*.test.ts`, `brute-force.test.ts` | through the compiler |
| non-conjugate VMP by quadrature | `message-passing/operators/kernel/variational-numeric.ts` | Knowles and Minka (2011): messages from `F^-1 Cov_q(T, log f)` | `kernel/variational.test.ts` | through the operators |
| `vmpCoverage` | `probprog/ep/ep-coverage.ts:166` | runs every EP atom under VMP, optionally against its reference | `ep/ep-coverage.test.ts` | function (a testbed) |

VMP shares the operator registry, the compiler, the tape contract, `Verdict` and the status file with EP. It has one open gap in `ep-gaps.ts`, `variational-rules`.

### 1.7 Variational code in other folders

| item | file | what it is | tests | reachable |
| --- | --- | --- | --- | --- |
| naive mean field, discrete VMP, tree-reweighted BP | `pgm/inference/variational.ts` | CAVI on a discrete factor graph with the ELBO as a bound on log Z; TRW-BP with an upper bound | `pgm/inference/variational.test.ts` | functions and `Algorithm`s; not a `defineInferenceMethod` method |
| structured mean field for a factorial HMM | `pgm/learning/factorial-hmm.ts` | variational E-step inside EM | `pgm/learning/factorial-hmm.test.ts` | `Algorithm` |
| Bayesian Gaussian mixture by VB | `mixture/variational.ts` | CAVI as in scikit-learn's `BayesianGaussianMixture` (Dirichlet or stick-breaking weights) | `mixture/variational.test.ts`, `variational.golden.test.ts` | `bayesianGaussianMixture` in `mixture/estimators.ts` and the `Algorithm` `variationalMixtureAlgorithm` |
| variational LDA | `decomposition/lda.ts` | batch and online variational Bayes (Hoffman, Blei, Bach) | `decomposition/lda.test.ts`, `lda.golden.test.ts`, `lda.property.test.ts` | estimator on the iterative base |
| sparse GPs | `gp/sparse.ts` | VFE (Titsias 2009) and FITC; full-batch, collapsed | `gp/sparse.test.ts`, `sparse.golden.test.ts` | estimator |
| ELBO losses | `losses/generative.ts` | `negativeElbo`, `gaussianKl`, `sampledKl`, the IWAE bound as losses for a network | `losses/generative.test.ts`, `generative.golden.test.ts` | functions |
| world-model ELBO | `agents/model-based.ts`, `agents/_dreamer.ts` | the Dreamer world model is trained on an ELBO | agent tests | inside an agent |
| SWAG | `nn/swag.ts` | Gaussian from SGD iterates (a neighbour of VI, not a variational fit) | `nn/swag.test.ts` | `Algorithm` |
| SVGD | `sampling/langevin.ts` (`svgdDirection`) | particle VI | `sampling/` tests | function in `sampling/` |
| ADVI step sizes | `optim/first-order.ts`, `optim/schedules.ts` | `advi` optimiser and `adviDecay` (Kucukelbir et al.) | `optim/advi.test.ts` | slot entries in `optimisers` and `schedules` |
| natural gradient direction | `optim/preconditioned.ts` | `naturalGradientDirection` for any Fisher | `optim/preconditioned.test.ts` | function |

Not found in the code (searched `lib/nn`, `lib/gp`, `lib/dynamics`, `lib/stochastic`): Bayes-by-backprop or any Bayesian layer; a stochastic (minibatch) variational GP; a variational filter or smoother in `dynamics`; wake-sleep or reweighted wake-sleep; an automatic guide for discrete or relaxed latents.

### 1.8 Tapes, probes and exposition

The SVI methods log under `svi/` (section 2.2). `exposition/elbo-run.ts` turns a tape or an anytime snapshot into an `elboRun` record (ELBO, smoothing, gradient norm and variance, estimator diagnostics, parameter trajectories, the posterior beliefs of each snapshot, Pathfinder paths and k-hat, and the truth's marginal when known); `omai-render` has a view of it (`render/src/views/elbo-run.ts`, `render/src/react/views/elbo-run.tsx`). VMP logs under `mp/` (`mp/change`, `mp/elbo`, `mp/message`, `mp/marginals`).

### 1.9 Pages that use SVI or VMP

Read from `apps/pocs/src/**` and `apps/showcase/src/**`, nothing edited.

| page | what it does with VI |
| --- | --- |
| `apps/pocs/src/pocs/probabilistic-programming/svi-guides` | one page on SVI: four guides raced on the banana (mean-field, full-rank, two flows) with their ELBOs; the only page that is about SVI |
| `apps/pocs/src/pocs/bayesian-examples/{eight-schools,radon,item-response,bayesian-gam,classify}` and `examples/*-method.ts` | `svi` is one of the methods on a dropdown (`examples/example-method.ts:71`, defaults `guide: autoNormal`, `learningRate: 0.05`, 600 steps) |
| `apps/pocs/src/pocs/probabilistic-programming/{probit-lab,coin-updating,mixture-posterior,calibration-sbc}` | `svi` (mean-field and full-rank in the probit lab) beside Laplace, EP and NUTS; `svi-mixture` on the mixture page; SBC of an SVI fit |
| `apps/pocs/src/pocs/expectation-propagation/ep-coverage` | the VMP column of the coverage page |
| `apps/showcase/src/stories/*` | none: no story uses SVI, VMP or an ELBO (grepped for `svi`, `vmp`, `elbo`, `variational`, `mean field`) |

### 1.10 Validation results about SVI

Written by `make probprog-validate` (`docs/probprog/results/README.md`: commit `2cabaeb2`, seed 0, scale 1).

| campaign | what it shows | model count |
| --- | --- | --- |
| `sbc/svi-normal-guide` (`sbc-svi-normal-guide.md`) | SBC of SVI with a mean-field normal on a Gaussian posterior: calibrated over 100 replications, 0.6 s | one 1-D conjugate model |
| `sbc/wrong-guide-delta`, `sbc/wrong-guide-narrow` | a point-mass guide and a guide with its spread scaled by 0.4 must fail SBC, and do | one 1-D model |
| `svi/normal-normal`, `svi/gamma-poisson`, `svi/logistic-regression`, `svi/banana`, `svi/bimodal` | the variational methods against the truth, from `models/svi-plans.ts` | 5 of the 27 benchmark models; 18 plans, of which 9 must agree, 2 must differ and 7 are only reported; 7 distinct kinds appear (`svi-trace-enum`, `svi-renyi` and plain `svi` are not among them) |
| `agreement/logistic-grid` | NUTS agrees with the grid; Laplace and SVI are reported as they are | one model |
| `benchmark/*` | `svi` is one of the methods in the cross-engine agreement of every benchmark model (plans in `models/plans.ts:98`, `sviPlan`) | 27 |

The campaigns live in `probprog/validation/campaigns.ts` (`sviFit`, line 72, for SBC) and `probprog/models/svi-plans.ts` (`sviPlansFor`, `sviCampaigns`).

## 2. The contract

### 2.1 How a run is configured

A run of `sviMethod` is a `Space` (`svi-method.ts:38-55`): six knobs, `guide` (`autoNormal`, `autoDelta`, `autoMultivariateNormal`), `elbo` (`trace`, `traceMeanField`, `importanceWeighted`), `numParticles` (1 to 256, default 1), `optimiser` (the 12 of the table, default `adam`), `learningRate` (1e-5 to 1, log scale, default 0.01) and `tol` (default 0, off). The step budget is the session's `steps` or the anytime knobs. The other SVI methods use `variationalMethod` (`_variational.ts:196`), which adds the learning-rate `schedule` (12 shapes), the `varianceEvery` and `varianceRepeats` knobs, the guide-family knobs and the Laplace `init` knob where the family allows it. The one-call `svi(model, data, options)` takes values rather than knobs: any `guide` (a function), any `ElboEstimator`, any `GradientTransformation`, `numSteps` (default 2000), `tol` and `initParams` (`engines/svi.ts:40-51`). A guide written by hand is given to the factory of a method (`VariationalOptions.guide`, `guideFrom`), not as a knob.

What cannot be set from a knob: the initialisation strategy and the initial scale of the automatic guides (`AutoGuideOptions.init`, `initScale`, `guides.ts:96`), the baseline decay of `traceElbo` and `traceEnumElbo`, the forgetting factor of the learned baseline, gradient clipping (`clipByGlobalNorm` exists in `optim/transform.ts:151` and is not offered), a minibatch size, and the data.

### 2.2 What the tape logs

| path | in | meaning |
| --- | --- | --- |
| `svi/elbo` | every SVI method | the estimate of the bound at this step, a single estimate (`ctx.log('svi/elbo', next.elbo)`, `svi-method.ts:193`) |
| `svi/loss` | every SVI method | declared as "the surrogate loss, minus the ELBO"; the value logged is `-elbo` (`svi-method.ts:194`, `_variational.ts`), so it is not the surrogate for `svi-stl`, `svi-trace-graph` or `svi-trace-enum` |
| `svi/smoothed` | every SVI method | exponential moving average of the ELBO, weight 0.9 (`engines/svi.ts:165`); what `tol` reads |
| `svi/gradNorm` | the `variationalMethod` family, not plain `svi` | the global norm of the gradient given to the optimiser |
| `svi/gradVariance` | the `variationalMethod` family | total variance of the gradient over `varianceRepeats` repeats, every `varianceEvery` steps |
| `svi/diag/*` | the `variationalMethod` family | what the estimator reports (baselines, costs, `cells`, `maxWeight`) |
| `svi/params/<name>` | every SVI method | each guide parameter on the unconstrained scale, a tensor path, logged when asked for |
| `svi/snapshot` | every SVI method | derived: the posterior as JSON (means, sds, quantiles), marked `dear` |
| `svi/naturalGradNorm`, `svi/rate` | the natural-gradient methods | the natural-gradient length and the Robbins-Monro rate |

`svi/elbo` and `svi/loss` are logged by default (`defaults: { 'svi/elbo': Log(), 'svi/loss': Log() }`). The paths are typed by template-literal unions (`SviPath`, `VariationalPath`, `NaturalPath`) and the contract is built with `defineContract`.

### 2.3 What `check` refuses

`sviMethod`'s `check` is the engine's `applies` for a program and a spec rule for a spec (`svi-method.ts:136-148`, `engines/svi.ts:397-418`). It refuses a model with no continuous latent site ("no continuous latent nodes", hint: use enumeration or Gibbs), a model with an unbounded discrete latent ("bound them, or use Gibbs"), a program with no observed site (`observed sites have no likelihood`), and a log density that is not differentiable. A spec with no observed node is accepted with a note that the target is the prior. A model with finite discrete latents is accepted; its cost estimate includes the joint size of the discrete latents (capped at 1e6), but the plated contraction does not pay that cost. With a guide written by hand, `check` is `yes` (`_variational.ts:293`): the user owns the guide.

What `check` does not look at: the guide family against the model (a full-rank guide on 10,000 latents), the estimator against the guide (`svi-stl` throws at its first step if a guide site has no reparameterised sampler, `elbo-extra.ts:57-62`; the guide knob of `svi-stl` is restricted to the reparameterised families to avoid it), and the estimator against the model (`traceMeanFieldElbo` on a model with a discrete latent is accepted and wrong, section 5.4). Over the 27 benchmark models `svi` applies to 26; it refuses `gaussian-hmm` (no continuous latent), measured by `methodVerdicts` (`verdicts.ts` in the scratchpad). `svi-conjugate-natural` applies to the 3 conjugate models and refuses the other 24 with "no usable conjugate structure for ...". `vmp` applies to 24 of 27 as a spec (it refuses `gaussian-mixture-ordered`, `gaussian-process-regression` and `gaussian-process-non-centred`) and to none as a program ("a closure program has no factor graph", `mp.ts:157-160`).

### 2.4 What `posterior` returns

`posterior(state, config)` builds the guide's `Posterior` of form `variational` at the state's parameters: per-site marginals (a `Distribution`, so mean, variance and quantiles are exact for the Gaussian families), a sampler that draws from the guide, and `logProb` for the joint guides. `diagnostics` holds the last single ELBO estimate and the guide's `kind`. `status` is the constant `completed` in the method (`svi-method.ts:122`, `_variational.ts:264`, `svi-natural-method.ts:107`), whatever the run did; the one-call `svi` passes the run's real status (`engines/svi.ts:242-248`). `logEvidence` is never set: the bound is not offered as an evidence estimate on the `Posterior`. For a hand-written guide the sampler loops over draws and builds the arrays by concatenation (`engines/svi.ts:345-360`), and there are no marginals and no `logProb`. If building the posterior throws, the method returns a `failed` posterior with the message as its reason.

### 2.5 Plates, minibatching and subsampling

A plate may be subsampled: `plate(name, size, fn, { subsampleSize })` draws a random subset of indices per run, or takes explicit `subsample` indices; every site inside it gets `scale = size / subsampleSize` (`primitives.ts:426`), and a guide's local parameters are sliced under the same plate (`withPlates`, `guides.ts:198`; `GuideSite.subsampled`). The model is seeded separately from the guide so that a plate the guide does not have draws its own subset (`elbo.ts:102`). So minibatch SVI works through the program. It is not a knob: the methods run on a program closed over its data (`data` is `undefined` in every method), so `subsampleSize` is fixed in the model and a page cannot change it. The ELBO estimate on the tape is then the minibatch's, with its extra noise. One test covers it (`engines/svi.test.ts:103`); section 5.5 measures it.

### 2.6 Discrete latents

Finite discrete sites of the model are summed out inside the estimator by the enumeration handler (`particle`, `elbo.ts:102`; `traceEnumElbo` by plated contraction, `elbo-enum.ts`). Guide sites that are discrete are handled by score-function terms with a baseline (`traceElbo`), by Rao-Blackwellised terms (`traceGraphElbo`), or by enumeration of the joint states up to `maxCells`, default 256 (`traceEnumElbo`). Unbounded discrete sites are refused (`guides.ts:127`, and `check`). There is no automatic guide for a discrete site (a user writes it) and no relaxation: `dists/relaxed.ts` has the relaxed Bernoulli and one-hot categorical, but nothing in the SVI code uses them. `traceMeanFieldElbo` does not enumerate (it traces the model without `enumerate`, `elbo.ts:227`).

### 2.7 Constraints and transforms

Each continuous latent site's support has a bijector (`bijectors.bijectorForSupport`): the guide lives on the unconstrained scale, and the guide's site is the normal pushed through the bijector, so its density on the constrained scale carries the Jacobian (`meanFieldSite`, `guides.ts:312-330`; on `real` support the site is the normal itself so the closed-form KL applies). Guide parameters declared with a support (a positive scale) are optimised on their unconstrained images (`engines/svi.ts:138-147`). Coupled supports (simplex, ordered) make a plate axis part of the event (`guides.ts:131-141`).

### 2.8 Are guides chosen automatically

No. The `guide` knob defaults to `autoNormal`; no function picks a family from the model, and `methodKinds` documents that it is "never a way for the library to pick one". The planner (`sviEngine`) uses `autoNormal` unless given a family function.

### 2.9 Initialisation, reproducibility, resumability, stopping

Initial locations are drawn uniformly on (-2, 2) on the unconstrained scale and initial scales are 0.1 (`AutoGuideOptions`, `guides.ts:96-101`); the draw comes from the run's key, so a seed gives a start. A method's state is `SviState` (parameters, optimiser state, estimator state, the last ELBO, its moving average), serialised by `restorable` through `stateToJson` (`_support.ts:95`); tests restore a state through JSON and continue to the same result for the extra, guide and natural methods (`svi-extra-methods.test.ts:145`, `svi-guide-methods.test.ts:136`, `svi-natural-method.test.ts:82`) and for `svi` in the shared tests of `methods.test.ts:274`. Randomness is by `Key` only (`foldIn(ctx.key, ...)` per step); no clock or `Math.random` is in the published code. Stopping: `done` returns `diverged` when the ELBO or a parameter is not finite, and `converged` when `|smoothed - previous| <= tol * max(1, |smoothed|)` for `tol > 0` (`engines/svi.ts:168-178`); with the default `tol = 0` a run ends `completed` after its steps, whatever the ELBO did. The natural-gradient method checks only a non-finite ELBO (`engines/svi-natural.ts:539`). Section 5.5 measures what `tol` does.

## 3. Structure today

### 3.1 Where the code lives

The variational code sits in six places, none of them named for it.

| place | VI files | what else is in the folder |
| --- | --- | --- |
| `probprog/` (root) | 11: `elbo.ts`, `elbo-graph.ts`, `elbo-enum.ts`, `elbo-extra.ts`, `elbo-diagnostics.ts`, `guides.ts`, `guides-amortised.ts`, `guides-flow.ts`, `guides-init.ts`, `guides-mixture.ts`, `guides-structured.ts` | 21 other source files (handlers, density, primitives, posterior, analysis, reparam, collapse) |
| `probprog/engines/` | 4: `svi.ts`, `svi-natural.ts`, `pathfinder.ts`, `laplace.ts` | 13 other engines (MCMC, exact, Gibbs, SMC, EM, ABC) |
| `probprog/inference/` | 8: `svi-method.ts`, `svi-extra-methods.ts`, `svi-guide-methods.ts`, `svi-natural-method.ts`, `svi-kinds.ts`, `_variational.ts`, `pathfinder-method.ts`, `laplace-method.ts` | 35 other source files (every method family, the EP methods, the registry) |
| `probprog/models/`, `probprog/validation/` | `models/svi-plans.ts`; `validation/campaigns.ts` (the SBC fit `sviFit`) | the benchmark models, plans, truths |
| `message-passing/` | `algorithms/named.ts` (VMP), `operators/kernel/variational-numeric.ts`, `operators/links/_multiclass-variational.ts`, and the `vmp` rule inside each of the 74 operators | the EP engine, the registry |
| `pgm/inference/variational.ts`, `mixture/variational.ts`, `decomposition/lda.ts`, `gp/sparse.ts` | one each | their own domains |

Counts of non-test files per folder: `probprog/` root 32, `engines/` 17, `inference/` 43 (`ls`, test files excluded). EP has a folder of its own for the testbed (`probprog/ep/`, 12 source files and an `_atoms/` folder), a compiler folder (`probprog/model/factor-graph/`) and an engine domain (`message-passing/`). A folder that is only variational does not exist.

### 3.2 How it is split

By kind of file, flat: `elbo*.ts` and `guides*.ts` in the root by feature (`-graph`, `-enum`, `-extra`, `-flow`, `-mixture`, `-structured`, `-amortised`, `-init`), `engines/svi*.ts` for the loops, `inference/svi-*.ts` for the methods. `elbo-extra.ts` and `svi-extra-methods.ts` carry "extra" as a name: the first holds sticking the landing and DReG, the second holds the methods of four estimators (`traceGraphElbo`, `traceEnumElbo`, sticking the landing and DReG, Renyi). `svi-guide-methods.ts` holds three methods whose only common point is that the guide is not the plain one (structured with flows and Laplace start, mixture, amortised). The files are grouped by feature, not by role: the estimators and the guides sit in the root of `probprog/` beside 21 unrelated files, and the loop, the methods and the validation are in three other folders.

### 3.3 What is public

`probprog/index.ts` re-exports the eleven `elbo*`/`guides*` files and `engines/index.ts` with `export *`, so every exported declaration is public: 28 (ELBO) + 38 (guides) + 39 (engines) declarations (`^export ` counts, section 1.1); `omai-engine/probprog` has 208 runtime exports in all (measured by importing it). `probprog/inference/index.ts` re-exports the method files (101 runtime exports in all). `_variational.ts` is a file with an underscore, so the barrel generator leaves it out, yet the public factories take its types in their signatures (`traceGraphSviMethod(model, options: VariationalOptions)`, `svi-extra-methods.ts:71`), and `guideMakers`, `guideKnobs`, `optimiserKnobs` and `variationalMethod`, which hold the whole shared design of the family, are documented as "internal to the folder" and are not reachable from `omai-engine/probprog/inference`. A page that wants to build its own variational method cannot call `variationalMethod`.

### 3.4 Naming and registration

| thing | names today | inconsistency |
| --- | --- | --- |
| ELBO estimators | `traceElbo`, `traceMeanFieldElbo`, `renyiElbo`, `importanceWeightedElbo`, `traceGraphElbo`, `traceEnumElbo`, `stlElbo`, `dregElbo` | the suffix is regular, the prefix mixes Pyro class names (`trace*`) with technique names; `renyiElbo` and `importanceWeightedElbo` are bounds that are not the ELBO |
| guides | `autoNormal`, `autoDelta`, `autoMultivariateNormal`, `autoLowRankMultivariateNormal`, `autoLaplace`, `autoIafNormal`, `autoFlowNormal`, `autoMixtureNormal`, `autoStructured`; `amortisedGuide` | `amortisedGuide` has no `auto` prefix and takes `sites` and `input` |
| method factories | `sviMethod`, `traceGraphSviMethod`, `traceEnumSviMethod`, `renyiSviMethod`, `structuredSviMethod`, `mixtureSviMethod`, `amortisedSviMethod`, `naturalGradientSviMethod`, `conjugateNaturalSviMethod`, `pathfinderMethod`, `laplaceMethod` | `stickingTheLandingMethod` is the one without `Svi` in its name |
| kinds | `svi`, `svi-trace-graph`, `svi-trace-enum`, `svi-stl`, `svi-renyi`, `svi-structured`, `svi-mixture`, `svi-natural`, `svi-conjugate-natural`, `pathfinder`, `laplace`, `vmp` | the kind `svi-stl` is abbreviated where its factory is spelled out; `svi-structured` is the method that takes six guide families, five of which are not structured guides |
| spelling | `optimizer` in `SviOptions` (`engines/svi.ts:45`), `optimiser` in the knob and the table | both spellings inside one feature |
| the guide choice | the knob `guide` in every method but `svi-natural`, where it is `family` (`meanField`, `fullRank`) | |
| tape prefixes | `svi/` for nine methods (natural, structured, mixture and the others included), `pathfinder/`, `laplace/`, `mp/` | one prefix covers different algorithms |
| parameter names | `<site>_auto_loc`, `<site>_auto_scale` (mean field); `auto_loc`, `auto_scale` (joint); `auto_flow_<l>_*`; `auto_logits`, `auto_locs`, `auto_scales` (mixture); `<site>_enc_<i>` (amortised) | strings built in each guide; `meanFieldMarginal` rebuilds them by hand to read a state back (`guides.ts:345`) |

Registration. There is no registry for guides and none for estimators. The guide names are listed four times: `GUIDES` in `svi-method.ts:38` (3 names), `guideMakers` in `_variational.ts:71` (8 names), the arrays `AUTO` and `REPARAMETERISED` in `svi-extra-methods.ts:29-41` and `STRUCTURED` in `svi-guide-methods.ts:29`. The estimator of a method is built by a closure in each factory, and `sviMethod` has its own `elboOf` switch (`svi-method.ts:64`). The library's pattern for a slot, an `OptionTable` with `space`, `make` and `properties` (`optimisers`, `schedules`, `smoothSolvers` in `optim/solvers.ts`, the algorithm modes of `trace/modes.ts`), is applied to the optimiser and the schedule of the SVI methods but not to the guide or the estimator. What a table would carry, and today lives in code or in a sentence: whether a guide has reparameterised samplers, whether an estimator handles model discrete sites, whether a guide is exact on a Gaussian posterior, which estimators accept which guides.

### 3.5 Duplication and overlap

- **Two method wrappers.** `sviMethod` (`svi-method.ts`, 206 lines) and `variationalMethod` (`_variational.ts`, 408 lines) do the same job: build the guide, cache the supports, constrain the state, build the posterior, wrap the estimator, log the tape. `sviMethod` is not built from `variationalMethod`, so it has three guides where the family has eight, no `schedule`, no `gradNorm`, no variance estimate, no Laplace start, and its `guideOf` (`svi-method.ts:57`) copies `guideMakers`. The natural-gradient methods repeat the posterior builder twice more (`svi-natural-method.ts:107`, `:232`). The line `status: 'completed'` appears in four of these builders.
- **Mean field in six places.** The mean-field normal guide with `traceMeanFieldElbo` (continuous, stochastic); VMP on the exponential-family factor graph (`vmpAlgorithm`, exact messages, 64 operators); the discrete mean field and VMP of `pgm/inference/variational.ts` (`meanField`, `variationalMessagePassing`, 625 lines, `Float64Array` state); natural-gradient CAVI on conjugate sites (`conjugateNaturalGradientAlgorithm`, using `dists/exponential-family` and `dists/conjugacy`); and two hand-written conjugate CAVIs, `mixture/variational.ts` and `decomposition/lda.ts`. Cross-checks that exist: the engine's VMP against `pgm`'s VMP (`message-passing/engine/reproduce.test.ts:216`) and `pgm` mean field against `pgm` VMP (`pgm/inference/variational.test.ts:29`); each of the two sklearn-style estimators against scikit-learn by golden fixtures. No test compares VMP with the SVI mean field on one model; section 5.6 does it on the benchmark models.
- **Laplace in three places.** `engines/laplace.ts` (the method), `autoLaplace` (a guide, `guides.ts:677`) and `laplaceInitialParams` (the start of other guides, `guides-init.ts:105`), plus the Laplace and EP approximations of `gp/approximations.ts`.
- **Natural gradient in two places.** `engines/svi-natural.ts` (Robbins-Monro steps, `naturalStepDiagonal`, `naturalStepFullRank`) and `optim/preconditioned.ts` (`naturalGradientDirection`); the first does not use the second.
- **Evidence.** SVI's bound is not on the `Posterior`; VMP's is on the tape as `mp/elbo`; Laplace logs `laplace/logEvidence`; Pathfinder logs `pathfinder/elbo`. Four names for the same kind of number.

### 3.6 What in EP's layout has no counterpart

| EP part | where | VI today |
| --- | --- | --- |
| a compiler with refusal codes and a catalogue of reasons | `probprog/model/factor-graph/`, `_reasons.ts`, `RefusalCode` | `guideSites` traces the model once and throws `OmaiError('value', ...)` with a sentence (`guides.ts:127`); `check` returns a `Verdict` with a free-text reason; there is no closed set of refusal codes and no table of mappings |
| an operator registry with declared support per mode (`exact`, `bound`, `numeric`) | `message-passing/operators/registry.ts` | none for guides or estimators; VMP shares EP's |
| one engine run in settings (named algorithms) | `message-passing/algorithms/named.ts` | `sviAlgorithm` is one loop; the variants are separate estimators, guides and methods |
| a testbed folder, imported by nothing else | `probprog/ep/` | none; `models/svi-plans.ts` and `validation/campaigns.ts` are the nearest |
| atoms: small verified problems with references and tolerances | `probprog/ep/_atoms/*.ts` (102) | 5 benchmark models with plans and 1 SBC model |
| coverage measured from the code | `epCoverage`, `vmpCoverage` | none for SVI |
| gaps as data with markers | `ep-gaps.ts` | none for SVI; one row for VMP |
| a digest of numbers | `docs/probprog/ep-digest.json`, `scripts/ep-digest*.ts` | VMP runs are in it; SVI runs are not |
| a generated status file | `docs/probprog/ep-status.md` from `scripts/ep-report.ts` | VMP counts are in it; nothing for SVI |
| a performance baseline | `ep-perf.json`, `scripts/ep-perf.ts` | none |
| one page per atom | `apps/pocs/.../expectation-propagation/` | one SVI page (`svi-guides`) |

## 4. Tensor use today

### 4.1 What each thing is represented as

| thing | representation | evidence |
| --- | --- | --- |
| guide parameters | a flat record of named tensors, `Readonly<Record<string, Value>>`; the names are strings built by each guide | `engines/svi.ts:30` (`SviState.params`), `guides.ts:312` |
| the same parameters at the end of a run | `Record<string, Tensor>`, on the constrained scale | `engines/svi.ts:192` (`SviResult.params`) |
| gradients | the gradient of the loss with respect to that record (`valueAndGrad`), so a record of the same shape | `engines/svi.ts:158-164` |
| optimiser and estimator state | `unknown` | `engines/svi.ts:31-32` |
| ELBO and loss | the loss is a `Value`; the ELBO, the baseline and the diagnostics are JS `number`s (`item(primalOf(...))` once per particle) | `elbo.ts:60`, `elbo.ts:180-206` |
| samples of the guide | `Record<string, Tensor>` with a leading draw axis, `[n, ...siteShape]` | `engines/svi.ts:345-360` |
| a particle | a record of two `ProgramTrace`s and two scalar `Value`s | `elbo.ts:64-76` |
| the dependency structure of `traceGraphElbo`, the learned baselines | JSON records of `number[]` and `number[][]` | `elbo-graph.ts:54-70` |
| Pathfinder and natural-gradient states | `Float64Array` fields | `engines/pathfinder.ts:49-77`, `engines/svi-natural.ts:264-266` |
| the state of the discrete mean field | `readonly Float64Array[]` | `pgm/inference/variational.ts:40` |
| the guide's block structure | arrays of integers (`depAt`, `lamAt`, `scaleAt`) that index a flat vector | `guides-structured.ts:170-183`, `:370-399` |
| the quadrature of the numeric VMP rules | `Float64Array` coordinates and weights | `message-passing/operators/kernel/variational-numeric.ts:26-34` (the parked exception in `CLAUDE.md`) |

A pytree of tensors is used in the amortised guide only (`treeFlatten`, `treeUnflatten`, `guides-amortised.ts:129`), to name the encoder's weights `<site>_enc_<i>`.

### 4.2 Hand-built arrays in VI code

The rule in `CLAUDE.md` is tensor operations only. `scripts/banned-arrays.ts` checks only the code a page shows; elsewhere "kept by review, not by a scan", so nothing reports these. A search for `new Array`, `Array.from`, `.fill(`, `Float64Array`, `.push(` and `number[]` in comment-free lines of the sixteen VI files finds 144 lines (`grep -nE`, comments excluded; the author's count, not a scan the repository has); some are arrays of tensors, strings or bijectors, which the rule does not cover. The ones that build numbers by hand:

| place | what |
| --- | --- |
| `engines/svi.ts:345-360` | the sampler of a hand-written guide builds each site's draws with `out[name] = [...(out[name] ?? []), ...toFlat(...)]` (quadratic) and then `Float64Array.from`; a stack of draws is what it needs |
| `engines/svi-natural.ts:307-325` | `naturalStepDiagonal`: two `new Float64Array(n)` filled in a loop over coordinates; the step is elementwise algebra |
| `elbo-enum.ts:85-92` | `cellValues` builds each joint state of the enumerated sites with `digits.unshift(...)` and `tensor(digits)`, one cell at a time |
| `elbo-graph.ts:291-342` | the learned baseline's recursive least squares is written on `number[]` and `number[][]` (`fit.w.map`, `fit.p.map`), outside the tensor library |
| `elbo-diagnostics.ts:32-34`, `:100-112` | the mean and variance of the gradient are `Float64Array` records filled from `toFlat` |
| `guides-mixture.ts:82` | `Array.from(toFlat(...))` and `indexOf(Math.max(...))` for an argmax |
| `guides-structured.ts:170-183`, `:370-399` | flat index lists built by nested `push` loops, then `fromStorage(Float64Array.from(...))` |
| `guides-init.ts:80`, `:127` | `Float64Array.from(toFlat(t))` as a value container |
| `elbo.ts:333` | `renyiBound` takes `number[]` and maps it with `logWeights.map(...)` |
| `engines/pathfinder.ts` (28 lines), `engines/laplace.ts` (9 lines) | `Float64Array` as the value container of the optimiser path, the L-BFGS history, the draws and the weights (`pathfinder.ts:114-123`, `:191`, `:315-334`) |
| `pgm/inference/variational.ts` (49 lines) | the discrete mean field is written on `Float64Array` messages |

The ELBO estimators themselves (`traceElbo`, `renyiElbo`, `stlElbo`) are written with tensor operations; the hand-built arrays are at their edges.

### 4.3 Dtype and shape in the types

`Tensor<D extends DType, S extends Shape>` has a shape parameter, but `Shape` is `readonly number[]` (`tensor/shape.ts:9`) and no VI code instantiates it: everything is `Value` or `Tensor`, which stand for any dtype and any shape. `Tensor<'float64'>` is used by other domains (`metrics/uplift.ts:19`) and not by VI. So the type system says nothing about which parameter has which shape, which are unconstrained and which constrained, which axis is a draw, a plate element or an event dimension.

Where a shape error is caught:

| error | caught by |
| --- | --- |
| a broadcasting mismatch in an ELBO term | at run time, `OmaiError('shape')` from the tensor operation, at the first step |
| a plate whose size does not match a site's batch shape | at run time in `plate` (`primitives.ts:449-475`, "`shape` when a site's batch shape ...") |
| a guide site whose parameter shape differs from the model's latent | not at all until the ELBO is computed; `guideSites` finds the shapes by running the model once (`guides.ts:119-155`), so the guide's shapes are data, not types |
| unconstrained values given where constrained ones are expected (or the reverse) | not caught: `SviState.params` is unconstrained and `SviResult.params` is constrained, both `Record<string, ...>` of tensors; `constrainParams` is called by hand in each method (`_variational.ts:260`), and `sviPosterior(guide, data, params, ...)` expects constrained ones with the same type |
| a parameter name that does not exist (`'m_auto_loc'` against `'m_auto_scale'`) | at run time by `paramOf` (`guides.ts`), or silently for `initParams`, which ignores a name it does not know (`engines/svi.ts:144`: `options.initParams?.[name]`) |
| an estimator that needs reparameterised sites given a guide that has none | at the first step (`elbo-extra.ts:57-62`) |

### 4.4 Is the guide's parameter set a typed structure

No. A guide's parameters are the `param` sites that running the guide discovers (`initialParams`, `engines/svi.ts:73-90`), keyed by string; the support of each is recorded at run time (`ParamEntry`, `engines/svi.ts:23`), and the optimiser runs on a record of unconstrained tensors with no spec that says what the record holds. `AutoGuide` carries `kind`, `sites(data)` and `posterior(params, data)`, so a guide knows its sites, but the parameter layout is implicit in the naming convention of its own file and in the code of its `posterior`.

### 4.5 Where tensor types could carry meaning

Observations, not a design.

1. A per-site parameter set. `GuideSite` already holds `shape`, `unconstrainedShape`, `support`, `eventDim` and `plates` as run-time values (`guides.ts:55-80`); a typed set of parameters per site (location and scale of the unconstrained shape, the support as a brand) would let `constrainParams` and `sviPosterior` refuse the wrong scale of values.
2. Constrained against unconstrained. A branded pair would separate `SviState.params` from `SviResult.params`.
3. The draw axis. Draws of the guide are `[n, ...siteShape]` and a single parameter is `siteShape`; a leading-axis type would make `posterior.sample` and `elboAt`'s `values` distinguishable.
4. Event, batch and plate dimensions. `eventDim`, `unconstrainedEventDim` and the plate frames are numbers carried beside a tensor (`guides.ts:63-67`, `primitives.ts:102`); a latent whose type says which of its axes are plate axes would remove the runtime slicing logic (`withPlates`) and the `coupled` special case for simplex and ordered supports (`guides.ts:131-141`).
5. A `Latent<Shape>` for sites: the model's sites are discovered by tracing, and a typed site list would let a guide be checked against its model at definition time.
6. Particles. The ELBO estimators loop in JS over particles (`for (let i = 0; i < n; i++)`, `elbo.ts:190`) and re-run the program per particle; a particle axis in the type is the precondition for a vectorised estimate. Whether it would be faster is not measured here.

## 5. Measurement

### 5.1 How the numbers were produced

Every number in this section came from a script in the author's scratchpad (`/private/tmp/claude-501/-Users-nialltwomey-workspace-whitebox-js/d4034594-54d3-484e-a26a-331816a1f3f5/scratchpad/`), run with `node --conditions=source --experimental-transform-types` under `nice -n 15`, one process at a time, on the worktree of commit `80aa88af`. The scripts are not committed. The machine was shared with other agents (load average between 3 and 21 during the runs), so the seconds are indicative and the ranking of the runs by seconds is more reliable than the values.

| script | what it does |
| --- | --- |
| `harness.ts` | for one benchmark model and a list of run ids, computes the model's truth once (`benchmarkModel(name).truth()`), runs each configuration, takes 4,000 draws of the fitted guide's sampler at key `seed + 100`, adds the model's derived quantities (`summarise`), and compares them with the truth by `agree` (`probprog/validation/agree.ts`) |
| `batch.sh`, `queue.sh`, `run.sh`, `one.sh` | run the harness one model at a time, append JSON lines to `results/<model>.jsonl` |
| `verdicts.ts` | what `check` of each variational kind says on each of the 27 benchmark models, as a spec and as a program |
| `bound.ts`, `tol.ts`, `minibatch.ts`, `vmpcov.ts` | the experiments of section 5.5 |
| `gen.py`, `analyse.py` | turn the JSON lines into the tables below |

The references are the library's own: `exact` (closed form), `quadrature` (`gridPosterior` at 61 points per axis or the model's own oracle), `analytic` (funnel, banana, bimodal) and `reference` (the long NUTS run stored for the Bayesian neural network, compared on the network's function values at five test inputs because the weights have no single-mode marginals). The truth of a model is the one `BenchmarkModel.truth('full')` returns.

Definitions.

- **mean error**: the largest over the model's scalar quantities of `|guide mean - reference mean| / reference sd`. The guide mean is the mean of 4,000 draws, so a value below about 0.03 is noise.
- **sd ratio**: the guide's standard deviation over the reference's, per quantity; the table gives the smallest and the largest over the quantities (and the matrices the median). The standard deviation of 4,000 draws has a relative error of about 1.2 percent. A mean-field guide on correlated parameters is expected to be below 1.
- **ELBO gap**: the mean of the last tenth of the per-step ELBO estimates (`finalElbo`) minus the reference log evidence, where the truth has one (it has none for the two funnels, the banana, the bimodal density and the neural network). The importance-weighted, Renyi and DReG estimators target another bound (tighter), so their gap is not comparable with the ELBO's. A positive gap for a bound is a violation. For `autoDelta` the number is the log joint at the mode, which is not a bound.
- **steps to settle**: the first step from which the trailing 50-step mean of the ELBO stays within 1 nat of its final value.
- **outcome**: `completed` (ran all the steps), `diverged` (the library flagged it), `threw` (the run raised an error from a distribution constructor), `refused` (by `check` or by a guide that cannot be built).

Configurations (the run ids of the matrices). All use `svi()` directly, 1,500 steps, 4 particles and Adam at learning rate 0.05 unless stated; the library's own default is the first row.

| id | guide | estimator | optimiser |
| --- | --- | --- | --- |
| `default` | `autoNormal` | `traceElbo`, 1 particle | Adam 0.01, 2,000 steps (the defaults of `svi()`) |
| `tuned` | `autoNormal` | `traceElbo` | Adam 0.05 (the settings of `models/svi-plans.ts`) |
| `n-meanfield`, `n-stl`, `n-iwae`, `n-dreg`, `n-renyi`, `n-graph`, `n-enum` | `autoNormal` | `traceMeanFieldElbo`, `stlElbo`, `importanceWeightedElbo` (5 particles), `dregElbo` (5), `renyiElbo` (alpha 0.5), `traceGraphElbo`, `traceEnumElbo` | Adam 0.05 |
| `delta` | `autoDelta` | `traceElbo`, 1 particle | Adam 0.05 |
| `mvn`, `mvn-stl` | `autoMultivariateNormal` | `traceElbo`, `stlElbo` | Adam 0.05 and 0.05 |
| `lowrank` | `autoLowRankMultivariateNormal` (rank ceil sqrt D) | `traceElbo` | Adam 0.05 |
| `iaf`, `planar`, `coupling` | `autoIafNormal` (2 flows), `autoFlowNormal` planar (4), coupling (4) | `stlElbo` | Adam 0.02 |
| `structured` | `autoStructured` (Markov dependencies) | `stlElbo` | Adam 0.03 |
| `mixture` | `autoMixtureNormal` (2 components) | `traceEnumElbo` | Adam 0.05 |
| `n-sgd`, `n-rmsprop`, `n-adagrad`, `n-advi` | `autoNormal` | `traceElbo` | SGD 0.01, RMSprop 0.01, Adagrad 0.1, ADVI step sequence 0.1 |
| `mvn-laplace` | `autoMultivariateNormal` started at `laplaceInitialParams` | `stlElbo` | Adam 0.03, 1,000 steps |
| `m-svi`, `m-trace-enum`, `m-trace-graph` | through `runPlan` and the method convention | `svi`, `svi-trace-enum`, `svi-trace-graph` | learning rate 0.05, 4 particles, 1,500 steps |
| `m-natural`, `m-natural-full` | `svi-natural` mean-field, full-rank | 8 particles, forgetting 0.6 | 400 steps |
| `m-conjnat` | `svi-conjugate-natural` | | |
| `m-pathfinder`, `m-laplace` | `pathfinder` (4 paths, 40 iterations, 2,000 draws), `laplace` | | |
| `m-vmp`, `m-ep` | `vmp`, `ep` on the spec (for comparison) | | |

The seed is 0 unless a table says otherwise. Two seeds more (1 and 2) were run for six configurations on nine models (section 5.5).

### 5.2 The models

The 27 benchmark models of `probprog/models` were used. The dimension is the number of unconstrained scalars of the continuous latents (from `analyse`).

| model | continuous latent dimension | truth | quantities compared |
| --- | --- | --- | --- |
| beta-bernoulli | 1 | exact | 1 |
| normal-normal | 1 | exact | 1 |
| gamma-poisson | 1 | exact | 1 |
| logistic-regression | 3 | quadrature | 3 |
| probit-regression | 3 | quadrature | 3 |
| poisson-regression | 2 | quadrature | 2 |
| negative-binomial-regression | 3 | quadrature | 3 |
| eight-schools-centred | 10 | quadrature | 10 |
| eight-schools-non-centred | 10 | quadrature | 2 |
| gaussian-mixture-ordered | 2 | quadrature | 2 |
| gaussian-mixture | 2 | quadrature | 4 |
| funnel-centred | 10 | analytic | 10 |
| funnel-non-centred | 10 | analytic | 1 |
| banana | 2 | analytic | 2 |
| bimodal | 2 | analytic | 2 |
| radon | 10 | quadrature | 10 |
| trueskill-three-players | 3 | quadrature | 3 |
| ar1-state-space | 12 | exact | 12 |
| stochastic-volatility | 30 | quadrature | 30 |
| gaussian-hmm | 0 | exact | 17 |
| gaussian-process-regression | 13 | quadrature | 13 |
| gaussian-process-non-centred | 13 | quadrature | 13 |
| lda-lite | 9 | exact | 26 |
| bayesian-neural-network | 10 | reference run | 5 |
| item-response-scoring | 12 | quadrature | 12 |
| stick-breaking-mixture | 3 | quadrature | 3 |
| clutter-problem | 1 | quadrature | 1 |

Notes. `gaussian-hmm` has no continuous latent: it only tests refusals. For `eight-schools-non-centred` and `funnel-non-centred` the truth has the derived effects, which are not sites of the guide, so only the sites (`mu`, `tau`, and `x`) are compared. For `gaussian-mixture` (label switching) the truth has four quantities: the raw component means `mu[0]`, `mu[1]`, which have two modes, and their sorted summaries `mu(1)`, `mu(2)`. Every method sits on one mode of the raw means (mean error 0.98 to 1.0 for SVI and for EP, checked by `mixq.ts`), and the harness reports the largest error, so every row of this model says 1.0; it is left out of every error statistic and every matrix below, and its runs count only in the outcome totals. On the sorted summaries one SVI run (`svi`, learning rate 0.05, 4 particles, 1,500 steps) has mean errors of 0.07 and 0.04 and sd ratios of 0.94 and 0.91, and EP 0.00 and 0.98 to 0.99. The 666 runs at seed 0 are on all 27 models (33 of them on `gaussian-mixture`); 108 more runs (seeds 1 and 2) are in section 5.5.

### 5.3 The grid: 72 rows

Eight models and nine configurations. "steps to settle" is a first-step index, so `49` is the smallest value the definition can give (the trailing window starts at step 49). The ELBO gap of `n-iwae` is that of the importance-weighted bound; a gap above 0 for `mixture` is a violation of the bound (section 5.5). `m-natural` is the `svi-natural` method (mean-field, 8 particles, forgetting 0.6, 400 steps), which keeps no ELBO trace here.

| model | run | outcome | max abs mean error (ref sd) | sd ratio min to max | ELBO gap (nats) | steps to settle | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| normal-normal | default | completed | 0.00 | 0.96 to 0.96 | -0.0 | 49 of 2000 | 0.2 |
| normal-normal | tuned | completed | 0.04 | 0.94 to 0.94 | -0.0 | 49 of 1500 | 0.4 |
| normal-normal | n-meanfield | completed | 0.04 | 0.94 to 0.94 | -0.0 | 49 of 1500 | 0.3 |
| normal-normal | n-stl | completed | 0.01 | 1.01 to 1.01 | -0.0 | 49 of 1500 | 0.4 |
| normal-normal | n-iwae | completed | 0.31 | 1.12 to 1.12 | -0.0 | 49 of 1500 | 0.5 |
| normal-normal | mvn | completed | 0.03 | 0.94 to 0.94 | -0.0 | 49 of 1500 | 0.6 |
| normal-normal | iaf | completed | 0.00 | 1.01 to 1.01 | -0.0 | 49 of 1500 | 0.6 |
| normal-normal | mixture | completed | 0.00 | 0.94 to 0.94 | 0.7 | 92 of 1500 | 1.7 |
| normal-normal | m-natural | completed | 0.02 | 1.02 to 1.02 | -0.0 | - of 400 | 0.2 |
| logistic-regression | default | completed | 0.06 | 0.93 to 1.04 | -0.1 | 173 of 2000 | 0.3 |
| logistic-regression | tuned | completed | 0.03 | 0.90 to 0.91 | -0.2 | 60 of 1500 | 0.8 |
| logistic-regression | n-meanfield | completed | 0.03 | 0.91 to 0.91 | -0.2 | 60 of 1500 | 0.7 |
| logistic-regression | n-stl | completed | 0.07 | 0.99 to 1.01 | -0.1 | 62 of 1500 | 0.8 |
| logistic-regression | n-iwae | completed | 0.49 | 1.09 to 1.48 | -0.1 | 59 of 1500 | 1.0 |
| logistic-regression | mvn | completed | 0.04 | 0.92 to 0.93 | -0.2 | 71 of 1500 | 1.1 |
| logistic-regression | iaf | completed | 0.07 | 0.97 to 1.02 | -0.0 | 82 of 1500 | 2.8 |
| logistic-regression | mixture | completed | 0.03 | 0.88 to 0.92 | 0.5 | 84 of 1500 | 2.9 |
| logistic-regression | m-natural | completed | 0.01 | 0.98 to 1.00 | -0.1 | - of 400 | 0.5 |
| eight-schools-centred | default | completed | 0.90 | 0.28 to 0.72 | -3.1 | 1054 of 2000 | 0.4 |
| eight-schools-centred | tuned | completed | 0.87 | 0.45 to 1.13 | -2.2 | 265 of 1500 | 0.9 |
| eight-schools-centred | n-meanfield | completed | 0.93 | 0.46 to 1.05 | -2.1 | 201 of 1500 | 0.7 |
| eight-schools-centred | n-stl | completed | 0.83 | 0.47 to 1.02 | -2.2 | 386 of 1500 | 0.9 |
| eight-schools-centred | n-iwae | completed | 0.42 | 0.46 to 1.28 | -1.6 | 260 of 1500 | 1.1 |
| eight-schools-centred | mvn | completed | 1.00 | 0.30 to 0.99 | -2.2 | 678 of 1500 | 1.3 |
| eight-schools-centred | iaf | completed | 0.24 | 0.76 to 1.03 | -1.0 | 1033 of 1500 | 7.2 |
| eight-schools-centred | mixture | completed | 0.63 | 0.52 to 1.19 | -2.3 | 255 of 1500 | 2.7 |
| eight-schools-centred | m-natural | completed | 0.94 | 0.49 to 1.16 | -2.0 | - of 400 | 0.5 |
| eight-schools-non-centred | default | completed | 0.19 | 0.79 to 0.93 | -0.4 | 306 of 2000 | 0.4 |
| eight-schools-non-centred | tuned | completed | 0.29 | 0.65 to 0.88 | -0.5 | 82 of 1500 | 0.8 |
| eight-schools-non-centred | n-meanfield | completed | 0.24 | 0.69 to 0.88 | -0.3 | 81 of 1500 | 0.7 |
| eight-schools-non-centred | n-stl | completed | 0.15 | 0.72 to 0.94 | -0.4 | 96 of 1500 | 0.8 |
| eight-schools-non-centred | n-iwae | completed | 0.35 | 0.83 to 1.06 | -0.3 | 78 of 1500 | 1.0 |
| eight-schools-non-centred | mvn | completed | 0.17 | 0.79 to 0.90 | -0.7 | 1200 of 1500 | 1.3 |
| eight-schools-non-centred | iaf | completed | 0.18 | 0.89 to 0.89 | -0.4 | 1212 of 1500 | 6.8 |
| eight-schools-non-centred | mixture | completed | 0.17 | 0.80 to 0.88 | 0.3 | 119 of 1500 | 2.6 |
| eight-schools-non-centred | m-natural | completed | 0.27 | 0.69 to 0.97 | -0.8 | - of 400 | 0.5 |
| gaussian-mixture-ordered | default | completed | 0.05 | 0.63 to 1.36 | -0.5 | 438 of 2000 | 0.5 |
| gaussian-mixture-ordered | tuned | completed | 0.09 | 0.63 to 1.32 | -0.6 | 107 of 1500 | 1.2 |
| gaussian-mixture-ordered | n-meanfield | completed | 8.04 | 0.51 to 1.24 | -87.3 | 55 of 1500 | 0.9 |
| gaussian-mixture-ordered | n-stl | completed | 0.14 | 0.67 to 1.36 | -0.6 | 106 of 1500 | 1.2 |
| gaussian-mixture-ordered | n-iwae | completed | 0.44 | 0.90 to 2.18 | -0.3 | 114 of 1500 | 1.5 |
| gaussian-mixture-ordered | mvn | completed | 0.14 | 0.94 to 1.03 | -0.3 | 105 of 1500 | 1.3 |
| gaussian-mixture-ordered | iaf | completed | 0.05 | 1.00 to 1.01 | -0.0 | 267 of 1500 | 2.8 |
| gaussian-mixture-ordered | mixture | completed | 0.08 | 0.65 to 1.33 | -0.6 | 104 of 1500 | 3.0 |
| gaussian-mixture-ordered | m-natural | completed | 3e+05 | 0.00 to 3.50 | -1e+10 | - of 400 | 0.6 |
| banana | default | completed | 0.49 | 0.31 to 0.43 | - | 945 of 2000 | 0.2 |
| banana | tuned | completed | 0.47 | 0.32 to 0.48 | - | 164 of 1500 | 0.4 |
| banana | n-meanfield | completed | 0.49 | 0.33 to 0.46 | - | 137 of 1500 | 0.3 |
| banana | n-stl | completed | 0.48 | 0.36 to 0.49 | - | 273 of 1500 | 0.4 |
| banana | n-iwae | completed | 0.24 | 0.52 to 0.80 | - | 101 of 1500 | 0.5 |
| banana | mvn | completed | 0.49 | 0.32 to 0.46 | - | 57 of 1500 | 0.6 |
| banana | iaf | completed | 0.45 | 0.56 to 0.66 | - | 971 of 1500 | 2.0 |
| banana | mixture | completed | 0.48 | 0.33 to 0.46 | - | 73 of 1500 | 1.6 |
| banana | m-natural | completed | 0.53 | 0.32 to 0.46 | - | - of 400 | 0.2 |
| gaussian-process-regression | default | completed | 9.49 | 0.17 to 0.45 | -241.2 | 2000 of 2000 | 0.7 |
| gaussian-process-regression | tuned | completed | 7.51 | 0.15 to 0.50 | -91.5 | 1498 of 1500 | 1.8 |
| gaussian-process-regression | n-meanfield | completed | 7.51 | 0.15 to 0.50 | -91.5 | 1498 of 1500 | 1.8 |
| gaussian-process-regression | n-stl | completed | 7.51 | 0.15 to 0.50 | -91.5 | 1498 of 1500 | 1.7 |
| gaussian-process-regression | n-iwae | completed | 8.24 | 0.20 to 1.00 | -100.0 | 1500 of 1500 | 2.1 |
| gaussian-process-regression | mvn | completed | 10.62 | 0.20 to 2.27 | -130.1 | 1500 of 1500 | 2.1 |
| gaussian-process-regression | iaf | completed | 8.05 | 0.16 to 3.43 | -92.1 | 1500 of 1500 | 11.1 |
| gaussian-process-regression | mixture | completed | 2.18 | 0.63 to 3.86 | -27.6 | 1496 of 1500 | 4.5 |
| gaussian-process-regression | m-natural | completed | 2e+07 | 0.00 to 1.24 | -6e+13 | - of 400 | 0.9 |
| bayesian-neural-network | default | completed | 1.61 | 0.21 to 1.78 | - | 1864 of 2000 | 0.8 |
| bayesian-neural-network | tuned | completed | 1.52 | 0.24 to 1.47 | - | 1314 of 1500 | 1.5 |
| bayesian-neural-network | n-meanfield | completed | 1.52 | 0.24 to 1.47 | - | 1331 of 1500 | 1.1 |
| bayesian-neural-network | n-stl | completed | 1.51 | 0.24 to 1.53 | - | 672 of 1500 | 1.6 |
| bayesian-neural-network | n-iwae | completed | 1.31 | 0.48 to 3.01 | - | 1444 of 1500 | 1.9 |
| bayesian-neural-network | mvn | completed | 1.72 | 0.23 to 2.16 | - | 1484 of 1500 | 2.0 |
| bayesian-neural-network | iaf | completed | 0.73 | 0.49 to 1.52 | - | 1457 of 1500 | 8.0 |
| bayesian-neural-network | mixture | completed | 1.42 | 0.28 to 1.38 | - | 765 of 1500 | 4.0 |
| bayesian-neural-network | m-natural | completed | 4e+06 | 0.00 to 6e+04 | - | - of 400 | 0.9 |

The complete grid, 33 configurations on 27 models, is in section 5.8.

### 5.4 Where the combinations fail

Of the 666 runs at seed 0, 630 ran to their step budget, 3 were flagged `diverged` by the library, and 33 did not run. Of the 33: 16 are `svi-conjugate-natural` refusing a model that is not conjugate (correct, with the reason "no usable conjugate structure for ..."), 6 are `vmp` or `ep` refusing a model (a hard comparison, an opaque function, the units of a network layer: correct, with reasons), 3 are the coupling flow refusing a one-dimensional problem (correct), 2 are the method kinds refusing `gaussian-hmm` (correct), 1 is `autoMultivariateNormal` on `gaussian-hmm` failing with "concat: need at least one value" (a poor reason, `svi()` called directly), and 5 are the run throwing an error from a distribution constructor after a parameter became non-finite ("normal: scale must be positive (got 0)", "normal: loc must be real (got NaN)"): `n-sgd` on the Bayesian neural network, the GP regression and the Poisson regression, `m-natural` on stochastic volatility and `mvn-laplace` on the centred eight schools. Those five are divergences that were not reported as `diverged`.

A run is called a pass on a model where a Gaussian family can do well (normal-normal, gamma-Poisson, logistic regression, non-centred eight schools, radon, the item-response model, Poisson regression) when the largest mean error is at most 0.5 reference sd and every sd ratio is between 0.5 and 1.5.

| run | passes of 7 | the failures |
| --- | --- | --- |
| default | 6 of 7 | poisson (err 1.42, sd 0.56 to 0.90) |
| tuned | 6 of 7 | poisson (err 0.08, sd 0.37 to 0.46) |
| n-stl | 6 of 7 | poisson (err 0.02, sd 0.36 to 0.46) |
| mvn | 7 of 7 |  |
| m-svi | 6 of 7 | poisson (err 0.15, sd 0.34 to 0.34) |
| m-pathfinder | 6 of 7 | 8sch-nc (err 0.57, sd 0.61 to 0.93) |
| m-vmp | 4 of 7 | 8sch-nc (err 0.57, sd 0.04 to 0.96); radon (err 53.75, sd 0.00 to 4.22); poisson (err 3.14, sd 0.34 to 0.36) |
| m-ep | 7 of 7 |  |
| n-meanfield | 6 of 7 | poisson (err 0.08, sd 0.37 to 0.46) |
| n-iwae | 4 of 7 | gam-pois (err 0.82, sd 1.10 to 1.10); radon (err 0.72, sd 0.53 to 1.18); irt (err 0.55, sd 0.78 to 1.33) |
| n-dreg | 5 of 7 | 8sch-nc (err 0.33, sd 0.98 to 2.51); radon (err 0.62, sd 0.82 to 1.08) |
| n-renyi | 6 of 7 | radon (err 0.55, sd 0.60 to 1.04) |
| n-graph | 6 of 7 | poisson (err 0.08, sd 0.37 to 0.46) |
| n-enum | 6 of 7 | poisson (err 0.08, sd 0.37 to 0.46) |
| delta | 0 of 7 | norm-norm (err 0.00, sd 0.00 to 0.00); gam-pois (err 0.14, sd 0.00 to 0.00); logistic (err 0.25, sd 0.00 to 0.00); 8sch-nc (err 1.07, sd 0.00 to 0.00); radon (err 1.80, sd 0.00 to 0.00); irt (err 0.12, sd 0.00 to 0.00); poisson (err 0.04, sd 0.00 to 0.00) |
| mvn-stl | 4 of 7 | 8sch-nc (err 0.66, sd 0.92 to 1.00); radon (err 8.07, sd 0.90 to 1.81); irt (err 2.72, sd 0.23 to 1.02) |
| lowrank | 5 of 7 | 8sch-nc (err 0.40, sd 0.48 to 0.89); radon (err 1.33, sd 0.82 to 1.34) |
| iaf | 7 of 7 |  |
| planar | 7 of 7 |  |
| coupling | 2 of 7 | norm-norm (refused: one dimension); gam-pois (refused: one dimension); 8sch-nc (diverged (flagged)); radon (err 1e+28, sd 5.11 to 9e+29); irt (err 9e+09, sd 2e+05 to 6e+11) |
| structured | 7 of 7 |  |
| mixture | 6 of 7 | poisson (err 0.02, sd 0.41 to 0.41) |
| n-sgd | 6 of 7 | poisson (threw: non-finite parameter) |
| n-rmsprop | 6 of 7 | poisson (err 0.05, sd 0.33 to 0.34) |
| n-adagrad | 6 of 7 | poisson (err 2.04, sd 0.54 to 1.02) |
| n-advi | 5 of 7 | 8sch-nc (err 0.54, sd 0.84 to 0.85); poisson (err 0.04, sd 0.36 to 0.36) |
| mvn-laplace | 6 of 7 | radon (err 6.49, sd 0.00 to 1.95) |
| m-natural | 4 of 7 | gam-pois (err 1e+16, sd 570.68 to 570.68); radon (err 2e+04, sd 0.00 to 5.96); poisson (err 253.40, sd 0.00 to 0.00) |
| m-natural-full | 5 of 7 | radon (err 3e+08, sd 0.00 to 2e+08); poisson (err 121.68, sd 0.00 to 0.01) |
| m-conjnat | 2 of 7 | logistic (refused: not conjugate); 8sch-nc (refused: not conjugate); radon (refused: not conjugate); irt (refused: not conjugate); poisson (refused: not conjugate) |
| m-laplace | 5 of 7 | 8sch-nc (err 12.33, sd 1.49 to 17.61); radon (err 35.19, sd 0.00 to 0.00) |
| m-trace-enum | 6 of 7 | poisson (err 0.15, sd 0.34 to 0.34) |
| m-trace-graph | 6 of 7 | poisson (err 0.15, sd 0.34 to 0.34) |

What fails, by kind:

1. **Wrong, and reported as completed.** All of these ended with status `completed` and no warning.
   - `svi-natural` (mean-field and full-rank) on non-conjugate models: on gamma-Poisson the mean is off by 1e16 reference sd, on the ordered mixture by 3e5 (mean-field) and 6e8 (full-rank), on Poisson regression by 253 and 122, on radon by 2.5e4 and 3.4e8, on the Bayesian neural network by 4e6 and 1.4e5, on the GP regression by 1.5e7. The ELBO of the final state is -1.4e10 on the ordered mixture and -2.8e32 on Poisson regression. The method passes on normal-normal, logistic regression and the non-centred eight schools.
   - The RealNVP `coupling` flow at learning rate 0.02: `diverged` (flagged) on the two eight-schools models and stochastic volatility; silently absurd on the non-centred funnel (ELBO -2.4e17), radon (sd ratio up to 9e29) and the item-response model (mean error 9e9), and wrong on the centred funnel (mean error 6.3, sd ratio up to 27). It passes on 2 of the 7 friendly models and refuses the two one-dimensional ones.
   - `traceMeanFieldElbo` on a model with a discrete latent: the ordered mixture's mean error is 8.0 reference sd and the ELBO gap -87 nats (against 0.09 and -0.6 for `traceElbo`); the unordered mixture's gap is -86, the clutter problem's -22.6 (against -1.3). `elbo.ts:226-232` has the reason: it traces the model without `enumerate`.
   - A full-rank guide with sticking the landing at learning rate 0.05 (`mvn-stl`): on the centred eight schools the sds are 0.05 to 0.17 of the reference (gap -5.0 nats), on radon the mean error is 8.1, on the item-response model 2.7; `mvn` with the plain estimator has mean errors of 1.0 (centred eight schools), 0.43 (radon) and 0.18 (item-response) on the same models.
   - A full-rank guide started at the Laplace approximation (`mvn-laplace`) on posteriors with a funnel: radon mean error 6.5, stochastic volatility 3.1 (sd ratio up to 6.9), the GP regression gap -1.9e8; on the centred eight schools it threw. The `laplace` method itself returns sd 0 on radon (mean error 35) and a mean error of 12.3 on the non-centred eight schools.
   - VMP on radon: mean error 53.8, sd ratio up to 4.2; on the clutter problem the sd ratio is 4.4 (section 5.6).
2. **Under-dispersed (mean-field).** The mean-field normal has sd ratios of 0.34 to 0.46 on Poisson regression, 0.39 to 1.02 on negative-binomial regression, 0.45 to 1.13 on the centred eight schools, 0.1 to 0.15 on the centred funnel, 0.24 to 1.5 on the Bayesian neural network, 0.15 to 0.5 on the GP regression and 0.2 on the clutter problem. The full-rank guide (`mvn`) has sd ratios of 0.97 to 1.28 on Poisson regression, 0.86 to 1.01 on negative-binomial regression and 0.92 to 1.2 on the item-response model. Nothing on the tape or the posterior says which case a run is in.
3. **Over-dispersed by choice of estimator.** `importanceWeightedElbo` (`elbo: importanceWeighted` of the plain `svi` method) gives sd ratios of 1.09 to 1.48 on logistic regression, up to 2.18 on the ordered mixture and 3.0 on the Bayesian neural network; the doubly reparameterised `n-dreg` is within 0.98 to 1.03 on logistic regression but up to 2.5 on the non-centred eight schools.
4. **Not converged at the defaults.** The `svi()` defaults (Adam 0.01, 2,000 steps, one particle) leave Poisson regression at a mean error of 1.42 (0.08 at learning rate 0.05), the GP regression at 9.5 and the non-centred GP at 2.8, and report `completed`.
5. **Not a bound.** The point-mass guide's "ELBO" is the log joint at the mode: +25.5 nats above the log evidence on the centred eight schools, +18.9 on radon, +4.1 on Poisson regression. The mixture guide's objective is above the log evidence on 6 of the 13 models where a `mixture` run has a log evidence to compare with: normal-normal +0.68, logistic regression +0.54, the unordered mixture +0.61, item-response +0.46, non-centred eight schools +0.29, gamma-Poisson +0.10 (section 5.5).
6. **Slow.** Median seconds over the runs that ran: `default` 0.44, `tuned` 1.05, `mvn` 1.31, `mixture` 2.8, `iaf` 6.5 (maximum 69 on stochastic volatility), `planar` 8.0 (7 on a one-dimensional problem), `coupling` 4.5. The flow guides cost 6 to 8 times the median of `tuned`; `iaf`, `planar` and `structured` pass 7 of 7.
7. **Works as designed.** On the bimodal density only `mixture` is right (mean error 0.03, sd ratio 0.98 to 1.00; every one-Gaussian guide has a mean error of 0.87 to 0.97, except `n-meanfield` at 0.09, and sd ratios of about 0.3), on the two-dimensional banana no guide of the grid has both a mean error below 0.2 and an sd ratio above 0.8 (the best mean errors are Pathfinder 0.22 with sd ratios 0.61 to 0.86, `n-iwae` 0.24 with 0.52 to 0.8 and `planar` 0.36 with 0.47 to 0.66); the `tuned` row is the library's committed SVI setting and passes on 6 of 7.

### 5.5 Experiments on single questions

**The mixture guide's objective is not a lower bound** (`bound.ts`). The normal-normal model has a Gaussian posterior and a known log evidence (-23.9485). `autoMixtureNormal` with K components fitted with `traceEnumElbo` (4 particles, Adam 0.05, 2,500 steps, two seeds each) ends with the ELBO above the log evidence by an amount close to `ln K`:

| K | ELBO minus log evidence, seed 0 and seed 1 | ln K |
| --- | --- | --- |
| 1 | -0.024, -0.024 | 0 |
| 2 | +0.670, +0.669 | 0.693 |
| 3 | +1.075, +1.075 | 1.099 |
| 4 | +1.363, +1.363 | 1.386 |

The logits end at zero (equal weights), so the components lie on each other. The reason, by derivation from `elbo-enum.ts:119` and the model: the estimator averages `log p(z, x) - log q(c) - log q(z | c)` over the guide's joint of component and latent, with no term `log r(c | z)` in the model, so the bound exceeds the mixture's own ELBO by the conditional entropy `H(c | z)`, which is `ln K` when the components coincide. The doc comment of `guides-mixture.ts` says the opposite sign. On the bimodal density (taken as a normalised target, log Z = 0, which the K = 1 value of -0.73 and the K = 2 value of -0.03 are consistent with) the same effect appears once the components outnumber the modes: ELBO -0.03 for K = 2, +0.37 for K = 3, +0.66 for K = 4. At K = 2 the components sit on the two modes and the bound is valid.

**What the `tol` knob does** (`tol.ts`, the `svi` method, 3,000 steps at most, learning rate 0.05, 4 particles, seeds 0 to 2).

| model | tol | steps at which it stopped (3 seeds) | largest mean error (3 seeds) | sd ratio range |
| --- | --- | --- | --- | --- |
| logistic regression | 0 | 3000, 3000, 3000 (`completed`) | 0.20, 0.25, 0.21 | 0.80 to 1.05 |
| logistic regression | 1e-5 | 81, 70, 218 | 0.11, 0.24, 0.12 | 0.86 to 1.09 |
| logistic regression | 1e-4 | 55, 63, 47 | 0.23, 0.37, 0.43 | 0.85 to 1.16 |
| logistic regression | 1e-3 | 55, 50, 42 | 0.23, 0.34, 0.38 | 0.91 to 1.16 |
| logistic regression | 1e-2 | 2, 2, 2 | 4.3, 4.6, 2.8 | 0.25 to 0.35 |
| non-centred eight schools | 0 | 3000, 3000, 3000 | 0.27, 0.30, 0.09 | 0.58 to 1.07 |
| non-centred eight schools | 1e-5 | 85, 635, 190 | 0.43, 0.23, 0.22 | 0.68 to 1.12 |
| non-centred eight schools | 1e-4 | 73, 88, 92 | 0.52, 0.08, 0.10 | 0.96 to 1.66 |
| non-centred eight schools | 1e-3 | 2, 2, 50 | 1.4, 1.1, 0.56 | 0.007 to 1.29 |
| non-centred eight schools | 1e-2 | 2, 2, 2 | 1.4, 1.1, 0.96 | 0.007 to 0.049 |

The rule is `|smoothed - previous| <= tol * max(1, |smoothed|)` on an average with weight 0.1 on each new estimate (`engines/svi.ts:165-177`). The average starts at the first estimate and moves by a tenth of the difference between each new estimate and itself, so a stop at step 2 means that the first two estimates were within `10 tol |ELBO|` of each other: 0.35 nats at `tol` 1e-3 and 3.5 nats at 1e-2 for an ELBO of -35. A run that stops at 40 to 90 steps has the right mean to within 0.1 to 0.5 reference sd but is not settled (the `default` runs settle between step 49 and step 1,054). There is no minimum number of steps and no patience.

**Minibatching** (`minibatch.ts`): a normal mean with known sd 1 and a N(0, 10) prior, `autoNormal`, Adam, plate subsampling through the program. The posterior sd is the exact conjugate one.

| n | subsample | learning rate, steps | seconds | mean error (reference sd) | sd ratio |
| --- | --- | --- | --- | --- | --- |
| 2,000 | all | 0.01, 1,500 | 0.47 | -0.65 | 1.03 |
| 2,000 | 100 | 0.01, 1,500 | 0.28 | -0.51 | 1.04 |
| 20,000 | all | 0.003, 3,000 | 6.3 | -0.67 | 2.16 |
| 20,000 | 200 | 0.003, 3,000 | 2.9 | -0.59 | 2.31 |

The subsampled run costs 0.18 ms per step at n = 2,000 and 0.97 ms per step at n = 20,000 with batches of 100 and 200: the cost still grows with n. The reason is in `_stack.ts:65`: the subsample is the first `subsample` entries of `permutation(key, size)`, a full permutation of the plate's size on every draw, and the model and the guide each draw one. The answer with the batch is as good as with all the data (the constant Adam step, 0.01 and 0.003, is 0.4 to 0.45 of the posterior sd, 0.022 and 0.007, so a mean error of 0.5 to 0.7 sd is the size of the step noise, and the sd ratio above 2 at n = 20,000 is a scale that had not shrunk to the posterior's after 3,000 steps at that rate); there is no averaging of iterates and no decay unless a schedule knob is set.

**Seeds** (`gen.py seeds`, seeds 0, 1, 2 where run; `default`, `tuned`, `n-stl`, `mvn`, `mixture`, `m-svi`). Each cell is the largest mean error, the range of sd ratios and the ELBO gap.

| model | run | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- | --- |
| banana | default | err 0.49, sd 0.31 to 0.43, gap - | err 0.53, sd 0.31 to 0.49, gap - | err 0.51, sd 0.36 to 0.43, gap - |
| banana | m-svi | err 0.47, sd 0.32 to 0.48, gap - | err 0.45, sd 0.32 to 0.38, gap - | err 0.44, sd 0.38 to 0.47, gap - |
| banana | mixture | err 0.48, sd 0.33 to 0.46, gap - | err 0.52, sd 0.28 to 0.38, gap - | err 0.48, sd 0.30 to 0.48, gap - |
| banana | mvn | err 0.49, sd 0.32 to 0.46, gap - | err 0.52, sd 0.28 to 0.39, gap - | err 0.48, sd 0.31 to 0.49, gap - |
| banana | n-stl | err 0.48, sd 0.36 to 0.49, gap - | err 0.49, sd 0.34 to 0.41, gap - | err 0.50, sd 0.35 to 0.46, gap - |
| banana | tuned | err 0.47, sd 0.32 to 0.48, gap - | err 0.45, sd 0.32 to 0.38, gap - | err 0.44, sd 0.38 to 0.47, gap - |
| bimodal | default | err 0.95, sd 0.30 to 0.35, gap - | err 0.96, sd 0.27 to 0.33, gap - | err 0.97, sd 0.30 to 0.31, gap - |
| bimodal | m-svi | err 0.97, sd 0.29 to 0.31, gap - | err 0.98, sd 0.26 to 0.26, gap - | err 0.96, sd 0.28 to 0.30, gap - |
| bimodal | mixture | err 0.03, sd 0.99 to 1.00, gap - | err 0.03, sd 0.98 to 0.98, gap - | err 0.01, sd 0.99 to 1.00, gap - |
| bimodal | mvn | err 0.96, sd 0.30 to 0.31, gap - | err 0.97, sd 0.26 to 0.26, gap - | err 0.96, sd 0.29 to 0.30, gap - |
| bimodal | n-stl | err 0.95, sd 0.32 to 0.32, gap - | err 0.95, sd 0.31 to 0.31, gap - | err 0.96, sd 0.31 to 0.32, gap - |
| bimodal | tuned | err 0.95, sd 0.29 to 0.31, gap - | err 0.97, sd 0.26 to 0.26, gap - | err 0.96, sd 0.28 to 0.30, gap - |
| eight-schools-centred | default | err 0.90, sd 0.28 to 0.72, gap -3.1 | err 1.28, sd 0.24 to 0.61, gap -3.6 | err 0.91, sd 0.31 to 0.71, gap -3.1 |
| eight-schools-centred | m-svi | err 1.04, sd 0.39 to 1.00, gap -2.7 | err 1.00, sd 0.26 to 0.65, gap -2.9 | err 0.79, sd 0.49 to 1.10, gap -1.9 |
| eight-schools-centred | mixture | err 0.63, sd 0.52 to 1.19, gap -2.3 | err 0.95, sd 0.50 to 1.24, gap -2.2 | err 0.63, sd 0.50 to 1.29, gap -2.4 |
| eight-schools-centred | mvn | err 1.00, sd 0.30 to 0.99, gap -2.2 | err 0.41, sd 0.40 to 1.09, gap -1.6 | err 0.24, sd 0.35 to 1.08, gap -1.6 |
| eight-schools-centred | n-stl | err 0.83, sd 0.47 to 1.02, gap -2.2 | err 0.97, sd 0.52 to 1.11, gap -2.3 | err 0.44, sd 0.37 to 0.92, gap -2.3 |
| eight-schools-centred | tuned | err 0.87, sd 0.45 to 1.13, gap -2.2 | err 0.97, sd 0.45 to 1.11, gap -2.4 | err 0.80, sd 0.49 to 1.11, gap -2.2 |
| eight-schools-non-centred | default | err 0.19, sd 0.79 to 0.93, gap -0.4 | err 0.27, sd 0.66 to 1.00, gap -0.3 | err 0.15, sd 0.85 to 0.89, gap -0.3 |
| eight-schools-non-centred | m-svi | err 0.29, sd 0.66 to 0.88, gap -1.3 | err 0.18, sd 0.79 to 0.80, gap -0.6 | err 0.05, sd 0.89 to 1.18, gap -0.6 |
| eight-schools-non-centred | mixture | err 0.17, sd 0.80 to 0.88, gap 0.3 | err 0.26, sd 0.60 to 0.79, gap 0.2 | err 0.19, sd 0.86 to 0.90, gap 0.3 |
| eight-schools-non-centred | mvn | err 0.17, sd 0.79 to 0.90, gap -0.7 | err 0.24, sd 0.64 to 0.82, gap -0.7 | err 0.15, sd 0.89 to 0.90, gap -0.5 |
| eight-schools-non-centred | n-stl | err 0.15, sd 0.72 to 0.94, gap -0.4 | err 0.22, sd 0.75 to 0.94, gap -0.4 | err 0.18, sd 0.94 to 1.17, gap -0.3 |
| eight-schools-non-centred | tuned | err 0.29, sd 0.65 to 0.88, gap -0.5 | err 0.19, sd 0.79 to 0.80, gap -0.5 | err 0.05, sd 0.89 to 1.18, gap -0.5 |
| gaussian-mixture-ordered | default | err 0.05, sd 0.63 to 1.36, gap -0.5 | err 1.11, sd 0.67 to 1.19, gap -0.6 | err 0.13, sd 0.59 to 1.21, gap -0.6 |
| gaussian-mixture-ordered | m-svi | err 0.09, sd 0.63 to 1.32, gap -0.5 | err 0.17, sd 0.57 to 1.13, gap -0.8 | err 0.38, sd 0.60 to 1.21, gap 0.9 |
| gaussian-mixture-ordered | mixture | err 0.08, sd 0.65 to 1.33, gap -0.6 | err 0.15, sd 0.57 to 1.17, gap -0.0 | err 0.36, sd 0.61 to 1.25, gap -0.5 |
| gaussian-mixture-ordered | mvn | err 0.14, sd 0.94 to 1.03, gap -0.3 | err 0.40, sd 0.89 to 0.92, gap -0.3 | err 0.42, sd 1.02 to 1.75, gap -0.2 |
| gaussian-mixture-ordered | n-stl | err 0.14, sd 0.67 to 1.36, gap -0.6 | err 0.16, sd 0.65 to 1.29, gap -0.5 | err 0.35, sd 0.65 to 1.30, gap -0.5 |
| gaussian-mixture-ordered | tuned | err 0.09, sd 0.63 to 1.32, gap -0.6 | err 0.18, sd 0.56 to 1.13, gap -0.7 | err 0.39, sd 0.60 to 1.22, gap -0.5 |
| gaussian-process-regression | default | err 9.49, sd 0.17 to 0.45, gap -241.2 | err 2.33, sd 0.17 to 1.38, gap -7.9 | err 8.44, sd 0.06 to 0.43, gap -1e+03 |
| gaussian-process-regression | m-svi | err 2.24, sd 0.13 to 1.34, gap -8.2 | err 9.97, sd 0.11 to 0.43, gap -82.1 | err 9.85, sd 0.13 to 0.47, gap -135.8 |
| gaussian-process-regression | mixture | err 2.18, sd 0.63 to 3.86, gap -27.6 | err 4.32, sd 0.21 to 5.14, gap -52.7 | err 2.12, sd 0.35 to 3.49, gap -41.0 |
| gaussian-process-regression | mvn | err 10.62, sd 0.20 to 2.27, gap -130.1 | err 11.92, sd 0.12 to 3.78, gap -180.9 | err 8.61, sd 0.12 to 2.12, gap -94.4 |
| gaussian-process-regression | n-stl | err 7.51, sd 0.15 to 0.50, gap -91.5 | err 2.50, sd 0.10 to 1.20, gap -8.0 | err 8.92, sd 0.03 to 0.21, gap -135.3 |
| gaussian-process-regression | tuned | err 7.51, sd 0.15 to 0.50, gap -91.5 | err 2.50, sd 0.09 to 1.42, gap -8.2 | err 8.93, sd 0.03 to 0.21, gap -135.5 |
| logistic-regression | default | err 0.06, sd 0.93 to 1.04, gap -0.1 | err 0.18, sd 0.81 to 1.02, gap -0.1 | err 0.10, sd 0.92 to 0.96, gap -0.1 |
| logistic-regression | m-svi | err 0.02, sd 0.91 to 0.91, gap 0.0 | err 0.24, sd 0.80 to 0.90, gap -0.3 | err 0.22, sd 0.88 to 1.11, gap 0.7 |
| logistic-regression | mixture | err 0.03, sd 0.88 to 0.92, gap 0.5 | err 0.24, sd 0.80 to 0.91, gap 0.6 | err 0.23, sd 0.84 to 1.12, gap 0.6 |
| logistic-regression | mvn | err 0.04, sd 0.92 to 0.93, gap -0.2 | err 0.24, sd 0.82 to 1.00, gap -0.2 | err 0.17, sd 0.93 to 1.10, gap -0.2 |
| logistic-regression | n-stl | err 0.07, sd 0.99 to 1.01, gap -0.1 | err 0.13, sd 0.98 to 1.01, gap -0.1 | err 0.06, sd 0.96 to 0.98, gap -0.0 |
| logistic-regression | tuned | err 0.03, sd 0.90 to 0.91, gap -0.2 | err 0.24, sd 0.80 to 0.90, gap -0.1 | err 0.21, sd 0.88 to 1.11, gap -0.1 |
| normal-normal | default | err 0.00, sd 0.96 to 0.96, gap -0.0 | err 0.09, sd 1.05 to 1.05, gap -0.0 | err 0.00, sd 0.92 to 0.92, gap -0.0 |
| normal-normal | m-svi | err 0.02, sd 0.94 to 0.94, gap 0.0 | err 0.12, sd 0.83 to 0.83, gap -0.1 | err 0.19, sd 0.92 to 0.92, gap 0.3 |
| normal-normal | mixture | err 0.00, sd 0.94 to 0.94, gap 0.7 | err 0.12, sd 0.82 to 0.82, gap 0.7 | err 0.20, sd 0.94 to 0.94, gap 0.7 |
| normal-normal | mvn | err 0.03, sd 0.94 to 0.94, gap -0.0 | err 0.14, sd 0.83 to 0.83, gap -0.0 | err 0.20, sd 0.95 to 0.95, gap -0.0 |
| normal-normal | n-stl | err 0.01, sd 1.01 to 1.01, gap -0.0 | err 0.01, sd 1.00 to 1.00, gap -0.0 | err 0.01, sd 0.97 to 0.97, gap -0.0 |
| normal-normal | tuned | err 0.04, sd 0.94 to 0.94, gap -0.0 | err 0.11, sd 0.83 to 0.83, gap -0.0 | err 0.19, sd 0.92 to 0.92, gap -0.0 |
| radon | default | err 0.40, sd 0.61 to 1.06, gap -1.3 | err 0.37, sd 0.58 to 0.96, gap -1.1 | err 0.47, sd 0.61 to 1.02, gap -1.3 |
| radon | m-svi | err 0.32, sd 0.64 to 0.99, gap -0.8 | err 0.37, sd 0.61 to 0.94, gap -0.6 | err 0.65, sd 0.66 to 1.07, gap -1.1 |
| radon | mixture | err 0.43, sd 0.54 to 1.41, gap -3.7 | err 0.71, sd 0.57 to 0.92, gap -1.4 | err 0.49, sd 0.68 to 1.27, gap -1.5 |
| radon | mvn | err 0.43, sd 0.57 to 1.18, gap -2.3 | err 0.65, sd 0.78 to 1.22, gap -1.5 | err 0.71, sd 0.86 to 1.64, gap -2.4 |
| radon | n-stl | err 0.38, sd 0.64 to 1.00, gap -1.3 | err 0.38, sd 0.57 to 0.98, gap -1.4 | err 0.31, sd 0.65 to 0.97, gap -1.3 |
| radon | tuned | err 0.39, sd 0.60 to 0.99, gap -1.5 | err 0.43, sd 0.62 to 0.95, gap -1.6 | err 0.63, sd 0.66 to 1.07, gap -1.6 |

The same configuration at different seeds differs by up to a factor of 3.5 in the mean error of the GP regression (`tuned`: 7.5, 2.5 and 8.9 at seeds 0, 1 and 2; the ELBO gaps -91.5, -8.2 and -135.5), and the `m-svi` method, which is the same configuration as `tuned`, gives 2.2, 10.0 and 9.9. On the centred eight schools `mvn` gives 1.00, 0.41 and 0.24. There is no restart, no multi-start and no signal that a start was poor.

**Reproducibility.** `normal-normal` with `default`, `mvn` and `m-svi` at seed 0 was run twice in separate processes; the final ELBO, the mean error and the sd ratio agree to every printed digit (for example `-23.960280796759278`), so a seeded run is bitwise repeatable on one machine. Agreement across machines was not tested.

### 5.6 VMP against SVI's mean field and EP

VMP over the 102 atoms (`vmpcov.ts`, `vmpCoverage({ accuracy: true })`, 90 seconds): 92 atoms run, 90 to a fixed point (`product` and `chain-persistence-grid` do not settle), 10 are refused (3 by a hard comparison `greater-than`: `ordered-pair`, `ordered-means`, `mixture-components-learned`; 3 by an opaque custom function: the three GP kernel atoms; 1 by the Weibull with a random shape; 2 by `mvn-sd-corr`; 1 by the ordinal cut points). Of the 91 atoms with an accuracy measured, 86 have the largest mean error within 1 reference sd, 5 are above 2 (`spike-and-slab-learned` 77,413, `clutter-learned` 17.1, `clutter` 5.7, `spike-and-slab-marginal-learned` 2.3, `chain-persistence-grid` 2.1), 39 have a smallest sd ratio below 0.8 and 13 below 0.5. The ones with sd ratios of 0.02 to 0.06 are the mixtures and the clutter atoms (`clutter-learned` 0.023, `mixture-components` 0.029, `gate-random` 0.029, `spike-and-slab-learned` 0.029), which the `variational-rules` gap names ("the mean field settles on the optimum that explains everything as clutter or as the spike").

On the benchmark models (`m-vmp` against the `tuned` mean-field SVI and EP, seed 0, same quantities):

| model | VMP: mean error, sd ratio | SVI mean-field (`tuned`): mean error, sd ratio | EP: mean error, sd ratio |
| --- | --- | --- | --- |
| beta-bernoulli | 0.01, 0.99 to 0.99 | 0.00, 0.95 to 0.95 | 0.01, 0.99 to 0.99 |
| normal-normal | 0.01, 1.01 to 1.01 | 0.04, 0.94 to 0.94 | 0.01, 1.01 to 1.01 |
| gamma-poisson | 0.01, 1.00 to 1.00 | 0.20, 0.92 to 0.92 | 0.01, 1.00 to 1.00 |
| logistic-regression | 0.14, 0.78 to 0.88 | 0.03, 0.90 to 0.91 | 0.01, 0.97 to 1.01 |
| probit-regression | 0.20, 0.49 to 0.66 | 0.18, 0.90 to 0.92 | 0.01, 0.98 to 1.02 |
| poisson-regression | 3.14, 0.34 to 0.36 | 0.08, 0.37 to 0.46 | 0.02, 0.99 to 1.01 |
| negative-binomial-regression | 0.12, 0.42 to 0.96 | 0.22, 0.39 to 1.02 | 0.02, 0.99 to 1.01 |
| eight-schools-centred | 0.53, 0.04 to 0.96 | 0.87, 0.45 to 1.13 | 0.03, 0.96 to 1.03 |
| eight-schools-non-centred | 0.57, 0.04 to 0.96 | 0.29, 0.65 to 0.88 | 0.07, 0.96 to 1.05 |
| gaussian-mixture-ordered | refused: a hard comparison has no variational rule | 0.09, 0.63 to 1.32 | 0.00, 0.98 to 0.99 |
| funnel-centred | 0.03, 0.98 to 1.01 | 0.11, 0.10 to 0.15 | 0.03, 0.98 to 1.01 |
| funnel-non-centred | 0.03, 0.99 to 1.01 | 0.03, 0.94 to 0.94 | 0.03, 0.99 to 1.01 |
| banana | 1.52, 0.11 to 0.33 | 0.47, 0.32 to 0.48 | 0.02, 0.99 to 1.01 |
| bimodal | 0.01, 0.31 to 0.32 | 0.95, 0.29 to 0.31 | 0.02, 0.99 to 1.00 |
| radon | 53.75, 0.00 to 4.22 | 0.39, 0.60 to 0.99 | 0.14, 0.90 to 1.27 |
| trueskill-three-players | 0.14, 0.45 to 0.49 | 0.02, 0.70 to 0.78 | 0.01, 0.99 to 1.02 |
| ar1-state-space | 0.03, 0.83 to 0.91 | 0.16, 0.69 to 0.97 | 0.03, 0.99 to 1.02 |
| stochastic-volatility | 0.15, 0.31 to 0.49 | 0.27, 0.29 to 0.55 | 0.03, 0.99 to 1.01 |
| gaussian-hmm | 0.68, 0.39 to 0.99 | -, - to - | 0.04, 0.63 to 1.02 |
| gaussian-process-regression | refused: a custom function is opaque | 7.51, 0.15 to 0.50 | refused: a custom function is opaque |
| gaussian-process-non-centred | refused: a custom function is opaque | 0.85, 0.29 to 1.66 | refused: a custom function is opaque |
| lda-lite | 0.83, 0.10 to 0.93 | 0.56, 0.62 to 1.03 | 0.26, 0.57 to 1.15 |
| bayesian-neural-network | 3.03, 0.30 to 1.81 | 1.52, 0.24 to 1.47 | refused: the units of a network layer |
| item-response-scoring | 0.06, 0.82 to 0.94 | 0.20, 0.88 to 1.17 | 0.03, 0.98 to 1.01 |
| stick-breaking-mixture | 0.12, 0.59 to 0.81 | 0.10, 0.85 to 0.91 | 0.09, 0.90 to 0.95 |
| clutter-problem | 2.73, 4.37 to 4.37 | 1.54, 0.20 to 0.20 | 0.60, 0.29 to 0.29 |

VMP and the SVI mean field agree in kind (both under-disperse) and each is better on some models: VMP is exact on the conjugate ones, where SVI is within 0.2; SVI is better on Poisson regression (mean error 0.08 against 3.14), the banana (0.47 against 1.52), radon (0.39 against 53.75) and the clutter problem (1.54 against 2.73); VMP is better on the bimodal density (0.01 against 0.95, mean error only; both have an sd ratio of 0.3) and runs in 0.02 to 6 seconds, against a median of 1.05 for the `tuned` SVI run (0.4 to 10). EP has a mean error of 0.15 or less on every model it runs except `lda-lite` (0.26) and the clutter problem (0.60).

### 5.7 What could not be measured

- **The optimiser's error apart from the family's limit.** The truth gives the log evidence, not the best ELBO a family can reach, so the ELBO gap mixes the two. Only where the family contains the posterior (normal-normal) does the gap isolate the optimiser.
- **Performance at scale.** No model above 30 latent dimensions and 20,000 observations was run; no measure of the cost of a particle loop against a vectorised one.
- **Other machines.** Seconds were measured on one machine under shared load; cross-machine agreement of the numbers was not tested.
- **Amortised guides, the `svi-renyi` method through the method convention, `svi-trace-graph` and `svi-trace-enum` on models with non-reparameterised sites and a hand-written guide** (the benchmark models have only reparameterised continuous guide sites, so the two reduce to `traceElbo`: the `n-graph`, `n-enum`, `m-trace-graph`, `m-trace-enum` rows equal `tuned` and `m-svi`, to every digit). Their own tests cover the discrete cases.
- **Posterior predictive quality and calibration** (SBC over several models): only the existing SBC campaign on one 1-D model was read.
- **Gradient variance** of each estimator (`gradientMoments`), only through the library's own tests.
- **The Laplace, Pathfinder and natural-gradient methods under their own best knobs.** They were run at the settings of the committed plans; the failures above may have a knob that avoids them (the natural-gradient rate `rate0 = 1`, for example).
- **`gaussian-mixture`** across the grid: only the one run of `mixq.ts` on the sorted summaries (section 5.2).
- **The Bayesian neural network beyond the five function values**, because the weights are not identifiable.
- **Pages.** The pocs and showcase pages were read, not run.

### 5.8 The complete grid

All 33 configurations at seed 0, on 26 models (`gaussian-mixture` is left out; the matrices name the models by the short names below). `REF` means the run refused or threw, `DIV` that the library flagged divergence, `-` that the number does not exist (no log evidence, or a method without an ELBO trace), `.` that the run was not made. For `probit`, `neg-bin`, `beta-bern`, `trueskill`, `ar1`, `hmm`, `lda`, `stick` and `gp-nc` only 8 configurations were run (`default`, `tuned`, `n-stl`, `mvn`, `m-svi`, `m-pathfinder`, `m-vmp`, `m-ep`).

Short names: `norm-norm` normal-normal, `gam-pois` gamma-Poisson, `beta-bern` beta-Bernoulli, `logistic`, `probit`, `poisson`, `neg-bin` negative-binomial regression, `8sch-c`, `8sch-nc` eight schools, `mix-ord` ordered mixture, `funnel-c`, `funnel-nc`, `banana`, `bimodal`, `radon`, `trueskill`, `ar1`, `stoch-vol`, `hmm`, `gp-reg`, `gp-nc` GP regression centred and non-centred, `lda`, `bnn`, `irt`, `stick` stick-breaking mixture, `clutter`.

**Largest absolute error of a posterior mean, in reference standard deviations.**

| run | beta-bern | norm-norm | gam-pois | logistic | probit | poisson | neg-bin | 8sch-c | 8sch-nc | mix-ord | funnel-c | funnel-nc | banana | bimodal | radon | trueskill | ar1 | stoch-vol | hmm | gp-reg | gp-nc | lda | bnn | irt | stick | clutter |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.01 | 0.00 | 0.15 | 0.06 | 0.04 | 1.42 | 0.16 | 0.90 | 0.19 | 0.05 | 0.14 | 0.00 | 0.49 | 0.95 | 0.40 | 0.03 | 0.24 | 0.48 | - | 9.49 | 2.78 | 0.53 | 1.61 | 0.12 | 0.08 | 1.54 |
| tuned | 0.00 | 0.04 | 0.20 | 0.03 | 0.18 | 0.08 | 0.22 | 0.87 | 0.29 | 0.09 | 0.11 | 0.03 | 0.47 | 0.95 | 0.39 | 0.02 | 0.16 | 0.27 | - | 7.51 | 0.85 | 0.56 | 1.52 | 0.20 | 0.10 | 1.54 |
| n-stl | 0.03 | 0.01 | 0.09 | 0.07 | 0.05 | 0.02 | 0.27 | 0.83 | 0.15 | 0.14 | 0.06 | 0.01 | 0.48 | 0.95 | 0.38 | 0.13 | 0.17 | 0.45 | - | 7.51 | 0.74 | 0.45 | 1.51 | 0.07 | 0.09 | 1.54 |
| mvn | 0.00 | 0.03 | 0.20 | 0.04 | 0.09 | 0.04 | 0.08 | 1.00 | 0.17 | 0.14 | 0.45 | 0.02 | 0.49 | 0.96 | 0.43 | 0.07 | 0.13 | 0.41 | REF | 10.62 | 0.36 | 0.20 | 1.72 | 0.18 | 0.08 | 1.54 |
| m-svi | 0.01 | 0.02 | 0.19 | 0.02 | 0.16 | 0.15 | 0.10 | 1.04 | 0.29 | 0.09 | 0.10 | 0.03 | 0.47 | 0.97 | 0.32 | 0.02 | 0.21 | 0.35 | REF | 2.24 | 0.88 | 0.56 | 1.53 | 0.21 | 0.10 | 1.54 |
| m-pathfinder | 0.01 | 0.00 | 0.03 | 0.05 | 0.03 | 0.07 | 0.02 | 1.10 | 0.57 | 0.02 | 0.23 | 0.04 | 0.22 | 0.01 | 0.12 | 0.04 | 0.04 | 0.47 | REF | 2.67 | 0.60 | 0.31 | 0.36 | 0.05 | 0.05 | 0.01 |
| m-vmp | 0.01 | 0.01 | 0.01 | 0.14 | 0.20 | 3.14 | 0.12 | 0.53 | 0.57 | REF | 0.03 | 0.03 | 1.52 | 0.01 | 53.75 | 0.14 | 0.03 | 0.15 | 0.68 | REF | REF | 0.83 | 3.03 | 0.06 | 0.12 | 2.73 |
| m-ep | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 | 0.02 | 0.03 | 0.07 | 0.00 | 0.03 | 0.03 | 0.02 | 0.02 | 0.14 | 0.01 | 0.03 | 0.03 | 0.04 | REF | REF | 0.26 | REF | 0.03 | 0.09 | 0.60 |
| n-meanfield | . | 0.04 | 0.20 | 0.03 | . | 0.08 | . | 0.93 | 0.24 | 8.04 | 0.00 | 0.01 | 0.49 | 0.09 | 0.38 | . | . | 0.26 | . | 7.51 | . | . | 1.52 | 0.14 | . | 1.13 |
| n-iwae | . | 0.31 | 0.82 | 0.49 | . | 0.10 | . | 0.42 | 0.35 | 0.44 | 0.13 | 0.03 | 0.24 | 0.87 | 0.72 | . | . | 0.35 | . | 8.24 | . | . | 1.31 | 0.55 | . | 0.16 |
| n-dreg | . | 0.01 | 0.00 | 0.05 | . | 0.03 | . | 0.63 | 0.33 | 0.58 | 0.11 | 0.07 | 0.23 | 0.95 | 0.62 | . | . | 1.06 | . | 8.24 | . | . | 2.01 | 0.03 | . | 1.54 |
| n-renyi | . | 0.08 | 0.17 | 0.09 | . | 0.10 | . | 0.75 | 0.29 | 0.80 | 0.08 | 0.01 | 0.45 | 0.96 | 0.55 | . | . | 0.56 | . | 7.93 | . | . | 2.50 | 0.35 | . | 1.56 |
| n-graph | . | 0.04 | 0.20 | 0.03 | . | 0.08 | . | 0.87 | 0.29 | 0.09 | 0.11 | 0.03 | 0.47 | 0.95 | 0.39 | . | . | 0.27 | . | 7.51 | . | . | 1.52 | 0.20 | . | 1.54 |
| n-enum | . | 0.04 | 0.20 | 0.03 | . | 0.08 | . | 0.87 | 0.29 | 0.09 | 0.11 | 0.03 | 0.47 | 0.95 | 0.39 | . | . | 0.27 | . | 7.51 | . | . | 1.52 | 0.20 | . | 1.54 |
| delta | . | 0.00 | 0.14 | 0.25 | . | 0.04 | . | 1.11 | 1.07 | 0.05 | 3.85 | 0.00 | 0.67 | 0.95 | 1.80 | . | . | 0.19 | . | 7.59 | . | . | 0.13 | 0.12 | . | 1.54 |
| mvn-stl | . | 0.00 | 0.09 | 0.09 | . | 0.03 | . | 1.08 | 0.66 | 0.36 | 0.44 | 0.46 | 0.49 | 0.96 | 8.07 | . | . | 6.86 | . | 10.62 | . | . | 1.62 | 2.72 | . | 1.54 |
| lowrank | . | 0.34 | 0.06 | 0.29 | . | 0.17 | . | 1.02 | 0.40 | 0.28 | 0.33 | 0.16 | 0.52 | 0.95 | 1.33 | . | . | 0.20 | . | 11.70 | . | . | 1.53 | 0.28 | . | 1.56 |
| iaf | . | 0.00 | 0.05 | 0.07 | . | 0.09 | . | 0.24 | 0.18 | 0.05 | 0.03 | 0.04 | 0.45 | 0.96 | 0.22 | . | . | 0.36 | . | 8.05 | . | . | 0.73 | 0.10 | . | 1.54 |
| planar | . | 0.00 | 0.03 | 0.11 | . | 0.07 | . | 0.31 | 0.10 | 0.38 | 0.09 | 0.01 | 0.36 | 0.21 | 0.20 | . | . | 0.18 | . | 10.15 | . | . | 1.47 | 0.08 | . | 1.53 |
| coupling | . | REF | REF | 0.06 | . | 0.18 | . | DIV | DIV | 0.14 | 6.34 | 1e+04 | 0.48 | 0.95 | 1e+28 | . | . | DIV | . | 8.38 | . | . | 1.25 | 9e+09 | . | REF |
| structured | . | 0.00 | 0.04 | 0.04 | . | 0.04 | . | 1.14 | 0.13 | 0.13 | 0.10 | 0.02 | 0.50 | 0.96 | 0.31 | . | . | 0.03 | . | 10.42 | . | . | 1.51 | 0.05 | . | 1.54 |
| mixture | . | 0.00 | 0.17 | 0.03 | . | 0.02 | . | 0.63 | 0.17 | 0.08 | 0.01 | 0.06 | 0.48 | 0.03 | 0.43 | . | . | 0.31 | . | 2.18 | . | . | 1.42 | 0.18 | . | 1.54 |
| n-sgd | . | 0.04 | 0.03 | 0.06 | . | REF | . | 1.09 | 0.24 | 7.19 | 0.33 | 0.08 | 0.51 | 0.95 | 0.47 | . | . | 0.35 | . | REF | . | . | REF | 0.07 | . | 1.55 |
| n-rmsprop | . | 0.03 | 0.07 | 0.03 | . | 0.05 | . | 0.70 | 0.26 | 0.23 | 0.14 | 0.01 | 0.50 | 0.95 | 0.36 | . | . | 0.24 | . | 6.15 | . | . | 1.62 | 0.07 | . | 1.55 |
| n-adagrad | . | 0.01 | 0.04 | 0.07 | . | 2.04 | . | 0.99 | 0.21 | 0.05 | 0.21 | 0.01 | 0.41 | 0.94 | 0.34 | . | . | 1.00 | . | 10.02 | . | . | 1.66 | 0.07 | . | 1.54 |
| n-advi | . | 0.01 | 0.03 | 0.08 | . | 0.04 | . | 1.21 | 0.54 | 0.05 | 0.36 | 0.21 | 0.84 | 0.94 | 0.33 | . | . | 0.66 | . | 2.06 | . | . | 1.65 | 0.05 | . | 1.55 |
| mvn-laplace | . | 0.00 | 0.02 | 0.15 | . | 0.10 | . | REF | 0.21 | 0.12 | 7.13 | 0.02 | 0.56 | 0.96 | 6.49 | . | . | 3.09 | . | 18.53 | . | . | 1.14 | 0.13 | . | 1.55 |
| m-natural | . | 0.02 | 1e+16 | 0.01 | . | 253.40 | . | 0.94 | 0.27 | 3e+05 | 0.07 | 0.02 | 0.53 | 0.96 | 2e+04 | . | . | REF | . | 2e+07 | . | . | 4e+06 | 0.06 | . | 1.55 |
| m-natural-full | . | 0.02 | 0.02 | 0.03 | . | 121.68 | . | 0.09 | 0.15 | 6e+08 | 0.16 | 0.01 | 0.52 | 0.96 | 3e+08 | . | . | 0.04 | . | 1.83 | . | . | 1e+05 | 0.07 | . | 0.60 |
| m-conjnat | . | 0.01 | 0.01 | REF | . | REF | . | REF | REF | REF | REF | REF | REF | REF | REF | . | . | REF | . | REF | . | . | REF | REF | . | REF |
| m-laplace | . | 0.00 | 0.08 | 0.25 | . | 0.06 | . | 1.85 | 12.33 | 0.09 | 13.33 | 0.02 | 0.68 | 0.96 | 35.19 | . | . | 0.19 | . | 0.60 | . | . | 0.38 | 0.13 | . | 1.54 |
| m-trace-enum | . | 0.02 | 0.19 | 0.02 | . | 0.15 | . | 1.04 | 0.29 | 0.09 | 0.10 | 0.03 | 0.47 | 0.97 | 0.32 | . | . | 0.35 | . | 2.24 | . | . | 1.53 | 0.21 | . | 1.54 |
| m-trace-graph | . | 0.02 | 0.19 | 0.02 | . | 0.15 | . | 1.04 | 0.29 | 0.09 | 0.10 | 0.03 | 0.47 | 0.97 | 0.32 | . | . | 0.35 | . | 2.24 | . | . | 1.53 | 0.21 | . | 1.54 |

**Median ratio of the guide standard deviation to the reference.**

| run | beta-bern | norm-norm | gam-pois | logistic | probit | poisson | neg-bin | 8sch-c | 8sch-nc | mix-ord | funnel-c | funnel-nc | banana | bimodal | radon | trueskill | ar1 | stoch-vol | hmm | gp-reg | gp-nc | lda | bnn | irt | stick | clutter |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.98 | 0.96 | 1.00 | 1.03 | 1.04 | 0.90 | 0.42 | 0.65 | 0.93 | 1.36 | 0.08 | 0.97 | 0.43 | 0.35 | 0.75 | 0.79 | 0.84 | 0.43 | - | 0.30 | 1.07 | 0.85 | 0.43 | 1.03 | 0.93 | 0.21 |
| tuned | 0.95 | 0.94 | 0.92 | 0.91 | 0.92 | 0.46 | 0.41 | 0.97 | 0.88 | 1.32 | 0.12 | 0.94 | 0.48 | 0.31 | 0.77 | 0.71 | 0.84 | 0.41 | - | 0.25 | 1.38 | 0.85 | 0.67 | 0.98 | 0.86 | 0.20 |
| n-stl | 1.00 | 1.01 | 0.97 | 1.01 | 1.00 | 0.46 | 0.44 | 0.92 | 0.94 | 1.36 | 0.11 | 1.01 | 0.49 | 0.32 | 0.83 | 0.67 | 0.87 | 0.42 | - | 0.25 | 1.37 | 0.82 | 0.65 | 0.99 | 0.96 | 0.23 |
| mvn | 0.95 | 0.94 | 0.92 | 0.93 | 0.94 | 1.28 | 0.89 | 0.87 | 0.90 | 1.03 | 0.21 | 0.93 | 0.46 | 0.31 | 0.99 | 0.93 | 1.11 | 1.09 | REF | 1.41 | 1.06 | 0.96 | 0.93 | 1.07 | 0.97 | 0.20 |
| m-svi | 0.95 | 0.94 | 0.92 | 0.91 | 0.92 | 0.34 | 0.42 | 0.85 | 0.88 | 1.32 | 0.12 | 0.94 | 0.48 | 0.31 | 0.81 | 0.72 | 0.84 | 0.41 | REF | 1.04 | 1.38 | 0.85 | 0.72 | 0.97 | 0.86 | 0.20 |
| m-pathfinder | 1.00 | 1.02 | 1.01 | 0.95 | 1.00 | 1.03 | 0.99 | 0.17 | 0.84 | 1.01 | 0.10 | 0.98 | 0.86 | 0.99 | 0.97 | 0.99 | 0.99 | 0.96 | REF | 1.09 | 0.93 | 0.95 | 0.71 | 1.01 | 0.94 | 1.00 |
| m-vmp | 0.99 | 1.01 | 1.00 | 0.83 | 0.60 | 0.36 | 0.43 | 0.66 | 0.65 | REF | 1.00 | 1.00 | 0.33 | 0.32 | 2.80 | 0.49 | 0.86 | 0.44 | 0.69 | REF | REF | 0.28 | 0.37 | 0.91 | 0.63 | 4.37 |
| m-ep | 0.99 | 1.01 | 1.00 | 0.99 | 0.99 | 1.01 | 1.01 | 1.02 | 1.02 | 0.99 | 1.00 | 1.00 | 1.01 | 1.00 | 0.95 | 0.99 | 1.01 | 0.99 | 1.00 | REF | REF | 1.00 | REF | 1.00 | 0.90 | 0.29 |
| n-meanfield | . | 0.94 | 0.92 | 0.91 | . | 0.46 | . | 0.93 | 0.88 | 1.24 | 0.10 | 1.01 | 0.46 | 0.32 | 0.78 | . | . | 0.42 | . | 0.25 | . | . | 0.66 | 1.00 | . | 0.16 |
| n-iwae | . | 1.12 | 1.10 | 1.27 | . | 1.50 | . | 1.06 | 1.06 | 2.18 | 0.15 | 1.02 | 0.80 | 0.42 | 0.98 | . | . | 0.48 | . | 0.34 | . | . | 1.16 | 1.03 | . | 0.96 |
| n-dreg | . | 1.01 | 1.02 | 1.00 | . | 1.47 | . | 1.00 | 2.51 | 2.19 | 0.13 | 1.01 | 0.97 | 0.32 | 1.00 | . | . | 0.47 | . | 0.34 | . | . | 1.08 | 1.01 | . | 0.22 |
| n-renyi | . | 0.96 | 0.93 | 0.93 | . | 1.12 | . | 0.97 | 0.88 | 1.49 | 0.14 | 0.96 | 0.53 | 0.31 | 0.88 | . | . | 0.45 | . | 0.33 | . | . | 1.03 | 1.04 | . | 0.20 |
| n-graph | . | 0.94 | 0.92 | 0.91 | . | 0.46 | . | 0.97 | 0.88 | 1.32 | 0.12 | 0.94 | 0.48 | 0.31 | 0.77 | . | . | 0.41 | . | 0.25 | . | . | 0.67 | 0.98 | . | 0.20 |
| n-enum | . | 0.94 | 0.92 | 0.91 | . | 0.46 | . | 0.97 | 0.88 | 1.32 | 0.12 | 0.94 | 0.48 | 0.31 | 0.77 | . | . | 0.41 | . | 0.25 | . | . | 0.67 | 0.98 | . | 0.20 |
| delta | . | 0.00 | 0.00 | 0.00 | . | 0.00 | . | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | . | . | 0.00 | . | 0.00 | . | . | 0.00 | 0.00 | . | 0.00 |
| mvn-stl | . | 1.01 | 0.96 | 0.98 | . | 1.03 | . | 0.16 | 1.00 | 1.04 | 0.19 | 1.00 | 0.47 | 0.32 | 1.02 | . | . | 1.69 | . | 1.40 | . | . | 0.91 | 0.99 | . | 0.23 |
| lowrank | . | 0.92 | 0.95 | 1.01 | . | 1.35 | . | 0.71 | 0.89 | 1.13 | 0.19 | 0.90 | 0.54 | 0.35 | 1.10 | . | . | 0.97 | . | 1.15 | . | . | 1.01 | 1.02 | . | 0.22 |
| iaf | . | 1.01 | 1.02 | 0.98 | . | 1.03 | . | 0.93 | 0.89 | 1.01 | 0.18 | 0.99 | 0.66 | 0.32 | 0.97 | . | . | 0.70 | . | 1.02 | . | . | 0.63 | 0.99 | . | 0.22 |
| planar | . | 1.02 | 1.01 | 0.97 | . | 0.92 | . | 0.60 | 1.00 | 1.00 | 0.09 | 1.01 | 0.66 | 0.98 | 0.91 | . | . | 0.50 | . | 0.23 | . | . | 0.68 | 1.01 | . | 0.22 |
| coupling | . | REF | REF | 0.96 | . | 0.98 | . | DIV | DIV | 1.01 | 2.56 | 4e+05 | 0.49 | 0.32 | 526.81 | . | . | DIV | . | 0.19 | . | . | 0.93 | 2e+09 | . | REF |
| structured | . | 1.01 | 1.00 | 0.98 | . | 1.01 | . | 0.75 | 0.97 | 0.99 | 0.12 | 1.00 | 0.48 | 0.32 | 0.89 | . | . | 0.99 | . | 0.80 | . | . | 0.71 | 1.00 | . | 0.22 |
| mixture | . | 0.94 | 0.92 | 0.92 | . | 0.41 | . | 0.99 | 0.88 | 1.33 | 0.10 | 0.93 | 0.46 | 1.00 | 1.00 | . | . | 0.42 | . | 1.83 | . | . | 0.81 | 0.99 | . | 0.20 |
| n-sgd | . | 0.98 | 0.98 | 0.94 | . | REF | . | 0.63 | 0.93 | 1.91 | 0.06 | 0.98 | 0.48 | 0.31 | 0.82 | . | . | 0.43 | . | REF | . | . | REF | 0.99 | . | 0.21 |
| n-rmsprop | . | 0.97 | 0.97 | 0.93 | . | 0.34 | . | 0.82 | 0.91 | 1.28 | 0.08 | 0.97 | 0.49 | 0.31 | 0.83 | . | . | 0.43 | . | 0.29 | . | . | 0.44 | 0.99 | . | 0.21 |
| n-adagrad | . | 1.01 | 1.02 | 0.97 | . | 1.02 | . | 0.39 | 0.96 | 1.31 | 0.07 | 1.01 | 0.44 | 0.32 | 0.81 | . | . | 0.44 | . | 0.25 | . | . | 0.40 | 1.00 | . | 0.22 |
| n-advi | . | 1.03 | 1.04 | 0.99 | . | 0.36 | . | 0.17 | 0.85 | 1.33 | 0.06 | 0.91 | 0.33 | 0.32 | 0.83 | . | . | 0.44 | . | 0.83 | . | . | 0.42 | 1.01 | . | 0.22 |
| mvn-laplace | . | 1.01 | 0.99 | 0.91 | . | 1.09 | . | REF | 0.95 | 1.08 | 0.00 | 1.00 | 0.45 | 0.32 | 0.35 | . | . | 1.39 | . | 14.87 | . | . | 0.79 | 0.99 | . | 0.22 |
| m-natural | . | 1.02 | 570.68 | 0.99 | . | 0.00 | . | 1.10 | 0.97 | 3.50 | 0.11 | 1.02 | 0.46 | 0.33 | 0.00 | . | . | REF | . | 0.01 | . | . | 0.00 | 1.00 | . | 0.22 |
| m-natural-full | . | 1.02 | 1.02 | 0.99 | . | 0.01 | . | 0.88 | 0.99 | 0.05 | 0.13 | 1.02 | 0.45 | 0.32 | 119.52 | . | . | 1.05 | . | 1.12 | . | . | 1e+04 | 1.01 | . | 0.29 |
| m-conjnat | . | 1.01 | 1.00 | REF | . | REF | . | REF | REF | REF | REF | REF | REF | REF | REF | . | . | REF | . | REF | . | . | REF | REF | . | REF |
| m-laplace | . | 1.01 | 1.03 | 0.96 | . | 1.01 | . | 0.00 | 17.61 | 1.01 | 0.00 | 1.00 | 1.01 | 0.32 | 0.00 | . | . | 0.00 | . | 0.00 | . | . | 0.00 | 0.98 | . | 0.20 |
| m-trace-enum | . | 0.94 | 0.92 | 0.91 | . | 0.34 | . | 0.85 | 0.88 | 1.32 | 0.12 | 0.94 | 0.48 | 0.31 | 0.81 | . | . | 0.41 | . | 1.04 | . | . | 0.72 | 0.97 | . | 0.20 |
| m-trace-graph | . | 0.94 | 0.92 | 0.91 | . | 0.34 | . | 0.85 | 0.88 | 1.32 | 0.12 | 0.94 | 0.48 | 0.31 | 0.81 | . | . | 0.41 | . | 1.04 | . | . | 0.72 | 0.97 | . | 0.20 |

**ELBO minus log evidence (nats), where the log evidence is known.**

| run | beta-bern | norm-norm | gam-pois | logistic | probit | poisson | neg-bin | 8sch-c | 8sch-nc | mix-ord | funnel-c | funnel-nc | banana | bimodal | radon | trueskill | ar1 | stoch-vol | hmm | gp-reg | gp-nc | lda | bnn | irt | stick | clutter |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | -0.0 | -0.0 | -0.0 | -0.1 | -0.1 | -5.0 | -1.1 | -3.1 | -0.4 | -0.5 | - | - | - | - | -1.3 | -0.4 | -1.0 | -9.2 | 0.0 | -241.2 | -9.7 | -1.4 | - | -0.1 | -0.2 | -1.3 |
| tuned | -0.0 | -0.0 | -0.0 | -0.2 | -0.2 | -1.2 | -1.1 | -2.2 | -0.5 | -0.6 | - | - | - | - | -1.5 | -0.4 | -1.2 | -9.7 | 0.0 | -91.5 | -5.7 | -1.8 | - | -0.2 | -0.3 | -1.3 |
| n-stl | 0.0 | -0.0 | -0.0 | -0.1 | -0.1 | -1.2 | -1.0 | -2.2 | -0.4 | -0.6 | - | - | - | - | -1.3 | -0.3 | -1.0 | -8.9 | 0.0 | -91.5 | -5.5 | -1.7 | - | -0.0 | -0.2 | -1.3 |
| mvn | -0.0 | -0.0 | -0.0 | -0.2 | -0.2 | -0.5 | -0.2 | -2.2 | -0.7 | -0.3 | - | - | - | - | -2.3 | -0.1 | -1.8 | -51.7 | REF | -130.1 | -3.0 | -1.6 | - | -1.0 | -0.2 | -1.3 |
| m-svi | -0.0 | 0.0 | -0.1 | 0.0 | 0.1 | -1.0 | -0.8 | -2.7 | -1.3 | -0.5 | - | - | - | - | -0.8 | -0.2 | -1.8 | -9.1 | REF | -8.2 | -6.9 | -2.7 | - | -0.5 | -0.3 | -1.3 |
| m-pathfinder | 0.0 | -0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -6.9 | -1.1 | 0.0 | - | - | - | - | -1.2 | 0.0 | -0.1 | -4.3 | REF | -13.9 | -4.1 | -1.6 | - | -0.0 | -0.0 | -0.3 |
| m-vmp | - | - | - | - | - | - | - | - | - | REF | - | - | - | - | - | - | - | - | - | REF | REF | - | - | - | - | - |
| m-ep | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | REF | REF | - | REF | - | - | - |
| n-meanfield | . | -0.0 | -0.0 | -0.2 | . | -1.2 | . | -2.1 | -0.3 | -87.3 | - | - | - | - | -1.5 | . | . | -8.7 | . | -91.5 | . | . | - | -0.3 | . | -22.6 |
| n-iwae | . | -0.0 | -0.0 | -0.1 | . | -0.7 | . | -1.6 | -0.3 | -0.3 | - | - | - | - | -1.2 | . | . | -8.6 | . | -100.0 | . | . | - | -0.2 | . | -0.2 |
| n-dreg | . | -0.0 | 0.0 | -0.0 | . | -0.6 | . | -1.6 | -0.1 | -0.2 | - | - | - | - | -0.8 | . | . | -7.3 | . | -100.0 | . | . | - | -0.0 | . | -1.3 |
| n-renyi | . | -0.0 | -0.0 | -0.1 | . | -1.2 | . | -1.8 | -0.4 | -0.5 | - | - | - | - | -1.2 | . | . | -9.4 | . | -97.5 | . | . | - | -0.3 | . | -1.3 |
| n-graph | . | -0.0 | -0.0 | -0.2 | . | -1.2 | . | -2.2 | -0.5 | -0.6 | - | - | - | - | -1.5 | . | . | -9.7 | . | -91.5 | . | . | - | -0.2 | . | -1.3 |
| n-enum | . | -0.0 | -0.0 | -0.2 | . | -1.2 | . | -2.2 | -0.5 | -0.6 | - | - | - | - | -1.5 | . | . | -9.7 | . | -91.5 | . | . | - | -0.2 | . | -1.3 |
| delta | . | -0.1 | -0.1 | 0.5 | . | 4.1 | . | 25.5 | -11.0 | 0.9 | - | - | - | - | 18.9 | . | . | 15.1 | . | -62.1 | . | . | - | -4.3 | . | -1.5 |
| mvn-stl | . | -0.0 | -0.0 | -0.1 | . | 0.0 | . | -4.9 | -0.5 | -0.1 | - | - | - | - | -10.2 | . | . | -1e+03 | . | -131.0 | . | . | - | -5.6 | . | -1.3 |
| lowrank | . | -0.0 | -0.1 | -0.2 | . | -3.3 | . | -2.2 | -0.6 | -0.4 | - | - | - | - | -4.0 | . | . | -11.9 | . | -130.3 | . | . | - | -0.4 | . | -1.3 |
| iaf | . | -0.0 | -0.0 | -0.0 | . | -0.0 | . | -1.0 | -0.4 | -0.0 | - | - | - | - | -0.4 | . | . | -3.6 | . | -92.1 | . | . | - | -0.1 | . | -1.3 |
| planar | . | -0.0 | -0.0 | -0.0 | . | -0.1 | . | -2.3 | -0.1 | -0.1 | - | - | - | - | -0.7 | . | . | -8.1 | . | -137.5 | . | . | - | -0.0 | . | -1.3 |
| coupling | . | REF | REF | -0.0 | . | -0.2 | . | DIV | DIV | -0.1 | - | - | - | - | -9e+18 | . | . | DIV | . | -105.2 | . | . | - | -2e+22 | . | REF |
| structured | . | -0.0 | 0.0 | -0.1 | . | 0.0 | . | -2.6 | -0.3 | -0.1 | - | - | - | - | -0.6 | . | . | -0.0 | . | -137.0 | . | . | - | -0.0 | . | -1.3 |
| mixture | . | 0.7 | 0.1 | 0.5 | . | -1.5 | . | -2.3 | 0.3 | -0.6 | - | - | - | - | -3.7 | . | . | -9.6 | . | -27.6 | . | . | - | 0.5 | . | -0.6 |
| n-sgd | . | -0.0 | -0.0 | -0.1 | . | REF | . | -3.2 | -0.4 | -19.3 | - | - | - | - | -1.5 | . | . | -9.5 | . | REF | . | . | REF | -0.0 | . | -1.3 |
| n-rmsprop | . | -0.0 | -0.0 | -0.1 | . | -1.2 | . | -2.4 | -0.4 | -0.5 | - | - | - | - | -1.2 | . | . | -8.6 | . | -59.6 | . | . | - | -0.1 | . | -1.3 |
| n-adagrad | . | -0.0 | -0.0 | -0.1 | . | -6.3 | . | -3.6 | -0.3 | -0.5 | - | - | - | - | -1.1 | . | . | -9.5 | . | -618.7 | . | . | - | -0.0 | . | -1.3 |
| n-advi | . | -0.0 | -0.0 | -0.1 | . | -1.1 | . | -5.3 | -0.6 | -0.5 | - | - | - | - | -1.1 | . | . | -8.8 | . | -7.7 | . | . | - | -0.0 | . | -1.3 |
| mvn-laplace | . | 0.0 | -0.0 | -0.0 | . | -0.3 | . | REF | -0.3 | -0.1 | - | - | - | - | -5e+07 | . | . | -172.8 | . | -2e+08 | . | . | - | -0.2 | . | -1.3 |
| m-natural | . | -0.0 | -9e+16 | -0.1 | . | -3e+32 | . | -2.0 | -0.8 | -1e+10 | - | - | - | - | -2e+05 | . | . | REF | . | -6e+13 | . | . | - | -0.1 | . | -1.3 |
| m-natural-full | . | -0.0 | 0.0 | -0.1 | . | -5e+08 | . | -1.4 | -0.3 | -9e+14 | - | - | - | - | -7e+19 | . | . | -0.7 | . | -2.9 | . | . | - | -0.0 | . | -0.3 |
| m-conjnat | . | -0.0 | 0.0 | REF | . | REF | . | REF | REF | REF | REF | REF | REF | REF | REF | . | . | REF | . | REF | . | . | REF | REF | . | REF |
| m-laplace | . | - | - | - | . | - | . | - | - | - | - | - | - | - | - | . | . | - | . | - | . | . | - | - | . | - |
| m-trace-enum | . | 0.0 | -0.1 | 0.0 | . | -1.0 | . | -2.7 | -1.3 | -0.5 | - | - | - | - | -0.8 | . | . | -9.1 | . | -8.2 | . | . | - | -0.5 | . | -1.3 |
| m-trace-graph | . | 0.0 | -0.1 | 0.0 | . | -1.0 | . | -2.7 | -1.3 | -0.5 | - | - | - | - | -0.8 | . | . | -9.1 | . | -8.2 | . | . | - | -0.5 | . | -1.3 |

**Seconds per run.**

| run | beta-bern | norm-norm | gam-pois | logistic | probit | poisson | neg-bin | 8sch-c | 8sch-nc | mix-ord | funnel-c | funnel-nc | banana | bimodal | radon | trueskill | ar1 | stoch-vol | hmm | gp-reg | gp-nc | lda | bnn | irt | stick | clutter |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.4 | 0.2 | 0.3 | 0.3 | 0.4 | 0.3 | 0.5 | 0.4 | 0.4 | 0.5 | 0.4 | 0.4 | 0.2 | 0.5 | 0.7 | 0.4 | 1.9 | 3.8 | 1.9 | 0.7 | 0.7 | 1.4 | 0.8 | 0.5 | 0.7 | 0.4 |
| tuned | 0.8 | 0.4 | 0.6 | 0.8 | 1.1 | 0.7 | 1.2 | 0.9 | 0.8 | 1.2 | 0.7 | 0.7 | 0.4 | 0.8 | 1.4 | 1.1 | 3.6 | 10.2 | 5.3 | 1.8 | 1.5 | 3.5 | 1.5 | 1.2 | 1.7 | 1.0 |
| n-stl | 0.8 | 0.4 | 0.6 | 0.8 | 1.1 | 0.7 | 1.2 | 0.9 | 0.8 | 1.2 | 0.7 | 0.7 | 0.4 | 0.8 | 1.4 | 1.0 | 3.6 | 10.4 | 5.2 | 1.7 | 1.4 | 3.5 | 1.6 | 1.1 | 1.7 | 0.9 |
| mvn | 1.0 | 0.6 | 0.8 | 1.1 | 1.4 | 0.9 | 1.4 | 1.3 | 1.3 | 1.3 | 1.1 | 1.1 | 0.6 | 1.1 | 1.8 | 1.3 | 4.1 | 10.9 | REF | 2.1 | 1.9 | 3.7 | 2.0 | 1.7 | 1.9 | 1.2 |
| m-svi | 0.8 | 0.4 | 0.6 | 0.9 | 1.2 | 0.7 | 1.2 | 0.9 | 0.9 | 1.2 | 0.7 | 0.7 | 0.4 | 0.8 | 1.5 | 1.1 | 3.9 | 11.8 | REF | 1.8 | 1.5 | 3.5 | 1.6 | 1.2 | 1.6 | 1.0 |
| m-pathfinder | 0.2 | 0.1 | 0.2 | 0.3 | 0.5 | 0.3 | 0.6 | 0.6 | 0.4 | 0.5 | 0.5 | 0.2 | 0.2 | 0.3 | 0.9 | 0.5 | 1.5 | 7.0 | REF | 1.3 | 0.8 | 1.7 | 1.2 | 0.5 | 0.6 | 0.4 |
| m-vmp | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 1.4 | 4.9 | 0.1 | 0.1 | REF | 0.1 | 0.1 | 0.1 | 0.1 | 5.9 | 0.1 | 0.4 | 0.7 | 0.1 | REF | REF | 0.2 | 2.0 | 0.1 | 0.1 | 0.0 |
| m-ep | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.1 | 1.6 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.0 | 0.1 | 2.0 | 0.0 | 0.4 | 0.3 | 0.1 | REF | REF | 0.2 | REF | 0.1 | 0.1 | 0.0 |
| n-meanfield | . | 0.3 | 0.6 | 0.7 | . | 0.6 | . | 0.7 | 0.7 | 0.9 | 0.4 | 0.4 | 0.3 | 0.4 | 1.3 | . | . | 7.9 | . | 1.8 | . | . | 1.1 | 1.0 | . | 0.5 |
| n-iwae | . | 0.5 | 0.7 | 1.0 | . | 0.9 | . | 1.1 | 1.0 | 1.5 | 0.8 | 0.8 | 0.5 | 0.9 | 1.7 | . | . | 12.7 | . | 2.1 | . | . | 1.9 | 1.5 | . | 1.1 |
| n-dreg | . | 0.6 | 0.7 | 1.0 | . | 0.9 | . | 1.1 | 1.1 | 1.5 | 0.8 | 0.8 | 0.5 | 1.0 | 1.8 | . | . | 13.0 | . | 2.1 | . | . | 2.0 | 1.4 | . | 1.2 |
| n-renyi | . | 0.4 | 0.6 | 0.8 | . | 0.7 | . | 0.9 | 0.8 | 1.1 | 0.7 | 0.7 | 0.4 | 0.8 | 1.4 | . | . | 10.4 | . | 1.7 | . | . | 1.5 | 1.2 | . | 0.9 |
| n-graph | . | 0.4 | 0.6 | 0.8 | . | 0.7 | . | 0.9 | 0.8 | 1.2 | 0.7 | 0.7 | 0.4 | 0.8 | 1.4 | . | . | 11.2 | . | 1.8 | . | . | 1.5 | 1.2 | . | 0.9 |
| n-enum | . | 0.4 | 0.6 | 0.8 | . | 0.8 | . | 0.9 | 0.9 | 1.2 | 0.7 | 0.7 | 0.4 | 0.8 | 1.5 | . | . | 11.4 | . | 1.8 | . | . | 1.7 | 1.2 | . | 0.9 |
| delta | . | 0.1 | 0.1 | 0.2 | . | 0.2 | . | 0.2 | 0.2 | 0.3 | 0.2 | 0.1 | 0.1 | 0.2 | 0.3 | . | . | 1.9 | . | 0.4 | . | . | 0.4 | 0.3 | . | 0.2 |
| mvn-stl | . | 0.6 | 0.7 | 1.2 | . | 1.0 | . | 1.3 | 1.3 | 1.3 | 1.2 | 1.1 | 0.6 | 1.1 | 1.8 | . | . | 11.9 | . | 2.2 | . | . | 2.0 | 1.7 | . | 1.2 |
| lowrank | . | 0.8 | 0.9 | 1.3 | . | 1.1 | . | 1.5 | 1.4 | 1.5 | 1.3 | 1.3 | 0.8 | 1.3 | 2.0 | . | . | 10.5 | . | 2.2 | . | . | 2.1 | 1.8 | . | 1.4 |
| iaf | . | 0.6 | 0.7 | 2.8 | . | 2.4 | . | 7.2 | 6.8 | 2.8 | 6.7 | 6.5 | 2.0 | 2.5 | 7.5 | . | . | 68.9 | . | 11.1 | . | . | 8.0 | 8.8 | . | 1.1 |
| planar | . | 7.0 | 7.3 | 7.6 | . | 7.8 | . | 8.2 | 8.2 | 8.3 | 7.9 | 7.9 | 7.2 | 7.9 | 8.8 | . | . | 23.0 | . | 9.2 | . | . | 8.8 | 8.4 | . | 7.6 |
| coupling | . | REF | REF | 3.6 | . | 3.2 | . | DIV | DIV | 3.8 | 4.7 | 4.5 | 3.0 | 3.5 | 5.5 | . | . | DIV | . | 6.1 | . | . | 5.5 | 5.3 | . | REF |
| structured | . | 0.7 | 0.9 | 1.4 | . | 1.0 | . | 1.7 | 1.5 | 1.5 | 1.4 | 1.4 | 0.7 | 1.1 | 2.1 | . | . | 14.5 | . | 2.5 | . | . | 2.4 | 1.9 | . | 1.3 |
| mixture | . | 1.7 | 1.9 | 2.9 | . | 2.2 | . | 2.7 | 2.6 | 3.0 | 2.2 | 2.2 | 1.6 | 2.3 | 3.6 | . | . | 23.5 | . | 4.5 | . | . | 4.0 | 3.3 | . | 2.8 |
| n-sgd | . | 0.4 | 0.5 | 0.8 | . | REF | . | 0.9 | 0.8 | 1.1 | 0.7 | 0.6 | 0.4 | 0.7 | 1.4 | . | . | 11.3 | . | REF | . | . | REF | 1.1 | . | 0.9 |
| n-rmsprop | . | 0.4 | 0.5 | 0.8 | . | 0.7 | . | 0.9 | 0.8 | 1.2 | 0.7 | 0.7 | 0.4 | 0.7 | 1.4 | . | . | 11.8 | . | 1.8 | . | . | 1.6 | 1.1 | . | 0.9 |
| n-adagrad | . | 0.4 | 0.5 | 0.8 | . | 0.7 | . | 0.9 | 0.8 | 1.1 | 0.7 | 0.7 | 0.4 | 0.7 | 1.4 | . | . | 11.3 | . | 1.7 | . | . | 1.5 | 1.1 | . | 0.9 |
| n-advi | . | 0.4 | 0.6 | 0.8 | . | 0.7 | . | 0.9 | 0.8 | 1.1 | 0.7 | 0.6 | 0.4 | 0.7 | 1.4 | . | . | 11.2 | . | 1.7 | . | . | 1.6 | 1.2 | . | 0.9 |
| mvn-laplace | . | 0.4 | 0.5 | 0.8 | . | 0.6 | . | REF | 0.9 | 0.9 | 0.8 | 0.8 | 0.5 | 0.8 | 1.4 | . | . | 8.6 | . | 1.7 | . | . | 1.5 | 1.2 | . | 0.8 |
| m-natural | . | 0.2 | 0.3 | 0.5 | . | 0.4 | . | 0.5 | 0.5 | 0.6 | 0.4 | 0.4 | 0.2 | 0.5 | 0.8 | . | . | REF | . | 0.9 | . | . | 0.9 | 0.6 | . | 0.5 |
| m-natural-full | . | 0.3 | 0.4 | 0.6 | . | 0.5 | . | 0.7 | 0.6 | 0.7 | 0.6 | 0.5 | 0.3 | 0.6 | 1.1 | . | . | 6.3 | . | 1.1 | . | . | 1.2 | 0.9 | . | 0.6 |
| m-conjnat | . | 0.0 | 0.0 | REF | . | REF | . | REF | REF | REF | REF | REF | REF | REF | REF | . | . | REF | . | REF | . | . | REF | REF | . | REF |
| m-laplace | . | 0.1 | 0.3 | 0.2 | . | 0.2 | . | 0.0 | 0.4 | 0.6 | 0.1 | 0.2 | 0.1 | 0.4 | 0.0 | . | . | 0.1 | . | 0.0 | . | . | 0.2 | 0.3 | . | 0.5 |
| m-trace-enum | . | 0.4 | 0.6 | 0.9 | . | 0.8 | . | 1.0 | 1.0 | 1.2 | 0.8 | 0.8 | 0.5 | 0.8 | 1.7 | . | . | 12.4 | . | 1.9 | . | . | 1.8 | 1.3 | . | 1.0 |
| m-trace-graph | . | 0.4 | 0.6 | 0.9 | . | 0.7 | . | 0.9 | 0.9 | 1.2 | 0.7 | 0.7 | 0.4 | 0.8 | 1.5 | . | . | 11.7 | . | 1.8 | . | . | 1.6 | 1.2 | . | 1.0 |

## 6. Gaps and weak points

Each row has its evidence: a measured number (section 5) or a reading of the code with `file:line` (commit `80aa88af`). Kinds: missing capability, quality (a result is wrong, slow or unstable), infrastructure, documentation. Sizes are guesses: small is a day or less, medium a few days, large a week or more. The rows are in the order of how much a wrong answer or a lost run costs, not of effort.

| # | finding | evidence | kind | size |
| --- | --- | --- | --- | --- |
| 1 | The mixture guide's objective is not a lower bound. With K identical-looking components the ELBO exceeds the log evidence by about `ln K`, and the optimum puts the components on each other with equal weights on a unimodal posterior. The doc comment says the bound is below the mixture's own | normal-normal: gap +0.670 (K=2), +1.075 (K=3), +1.363 (K=4) against `ln K` of 0.693, 1.099, 1.386 (section 5.5); logistic regression +0.54, item-response +0.46, non-centred eight schools +0.29 (6 of 13 models with a log evidence are above it); `elbo-enum.ts:119-170` has no `log r(c given z)` term; `guides-mixture.ts:1-8` | quality | small to fix the text and warn, medium to give the guide a valid bound |
| 2 | `traceMeanFieldElbo` does not enumerate the model's discrete latents, so on a mixture it is silently wrong | ordered mixture: mean error 8.0 reference sd, ELBO gap -87 (the plain estimator: 0.09, -0.6); clutter problem gap -22.6 against -1.3; `elbo.ts:226-232` traces the model without `enumerate`, `particle` (`elbo.ts:102`) does | quality | small |
| 3 | `svi-natural` diverges silently on non-conjugate models and its `check` says it applies | mean errors of 1e16, 3e5, 253, 2.5e4, 4e6, 1.5e7 reference sd on gamma-Poisson, the ordered mixture, Poisson regression, radon, the neural network, the GP regression, all with status `completed`; ELBO -2.8e32 on Poisson; `engines/svi-natural.ts:539` flags only a non-finite ELBO; first rate is 1 (`naturalRate`, `svi-natural.ts:63`) | quality | medium |
| 4 | Divergence is detected only when a value is not finite; an exploding run ends `completed`, and a run that reaches a bad parameter throws from a distribution constructor | coupling flow: ELBO -2.4e17 (non-centred funnel), sd ratio 9e29 (radon), mean error 9e9 (item-response) all `completed`; 5 of 666 runs threw "normal: scale must be positive (got 0)" or "loc must be real (got NaN)"; `engines/svi.ts:168-172` | quality | small |
| 5 | The `tol` stopping rule is not usable: it can fire at step 2 and has no patience | non-centred eight schools stopped at step 2 with sd ratios of 0.007 at `tol` 1e-3 and 1e-2; logistic regression at step 2 with mean error 4.3 at 1e-2; at 1e-5 it stopped at 70 to 218 steps with errors up to 0.43 (section 5.5); `engines/svi.ts:165-177` | quality | small |
| 6 | The defaults give an unconverged fit and nothing says so | `svi()` defaults (Adam 0.01, 2,000 steps, one particle) leave Poisson regression at mean error 1.42 (0.08 at rate 0.05) and the GP regression at 9.5, status `completed`; `done` never returns `converged` at `tol = 0` (`engines/svi.ts:168-178`); the tape has the ELBO and its average but no stationarity measure (the gradient norm is not on plain `svi`) | quality | small |
| 7 | The start decides the result and there is no restart or multi-start | GP regression, same configuration (`tuned`): mean error 7.5, 2.5 and 8.9 at seeds 0, 1 and 2, ELBO gaps -91.5, -8.2 and -135.5; `m-svi` 2.2, 10.0 and 9.9; EP has `epMultiStartMethod`, SVI has none; initial locations are uniform on (-2, 2) (`guides.ts:96`) | quality | medium |
| 8 | Nothing tells a user that a variational posterior is too narrow or poor | mean-field sd ratios of 0.34 to 0.46 (Poisson), 0.1 to 0.15 (centred funnel), 0.24 to 1.5 (neural network); no Pareto k-hat or importance check on an SVI posterior although Pathfinder logs `pathfinder/paretoK` and `engines/importance.ts` has PSIS; `Posterior.logEvidence` is never set by SVI | missing capability | medium |
| 9 | Guide, estimator and start combinations that are unstable are not recorded anywhere | `mvn-stl` at 0.05: sd 0.05 to 0.17 on the centred eight schools, mean error 8.1 on radon; Laplace start: radon 6.5, stochastic volatility 3.1, threw on the centred eight schools; coupling flow passes 2 of 7 friendly models; `check` looks at neither guide nor estimator (`_variational.ts:281-293`) | quality | medium (a table of properties, rule-based refusals) |
| 10 | `importanceWeightedElbo` (pathwise only) is a choice of the plain `svi` method and over-disperses; the better estimator is in another method | sd ratios 1.09 to 1.48 (logistic regression), 2.18 (ordered mixture), 3.0 (neural network); `svi-method.ts:43`, `elbo-extra.ts:126` | quality | small |
| 11 | The point-mass guide's "ELBO" is on the tape as the bound | +25.5 nats on the centred eight schools, +18.9 on radon; `svi-method.ts:158` ("the estimated evidence lower bound") | documentation | small |
| 12 | Two wrappers and four posterior builders for one job; the plain `svi` method lacks what the family has | `svi-method.ts` (206 lines) against `_variational.ts` (408): `sviMethod` has 3 guides of 8, no `schedule`, `gradNorm`, variance estimate or Laplace start; `status: 'completed'` in four builders (`svi-method.ts:122`, `_variational.ts:264`, `svi-natural-method.ts:107`, `:232`) | infrastructure | medium |
| 13 | No table for guides or estimators; the names are listed four times | `GUIDES` (`svi-method.ts:38`), `guideMakers` (`_variational.ts:71`), `AUTO`, `REPARAMETERISED` (`svi-extra-methods.ts:29-41`), `STRUCTURED` (`svi-guide-methods.ts:29`); `elboOf` (`svi-method.ts:64`); the pattern exists for `optimisers`, `schedules`, `smoothSolvers` | infrastructure | medium |
| 14 | Parts of the family are not reachable from the convention | `autoLaplace` is in no table; `amortisedSviMethod` is not in `methodKinds` (needs `sites`, `input`); `variationalMethod`, `guideMakers`, `guideKnobs`, `optimiserKnobs` are in an underscore file that the barrel leaves out though public factories take its types (`svi-extra-methods.ts:71`) | infrastructure | small |
| 15 | The method's posterior says `completed` whatever happened, carries the last single ELBO estimate and no bound estimate | `svi-method.ts:122-123`, `_variational.ts:264-266`; the averaged bound is `finalElbo`, a function of `SviResult` only (`engines/svi.ts:435`) | missing capability | small |
| 16 | `svi/loss` is declared "the surrogate loss" and logged as minus the ELBO | `svi-method.ts:159`, `:194`; `_variational.ts:309`; they differ for `svi-stl`, `svi-trace-graph`, `svi-trace-enum` | documentation | small |
| 17 | Minibatching is only through the program, has no knob, has one test, and costs O(N) per step in the index draw | `_stack.ts:65` draws a full permutation of the plate size for the model and again for the guide; 0.18 ms per step at n = 2,000 and 0.97 ms at n = 20,000 with batches of 100 and 200 (section 5.5); methods run with `data` = `undefined`; `engines/svi.test.ts:103` | missing capability | medium |
| 18 | No guide for discrete latents beyond enumeration and a hand-written score-function guide; the relaxed distributions exist and nothing uses them | `dists/relaxed.ts`; `guides.ts:127` refuses a discrete site that is not enumerable; `maxCells = 256` (`elbo-enum.ts:119`) | missing capability | medium |
| 19 | No gradient clipping, warm-up, iterate averaging or initialisation knob, though the pieces exist | `clipByGlobalNorm` (`optim/transform.ts:151`) is not offered; `AutoGuideOptions.init`, `initScale` are not knobs; `schedules` has warm-ups but `sviMethod` has no `schedule` knob | missing capability | small |
| 20 | Validation of SVI is thin | SBC on one 1-D model; plans on 5 of 27 models (18 plans, 9 that must agree); `svi-trace-enum` and `svi-renyi` appear in none of the `svi/*` campaigns, and plain `svi` only in the cross-engine `benchmark/*` ones; no small problems that isolate one guide or one estimator against a reference | infrastructure | medium to large (the suite) |
| 21 | Hand-built arrays in VI code, which no scan reports | 144 candidate lines in the 16 files; section 4.2 lists the places (`engines/svi.ts:345-360`, `svi-natural.ts:307-325`, `elbo-enum.ts:85-92`, `elbo-graph.ts:291-342`, `guides-structured.ts:170-183`) | infrastructure | medium |
| 22 | No typed structure for a guide's parameters; constrained and unconstrained are the same type; shapes are checked at run time | `SviState.params` and `SviResult.params` both records of tensors (`engines/svi.ts:30`, `:192`); `initParams` ignores an unknown name (`engines/svi.ts:144`); section 4.3 | infrastructure | large |
| 23 | VMP runs on a spec only, is poor on mixtures, scale mixtures and hierarchies, and 10 of 102 atoms are refused | radon mean error 53.8, sd ratio up to 4.2; clutter 4.4; `spike-and-slab-learned` mean error 77,413 reference sd; 5 of 91 atoms above 2 reference sd; 39 with an sd ratio below 0.8; refusals: hard comparisons, opaque functions, `mvn-sd-corr`, the Weibull, the ordinal cut points (`mp.ts:157-160`; gap `variational-rules`) | quality | medium |
| 24 | SVI accepts the Bayesian neural network and gives a wrong answer without a warning | mean errors of 1.1 to 2.5 reference sd on the five function values for the guides run, except `iaf` (0.73) and `delta` (0.13); Pathfinder 0.36; EP refuses it with a reason (`network-layer-modes`) | quality | small (a `check` hint) |
| 25 | `svi()` and the method disagree on a model with no continuous latent | the method refuses `gaussian-hmm` ("no continuous latent nodes"); `svi()` runs 2,000 steps over no parameters and returns the exact evidence; with `autoMultivariateNormal` it throws "concat: need at least one value" | quality | small |
| 26 | Flow guides cost 6 to 8 times a Gaussian guide and the particle loop is in JavaScript | median seconds 6.5 (`iaf`), 8.0 (`planar`) against 1.05 (`tuned`); 69 s for `iaf` on stochastic volatility; `elbo.ts:190` runs `particle` once per particle, re-tracing the program | quality | small to medium (not profiled) |
| 27 | Wanted pieces of the variational family do not exist | no Bayes-by-backprop layer, no stochastic variational GP, no variational filter, no wake-sleep, no automatic discrete guide (section 1.7) | missing capability | large |
| 28 | The documents that describe SVI are out of date, and there is no generated status file | `docs/probprog/algorithms.md` section C: C2 "new / partial" and `inventory.md` "absent" for `TraceGraph_ELBO`, which exists (`elbo-graph.ts`); C5 "special (LDA)" while `engines/svi-natural.ts` exists | documentation | small |
| 29 | Naming inside the family is inconsistent | `optimizer` against `optimiser`; `guide` against `family`; `stickingTheLandingMethod`; the tape prefix `svi/` over nine algorithms; parameter names by convention (section 3.4) | documentation | small |
| 30 | `svi-conjugate-natural` is the only SVI method with an exact result and applies to 3 of 27 models | refuses 24 with "no usable conjugate structure for ..." (section 2.3); the reason does not say which factor breaks the conjugacy | missing capability | medium |

## 7. How EP's organisation would translate

Each row names one organising idea of EP (`docs/probprog/ep.md` sections 1 to 3 and 7, `ep-status.md`), says what the nearest VI counterpart is today, and says whether it exists, would need building, or does not apply. This section lists; it does not propose an order.

| EP idea | VI counterpart today | status |
| --- | --- | --- |
| A model is written once as a spec and the method is a choice | the same `defineModel` specs and programs run under `svi`, `laplace`, `pathfinder`, `vmp`; `methodKinds` offers them | exists |
| A compiler turns the spec into a graph or says why it cannot | for SVI, `guideSites` traces the program once and the guide is built from what it finds; there is no compiled structure beyond the guide's sites, and for the guide families that follow the model (`autoStructured`) the analysis is `latentDependencies` | partly exists; a refusal is a thrown sentence, not a code |
| A refusal is information: `Verdict { applies, reason, missing, hint }` | `check` returns the same `Verdict` for every SVI method (section 2.3) | exists; it covers latents and differentiability only, not the combination of guide, estimator and model |
| An engine that runs in settings (named algorithms) | `sviAlgorithm` is one loop with an estimator, a guide and an optimiser as slots; `variationalMethod` builds a method from a spec | exists in outline; the slots are not tables (section 3.4) |
| An operator registry with a typed name, declared support per mode and a rule per mode | the nearest is the pair (guide family, estimator); there is no table that declares what each supports | would need building (an option table for guides and one for estimators, in the pattern of `optimisers` and `smoothSolvers`) |
| VMP and BP as settings of the EP engine | VMP is exactly that (64 of 74 operators have a variational rule) | exists, for graphs of exponential families; SVI does not use it |
| Methods through `defineInferenceMethod`: a `Space`, a typed tape, a steppable and resumable state, `posterior` | nine SVI kinds do this; six are built by `variationalMethod`, and `sviMethod` and the two natural-gradient methods each build their own wrapper | exists; needs one builder |
| One state that serialises, resumes, seeks and forks | `SviState` serialises through `restorable`; JSON restore is tested for four method families | exists |
| A suite of small verified problems (atoms) with a reference, a tolerance with its reason and, for learned twins, a recovery promise | the benchmark models carry truths (exact, quadrature, analytic, reference run) and plans with `agree`, `differ`, `report`; 5 models have SVI plans; there are no small problems that isolate one guide family or one estimator (for example: a full-rank guide on a Gaussian posterior must be exact; a score-function estimator must be unbiased) | partly exists (the references and the harness: `agree`, `fromPosterior`, `gridPosterior`, `models/truth.ts`); the atoms would need building |
| References independent of the rule under test | `probprog/validation/references/` and the truths of the benchmark models | exists, reusable as they are |
| Coverage measured from the code (`epCoverage`, `vmpCoverage`) | `vmpCoverage` for VMP, with accuracy; for SVI the counterpart would run every atom or benchmark model under each guide and estimator and say which run, which are refused and which diverge. Section 5 is a hand-run prototype of it | VMP exists; SVI would need building |
| Calibration and recovery on any problem with a truth (`atomCalibration`, `atomRecovery`) | SBC campaigns exist (`sbc/svi-normal-guide`, `sbc-method.ts`), one model each; `sbc-method.ts` takes any fit function | partly exists; coverage of models is one |
| Gaps as data (`ep-gaps.ts`: kind, status, size, plan, markers) with refusals derived from them and an unclaimed-refusals test | one gap row for VMP (`variational-rules`); none for SVI | would need building; the markers idea applies as it is (a refusal reason is matched to a gap) |
| A digest of numbers that proves a change moved nothing (`ep-digest.json`, `--exact`, `--only`) | none for SVI; VMP runs are in the EP digest. SVI is stochastic but keyed, so a seeded run is repeatable (section 5.5 checks it on one run); the digest would need numbers that agree across machines (the history has a case where a hash had to be rounded for arm64 and x64) | would need building; applies |
| A generated status file (`ep-status.md` from `scripts/ep-report.ts`) with a `-check` | VMP counts are in `ep-status.md`; nothing for SVI. `docs/probprog/algorithms.md` section C and `inventory.md` describe SVI by hand and are out of date (for example C2 says `TraceGraph_ELBO` is "new / partial" and `inventory.md` lists it as absent; both exist) | would need building; applies |
| A performance baseline (`ep-perf`) | none for SVI; seconds per run are in section 5 | would need building; applies |
| Pages: one per atom, a coverage page, programs | one SVI page (`svi-guides`), SVI as a dropdown entry on the example pages | exists in part |
| The atlas of priors (`ep-priors.md`) | none | does not apply directly; a table of guide families against posterior shapes would be its counterpart |
| Packing, tied groups, gates, plates, power EP (rule-level device of EP) | the VI counterparts are plate scaling (exists), structured guides (exists), local reparameterisation (not present) | partly applies |
| Damping, schedules, restarts, improper-message repair | learning-rate schedules, the optimiser slot (exist), restarts from several starts (none), a divergence guard beyond a non-finite value (none) | partly applies |
| The numeric kernels are plain loops by decision | the Pathfinder, natural-gradient and discrete mean-field code are written on `Float64Array`; the decision in `CLAUDE.md` covers quadrature and grid kernels only | applies as a question: which of these are kernels and which are algebra |


## 8. Reproduction

The scripts are not in the repository (the task was to commit the document only). They are in `/private/tmp/claude-501/-Users-nialltwomey-workspace-whitebox-js/d4034594-54d3-484e-a26a-331816a1f3f5/scratchpad/` and import the worktree's source by absolute path. Each is run as `nice -n 15 node --conditions=source --experimental-transform-types --no-warnings <script>.ts <arguments>` from the repository root.

| what | script and arguments | output |
| --- | --- | --- |
| the grid, one model | `harness.ts <model> <run ids or all> <seed>` | one JSON line per run |
| the grid, all models | `batch.sh all 0 <27 model names>`, then `queue.sh` (the second wave and seeds 1 and 2) | `results/<model>.jsonl` |
| what `check` says | `verdicts.ts spec`, `verdicts.ts program` | one JSON line per model |
| the mixture bound | `bound.ts` | `out-bound.txt` |
| the `tol` rule | `tol.ts` | `out-tol.txt` |
| minibatching | `minibatch.ts <n> <subsample> <learning rate> <steps>` | `out-minibatch.txt` |
| VMP over the atoms | `vmpcov.ts`, summarised by `vmpsum.py` | `out-vmpcov.txt` |
| the tables of this document | `gen.py tableA`, `matrix`, `grid7`, `vmpcmp`, `seeds`; `models.py` | markdown |

The runs are keyed (`key(seed)`), and a repeat at seed 0 in a separate process gave the same numbers to every printed digit. A change in the library that moves a number in section 5 would show as a different line in the same files. The full gate, the EP digest and folder-wide test runs were not run; no source file, test or fixture was changed.
