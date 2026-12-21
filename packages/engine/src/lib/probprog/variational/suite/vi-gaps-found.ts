/**
 * The gaps that the waves of the programme left open or found, kept apart from the audit's rows (`vi-gaps.ts`) because they come
 * from the work and not from the audit: what the survey wanted and no wave built (REBAR and RELAX, an input-dependent baseline,
 * the sleep phase of wake-sleep, DAIS guides, variational online Newton, Kronecker-factored and full-network Laplace, Bayesian
 * convolutions, the multi-output variational GP), what a built piece does not yet do (deterministic ADVI on a subsampled plate, the
 * Laplace start on one, the tape path of the k-hat, the silent `initParams`), and what a check of the matrix found. Each says why,
 * how it would be closed and where it stands; the cells a row claims come from its markers as in `vi-gaps.ts`.
 */

import type { ViGap } from './vi-gaps.ts'

/** A gap as written: everything but the cells it claims, which the matrix gives. */
export type ViGapRow = Omit<ViGap, 'claims'>

/** The rows, in the order they are listed after the audit's. */
export const foundRows: readonly ViGapRow[] = [
  {
    id: 'mass-covering-fits-unstable',
    title:
      'The mass-covering objectives (CUBO, f-divergences, forward KL, tail-adaptive weights) are unstable on many targets',
    kind: 'quality',
    status: 'open',
    summary:
      "Wave 3b-i built them and said that they estimate their objective from the guide's own draws and have no signal where the guide has no mass. The matrix, from a broad start (a scale of one), shows how far that goes. The CUBO fit agrees on four of the thirty-five targets through the pair and four through the method kind (the one-dimensional, nearly normal ones: the Student-t location, the positive scale, the normal mean through the pair) and on the rest collapses to a point (sd ratio 0, mean errors of 4 to 1,000 reference sds) or explodes. The f-divergence fit agrees on seventeen, differs as declared on nine and is flagged diverged on seven (the Gaussian processes, the Poisson regression, the radon model, stochastic volatility, the network, the subsampled regression). The forward-KL fit is wrong on eight targets through the pair and fifteen through the method kind, and the tail-adaptive fit on one and nine. The method kind of CUBO collapsed on the normal mean where the pair of the same estimator agrees (mean error 57 against 0.04): at its own start (a scale of 0.1) the weights have their mass in one draw and the fit goes to it, and at the suite's rate of 0.05 two seeds in five run away late in the fit, where the K-sample estimate of the bound, biased low, falls without limit. The kind now starts broad (a scale of one) and, at its default rate of 0.01, meets the normal mean on five seeds out of five (the ledger of kinds). Since a later change the CUBO's step scales with its weights (the gradient times the batch's mean weight over a running average of it): on the normal mean the rate of 0.05 and four particles fit on five seeds of five where they ran off, and a run whose smoothed bound falls below the best smoothed ELBO of the run ends diverged; a start narrower than the posterior, where the bound is infinite, now ends diverged too: every hundred steps 256 fresh draws of the guide are read, and a Pareto k-hat of the importance ratios above the larger of 1/n and 0.7 together with weights that spread a coordinate more than n/(n - 1) times as widely as the guide ends the run (from a scale of 0.1 on the normal mean, five seeds of five at step 100, where seed 3 had completed with a mean of -0.94; in the matrix the banana and the clutter problem, where the guide is narrower than the target, end diverged).",
    plan: 'Not in a wave of the programme yet: a start that the objective can use (the posterior of a cheap fit, or the broad start with a schedule that narrows it), a step size that scales with the weights, and a check that refuses the objective where its weights have no effective sample size; the diagnostics of wave 2d (k-hat, effective sample size) are the signal to read.',
    size: 'large',
    markers: [
      'estimator:cubo & verdict:wrong',
      'estimator:cubo & verdict:diverged',
      'estimator:cubo & verdict:unconverged',
      'kind:svi-cubo & verdict:wrong',
      'kind:svi-cubo & verdict:diverged',
      'kind:svi-cubo & verdict:unconverged',
      'estimator:fDivergence & verdict:wrong',
      'estimator:fDivergence & verdict:diverged',
      'estimator:fDivergence & verdict:unconverged',
      'kind:svi-f-divergence & verdict:wrong',
      'kind:svi-f-divergence & verdict:diverged',
      'kind:svi-f-divergence & verdict:unconverged',
      'estimator:forwardKl & verdict:wrong',
      'estimator:forwardKl & verdict:diverged',
      'estimator:forwardKl & verdict:unconverged',
      'kind:svi-forward-kl & verdict:wrong',
      'kind:svi-forward-kl & verdict:diverged',
      'kind:svi-forward-kl & verdict:unconverged',
      'estimator:tailAdaptive & verdict:wrong',
      'estimator:tailAdaptive & verdict:diverged',
      'estimator:tailAdaptive & verdict:unconverged',
      'kind:svi-tail-adaptive & verdict:wrong',
      'kind:svi-tail-adaptive & verdict:diverged',
      'kind:svi-tail-adaptive & verdict:unconverged',
    ],
  },
  {
    id: 'svi-graph-no-local-edge',
    title: 'The check of svi-graph accepts a model whose graph has no local edge, and the run throws',
    kind: 'quality',
    status: 'closed',
    summary:
      'Wave 4a (stochastic natural-gradient VI over a compiled factor graph) threw "the graph has no local edge" when the posterior was read, after its `check` had said it applies: on the conjugate pairs with one latent (the normal mean, the gamma rate, the Dirichlet, the coin, the collinear regression) the matrix read the throw as a diverged run. The run itself was fine: with every latent global the observations are the rows, the global beliefs are stepped as documented, and only the pass that settles the local messages of the posterior had nothing to do and refused.',
    plan: 'Done: `stochasticVmpLocals` returns the state when the graph has no local variable (there is nothing to settle), so the method handles these models; the five cells agree with the exact posteriors (mean errors of 0.002 to 0.03 reference sds, sd ratios of 0.98 to 1.03), and a test holds it on three of them.',
    size: 'small',
    markers: [],
  },
  {
    id: 'semi-implicit-blowup-singular-kernel',
    title: 'The semi-implicit guide is flagged diverged on the centred Gaussian process regression',
    kind: 'quality',
    status: 'open',
    summary:
      'Wave 4b: on the thirteen function values and the length scale of `gaussian-process-regression` both the pair (`autoSemiImplicit/trace`) and the method kind (`svi-semi-implicit`) end `diverged`, at step 69 and step 20 ("the ELBO fell to -94277.6, far below its recent median"). The guide starts with a mixing map of unit scale, so its draws of the log length scale reach values where the kernel is nearly singular and the estimates of the bound are -1e5 to -5e6; the run climbs to about -150 and one draw of a long length scale then falls under the blow-up rule of the loop. Neither a smaller rate nor a narrower start is cleanly the cause: at a rate of 0.01 the pair completes and ends unconverged (mean error 9.8 reference sds, the bound still moving 492 nats over its last fifth) and the method ends wrong (mean error 14.6, sd ratios 0.36 to 4.6, ELBO gap -645); with a mixing scale of 0.2 the method ends wrong too (mean error 3.1 on the length scale, sd ratios 0.25 to 2.2, ELBO gap -14).',
    plan: 'Not in a wave of the programme yet: a start of the mixing map that keeps the first draws where the kernel is well conditioned (the Laplace or prior start of the length scale), and a heavier-tailed blow-up rule or a clipped estimate for a bound whose single draws span six orders of magnitude; the other guides on this target are wrong by the funnel-like geometry (the rows of `no-restarts`), which this row does not claim.',
    size: 'small',
    markers: [
      'target:gaussian-process-regression & guide:autoSemiImplicit & verdict:diverged',
      'target:gaussian-process-regression & kind:svi-semi-implicit & verdict:diverged',
    ],
  },
  {
    id: 'collapsed-vi-has-no-target',
    title: 'The suite has no target on which collapsed variational inference applies',
    kind: 'infrastructure',
    status: 'open',
    summary:
      'Wave 4a built `svi-collapsed` (CVB0 for a Dirichlet-categorical latent, with exact bounds and the exact posterior by enumeration); its check refuses all 35 targets of the matrix, none of which has a Dirichlet row read by a categorical label, so its cells say nothing about it.',
    plan: 'Not in a wave of the programme yet: a small topic or mixture target of the `discrete-latent` difficulty (the latent Dirichlet allocation of `models/topics.ts` has an exact posterior by enumeration) whose labels are the quantities.',
    size: 'small',
    markers: [],
  },
  {
    id: 'rebar-relax',
    title: 'REBAR and RELAX are not built',
    kind: 'missing-capability',
    status: 'open',
    summary:
      'The control variates that learn a relaxation of the discrete draw (Tucker et al. 2017, Grathwohl et al. 2017) give an unbiased gradient with a variance below the score function with a baseline. Wave 3b-ii built VIMCO, the Concrete and straight-through estimators and the Rao-Blackwellised baselines of `traceGraph`, and not these two.',
    plan: 'Not in a wave of the programme yet: a registry estimator `relax` with a small network for the control variate, checked against the exact gradient of the 27-state guide that the tests of wave 3b-ii already use.',
    size: 'large',
    markers: [],
  },
  {
    id: 'nvil-baseline',
    title: 'The input-dependent network baseline of NVIL is not built',
    kind: 'missing-capability',
    status: 'open',
    summary:
      'The score-function baselines of the library are a decaying average, a leave-one-out mean and a learned linear baseline that regresses on the parents of the site only; the neural baseline of Mnih and Gregor 2014 that reads the data is not there.',
    plan: 'Not in a wave of the programme yet: a `network` choice of the `baseline` knob of `traceGraph` and `traceDiscrete`, trained on the squared residual of the learning signal.',
    size: 'medium',
    markers: [],
  },
  {
    id: 'wake-sleep-sleep-phase',
    title: 'The sleep phase of wake-sleep and inference compilation are not built',
    kind: 'missing-capability',
    status: 'open',
    summary:
      'Wave 3b-i has `forwardKl`, the wake-phi step of reweighted wake-sleep (the guide fitted to the forward KL by importance weighting of its own draws). The sleep phase (the guide fitted to draws of the model) and CSIS, which compiles a proposal from simulations, are not built.',
    plan: 'Not in a wave of the programme yet: a `sleep` choice of the `modelStep` knob of `forwardKl` that draws from the model.',
    size: 'medium',
    markers: [],
  },
  {
    id: 'dadvi-subsampled',
    title: 'Deterministic ADVI fits the whole plate and has no minibatch',
    kind: 'missing-capability',
    status: 'open',
    summary:
      'The method `svi-deterministic` holds its base draws fixed and maximises one objective by L-BFGS, so it reads every row at every evaluation; the `subsample` knob of the other variational methods is not one of its knobs, and on the subsampled target the matrix runs it on the full plate (which is exact there, and costs the plate).',
    plan: 'Not in a wave of the programme yet: a fixed minibatch (the batch drawn once, with the base draws) or a growing one; the objective is then biased by the batch and the standard error says so.',
    size: 'medium',
    markers: [],
  },
  {
    id: 'deterministic-advi-ill-conditioned',
    title:
      'Deterministic ADVI ends at its iteration cap on a smooth Gaussian process prior and the linear response does not widen the posterior',
    kind: 'quality',
    status: 'open',
    summary:
      'On the sixteen function values of the Gaussian process with a known kernel (a prior covariance that is nearly singular) the L-BFGS iterations of `svi-deterministic` end at the cap of the suite (status completed, not converged) and the linear-response variant gives the same posterior as the plain one (sd ratio 0.05 to 0.56 of the exact posterior in both), where on the correlated Gaussians and the collinear regression the linear response restores the sd (0.32 to 1.01 and 0.34 to 0.99).',
    plan: 'Not in a wave of the programme yet: a preconditioned or whitened parameterisation of the guide for ill-conditioned priors, and a posterior that says the linear response was not reached.',
    size: 'medium',
    markers: ['kind:svi-deterministic & target:gaussian-process-fixed-kernel & verdict:wrong'],
  },
  {
    id: 'deterministic-advi-one-hump',
    title: 'Deterministic ADVI on the Cauchy location fits the hump its start lies in',
    kind: 'quality',
    status: 'open',
    summary:
      'The posterior of the Cauchy location has several humps (readings near -6, 0 and 6). The fixed draws of `svi-deterministic` make its objective a smooth function that L-BFGS takes to the nearest local optimum, a narrow Gaussian on one hump (sd ratio 0.19, mean error 1.0 reference sds), and the linear response cannot widen it. Which hump depends on the start: when the initial-parameter search drew from the key captured at build the start fell where the fit agreed; since it draws from the step key (D1) it falls in a narrow hump.',
    plan: 'Not in a wave of the programme yet: several starts with the best objective kept, as Pathfinder does with its paths, or a mixture guide for targets the analysis marks multimodal.',
    size: 'small',
    markers: ['kind:svi-deterministic & target:cauchy-location & verdict:wrong'],
  },
  {
    id: 'vogn-vadam',
    title: 'Variational online Newton (VOGN, Vadam) is not built',
    kind: 'missing-capability',
    status: 'open',
    summary:
      'Bayes by Backprop (wave 3d) fits a mean-field Gaussian on the weights with Adam on the ELBO; the natural-gradient and weight-perturbation variants (Khan et al. 2018, Osawa et al. 2019) that give the same family from an Adam-like step are not there.',
    plan: 'Not in a wave of the programme yet: an optimiser of the `optimisers` table that perturbs the weights and keeps a precision, used by the Bayes by Backprop trainer.',
    size: 'medium',
    markers: [],
  },
  {
    id: 'laplace-networks',
    title: 'Full-network and Kronecker-factored Laplace are not built',
    kind: 'missing-capability',
    status: 'open',
    summary:
      'Wave 3d built the last-layer Laplace approximation of a trained network (linearised and sampled predictive); the Laplace of all the weights, with a generalised Gauss-Newton or a Kronecker-factored curvature (Ritter et al. 2018), is not.',
    plan: 'Not in a wave of the programme yet: a curvature slot (`diagonal`, `kfac`, `full`) of the network Laplace of `nn/variational/laplace.ts`.',
    size: 'large',
    markers: [],
  },
  {
    id: 'bayesian-convolution',
    title: 'Bayesian convolution layers are not built',
    kind: 'missing-capability',
    status: 'open',
    summary:
      '`BayesLinear` and `bayesianMlp` (wave 3d) cover dense layers; a convolution with a Gaussian posterior on its kernels and the local reparameterisation of its output (Kingma et al. 2015) are not.',
    plan: 'Not in a wave of the programme yet: a `BayesConv2d` layer of `nn/variational` with the three forward estimators of `bayesEstimators`.',
    size: 'medium',
    markers: [],
  },
  {
    id: 'dais-guides',
    title: 'Annealed guides (DAIS) are not built',
    kind: 'missing-capability',
    status: 'open',
    summary:
      'A guide that anneals from the guide to the posterior with Hamiltonian steps and a bound that stays valid (Geffner and Domke 2021, NumPyro `AutoDAIS`) is not there; the library has annealed importance sampling for the evidence and no guide that uses it.',
    plan: 'Not in a wave of the programme yet (it follows the rarer guides of wave 4b): a guide entry `autoDais` with its own bound.',
    size: 'large',
    markers: [],
  },
  {
    id: 'svgp-multi-output',
    title: 'The ELBO of a multi-output variational Gaussian process is not built',
    kind: 'missing-capability',
    status: 'open',
    summary:
      'Wave 3c built the stochastic variational GP for one latent function (six likelihoods, whitened, minibatched, natural-gradient steps); several independent or coregionalised outputs, which share inducing inputs and sum their bounds, and the multi-class likelihoods that need them, are not.',
    plan: 'Not in a wave of the programme yet: a latent dimension `outputs` of `svgp` with a likelihood table row for the softmax and robust-max.',
    size: 'medium',
    markers: [],
  },
  {
    id: 'variational-sbc-ana',
    title: 'The second variational calibration check (Ana et al.) is not built',
    kind: 'missing-capability',
    status: 'open',
    summary:
      'Wave 2d built `variationalSbc` after Yao et al. 2018 (the marginal rank of the truth under the guide, with the symmetry test). The variational simulation-based calibration of Ana et al., which wave 2d named, is not.',
    plan: 'Not in a wave of the programme yet: a second statistic beside the symmetry test in `diagnostics/vsbc.ts`, on the same simulations.',
    size: 'small',
    markers: [],
  },
  {
    id: 'khat-tape-path',
    title: 'The k-hat of a fitted guide is on the posterior and not on the tape',
    kind: 'missing-capability',
    status: 'open',
    summary:
      '`diagnoseFit` gives the Pareto k-hat, the effective sample size and the importance-weighted evidence of a fitted guide (wave 2d), and the tail-adaptive method logs `svi/diag/khat` of its own weights; the plain methods have no `svi/khat` path, so a session cannot play how the fit improves in the guide-versus-posterior sense while it runs.',
    plan: 'Not in a wave of the programme yet: a probe (a derived path, dear) `svi/khat` of `variationalMethod` that runs `diagnoseGuide` at a step.',
    size: 'small',
    markers: [],
  },
  {
    id: 'init-params-unknown-name',
    title: 'An `initParams` name that no guide has is ignored silently',
    kind: 'quality',
    status: 'open',
    summary:
      "Wave 3a checks the shape of the parameters a guide has; a name in `initParams` that matches none of them (a typo, `x_auto_lc` for `x_auto_loc`) is dropped without a word, and the run starts at the guide's own values.",
    plan: 'Not in a wave of the programme yet: `svi` refuses an `initParams` name that is not a parameter of the guide, naming the parameters it has.',
    size: 'small',
    markers: [],
  },
  {
    id: 'pgm-mean-field-arrays',
    title: 'The mean-field arrays of the pgm domain are hand-built',
    kind: 'infrastructure',
    status: 'open',
    summary:
      'About a third of the 144 candidate lines of the audit (gap 21) are in `pgm/inference/variational.ts` (naive mean field, discrete VMP, tree-reweighted BP over arrays of numbers). Wave 3a swept the variational files of `probprog` and left that domain alone.',
    plan: 'A decision of the pgm domain, not of a wave of this programme: convert its kernels to tensors, or park them with the quadrature kernels as a stated exception.',
    size: 'medium',
    markers: [],
  },
  {
    id: 'laplace-start-subsampled',
    title: 'The Laplace start cannot be taken on a model with a subsampled plate',
    kind: 'quality',
    status: 'open',
    summary:
      'The initialisation `laplace` evaluates the log density without a key, and a plate that draws its batch refuses that ("subsampling needs a key"): the cells `autoNormal/trace+laplace` and `autoMultivariateNormal/stl+laplace` are refused on the subsampled regression, where the start would help most (the posterior sd is a fifth of the guide start).',
    plan: 'Not in a wave of the programme yet: the start evaluates the density on the whole plate (the program with its plates unsubsampled), or on a fixed batch.',
    size: 'small',
    markers: ['reason:subsampling needs a key'],
  },
]
