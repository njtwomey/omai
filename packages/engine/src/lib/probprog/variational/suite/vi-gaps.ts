/**
 * What variational inference in omai cannot do yet, and what it does less well than it should, as data the status page shows
 * and a test holds to account: every cell of the matrix that is `wrong` or `diverged` is claimed by at least one
 * gap, so a failure is never an orphan, and every gap says why, how it would be closed, how big that is, in which wave of the
 * programme (`docs/probprog/svi.md` section 5) and where it stands. The rows are the thirty gaps of the audit
 * (`docs/probprog/svi-audit.md` section 6, with its numbers, wording and evidence) and the shortfalls that the suite itself
 * found beyond them. The prose is written by hand; which cells a gap claims is not: a gap carries `markers`, phrases that
 * identify its cells (a setting, a guide, an estimator, a target, a difficulty, a verdict, a sentence of the reason), and
 * `viGapsRefusing` reads the matrix against them. When a wave closes a gap its row is edited (status `closed`) or removed;
 * counts and dates do not belong in the prose (`docs/probprog/vi-status.md` is generated from the matrix).
 *
 * A marker is one or more conditions joined by ` & `, each `field:phrase`, matched as a substring of that field of the cell
 * (`verdict`, `setting`, `guide`, `estimator`, `kind`, `target`, `difficulty`, `family`, `miss`, `reason`; `miss` is `absurd`, `near`,
 * `gross` or `none`, from the numbers of the cell): `kind:svi-natural & verdict:wrong` claims every wrong cell of the natural-gradient method.
 *
 * @index module The gaps of variational inference: kind, size, wave, plan, claimed cells.
 */

import { foundRows } from './vi-gaps-found.ts'
import type { ViCell } from './vi-matrix.ts'

/** What kind of shortfall: a missing capability, a quality problem (a result is wrong, slow or unstable), infrastructure or documentation. */
export type ViGapKind = 'missing-capability' | 'quality' | 'infrastructure' | 'documentation'

/**
 * Where a gap stands: closed (a wave has done it and the matrix, or a test of the wave, shows it), partly (a wave did part of it
 * and what is left is written in its plan), investigating (a wave is on it), queued (a wave is planned), open (the waves so far
 * did not close it and none is on it).
 */
export type ViGapStatus = 'closed' | 'partly' | 'investigating' | 'queued' | 'open'

/** One shortfall of variational inference. */
export interface ViGap {
  /** Unique, lower case with dashes. */
  readonly id: string
  /** The number of the row in the audit's section 6, or `undefined` for a gap the suite found beyond it. */
  readonly audit?: number
  readonly title: string
  readonly kind: ViGapKind
  readonly status: ViGapStatus
  /** What is missing or wrong, in a sentence or two, with the audit's evidence. */
  readonly summary: string
  /** How it would be closed, and which wave of the programme does it (`Wave 2b`). */
  readonly plan: string
  /** A rough size of the work: small (a day or less), medium (a few days), large (a week or more). */
  readonly size: 'small' | 'medium' | 'large'
  /** The conditions that identify the cells this gap claims (see the file's comment); empty for a shortfall that fails no cell. */
  readonly markers: readonly string[]
  /** The cells it claims, as `target / setting`: always derived from the matrix (`viGapsRefusing`), empty in `viGaps`. */
  readonly claims: readonly string[]
}

type Row = Omit<ViGap, 'claims'>

/** The text of a cell that markers are matched against, by field. */
function fieldsOf(c: ViCell): Readonly<Record<string, string>> {
  return {
    verdict: c.verdict,
    setting: c.setting,
    guide: c.guide ?? '',
    estimator: c.estimator ?? '',
    kind: c.kind ?? '',
    target: c.target,
    difficulty: c.difficulty,
    family: c.family,
    miss: missOf(c),
    reason: c.reason,
  }
}

/**
 * How far a failing cell is from the reference, as a word markers can read: `absurd` (a mean error or an sd ratio of hundreds, or a
 * spread of nothing: an explosion), `near` (a mean error of at most one reference sd and an sd ratio between 0.4 and 2: the
 * wobble of the last iterate of a stochastic fit), `gross` (anything else), `none` (the run gave no numbers).
 */
function missOf(c: ViCell): 'absurd' | 'near' | 'gross' | 'none' {
  if (c.meanError === undefined || c.sdRatioMin === undefined || c.sdRatioMax === undefined) return 'none'
  if (c.meanError > 100 || c.sdRatioMax > 100 || c.sdRatioMin < 1e-3) return 'absurd'
  if (c.meanError <= 1 && c.sdRatioMin >= 0.4 && c.sdRatioMax <= 2) return 'near'
  return 'gross'
}

/** Whether one marker matches a cell: every `field:phrase` condition holds. */
function matches(marker: string, cell: ViCell): boolean {
  const fields = fieldsOf(cell)
  return marker.split(' & ').every((condition) => {
    const colon = condition.indexOf(':')
    if (colon < 0) return false
    const value = fields[condition.slice(0, colon).trim()]
    return value?.includes(condition.slice(colon + 1).trim()) === true
  })
}

const claims = (gap: Row, cell: ViCell): boolean => gap.markers.some((m) => matches(m, cell))

/** The rows of the audit and the shortfalls the suite found beyond it, as written. */
function auditRows(): readonly Row[] {
  return [
    {
      id: 'mixture-guide-bound',
      audit: 1,
      title: "The mixture guide's objective is not a lower bound",
      kind: 'quality',
      status: 'closed',
      summary:
        "With K identical-looking components the ELBO exceeds the log evidence by about ln K, and the optimum puts the components on each other with equal weights on a unimodal posterior; the doc comment says the bound is below the mixture's own. Normal-normal: gap +0.670 (K=2), +1.075 (K=3), +1.363 (K=4) against ln K of 0.693, 1.099, 1.386; 6 of 13 models with a log evidence are above it (`elbo-enum.ts` has no log r(c given z) term).",
      plan: 'Done in wave 2b: the guide scores the marginal log q(z) of its mixture, so the objective is the ELBO of the mixture and below the log evidence for every K.',
      size: 'medium',
      markers: [],
    },
    {
      id: 'mean-field-discrete-latents',
      audit: 2,
      title: 'traceMeanFieldElbo does not enumerate the discrete latents of the model',
      kind: 'quality',
      status: 'closed',
      summary:
        "On a mixture it is silently wrong: the ordered mixture's mean error is 8.0 reference sd and the ELBO gap -87 (the plain estimator: 0.09 and -0.6); the clutter problem's gap is -22.6 against -1.3. `elbo.ts` traces the model without `enumerate`. The estimator's registry check now refuses such a model, which the matrix shows; the method kinds do not consult it yet.",
      plan: 'Done in wave 2b: traceMeanFieldElbo sums out the finite discrete latents as the plain estimator does, and its registry check no longer refuses such a model.',
      size: 'small',
      markers: [],
    },
    {
      id: 'natural-gradient-silent-divergence',
      audit: 3,
      title: 'svi-natural diverges silently on non-conjugate models and its check says it applies',
      kind: 'quality',
      status: 'partly',
      summary:
        "Mean errors of 1e16, 3e5, 253, 2.5e4, 4e6 and 1.5e7 reference sd on gamma-Poisson, the ordered mixture, Poisson regression, radon, the neural network and the GP regression, all with status completed; the ELBO is -2.8e32 on Poisson. The loop flags only a non-finite ELBO and its first rate is 1. Wave 2c's line search ends the silent divergence (mean errors of 0.02 to 3 reference sds at 400 steps); the check still says the method applies to every model, and the cells that are still wrong are accuracy.",
      plan: 'Wave 2c did the guard (the step is a line search on the sampled ELBO); what is left is the check that says where the method applies (a Gaussian guide on a model that is not too far from conjugate), which is not written.',
      size: 'medium',
      markers: [
        'kind:svi-natural & verdict:wrong',
        'kind:svi-natural & verdict:diverged',
        'kind:svi-natural & verdict:unconverged',
      ],
    },
    {
      id: 'divergence-detection',
      audit: 4,
      title: 'Divergence is detected only when a value is not finite',
      kind: 'quality',
      status: 'closed',
      summary:
        'An exploding run ends completed and a run that reaches a bad parameter throws from a distribution constructor: the coupling flow ends with ELBO -2.4e17 (non-centred funnel), sd ratio 9e29 (radon) and mean error 9e9 (item-response), all completed; 5 of 666 runs threw "normal: scale must be positive (got 0)" or "loc must be real (got NaN)".',
      plan: 'Done in wave 2c: a run ends diverged and rolls back to the last healthy state on a non-finite or exploding estimate, a step beyond the range or an estimator that throws once started; the suite shows the flagged runs as `diverged` cells, claimed by the gaps that make them diverge.',
      size: 'small',
      markers: [],
    },
    {
      id: 'tol-stopping-rule',
      audit: 5,
      title: 'The tol stopping rule is not usable: it can fire at step 2 and has no patience',
      kind: 'quality',
      status: 'closed',
      summary:
        'Non-centred eight schools stopped at step 2 with sd ratios of 0.007 at tol 1e-3 and 1e-2; logistic regression at step 2 with mean error 4.3 at 1e-2; at 1e-5 it stopped at 70 to 218 steps with errors up to 0.43. The suite does not set tol, so no cell shows it.',
      plan: 'Done in wave 2c: the rule reads a moving average of the ELBO, checks every window, needs patience and a minimum number of steps.',
      size: 'small',
      markers: [],
    },
    {
      id: 'defaults-unconverged',
      audit: 6,
      title: 'The defaults give an unconverged fit and nothing says so',
      kind: 'quality',
      status: 'closed',
      summary:
        'The svi() defaults (Adam 0.01, 2,000 steps, one particle) leave Poisson regression at mean error 1.42 (0.08 at rate 0.05) and the GP regression at 9.5 with status completed; `done` never returns converged at tol 0, and the tape has no stationarity measure.',
      plan: 'Done in wave 2c for the part that nothing said so: a run that used its budget while the ELBO was still rising now ends `stopped`, and the suite reads that as `unconverged`. The defaults themselves are unchanged.',
      size: 'small',
      markers: [],
    },
    {
      id: 'no-restarts',
      audit: 7,
      title: 'The start decides the result and there is no restart or multi-start',
      kind: 'quality',
      status: 'partly',
      summary:
        'GP regression with one configuration: mean error 7.5, 2.5 and 8.9 at seeds 0, 1 and 2, ELBO gaps -91.5, -8.2 and -135.5; EP has `epMultiStartMethod`, SVI has none, and initial locations are uniform on (-2, 2).',
      plan: 'Wave 2c added `restarts` (independent starts for a pilot, the best continued) and initialisation strategies as knobs, off by default; since wave 2e the matrix turns restarts on (`~restarts`: four more starts of 40 steps) on three base settings. It helps where the start was the trouble and not where the geometry is: on the centred Gaussian process regression the mean error of the mean-field fit falls from 8.3 to 2.3 reference sds and the full-rank one from 11.3 to 6.2, still outside the tolerance, and the verdicts of the other cells do not move. What is left is a better start for these posteriors (a start from the prior of the function, a Laplace start that survives a funnel), which no wave is on.',
      size: 'medium',
      markers: [
        'target:gaussian-process & verdict:wrong',
        'target:gaussian-process & verdict:unconverged',
        'target:radon-counties & verdict:wrong',
        'target:radon-counties & verdict:unconverged',
      ],
    },
    {
      id: 'no-fit-diagnostics',
      audit: 8,
      title: 'Nothing tells a user that a variational posterior is too narrow or poor',
      kind: 'missing-capability',
      status: 'closed',
      summary:
        'Mean-field sd ratios of 0.34 to 0.46 (Poisson), 0.1 to 0.15 (centred funnel) and 0.24 to 1.5 (neural network); no Pareto k-hat or importance check on an SVI posterior although Pathfinder logs `pathfinder/paretoK` and `engines/importance.ts` has PSIS; `Posterior.logEvidence` is never set by SVI.',
      plan: 'Done in wave 2d: diagnoseGuide gives the Pareto k-hat and the importance-weighted evidence of any guide (the diagnose knob, off by default), the posterior says what happened and carries the bound as logEvidence, and variationalSbc checks calibration.',
      size: 'medium',
      markers: [],
    },
    {
      id: 'unstable-combinations-unrecorded',
      audit: 9,
      title: 'Guide, estimator and start combinations that are unstable are not recorded anywhere',
      kind: 'quality',
      status: 'partly',
      summary:
        "Full-rank with sticking the landing at 0.05: sd 0.05 to 0.17 on the centred eight schools, mean error 8.1 on radon; the Laplace start: radon 6.5, stochastic volatility 3.1, threw on the centred eight schools; the coupling flow passes 2 of 7 friendly models; the methods' `check` looks at neither guide nor estimator. The registry now says what each entry is and the matrix measures the combinations; the rule-based refusals are not written.",
      plan: 'Wave 2d gave every fit a diagnostic (k-hat, importance-weighted evidence) and wave 2c ends a run that blows up as diverged; since wave 2e the matrix measures every pair of the registry and every method kind, and its failing cells are the rule-based refusals that could be written (the full-rank guide with sticking the landing, the Laplace start, the mass-covering estimators from a narrow start, the coupling flow). The table of properties and the refusals that read it before a run are not written.',
      size: 'medium',
      markers: [
        'setting:+laplace & verdict:wrong',
        'setting:+laplace & verdict:unconverged',
        'setting:+laplace & verdict:diverged',
        'estimator:stl & guide:autoMultivariateNormal & verdict:wrong',
        'estimator:stl & guide:autoMultivariateNormal & verdict:unconverged',
        'estimator:stl & guide:autoMultivariateNormal & verdict:diverged',
      ],
    },
    {
      id: 'importance-weighted-over-dispersion',
      audit: 10,
      title: 'importanceWeightedElbo is a choice of the plain svi method and over-disperses',
      kind: 'quality',
      status: 'partly',
      summary:
        'Its pathwise gradient loses signal as particles grow: sd ratios 1.09 to 1.48 (logistic regression), 2.18 (ordered mixture) and 3.0 (neural network); the doubly reparameterised estimator is within 0.98 to 1.03 on logistic regression and up to 2.5 on the non-centred eight schools. The better estimator is in another method.',
      plan: 'Wave 2b explained and documented it and changed nothing: the pathwise gradient keeps a score term whose signal falls with K and the guide that maximises the K-sample bound is wider than the ELBO optimum; the tight gradient of the same bound is the dreg estimator (the svi-stl method with estimator dreg). The matrix shows the same over-dispersion for the other multi-sample bound, VIMCO (sd ratios of 1.1 to 3.2 on the non-centred eight schools and the ordered mixture).',
      size: 'small',
      markers: [
        'estimator:importanceWeighted & verdict:wrong',
        'estimator:dreg & verdict:wrong',
        'estimator:renyi & verdict:wrong',
        'estimator:vimco & verdict:wrong',
        'kind:svi-vimco & verdict:wrong',
      ],
    },
    {
      id: 'delta-guide-bound-label',
      audit: 11,
      title: 'The point-mass guide\'s "ELBO" is on the tape as the bound',
      kind: 'documentation',
      status: 'closed',
      summary:
        'Its number is the log joint at the mode: +25.5 nats above the log evidence on the centred eight schools, +18.9 on radon. The registry now declares `bound: none` for it; the tape still says "the estimated evidence lower bound".',
      plan: 'Done in wave 2b: the description of svi/elbo is built from the bound of the registry entries, so for a point mass it says the log joint at the mode.',
      size: 'small',
      markers: [],
    },
    {
      id: 'two-wrappers',
      audit: 12,
      title: 'Two wrappers and four posterior builders for one job',
      kind: 'infrastructure',
      status: 'closed',
      summary:
        'The plain `svi` method lacked what the family has. Wave 1 made one factory (`variationalMethod`) and one posterior builder (`variationalPosterior`); the natural-gradient and Pathfinder methods keep their own state and share the builder.',
      plan: 'Done in wave 1.',
      size: 'medium',
      markers: [],
    },
    {
      id: 'no-tables',
      audit: 13,
      title: 'No table for guides or estimators',
      kind: 'infrastructure',
      status: 'closed',
      summary:
        'The names were listed four times. Wave 1 made the `estimators`, `guides` and `inits` tables with `defineEstimator`, `defineGuide` and `defineInit`; the methods and this suite read them.',
      plan: 'Done in wave 1.',
      size: 'medium',
      markers: [],
    },
    {
      id: 'not-reachable',
      audit: 14,
      title: 'Parts of the family are not reachable from the convention',
      kind: 'infrastructure',
      status: 'closed',
      summary:
        '`autoLaplace` is a row of the guides table, `variationalMethod` and the knob helpers are public. The amortised guide is not in `methodKinds` by design (it needs values, not knobs) and is reached by `amortisedSviMethod`.',
      plan: 'Done in wave 1.',
      size: 'small',
      markers: [],
    },
    {
      id: 'method-posterior-status',
      audit: 15,
      title: 'The posterior says completed whatever happened and carries no bound estimate',
      kind: 'missing-capability',
      status: 'closed',
      summary:
        'The last single ELBO estimate is the only number; the averaged bound is `finalElbo`, a function of the result only.',
      plan: 'Done in waves 2c and 2d: the posterior says whether the run converged, diverged or completed, with the averaged bound as logEvidence where the objective is a bound.',
      size: 'small',
      markers: [],
    },
    {
      id: 'loss-label',
      audit: 16,
      title: 'svi/loss is declared the surrogate loss and logged as minus the ELBO',
      kind: 'documentation',
      status: 'closed',
      summary: 'They differ for svi-stl, svi-trace-graph and svi-trace-enum.',
      plan: 'Done in wave 2b: svi/loss is declared as minus svi/elbo and the surrogate has its own path, svi/surrogate.',
      size: 'small',
      markers: [],
    },
    {
      id: 'minibatch-index-draw',
      audit: 17,
      title: 'Minibatching is only through the program, has no knob, has one test and costs O(N) per step',
      kind: 'missing-capability',
      status: 'closed',
      summary:
        'The index draw takes a full permutation of the plate for the model and again for the guide: 0.18 ms per step at n = 2,000 and 0.97 ms at n = 20,000; the methods run with `data` undefined. The suite has no subsampled target.',
      plan: 'Done in wave 2c: the index draw of a subsampled plate takes time proportional to the batch (`random.subsample`) and `subsample` is a knob.',
      size: 'medium',
      markers: [],
    },
    {
      id: 'discrete-guides',
      audit: 18,
      title: 'No guide for discrete latents beyond enumeration and a hand-written score-function guide',
      kind: 'missing-capability',
      status: 'partly',
      summary:
        'The relaxed distributions exist and nothing uses them; `guides.ts` refuses a discrete site that is not enumerable, and `maxCells` is 256.',
      plan: "Done in waves 2b and 3b-ii: the mean-field estimator sums out the model's discrete latents, and the library has an automatic guide for discrete sites (`autoDiscrete`), the exact-or-score ELBO (`traceDiscrete`), VIMCO, and the Concrete and straight-through estimators with a check that says where a relaxation is valid; the matrix runs them on the mixture targets, with the labels compared with their exact probabilities on `mixture-labels`. Partly because REBAR, RELAX and the network baseline of NVIL are not built (rows of their own), the straight-through gradient is biased as its entry says and its cells on the labels are wrong, and the Concrete relaxation is refused by the model that compares or indexes by the label.",
      size: 'medium',
      markers: [
        'kind:svi-straight-through & verdict:wrong',
        'estimator:straightThrough & verdict:wrong',
        'estimator:relaxed & verdict:wrong',
        'kind:svi-relaxed & verdict:wrong',
        'target:mixture-labels & verdict:wrong',
        'target:mixture-labels & verdict:unconverged',
      ],
    },
    {
      id: 'no-clipping-warmup',
      audit: 19,
      title: 'No gradient clipping, warm-up, iterate averaging or initialisation knob, though the pieces exist',
      kind: 'missing-capability',
      status: 'partly',
      summary:
        "`clipByGlobalNorm` is not offered; the guides' `init` and `initScale` are not knobs; the schedules have warm-ups but the plain method has no schedule knob in the suite's settings. The suite finds the cost of the missing iterate averaging: a fit is the last iterate of Adam at a fixed rate with a few particles, which wobbles around the optimum (a mean error of 0.1 to 0.5 reference sds and an sd ratio of 0.75 to 1.3 on a target the family contains), so many cells miss the tolerance by a little.",
      plan: 'Wave 2c added `clipNorm`, `warmup`, `average` (a running average of the parameters) and `initScale` as knobs, all off by default; since wave 2e the matrix turns each on (`~clip`, `~warmup`, `~average`) on the mean-field, full-rank and structured settings. Averaging does what it was made for: the mean-field fit of the radon model (mean error 0.6 to 0.3 reference sds) and the three guides on the subsampled regression (1.1 to 1.2 to 0.1 to 0.3) come inside the tolerance, so two more cells of the mean-field setting agree and one of the full-rank one (one fewer of the structured one, which averaging moves the other way on the stochastic-volatility and the ar1 targets); a warm-up of 50 steps gains one cell of the mean-field setting and none elsewhere, and clipping at 10 adds wrong cells (mean-field 2 to 3, full-rank 2 to 5). What is left is that the knobs are off by default, so a user who does not know them still gets the last iterate of Adam, and that the Gaussian processes and the funnels do not respond to any of them.',
      size: 'small',
      markers: [
        'verdict:wrong & miss:near',
        'verdict:unconverged & miss:near',
        'target:linear-regression-large-data & verdict:wrong',
        'target:linear-regression-large-data & verdict:unconverged',
        'kind:svi-mixture & verdict:wrong',
      ],
    },
    {
      id: 'validation-thin',
      audit: 20,
      title: 'Validation of SVI is thin',
      kind: 'infrastructure',
      status: 'closed',
      summary:
        'SBC on one 1-D model; plans on 5 of 27 models; nothing that isolated one guide or one estimator against a reference. Wave 2a built the suite: targets with references and declared differences, settings read from the registry, the matrix, the digest and the status page.',
      plan: 'Done in wave 2a (this suite); variational SBC is wave 2d.',
      size: 'large',
      markers: [],
    },
    {
      id: 'hand-built-arrays',
      audit: 21,
      title: 'Hand-built arrays in VI code, which no scan reports',
      kind: 'infrastructure',
      status: 'closed',
      summary:
        '144 candidate lines in the 16 files (`engines/svi.ts`, `svi-natural.ts`, `elbo-enum.ts`, `elbo-graph.ts`, `guides-structured.ts`).',
      plan: "Done in wave 3a: the variational files are written with tensor operations (143,708 baseline values identical). The mean-field arrays of the pgm domain, a third of the audit's candidate lines, are a decision of that domain: gap pgm-mean-field-arrays.",
      size: 'medium',
      markers: [],
    },
    {
      id: 'untyped-parameters',
      audit: 22,
      title: "No typed structure for a guide's parameters",
      kind: 'infrastructure',
      status: 'closed',
      summary:
        'Constrained and unconstrained values are one type, parameters are records of tensors keyed by strings, and shapes are checked at run time; `initParams` ignores an unknown name.',
      plan: 'Done in wave 3a: the typed `GuideParams` spec with constrained and unconstrained tags, checked shapes, a typed optimiser state and draw checks at the ELBO boundary. An `initParams` name that no guide has is still ignored silently: gap init-params-unknown-name.',
      size: 'large',
      markers: [],
    },
    {
      id: 'vmp-quality',
      audit: 23,
      title:
        'VMP runs on a spec only, is poor on mixtures, scale mixtures and hierarchies, and 10 of 102 atoms are refused',
      kind: 'quality',
      status: 'partly',
      summary:
        'Radon mean error 53.8 with sd ratio up to 4.2; clutter 4.4; `spike-and-slab-learned` mean error 77,413 reference sd; 5 of 91 atoms above 2 reference sd; 39 with an sd ratio below 0.8; refusals: hard comparisons, opaque functions, `mvn-sd-corr`, the Weibull, the ordinal cut points.',
      plan: 'Wave 4a built stochastic natural-gradient VI over a compiled factor graph (`svi-graph`), structured VMP and collapsed VI (`svi-collapsed`); the matrix runs the first on the 35 targets (eleven agree, one differs as declared and 23 are refused by its check; the five conjugate pairs, whose graph has no local variable, threw at first and agree since: gap svi-graph-no-local-edge) and the second on none (it needs a Dirichlet-categorical latent that no target has: gap collapsed-vi-has-no-target). The plain `vmp` method is as it was (19 agree, 7 are wrong on the mixtures, the scale mixtures and the network); a method kind that reads a program, not only a spec, is not built.',
      size: 'medium',
      markers: ['kind:vmp & verdict:wrong', 'kind:vmp & verdict:diverged', 'kind:vmp & verdict:unconverged'],
    },
    {
      id: 'network-accepted',
      audit: 24,
      title: 'SVI accepts the Bayesian neural network and gives a wrong answer without a warning',
      kind: 'quality',
      status: 'partly',
      summary:
        'Mean errors of 1.1 to 2.5 reference sd on the five function values for the guides run, except iaf (0.73) and delta (0.13); Pathfinder 0.36; EP refuses it with a reason (`network-layer-modes`).',
      plan: 'Wave 3d built the variational layers (Bayes by Backprop, local reparameterisation, flipout, the last-layer Laplace), and the matrix runs Bayes by Backprop on the network target beside the plain guides; its fit is no closer to the stored NUTS reference than the mean-field guide (the function values are overconfident away from the data), so the cell is claimed here. What is left is the `check` hint for networks and the refusal by the plain guides, which is not written, and the curvature of the whole network (a row of its own).',
      size: 'small',
      markers: [
        'difficulty:identifiability & verdict:wrong',
        'difficulty:identifiability & verdict:unconverged',
        'difficulty:identifiability & verdict:diverged',
      ],
    },
    {
      id: 'no-latent-model-disagreement',
      audit: 25,
      title: 'svi() and the method disagree on a model with no continuous latent',
      kind: 'quality',
      status: 'closed',
      summary:
        'The method refuses `gaussian-hmm` ("no continuous latent nodes"); `svi()` runs 2,000 steps over no parameters and returns the exact evidence, and with `autoMultivariateNormal` it throws "concat: need at least one value". The suite has no target without a continuous latent.',
      plan: "Done in wave 2c: svi() refuses a model with no continuous latent site with the method's sentence.",
      size: 'small',
      markers: [],
    },
    {
      id: 'flow-cost',
      audit: 26,
      title: 'Flow guides cost 6 to 8 times a Gaussian guide and the particle loop is in JavaScript',
      kind: 'quality',
      status: 'investigating',
      summary:
        "Median seconds 6.5 (iaf) and 8.0 (planar) against 1.05 (tuned); 69 s for iaf on stochastic volatility; `elbo.ts` runs `particle` once per particle, re-tracing the program. At the suite's budget (250 steps, learning rate 0.02) the flows have not converged on the ten-dimensional targets, so their cells there are wrong or unconverged; they need 600 to 900 steps. The coupling and the IAF flows are flagged `diverged` by the driver on the high-dimensional targets and the funnels at the suite's rate of 0.02, and the planar and radial flows stop short of the posterior at 250 steps.",
      plan: 'Wave 4b: faster flow layers (spline, MAF) and a vectorised particle loop; profile first.',
      size: 'medium',
      markers: ['family:flow & verdict:wrong', 'family:flow & verdict:unconverged', 'family:flow & verdict:diverged'],
    },
    {
      id: 'missing-pieces',
      audit: 27,
      title: 'Wanted pieces of the variational family do not exist',
      kind: 'missing-capability',
      status: 'partly',
      summary:
        'No Bayes-by-backprop layer, no stochastic variational GP, no variational filter, no wake-sleep, no automatic discrete guide.',
      plan: 'Wave 3b built deterministic ADVI with linear response, the forward KL (the wake-phi step of reweighted wake-sleep), CUBO, the f-divergences, the tail-adaptive weights, VIMCO and the relaxed discrete sites; wave 3c the stochastic variational GP; wave 3d Bayes by Backprop. Wave 4b is on the hierarchical, semi-implicit and boosted guides, SVGD and the flows, and the variational filter is in no wave. What was wanted and not built is listed in `vi-gaps-found.ts`.',
      size: 'large',
      markers: [],
    },
    {
      id: 'documents-stale',
      audit: 28,
      title: 'The documents that describe SVI are out of date, and there was no generated status file',
      kind: 'documentation',
      status: 'closed',
      summary:
        '`algorithms.md` section C says TraceGraph_ELBO is "new / partial" and `inventory.md` lists it as absent; both exist. The generated status file now exists (`vi-status.md`); the two documents were rewritten where they were stale (the estimators, guides and methods the programme built).',
      plan: 'Done: `algorithms.md` section C, `inventory.md` and `svi.md` section 7 say what the programme built (wave 5 of the plan, the documents part, done with the suite wave 2e).',
      size: 'small',
      markers: [],
    },
    {
      id: 'naming',
      audit: 29,
      title: 'Naming inside the family is inconsistent',
      kind: 'documentation',
      status: 'closed',
      summary:
        '`optimizer` against `optimiser`, `guide` against `family`, `stickingTheLandingMethod`, the tape prefix `svi/` over nine algorithms. Wave 1 accepts `optimiser` with `optimizer` as an alias and gives `svi-natural` a `guide` knob; the tape prefix and the method names stay.',
      plan: 'Done in wave 1 as far as it goes.',
      size: 'small',
      markers: [],
    },
    {
      id: 'conjugate-natural-coverage',
      audit: 30,
      title: 'svi-conjugate-natural is the only SVI method with an exact result and applies to 3 of 27 models',
      kind: 'missing-capability',
      status: 'partly',
      summary:
        'It refuses 24 with "no usable conjugate structure for ...", and the reason does not say which factor breaks the conjugacy.',
      plan: 'Wave 4a gave the refusal of `svi-conjugate-natural` its cause (`conjugateNaturalVerdict` names the factor that breaks the conjugacy) and added `svi-graph`, which applies where the natural-gradient step is not conjugate (six more targets agree); `svi-conjugate-natural` applies to five of the 35 targets and refuses 30. The coverage of an exact method beyond conjugate-exponential models is not wider.',
      size: 'medium',
      markers: [],
    },
    {
      id: 'optimiser-sensitivity',
      title:
        'The plain gradient optimisers at a fixed rate are not converged, or diverge, where the problem is not at the scale the rate suits',
      kind: 'quality',
      status: 'open',
      summary:
        "Found by the suite. SGD at 0.01, RMSprop at 0.01, Adagrad at 0.1 and the ADVI step sequence at 0.1 are the audit's settings for the mean-field guide; at the suite's 400 steps they leave stiff or large targets short of the posterior (the largest mean error over the coordinates is 0.3 to 2 reference sds on the fifty-dimensional Gaussian, the Poisson regression and the Gaussian processes). Measured for SGD at 0.01, 0.003, 0.001, 3e-4 and 1e-4: no rate suits the targets together. 0.01 is flagged diverged within two to four steps on the Poisson regression and the neural network (the wave 2c monitor does that), 3e-4 converges on the Poisson regression (mean error 0.01) and not on the network (1.2), and the ordered mixture and the Gaussian process want 3e-3 to 1e-3 and settle at none of them within 400 steps.",
      plan: "Decided against a default rate per optimiser: the step size of plain SGD is set by the curvature of the model, not by the optimiser, so any constant either diverges on one target or does not settle on another, and Adam's numbers must not move. Declared instead: the targets whose SGD cell diverges or misses name it (`expect` with the optimiser selector, the divergence as `ends: 'diverged'`), the knob text of `learningRate` says so and names the choice (an adaptive optimiser, or a rate from the curvature). What stays open is the other fixed-rate optimisers (RMSprop, Adagrad, ADVI), whose cells say `unconverged` or sit a fraction of a standard deviation off: not in a wave of the programme yet is a step size from the scale of the problem (a rate finder, or a step-size sequence from the first gradients).",
      size: 'small',
      markers: [
        'setting:@sgd & verdict:wrong',
        'setting:@sgd & verdict:unconverged',
        'setting:@sgd & verdict:diverged',
        'setting:@rmsprop & verdict:wrong',
        'setting:@rmsprop & verdict:unconverged',
        'setting:@adagrad & verdict:wrong',
        'setting:@adagrad & verdict:unconverged',
        'setting:@advi & verdict:wrong',
        'setting:@advi & verdict:unconverged',
      ],
    },
    {
      id: 'laplace-degenerate-mode',
      title: 'A point fit (MAP, Laplace) ends in the neck of a funnel, where the density is unbounded',
      kind: 'quality',
      status: 'closed',
      summary:
        "Found by the suite, with the audit's evidence (radon: sd 0, mean error 35; the non-centred eight schools: mean error 12.3). On a centred hierarchy the log density grows without bound as a scale goes to 0 (or into a spike of vanishing width: Neal's funnel), so the mode is in the neck, there is no point for MAP and no Gaussian for Laplace: the problem is ill-posed there, not merely inaccurate. The Laplace method ended `completed` with a normal of covariance 1e-30, and the point-mass guide ran into the neck on the centred eight schools. Of the 11 cells the gap first claimed, three were this (Neal's funnel and radon under Laplace, the point mass on the centred eight schools; the centred eight schools under Laplace was already declared and now ends diverged too), two were the fixed budget of 50 steps (the optimiser was still climbing on fifty coordinates and the volatility model, and the posterior was its point estimate with sd 0), and the other six are what a mode and a Gaussian of its curvature are (a joint mode is not the mode of a marginal, a mode is not a mean, a hump is not a posterior).",
      plan: "Closed in wave 2e. The Laplace method now reads `diagnoseMode` at the Hessian: a degenerate mode (a scale ran to the boundary, or the curvature is singular) ends the run `diverged` with a posterior that has no draws and says why (`the log density increases without bound towards a scale of 0, as in the neck of a funnel ...; use the non-centred parameterisation, or a sampler`), with the mode it reached, and its `check` says so for a hierarchical model; the one-call `laplaceApproximation` keeps its report in the diagnostics. The matrix reads that status: the targets declare `ends: 'diverged'` for the Laplace and point-mass settings on the centred eight schools, Neal's funnel and radon, so those cells show as declared with the library's reason; the non-centred forms are unchanged. The Laplace setting's budget is 1002 steps (the method's own iteration cap and the Hessian; it stops when the optimiser does), and a partial posterior is read as `stopped`, so a run the budget ended before the Hessian is `unconverged`; the six cells of a mode against a mean are declared by their targets with the reason. The markers stay so that the cells of an older digest are still claimed.",
      size: 'small',
      markers: [
        'kind:laplace & verdict:wrong',
        'kind:laplace & verdict:diverged',
        'kind:laplace & verdict:unconverged',
        'family:point & verdict:diverged',
        'family:point & verdict:wrong',
      ],
    },
    {
      id: 'pathfinder-quality',
      title: 'Pathfinder is too narrow or off in the mean where the posterior has many strongly dependent coordinates',
      kind: 'quality',
      status: 'closed',
      summary:
        'Found by the suite. On the fifty-dimensional correlated Gaussian its sd ratios went down to 0.29 and the largest mean error was 0.43 reference sds. The cause is the history of the L-BFGS paths: the covariance of each normal is the scaled identity updated by the curvature pairs the optimiser keeps, ten by default, so it can describe ten directions of the dependence of fifty coordinates (a history of 25 gave 0.38, of 50 gave 0.54 at 40 iterations; 150 iterations with a history of 50 gave sd ratios of 0.89 to 1.19 and a mean error of 0.22). The importance weights are logged and applied (Pareto-smoothed), which corrects a normal that is close, not one that misses most of the correlation. The two Gaussian processes are a different thing: the length scale is positive and skewed and the centred form is funnel-like.',
      plan: 'Closed in wave 2e. The default history is now the larger of 10 and the number of coordinates, at most 100 (`memory: 0` is that rule, in the engine and the method), which is the whole of the dependence a path of that many iterations can see; with at most 10 coordinates it is the 10 it was, bit for bit. On the fifty-dimensional target the cell agrees (40 iterations: mean error 0.59, sd ratios 0.54 to 1.00; 150 iterations: 0.22 and 0.89 to 1.19), and the volatility model and the thirty-feature logistic regression move closer to the reference. The two Gaussian-process cells are declared by their targets (the centred one is funnel-like, off by two sds in the length scale at any history; the non-centred one sits 0.6 to 0.7 sds off, at the edge of the tolerance). The markers stay so that the cells of an older digest are still claimed.',
      size: 'medium',
      markers: [
        'kind:pathfinder & verdict:wrong',
        'kind:pathfinder & verdict:diverged',
        'kind:pathfinder & verdict:unconverged',
      ],
    },
    {
      id: 'high-dimension-budget',
      title: 'The plain estimators are not converged at a fixed small budget on thirty and fifty coordinates',
      kind: 'quality',
      status: 'open',
      summary:
        "Found by the suite. At 400 steps, 4 particles and Adam at 0.05 the fifty-dimensional correlated Gaussian, the thirty-dimensional logistic regression and the stochastic-volatility model are not fitted to the suite's tolerance by many settings: the largest of thirty or fifty mean errors is 0.4 to 0.6 reference sds. Measured at three times the steps (the cap), per target: the logistic regression gains five agreeing cells (the defaults, importance weighted, Renyi, VIMCO, Adagrad) and two unconverged cells settle as wrong (the full-rank guide, forward KL); the volatility model gains the low-rank and the structured guides at twice the steps and little more at three (the defaults of svi() need three); the fifty-dimensional Gaussian gains none, so its cells are not a matter of the budget. What the cells that remain show is the settings: sticking the landing with a full-rank or structured guide gets wider as it runs on every one of the three targets (sd ratios of up to 10 at 400 steps and up to 17 at 1200 on the Gaussian), the full-rank guide at Adam 0.05 is up to twice as wide as the reference on the logistic regression, the flows end diverged or off, and the divergence measures (forward KL, CUBO) miss by a large margin. Laplace and Pathfinder were the fixed budget of their own methods (50 steps; a history of 10) and are closed under their gaps.",
      plan: "Part closed in wave 2e: the targets declare their budget from the measurements (`budget: 3` on the logistic regression and `budget: 2` on the volatility model, about two and a half and two times the seconds of those targets; none on the fifty-dimensional Gaussian, where it does not help), and the Laplace setting's budget is the method's own cap. Open: the fits that get worse with steps (sticking the landing with a full-rank or structured guide on thirty or fifty coordinates), which is not a matter of the budget and has not been investigated beyond the measurement; not in a wave of the programme yet.",
      size: 'medium',
      markers: ['difficulty:high-dimensional & verdict:wrong', 'difficulty:high-dimensional & verdict:unconverged'],
    },
  ]
}

/** The gaps as written: everything but the cells they claim, which the matrix gives. */
const rows = (): readonly Row[] => [...auditRows(), ...foundRows]

/**
 * The gaps, in the order of the audit's table. `claims` is empty here: it is derived from the matrix by `viGapsRefusing`.
 *
 * @concept variational-inference
 * @index table The VI gaps: audit rows and suite findings, with wave, plan, markers.
 * @example
 * ```ts
 * import { viGaps } from 'omai-engine/probprog/variational'
 * viGaps.every((g) => g.plan.length > 0 && g.summary.length > 0) // => true
 * ```
 */
export const viGaps: readonly ViGap[] = rows().map((g) => ({ ...g, claims: [] }))

/**
 * The gaps with the cells each claims, read from a matrix: a cell is `target / setting`, and a gap claims the failing and
 * refused cells that one of its markers matches.
 *
 * @param cells - The cells of a matrix.
 * @returns The gaps, with `claims` filled in.
 * @concept variational-inference
 * @example
 * ```ts
 * import { viGapsRefusing } from 'omai-engine/probprog/variational'
 * const cell = { target: 't', difficulty: 'conjugate', setting: 'method:svi-natural[meanField]', family: 'mean-field', kind: 'svi-natural', verdict: 'wrong', reason: 'x', quantities: 1, steps: 1, status: 'completed', seconds: 0 } as const
 * viGapsRefusing([cell]).filter((g) => g.claims.length > 0).map((g) => g.id) // => ['natural-gradient-silent-divergence']
 * ```
 */
export function viGapsRefusing(cells: readonly ViCell[]): readonly ViGap[] {
  const failing = cells.filter((c) => c.verdict !== 'agrees' && c.verdict !== 'differs as declared')
  return rows().map((g) => ({
    ...g,
    claims: failing.filter((c) => claims(g, c)).map((c) => `${c.target} / ${c.setting}`),
  }))
}

/**
 * The failing cells that no gap claims: a `wrong` or `diverged` cell nobody has written down (an `unconverged` cell says itself that
 * the run did not settle, and is claimed where a gap applies). A test holds this empty.
 *
 * @param cells - The cells of a matrix.
 * @returns The cells as `target / setting`.
 * @concept variational-inference
 * @example
 * ```ts
 * import { unclaimedFailures } from 'omai-engine/probprog/variational'
 * const cell = { target: 't', difficulty: 'conjugate', setting: 's', family: 'mean-field', verdict: 'wrong', reason: 'x', quantities: 1, steps: 1, status: 'completed', seconds: 0 } as const
 * unclaimedFailures([cell]) // => ['t / s']
 * ```
 */
export function unclaimedFailures(cells: readonly ViCell[]): readonly string[] {
  const list = rows()
  return cells
    .filter((c) => c.verdict === 'wrong' || c.verdict === 'diverged')
    .filter((c) => !list.some((g) => claims(g, c)))
    .map((c) => `${c.target} / ${c.setting}`)
}
