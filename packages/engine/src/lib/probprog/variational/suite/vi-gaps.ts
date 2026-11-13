/**
 * What variational inference in omai cannot do yet, and what it does less well than it should, as data the status page shows
 * and a test holds to account: every cell of the matrix that is `wrong`, `diverged` or `unconverged` is claimed by at least one
 * gap, so a failure is never an orphan, and every gap says why, how it would be closed, how big that is, in which wave of the
 * programme (`docs/probprog/svi.md` section 5) and where it stands. The rows are the thirty gaps of the audit
 * (`docs/probprog/svi-audit.md` section 6, with its numbers, wording and evidence) and the shortfalls that the suite itself
 * found beyond them. The prose is written by hand; which cells a gap claims is not: a gap carries `markers`, phrases that
 * identify its cells (a setting, a guide, an estimator, a target, a difficulty, a verdict, a sentence of the reason), and
 * `viGapsRefusing` reads the matrix against them. When a wave closes a gap its row is edited (status `closed`) or removed;
 * counts and dates do not belong in the prose (`docs/probprog/vi-status.md` is generated from the matrix).
 *
 * A marker is one or more conditions joined by ` & `, each `field:phrase`, matched as a substring of that field of the cell
 * (`verdict`, `setting`, `guide`, `estimator`, `kind`, `target`, `difficulty`, `family`, `reason`): `kind:svi-natural & verdict:wrong`
 * claims every wrong cell of the natural-gradient method.
 *
 * @index module The gaps of variational inference in omai, each with kind, size, wave, plan and the cells it claims.
 */

import type { ViCell } from './vi-matrix.ts'

/** What kind of shortfall: a missing capability, a quality problem (a result is wrong, slow or unstable), infrastructure or documentation. */
export type ViGapKind = 'missing-capability' | 'quality' | 'infrastructure' | 'documentation'

/** Where a gap stands: closed (a wave has done it), investigating (a wave is on it), queued (a wave is planned), open (no plan to start yet). */
export type ViGapStatus = 'closed' | 'investigating' | 'queued' | 'open'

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
    reason: c.reason,
  }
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

/** The gaps as written: everything but the cells they claim, which the matrix gives. */
function rows(): readonly Row[] {
  return [
    {
      id: 'mixture-guide-bound',
      audit: 1,
      title: "The mixture guide's objective is not a lower bound",
      kind: 'quality',
      status: 'investigating',
      summary:
        "With K identical-looking components the ELBO exceeds the log evidence by about ln K, and the optimum puts the components on each other with equal weights on a unimodal posterior; the doc comment says the bound is below the mixture's own. Normal-normal: gap +0.670 (K=2), +1.075 (K=3), +1.363 (K=4) against ln K of 0.693, 1.099, 1.386; 6 of 13 models with a log evidence are above it (`elbo-enum.ts` has no log r(c given z) term).",
      plan: 'Wave 2b: fix the text and warn, then give the guide a valid bound (an auxiliary variational distribution over the component, as in Yin and Zhou 2018 or Jaakkola and Jordan 1998).',
      size: 'medium',
      markers: ['guide:autoMixtureNormal & verdict:wrong', 'guide:autoMixtureNormal & verdict:unconverged'],
    },
    {
      id: 'mean-field-discrete-latents',
      audit: 2,
      title: 'traceMeanFieldElbo does not enumerate the discrete latents of the model',
      kind: 'quality',
      status: 'investigating',
      summary:
        "On a mixture it is silently wrong: the ordered mixture's mean error is 8.0 reference sd and the ELBO gap -87 (the plain estimator: 0.09 and -0.6); the clutter problem's gap is -22.6 against -1.3. `elbo.ts` traces the model without `enumerate`. The estimator's registry check now refuses such a model, which the matrix shows; the method kinds do not consult it yet.",
      plan: 'Wave 2b: enumerate the finite discrete latents of the model in the mean-field estimator (as `particle` does) and let the method kinds consult the registry check.',
      size: 'small',
      markers: ['estimator:traceMeanField & reason:does not sum over the discrete latents'],
    },
    {
      id: 'natural-gradient-silent-divergence',
      audit: 3,
      title: 'svi-natural diverges silently on non-conjugate models and its check says it applies',
      kind: 'quality',
      status: 'investigating',
      summary:
        'Mean errors of 1e16, 3e5, 253, 2.5e4, 4e6 and 1.5e7 reference sd on gamma-Poisson, the ordered mixture, Poisson regression, radon, the neural network and the GP regression, all with status completed; the ELBO is -2.8e32 on Poisson. The loop flags only a non-finite ELBO and its first rate is 1.',
      plan: 'Wave 2c: a guard on the step (a smaller first rate, a check that the ELBO does not fall), a divergence verdict, and a `check` that says where the method applies.',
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
      status: 'investigating',
      summary:
        'An exploding run ends completed and a run that reaches a bad parameter throws from a distribution constructor: the coupling flow ends with ELBO -2.4e17 (non-centred funnel), sd ratio 9e29 (radon) and mean error 9e9 (item-response), all completed; 5 of 666 runs threw "normal: scale must be positive (got 0)" or "loc must be real (got NaN)".',
      plan: 'Wave 2c: detect a loss or parameter that leaves a sane range and an ELBO that falls for many steps, report diverged and stop, and catch the constructor errors as divergence.',
      size: 'small',
      markers: [
        'reason:the run threw',
        'guide:autoFlowNormal & verdict:wrong',
        'guide:autoFlowNormal & verdict:unconverged',
      ],
    },
    {
      id: 'tol-stopping-rule',
      audit: 5,
      title: 'The tol stopping rule is not usable: it can fire at step 2 and has no patience',
      kind: 'quality',
      status: 'investigating',
      summary:
        'Non-centred eight schools stopped at step 2 with sd ratios of 0.007 at tol 1e-3 and 1e-2; logistic regression at step 2 with mean error 4.3 at 1e-2; at 1e-5 it stopped at 70 to 218 steps with errors up to 0.43. The suite does not set tol, so no cell shows it.',
      plan: 'Wave 2c: a rule that looks at a window of the smoothed ELBO and waits a patience of steps.',
      size: 'small',
      markers: [],
    },
    {
      id: 'defaults-unconverged',
      audit: 6,
      title: 'The defaults give an unconverged fit and nothing says so',
      kind: 'quality',
      status: 'investigating',
      summary:
        'The svi() defaults (Adam 0.01, 2,000 steps, one particle) leave Poisson regression at mean error 1.42 (0.08 at rate 0.05) and the GP regression at 9.5 with status completed; `done` never returns converged at tol 0, and the tape has no stationarity measure.',
      plan: 'Wave 2c: defaults that converge on the small models, a converged or unconverged status from the gradient norm and the ELBO window, and the gradient norm on the plain method.',
      size: 'small',
      markers: ['setting:default & verdict:wrong', 'setting:default & verdict:unconverged'],
    },
    {
      id: 'no-restarts',
      audit: 7,
      title: 'The start decides the result and there is no restart or multi-start',
      kind: 'quality',
      status: 'investigating',
      summary:
        'GP regression with one configuration: mean error 7.5, 2.5 and 8.9 at seeds 0, 1 and 2, ELBO gaps -91.5, -8.2 and -135.5; EP has `epMultiStartMethod`, SVI has none, and initial locations are uniform on (-2, 2).',
      plan: 'Wave 2c: restarts from several starts keeping the best bound, and initialisation knobs.',
      size: 'medium',
      markers: ['target:gaussian-process & verdict:wrong', 'target:gaussian-process & verdict:unconverged'],
    },
    {
      id: 'no-fit-diagnostics',
      audit: 8,
      title: 'Nothing tells a user that a variational posterior is too narrow or poor',
      kind: 'missing-capability',
      status: 'investigating',
      summary:
        'Mean-field sd ratios of 0.34 to 0.46 (Poisson), 0.1 to 0.15 (centred funnel) and 0.24 to 1.5 (neural network); no Pareto k-hat or importance check on an SVI posterior although Pathfinder logs `pathfinder/paretoK` and `engines/importance.ts` has PSIS; `Posterior.logEvidence` is never set by SVI.',
      plan: 'Wave 2d: PSIS k-hat and importance-weighted evaluation for any guide, a bound estimate and `logEvidence` on the posterior, and variational SBC.',
      size: 'medium',
      markers: [],
    },
    {
      id: 'unstable-combinations-unrecorded',
      audit: 9,
      title: 'Guide, estimator and start combinations that are unstable are not recorded anywhere',
      kind: 'quality',
      status: 'investigating',
      summary:
        "Full-rank with sticking the landing at 0.05: sd 0.05 to 0.17 on the centred eight schools, mean error 8.1 on radon; the Laplace start: radon 6.5, stochastic volatility 3.1, threw on the centred eight schools; the coupling flow passes 2 of 7 friendly models; the methods' `check` looks at neither guide nor estimator. The registry now says what each entry is and the matrix measures the combinations; the rule-based refusals are not written.",
      plan: 'Wave 2d: a table of properties and rule-based refusals from the matrix (a combination that fails on a class of models says so before it runs).',
      size: 'medium',
      markers: [
        'setting:+laplace & verdict:wrong',
        'setting:+laplace & verdict:unconverged',
        'estimator:stl & guide:autoMultivariateNormal & verdict:wrong',
      ],
    },
    {
      id: 'importance-weighted-over-dispersion',
      audit: 10,
      title: 'importanceWeightedElbo is a choice of the plain svi method and over-disperses',
      kind: 'quality',
      status: 'investigating',
      summary:
        'Its pathwise gradient loses signal as particles grow: sd ratios 1.09 to 1.48 (logistic regression), 2.18 (ordered mixture) and 3.0 (neural network); the doubly reparameterised estimator is within 0.98 to 1.03 on logistic regression and up to 2.5 on the non-centred eight schools. The better estimator is in another method.',
      plan: 'Wave 2b: the doubly reparameterised gradient for the importance-weighted bound in the plain method, and the estimator note.',
      size: 'small',
      markers: [
        'estimator:importanceWeighted & verdict:wrong',
        'estimator:dreg & verdict:wrong',
        'estimator:renyi & verdict:wrong',
      ],
    },
    {
      id: 'delta-guide-bound-label',
      audit: 11,
      title: 'The point-mass guide\'s "ELBO" is on the tape as the bound',
      kind: 'documentation',
      status: 'investigating',
      summary:
        'Its number is the log joint at the mode: +25.5 nats above the log evidence on the centred eight schools, +18.9 on radon. The registry now declares `bound: none` for it; the tape still says "the estimated evidence lower bound".',
      plan: "Wave 2b: label what the tape reports by the entry's `bound` (`svi/elbo` is a bound only where the entry says so).",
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
      status: 'investigating',
      summary:
        'The last single ELBO estimate is the only number; the averaged bound is `finalElbo`, a function of the result only.',
      plan: 'Wave 2c (status) and wave 2d (the bound estimate and `logEvidence` on the posterior).',
      size: 'small',
      markers: [],
    },
    {
      id: 'loss-label',
      audit: 16,
      title: 'svi/loss is declared the surrogate loss and logged as minus the ELBO',
      kind: 'documentation',
      status: 'investigating',
      summary: 'They differ for svi-stl, svi-trace-graph and svi-trace-enum.',
      plan: 'Wave 2b: log what the estimator reports and name the surrogate.',
      size: 'small',
      markers: [],
    },
    {
      id: 'minibatch-index-draw',
      audit: 17,
      title: 'Minibatching is only through the program, has no knob, has one test and costs O(N) per step',
      kind: 'missing-capability',
      status: 'investigating',
      summary:
        'The index draw takes a full permutation of the plate for the model and again for the guide: 0.18 ms per step at n = 2,000 and 0.97 ms at n = 20,000; the methods run with `data` undefined. The suite has no subsampled target.',
      plan: 'Wave 2c: a draw without the full permutation, a subsample knob and a test against the full-data ELBO.',
      size: 'medium',
      markers: [],
    },
    {
      id: 'discrete-guides',
      audit: 18,
      title: 'No guide for discrete latents beyond enumeration and a hand-written score-function guide',
      kind: 'missing-capability',
      status: 'investigating',
      summary:
        'The relaxed distributions exist and nothing uses them; `guides.ts` refuses a discrete site that is not enumerable, and `maxCells` is 256.',
      plan: 'Wave 2b (mean field with discrete latents) and wave 3b (relaxed discrete sites, VIMCO).',
      size: 'medium',
      markers: [],
    },
    {
      id: 'no-clipping-warmup',
      audit: 19,
      title: 'No gradient clipping, warm-up, iterate averaging or initialisation knob, though the pieces exist',
      kind: 'missing-capability',
      status: 'investigating',
      summary:
        "`clipByGlobalNorm` is not offered; the guides' `init` and `initScale` are not knobs; the schedules have warm-ups but the plain method has no schedule knob in the suite's settings.",
      plan: 'Wave 2c: clipping, warm-up and iterate averaging as knobs of the driver.',
      size: 'small',
      markers: [],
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
      status: 'queued',
      summary:
        '144 candidate lines in the 16 files (`engines/svi.ts`, `svi-natural.ts`, `elbo-enum.ts`, `elbo-graph.ts`, `guides-structured.ts`).',
      plan: 'Wave 3a: the tensor sweep.',
      size: 'medium',
      markers: [],
    },
    {
      id: 'untyped-parameters',
      audit: 22,
      title: "No typed structure for a guide's parameters",
      kind: 'infrastructure',
      status: 'queued',
      summary:
        'Constrained and unconstrained values are one type, parameters are records of tensors keyed by strings, and shapes are checked at run time; `initParams` ignores an unknown name.',
      plan: 'Wave 3a: the typed `GuideParams` spec.',
      size: 'large',
      markers: [],
    },
    {
      id: 'vmp-quality',
      audit: 23,
      title:
        'VMP runs on a spec only, is poor on mixtures, scale mixtures and hierarchies, and 10 of 102 atoms are refused',
      kind: 'quality',
      status: 'queued',
      summary:
        'Radon mean error 53.8 with sd ratio up to 4.2; clutter 4.4; `spike-and-slab-learned` mean error 77,413 reference sd; 5 of 91 atoms above 2 reference sd; 39 with an sd ratio below 0.8; refusals: hard comparisons, opaque functions, `mvn-sd-corr`, the Weibull, the ordinal cut points.',
      plan: 'Wave 4a: SVI over a compiled factor graph, structured VMP and collapsed VI (and the gap `variational-rules` of the EP list).',
      size: 'medium',
      markers: ['kind:vmp & verdict:wrong', 'kind:vmp & verdict:diverged', 'kind:vmp & verdict:unconverged'],
    },
    {
      id: 'network-accepted',
      audit: 24,
      title: 'SVI accepts the Bayesian neural network and gives a wrong answer without a warning',
      kind: 'quality',
      status: 'queued',
      summary:
        'Mean errors of 1.1 to 2.5 reference sd on the five function values for the guides run, except iaf (0.73) and delta (0.13); Pathfinder 0.36; EP refuses it with a reason (`network-layer-modes`).',
      plan: 'Wave 3d: a `check` hint for networks, the refusal by the plain guides and variational layers (Bayes by Backprop, local reparameterisation, Laplace for networks).',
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
      status: 'investigating',
      summary:
        'The method refuses `gaussian-hmm` ("no continuous latent nodes"); `svi()` runs 2,000 steps over no parameters and returns the exact evidence, and with `autoMultivariateNormal` it throws "concat: need at least one value". The suite has no target without a continuous latent.',
      plan: 'Wave 2c: one rule for a model with nothing to fit.',
      size: 'small',
      markers: [],
    },
    {
      id: 'flow-cost',
      audit: 26,
      title: 'Flow guides cost 6 to 8 times a Gaussian guide and the particle loop is in JavaScript',
      kind: 'quality',
      status: 'queued',
      summary:
        "Median seconds 6.5 (iaf) and 8.0 (planar) against 1.05 (tuned); 69 s for iaf on stochastic volatility; `elbo.ts` runs `particle` once per particle, re-tracing the program. At the suite's budget (250 steps, learning rate 0.02) the flows have not converged on the ten-dimensional targets, so their cells there are wrong or unconverged; they need 600 to 900 steps.",
      plan: 'Wave 4b: faster flow layers (spline, MAF) and a vectorised particle loop; profile first.',
      size: 'medium',
      markers: ['family:flow & verdict:wrong', 'family:flow & verdict:unconverged'],
    },
    {
      id: 'missing-pieces',
      audit: 27,
      title: 'Wanted pieces of the variational family do not exist',
      kind: 'missing-capability',
      status: 'queued',
      summary:
        'No Bayes-by-backprop layer, no stochastic variational GP, no variational filter, no wake-sleep, no automatic discrete guide.',
      plan: 'Waves 3b (deterministic ADVI, forward KL and wake-sleep, CUBO, VIMCO), 3c (SVGP), 3d (variational layers) and 4b (hierarchical, semi-implicit and boosted guides, SVGD).',
      size: 'large',
      markers: [],
    },
    {
      id: 'documents-stale',
      audit: 28,
      title: 'The documents that describe SVI are out of date, and there was no generated status file',
      kind: 'documentation',
      status: 'open',
      summary:
        '`algorithms.md` section C says TraceGraph_ELBO is "new / partial" and `inventory.md` lists it as absent; both exist. The generated status file now exists (`vi-status.md`); the two documents are not rewritten.',
      plan: 'Wave 2a made the status file; wave 5 rewrites `algorithms.md` and `inventory.md`.',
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
      status: 'queued',
      summary:
        'It refuses 24 with "no usable conjugate structure for ...", and the reason does not say which factor breaks the conjugacy.',
      plan: 'Wave 4a: natural-gradient VI and message-passing VI joined (collapsed VI, structured VMP).',
      size: 'medium',
      markers: [],
    },
  ]
}

/**
 * The gaps, in the order of the audit's table. `claims` is empty here: it is derived from the matrix by `viGapsRefusing`.
 *
 * @concept variational-inference
 * @index table The gaps of variational inference, from the audit, with wave, plan, size and markers for the cells they claim.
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
 * The failing cells that no gap claims: a `wrong`, `diverged` or `unconverged` cell nobody has written down. A test holds this
 * empty.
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
    .filter((c) => c.verdict === 'wrong' || c.verdict === 'diverged' || c.verdict === 'unconverged')
    .filter((c) => !list.some((g) => claims(g, c)))
    .map((c) => `${c.target} / ${c.setting}`)
}
