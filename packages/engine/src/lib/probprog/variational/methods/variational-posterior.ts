/**
 * The one posterior builder of the variational methods: the guide's `Posterior` at the parameters of a state, and the `failed`
 * posterior that carries a reason when the guide cannot be read, which the methods of Laplace and Pathfinder return too. The
 * posterior says what happened: its `status` is the run's (`converged`, `diverged`, `completed` at the budget, from the
 * driver's signals where it gives them and from the state where it does not: `fitStatus`), the averaged bound estimate
 * rides in `diagnostics.finalElbo` and, for an objective that is a bound, in `logEvidence` with the kind stated in its
 * `method`. On request (`diagnose: true` in the knobs, or `diagnoseFit(posterior)`) it also carries the importance checks of the
 * guide: k-hat, ESS, the importance-weighted evidence, the gap to the ELBO and a verdict (`diagnostics.fit`), computed by
 * `diagnoseGuide`. Before the registry the plain, the extra, the natural-gradient Gaussian and the conjugate methods each had
 * a copy.
 */

import { type Estimate, type Json, OmaiError } from '../../../base/index.ts'
import { foldIn, type Key, key as makeKey } from '../../../random/index.ts'
import { bool, int, type Space } from '../../../space/index.ts'
import { type Tensor, toFlat, type Value } from '../../../tensor/index.ts'
import type { Config, RunStatus } from '../../../trace/index.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import type { Model } from '../../primitives.ts'
import { diagnoseGuide, diagnosticsJson } from '../diagnostics/fit-diagnostics.ts'
import { sviPosterior } from '../engines/svi.ts'
import type { AutoGuide } from '../guides/guides.ts'
import type { Bound } from '../registry/define.ts'
import { estimators } from '../registry/estimators.ts'
import { guides } from '../registry/guides.ts'

/** The key the methods read a guide at (a method's posterior is a function of the state, so the key is fixed). */
export const primeKey: Key = foldIn(makeKey(0), 0)

/** The key the importance checks of a posterior draw from by default (fixed, so that a diagnosis is reproducible). */
const diagnoseKey: Key = foldIn(makeKey(0), 0x6b68)

/** The nats by which a reported bound may exceed the importance-weighted evidence before it is called a violation (the noise of an averaged estimate). */
const BOUND_SLACK = 0.25

/** The draws of the importance checks when the knob is not given. */
const DEFAULT_DIAGNOSE_DRAWS = 1000

/**
 * What a state says about how its run went. The driver exposes its own verdict (`status`: `diverged`, `converged`, `budget`
 * or `stopped`, with a `reason`) and the averaged final bound (`finalElbo`); where it does not, the state's numbers are read.
 */
export interface FitSignals {
  /** The parameters on the unconstrained scale. */
  readonly params: Readonly<Record<string, Value>>
  /** The last single estimate of the bound, its moving average and the average before it. */
  readonly elbo: number
  readonly smoothed: number
  readonly previous: number
  /** The driver's verdict, when it gives one. */
  readonly status?: 'diverged' | 'converged' | 'budget' | 'stopped'
  /** The driver's reason, when it gives one. */
  readonly reason?: string
  /** The driver's averaged final bound estimate, when it gives one (otherwise the moving average `smoothed`). */
  readonly finalElbo?: number
}

/** How a run ended and why, in the words of the posterior's `status` and `diagnostics.statusReason`. */
export interface FitOutcome {
  readonly status: RunStatus
  readonly reason: string
}

const REASONS = {
  diverged: 'the bound or a parameter is not finite',
  converged: 'the smoothed bound settled within the tolerance',
  budget: 'the step budget ran out with no stopping rule met',
  stopped: 'the driver stopped the run by a rule of its own',
  none: 'no step has been taken yet',
} as const

/**
 * How a run ended, from the driver's signals where it gives them, else from the state: a non-finite bound or parameter is
 * `diverged`; a smoothed bound that moved by less than `tol` (relative) in the last step is `converged`; anything else is
 * `completed` (the budget ran out, or the run is still going, which a snapshot cannot tell from a state). This is the one place
 * the mapping lives: the signals of the driver plug into `FitSignals`.
 *
 * @param signals - The state (and the driver's verdict when it has one).
 * @param tol - The relative tolerance of the stopping rule (0: none).
 * @returns The status and the reason.
 * @concept variational-inference
 * @example
 * ```ts
 * import { fitStatus } from 'omai-engine/probprog/variational/methods'
 * const ok = { params: {}, elbo: -1, smoothed: -1, previous: -1 }
 * [fitStatus(ok).status, fitStatus({ ...ok, elbo: Number.NaN, smoothed: -1 }).status, fitStatus({ ...ok, elbo: -Infinity }).status] // => ['completed', 'completed', 'diverged']
 * ```
 */
export function fitStatus(signals: FitSignals, tol = 0): FitOutcome {
  const given = signals.status
  if (given !== undefined) {
    const status: RunStatus = given === 'budget' ? 'completed' : given
    return { status, reason: signals.reason ?? REASONS[given] }
  }
  if (Number.isNaN(signals.elbo)) return { status: 'completed', reason: REASONS.none }
  const bad = Object.values(signals.params).some((v) => toFlat(v).some((x) => !Number.isFinite(x)))
  if (!Number.isFinite(signals.elbo) || bad) return { status: 'diverged', reason: REASONS.diverged }
  if (
    tol > 0 &&
    Number.isFinite(signals.previous) &&
    Math.abs(signals.smoothed - signals.previous) <= tol * Math.max(1, Math.abs(signals.smoothed))
  )
    return { status: 'converged', reason: REASONS.converged }
  return { status: 'completed', reason: REASONS.budget }
}

/**
 * What the number a fitted guide reports is: `none` for a guide whose objective is not a bound (a point mass, the mixture
 * guide), else the bound of the estimator (`lower`, `upper`, `surrogate`), read from the registry tables. A guide written by
 * hand takes the estimator's.
 *
 * @param guideKind - The guide's `kind` (`custom` for a guide written by hand).
 * @param estimatorName - The estimator's `name` (`traceElbo`, ...).
 * @param config - The method's configuration, for an estimator whose bound depends on a knob.
 * @returns The bound.
 * @concept variational-inference
 * @example
 * ```ts
 * import { boundOf } from 'omai-engine/probprog/variational/methods'
 * [boundOf('autoNormal', 'traceElbo', {}), boundOf('autoDelta', 'traceElbo', {}), boundOf('autoNormal', 'stlElbo', {})] // => ['lower', 'none', 'surrogate']
 * ```
 */
export function boundOf(guideKind: string, estimatorName: string, config: Config): Bound {
  const guide = guides.entries.find((g) => g.name === guideKind || g.factory === guideKind)
  if (guide?.bound === 'none') return 'none'
  const estimator = estimators.entries.find((e) => e.factory === estimatorName)
  if (estimator === undefined) return 'none'
  return typeof estimator.bound === 'function' ? estimator.bound(config) : estimator.bound
}

/** How the importance checks are made when a posterior is diagnosed. */
export interface DiagnoseOptions {
  /** Draws of the guide (default 1000). */
  readonly draws?: number
  /** The key of the draws (default fixed, so a diagnosis is reproducible). */
  readonly key?: Key
  /** Also give the ELBO site by site, as `fit.sites` (default false: it evaluates the site densities of every draw again). */
  readonly bySite?: boolean
}

/** What a posterior built by {@link variationalPosterior} remembers about its fit, so {@link diagnoseFit} can run the checks. */
export interface FitInfo {
  /** The model, as the program the fit ran on (the importance checks evaluate it). */
  readonly program?: Model
  /** What the bound is (see {@link boundOf}); `none` and the default say the number is not a bound on the evidence. */
  readonly bound?: Bound
  /** The state's signals: the status, its reason and the averaged final bound are read from them. */
  readonly signals?: FitSignals
  /** The relative tolerance of the run's stopping rule, for {@link fitStatus}. */
  readonly tol?: number
  /** Diagnose the posterior as it is built (the `diagnose` knob); `true` takes the default draws, a number the draws. */
  readonly diagnose?: boolean | number
}

/** The record kept for each posterior of the builder: what the importance checks need. */
interface FitRecord {
  readonly guide: AutoGuide<void> | Model
  readonly params: Readonly<Record<string, Tensor>>
  readonly program: Model
  /** The averaged bound the run reported (NaN when the builder was not given the run's signals) and what it is. */
  readonly reported: number
  readonly bound: Bound
}

const records = new WeakMap<Posterior, FitRecord>()

/**
 * A posterior that says it failed: no sites, status `failed` and the reason in its diagnostics.
 *
 * @param engine - The engine that produced it (`svi`, `laplace`, `pathfinder`).
 * @param reason - Why.
 * @returns The posterior.
 * @example
 * ```ts
 * import { failedPosterior } from 'omai-engine/probprog/variational/methods'
 * [failedPosterior('svi', 'no starting point').status, failedPosterior('svi', 'no starting point').diagnostics] // => ['failed', { reason: 'no starting point' }]
 * ```
 */
export function failedPosterior(engine: string, reason: string): Posterior {
  return definePosterior({
    form: 'variational',
    engine,
    sites: [],
    status: 'failed',
    draws: {},
    diagnostics: { reason },
  })
}

/**
 * The averaged bound as the posterior's log evidence, with the kind of bound in its `method`; none for a number that is not a
 * bound. The loop's number is the bound for a lower bound and minus the bound for an upper one (the fit lowers it), so the
 * evidence of an upper bound is the averaged number with its sign changed.
 */
function boundEstimate(bound: Bound, value: number): Estimate | undefined {
  if (!Number.isFinite(value) || (bound !== 'lower' && bound !== 'upper')) return undefined
  return bound === 'lower'
    ? { value, method: 'ELBO: smoothed estimate of a lower bound on the log evidence (not an estimate of it)' }
    : { value: -value, method: 'CUBO: smoothed estimate of an upper bound on the log evidence (not an estimate of it)' }
}

/**
 * The variational posterior of a guide at constrained parameters, with the last ELBO estimate and the guide's kind in its
 * diagnostics; a guide that cannot be read at those parameters gives a `failed` posterior with the message. With `fit` it says
 * how the run went (`status`, `diagnostics.statusReason`), carries the averaged bound (`diagnostics.finalElbo`, and
 * `logEvidence` when the objective is a bound, its kind stated) and remembers what {@link diagnoseFit} needs; without it the
 * status is `completed`, as before.
 *
 * @param guide - An automatic guide or a guide written by hand.
 * @param params - The guide's parameters on the constrained scale.
 * @param elbo - The last single ELBO estimate of the run (`null` in the diagnostics when it is not finite).
 * @param fit - The run's signals, the model and the kind of bound, for a posterior that says what happened.
 * @returns The posterior.
 * @concept variational-inference
 * @example
 * ```ts
 * import { autoNormal, observe, sample } from 'omai-engine/probprog'
 * import { variationalPosterior } from 'omai-engine/probprog/variational/methods'
 * import { normal } from 'omai-engine/dists'
 * import { tensor } from 'omai-engine/tensor'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const params = { m_auto_loc: tensor(1), m_auto_scale: tensor(0.7) }
 * const lost = { params: {}, elbo: Number.NEGATIVE_INFINITY, smoothed: -2, previous: -2 }
 * [variationalPosterior(autoNormal(model), params, -2).status, variationalPosterior(autoNormal(model), params, -2, { signals: lost }).status] // => ['completed', 'diverged']
 * ```
 */
export function variationalPosterior(
  guide: AutoGuide<void> | Model,
  params: Readonly<Record<string, Tensor>>,
  elbo: number,
  fit: FitInfo = {},
): Posterior {
  try {
    const outcome = fit.signals === undefined ? undefined : fitStatus(fit.signals, fit.tol ?? 0)
    const final = fit.signals === undefined ? Number.NaN : (fit.signals.finalElbo ?? fit.signals.smoothed)
    const bound = fit.bound ?? 'none'
    const posterior = sviPosterior(guide as Model, undefined, params, {
      key: primeKey,
      status: outcome?.status ?? 'completed',
      diagnostics: {
        elbo: Number.isFinite(elbo) ? elbo : null,
        guide: (guide as Partial<AutoGuide<void>>).kind ?? 'custom',
        ...(fit.signals === undefined
          ? {}
          : {
              finalElbo: Number.isFinite(final) ? final : null,
              bound,
              statusReason: outcome?.reason ?? '',
            }),
      },
    })
    const evidence = boundEstimate(bound, final)
    const built = evidence === undefined ? posterior : { ...posterior, logEvidence: evidence }
    if (fit.program === undefined) return built
    records.set(built, { guide, params, program: fit.program, reported: final, bound })
    return fit.diagnose === undefined || fit.diagnose === false
      ? built
      : diagnoseFit(built, fit.diagnose === true ? {} : { draws: fit.diagnose })
  } catch (e) {
    return failedPosterior('svi', e instanceof Error ? e.message : String(e))
  }
}

/**
 * Run the importance checks of a fitted guide on the posterior a variational method built: k-hat, ESS, the importance-weighted
 * evidence, the gap to the ELBO and a plain-language verdict, put in `diagnostics.fit`, and `logEvidence` set to the
 * importance-weighted estimate (its `method` says so, and says when k-hat makes it unreliable). The posterior's `status` is the
 * run's and is not changed by the verdict: a fit that converged to a poor approximation is `converged` with `fit.flagged`.
 *
 * @param posterior - A posterior from a variational method of the library.
 * @param options - The draws (default 1000), the key, and `bySite` for the ELBO site by site in `fit.sites`.
 * @returns A posterior like the given one, with the checks in its diagnostics.
 * @throws OmaiError with code `value` for a posterior that no variational method built, and for fewer than 25 draws.
 * @concept variational-inference
 * @index function Importance checks of a variational method's posterior: k-hat, ESS, evidence, gap and a verdict.
 * @example
 * ```ts
 * import { diagnoseFit, sviMethod } from 'omai-engine/probprog/variational/methods'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const method = sviMethod(model)
 * const s = session(method, { steps: 1500, mode: 'eager', config: { learningRate: 0.05 } })
 * const post = diagnoseFit(method.posterior?.(s.state, s.config) ?? failedPosterior('svi', 'none'), { draws: 400 })
 * (post.diagnostics['fit'] as { khatLevel: string }).khatLevel // => 'good'
 * ```
 */
export function diagnoseFit(posterior: Posterior, options: DiagnoseOptions = {}): Posterior {
  const record = records.get(posterior)
  if (record === undefined)
    throw new OmaiError('value', 'diagnoseFit: this posterior was not built by a variational method of the library')
  const d = diagnoseGuide(record.guide as Model, record.program, {
    params: record.params,
    key: options.key ?? diagnoseKey,
    draws: options.draws ?? DEFAULT_DIAGNOSE_DRAWS,
    bySite: options.bySite === true,
  })
  const evidence = d.bound.logEvidence
  const base = Number.isFinite(evidence.value)
    ? {
        ...evidence,
        method: d.psis.reliable
          ? (evidence.method ?? '')
          : `${evidence.method ?? ''} (k-hat above its threshold: unreliable)`,
      }
    : undefined
  // The number the run reported against the evidence estimated from the guide: a lower bound cannot exceed it (up to noise).
  const excess = record.reported - evidence.value
  const noise = Math.max(BOUND_SLACK, 3 * (evidence.standardError ?? 0))
  const violated = Number.isFinite(excess) && record.bound !== 'upper' && excess > noise
  const fit = diagnosticsJson(d)
  const diagnostics: Record<string, Json> = {
    ...posterior.diagnostics,
    fit: {
      ...fit,
      ...(Number.isFinite(excess)
        ? { reportedBound: record.reported, boundExcess: excess, boundViolated: violated }
        : {}),
      verdict: violated
        ? `${d.verdict} The bound the run reported is ${excess.toFixed(2)} nats above the importance-weighted evidence, so it is not a lower bound for this guide.`
        : d.verdict,
    },
  }
  const diagnosed: Posterior = {
    ...posterior,
    diagnostics,
    ...(base === undefined ? {} : { logEvidence: base }),
  }
  records.set(diagnosed, record)
  return diagnosed
}

/** The knobs of a variational method that ask for the importance checks: the `diagnose` flag and the draws they use. */
export const diagnoseKnobs: Record<string, Space> = {
  diagnose: bool({
    default: false,
    label: 'diagnose the fit',
    description:
      'run the importance checks (k-hat, ESS, evidence, gap) on the posterior and offer them, with the ELBO by site, as the path svi/fit; off, nothing else changes',
  }),
  diagnoseDraws: int(25, 100_000, {
    default: DEFAULT_DIAGNOSE_DRAWS,
    label: 'draws of the diagnosis',
    description: 'draws of the guide the importance checks use',
  }),
}
