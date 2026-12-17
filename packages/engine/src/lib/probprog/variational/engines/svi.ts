/**
 * Stochastic variational inference on probabilistic programs (NumPyro's `SVI`): fit a guide's parameters by stochastic
 * gradient ascent on the ELBO, as a traced `sviAlgorithm` and the `svi` function that returns the parameters, the ELBO
 * trace and the variational posterior. Also the engine for the planner, which uses an automatic guide.
 */

import { valueAndGrad } from '../../../autodiff/index.ts'
import { allFinite as finiteNumbers, type Json, OmaiError } from '../../../base/index.ts'
import { bijectors, type Support } from '../../../dists/index.ts'
import {
  adam,
  applyUpdates,
  chain,
  clipByGlobalNorm,
  type GradientTransformation,
  incrementalUpdate,
} from '../../../optim/index.ts'
import { foldIn, type Key, normal } from '../../../random/index.ts'
import {
  add,
  cast,
  concat,
  mul,
  primalOf,
  stack,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  treeMap,
  type Value,
  zeros,
} from '../../../tensor/index.ts'
import {
  type Algorithm,
  channels,
  type RunStatus,
  runAlgorithm,
  stateFromJson,
  stateToJson,
} from '../../../trace/index.ts'
import { analyse, type ProgramAnalysis } from '../../analysis.ts'
import { type EngineRunOptions, feasibility, type InferenceEngine } from '../../engines/engine.ts'
import { enumerate, replay, seed, substitute, traceOf } from '../../handlers.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import type { Model } from '../../primitives.ts'
import { type ElboEstimator, traceElbo } from '../estimators/elbo.ts'
import { type AutoGuide, autoNormal } from '../guides/guides.ts'
import {
  constrain,
  constrainRecord,
  fromRecord,
  type GuideParams,
  mapTensors,
  toRecord,
} from '../params/guide-params.ts'
import { type OptimiserState, optimiserState, typedOptimiser } from '../params/optimiser-state.ts'
import { type GuideSpec, guideSpec, type Phase } from '../params/spec.ts'
import { blowsUp, isSettled, look, type Monitor, recentMean, recentMedian, startMonitor } from './_monitor.ts'

/** The parameters of a guide on the unconstrained scale, by name: the string-keyed form of a `GuideParams<'unconstrained'>`. */
export type SviParams = Readonly<Record<string, Value>>

/** Everything of a run that belongs to one start: the parameters, the optimiser and estimator states and what is watched. */
export interface SviRun {
  /** The guide's parameters on the unconstrained scale, typed per site (`sviParams` gives them as a record by name). */
  readonly params: GuideParams<'unconstrained'>
  /** The optimiser's state: a tree of tensors shaped by the parameters (see `OptimiserState`). */
  readonly optState: OptimiserState
  readonly elboState: unknown
  /** The last ELBO estimate (NaN before the first). */
  readonly elbo: number
  /** An exponential moving average of the ELBO with weight 0.1 on a new estimate (the tape's `svi/smoothed`). */
  readonly smoothed: number
  readonly previous: number
  /** Steps this start has taken (the warm-up and a restart's pilot count from it). */
  readonly tick: number
  /** What the driver watches of the objective: recent estimates, the moving average, block means. */
  readonly monitor: Monitor
  /** The parameters at the last estimate that was healthy, which a diverged run is rolled back to (null before the first). */
  readonly good: GuideParams<'unconstrained'> | null
  /** Why the run diverged (a sentence), or null while it has not. */
  readonly failure: string | null
  /** The stopping rule has fired (`tol`, `patience`, `minSteps`, `window`). */
  readonly stopped: boolean
  /** The running average of the parameters over the last `average` steps, or null when averaging is off. */
  readonly averaged: GuideParams<'unconstrained'> | null
}

/** The bookkeeping of a run with restarts: the pilots of the starts, then the best of them continues. */
export interface SviRestarts {
  /** The number of starts in all (the restarts plus the first). */
  readonly starts: number
  /** The start in progress; equal to `starts` once the pilots are over. */
  readonly index: number
  /** The start the run continues after the pilots (-1 while they are not over). */
  readonly winner: number
  /** The score of each finished pilot: the median of its last 31 ELBO estimates (NaN for a pilot that diverged). */
  readonly scores: Tensor
  /** The best pilot so far (null before the first finished), its start and its score. */
  readonly best: SviRun | null
  readonly bestIndex: number
  readonly bestScore: number
}

/**
 * The state of {@link sviAlgorithm}: the run of the start in progress and the bookkeeping of the restarts. The signals a
 * caller reads from it (`status` words, the number of restarts, the final smoothed ELBO) are `sviSignals`.
 */
export interface SviState extends SviRun {
  /** The restarts, or null for a run with one start (the default). */
  readonly restart: SviRestarts | null
}

/** A run as it is stored: the parameters (and those of the rollback and the average) as string-keyed records, as they have always been. */
interface WireRun extends Omit<SviRun, 'params' | 'optState' | 'good' | 'averaged'> {
  readonly params: SviParams
  readonly optState: unknown
  readonly good: SviParams | null
  readonly averaged: SviParams | null
  /** Set on the state, and (as a leftover of the step that made it) on the runs the restarts keep. */
  readonly restart?: WireRestarts | null
}

interface WireRestarts extends Omit<SviRestarts, 'best'> {
  readonly best: WireRun | null
}

/** A state, or a run a state holds, with its parameters as records: the form the state's codec writes, and the form every state stored before the typed spec has. */
function wireOf(s: SviRun & { readonly restart?: SviRestarts | null }): WireRun {
  const { restart: r, ...run } = s
  return {
    ...run,
    params: toRecord(s.params),
    good: s.good === null ? null : toRecord(s.good),
    averaged: s.averaged === null ? null : toRecord(s.averaged),
    ...(r === undefined
      ? {}
      : { restart: r === null ? null : { ...r, best: r.best === null ? null : wireOf(r.best) } }),
  }
}

/** The inverse of {@link wireOf}: the records bound to the guide's spec again. */
function fromWire(w: WireRun, spec: GuideSpec | undefined): SviRun & { readonly restart?: SviRestarts | null } {
  if (spec === undefined)
    throw new OmaiError(
      'value',
      'svi: a state cannot be restored before the algorithm has started a run (it has no guide spec yet)',
    )
  const { restart: r, ...run } = w
  return {
    ...run,
    params: fromRecord('unconstrained', spec, w.params),
    optState: optimiserState(w.optState),
    good: w.good === null ? null : fromRecord('unconstrained', spec, w.good),
    averaged: w.averaged === null ? null : fromRecord('unconstrained', spec, w.averaged),
    ...(r === undefined
      ? {}
      : { restart: r === null ? null : { ...r, best: r.best === null ? null : fromWire(r.best, spec) } }),
  }
}

/**
 * {@link sviAlgorithm}'s algorithm, with the codec of its state: `to` writes the parameters as the string-keyed records they have
 * always been and `from` binds them to the guide's spec again (which exists once `init` has run). A method that makes the run
 * resumable gives the codec to `restorable`; the algorithm itself has no `serialise`, so a plain run records no checkpoints.
 */
export type SviAlgorithm = Algorithm<SviState> & {
  readonly codec: { readonly to: (state: SviState) => Json; readonly from: (json: Json) => SviState }
}

/** Options of {@link sviAlgorithm} and {@link svi}. */
export interface SviOptions<D> {
  /** The guide (default `autoNormal(model)`). */
  readonly guide?: Model<D>
  readonly elbo?: ElboEstimator
  /** The optimiser on unconstrained parameters (default Adam with learning rate 0.01). */
  readonly optimiser?: GradientTransformation
  /** The American spelling of `optimiser`, kept so that code written before the family settled on one spelling still runs. */
  readonly optimizer?: GradientTransformation
  /** Steps (default 2000). */
  readonly numSteps?: number
  /**
   * Stop with `converged` when the moving average of the ELBO changes by less than this relative amount between two checks
   * (default 0: never). The average has a time scale of `window` steps and a check is made every `window` steps; the rule fires
   * after `patience` quiet checks in a row and not before `minSteps` steps.
   */
  readonly tol?: number
  /** The quiet checks in a row that stop a run when `tol > 0` (default 3). */
  readonly patience?: number
  /** No stop by `tol` before this many steps (default 100). */
  readonly minSteps?: number
  /** The time scale of the moving average the stopping rule reads and the spacing of its checks, in steps (default 50). */
  readonly window?: number
  /** Initial parameter values (constrained) by name, overriding the programs' initialisers. */
  readonly initParams?: Readonly<Record<string, TensorLike>>
  /**
   * The largest absolute value a parameter may take on the unconstrained scale; a step that takes one beyond it is not made and the
   * run ends `diverged` (default 1e6).
   */
  readonly maxParam?: number
  /**
   * How far below the recent median an ELBO estimate may fall, in units of the objective's scale, before the run is called
   * diverged (default 100; the scale is the larger of the median's magnitude, the robust spread and one).
   */
  readonly blowUp?: number
  /** Clip the global norm of the gradient to this before the optimiser (default 0: off). */
  readonly clipNorm?: number
  /** Scale the updates by `min(1, (t + 1) / warmup)` over the first `warmup` steps of a start (default 0: off). */
  readonly warmup?: number
  /**
   * Average the parameters over a window of this many steps (an exponential moving average, started as the plain mean) and
   * read the posterior at the average (default 0: off).
   */
  readonly average?: number
  /**
   * Starts beyond the first (default 0). Each start runs a pilot of `restartSteps` steps from its own initial parameters; the
   * one with the best score (the median of its last 31 ELBO estimates) continues for the rest of the budget. The pilots count
   * towards the budget.
   */
  readonly restarts?: number
  /** Steps of each pilot (default 100). */
  readonly restartSteps?: number
  /**
   * The size of the noise added to the unconstrained values of `initParams` at each restart (default 0.5); random starts are
   * independent draws and need none.
   */
  readonly restartPerturbation?: number
}

/**
 * Initial parameters of a model and guide: run the guide (seeded) and the model replayed on it, and collect every
 * param site with its support (NumPyro's `SVI.init`).
 *
 * @param key - The key of the initialisers.
 * @param model - The model.
 * @param guide - The guide.
 * @param data - The data.
 * @returns Constrained initial values and supports by name.
 * @concept variational-inference
 * @example
 * ```ts
 * import { autoNormal, initialParams, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const model = () => { sample('x', normal(0, 1)) }
 * Object.keys(initialParams(key(0), model, autoNormal(model), undefined).values) // => ['x_auto_loc', 'x_auto_scale']
 * ```
 */
export function initialParams<D = void>(
  key: Key,
  model: Model<D>,
  guide: Model<D>,
  data: D,
): { readonly values: Record<string, Value>; readonly supports: Record<string, Support> } {
  const values: Record<string, Value> = {}
  const supports: Record<string, Support> = {}
  const g = traceOf(seed(guide, foldIn(key, 0)), data)
  const m = traceOf(seed(replay(enumerate(model), g), foldIn(key, 1)), data)
  for (const t of [g, m])
    for (const site of t.sites.values()) {
      if (site.type !== 'param' || values[site.name] !== undefined) continue
      values[site.name] = primalOf(site.value)
      supports[site.name] = site.support
    }
  return { values, supports }
}

/**
 * The spec of the parameters of a guide on a model: what {@link initialParams} found, grouped into the typed sites of the
 * guide's family and checked against the guide's own declaration (its `paramsKind` and its sites), so a parameter of the wrong
 * shape is an `OmaiError` with code `shape` that names the site when the run starts.
 *
 * @param guide - The guide.
 * @param data - The data.
 * @param init - The initial values and supports of the guide's parameters (`initialParams`).
 * @returns The spec.
 * @throws OmaiError as {@link guideSpec} does.
 * @concept variational-inference
 * @index function The typed spec of a guide's parameters on a model, from its initial values.
 * @example
 * ```ts
 * import { autoNormal, guideSpecOf, initialParams, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const model = () => { sample('x', normal(0, 1)) }
 * const guide = autoNormal(model)
 * guideSpecOf(guide, undefined, initialParams(key(0), model, guide, undefined)).sites.map((s) => s.family) // => ['meanField']
 * ```
 */
export function guideSpecOf<D = void>(
  guide: Model<D>,
  data: D,
  init: { readonly values: Readonly<Record<string, Value>>; readonly supports: Readonly<Record<string, Support>> },
): GuideSpec {
  const auto = isAutoGuide(guide)
  return guideSpec(init.values, init.supports, {
    ...(auto && guide.paramsKind !== undefined ? { kind: guide.paramsKind } : {}),
    ...(auto ? { sites: guide.sites(data) } : {}),
  })
}

/** Every number of a parameter tree finite. */
function allFinite(tree: SviParams): boolean {
  // Read from the storage: the numbers are only looked at, at every step.
  for (const v of Object.values(tree)) if (!finiteNumbers(primalOf(v).data)) return false
  return true
}

/** Whether every number of a parameter tree is finite and no larger in magnitude than `limit`. */
function withinLimit(tree: SviParams, limit: number): boolean {
  for (const v of Object.values(tree)) {
    const data = primalOf(v).data
    for (let i = 0; i < data.length; i++) if (!(Math.abs(data[i] ?? Number.NaN) <= limit)) return false
  }
  return true
}

/** The sentence for the first parameter of a tree that is not finite or beyond the limit. */
function leaving(tree: SviParams, limit: number): string {
  for (const [name, v] of Object.entries(tree)) {
    for (const x of toFlat(primalOf(v)))
      if (!(Math.abs(x) <= limit))
        return Number.isFinite(x)
          ? `parameter ${name} reached ${x}, beyond ${limit}`
          : `parameter ${name} is not finite`
  }
  return 'a parameter left its limit'
}

const firstSentence = (e: unknown): string => (e instanceof Error ? e.message : String(e)).split('\n')[0] ?? ''

/**
 * Stochastic variational inference as a traced algorithm (NumPyro's `SVI`): each step estimates the ELBO's gradient
 * with respect to the unconstrained parameters (constrained parameters are their images through the bijectors of
 * their supports) and applies the optimiser. Records the ELBO, the loss and the gradient norm.
 *
 * The run watches itself and says how it ended. It stops with `diverged`, with the state rolled back to the last parameters
 * whose ELBO estimate was healthy, when an estimate or a gradient is not finite, when an estimate falls far below the recent
 * median (`blowUp`), when a step would take a parameter beyond `maxParam`, or when the estimator throws after the run has
 * started (a parameter that reaches a distribution constructor as a zero scale or a NaN). It stops with `converged` when
 * the moving average of the ELBO stays within `tol` for `patience` checks (never before `minSteps`). A run that uses its
 * budget is judged by `sviSignals`: it has converged when the ELBO is no longer rising significantly.
 *
 * The knobs `clipNorm`, `warmup` and `average` clip the gradient, ramp the step size up over the first steps and read the
 * parameters at their running average; `restarts` starts the run from several independent initial parameters for a pilot of
 * `restartSteps` steps each and continues the best. All are off by default, and the run is then the plain loop.
 *
 * @param model - The model.
 * @param data - The data.
 * @param options - Guide, estimator, optimiser, stopping rule, safeguards and initial parameters.
 * @returns The algorithm (run it with `runAlgorithm` and a step budget).
 * @concept variational-inference
 * @example
 * ```ts
 * import { observe, sample, sviAlgorithm } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 1) }
 * runAlgorithm(sviAlgorithm(model, undefined), { seed: 0, maxSteps: 5 }).steps // => 5
 * ```
 */
export function sviAlgorithm<D = void>(model: Model<D>, data: D, options: SviOptions<D> = {}): SviAlgorithm {
  const guide = options.guide ?? autoNormal(model)
  const estimator = options.elbo ?? traceElbo()
  const base = options.optimiser ?? options.optimizer ?? adam({ learningRate: 0.01 })
  const clipNorm = options.clipNorm ?? 0
  const optimizer: GradientTransformation<OptimiserState> = typedOptimiser(
    clipNorm > 0 ? chain(clipByGlobalNorm(clipNorm), base) : base,
  )
  const tol = options.tol ?? 0
  const rules = { tol, patience: options.patience ?? 3, minSteps: options.minSteps ?? 100 }
  const window = options.window ?? 50
  const maxParam = options.maxParam ?? 1e6
  const blowUp = options.blowUp ?? 100
  const warmup = options.warmup ?? 0
  const average = options.average ?? 0
  const starts = (options.restarts ?? 0) + 1
  const pilot = options.restartSteps ?? 100
  const perturbation = options.restartPerturbation ?? 0.5
  /** What the guide's parameters are, declared at the first start (the same at every start of a run: the guide is one). */
  let spec: GuideSpec | undefined
  /** A start: the guide's initial parameters at a key (the given ones, perturbed, for a restart) and a fresh optimiser state. */
  const startAt = (key: Key, restart: boolean): SviRun => {
    const init = initialParams(key, model, guide, data)
    const declared = guideSpecOf(guide, data, init)
    spec = declared
    // The values the run starts from, on the constrained scale: the guide's own, over which the given ones stand.
    const start: Record<string, TensorLike> = {}
    for (const [name, v0] of Object.entries(init.values)) start[name] = options.initParams?.[name] ?? v0
    const unconstrained = mapTensors(fromRecord('constrained', declared, start), 'unconstrained', (v, f) => {
      const u = primalOf(f.bijector.inverse(v))
      return restart && options.initParams?.[f.key] !== undefined && perturbation > 0
        ? primalOf(add(u, mul(normal(foldIn(key, 0x9e7), [...u.shape]), perturbation)))
        : u
    })
    return {
      params: unconstrained,
      optState: optimizer.init(toRecord(unconstrained)),
      elboState: estimator.init(),
      elbo: Number.NaN,
      smoothed: Number.NaN,
      previous: Number.NaN,
      tick: 0,
      monitor: startMonitor(window),
      good: null,
      failure: null,
      stopped: false,
      averaged: null,
    }
  }
  /** A run that diverged: rolled back to the last healthy parameters, with the reason. */
  const failed = (s: SviRun, reason: string): SviRun => ({ ...s, params: s.good ?? s.params, failure: reason })
  /** One step of the run in progress. `first` says that no start has had a healthy estimate yet, so an error is the model's. */
  const advance = (s: SviRun, key: Key, first: boolean, final: boolean): SviRun => {
    let est: { readonly elbo: number; readonly state: unknown } = { elbo: Number.NaN, state: s.elboState }
    let grad: Record<string, Value>
    const declared = s.params.spec
    const current = toRecord(s.params)
    try {
      grad = valueAndGrad((u: Record<string, Value>) => {
        const r = estimator.estimate(key, model, guide, data, constrainRecord(declared, u), s.elboState)
        est = r
        return r.loss
      })(current).grad as Record<string, Value>
    } catch (e) {
      // A run that has never had a healthy estimate has a model or a guide that does not work: that is an error, not a divergence.
      if (first && s.monitor.count === 0) throw e
      return failed(s, `the ELBO could not be evaluated: ${firstSentence(e)}`)
    }
    if (!Number.isFinite(est.elbo)) return failed(s, 'the ELBO is not finite')
    if (blowsUp(s.monitor, est.elbo, blowUp))
      return failed(s, `the ELBO fell to ${est.elbo}, far below its recent median`)
    if (!allFinite(grad)) return failed(s, 'the gradient is not finite')
    const looked = look(s.monitor, est.elbo, rules)
    const seen: SviRun = {
      ...s,
      elbo: est.elbo,
      smoothed: Number.isNaN(s.smoothed) ? est.elbo : 0.9 * s.smoothed + 0.1 * est.elbo,
      previous: s.smoothed,
      elboState: est.state,
      tick: s.tick + 1,
      monitor: looked.monitor,
      good: s.params,
      stopped: looked.stop && final,
    }
    const { updates, state } = optimizer.update(grad, s.optState, current)
    const ramp = warmup > 0 ? Math.min(1, (s.tick + 1) / warmup) : 1
    const moved = applyUpdates(current, ramp === 1 ? updates : treeMap((u) => mul(u, ramp), updates)) as SviParams
    if (!withinLimit(moved, maxParam)) return { ...seen, failure: leaving(moved, maxParam) }
    const params = fromRecord('unconstrained', declared, moved)
    const averaged =
      average > 0
        ? s.averaged === null
          ? params
          : fromRecord(
              'unconstrained',
              declared,
              incrementalUpdate(moved, toRecord(s.averaged), 1 / Math.min(s.tick + 1, average)) as SviParams,
            )
        : null
    return { ...seen, params, optState: state, averaged }
  }
  /** The state after the pilot of start `r.index` has ended: the next pilot, or the best pilot continued. */
  const afterPilot = (done: SviRun, r: SviRestarts, key: Key): SviState => {
    const score = done.failure === null ? recentMedian(done.monitor) : Number.NaN
    const scores = concat([r.scores, tensor([score])]) as Tensor
    const better = Number.isFinite(score) && (r.best === null || score > r.bestScore)
    const bookkeeping = better
      ? { best: done, bestIndex: r.index, bestScore: score }
      : { best: r.best, bestIndex: r.bestIndex, bestScore: r.bestScore }
    const next = r.index + 1
    if (next < r.starts) {
      const fresh = startAt(foldIn(key, 0x5a17 + next), true)
      return { ...fresh, elbo: done.elbo, restart: { ...r, ...bookkeeping, index: next, scores } }
    }
    const over = { ...r, ...bookkeeping, index: next, scores, winner: bookkeeping.bestIndex }
    if (bookkeeping.best === null) return { ...done, failure: 'every start diverged', restart: over }
    return { ...bookkeeping.best, restart: over }
  }
  return {
    name: 'svi',
    // The key keeps its old spelling: it is on every recorded run, and tapes and pages read it.
    config: { elbo: estimator.name, optimizer: base.name, tol } as Json,
    schema: channels({
      metrics: {
        elbo: { description: 'estimated evidence lower bound', direction: 'higher', quantity: 'objective' },
        loss: { description: 'surrogate loss (minus the ELBO)', direction: 'lower' },
      },
      tensors: { params: { role: 'param', description: 'unconstrained parameters' } },
    }),
    init: (key) => ({
      ...startAt(key, false),
      restart:
        starts > 1
          ? {
              starts,
              index: 0,
              winner: -1,
              scores: zeros([0]),
              best: null,
              bestIndex: -1,
              bestScore: Number.NaN,
            }
          : null,
    }),
    step: (s, ctx) => {
      const r = s.restart
      const piloting = r !== null && r.index < r.starts
      const next = advance(s, ctx.key, r === null || r.index === 0, !piloting)
      if (!piloting) return { ...next, restart: r }
      return next.failure !== null || next.tick >= pilot ? afterPilot(next, r, ctx.key) : { ...next, restart: r }
    },
    done: (s) => {
      if (s.failure !== null) return 'diverged'
      if (Number.isNaN(s.elbo)) return undefined
      if (!Number.isFinite(s.elbo)) return 'diverged'
      for (const v of s.params.tensors) if (!finiteNumbers(primalOf(v).data)) return 'diverged'
      return s.stopped ? 'converged' : undefined
    },
    reason: (s, _t, status) => {
      if (status === 'converged')
        return `the moving average of the ELBO stayed within ${tol} for ${rules.patience} checks in a row`
      return s.failure ?? 'the ELBO or a parameter is not finite'
    },
    observe: (s) => ({
      metrics: Number.isNaN(s.elbo) ? {} : { elbo: s.elbo, loss: -s.elbo },
      tensors: Object.fromEntries(
        Object.entries(toRecord(s.params)).map(([k, v]) => [`params.${k}`, { role: 'param' as const, value: v }]),
      ),
    }),
    codec: {
      to: (s) => stateToJson(wireOf(s)),
      from: (j) => fromWire(stateFromJson(j) as WireRun, spec) as SviState,
    },
  }
}

/** Why a run ended: its stopping rule fired, it diverged, or it used its budget. */
export type SviReason = 'converged' | 'diverged' | 'budget'

/** What a run says about how it ended, for the posterior's status and the tape (see {@link sviSignals}). */
export interface SviSignals {
  /**
   * `diverged`; `converged` when the stopping rule fired; at the budget, `completed` when the convergence criterion holds and
   * `stopped` when it does not (the objective was still rising).
   */
  readonly status: RunStatus
  readonly reason: SviReason
  /** The reason as a sentence (for the posterior's diagnostics): the failure of a diverged run, else what ended or stopped it. */
  readonly detail: string
  /** The convergence criterion: enough estimates, and the ELBO is not still rising significantly. */
  readonly settled: boolean
  /** The restarts begun beyond the first start (0 for a run without restarts). */
  readonly restarts: number
  /** The start the run is on, or after the pilots the one that won (0 without restarts). */
  readonly start: number
  /** The ELBO at the end of the run, smoothed: the mean of the last 31 estimates (all of them before that; NaN before the first). */
  readonly smoothedElbo: number
  /** Why the run diverged, or null. */
  readonly failure: string | null
}

/**
 * What a state of {@link sviAlgorithm} says about how its run ended: the status, the reason, whether the convergence
 * criterion holds, the number of restarts and the start that won, the final smoothed ELBO and the failure of a diverged run.
 * The criterion is a trend test on block means of the whole run: it holds when the run has had at least four windows of
 * estimates and the mean of the last quarter is not above the mean of the quarter before by more than three standard errors
 * and 0.2 percent of the objective's size.
 *
 * @param state - A state (the last one of a run, or any state along it) of `sviAlgorithm`, or of the natural-gradient algorithm, which
 *   has no restarts.
 * @param status - How the driver ended the run: `completed` when it used its budget (the default), `converged` or `diverged`.
 * @returns The signals.
 * @concept variational-inference
 * @example
 * ```ts
 * import { observe, sample, sviAlgorithm, sviSignals } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 1) }
 * const run = runAlgorithm(sviAlgorithm(model, undefined), { seed: 0, maxSteps: 20 })
 * const signals = sviSignals(run.state, run.status)
 * [signals.status, signals.reason] // => ['stopped', 'budget']
 * ```
 */
export function sviSignals(
  state: Pick<SviRun, 'monitor' | 'failure'> & { readonly restart?: SviRestarts | null; readonly stopped?: boolean },
  status: RunStatus = 'completed',
): SviSignals {
  const settled = isSettled(state.monitor)
  const r = state.restart ?? null
  const diverged = state.failure !== null || status === 'diverged'
  const reason: SviReason = diverged
    ? 'diverged'
    : status === 'converged' || state.stopped === true
      ? 'converged'
      : 'budget'
  const word: RunStatus = diverged
    ? 'diverged'
    : reason === 'converged'
      ? 'converged'
      : settled
        ? 'completed'
        : 'stopped'
  const detail = diverged
    ? (state.failure ?? 'the run diverged')
    : reason === 'converged'
      ? 'the moving average of the ELBO stayed within the tolerance'
      : settled
        ? 'the step budget ran out with the ELBO no longer rising'
        : 'the step budget ran out before the ELBO had stopped rising'
  return {
    status: word,
    reason,
    detail,
    settled,
    restarts: r === null ? 0 : Math.min(r.index, r.starts - 1),
    start: r === null ? 0 : r.index >= r.starts ? r.winner : r.index,
    smoothedElbo: recentMean(state.monitor),
    failure: state.failure,
  }
}

/**
 * The parameters a state reports: their running average when the run averages (`average`), else the current ones, on the
 * unconstrained scale.
 *
 * @param state - A state.
 * @returns The parameters by name.
 * @concept variational-inference
 * @example
 * ```ts
 * import { observe, sample, sviAlgorithm, sviParams } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 1) }
 * Object.keys(sviParams(runAlgorithm(sviAlgorithm(model, undefined), { seed: 0, maxSteps: 2 }).state)) // => ['m_auto_loc', 'm_auto_scale']
 * ```
 */
export function sviParams<P extends Phase = 'unconstrained'>(state: ParamsOf<P>): SviParams {
  return toRecord(sviGuideParams(state))
}

/**
 * The typed parameters a state reports: their running average when the run averages (`average`), else the current ones, on the
 * unconstrained scale. {@link sviParams} is the same by name.
 *
 * @param state - A state.
 * @returns The parameters, one record per site.
 * @concept variational-inference
 * @example
 * ```ts
 * import { observe, sample, sviAlgorithm, sviGuideParams } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 1) }
 * sviGuideParams(runAlgorithm(sviAlgorithm(model, undefined), { seed: 0, maxSteps: 2 }).state).sites[0]?.site // => 'm'
 * ```
 */
export function sviGuideParams<P extends Phase = 'unconstrained'>(state: ParamsOf<P>): GuideParams<P> {
  return state.averaged ?? state.params
}

/** What the parameters a state reports are read from: the current parameters and, when the run averages, their average. */
interface ParamsOf<P extends Phase> {
  readonly params: GuideParams<P>
  readonly averaged: GuideParams<P> | null
}

/** What the posterior builder reads of a run: the state's numbers and the driver's verdict (see {@link sviFitSignals}). */
export interface SviFitSignals {
  /** The parameters the posterior is read at (the running average when the run averages). */
  readonly params: SviParams
  readonly elbo: number
  readonly smoothed: number
  readonly previous: number
  /** The driver's verdict: `budget` when the run used its steps with the ELBO no longer rising, `stopped` when it was still rising. */
  readonly status: 'diverged' | 'converged' | 'budget' | 'stopped'
  readonly reason: string
  /** The final smoothed ELBO: the mean of the last 31 estimates of the run (the moving average `smoothed` before the first). */
  readonly finalElbo: number
}

/**
 * The signals of a state in the form the posterior builder of the methods reads: the driver's verdict (`diverged` with the
 * failure, `converged` when the stopping rule fired, otherwise `budget` or, while the ELBO is still rising, `stopped`), its
 * reason as a sentence, and the final smoothed ELBO. A state of {@link sviAlgorithm} or of the natural-gradient algorithm.
 *
 * @param state - A state.
 * @returns The signals.
 * @concept variational-inference
 * @example
 * ```ts
 * import { observe, sample, sviAlgorithm, sviFitSignals } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 1) }
 * sviFitSignals(runAlgorithm(sviAlgorithm(model, undefined), { seed: 0, maxSteps: 20 }).state).status // => 'stopped'
 * ```
 */
export function sviFitSignals(
  state: Pick<SviRun, 'monitor' | 'failure' | 'elbo' | 'smoothed' | 'previous'> & {
    readonly params: GuideParams
    readonly averaged?: GuideParams | null
    readonly restart?: SviRestarts | null
    readonly stopped?: boolean
  },
): SviFitSignals {
  const s = sviSignals(state)
  // A state whose bound or parameters are not finite is diverged whatever the driver says (a state read from outside the run).
  const notFinite =
    (!Number.isNaN(state.elbo) && !Number.isFinite(state.elbo)) ||
    state.params.tensors.some((v) => toFlat(v).some((x) => !Number.isFinite(x)))
  const status =
    s.reason === 'diverged' || notFinite
      ? 'diverged'
      : s.reason === 'converged'
        ? 'converged'
        : s.settled
          ? 'budget'
          : 'stopped'
  return {
    params: toRecord(state.averaged ?? state.params),
    elbo: state.elbo,
    smoothed: state.smoothed,
    previous: state.previous,
    status,
    reason: s.reason !== 'diverged' && notFinite ? 'the bound or a parameter is not finite' : s.detail,
    finalElbo: Number.isNaN(s.smoothedElbo) ? state.smoothed : s.smoothedElbo,
  }
}

/** The result of {@link svi}. */
export interface SviResult extends Omit<SviSignals, 'status'> {
  /** Fitted parameters on the constrained scale (at their running average when the run averages). */
  readonly params: Record<string, Tensor>
  /** The ELBO estimate at every step that had one (the pilots of restarts included). */
  readonly elbos: readonly number[]
  /** How the run ended: see {@link SviSignals}. */
  readonly status: Posterior['status']
  readonly steps: number
  readonly posterior: Posterior
}

const NO_CONTINUOUS = 'no continuous latent sites'

/**
 * Fit a guide by stochastic variational inference and return the fitted parameters, the ELBO trace and the
 * variational posterior (from the automatic guide, or Monte Carlo runs of a custom guide). With an automatic guide (given or
 * not) a model with no continuous latent site is refused, as the method refuses it (there is nothing to fit); a guide written
 * by hand is the caller's own.
 *
 * @param model - The model.
 * @param data - The data.
 * @param options - SVI options, key and tracing.
 * @returns Parameters, ELBOs, the status and its signals, and the posterior.
 * @throws OmaiError with code `value` when the model has no continuous latent site and no guide is given.
 * @concept variational-inference
 * @index function Stochastic variational inference for a model and a guide.
 * @example
 * ```ts
 * import { observe, sample, svi } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const r = svi(model, undefined, { key: key(0), numSteps: 1500 })
 * Math.abs(item(r.params['m_auto_loc'] ?? 0) - 1) < 0.2 // => true
 * ```
 */
export function svi<D = void>(model: Model<D>, data: D, options: SviOptions<D> & EngineRunOptions): SviResult {
  // The discrete guide covers the discrete latents, so a model with only those has something to fit.
  const covers = options.guide !== undefined && isAutoGuide(options.guide) && options.guide.kind === 'autoDiscrete'
  if (
    !covers &&
    (options.guide === undefined || isAutoGuide(options.guide)) &&
    analyse(model, data).continuous.length === 0
  )
    throw new OmaiError('value', `svi: ${NO_CONTINUOUS}`)
  const guide = options.guide ?? autoNormal(model)
  const alg = sviAlgorithm(model, data, { ...options, guide })
  const elbos: number[] = []
  const recording: Algorithm<SviState> = {
    ...alg,
    step: (s, ctx) => {
      const next = alg.step(s, ctx)
      if (next.failure === null && Number.isFinite(next.elbo)) elbos.push(next.elbo)
      return next
    },
  }
  const r = runAlgorithm(recording, {
    key: options.key,
    maxSteps: options.numSteps ?? 2000,
    ...(options.tracer === undefined ? {} : { tracer: options.tracer }),
    ...(options.policy === undefined ? {} : { policy: options.policy }),
    ...(options.parent === undefined ? {} : { parent: options.parent }),
  })
  const params = toRecord(constrain(sviGuideParams(r.state)))
  const { status, ...signals } = sviSignals(r.state, r.status)
  const diagnostics: Record<string, Json> = {
    steps: r.steps,
    finalElbo: elbos[elbos.length - 1] ?? null,
    guide: isAutoGuide(guide) ? guide.kind : 'custom',
    reason: signals.reason,
    settled: signals.settled,
    restarts: signals.restarts,
  }
  const posterior = sviPosterior(guide, data, params, { key: options.key, status, diagnostics })
  return { params, elbos, status, steps: r.steps, posterior, ...signals }
}

/**
 * The constrained parameters of an SVI state: the unconstrained values mapped through the bijector of each parameter's
 * support (as {@link initialParams} found it).
 *
 * @param unconstrained - The state's parameters.
 * @param supports - The supports by parameter name.
 * @returns The constrained values by name.
 * @concept variational-inference
 * @example
 * ```ts
 * import { constrainParams } from 'omai-engine/probprog'
 * import { item, tensor } from 'omai-engine/tensor'
 * item(constrainParams({ s: tensor(0) }, { s: { kind: 'positive' } })['s'] ?? 0) // => 1
 * ```
 */
export function constrainParams(
  unconstrained: Readonly<Record<string, Value>>,
  supports: Readonly<Record<string, Support>>,
): Record<string, Tensor> {
  const params: Record<string, Tensor> = {}
  for (const [name, u] of Object.entries(unconstrained)) {
    const b = bijectors.bijectorForSupport(supports[name] ?? { kind: 'real' })
    params[name] = primalOf(b.forward(u))
  }
  return params
}

/**
 * The variational posterior of fitted parameters: from an automatic guide's own `posterior`, or Monte Carlo runs of a
 * custom guide. {@link svi} returns it; a method that reads the posterior of a state while the run goes on builds it the
 * same way.
 *
 * @param guide - The guide.
 * @param data - The data.
 * @param params - The fitted parameters on the constrained scale.
 * @param info - The key (for the draws of a custom guide), the status and the diagnostics.
 * @returns The posterior.
 * @concept variational-inference
 * @example
 * ```ts
 * import { autoNormal, initialParams, observe, sample, sviPosterior } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { primalOf } from 'omai-engine/tensor'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 1) }
 * const guide = autoNormal(model)
 * const init = initialParams(key(0), model, guide, undefined)
 * const params = Object.fromEntries(Object.entries(init.values).map(([k, v]) => [k, primalOf(v)]))
 * sviPosterior(guide, undefined, params, { key: key(0), status: 'completed', diagnostics: {} }).sites // => ['m']
 * ```
 */
export function sviPosterior<D = void>(
  guide: Model<D>,
  data: D,
  params: Readonly<Record<string, Tensor>>,
  info: {
    readonly key: Key
    readonly status: Posterior['status']
    readonly diagnostics: Readonly<Record<string, Json>>
  },
): Posterior {
  const { status, diagnostics } = info
  let posterior: Posterior
  if (isAutoGuide(guide)) {
    const p = guide.posterior(params, data)
    posterior = definePosterior({
      form: p.form,
      engine: 'svi',
      sites: p.sites,
      status,
      diagnostics,
      sampler: (k, n) => p.sample(k, n),
      ...(p.logProb === undefined ? {} : { logProb: p.logProb }),
      marginals: Object.fromEntries(
        p.sites.flatMap((s) => {
          try {
            return [[s, p.marginal(s)]]
          } catch {
            return []
          }
        }),
      ),
    })
  } else {
    const sites = [...traceOf(seed(substitute(guide, params), foldIn(info.key, 9)), data).sites.values()]
      .filter((s) => s.type === 'sample' && !s.isObserved)
      .map((s) => s.name)
    posterior = definePosterior({
      form: 'variational',
      engine: 'svi',
      sites,
      status,
      diagnostics,
      sampler: (k, n) => {
        // One trace per draw; each site's draws are stacked along a new leading axis.
        const traces = Array.from({ length: n }, (_, i) => traceOf(seed(substitute(guide, params), foldIn(k, i)), data))
        return Object.fromEntries(
          sites.map((name) => {
            const values = traces.flatMap((t) => {
              const s = t.sites.get(name)
              return s?.type === 'sample' ? [primalOf(s.value)] : []
            })
            return [name, values.length === 0 ? zeros([n]) : primalOf(cast(stack(values), 'float64'))]
          }),
        )
      },
    })
  }
  return posterior
}

function isAutoGuide<D = void>(g: Model<D>): g is AutoGuide<D> {
  return typeof (g as Partial<AutoGuide<D>>).posterior === 'function'
}

/** Options of {@link sviEngine}. */
export type SviEngineOptions = Omit<SviOptions<unknown>, 'guide'> & {
  /** Which automatic guide (default `autoNormal`). */
  readonly guide?: <D>(model: Model<D>) => AutoGuide<D>
}

/**
 * The SVI engine: stochastic variational inference with an automatic guide (cost: steps x observations).
 *
 * @param options - Steps, estimator, optimiser and the guide family.
 * @returns The engine.
 * @concept inference-engines
 * @example
 * ```ts
 * import { sviEngine } from 'omai-engine/probprog'
 * sviEngine({ numSteps: 500 }).form // => 'variational'
 * ```
 */
export function sviEngine(options: SviEngineOptions = {}): InferenceEngine {
  const { guide: family, ...rest } = options
  return {
    name: 'svi',
    form: 'variational',
    description: 'stochastic variational inference with an automatic guide',
    applies: (a: ProgramAnalysis) => {
      if (!a.hasLikelihood) return feasibility(false, 'approximate', 0, 'observed sites have no likelihood')
      if (a.continuous.length === 0) return feasibility(false, 'approximate', 0, NO_CONTINUOUS)
      if (a.discrete.unbounded.length > 0)
        return feasibility(false, 'approximate', 0, `unbounded discrete sites (${a.discrete.unbounded.join(', ')})`)
      if (!a.differentiable) return feasibility(false, 'approximate', 0, 'the log density is not differentiable')
      const steps = options.numSteps ?? 2000
      const enumCost = Math.max(1, Math.min(a.discrete.jointSize, 1e6))
      return feasibility(
        true,
        'approximate',
        steps * 3 * Math.max(1, a.observations + a.continuousDim) * enumCost,
        a.plates.some((p) => p.subsampleSize < p.size)
          ? 'differentiable density with subsampled plates'
          : 'differentiable density',
      )
    },
    run: <D>(model: Model<D>, data: D, _a: ProgramAnalysis, run: EngineRunOptions) =>
      svi(model, data, {
        ...(rest as Omit<SviOptions<D>, 'guide'>),
        ...(family === undefined ? {} : { guide: family(model) }),
        ...run,
      }).posterior,
  }
}

/**
 * The ELBO of a fitted SVI run: the mean of the last tenth of its trace (single estimates are noisy).
 *
 * @param result - The run.
 * @returns The averaged ELBO.
 * @throws OmaiError with code `value` for a run without steps.
 * @example
 * ```ts
 * import { finalElbo } from 'omai-engine/probprog'
 * finalElbo({ elbos: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }) // => 10
 * ```
 */
export function finalElbo(result: Pick<SviResult, 'elbos'>): number {
  const n = result.elbos.length
  if (n === 0) throw new OmaiError('value', 'finalElbo: no steps')
  const tail = result.elbos.slice(Math.floor(n * 0.9))
  return tail.reduce((a, b) => a + b, 0) / tail.length
}
