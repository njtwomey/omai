/**
 * The matrix of the variational suite: every target against every setting, one run per cell, each with a verdict and the numbers
 * behind it. A cell is `refused` when the declarations of the registry (or the method's own check) say the setting does not
 * apply, with their reason; `diverged` when the run was flagged, threw or produced a value that is not finite; otherwise its
 * fit is compared with the reference of the target (a draw-based mean error in reference standard deviations and the ratio of
 * standard deviations, per quantity): within the tolerance it `agrees`, outside it but as an expectation of the target declares
 * it `differs as declared`, outside it with the ELBO still moving (or the run's own status saying it stopped at the budget) it is `unconverged`, and otherwise it is `wrong`. Runs are
 * keyed (fixed seeds) and run serially in the calling process, so the numbers repeat bit for bit on one machine; a clock for the
 * seconds is given by the caller, since the library reads none. A target with a large plate has its batches drawn from it
 * (`ViTarget.subsample`), and a method that is not a program (a variational Gaussian process, Bayes by Backprop) has a cell on a
 * target that carries its data (`viApplies`), run by the fitter the caller gives (`ViMatrixOptions.fitters`: this folder may not
 * import `gp` or `learn`, which import it). `viCoverage` counts the verdicts, as `epCoverage` does for EP.
 */

import { OmaiError } from '../../../base/index.ts'
import { normal } from '../../../dists/index.ts'
import { optimisers } from '../../../optim/index.ts'
import { key as makeKey } from '../../../random/index.ts'
import type { Tensor } from '../../../tensor/index.ts'
import { type Config, session } from '../../../trace/index.ts'
import { methodKinds } from '../../inference/index.ts'
import { analysisOf, type ModelAnalysis } from '../../inference/model-input.ts'
import type { BenchmarkTruth } from '../../models/benchmark.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import type { Model } from '../../primitives.ts'
import { type AgreementRow, agree, fromPosterior } from '../../validation/index.ts'
import { subsampled } from '../engines/_subsample.ts'
import { finalElbo, svi } from '../engines/svi.ts'
import { variationalSpecs } from '../methods/svi-kinds.ts'
import { estimators } from '../registry/estimators.ts'
import { guides } from '../registry/guides.ts'
import { inits } from '../registry/inits.ts'
import { type ViSetting, viSelects, viSettingRefusal, viSettings } from './vi-settings.ts'
import { viTargets } from './vi-target-list.ts'
import {
  type ViDifficulty,
  type ViExpectation,
  type ViFitters,
  type ViTarget,
  viUniversalExpectations,
} from './vi-target-types.ts'
import { withinTolerance } from './vi-tolerance.ts'

/**
 * What became of one run: `agrees` (within the tolerance), `differs as declared` (outside it as an expectation of the target
 * declares), `refused` (the registry or the method says the setting does not apply, with its reason), `diverged` (flagged, threw
 * or not finite), `unconverged` (outside the tolerance with the ELBO still moving, or the run's own status `stopped`) or `wrong` (ran, finished, outside the
 * tolerance and not declared).
 */
export type ViVerdict = 'agrees' | 'differs as declared' | 'refused' | 'diverged' | 'unconverged' | 'wrong'

/** The verdicts in the order the reports list them. */
export const viVerdicts: readonly ViVerdict[] = [
  'agrees',
  'differs as declared',
  'refused',
  'diverged',
  'unconverged',
  'wrong',
]

/** One run of one setting on one target. */
export interface ViCell {
  readonly target: string
  readonly difficulty: ViDifficulty
  readonly setting: string
  readonly family: string
  /** The guide's registry name (a pair), or `undefined` for a method kind. */
  readonly guide?: string
  readonly estimator?: string
  readonly kind?: string
  readonly verdict: ViVerdict
  /** Why, in a sentence: the refusal, the error, the declared difference, or which quantity is outside the tolerance. */
  readonly reason: string
  /** The largest `|mean - reference mean| / reference sd` over the quantities (absent when the run did not give draws). */
  readonly meanError?: number
  /** The smallest and the largest ratio of the fitted sd to the reference sd over the quantities. */
  readonly sdRatioMin?: number
  readonly sdRatioMax?: number
  /** The quantity with the largest mean error. */
  readonly worst?: string
  /** The number of quantities compared. */
  readonly quantities: number
  /** The final ELBO minus the reference log evidence, where the target has one and the run has an ELBO. */
  readonly elboGap?: number
  /** The last fifth of the ELBO trace minus the fifth before it, where the run has a trace. */
  readonly drift?: number
  readonly steps: number
  /** The run's own status word (`completed`, `converged`, `diverged`, ...). */
  readonly status: string
  readonly seconds: number
  /** `true` when an expectation of the target covers the setting and the cell agrees with the reference all the same. */
  readonly surprise?: boolean
}

/** The options of a matrix. */
export interface ViMatrixOptions {
  /** The targets, by name or prefix (default all). */
  readonly targets?: readonly string[]
  /** The difficulties to keep (default all). */
  readonly difficulties?: readonly ViDifficulty[]
  /** The settings: the grid (`default`, `all`) or a list (default `default`). */
  readonly settings?: 'default' | 'all' | readonly ViSetting[]
  /** Keep the settings whose name starts with or contains one of these (default all). */
  readonly only?: readonly string[]
  /** The seed of every fit (default 0); the draws of the fit are taken at seed + 100. */
  readonly seed?: number
  /** A clock in milliseconds for the seconds of each cell (default: none, the seconds are 0). */
  readonly clock?: () => number
  /** Told each cell as it finishes. */
  readonly progress?: (cell: ViCell, index: number, total: number) => void
  /** The fitters of the external methods (`svgp`, `bayes-by-backprop`), which this folder may not import (default none: their cells are refused). */
  readonly fitters?: ViFitters
}

/**
 * Whether a setting has a cell on a target: every setting does, except an external one (a method that is not a program), which
 * has one only on a target that carries its data (`ViTarget.external` lists its kind).
 *
 * @param target - The target.
 * @param setting - The setting.
 * @returns `false` for an external setting whose kind the target does not list.
 * @concept variational-inference
 * @index function Whether a VI setting has a cell on a target.
 * @example
 * ```ts
 * import { viApplies, viSettings, viTarget } from 'omai-engine/probprog/variational'
 * const svgp = viSettings('default').find((s) => s.kind === 'svgp')
 * viApplies(viTarget('normal-normal-mean'), svgp as never) // => false
 * ```
 */
export function viApplies(target: ViTarget, setting: ViSetting): boolean {
  return setting.external !== true || (setting.kind !== undefined && target.external?.includes(setting.kind) === true)
}

/** The ELBO drift (nats, last fifth against the fifth before) beyond which a fit counts as still moving. */
const DRIFT_NATS = 1

interface Context {
  readonly program: Model
  readonly analysis: ModelAnalysis
  readonly truth: BenchmarkTruth
  readonly quantities: readonly string[]
}

const contexts = new WeakMap<ViTarget, Context>()

function contextOf(target: ViTarget): Context {
  let c = contexts.get(target)
  if (c === undefined) {
    // The truth is the costly part (a grid or a quadrature, seconds for a hierarchy) and a cell that is refused, or whose run the
    // library flags as diverged, never reads it: it is made on the first read, once per target.
    let truth: BenchmarkTruth | undefined
    const truthOf = (): BenchmarkTruth => {
      truth ??= target.truth()
      return truth
    }
    c = {
      program: target.model.program(),
      analysis: analysisOf(target.model.methodModel()),
      get truth(): BenchmarkTruth {
        return truthOf()
      },
      get quantities(): readonly string[] {
        return target.quantities ?? Object.keys(truthOf().marginals)
      },
    }
    contexts.set(target, c)
  }
  return c
}

/** The ELBO trace's drift: the mean of the last fifth minus the mean of the fifth before it. */
function driftOf(elbos: readonly number[]): number | undefined {
  const n = elbos.length
  if (n < 20) return undefined
  const k = Math.floor(n / 5)
  const mean = (from: number, to: number): number => {
    let s = 0
    for (let i = from; i < to; i++) s += elbos[i] ?? 0
    return s / (to - from)
  }
  return mean(n - k, n) - mean(n - 2 * k, n - k)
}

/** What a run hands to the verdict: the posterior and what the loop knows about itself. */
interface Run {
  readonly posterior: Posterior
  readonly status: string
  readonly steps: number
  readonly elbo?: number
  readonly drift?: number
  /** What the library says about a run it flagged (the posterior's `diagnostics.reason`), when it says. */
  readonly reason?: string
}

/** A refusal of the setting on this model, as the declarations say it, or `undefined` when it applies. */
function refusal(setting: ViSetting, ctx: Context): string | undefined {
  const run = setting.run
  if (run.how === 'pair') {
    const pair = viSettingRefusal(run.guide, run.estimator)
    if (pair !== undefined) return pair
    const checks = [
      [run.guide, guides.get(run.guide).check(ctx.analysis)],
      [run.estimator, estimators.get(run.estimator).check(ctx.analysis)],
      ...(run.init === 'random' ? [] : [[run.init, inits.get(run.init).check(ctx.analysis)] as const]),
    ] as const
    for (const [name, v] of checks) if (!v.applies) return `${name}: ${v.reason}`
  }
  return undefined
}

/** The knobs of the loop of a variant (`viLoopVariants`) as the options of `svi`, the numbers it carries. */
function loopOptions(loop: Config | undefined): {
  readonly restarts?: number
  readonly restartSteps?: number
  readonly clipNorm?: number
  readonly warmup?: number
  readonly average?: number
} {
  const number = (name: string): { readonly [k: string]: number } => {
    const v = loop?.[name]
    return typeof v === 'number' ? { [name]: v } : {}
  }
  return {
    ...number('restarts'),
    ...number('restartSteps'),
    ...number('clipNorm'),
    ...number('warmup'),
    ...number('average'),
  }
}

function runPair(setting: ViSetting, target: ViTarget, ctx: Context, seed: number): Run | { readonly refused: string } {
  const run = setting.run
  if (run.how !== 'pair') throw new OmaiError('value', 'runPair: a pair setting')
  const guide = guides.get(run.guide)
  const estimator = estimators.get(run.estimator)
  const config = run.config
  const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))
  // A target with a large plate has its batches drawn from it; the guide is built from the program the batches are drawn from.
  const program = target.subsample === undefined ? ctx.program : subsampled(ctx.program, target.subsample)
  // the scale the guide starts at, where the setting gives one (the mass-covering objectives start from a broad guide)
  const buildOptions = typeof config['initScale'] === 'number' ? { initScale: config['initScale'] } : {}
  const options = (numSteps: number, guideModel: Model, initParams: Readonly<Record<string, Tensor>> | undefined) => ({
    key: makeKey(seed),
    guide: guideModel,
    elbo: estimator.make(config),
    optimiser: optimisers.make({ kind: run.optimiser })(run.learningRate),
    numSteps,
    ...loopOptions(run.loop),
    ...(initParams === undefined ? {} : { initParams }),
  })
  // The guide, the start and the first step are the setting's construction: a throw there says the setting cannot be built on
  // this model (a coupling flow in one dimension), which is a refusal; a throw after that is a run that went wrong.
  let guideModel: Model
  let initParams: Readonly<Record<string, Tensor>> | undefined
  try {
    guideModel = guide.make(program, config, buildOptions) as Model
    initParams = run.init === 'random' ? undefined : inits.get(run.init).start(program, guide, config)
    svi(program, undefined, options(1, guideModel, initParams))
  } catch (e) {
    return { refused: `${guide.name}: ${message(e)}` }
  }
  const steps = Math.max(5, Math.round(setting.steps * (target.budget ?? 1)))
  const fit = svi(program, undefined, options(steps, guideModel, initParams))
  const drift = driftOf(fit.elbos)
  return {
    posterior: fit.posterior,
    status: fit.status,
    steps: fit.steps,
    elbo: fit.elbos.length === 0 ? Number.NaN : finalElbo(fit),
    ...(drift === undefined ? {} : { drift }),
  }
}

/** A method that is not a program: the target's data and the caller's fitter of its kind. */
function runExternal(
  setting: ViSetting,
  target: ViTarget,
  seed: number,
  fitters: ViFitters | undefined,
): Run | { readonly refused: string } {
  const run = setting.run
  if (run.how !== 'method') throw new OmaiError('value', 'runExternal: a method setting')
  const fitter = fitters?.[run.kind]
  if (fitter === undefined) return { refused: `no fitter for '${run.kind}' was given to the matrix` }
  const steps = Math.max(5, Math.round(setting.steps * (target.budget ?? 1)))
  const fit = fitter(target, { steps, seed, config: run.config })
  if ('refused' in fit) return fit
  return {
    posterior: definePosterior({
      form: 'variational',
      engine: fit.engine,
      sites: Object.keys(fit.marginals),
      marginals: Object.fromEntries(Object.entries(fit.marginals).map(([site, m]) => [site, normal(m.mean, m.sd)])),
    }),
    status: fit.status,
    steps: fit.steps,
    ...(fit.elbo === undefined ? {} : { elbo: fit.elbo }),
    ...(fit.drift === undefined ? {} : { drift: fit.drift }),
  }
}

function runMethod(
  setting: ViSetting,
  target: ViTarget,
  ctx: Context,
  seed: number,
  fitters: ViFitters | undefined,
): Run | { readonly refused: string } {
  const run = setting.run
  if (run.how !== 'method') throw new OmaiError('value', 'runMethod: a method setting')
  if (setting.external === true) return runExternal(setting, target, seed, fitters)
  const make = methodKinds[run.kind]
  if (make === undefined) return { refused: `no inference method of kind '${run.kind}'` }
  let method: ReturnType<typeof make>
  try {
    method = make(target.model.methodModel(), {})
  } catch (e) {
    return { refused: `${run.kind}: ${e instanceof Error ? e.message : String(e)}` }
  }
  const verdict = method.check?.(ctx.analysis)
  if (verdict !== undefined && !verdict.applies) return { refused: verdict.reason }
  const steps = Math.max(
    1,
    Math.round(setting.steps * (variationalSpecs[run.kind] === undefined ? 1 : (target.budget ?? 1))),
  )
  // The methods that draw minibatches take the target's batch size as their `subsample` knob; the others fit the program as written.
  const given: Config =
    target.subsample !== undefined && variationalSpecs[run.kind] !== undefined
      ? { ...run.config, subsample: target.subsample }
      : run.config
  // The default row offers every kind the suite's rate and particles; a kind takes the names its configuration declares (a session
  // refuses the others, and a kind whose particles have a name of their own, as svgd's, keeps its default).
  const known = Object.keys(method.config.spaces)
  const config: Config =
    method.freeConfig === true
      ? given
      : Object.fromEntries(Object.entries(given).filter(([name]) => known.includes(name)))
  const s = session(method, { config, steps, mode: 'eager', seed })
  const posterior = method.posterior?.(s.state, s.config)
  if (posterior === undefined) return { refused: `the ${run.kind} method gives no posterior` }
  const e = posterior.diagnostics['elbo']
  const why = posterior.diagnostics['reason']
  // A partial posterior is the point estimate of a method that the budget ended before its last stage (the Laplace method before
  // its Hessian): the run stopped at the budget, as the SVI loop's `stopped`, whatever the session says.
  const status = posterior.diagnostics['partial'] === true ? 'stopped' : (s.status ?? 'running')
  return {
    posterior,
    status,
    steps: s.t,
    ...(typeof e === 'number' ? { elbo: e } : {}),
    ...(typeof why === 'string' ? { reason: why } : {}),
  }
}

/** The measured agreement of a posterior with the reference: the worst mean error and the extremes of the sd ratio. */
function measure(
  posterior: Posterior,
  target: ViTarget,
  ctx: Context,
  seed: number,
): {
  readonly rows: readonly AgreementRow[]
  readonly meanError: number
  readonly sdRatioMin: number
  readonly sdRatioMax: number
  readonly worst: string
} {
  const sampled = fromPosterior('fit', posterior, { key: makeKey(seed + 100), numDraws: target.draws ?? 2000 })
  const derived = target.model.summarise?.(sampled.draws) ?? {}
  const approx = { ...sampled, draws: { ...sampled.draws, ...derived } }
  const names = ctx.quantities.filter((q) => approx.draws[q] !== undefined && ctx.truth.marginals[q] !== undefined)
  const oracle = Object.fromEntries(
    names.map((q) => [q, ctx.truth.marginals[q] as NonNullable<(typeof ctx.truth.marginals)[string]>]),
  )
  const table = agree([approx], { oracle, quantities: names, quantilePoints: 20, bins: 4 })
  let meanError = 0
  let worst = ''
  let lo = Number.POSITIVE_INFINITY
  let hi = Number.NEGATIVE_INFINITY
  for (const r of table.rows) {
    const e = Math.abs(r.meanError)
    if (!(e <= meanError)) {
      meanError = Number.isNaN(e) ? Number.POSITIVE_INFINITY : e
      worst = r.quantity
    }
    lo = Math.min(lo, r.sdRatio)
    hi = Math.max(hi, r.sdRatio)
  }
  return { rows: table.rows, meanError, sdRatioMin: lo, sdRatioMax: hi, worst }
}

/** Whether the numbers show the deviation an expectation declares. */
function declared(
  e: ViExpectation,
  m: { readonly meanError: number; readonly sdRatioMin: number; readonly sdRatioMax: number },
): boolean {
  if (e.deviation === undefined) return false
  const s = e.deviation.shows
  const shows =
    (s.sdRatioBelow !== undefined && m.sdRatioMin < s.sdRatioBelow) ||
    (s.sdRatioAbove !== undefined && m.sdRatioMax > s.sdRatioAbove) ||
    (s.meanErrorAbove !== undefined && m.meanError > s.meanErrorAbove)
  const w = e.deviation.within
  const bounded =
    (w?.meanErrorBelow === undefined || m.meanError <= w.meanErrorBelow) &&
    (w?.sdRatioFloor === undefined || m.sdRatioMin >= w.sdRatioFloor) &&
    (w?.sdRatioCeiling === undefined || m.sdRatioMax <= w.sdRatioCeiling)
  return shows && bounded
}

const fmt = (x: number): string =>
  Math.abs(x) >= 1e4 || (x !== 0 && Math.abs(x) < 1e-3) ? x.toExponential(2) : x.toFixed(2)

/**
 * Run one setting on one target.
 *
 * @param target - The target.
 * @param setting - The setting.
 * @param options - The seed, a clock for the seconds and the fitters of the external methods.
 * @returns The cell.
 * @example
 * ```ts
 * import { viCell, viSettings, viTarget } from 'omai-engine/probprog/variational'
 * const setting = viSettings('default').find((s) => s.name === 'autoNormal/trace')
 * viCell(viTarget('normal-normal-mean'), setting as never).verdict // => 'agrees'
 * ```
 */
export function viCell(
  target: ViTarget,
  setting: ViSetting,
  options: { readonly seed?: number; readonly clock?: () => number; readonly fitters?: ViFitters } = {},
): ViCell {
  const seed = options.seed ?? 0
  const clock = options.clock ?? ((): number => 0)
  const t0 = clock()
  const ctx = contextOf(target)
  const base = {
    target: target.name,
    difficulty: target.difficulty,
    setting: setting.name,
    family: setting.family,
    ...(setting.guide === undefined ? {} : { guide: setting.guide }),
    ...(setting.estimator === undefined ? {} : { estimator: setting.estimator }),
    ...(setting.kind === undefined ? {} : { kind: setting.kind }),
    quantities: 0,
  }
  const finish = (
    cell: Omit<ViCell, keyof typeof base | 'seconds' | 'steps'> & { readonly steps?: number },
  ): ViCell => ({
    ...base,
    ...cell,
    steps: cell.steps ?? 0,
    seconds: (clock() - t0) / 1000,
  })
  const refused = refusal(setting, ctx)
  if (refused !== undefined) return finish({ verdict: 'refused', reason: refused, status: 'refused' })
  let run: Run | { readonly refused: string }
  try {
    run =
      setting.run.how === 'pair'
        ? runPair(setting, target, ctx, seed)
        : runMethod(setting, target, ctx, seed, options.fitters)
  } catch (e) {
    return finish({
      verdict: 'diverged',
      reason: `the run threw: ${e instanceof Error ? e.message : String(e)}`,
      status: 'threw',
    })
  }
  if ('refused' in run) return finish({ verdict: 'refused', reason: run.refused, status: 'refused' })
  const covering = [...target.expect, ...viUniversalExpectations].filter((e) => viSelects(e.settings, setting))
  if (run.status === 'diverged') {
    // The library flagged the run. A target may declare that it does (the mode of a funnel's neck is not a point), with the
    // library's own reason beside the declared one.
    const says = run.reason === undefined || run.reason === 'diverged' ? '' : `; the library says: ${run.reason}`
    const flagged = covering.find((e) => e.ends === 'diverged')
    if (flagged !== undefined)
      return finish({
        verdict: 'differs as declared',
        reason: `${flagged.reason}${says}`,
        status: run.status,
        steps: run.steps,
      })
    return finish({
      verdict: 'diverged',
      reason: `the library flagged the run as diverged${says}`,
      status: run.status,
      steps: run.steps,
    })
  }
  let m: ReturnType<typeof measure>
  try {
    m = measure(run.posterior, target, ctx, seed)
  } catch (e) {
    return finish({
      verdict: 'diverged',
      reason: `the fit gave no draws: ${e instanceof Error ? e.message : String(e)}`,
      status: run.status,
      steps: run.steps,
    })
  }
  const numbers = {
    meanError: m.meanError,
    sdRatioMin: m.sdRatioMin,
    sdRatioMax: m.sdRatioMax,
    worst: m.worst,
    quantities: m.rows.length,
    status: run.status,
    steps: run.steps,
    ...(run.drift === undefined ? {} : { drift: run.drift }),
    ...(run.elbo !== undefined && Number.isFinite(run.elbo) && ctx.truth.logEvidence !== undefined
      ? { elboGap: run.elbo - ctx.truth.logEvidence }
      : {}),
  }
  if (m.rows.length === 0)
    return finish({ verdict: 'diverged', reason: 'the fit has none of the quantities of the reference', ...numbers })
  if (![m.meanError, m.sdRatioMin, m.sdRatioMax].every(Number.isFinite))
    return finish({ verdict: 'diverged', reason: 'the fit has a value that is not finite', ...numbers })
  // The tolerance of the worst quantity: a target may give one quantity another.
  const tolerance = target.quantityTolerance?.[m.worst] ?? target.tolerance
  if (withinTolerance(tolerance, m)) {
    const surprise = covering.some((e) => declared(e, m)) ? false : covering.length > 0
    return finish({
      verdict: 'agrees',
      reason: `within the tolerance (${tolerance.tier})`,
      ...numbers,
      ...(surprise ? { surprise } : {}),
    })
  }
  const hit = covering.find((e) => declared(e, m))
  if (hit !== undefined) return finish({ verdict: 'differs as declared', reason: hit.reason, ...numbers })
  const what = `mean error ${fmt(m.meanError)} (${m.worst}), sd ratio ${fmt(m.sdRatioMin)} to ${fmt(m.sdRatioMax)}`
  if (run.status === 'stopped')
    return finish({
      verdict: 'unconverged',
      reason: `${what}; the run's own status says it stopped at the budget with the ELBO still rising`,
      ...numbers,
    })
  if (run.drift !== undefined && Math.abs(run.drift) > DRIFT_NATS)
    return finish({
      verdict: 'unconverged',
      reason: `${what}; the ELBO still moved ${fmt(run.drift)} nats over the last fifth`,
      ...numbers,
    })
  return finish({ verdict: 'wrong', reason: what, ...numbers })
}

/**
 * Run the matrix: the targets against the settings, serially in this process.
 *
 * @param options - Which targets and settings, the seed, a clock and a progress callback.
 * @returns The cells, in the order targets then settings.
 * @throws OmaiError with code `value` when `targets` names nothing the suite has.
 * @concept variational-inference
 * @index function Run VI suite targets against settings: a verdict and numbers per cell.
 * @example
 * ```ts
 * import { viMatrix } from 'omai-engine/probprog/variational'
 * const cells = viMatrix({ targets: ['normal-normal-mean'], only: ['method:laplace'] })
 * cells.map((c) => c.verdict) // => ['agrees']
 * ```
 */
export function viMatrix(options: ViMatrixOptions = {}): readonly ViCell[] {
  const chosen = (name: string, only: readonly string[] | undefined): boolean =>
    only === undefined || only.some((o) => name === o || name.startsWith(o) || name.includes(o))
  const targets = viTargets.filter(
    (t) =>
      (options.targets === undefined || options.targets.some((o) => t.name === o || t.name.startsWith(o))) &&
      (options.difficulties === undefined || options.difficulties.includes(t.difficulty)),
  )
  if (options.targets !== undefined && targets.length === 0)
    throw new OmaiError('value', `viMatrix: no target matches ${options.targets.join(', ')}`)
  const grid = options.settings ?? 'default'
  const all = typeof grid === 'string' ? viSettings(grid) : grid
  const settings = all.filter((s) => chosen(s.name, options.only))
  const cells: ViCell[] = []
  const total = targets.reduce((n, t) => n + settings.filter((s) => viApplies(t, s)).length, 0)
  for (const target of targets)
    for (const setting of settings) {
      if (!viApplies(target, setting)) continue
      const cell = viCell(target, setting, {
        ...(options.seed === undefined ? {} : { seed: options.seed }),
        ...(options.clock === undefined ? {} : { clock: options.clock }),
        ...(options.fitters === undefined ? {} : { fitters: options.fitters }),
      })
      cells.push(cell)
      options.progress?.(cell, cells.length, total)
    }
  return cells
}

/** Counts of the verdicts of a matrix. */
export type ViVerdictCounts = Readonly<Record<ViVerdict, number>>

const emptyCounts = (): Record<ViVerdict, number> => ({
  agrees: 0,
  'differs as declared': 0,
  refused: 0,
  diverged: 0,
  unconverged: 0,
  wrong: 0,
})

/** The coverage of a matrix: how many cells of each verdict, in all, per setting, per difficulty and per target. */
export interface ViCoverage {
  readonly cells: number
  readonly targets: number
  readonly settings: number
  readonly total: ViVerdictCounts
  readonly bySetting: Readonly<Record<string, ViVerdictCounts>>
  readonly byDifficulty: Readonly<Record<string, ViVerdictCounts>>
  readonly byTarget: Readonly<Record<string, ViVerdictCounts>>
  /** The cells that agree though an expectation declared they would differ. */
  readonly surprises: readonly string[]
}

/**
 * Summarise the cells of a matrix: the counts of each verdict in all, per setting, per difficulty and per target. It measures
 * what it is given; run `viMatrix` first.
 *
 * @param cells - The cells.
 * @returns The coverage.
 * @concept variational-inference
 * @index function Count the verdicts of a VI matrix per setting, difficulty and target.
 * @example
 * ```ts
 * import { viCoverage, viMatrix } from 'omai-engine/probprog/variational'
 * viCoverage(viMatrix({ targets: ['normal-normal-mean'], only: ['method:laplace'] })).total.agrees // => 1
 * ```
 */
export function viCoverage(cells: readonly ViCell[]): ViCoverage {
  const total = emptyCounts()
  const bySetting: Record<string, Record<ViVerdict, number>> = {}
  const byDifficulty: Record<string, Record<ViVerdict, number>> = {}
  const byTarget: Record<string, Record<ViVerdict, number>> = {}
  const surprises: string[] = []
  const count = (groups: Record<string, Record<ViVerdict, number>>, key: string, verdict: ViVerdict): void => {
    const counts = groups[key] ?? emptyCounts()
    counts[verdict] += 1
    groups[key] = counts
  }
  for (const c of cells) {
    total[c.verdict] += 1
    count(bySetting, c.setting, c.verdict)
    count(byDifficulty, c.difficulty, c.verdict)
    count(byTarget, c.target, c.verdict)
    if (c.surprise === true) surprises.push(`${c.target} / ${c.setting}`)
  }
  return {
    cells: cells.length,
    targets: new Set(cells.map((c) => c.target)).size,
    settings: new Set(cells.map((c) => c.setting)).size,
    total,
    bySetting,
    byDifficulty,
    byTarget,
    surprises,
  }
}
