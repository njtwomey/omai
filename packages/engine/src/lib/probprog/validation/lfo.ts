/**
 * Leave-future-out cross-validation for time series (Bürkner, Gabry and Vehtari 2020; ArviZ's `lfo_cv`): from each
 * forecast origin, how well does the model fitted to the past predict what came next? Refitting at every origin answers
 * exactly; the approximation carries one fit forward by Pareto-smoothed importance sampling and refits only when the
 * weights stop being trustworthy (Pareto k above the threshold). Each step of the run is one origin.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import { choice, dict, int, real } from '../../space/index.ts'
import {
  add,
  asTensor,
  item,
  logsumexp,
  primalOf,
  sliceAxis,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  zeros,
} from '../../tensor/index.ts'
import {
  type ChannelTable,
  type Config,
  type Contract,
  type CountSteps,
  channelSources,
  defineContract,
  defineMethod,
  type FlagSteps,
  Log,
  type Method,
  type ObservableMethod,
  observableMethod,
  onlyWhen,
  type RealSteps,
  session,
  stepChannels,
} from '../../trace/index.ts'
import type { ElpdEstimate } from '../criticism.ts'
import { importanceWeights } from './_weights.ts'

/** What leave-future-out reads. */
export interface LfoOptions {
  /** The length of the series, T. */
  readonly observations: number
  /** The observations the first forecast is made from. */
  readonly minObservations: number
  /** How many observations ahead each forecast is scored on, jointly (default 1). */
  readonly horizon?: number
  /** `approx` (default) reweights one fit by PSIS; `exact` refits at every origin. */
  readonly method?: 'approx' | 'exact'
  /** Refit when the Pareto k of the weights passes this (default 0.7). */
  readonly kThreshold?: number
  /** The relative efficiency of the draws (default 1). */
  readonly rEff?: number
  /**
   * Fit the model to the observations `0` to `cutoff - 1` and return the pointwise log-likelihood of every observation
   * under those draws, `[draws, T]`, each conditional on the observations before it.
   */
  readonly refit: (cutoff: number, key: Key) => TensorLike
  /**
   * The key of the run in one call (default the seed 0). Each refit draws from the key of the step that makes it, so a
   * session forked on a new seed refits anew.
   */
  readonly key?: Key
}

/** The leave-future-out estimate. */
export interface LfoResult extends ElpdEstimate {
  readonly method: 'lfo'
  /** The number of observations each forecast was made from. */
  readonly origins: readonly number[]
  /** The origins the model was refitted at (the first fit of the approximation is not counted). */
  readonly refits: readonly number[]
}

/** The state of a run of {@link leaveFutureOutMethod}. */
export interface LfoState {
  /** Origins scored so far. */
  readonly position: number
  /** The observations the current fit was made on. */
  readonly fitted: number
  /** The log-likelihoods `[draws, T]` under the current fit. */
  readonly current: Tensor
  /** The log-likelihoods under the fit to the whole series. */
  readonly full: Tensor
  /** Per origin: the elpd, the in-sample lpd of the same observations, and the Pareto k (NaN without reweighting). */
  readonly elpd: readonly number[]
  readonly lpd: readonly number[]
  readonly paretoK: readonly number[]
  readonly refits: readonly number[]
  readonly minObservations: number
  readonly horizon: number
  /** Whether every origin refits (`exact`) or the fit is carried forward by importance weights (`approx`). */
  readonly method: 'approx' | 'exact'
}

/** The paths a leave-future-out run logs. */
export type LfoPath = 'lfo/origin' | 'lfo/elpd' | 'lfo/total' | 'lfo/paretoK' | 'lfo/refit'

/** What a leave-future-out run can report. */
export interface LfoChannels {
  readonly 'lfo/origin': CountSteps
  readonly 'lfo/elpd': RealSteps
  readonly 'lfo/total': RealSteps
  readonly 'lfo/paretoK': RealSteps
  readonly 'lfo/refit': FlagSteps
}

const lfoChannels: ChannelTable<LfoChannels> = {
  'lfo/origin': stepChannels.integer('the observations the forecast was made from'),
  'lfo/elpd': stepChannels.real('the log predictive density of the observations that came next', 'higher'),
  'lfo/total': stepChannels.real('the elpd summed over the origins so far', 'higher'),
  'lfo/paretoK': onlyWhen(
    'the origin reweights an earlier fit',
    stepChannels.real('the Pareto k of the importance weights', 'lower'),
  ),
  'lfo/refit': stepChannels.flag('whether the model was refitted at the origin'),
}

const lfoContract: Contract<LfoState, LfoPath> = defineContract(channelSources(lfoChannels, {}))

const total = (x: readonly number[]): number => (x.length === 0 ? 0 : item(sum(tensor([...x]))))

/** log mean exp of the joint log-likelihood of a block, weighted by normalised log weights. */
function blockScore(logLik: Tensor, from: number, to: number, logWeights: Tensor): number {
  const block = primalOf(sum(sliceAxis(logLik, 1, from, to), 1)) as Tensor
  return item(logsumexp(add(logWeights, block))) - item(logsumexp(logWeights))
}

/** The importance weights of the observations since the fit, or an infinite k when they cannot be smoothed. */
function reweight(current: Tensor, from: number, to: number, rEff: number): { logWeights: Tensor; k: number } {
  const ratios = primalOf(sum(sliceAxis(current, 1, from, to), 1)) as Tensor
  try {
    const r = importanceWeights(ratios, rEff)
    return { logWeights: r.logWeights, k: Number.isNaN(r.paretoK) ? Number.POSITIVE_INFINITY : r.paretoK }
  } catch (e) {
    if (!(e instanceof OmaiError)) throw e
    return { logWeights: zeros([ratios.shape[0] ?? 0]), k: Number.POSITIVE_INFINITY }
  }
}

/** The origins scored from a state's settings: `minObservations` to `T - horizon`. */
const originCount = (T: number, minObservations: number, horizon: number): number => T - horizon - minObservations + 1

/**
 * The estimate a state of {@link leaveFutureOutMethod} holds, over the origins scored so far.
 *
 * @param state - The state.
 * @returns The estimate.
 * @concept model-comparison
 * @example
 * ```ts
 * import { leaveFutureOutMethod, leaveFutureOutResult } from 'omai-engine/probprog/validation'
 * import { zeros } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const method = leaveFutureOutMethod({ observations: 6, minObservations: 3, refit: () => zeros([50, 6]) })
 * const run = session(method, { mode: 'eager', steps: 2 })
 * leaveFutureOutResult(run.state).origins // => [3, 4]
 * ```
 */
export function leaveFutureOutResult(state: LfoState): LfoResult {
  const n = state.elpd.length
  const elpd = total(state.elpd)
  const lppd = total(state.lpd)
  const mean = elpd / Math.max(1, n)
  const spread = total(state.elpd.map((v) => (v - mean) ** 2))
  return {
    method: 'lfo',
    elpd,
    se: n > 1 ? Math.sqrt(spread) : 0,
    p: lppd - elpd,
    lppd,
    pointwise: tensor([...state.elpd]).data,
    paretoK: tensor([...state.paretoK]).data,
    // As ArviZ: only the approximation warns, when Pareto k forced a refit at more than half of the origins (the exact
    // method refits at every origin by design).
    warning: state.method === 'approx' && state.refits.length > n / 2,
    observations: n,
    draws: state.current.shape[0] ?? 0,
    origins: state.elpd.map((_, i) => state.minObservations + i),
    refits: [...state.refits],
  }
}

/**
 * Leave-future-out cross-validation as a method, one forecast origin per step: the refits happen as they are needed and
 * the tape has the score, the Pareto k and whether each origin refitted.
 *
 * @param options - The series' length, the first origin, the refit function and the settings.
 * @returns The method, with `method`, `minObservations`, `horizon` and `kThreshold` as knobs.
 * @throws OmaiError with code `value` for a window that leaves nothing to forecast.
 * @concept model-comparison
 * @index estimator Leave-future-out cross-validation of a time series, one forecast origin a step.
 * @example
 * ```ts
 * import { leaveFutureOutMethod } from 'omai-engine/probprog/validation'
 * import { zeros } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const method = leaveFutureOutMethod({ observations: 8, minObservations: 5, refit: () => zeros([50, 8]) })
 * session(method, { mode: 'eager', steps: 10 }).status // => 'completed'
 * ```
 */
export function leaveFutureOutMethod(
  options: LfoOptions,
): ObservableMethod<Method<LfoState, Config, LfoPath>, LfoChannels> {
  const T = options.observations
  const first = options.minObservations
  const ahead = options.horizon ?? 1
  if (!Number.isInteger(first) || first < 1 || !Number.isInteger(ahead) || ahead < 1 || first + ahead > T)
    throw new OmaiError('value', `leaveFutureOut: need 1 <= minObservations and minObservations + horizon <= ${T}`)
  const rEff = options.rEff ?? 1
  const method = defineMethod<LfoState, Config, LfoPath>({
    name: 'leaveFutureOut',
    config: dict({
      method: choice(['approx', 'exact'], { default: options.method ?? 'approx', label: 'method' }),
      minObservations: int(1, T - 1, { default: first, label: 'first origin' }),
      horizon: int(1, T - 1, { default: ahead, label: 'horizon' }),
      kThreshold: real(-10, 100, { default: options.kThreshold ?? 0.7, label: 'Pareto k to refit at' }),
    }),
    defaults: { 'lfo/elpd': Log(), 'lfo/paretoK': Log(), 'lfo/refit': Log() },
    contract: lfoContract,
    make: (config) => {
      const exact = config['method'] === 'exact'
      const minObservations = config['minObservations'] as number
      const horizon = config['horizon'] as number
      const threshold = config['kThreshold'] as number
      const origins = originCount(T, minObservations, horizon)
      if (origins < 1) throw new OmaiError('value', 'leaveFutureOut: the window leaves no origin to forecast from')
      const fit = (cutoff: number, key: Key): Tensor => {
        const ll = primalOf(asTensor(options.refit(cutoff, key))) as Tensor
        if (ll.shape.length !== 2 || ll.shape[1] !== T)
          throw new OmaiError('shape', `leaveFutureOut: refit must return [draws, ${T}]`, { shape: [...ll.shape] })
        return ll
      }
      return {
        name: 'leaveFutureOut',
        config: config as unknown as Record<string, number | string>,
        init: (k) => ({
          position: 0,
          fitted: minObservations,
          current: fit(minObservations, foldIn(k, minObservations)),
          full: fit(T, foldIn(k, T)),
          elpd: [],
          lpd: [],
          paretoK: [],
          refits: [],
          minObservations,
          horizon,
          method: exact ? 'exact' : 'approx',
        }),
        step: (s, ctx) => {
          const origin = minObservations + s.position
          let { current, fitted } = s
          const S = current.shape[0] ?? 0
          let logWeights: Tensor = zeros([S])
          let k = Number.NaN
          let refitted = exact
          if (origin > fitted) {
            if (!exact) {
              const r = reweight(current, fitted, origin, rEff)
              k = r.k
              logWeights = r.logWeights
              refitted = !(k <= threshold)
            }
            if (refitted) {
              current = fit(origin, foldIn(ctx.key, origin))
              fitted = origin
              logWeights = zeros([current.shape[0] ?? 0])
              k = Number.NaN
            }
          }
          const elpd = blockScore(current, origin, origin + horizon, logWeights)
          const lpd = blockScore(s.full, origin, origin + horizon, zeros([s.full.shape[0] ?? 0]))
          const next: LfoState = {
            ...s,
            position: s.position + 1,
            fitted,
            current,
            elpd: [...s.elpd, elpd],
            lpd: [...s.lpd, lpd],
            paretoK: [...s.paretoK, k],
            refits: refitted ? [...s.refits, origin] : s.refits,
          }
          ctx.log('lfo/origin', origin)
          ctx.log('lfo/elpd', elpd)
          if (ctx.wants('lfo/total')) ctx.log('lfo/total', total(next.elpd))
          if (Number.isFinite(k)) ctx.log('lfo/paretoK', k)
          ctx.log('lfo/refit', refitted)
          return next
        },
        done: (s) => {
          const last = s.elpd[s.elpd.length - 1]
          if (last !== undefined && !Number.isFinite(last)) return 'diverged'
          return s.position >= origins ? 'completed' : undefined
        },
        reason: (s, _t, status) =>
          status === 'diverged'
            ? `the observations after ${minObservations + s.position - 1} have no finite density`
            : `all ${origins} origins scored`,
      }
    },
  })
  return observableMethod(method, lfoChannels)
}

/**
 * Leave-future-out cross-validation in one call.
 *
 * @param options - The series' length, the first origin, the refit function and the settings.
 * @returns The estimate, with its per-origin scores, Pareto k and refits; `compareModels` takes it beside another's.
 * @concept model-comparison
 * @index function Leave-future-out cross-validation of a time series model.
 * @example
 * ```ts
 * import { leaveFutureOut } from 'omai-engine/probprog/validation'
 * import { full } from 'omai-engine/tensor'
 * // Every observation has log density -1 under every draw: each one-step forecast scores -1.
 * leaveFutureOut({ observations: 8, minObservations: 5, refit: () => full([50, 8], -1) }).elpd // => -3
 * ```
 */
export function leaveFutureOut(options: LfoOptions): LfoResult {
  const run = session(leaveFutureOutMethod(options), {
    mode: 'eager',
    steps: options.observations,
    ...(options.key === undefined ? {} : { key: options.key }),
  })
  return leaveFutureOutResult(run.state)
}
