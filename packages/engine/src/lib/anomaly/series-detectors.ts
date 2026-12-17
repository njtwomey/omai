/**
 * Two detectors over a series, behind the detector verbs: the matrix profile finds discords, stretches unlike every
 * other stretch of the training series, and Bayesian online change-point detection finds the places where the series
 * starts to behave differently. Both say a score for every value. `matrixProfileDetector` is stepped as STUMP is, and
 * `changePointDetector` one observation at a time.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { bocpdAlgorithm, type ConjugateModel } from '../dynamics/filtering/index.ts'
import type { LearnData } from '../learn/index.ts'
import { key as makeKey } from '../random/index.ts'
import { bool, choice, dict, int, real } from '../space/index.ts'
import { quantile, variance } from '../stats/index.ts'
import { asTensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { stump, stumpAlgorithm } from '../timeseries/index.ts'
import { type Algorithm, derived, runAlgorithm, type Steps } from '../trace/index.ts'
import { vector } from './_chains.ts'
import { type DetectorFit, fittedDetector } from './_fitted-detector.ts'
import {
  CHANGE_POINT_FIT,
  CHANGE_POINT_PREDICT,
  type ChangePointFitChannels,
  type ChangePointPredictChannels,
  MATRIX_PROFILE_FIT,
  MATRIX_PROFILE_PREDICT,
  type MatrixProfileFitChannels,
  type MatrixProfilePredictChannels,
} from './channels.ts'
import type { FittedDetector } from './combine.ts'

/** The values of a data set or a query as a finite series: `[n]` or `[n, 1]`. */
function seriesValues(x: TensorLike, who: string): number[] {
  const t = asTensor(x, 'float64')
  if (!(t.shape.length === 1 || (t.shape.length === 2 && t.shape[1] === 1)))
    throw new OmaiError('shape', `${who}: expected a series, got shape [${t.shape.join(', ')}]`)
  const y = toFlat(t)
  if (!y.every((v) => Number.isFinite(v))) throw new OmaiError('value', `${who}: the series must be finite`)
  return Array.from(y)
}

/** The score of each value from a score of each window: the mean over the windows that hold the value. */
function pointScores(windows: ArrayLike<number>, m: number, n: number): number[] {
  const total = new Float64Array(n)
  const count = new Float64Array(n)
  for (let i = 0; i < windows.length; i++) {
    const v = windows[i] as number
    if (!Number.isFinite(v)) continue
    for (let t = i; t < Math.min(n, i + m); t++) {
      total[t] = (total[t] as number) + v
      count[t] = (count[t] as number) + 1
    }
  }
  return Array.from(total, (v, t) => ((count[t] as number) > 0 ? v / (count[t] as number) : 0))
}

/** A profile as plain numbers, 0 where no neighbour has been seen. */
const finiteOrZero = (values: ArrayLike<number>): number[] => Array.from(values, (v) => (Number.isFinite(v) ? v : 0))

/** The hyperparameters of {@link matrixProfileDetector}. */
export interface MatrixProfileDetectorHyper {
  /** The window length (default 16): about the length of what is to be found. */
  readonly window: number
  /** The fraction of values flagged, which sets the threshold (default 0.05). */
  readonly contamination: number
  /** Compare shapes, after centring and scaling each window (default true); false compares the values themselves. */
  readonly normalize: boolean
}

/** The training series of a matrix profile detector and the distance from each of its windows to the nearest other. */
export type MatrixProfileModel = {
  readonly series: number[]
  readonly window: number
  readonly normalize: boolean
  readonly profile: number[]
}

type ProfileState = {
  readonly profile: { readonly P: ArrayLike<number> }
  readonly done: number
  readonly order: unknown
}

function profileFit(data: LearnData, h: MatrixProfileDetectorHyper): DetectorFit<ProfileState, MatrixProfileModel> {
  const series = seriesValues(data.x, 'matrixProfileDetector')
  return {
    algorithm: () => {
      // The profile is written under the detector's own channels, so the algorithm's trace schema is left out.
      const {
        schema: _schema,
        observe: _observe,
        ...alg
      } = stumpAlgorithm(series, h.window, {
        normalize: h.normalize,
      })
      return alg as unknown as Algorithm<ProfileState>
    },
    contract: () => ({
      'matrixProfile/profile': derived<ProfileState>({
        description: MATRIX_PROFILE_FIT['matrixProfile/profile'].description,
        compute: (s) => vector(finiteOrZero(s.profile.P)),
      }),
      'matrixProfile/progress': derived<ProfileState>({
        description: MATRIX_PROFILE_FIT['matrixProfile/progress'].description,
        compute: (s) => {
          const all = (s.order as ArrayLike<unknown>).length
          return all === 0 ? 1 : s.done / all
        },
      }),
    }),
    model: (s) => ({
      series,
      window: h.window,
      normalize: h.normalize,
      profile: finiteOrZero(s.profile.P),
    }),
  }
}

/** The type of {@link matrixProfileDetector}. */
export type MatrixProfileDetector = FittedDetector<
  MatrixProfileDetectorHyper,
  ProfileState,
  MatrixProfileModel,
  null,
  object,
  MatrixProfileFitChannels,
  MatrixProfilePredictChannels
>

/**
 * Discords as anomalies: a window of the series whose nearest other window is far is unlike the rest, and a value's score
 * is the mean distance of the windows that hold it. `fit` computes the matrix profile of the series against itself. A
 * query is another series, each window of which is compared with every training window; the training series itself is
 * scored as it was in `fit`, without matching a window with itself.
 *
 * A stretch that happens twice is not a discord, since each copy is near the other. With `normalize`, windows are
 * compared by shape, so a flat stretch of noise looks as unusual as any.
 *
 * @param hyper - `window`, `contamination`, `normalize`.
 * @returns The estimator, of kind `outlier`, over a series.
 * @index estimator Matrix profile discords as an anomaly detector.
 * @example
 * ```ts
 * import { matrixProfileDetector } from 'omai-engine/anomaly'
 * // A repeating wave with one beat flattened.
 * const x = Array.from({ length: 120 }, (_, t) => (t >= 64 && t < 72 ? 0 : Math.sin(t / 1.6)))
 * const scores = matrixProfileDetector({ window: 8, normalize: false }).fit({ x }).scoreSamples(x).data
 * const worst = Array.from(scores).indexOf(Math.max(...scores))
 * worst >= 64 && worst < 72 // => true
 * ```
 */
export function matrixProfileDetector(hyper: Partial<MatrixProfileDetectorHyper> = {}): MatrixProfileDetector {
  const full: MatrixProfileDetectorHyper = { window: 16, contamination: 0.05, normalize: true, ...hyper }
  const scoresOf = (model: MatrixProfileModel, y: number[]): { windows: number[]; points: number[] } => {
    const same = y.length === model.series.length && y.every((v, i) => v === model.series[i])
    const windows = same
      ? model.profile
      : finiteOrZero(stump(y, model.window, { tB: model.series, normalize: model.normalize }).P)
    return { windows, points: pointScores(windows, model.window, y.length) }
  }
  return fittedDetector<
    MatrixProfileDetectorHyper,
    ProfileState,
    MatrixProfileModel,
    null,
    object,
    MatrixProfileFitChannels,
    MatrixProfilePredictChannels
  >(
    {
      name: 'matrix-profile-detector',
      defaults: full,
      hyperSpace: (h) =>
        dict({
          window: int(3, 1000, { default: h.window }),
          contamination: real(0.001, 0.5, { default: h.contamination }),
          normalize: bool({ default: h.normalize, label: 'compare shapes' }),
        }),
      channels: { fit: MATRIX_PROFILE_FIT, predict: MATRIX_PROFILE_PREDICT },
      fit: profileFit,
      // STUMP takes its diagonals in ten batches.
      maxSteps: () => 100,
      features: () => 1,
      calibrate: () => null,
      training: (model) => pointScores(model.profile, model.window, model.series.length),
      score: (model) => (x: TensorLike, step: Steps) => {
        const read = step('profile', () => scoresOf(model, seriesValues(x, 'matrixProfileDetector')))
        return {
          scores: step('score', () => read().points),
          channels: { 'query/profile': step('windows', () => vector(read().windows)) },
        }
      },
      evidence: (model) => ({
        name: 'distance to the nearest other window',
        values: Array.from(
          { length: model.series.length },
          (_, t) => model.profile[Math.min(t, model.profile.length - 1)] as number,
        ),
      }),
    },
    full,
  )
}

/** The hyperparameters of {@link changePointDetector}. */
export interface ChangePointDetectorHyper {
  /** What changes at a change point: the level (default), or the level and the spread. */
  readonly shift: 'mean' | 'mean-and-variance'
  /** The prior chance that a segment ends at any step (default 0.01). */
  readonly hazard: number
  /** How many values from a start judge it (default 10); a start is told this long after it, at the latest. */
  readonly delay: number
  /** A value is flagged as a change point when the probability that a segment started there passes this (default 0.5). */
  readonly limit: number
}

/** What the detector keeps: the scale of the training series and the model of a segment, in that scale. */
export type ChangePointModel = {
  /** A value enters as `(y - centre) / noise`. */
  readonly centre: number
  readonly noise: number
  readonly segment: ConjugateModel
  readonly hazard: number
  readonly delay: number
  /** The probability that a segment starts at each value of the training series, as far as it is filtered. */
  readonly starts: number[]
}

/** The scale of a series and the segment model in it: the noise is read from successive differences. */
function scaleOf(y: readonly number[], shift: ChangePointDetectorHyper['shift']) {
  const series = vector(y)
  const centre = quantile(series, 0.5)
  const steps = vector(y.slice(1).map((v, i) => v - (y[i] as number)))
  const middle = quantile(steps, 0.5)
  const deviation = quantile(vector(toFlat(steps).map((v) => Math.abs(v - middle))), 0.5)
  const robust = (1.4826 * deviation) / Math.SQRT2
  const std = Math.sqrt(variance(series))
  const noise = robust > 0 ? robust : std || 1
  const spread = Math.max(3, std / noise)
  const segment: ConjugateModel =
    shift === 'mean'
      ? { kind: 'normal-known-variance', sigma: 1, priorMean: 0, priorStd: spread }
      : { kind: 'normal-gamma', mu0: 0, kappa0: 1 / spread ** 2, alpha0: 1, beta0: 1 }
  return { centre, noise, segment }
}

type FilterState = ReturnType<ReturnType<typeof bocpdAlgorithm>['init']>

/** The filter and the scores of the starts that have been judged over their full delay. */
export type ChangePointState = { readonly filter: FilterState; readonly settled: number[] }

/**
 * The probability, after the latest value, that the current segment holds `length` values: the filter's hypotheses are
 * those of the next step, which keep a run with probability `1 - hazard`.
 */
function lengthProbability(filter: FilterState, length: number, hazard: number): number {
  const run = filter.hyps.find((p) => p.length === length)
  return run === undefined ? 0 : Math.exp(run.logp) / (1 - hazard)
}

/** The score of every value seen: the settled starts, then the later ones as the latest posterior has them. */
function startScores(state: ChangePointState, hazard: number): number[] {
  const n = state.filter.t
  return state.settled.concat(
    Array.from({ length: n - state.settled.length }, (_, i) => {
      const s = state.settled.length + i
      return s === 0 ? 0 : lengthProbability(state.filter, n - s, hazard)
    }),
  )
}

/** The filter of `dynamics`, keeping what each value is scored by in place of every run-length posterior. */
function changeAlgorithm(
  z: readonly number[],
  segment: ConjugateModel,
  hazard: number,
  delay: number,
): Algorithm<ChangePointState> {
  // The filter writes what it likes only to channels the contract has: the detector's two, below.
  const { schema: _schema, ...filter } = bocpdAlgorithm(z, segment, hazard, { rows: false })
  return {
    ...(filter as unknown as Algorithm<ChangePointState>),
    init: () => ({ filter: filter.init(makeKey(0)), settled: [] }),
    step: (s, ctx) => {
      const next = filter.step(s.filter, ctx as never)
      const start = next.t - delay
      const settled = start < 0 ? s.settled : [...s.settled, start === 0 ? 0 : lengthProbability(next, delay, hazard)]
      return { filter: next, settled }
    },
    done: (s, t) => filter.done?.(s.filter, t),
    serialise: (s) => ({ filter: (filter.serialise?.(s.filter) ?? s.filter) as Json, settled: s.settled }),
    deserialise: (json) => {
      const { filter: held, settled } = json as { readonly filter: Json; readonly settled: number[] }
      return { filter: (filter.deserialise?.(held) ?? held) as FilterState, settled }
    },
  }
}

function changeFit(data: LearnData, h: ChangePointDetectorHyper): DetectorFit<ChangePointState, ChangePointModel> {
  const y = seriesValues(data.x, 'changePointDetector')
  if (y.length < 3) throw new OmaiError('value', 'changePointDetector: the series needs at least 3 values')
  const { centre, noise, segment } = scaleOf(y, h.shift)
  const z = y.map((v) => (v - centre) / noise)
  return {
    algorithm: () => changeAlgorithm(z, segment, h.hazard, h.delay),
    contract: () => ({
      'change/runLength': derived<ChangePointState>({
        description: CHANGE_POINT_FIT['change/runLength'].description,
        compute: (s) => s.filter.history.mapRunLength.at(-1) ?? 0,
      }),
      'change/probability': derived<ChangePointState>({
        description: CHANGE_POINT_FIT['change/probability'].description,
        compute: (s) => s.filter.history.changeProbability.at(-1) ?? 0,
      }),
    }),
    model: (s) => ({
      centre,
      noise,
      segment,
      hazard: h.hazard,
      delay: h.delay,
      starts: startScores(s, h.hazard),
    }),
  }
}

/** The type of {@link changePointDetector}. */
export type ChangePointDetector = FittedDetector<
  ChangePointDetectorHyper,
  ChangePointState,
  ChangePointModel,
  null,
  object,
  ChangePointFitChannels,
  ChangePointPredictChannels
>

/**
 * Change points as anomalies, by Bayesian online change-point detection (Adams and MacKay, 2007): a value's score is the
 * probability that a new segment starts there, judged from the `delay` values from it on, and a value above `limit` is
 * flagged. To this model a lone spike is a segment of its own, so it splits the series twice, into it and out of it, and
 * it is the value after the spike that shows: for spikes use `forecastResidualDetector`. The series is centred on its
 * median and scaled by the noise of its successive differences, so there is no prior to set; `bocpdDetector` of
 * `timeseries` takes one.
 *
 * @param hyper - `shift`, `hazard`, `delay`, `limit`.
 * @returns The estimator, of kind `outlier`, over a series.
 * @index estimator Change points of a series as a detector.
 * @example
 * ```ts
 * import { changePointDetector } from 'omai-engine/anomaly'
 * const x = [0, 0.1, -0.1, 0.05, 0, -0.05, 0.1, 0, 5, 5.1, 4.9, 5, 5.05, 4.95, 5.1, 5]
 * const flags = changePointDetector({ delay: 4 }).fit({ x }).predict(x).data
 * Array.from(flags).indexOf(-1) // => 8
 * ```
 */
export function changePointDetector(hyper: Partial<ChangePointDetectorHyper> = {}): ChangePointDetector {
  const full: ChangePointDetectorHyper = { shift: 'mean', hazard: 0.01, delay: 10, limit: 0.5, ...hyper }
  if (!(full.hazard > 0 && full.hazard < 1))
    throw new OmaiError('value', `changePointDetector: hazard must be in (0, 1), got ${full.hazard}`)
  if (!(Number.isInteger(full.delay) && full.delay >= 1))
    throw new OmaiError('value', `changePointDetector: delay must be a positive whole number, got ${full.delay}`)
  // Under any step of the fit the model is the same, and a session asks for the scores of its series at every step: the
  // last series filtered is kept.
  let last: { readonly id: string; readonly state: ChangePointState } | undefined
  const filtered = (model: ChangePointModel, y: readonly number[]): ChangePointState => {
    const { centre, noise, segment, hazard, delay } = model
    const id = JSON.stringify([centre, noise, segment, hazard, delay, y])
    if (last?.id !== id) {
      const z = y.map((v) => (v - centre) / noise)
      const alg = changeAlgorithm(z, segment, hazard, delay)
      last = { id, state: runAlgorithm(alg, { maxSteps: z.length }).state }
    }
    return last.state
  }
  return fittedDetector<
    ChangePointDetectorHyper,
    ChangePointState,
    ChangePointModel,
    null,
    object,
    ChangePointFitChannels,
    ChangePointPredictChannels
  >(
    {
      name: 'change-point-detector',
      defaults: full,
      hyperSpace: (h) =>
        dict({
          shift: choice(['mean', 'mean-and-variance'], { default: h.shift, label: 'what changes' }),
          hazard: real(0.0001, 0.5, { log: true, default: h.hazard }),
          delay: int(1, 100, { default: h.delay }),
          limit: real(0.01, 0.99, { default: h.limit, label: 'probability to flag' }),
        }),
      channels: { fit: CHANGE_POINT_FIT, predict: CHANGE_POINT_PREDICT },
      fit: changeFit,
      maxSteps: (_h, data) => asTensor(data.x).shape[0] ?? 1,
      features: () => 1,
      calibrate: () => null,
      training: (model, _calibration, data) =>
        model.starts.concat(Array.from({ length: (asTensor(data.x).shape[0] ?? 0) - model.starts.length }, () => 0)),
      threshold: (_model, _calibration, _scores, h) => h.limit,
      score: (model) => (x: TensorLike, step: Steps) => {
        const run = step('filter', () => filtered(model, seriesValues(x, 'changePointDetector')))
        return {
          scores: step('score', () => startScores(run(), model.hazard)),
          channels: {
            'query/runLength': step('runLength', () => vector(run().filter.history.mapRunLength)),
            'query/probability': step('probability', () => vector(run().filter.history.changeProbability)),
          },
        }
      },
    },
    full,
  )
}
