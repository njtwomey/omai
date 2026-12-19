/**
 * Two detectors over a series, behind the detector verbs: the matrix profile finds discords, stretches unlike every
 * other stretch of the training series, and Bayesian online change-point detection finds the places where the series
 * starts to behave differently. Both say a score for every value. `matrixProfileDetector` is stepped as STUMP is, and
 * `changePointDetector` one observation at a time.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { bocpdAlgorithm, type ConjugateModel } from '../dynamics/filtering/index.ts'
import type { LearnData } from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { key as makeKey } from '../random/index.ts'
import { bool, choice, dict, int, real } from '../space/index.ts'
import { quantile, variance } from '../stats/index.ts'
import {
  abs,
  add,
  arange,
  asTensor,
  concat,
  cumsum,
  div,
  exp,
  greater,
  isfinite,
  item,
  maximum,
  minimum,
  notEqual,
  reshape,
  scatter,
  slice,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import { stump, stumpAlgorithm } from '../timeseries/index.ts'
import { type Algorithm, decodeState, derived, encodeState, runAlgorithm, type Steps } from '../trace/index.ts'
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

/** The values of a data set or a query as a finite series `[n]`, from `[n]` or `[n, 1]`. */
function seriesValues(x: TensorLike, who: string): Value {
  const t = asTensor(x, 'float64')
  if (!(t.shape.length === 1 || (t.shape.length === 2 && t.shape[1] === 1)))
    throw new OmaiError('shape', `${who}: expected a series, got shape [${t.shape.join(', ')}]`)
  const y = reshape(t, [-1])
  if (item(sum(isfinite(y))) !== y.shape[0]) throw new OmaiError('value', `${who}: the series must be finite`)
  return y
}

/**
 * The score of each value from a score of each window: the mean over the windows that hold the value, as a difference of
 * running sums over the windows that start at most `m - 1` before it and at or before it.
 */
function pointScores(windows: TensorLike, m: number, n: number): number[] {
  const w = asTensor(windows, 'float64')
  const l = w.shape[0] as number
  const seen = isfinite(w)
  const total = concat([zeros([1]), cumsum(where(seen, w, 0), 0)])
  const hits = concat([zeros([1]), cumsum(seen, 0)])
  const t = arange(n)
  const to = add(minimum(t, l - 1), 1)
  const from = maximum(sub(t, m - 1), 0)
  const sums = sub(take(total, to), take(total, from))
  const counts = sub(take(hits, to), take(hits, from))
  return toFlat(where(greater(counts, 0), div(sums, maximum(counts, 1)), 0))
}

/** A profile with 0 where no neighbour has been seen. */
const finiteOrZero = (values: TensorLike): Value => {
  const p = asTensor(values, 'float64')
  return where(isfinite(p), p, 0)
}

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
  readonly profile: { readonly P: TensorLike }
  readonly done: number
  readonly order: unknown
}

function profileFit(data: LearnData, h: MatrixProfileDetectorHyper): DetectorFit<ProfileState, MatrixProfileModel> {
  const series = seriesValues(data.x, 'matrixProfileDetector')
  const values = toFlat(series)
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
        compute: (s) => finiteOrZero(s.profile.P) as Tensor<'float64'>,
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
      series: values,
      window: h.window,
      normalize: h.normalize,
      profile: toFlat(finiteOrZero(s.profile.P)),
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
 * import { arange, argmax, greaterEqual, item, less, logicalAnd, mul, sin, where } from 'omai-engine/tensor'
 * // A repeating wave with one beat flattened.
 * const t = arange(120)
 * const flat = logicalAnd(greaterEqual(t, 64), less(t, 72))
 * const x = where(flat, 0, sin(mul(t, 1 / 1.6)))
 * const scores = matrixProfileDetector({ window: 8, normalize: false }).fit({ x }).anomalyScores(x)
 * const worst = item(argmax(scores))
 * worst >= 64 && worst < 72 // => true
 * ```
 */
export function matrixProfileDetector(hyper: Partial<MatrixProfileDetectorHyper> = {}): MatrixProfileDetector {
  checkOptions('matrix-profile-detector', hyper, { window: 'number', contamination: 'number', normalize: 'boolean' })
  const full: MatrixProfileDetectorHyper = { window: 16, contamination: 0.05, normalize: true, ...hyper }
  const scoresOf = (model: MatrixProfileModel, y: Value): { windows: Value; points: number[] } => {
    const n = y.shape[0] as number
    const series = asTensor(model.series, 'float64')
    const same = n === model.series.length && item(sum(notEqual(y, series))) === 0
    const windows = same
      ? asTensor(model.profile, 'float64')
      : finiteOrZero(stump(y, model.window, { tB: series, normalize: model.normalize }).P)
    return { windows, points: pointScores(windows, model.window, n) }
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
          channels: { 'query/profile': step('windows', () => read().windows as Tensor<'float64'>) },
        }
      },
      evidence: (model) => ({
        name: 'distance to the nearest other window',
        values: toFlat(
          take(asTensor(model.profile, 'float64'), minimum(arange(model.series.length), model.profile.length - 1)),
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
function scaleOf(y: Value, shift: ChangePointDetectorHyper['shift']) {
  const n = y.shape[0] as number
  const centre = quantile(y, 0.5)
  const steps = sub(slice(y, [1]), slice(y, [0], [n - 1]))
  const middle = quantile(steps, 0.5)
  const deviation = quantile(abs(sub(steps, middle)), 0.5)
  const robust = (1.4826 * deviation) / Math.SQRT2
  const std = Math.sqrt(variance(y))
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

/**
 * The score of every value seen: the settled starts, then the later ones as the latest posterior has them, a start at
 * `s` being a run of `n - s` values. The probability of each run length is put in a table by length, once.
 */
function startScores(state: ChangePointState, hazard: number): number[] {
  const n = state.filter.t
  const known = state.settled.length
  const { hyps } = state.filter
  const lengths = reshape(asTensor(hyps.map((p) => p.length)), [-1, 1])
  const byLength = scatter(zeros([n + 1]), lengths, div(exp(asTensor(hyps.map((p) => p.logp))), 1 - hazard))
  const later = take(byLength, sub(n, arange(known, n)))
  // The first value starts the first segment, which is no change.
  return toFlat(
    concat([asTensor(state.settled, 'float64'), known === 0 ? concat([zeros([1]), slice(later, [1])]) : later]),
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
    serialise: (s) => ({ filter: encodeState(filter, s.filter), settled: s.settled }),
    deserialise: (json) => {
      const { filter: held, settled } = json as { readonly filter: Json; readonly settled: number[] }
      return { filter: decodeState(filter, held), settled }
    },
  }
}

function changeFit(data: LearnData, h: ChangePointDetectorHyper): DetectorFit<ChangePointState, ChangePointModel> {
  const y = seriesValues(data.x, 'changePointDetector')
  if ((y.shape[0] as number) < 3)
    throw new OmaiError('value', 'changePointDetector: the series needs at least 3 values')
  const { centre, noise, segment } = scaleOf(y, h.shift)
  const z = toFlat(div(sub(y, centre), noise))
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
  checkOptions('change-point-detector', hyper, {
    shift: ['mean', 'mean-and-variance'],
    hazard: 'number',
    delay: 'number',
    limit: 'number',
  })
  const full: ChangePointDetectorHyper = { shift: 'mean', hazard: 0.01, delay: 10, limit: 0.5, ...hyper }
  if (!(full.hazard > 0 && full.hazard < 1))
    throw new OmaiError('value', `changePointDetector: hazard must be in (0, 1), got ${full.hazard}`)
  if (!(Number.isInteger(full.delay) && full.delay >= 1))
    throw new OmaiError('value', `changePointDetector: delay must be a positive whole number, got ${full.delay}`)
  // Under any step of the fit the model is the same, and a session asks for the scores of its series at every step: the
  // last series filtered is kept.
  let last: { readonly id: string; readonly state: ChangePointState } | undefined
  const filtered = (model: ChangePointModel, y: Value): ChangePointState => {
    const { centre, noise, segment, hazard, delay } = model
    const z = toFlat(div(sub(y, centre), noise))
    const id = JSON.stringify([centre, noise, segment, hazard, delay, z])
    if (last?.id !== id) {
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
        toFlat(
          concat([asTensor(model.starts, 'float64'), zeros([(asTensor(data.x).shape[0] ?? 0) - model.starts.length])]),
        ),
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
