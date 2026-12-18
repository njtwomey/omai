/**
 * The multivariate Student t fitted by maximum likelihood with EM: location, scatter and, unless given, the degrees of
 * freedom. Each point gets the weight (df + p) / (df + d^2) of its latent precision, the location and scatter are the
 * weighted moments (the scatter divided by the sum of the weights, which converges faster and to the same point), and df
 * is then set to maximise the likelihood itself (ECME; Liu and Rubin, 1995). Heavy-tailed data get a small df and far
 * points small weights, so the fit is robust; Gaussian data drive df to the top of its range.
 */

import { OmaiError } from '../base/index.ts'
import { type ObservableEstimator, observable } from '../learn/index.ts'
import { digamma, lgamma } from '../numerics/special/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  asTensor,
  div,
  item,
  log1p,
  matmul,
  mean,
  mul,
  reshape,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { covarianceChain } from './_chains.ts'
import { invert } from './_invert.ts'
import {
  MAHALANOBIS_PREDICT,
  type MahalanobisAnswers,
  type MahalanobisPredictChannels,
  STUDENT_T_FIT,
  type StudentTFitChannels,
} from './channels.ts'
import { type CovarianceParams, type CovarianceVerbs, covarianceVerbs } from './shrinkage.ts'

/** Options of the EM fit. */
export interface StudentTFitOptions {
  /** Degrees of freedom held fixed; estimated when not given. */
  readonly df?: number
  /** The interval df is estimated in (default [0.1, 1000]; the top means the data look Gaussian). */
  readonly dfRange?: readonly [number, number]
  /** Stop when the log likelihood per observation gains less than this (default 1e-12). */
  readonly tol?: number
  /** The most iterations (default 500). */
  readonly maxIter?: number
}

/** Where the EM iteration stands. */
export interface StudentTFitState {
  readonly location: number[]
  readonly scatter: number[][]
  readonly df: number
  /** The log likelihood of the data under the state. */
  readonly logLikelihood: number
  /** What the last step gained in log likelihood per observation. */
  readonly gain: number
  /** The weight of each observation under the state: small for the far ones. */
  readonly weights: number[]
  readonly iterations: number
}

/** What {@link multivariateStudentTAlgorithm} writes. */
export interface StudentTSeries {
  readonly logLikelihood: RealSteps
  readonly df: RealSteps
  readonly gain: RealSteps
  readonly location: TensorSteps<'float64'>
  readonly scatter: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of {@link multivariateStudentTAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { studentTSeries } from 'omai-engine/covariance'
 * Object.keys(studentTSeries) // => ['logLikelihood', 'df', 'gain', 'location', 'scatter', 'weights']
 * ```
 */
export const studentTSeries: ChannelTable<StudentTSeries> = {
  logLikelihood: stepChannels.real('the log likelihood of the data', 'higher'),
  df: stepChannels.real('the degrees of freedom'),
  gain: stepChannels.real('what the step gained in log likelihood per observation', 'lower'),
  location: stepChannels.float64('the location', 'p'),
  scatter: stepChannels.float64('the scatter matrix', 'p', 'p'),
  weights: stepChannels.float64('the weight of each observation', 'n'),
}

// The squared Mahalanobis distance of every row and the log determinant of the scatter.
function distancesOf(rows: Value, location: Value, scatter: Value, p: number): { d2: Value; logDet: number } {
  const { inverse, logDet } = invert('multivariateStudentT', scatter, p)
  const z = sub(rows, location)
  return { d2: sum(mul(matmul(z, inverse), z), 1), logDet }
}

function logLikelihoodOf(d2: Value, logDet: number, df: number, p: number): number {
  const n = d2.shape[0] ?? 0
  const constant = item(lgamma((df + p) / 2)) - item(lgamma(df / 2)) - (p / 2) * Math.log(df * Math.PI) - logDet / 2
  return n * constant - ((df + p) / 2) * item(sum(log1p(div(d2, df))))
}

// The derivative of the log likelihood in df, the location and scatter held.
function dfSlope(d2: Value, df: number, p: number): number {
  const n = d2.shape[0] ?? 0
  const constant = item(digamma((df + p) / 2)) - item(digamma(df / 2)) - p / df
  const spread = item(sum(log1p(div(d2, df))))
  const pull = item(sum(div(d2, add(d2, df))))
  return (n * constant - spread + ((df + p) / df) * pull) / 2
}

/** The df maximising the likelihood in the range: bisection on the slope in log df. */
function bestDf(d2: Value, p: number, [low, high]: readonly [number, number]): number {
  if (dfSlope(d2, high, p) >= 0) return high
  if (dfSlope(d2, low, p) <= 0) return low
  let a = Math.log(low)
  let b = Math.log(high)
  for (let k = 0; k < 60; k++) {
    const m = (a + b) / 2
    if (dfSlope(d2, Math.exp(m), p) > 0) a = m
    else b = m
  }
  return Math.exp((a + b) / 2)
}

function dataOf(x: TensorLike): { rows: Value; n: number; p: number } {
  const rows = asTensor(x)
  if (rows.shape.length !== 2) throw new OmaiError('shape', 'multivariateStudentT: x must be a matrix [n, p]')
  const [n = 0, p = 0] = rows.shape
  if (n <= p) throw new OmaiError('value', `multivariateStudentT: needs more than ${p} observations`)
  return { rows, n, p }
}

/**
 * The EM fit of a multivariate Student t as a traced {@link Algorithm}: each step reweights the observations, takes the
 * weighted location and scatter, and re-estimates df, recording the log likelihood (which never falls), df, the
 * location, the scatter and every observation's weight.
 *
 * @param x - Observations `[n, p]`.
 * @param options - `df`, `dfRange`, `tol`.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for too few rows or a scatter that becomes singular.
 * @index algorithm EM for the multivariate Student t: location, scatter and df.
 * @example
 * ```ts
 * import { multivariateStudentTAlgorithm } from 'omai-engine/covariance'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[1, 0], [-1, 0], [0, 2], [0, -2], [1, 1], [-1, -1]]
 * runAlgorithm(multivariateStudentTAlgorithm(x, { df: 3 }), { maxSteps: 200 }).state.location // => [0, 0]
 * ```
 */
export function multivariateStudentTAlgorithm(
  x: TensorLike,
  options: StudentTFitOptions = {},
): Algorithm<StudentTFitState, keyof StudentTSeries> {
  const { rows, n, p } = dataOf(x)
  const range = options.dfRange ?? [0.1, 1000]
  const tol = options.tol ?? 1e-12
  const fixed = options.df
  if (fixed !== undefined && !(fixed > 0)) throw new OmaiError('value', 'multivariateStudentT: df must be positive')
  if (!(range[0] > 0 && range[1] > range[0]))
    throw new OmaiError('value', 'multivariateStudentT: dfRange must be an increasing pair of positive numbers')

  const stateOf = (location: Value, scatter: Value, df: number, before: number, t: number): StudentTFitState => {
    const { d2, logDet } = distancesOf(rows, location, scatter, p)
    const logLikelihood = logLikelihoodOf(d2, logDet, df, p)
    return {
      location: toArray(location as Tensor) as number[],
      scatter: toArray(scatter as Tensor) as number[][],
      df,
      logLikelihood,
      gain: (logLikelihood - before) / n,
      weights: toFlat(div(df + p, add(d2, df))),
      iterations: t,
    }
  }

  return {
    name: 'multivariate-student-t',
    config: { df: fixed ?? 'estimated', tol },
    schema: channels({
      metrics: {
        logLikelihood: {
          description: studentTSeries.logLikelihood.description,
          direction: 'higher',
          quantity: 'objective',
        },
        df: { description: studentTSeries.df.description },
        gain: { description: studentTSeries.gain.description, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        location: { role: 'param', description: studentTSeries.location.description, shape: ['p'] },
        scatter: { role: 'param', description: studentTSeries.scatter.description, shape: ['p', 'p'] },
        weights: { role: 'state', description: studentTSeries.weights.description, shape: ['n'] },
      },
    }),
    init: () => {
      // The sample moments, and the given df or a middling one.
      const location = mean(rows, 0)
      const z = sub(rows, location)
      const scatter = div(matmul(transpose(z), z), n)
      return stateOf(location, scatter, fixed ?? Math.min(Math.max(10, range[0]), range[1]), -Infinity, 0)
    },
    step: (state) => {
      const u = reshape(asTensor(state.weights), [n, 1])
      const total = sum(u)
      const location = div(sum(mul(rows, u), 0), total)
      const z = sub(rows, location)
      const scatter = div(matmul(transpose(mul(z, u)), z), total)
      const df = fixed ?? bestDf(distancesOf(rows, location, scatter, p).d2, p, range)
      return stateOf(location, scatter, df, state.logLikelihood, state.iterations + 1)
    },
    done: (state, t) => {
      if (!Number.isFinite(state.logLikelihood)) return 'diverged'
      return t > 0 && Math.abs(state.gain) < tol ? 'converged' : undefined
    },
    reason: (state, _t, status) => {
      if (status === 'converged') return 'the log likelihood stopped rising'
      return status === 'diverged' && !Number.isFinite(state.logLikelihood)
        ? 'the log likelihood is not finite'
        : undefined
    },
    observe: (state): ObservationOf<StudentTSeries> => ({
      metrics: {
        logLikelihood: state.logLikelihood,
        df: state.df,
        ...(Number.isFinite(state.gain) ? { gain: state.gain } : {}),
      },
      tensors: {
        location: { role: 'param', value: state.location, shape: [p] },
        scatter: { role: 'param', value: state.scatter.flat(), shape: [p, p] },
        weights: { role: 'state', value: state.weights, shape: [n] },
      },
    }),
    serialise: (state) => stateToJson(state),
    deserialise: (json) => stateFromJson(json) as StudentTFitState,
  }
}

/** The learnt parameters of the multivariate t estimator: the scatter in the place of the covariance, and df. */
export type StudentTParams = CovarianceParams & {
  readonly df: number
  readonly logLikelihood: number
}

/** The hyperparameters of {@link multivariateStudentTEstimator}. */
export type StudentTHyper = StudentTFitOptions

/**
 * The multivariate Student t as an estimator: {@link multivariateStudentTAlgorithm} on the rows of a fit, recording
 * every iteration, with the squared Mahalanobis distances of queries under the fitted scatter. The fitted distribution is
 * `multivariateStudentT(df, location, { shape: covariance })` of `dists`.
 *
 * @param hyper - `df`, `dfRange`, `tol`, `maxIter`.
 * @returns The estimator; `params` holds `location`, `covariance` (the scatter), `precision`, `df`, `logLikelihood`.
 * @concept covariance-estimation
 * @index estimator Robust location and scatter from a multivariate Student t fit.
 * @example
 * ```ts
 * import { multivariateStudentTEstimator } from 'omai-engine/covariance'
 * const x = [[1, 0], [-1, 0], [0, 2], [0, -2], [1, 1], [-1, -1]]
 * multivariateStudentTEstimator({ df: 3 }).fit({ x }).params.df // => 3
 * ```
 */
export function multivariateStudentTEstimator(
  hyper: StudentTHyper = {},
): ObservableEstimator<
  StudentTHyper,
  StudentTFitState,
  StudentTParams,
  CovarianceVerbs,
  never,
  MahalanobisAnswers,
  StudentTFitChannels,
  MahalanobisPredictChannels
> {
  return observable<
    StudentTHyper,
    StudentTFitState,
    StudentTParams,
    CovarianceVerbs,
    never,
    MahalanobisAnswers,
    StudentTFitChannels,
    MahalanobisPredictChannels
  >({
    name: 'multivariate-student-t',
    kind: 'density',
    defaults: { ...hyper, maxIter: hyper.maxIter ?? 500 },
    hyperSpace: (h) =>
      dict({
        // df is a knob only when it is held fixed.
        ...(h.df === undefined
          ? {}
          : { df: real(0.1, 1000, { log: true, default: h.df, label: 'degrees of freedom' }) }),
        maxIter: int(1, 10_000, { default: h.maxIter ?? 500, label: 'iterations' }),
      }),
    algorithm: (data, h) => multivariateStudentTAlgorithm(data.x, h),
    maxSteps: (h) => h.maxIter ?? 500,
    params: (state) => ({
      location: state.location,
      covariance: state.scatter,
      precision: toArray(
        invert('multivariateStudentT', asTensor(state.scatter), state.location.length).inverse as Tensor,
      ) as number[][],
      shrinkage: 0,
      df: state.df,
      logLikelihood: state.logLikelihood,
    }),
    channels: { fit: STUDENT_T_FIT, predict: MAHALANOBIS_PREDICT },
    chain: covarianceChain,
    verbs: covarianceVerbs,
  })
}
