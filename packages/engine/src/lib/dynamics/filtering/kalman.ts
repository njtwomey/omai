/**
 * The Kalman filter for linear-Gaussian state-space models, filterpy style: the predict and Joseph-form update steps, a
 * traced filter over a sequence with missing observations and the exact log-likelihood, the Rauch-Tung-Striebel
 * smoother, and the steady-state gain. Also the consistency checks (normalised innovation and estimation error squared)
 * used to test whether a filter's covariances are honest.
 */

import { OmaiError } from '../../base/index.ts'
import { chi2 } from '../../dists/index.ts'
import { cholesky, choleskyLogdet, choSolve, solve, solveDare, symmetricPart } from '../../numerics/linalg/index.ts'
import {
  add,
  asTensor,
  cast,
  eye,
  matmul,
  mul,
  primalOf,
  reshape,
  sliceAxis,
  stack,
  sub,
  sum,
  type TensorLike,
  take,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
} from '../../trace/index.ts'
import { fromNumbers, numbersOf } from '../ode/_vec.ts'

/**
 * A linear-Gaussian state-space model x_t = F x_{t-1} + B u_t + w_t, z_t = H x_t + v_t with w ~ N(0, Q),
 * v ~ N(0, R) and x_0 ~ N(x0, P0) (filterpy's KalmanFilter attributes). Matrices may be traced values, so filters and
 * likelihoods are differentiable in them.
 */
export interface LinearGaussianModel {
  readonly F: TensorLike
  readonly H: TensorLike
  readonly Q: TensorLike
  readonly R: TensorLike
  readonly x0: TensorLike
  readonly P0: TensorLike
  readonly B?: TensorLike
}

interface Resolved {
  readonly F: Value
  readonly H: Value
  readonly Q: Value
  readonly R: Value
  readonly x0: Value
  readonly P0: Value
  readonly B: Value | undefined
  readonly n: number
  readonly p: number
}

function resolve(model: LinearGaussianModel): Resolved {
  const F = asTensor(model.F)
  const H = asTensor(model.H)
  return {
    F,
    H,
    Q: asTensor(model.Q),
    R: asTensor(model.R),
    x0: reshape(asTensor(model.x0), [-1]),
    P0: asTensor(model.P0),
    B: model.B === undefined ? undefined : asTensor(model.B),
    n: F.shape[0] ?? 0,
    p: H.shape[0] ?? 0,
  }
}

const mv = (a: Value, x: Value): Value => reshape(matmul(a, reshape(x, [-1, 1])), [-1])

/**
 * The Kalman prediction step: x = F x + B u, P = F P F^T + Q.
 *
 * @param x - Mean `[n]`.
 * @param P - Covariance `[n, n]`.
 * @param F - Transition `[n, n]`.
 * @param Q - Process noise `[n, n]`.
 * @param B - Control matrix and input (optional).
 * @param u - The input.
 * @returns The predicted mean and covariance.
 * @concept kalman-filter
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(filtering.kalmanPredict([1], [[1]], [[2]], [[0.5]]).P) // => [[4.5]]
 * ```
 */
export function kalmanPredict(
  x: TensorLike,
  P: TensorLike,
  F: TensorLike,
  Q: TensorLike,
  B?: TensorLike,
  u?: TensorLike,
): { readonly x: Value; readonly P: Value } {
  const Fv = asTensor(F)
  let xp = mv(Fv, asTensor(x))
  if (B !== undefined && u !== undefined) xp = add(xp, mv(asTensor(B), asTensor(u)))
  return { x: xp, P: add(matmul(Fv, matmul(asTensor(P), transpose(Fv))), asTensor(Q)) }
}

/** The result of one Kalman update. */
export interface KalmanUpdate {
  readonly x: Value
  readonly P: Value
  /** The innovation z - H x. */
  readonly y: Value
  /** The innovation covariance H P H^T + R. */
  readonly S: Value
  readonly K: Value
  /** log N(y; 0, S). */
  readonly logLikelihood: Value
}

/**
 * The Kalman update step in Joseph form (as filterpy): K = P H^T S^-1, x = x + K y,
 * P = (I - K H) P (I - K H)^T + K R K^T, which stays symmetric positive definite under rounding.
 *
 * @param x - Prior mean.
 * @param P - Prior covariance.
 * @param z - The observation `[p]`.
 * @param H - Observation matrix `[p, n]`.
 * @param R - Observation noise `[p, p]`.
 * @param options - `joseph` (default true) or the short form P = (I - K H) P.
 * @returns The posterior, innovation, its covariance, the gain and the log-likelihood of z.
 * @concept kalman-filter
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(filtering.kalmanUpdate([0], [[1]], [2], [[1]], [[1]]).x) // => [1]
 * ```
 */
export function kalmanUpdate(
  x: TensorLike,
  P: TensorLike,
  z: TensorLike,
  H: TensorLike,
  R: TensorLike,
  options: { readonly joseph?: boolean } = {},
): KalmanUpdate {
  const xv = reshape(asTensor(x), [-1])
  const Pv = asTensor(P)
  const Hv = asTensor(H)
  const Rv = asTensor(R)
  const zv = reshape(asTensor(z), [-1])
  const y = sub(zv, mv(Hv, xv))
  const S = symmetricPart(add(matmul(Hv, matmul(Pv, transpose(Hv))), Rv))
  const K = transpose(solve(S, matmul(Hv, Pv)))
  const xn = add(xv, mv(K, y))
  const n = xv.shape[0] ?? 0
  const IKH = sub(eye(n), matmul(K, Hv))
  const Pn =
    options.joseph === false
      ? matmul(IKH, Pv)
      : add(matmul(IKH, matmul(Pv, transpose(IKH))), matmul(K, matmul(Rv, transpose(K))))
  const L = cholesky(S)
  const p = zv.shape[0] ?? 0
  const quad = sum(mul(y, reshape(choSolve(L, reshape(y, [-1, 1])), [-1])))
  const logLikelihood = mul(add(add(quad, choleskyLogdet(L)), p * Math.log(2 * Math.PI)), -0.5)
  return { x: xn, P: symmetricPart(Pn), y, S, K, logLikelihood }
}

/** The output of {@link kalmanFilter}. */
export interface KalmanResult {
  /** Filtered means `[T, n]` and covariances `[T, n, n]`. */
  readonly means: Value
  readonly covariances: Value
  /** One-step predictions `[T, n]`, `[T, n, n]`. */
  readonly predictedMeans: Value
  readonly predictedCovariances: Value
  /** The total log-likelihood log p(z_1..T) (differentiable in the model). */
  readonly logLikelihood: Value
  /** Normalised innovation squared y^T S^-1 y per step (NaN where all of z_t is missing). */
  readonly nis: readonly number[]
  /** Observed components per step. */
  readonly observed: readonly number[]
}

/** The state of {@link kalmanFilterAlgorithm}. */
export interface KalmanState {
  readonly x: Value
  readonly P: Value
  readonly means: Value[]
  readonly covs: Value[]
  readonly pmeans: Value[]
  readonly pcovs: Value[]
  readonly logLik: Value
  readonly nis: number[]
  readonly observed: number[]
  /** The last step's correction; absent before the first step and where all of that observation was missing. */
  readonly update?: KalmanUpdate | undefined
}

/**
 * What {@link kalmanFilterAlgorithm} writes. Step k of the tape is the state after k observations. The innovation, its
 * covariance and the gain are those of the k-th observation, over its observed components only, so they are absent at
 * step 0 and where the whole observation is missing; the prediction is absent at step 0.
 */
export interface KalmanFilterChannels {
  readonly logLikelihood: RealSteps
  readonly nis: RealSteps
  readonly x: TensorSteps<'float64'>
  readonly 'filter/cov': TensorSteps<'float64'>
  readonly 'filter/predicted-mean': TensorSteps<'float64'>
  readonly 'filter/predicted-cov': TensorSteps<'float64'>
  readonly 'filter/innovation': TensorSteps<'float64'>
  readonly 'filter/innovation-cov': TensorSteps<'float64'>
  readonly 'filter/gain': TensorSteps<'float64'>
}

const KALMAN_SCHEMA = channels({
  metrics: {
    logLikelihood: { description: 'log p(z_1..t)', direction: 'higher', quantity: 'evidence' },
    nis: { description: 'normalised innovation squared of this step' },
  },
  tensors: {
    x: { role: 'state', description: 'the filtered mean', shape: ['state'] },
    'filter/cov': { role: 'state', description: 'the filtered covariance P', shape: ['state', 'state'] },
    'filter/predicted-mean': { role: 'state', description: 'the mean predicted before z', shape: ['state'] },
    'filter/predicted-cov': {
      role: 'state',
      description: 'the covariance predicted before z',
      shape: ['state', 'state'],
    },
    'filter/innovation': { role: 'output', description: 'the innovation y = z - H x', shape: ['observation'] },
    'filter/innovation-cov': {
      role: 'output',
      description: 'the innovation covariance S = H P H^T + R',
      shape: ['observation', 'observation'],
    },
    'filter/gain': { role: 'output', description: 'the Kalman gain K', shape: ['state', 'observation'] },
  },
})

const described = (name: keyof KalmanFilterChannels): string =>
  (KALMAN_SCHEMA.metrics[name] ?? KALMAN_SCHEMA.tensors[name])?.description ?? ''

/**
 * The channels of {@link kalmanFilterAlgorithm}, for `observedRun`.
 *
 * @index table Typed channels of the linear Kalman filter.
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * import { observedRun } from 'omai-engine/trace'
 * import { toArray } from 'omai-engine/tensor'
 * const model = { F: [[1]], H: [[1]], Q: [[0]], R: [[1]], x0: [0], P0: [[1]] }
 * const { algorithm, steps } = filtering.kalmanFilterAlgorithm(model, [[2], [2]])
 * const out = observedRun(algorithm, filtering.kalmanFilterChannels, { 'filter/gain': true }, { maxSteps: steps })
 * // The first observation is trusted as much as the prior, the second half as much as the two before it.
 * out.observed['filter/gain'].values.map((k) => Math.round(toArray(k)[0][0] * 1000) / 1000) // => [0.5, 0.333]
 * ```
 */
export const kalmanFilterChannels: ChannelTable<KalmanFilterChannels> = {
  logLikelihood: stepChannels.real(described('logLikelihood'), 'higher'),
  nis: stepChannels.real(described('nis')),
  x: stepChannels.float64(described('x'), 'state'),
  'filter/cov': stepChannels.float64(described('filter/cov'), 'state', 'state'),
  'filter/predicted-mean': stepChannels.float64(described('filter/predicted-mean'), 'state'),
  'filter/predicted-cov': stepChannels.float64(described('filter/predicted-cov'), 'state', 'state'),
  'filter/innovation': stepChannels.float64(described('filter/innovation'), 'observation'),
  'filter/innovation-cov': stepChannels.float64(described('filter/innovation-cov'), 'observation', 'observation'),
  'filter/gain': stepChannels.float64(described('filter/gain'), 'state', 'observation'),
}

/**
 * The Kalman filter as a traced algorithm (one observation per step, the log-likelihood and NIS as metrics); missing
 * observation components (NaN) are skipped by updating with the observed rows of H and R only. The covariances, the
 * prediction, the innovation and its covariance and the gain are tensors, so they are recorded only when asked for:
 * by name through `observedRun` with {@link kalmanFilterChannels}, or by a policy that keeps tensors.
 *
 * @param model - The model.
 * @param observations - `[T, p]` (NaN marks missing values).
 * @param options - Inputs `[T, m]` and the Joseph form switch.
 * @returns The algorithm and the number of steps.
 * @index algorithm Kalman filter, one observation per step, logging the likelihood.
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * filtering.kalmanFilterAlgorithm({ F: [[1]], H: [[1]], Q: [[1]], R: [[1]], x0: [0], P0: [[1]] }, [[1], [2]]).steps // => 2
 * ```
 */
export function kalmanFilterAlgorithm(
  model: LinearGaussianModel,
  observations: TensorLike,
  options: { readonly inputs?: TensorLike; readonly joseph?: boolean } = {},
): { readonly algorithm: Algorithm<KalmanState, keyof KalmanFilterChannels>; readonly steps: number } {
  const m = resolve(model)
  const Z = asTensor(observations)
  const T = Z.shape[0] ?? 0
  const zNumbers = numbersOf(Z)
  const U = options.inputs === undefined ? undefined : asTensor(options.inputs)
  const joseph = options.joseph ?? true
  const algorithm: Algorithm<KalmanState, keyof KalmanFilterChannels> = {
    name: 'kalman-filter',
    config: { steps: T, joseph },
    schema: KALMAN_SCHEMA,
    init: () => ({
      x: m.x0,
      P: m.P0,
      means: [],
      covs: [],
      pmeans: [],
      pcovs: [],
      logLik: mul(sum(m.x0), 0),
      nis: [],
      observed: [],
    }),
    step: (s, ctx) => {
      const t = ctx.t
      const ut = U === undefined ? undefined : reshape(sliceAxis(U, 0, t, t + 1), [-1])
      const pred = kalmanPredict(s.x, s.P, m.F, m.Q, m.B, ut)
      const obs: number[] = []
      for (let i = 0; i < m.p; i++) if (Number.isFinite(zNumbers[t * m.p + i] ?? Number.NaN)) obs.push(i)
      s.pmeans.push(pred.x)
      s.pcovs.push(pred.P)
      if (obs.length === 0) {
        s.means.push(pred.x)
        s.covs.push(pred.P)
        s.nis.push(Number.NaN)
        s.observed.push(0)
        return { ...s, x: pred.x, P: pred.P, update: undefined }
      }
      const idx = fromNumbers(obs, [obs.length])
      const pick = (a: Value, axis: number): Value => take(a, castInt(idx), axis)
      const zt = pick(reshape(sliceAxis(Z, 0, t, t + 1), [-1]), 0)
      const Ht = obs.length === m.p ? m.H : pick(m.H, 0)
      const Rt = obs.length === m.p ? m.R : pick(pick(m.R, 0), 1)
      const up = kalmanUpdate(pred.x, pred.P, zt, Ht, Rt, { joseph })
      const yv = numbersOf(up.y)
      const Sv = primalOf(up.S)
      const w = numbersOf(primalOf(solve(Sv, fromNumbers(yv, [yv.length]))))
      let nis = 0
      for (let i = 0; i < yv.length; i++) nis += (yv[i] ?? 0) * (w[i] ?? 0)
      s.means.push(up.x)
      s.covs.push(up.P)
      s.nis.push(nis)
      s.observed.push(obs.length)
      return { ...s, x: up.x, P: up.P, logLik: add(s.logLik, up.logLikelihood), update: up }
    },
    done: (s, t) => divergedIfNotFinite(numbersOf(s.logLik), numbersOf(s.x)) ?? (t >= T ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `all ${T} observations filtered` : undefined),
    observe: (s): ObservationOf<KalmanFilterChannels> => {
      // A step with no observation (and the start) has no innovation.
      const nis = s.nis.at(-1)
      const predictedMean = s.pmeans.at(-1)
      const predictedCov = s.pcovs.at(-1)
      const up = s.update
      const state = (v: Value) => ({ role: 'state' as const, value: primalOf(v) })
      const output = (v: Value) => ({ role: 'output' as const, value: primalOf(v) })
      return {
        metrics: {
          logLikelihood: numbersOf(s.logLik)[0] ?? 0,
          ...(nis === undefined || Number.isNaN(nis) ? {} : { nis }),
        },
        tensors: {
          x: { role: 'state', value: numbersOf(s.x) },
          'filter/cov': state(s.P),
          ...(predictedMean === undefined ? {} : { 'filter/predicted-mean': state(predictedMean) }),
          ...(predictedCov === undefined ? {} : { 'filter/predicted-cov': state(predictedCov) }),
          ...(up === undefined
            ? {}
            : {
                'filter/innovation': output(up.y),
                'filter/innovation-cov': output(up.S),
                'filter/gain': output(up.K),
              }),
        },
      }
    },
  }
  return { algorithm, steps: T }
}

function castInt(v: Value): Value {
  return cast(v, 'int32')
}

/**
 * The Kalman filter over a sequence of observations (filterpy's `batch_filter`: predict then update at every step),
 * with the Joseph-form update, missing data and the exact log-likelihood. Built from operations, so the means and the
 * likelihood are differentiable in the model's matrices (maximum likelihood by gradients, or EM).
 *
 * @param model - The model.
 * @param observations - `[T, p]` (NaN marks missing values).
 * @param options - Inputs, Joseph form and tracing.
 * @returns Filtered and predicted moments, the log-likelihood and the NIS per step.
 * @concept kalman-filter
 * @index function Kalman filter over a sequence; rtsSmoother smooths it.
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * import { toArray } from 'omai-engine/tensor'
 * // A random walk observed with equal noise: the first filtered mean is halfway to z.
 * toArray(filtering.kalmanFilter({ F: [[1]], H: [[1]], Q: [[0]], R: [[1]], x0: [0], P0: [[1]] }, [[2]]).means) // => [[1]]
 * ```
 */
export function kalmanFilter(
  model: LinearGaussianModel,
  observations: TensorLike,
  options: { readonly inputs?: TensorLike; readonly joseph?: boolean } & Partial<
    Omit<RunOptions, 'maxSteps' | 'start'>
  > = {},
): KalmanResult {
  const { algorithm, steps } = kalmanFilterAlgorithm(model, observations, options)
  const s = runAlgorithm(algorithm, { maxSteps: steps, ...options }).state
  if (steps === 0) throw new OmaiError('value', 'kalmanFilter: no observations')
  return {
    means: stack(s.means),
    covariances: stack(s.covs),
    predictedMeans: stack(s.pmeans),
    predictedCovariances: stack(s.pcovs),
    logLikelihood: s.logLik,
    nis: s.nis,
    observed: s.observed,
  }
}

/** The output of {@link rtsSmoother}. */
export interface SmootherResult {
  /** Smoothed means `[T, n]` and covariances `[T, n, n]`. */
  readonly means: Value
  readonly covariances: Value
  /** Smoother gains J_t `[T - 1, n, n]` (for lag-one covariances and EM). */
  readonly gains: Value | undefined
}

/**
 * The state of {@link rtsSmootherAlgorithm}: the smoothed moments at the earliest observation reached. What came
 * before is on the tape (`smoother/mean` and the others), so a step never copies the pass.
 */
export interface RtsSmootherState {
  /** The earliest observation smoothed so far; 0 when the pass is done. */
  readonly t: number
  /** The smoothed mean `[n]` and covariance `[n, n]` at `t`. */
  readonly x: Value
  readonly P: Value
  /** The gain J_t of the last step; absent at the start, where the smoothed estimate is the filtered one. */
  readonly gain?: Value
}

/**
 * What {@link rtsSmootherAlgorithm} writes. The pass runs backwards, so step k of its tape holds observation
 * T - 1 - k: step 0 is the last filtered estimate, which has no gain.
 */
export interface RtsSmootherChannels {
  readonly 'smoother/mean': TensorSteps<'float64'>
  readonly 'smoother/cov': TensorSteps<'float64'>
  readonly 'smoother/gain': TensorSteps<'float64'>
}

const SMOOTHER_SCHEMA = channels({
  tensors: {
    'smoother/mean': { role: 'state', description: 'the smoothed mean at observation T - 1 - step', shape: ['state'] },
    'smoother/cov': {
      role: 'state',
      description: 'the smoothed covariance at observation T - 1 - step',
      shape: ['state', 'state'],
    },
    'smoother/gain': {
      role: 'output',
      description: 'the smoother gain J at observation T - 1 - step',
      shape: ['state', 'state'],
    },
  },
})

const smootherDescribed = (name: keyof RtsSmootherChannels): string => SMOOTHER_SCHEMA.tensors[name]?.description ?? ''

/**
 * The channels of {@link rtsSmootherAlgorithm}, for `observedRun`.
 *
 * @index table Typed channels of the Rauch-Tung-Striebel smoother.
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * Object.keys(filtering.rtsSmootherChannels) // => ['smoother/mean', 'smoother/cov', 'smoother/gain']
 * ```
 */
export const rtsSmootherChannels: ChannelTable<RtsSmootherChannels> = {
  'smoother/mean': stepChannels.float64(smootherDescribed('smoother/mean'), 'state'),
  'smoother/cov': stepChannels.float64(smootherDescribed('smoother/cov'), 'state', 'state'),
  'smoother/gain': stepChannels.float64(smootherDescribed('smoother/gain'), 'state', 'state'),
}

const rowAt = (v: Value, t: number): Value => reshape(sliceAxis(v, 0, t, t + 1), v.shape.slice(1))

/**
 * The Rauch-Tung-Striebel smoother as a traced algorithm: it starts at the last filtered estimate and takes one
 * {@link rtsStep} back in time per step.
 *
 * @param model - The model (F and Q are needed).
 * @param filtered - The output of {@link kalmanFilter}.
 * @returns The algorithm and the number of steps (one fewer than the observations).
 * @concept rts-smoother
 * @index algorithm Rauch-Tung-Striebel smoother, one backward step at a time.
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * const m = { F: [[1]], H: [[1]], Q: [[0]], R: [[1]], x0: [0], P0: [[100]] }
 * filtering.rtsSmootherAlgorithm(m, filtering.kalmanFilter(m, [[1], [3]])).steps // => 1
 * ```
 */
export function rtsSmootherAlgorithm(
  model: LinearGaussianModel,
  filtered: KalmanResult,
): { readonly algorithm: Algorithm<RtsSmootherState, keyof RtsSmootherChannels>; readonly steps: number } {
  const m = resolve(model)
  const T = filtered.means.shape[0] ?? 0
  const algorithm: Algorithm<RtsSmootherState, keyof RtsSmootherChannels> = {
    name: 'rts-smoother',
    config: { steps: T },
    schema: SMOOTHER_SCHEMA,
    init: () => {
      const x = rowAt(filtered.means, T - 1)
      const P = rowAt(filtered.covariances, T - 1)
      return { t: T - 1, x, P }
    },
    step: (s) => {
      const t = s.t - 1
      const P = rowAt(filtered.covariances, t)
      const x = rowAt(filtered.means, t)
      // The filter's own prediction of t + 1, which holds the control term B u that F x alone would leave out.
      const predicted = { x: rowAt(filtered.predictedMeans, t + 1), P: rowAt(filtered.predictedCovariances, t + 1) }
      const back = rtsStep({ x, P }, predicted, { x: s.x, P: s.P }, m.F)
      return { t, x: back.x, P: back.P, gain: back.J }
    },
    // Judged only at the end: the pass always fills every time step, finite or not.
    done: (s) => (s.t > 0 ? undefined : (divergedIfNotFinite(numbersOf(s.x), numbersOf(s.P)) ?? 'completed')),
    reason: (_s, _t, status) => (status === 'completed' ? `all ${T} estimates smoothed` : undefined),
    observe: (s): ObservationOf<RtsSmootherChannels> => ({
      tensors: {
        'smoother/mean': { role: 'state', value: primalOf(s.x) },
        'smoother/cov': { role: 'state', value: primalOf(s.P) },
        ...(s.gain === undefined ? {} : { 'smoother/gain': { role: 'output', value: primalOf(s.gain) } }),
      },
    }),
  }
  return { algorithm, steps: Math.max(0, T - 1) }
}

/**
 * The Rauch-Tung-Striebel smoother (filterpy's `rts_smoother`): backwards from the last filtered estimate,
 * J = P_t F^T (P_{t+1|t})^-1, x_t|T = x_t + J (x_{t+1|T} - x_{t+1|t}), P_t|T = P_t + J (P_{t+1|T} - P_{t+1|t}) J^T.
 * The prediction of t + 1 is the one the filter made, so control inputs given to the filter are kept. The run of
 * {@link rtsSmootherAlgorithm}; give a tracer (and a policy that keeps tensors) to record the pass.
 *
 * @param model - The model (F is needed).
 * @param filtered - The output of {@link kalmanFilter}.
 * @param options - Tracing.
 * @returns Smoothed moments and gains.
 * @concept rts-smoother
 * @index function The Rauch-Tung-Striebel smoother.
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * import { toArray } from 'omai-engine/tensor'
 * const m = { F: [[1]], H: [[1]], Q: [[0]], R: [[1]], x0: [0], P0: [[100]] }
 * // A constant observed twice: the smoothed estimates agree.
 * const s = filtering.rtsSmoother(m, filtering.kalmanFilter(m, [[1], [3]]))
 * toArray(s.means).map((r) => Math.round(r[0] * 1e6) / 1e6) // => [1.99005, 1.99005]
 * ```
 */
export function rtsSmoother(
  model: LinearGaussianModel,
  filtered: KalmanResult,
  options: Partial<Omit<RunOptions, 'maxSteps' | 'start'>> = {},
): SmootherResult {
  const { algorithm, steps } = rtsSmootherAlgorithm(model, filtered)
  // The moments are gathered as the pass goes, the last observation first, so that no step copies what came before.
  const means: Value[] = []
  const covariances: Value[] = []
  const gains: Value[] = []
  const gather = (s: RtsSmootherState): RtsSmootherState => {
    means.push(s.x)
    covariances.push(s.P)
    if (s.gain !== undefined) gains.push(s.gain)
    return s
  }
  const gathering: typeof algorithm = {
    ...algorithm,
    init: (k, watching) => gather(algorithm.init(k, watching)),
    step: (s, ctx) => gather(algorithm.step(s, ctx)),
  }
  runAlgorithm(gathering, { maxSteps: steps, ...options })
  return {
    means: stack(means.reverse()),
    covariances: stack(covariances.reverse()),
    gains: gains.length === 0 ? undefined : stack(gains.reverse()),
  }
}

/**
 * One backward step of the Rauch-Tung-Striebel smoother, for a transition `F` that may differ from step to step: from
 * the filtered moments at t, the one-step prediction of t + 1 from them and the smoothed moments at t + 1,
 * `J = P_t F^T (P_{t+1|t})^-1`, `x_t|T = x_t + J (x_{t+1|T} - x_{t+1|t})`,
 * `P_t|T = P_t + J (P_{t+1|T} - P_{t+1|t}) J^T`. {@link rtsSmoother} is this over a whole run of a fixed model.
 *
 * @param filtered - The filtered mean `[n]` and covariance `[n, n]` at t.
 * @param predicted - The prediction of t + 1 made from them: mean and covariance.
 * @param smoothed - The smoothed mean and covariance at t + 1.
 * @param F - The transition from t to t + 1.
 * @returns The smoothed mean and covariance at t and the gain J.
 * @concept rts-smoother
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * import { item } from 'omai-engine/tensor'
 * // A random walk observed once: the smoothed past follows the smoothed future by the gain.
 * const s = filtering.rtsStep({ x: [0], P: [[1]] }, { x: [0], P: [[2]] }, { x: [1], P: [[1]] }, [[1]])
 * item(s.x) // => 0.5
 * ```
 */
export function rtsStep(
  filtered: { readonly x: TensorLike; readonly P: TensorLike },
  predicted: { readonly x: TensorLike; readonly P: TensorLike },
  smoothed: { readonly x: TensorLike; readonly P: TensorLike },
  F: TensorLike,
): { readonly x: Value; readonly P: Value; readonly J: Value } {
  const Fv = asTensor(F)
  const P = asTensor(filtered.P)
  const Pp = asTensor(predicted.P)
  const J = transpose(solve(Pp, matmul(Fv, P)))
  const x = add(asTensor(filtered.x), mv(J, sub(asTensor(smoothed.x), asTensor(predicted.x))))
  return {
    x,
    P: symmetricPart(add(P, matmul(J, matmul(sub(asTensor(smoothed.P), Pp), transpose(J))))),
    J,
  }
}

/**
 * The steady-state Kalman filter: the limiting prior covariance P from the discrete Riccati equation and the constant
 * gain K = P H^T (H P H^T + R)^-1.
 *
 * @param F - Transition.
 * @param H - Observation matrix.
 * @param Q - Process noise.
 * @param R - Observation noise.
 * @returns The gain and the prior and posterior steady-state covariances.
 * @concept kalman-filter
 * @index function The steady-state Kalman filter.
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * import { item } from 'omai-engine/tensor'
 * // Random walk with q = r = 1: P = (1 + sqrt 5) / 2.
 * Math.abs(item(filtering.steadyStateKalman([[1]], [[1]], [[1]], [[1]]).prior) - (1 + Math.sqrt(5)) / 2) < 1e-10 // => true
 * ```
 */
export function steadyStateKalman(
  F: TensorLike,
  H: TensorLike,
  Q: TensorLike,
  R: TensorLike,
): { readonly K: Value; readonly prior: Value; readonly posterior: Value } {
  const Fv = asTensor(F)
  const Hv = asTensor(H)
  const prior = solveDare(transpose(Fv), transpose(Hv), Q, R)
  const S = add(matmul(Hv, matmul(prior, transpose(Hv))), asTensor(R))
  const K = transpose(solve(S, matmul(Hv, prior)))
  const n = Fv.shape[0] ?? 0
  return { K, prior, posterior: matmul(sub(eye(n), matmul(K, Hv)), prior) }
}

/**
 * The log-likelihood log p(z_1..T) of a linear-Gaussian model by the prediction-error decomposition (the Kalman
 * filter's sum of innovation log-densities), differentiable in the model.
 *
 * @param model - The model.
 * @param observations - `[T, p]`.
 * @returns The log-likelihood.
 * @concept kalman-filter
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(filtering.kalmanLogLikelihood({ F: [[1]], H: [[1]], Q: [[0]], R: [[1]], x0: [0], P0: [[1]] }, [[0]])) + 0.5 * Math.log(4 * Math.PI)) < 1e-12 // => true
 * ```
 */
export function kalmanLogLikelihood(model: LinearGaussianModel, observations: TensorLike): Value {
  return kalmanFilter(model, observations).logLikelihood
}

/** The outcome of {@link nisTest}. */
export interface ConsistencyReport {
  /** The mean NIS over the observed steps. */
  readonly meanNis: number
  /** The chi-square acceptance interval of the sum of NIS at the given level. */
  readonly interval: readonly [number, number]
  readonly consistent: boolean
  readonly degreesOfFreedom: number
}

/**
 * The normalised-innovation-squared consistency test: for a correct model the sum of NIS over the run is chi-square
 * with sum(p_t) degrees of freedom; the filter is consistent when it falls in the central (1 - alpha) interval.
 *
 * @param filtered - The output of {@link kalmanFilter}.
 * @param alpha - The level (default 0.05).
 * @returns The mean NIS, the interval and the verdict.
 * @concept filter-consistency
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * const f = filtering.kalmanFilter({ F: [[1]], H: [[1]], Q: [[0]], R: [[1]], x0: [0], P0: [[1]] }, [[0.3], [-0.5], [1.1], [-0.2]])
 * filtering.nisTest(f).degreesOfFreedom // => 4
 * ```
 */
export function nisTest(filtered: KalmanResult, alpha = 0.05): ConsistencyReport {
  let total = 0
  let dof = 0
  let count = 0
  filtered.nis.forEach((v, t) => {
    if (!Number.isFinite(v)) return
    total += v
    dof += filtered.observed[t] ?? 0
    count += 1
  })
  const d = chi2(dof)
  const lo = numbersOf(d.ppf(alpha / 2))[0] ?? 0
  const hi = numbersOf(d.ppf(1 - alpha / 2))[0] ?? Number.POSITIVE_INFINITY
  return {
    meanNis: count === 0 ? Number.NaN : total / count,
    interval: [lo, hi],
    consistent: total >= lo && total <= hi,
    degreesOfFreedom: dof,
  }
}

/**
 * The normalised estimation error squared (NEES) of filtered estimates against known true states: e^T P^-1 e per
 * step, chi-square with n degrees of freedom for a consistent filter.
 *
 * @param filtered - The output of {@link kalmanFilter} (or smoothed moments).
 * @param truth - True states `[T, n]`.
 * @returns NEES per step.
 * @concept filter-consistency
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * const f = filtering.kalmanFilter({ F: [[1]], H: [[1]], Q: [[0]], R: [[1]], x0: [0], P0: [[1]] }, [[2]])
 * filtering.nees(f, [[0]]) // => [2]
 * ```
 */
export function nees(filtered: Pick<KalmanResult, 'means' | 'covariances'>, truth: TensorLike): number[] {
  const X = primalOf(filtered.means)
  const P = primalOf(filtered.covariances)
  const tr = asTensor(truth)
  const T = X.shape[0] ?? 0
  const n = X.shape[1] ?? 0
  const tv = numbersOf(tr)
  return Array.from({ length: T }, (_, t) => {
    const e = Float64Array.from({ length: n }, (_, i) => (X.data[t * n + i] ?? 0) - (tv[t * n + i] ?? 0))
    const Pt = fromNumbers(P.data.slice(t * n * n, (t + 1) * n * n), [n, n])
    const w = numbersOf(primalOf(solve(Pt, fromNumbers(e, [n]))))
    let s = 0
    for (let i = 0; i < n; i++) s += (e[i] ?? 0) * (w[i] ?? 0)
    return s
  })
}
