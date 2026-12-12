/**
 * Gaussian-process regression in time linear in the number of points, for a one-dimensional input and a Matérn
 * kernel of half-integer smoothness: the process is the output of a linear stochastic differential equation
 * (`maternStateSpace` of the kernels domain), so a Kalman filter over the sorted inputs followed by a
 * Rauch-Tung-Striebel smoother gives the exact posterior of the function, and the filter's innovations give the exact log
 * marginal likelihood, without ever forming or factorising the n by n kernel matrix.
 */

import { OmaiError } from '../base/index.ts'
import { kalmanPredict, kalmanUpdate, rtsStep } from '../dynamics/filtering/kalman.ts'
import { discretise, type StateSpaceKernel } from '../kernels/state-space.ts'
import {
  argsort,
  asTensor,
  fromStorage,
  item,
  matmul,
  reshape,
  stack,
  swapaxes,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'

/** The posterior of a state-space Gaussian-process regression. */
export interface StateSpaceGpFit {
  /** The posterior mean of the function at the requested inputs, `[m]`. */
  readonly mean: Tensor
  /** The posterior variance of the function (without the observation noise) at the requested inputs, `[m]`. */
  readonly variance: Tensor
  /** The log marginal likelihood of the observations. */
  readonly logMarginalLikelihood: number
}

interface GridPoint {
  readonly t: number
  /** The observations at this input. */
  readonly train: number[]
  /** The requested outputs at this input. */
  readonly test: number[]
}

/**
 * Exact Gaussian-process regression for a Matérn process in state-space form, by a Kalman filter and smoother over the
 * sorted inputs (Hartikainen and Särkkä 2010): a transition and process noise from `discretise` for every gap, one
 * Kalman update per observation, and a backward smoothing pass. The cost is linear in the number of inputs (and
 * cubic in the state size, at most 3), against the cubic cost of the dense Gram matrix. Inputs need not be sorted or
 * evenly spaced, and repeated inputs are fine.
 *
 * @param model - The process, from `maternStateSpace`.
 * @param x - Observation inputs `[n]`.
 * @param y - Observations `[n]`.
 * @param noiseVariance - The variance of the Gaussian observation noise.
 * @param options - `at`: the inputs to predict at (default the observation inputs, in their given order).
 * @returns The posterior mean and variance of the function at `at` and the log marginal likelihood.
 * @throws OmaiError with code `shape` for inputs and observations of different lengths or an input that is not one-dimensional, and `domain` for a negative noise variance.
 * @index function Exact Matern Gaussian-process regression in linear time by Kalman filter and smoother.
 * @example
 * ```ts
 * import { stateSpaceGp } from 'omai-engine/gp'
 * import { maternStateSpace } from 'omai-engine/kernels'
 * import { toArray } from 'omai-engine/tensor'
 * const fit = stateSpaceGp(maternStateSpace({ nu: 0.5 }), [0, 1, 2], [0, 1, 0], 0.1)
 * toArray(fit.mean).map((v) => Math.round(v * 1e4) / 1e4) // => [0.0338, 0.8865, 0.0338]
 * ```
 */
export function stateSpaceGp(
  model: StateSpaceKernel,
  x: TensorLike,
  y: TensorLike,
  noiseVariance: number,
  options: { readonly at?: TensorLike } = {},
): StateSpaceGpFit {
  const inputs = toFlat(asTensor(x))
  const targets = toFlat(asTensor(y))
  const wanted = options.at === undefined ? inputs : toFlat(asTensor(options.at))
  if (inputs.length !== targets.length)
    throw new OmaiError('shape', `stateSpaceGp: ${inputs.length} inputs but ${targets.length} observations`)
  if (!(noiseVariance >= 0))
    throw new OmaiError('domain', `stateSpaceGp: the noise variance must not be negative, got ${noiseVariance}`)
  const times = fromStorage(Float64Array.from([...inputs, ...wanted]), [inputs.length + wanted.length], 'float64')
  // One node per distinct input: the observations and the requested outputs at the same input share its state.
  const grid: GridPoint[] = []
  for (const i of toFlat(argsort(times, 0))) {
    const isTrain = i < inputs.length
    const t = isTrain ? (inputs[i] as number) : (wanted[i - inputs.length] as number)
    let node = grid.at(-1)
    if (node === undefined || node.t !== t) {
      node = { t, train: [], test: [] }
      grid.push(node)
    }
    if (isTrain) node.train.push(i)
    else node.test.push(i - inputs.length)
  }
  const size = model.order
  const R = fromStorage(Float64Array.of(noiseVariance), [1, 1], 'float64')
  const gaps = new Map<number, { A: Tensor; Q: Tensor }>()
  const filtered: { x: Value; P: Value }[] = []
  const predicted: { x: Value; P: Value }[] = []
  const transitions: Tensor[] = []
  let logLikelihood = 0
  let state: { x: Value; P: Value } = { x: zeros([size]), P: model.Pinf }
  for (const [k, point] of grid.entries()) {
    if (k > 0) {
      const dt = point.t - (grid[k - 1] as GridPoint).t
      let step = gaps.get(dt)
      if (step === undefined) {
        step = discretise(model, dt)
        gaps.set(dt, step)
      }
      transitions.push(step.A)
      state = kalmanPredict(state.x, state.P, step.A, step.Q)
    }
    predicted.push(state)
    for (const i of point.train) {
      const update = kalmanUpdate(state.x, state.P, [targets[i] as number], model.H, R)
      logLikelihood += item(update.logLikelihood)
      state = { x: update.x, P: update.P }
    }
    filtered.push(state)
  }
  const smoothed: { x: Value; P: Value }[] = Array.from(filtered)
  for (let k = grid.length - 2; k >= 0; k--) {
    const next = rtsStep(
      filtered[k] as { x: Value; P: Value },
      predicted[k + 1] as { x: Value; P: Value },
      smoothed[k + 1] as { x: Value; P: Value },
      transitions[k] as Tensor,
    )
    smoothed[k] = { x: next.x, P: next.P }
  }
  const mean = new Map<number, Value>()
  const variance = new Map<number, Value>()
  for (const [k, point] of grid.entries()) {
    const s = smoothed[k] as { x: Value; P: Value }
    for (const j of point.test) {
      mean.set(j, reshape(matmul(model.H, reshape(s.x, [-1, 1])), []))
      variance.set(j, reshape(matmul(model.H, matmul(s.P, swapaxes(model.H, 0, 1))), []))
    }
  }
  const ordered = (m: Map<number, Value>): Tensor =>
    (wanted.length === 0
      ? zeros([0])
      : stack(
          Array.from(wanted, (_, j) => m.get(j) as Value),
          0,
        )) as Tensor
  return { mean: ordered(mean), variance: ordered(variance), logMarginalLikelihood: logLikelihood }
}
