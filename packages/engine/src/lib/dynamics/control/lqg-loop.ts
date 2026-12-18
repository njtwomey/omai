/**
 * A simulated linear-quadratic-Gaussian loop: a plant x+ = A x + B u + w, y = C x + v with Gaussian process and measurement
 * noise, an estimator that runs beside it in predictor form, xHat+ = A xHat + B u + L (y - C xHat), and the controller
 * u = -K xHat that acts on the estimate (or, to see what the estimator costs, on the true state). Each step is one
 * sample: the measurement, the input, the stage cost x^T Q x + u^T R u and the next state and estimate, all on the tape.
 * The gains come from the Riccati equations (`dlqr` and `dlqe`), which the separation principle lets one solve apart.
 */

import { OmaiError } from '../../base/index.ts'
import { eigh } from '../../numerics/linalg/index.ts'
import { foldIn, type Key, multivariateNormal } from '../../random/index.ts'
import {
  add,
  asFloat,
  asTensor,
  item,
  matmul,
  max,
  maximum,
  min,
  mul,
  neg,
  reshape,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor,
  withContract,
} from '../../trace/index.ts'

/** The plant of a loop: x+ = A x + B u + w, y = C x + v. */
export interface LqgPlant {
  /** The dynamics A `[n, n]`. */
  readonly a: TensorLike
  /** The input matrix B `[n, m]`. */
  readonly b: TensorLike
  /** The measurement matrix C `[p, n]`. */
  readonly c: TensorLike
}

/** The weights of the cost and the covariances of the noise. */
export interface LqgWeights {
  /** The state weight Q `[n, n]` of the stage cost. */
  readonly q: TensorLike
  /** The input weight R `[m, m]` of the stage cost. */
  readonly r: TensorLike
  /** The process-noise covariance W `[n, n]` (positive semi-definite). */
  readonly w: TensorLike
  /** The measurement-noise covariance V `[p, p]` (positive semi-definite). */
  readonly v: TensorLike
}

/** The feedback gain and the estimator gain of a loop. */
export interface LqgGains {
  /** The regulator gain K `[m, n]`: u = -K xHat. */
  readonly k: TensorLike
  /** The predictor-form estimator gain L `[n, p]`. */
  readonly l: TensorLike
}

/** Options of {@link lqgLoopAlgorithm}. */
export interface LqgLoopOptions {
  /** `'estimate'` (default): u = -K xHat; `'state'`: u = -K x, the regulator with perfect knowledge of the state. */
  readonly feedback?: 'estimate' | 'state'
  /** The first state `[n]` (default zeros). */
  readonly x0?: TensorLike
  /** The first estimate `[n]` (default zeros). */
  readonly xHat0?: TensorLike
  /** The number of steps (default 100). */
  readonly steps?: number
  readonly name?: string
}

/** The state of {@link lqgLoopAlgorithm}. */
export interface LqgLoopState {
  /** Steps taken. */
  readonly step: number
  /** The plant state after the step. */
  readonly x: Tensor
  /** The estimate of the state after the step. */
  readonly xHat: Tensor
  /** The measurement of the last step. */
  readonly y: Tensor
  /** The input of the last step. */
  readonly u: Tensor
  /** The stage costs summed over the steps taken. */
  readonly cost: number
}

/** The paths {@link lqgLoopAlgorithm} logs, as a type. */
export type LqgLoopPath =
  | 'lqg/x'
  | 'lqg/xHat'
  | 'lqg/y'
  | 'lqg/u'
  | 'lqg/stageCost'
  | 'lqg/cost'
  | 'lqg/estimationError'

/** What an LQG loop logs, by path: the state and its estimate, the measurement and the input, the costs and the error. */
export const lqgLoopContract: Contract<LqgLoopState, LqgLoopPath> = defineContract({
  'lqg/x': tensor({ role: 'state', shape: ['state'], description: 'the plant state after the step' }),
  'lqg/xHat': tensor({
    role: 'state',
    shape: ['state'],
    description: "the estimator's estimate of the state after the step",
  }),
  'lqg/y': tensor({ role: 'output', shape: ['output'], description: 'the measurement taken in the step' }),
  'lqg/u': tensor({ role: 'output', shape: ['input'], description: 'the input applied in the step' }),
  'lqg/stageCost': scalar({ description: 'x^T Q x + u^T R u of the step', direction: 'lower' }),
  'lqg/cost': scalar({ description: 'the stage costs summed over the steps so far', direction: 'lower' }),
  'lqg/estimationError': scalar({
    description: 'the length of the estimation error x - xHat after the step',
    direction: 'lower',
  }),
})

/** What {@link lqgLoopAlgorithm} writes. */
export interface LqgLoopChannels {
  readonly 'lqg/x': TensorSteps<'float64'>
  readonly 'lqg/xHat': TensorSteps<'float64'>
  readonly 'lqg/y': TensorSteps<'float64'>
  readonly 'lqg/u': TensorSteps<'float64'>
  readonly 'lqg/stageCost': RealSteps
  readonly 'lqg/cost': RealSteps
  readonly 'lqg/estimationError': RealSteps
}

/**
 * The channels of {@link lqgLoopAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lqgLoopChannels } from 'omai-engine/dynamics/control'
 * Object.keys(lqgLoopChannels).length // => 7
 * ```
 */
export const lqgLoopChannels: ChannelTable<LqgLoopChannels> = {
  'lqg/x': stepChannels.float64(lqgLoopContract['lqg/x'].description, 'state'),
  'lqg/xHat': stepChannels.float64(lqgLoopContract['lqg/xHat'].description, 'state'),
  'lqg/y': stepChannels.float64(lqgLoopContract['lqg/y'].description, 'output'),
  'lqg/u': stepChannels.float64(lqgLoopContract['lqg/u'].description, 'input'),
  'lqg/stageCost': stepChannels.real(lqgLoopContract['lqg/stageCost'].description, 'lower'),
  'lqg/cost': stepChannels.real(lqgLoopContract['lqg/cost'].description, 'lower'),
  'lqg/estimationError': stepChannels.real(lqgLoopContract['lqg/estimationError'].description, 'lower'),
}

/** A matrix S with S S^T = cov, for a covariance that may be singular (noise on some directions only). */
function noiseRoot(cov: TensorLike, name: string): Value {
  const { eigenvalues, eigenvectors } = eigh(asFloat(asTensor(cov)), { symmetrise: true })
  const top = item(max(eigenvalues)) as number
  if (!(item(min(eigenvalues)) >= -1e-9 * Math.max(1, Math.abs(top))))
    throw new OmaiError('value', `lqgLoopAlgorithm: ${name} must be positive semi-definite`)
  return mul(eigenvectors, sqrt(maximum(eigenvalues, 0)))
}

/**
 * A linear-quadratic-Gaussian control loop as a steppable algorithm. Each step takes one sample of the plant
 * x+ = A x + B u + w, y = C x + v with w ~ N(0, W) and v ~ N(0, V) drawn from the step's key (a covariance may be singular):
 * the measurement y of the state, the input u = -K xHat (or -K x with `feedback: 'state'`), the stage cost
 * x^T Q x + u^T R u, then the plant moves and the estimator follows, xHat+ = A xHat + B u + L (y - C xHat). With the gains
 * of the Riccati equations (`dlqr` for K, `dlqe` for L) this is the LQG controller of `lqg` in closed loop with noise: the
 * estimation error x - xHat is then a stationary process of covariance P (the `dlqe` one) whatever the regulator does,
 * and the loop's long-run cost is that of the regulator with perfect state plus what the estimation error adds.
 * The state serialises and resumes (the noise at a step comes from the step's key).
 *
 * @param plant - A, B and C.
 * @param weights - The cost weights Q and R and the noise covariances W and V.
 * @param gains - The regulator gain K and the estimator gain L.
 * @param options - Feedback on the estimate or on the state, first state and estimate, steps.
 * @returns The algorithm; it logs the paths of {@link lqgLoopContract}.
 * @throws OmaiError with code `shape` for matrices that do not fit together, and `value` for a noise covariance that is
 *   not positive semi-definite.
 * @concept lqg
 * @index algorithm Simulated LQG loop: noisy plant, estimator and feedback, one sample per step.
 * @example
 * ```ts
 * import { control } from 'omai-engine/dynamics'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const plant = { a: [[1.1]], b: [[1]], c: [[1]] }
 * const k = control.dlqr(plant.a, plant.b, [[1]], [[1]]).K
 * const l = control.dlqe(plant.a, [[1]], plant.c, [[0.1]], [[0.2]]).L
 * const loop = control.lqgLoopAlgorithm(plant, { q: [[1]], r: [[1]], w: [[0.1]], v: [[0.2]] }, { k, l }, { x0: [1] })
 * runAlgorithm(loop, { maxSteps: 50, seed: 1 }).state.step // => 50
 * ```
 */
export function lqgLoopAlgorithm(
  plant: LqgPlant,
  weights: LqgWeights,
  gains: LqgGains,
  options: LqgLoopOptions = {},
): Algorithm<LqgLoopState, LqgLoopPath> {
  const [A, B, C] = [plant.a, plant.b, plant.c].map((m) => asFloat(asTensor(m))) as [Value, Value, Value]
  const [Q, R, K, L] = [weights.q, weights.r, gains.k, gains.l].map((m) => asFloat(asTensor(m))) as [
    Value,
    Value,
    Value,
    Value,
  ]
  const n = A.shape[0] ?? 0
  const m = B.shape[1] ?? 0
  const p = C.shape[0] ?? 0
  const fits = (value: Value, shape: readonly number[]): boolean =>
    value.shape.length === shape.length && value.shape.every((s, i) => s === shape[i])
  const wrong = [
    ['a', A, [n, n]],
    ['b', B, [n, m]],
    ['c', C, [p, n]],
    ['q', Q, [n, n]],
    ['r', R, [m, m]],
    ['k', K, [m, n]],
    ['l', L, [n, p]],
  ] as const
  for (const [name, value, shape] of wrong)
    if (!fits(value, shape)) throw new OmaiError('shape', `lqgLoopAlgorithm: ${name} needs shape [${shape.join(', ')}]`)
  const noise = { w: noiseRoot(weights.w, 'w'), v: noiseRoot(weights.v, 'v') }
  if (!fits(noise.w, [n, n]) || !fits(noise.v, [p, p]))
    throw new OmaiError('shape', 'lqgLoopAlgorithm: w needs shape [n, n] and v shape [p, p]')
  const onEstimate = (options.feedback ?? 'estimate') === 'estimate'
  const steps = options.steps ?? 100
  const [x0, xHat0] = [options.x0, options.xHat0].map((v) =>
    v === undefined ? zeros([n]) : reshape(asFloat(asTensor(v)), [-1]),
  ) as [Value, Value]
  if (x0.shape[0] !== n || xHat0.shape[0] !== n)
    throw new OmaiError('shape', `lqgLoopAlgorithm: x0 and xHat0 need ${n} entries`)
  const mv = (a: Value, v: Value): Value => reshape(matmul(a, reshape(v, [-1, 1])), [-1])
  const quadratic = (a: Value, v: Value): number => item(sum(mul(v, mv(a, v)))) as number
  const sample = (root: Value, d: number, key: Key): Value =>
    reshape(multivariateNormal(key, zeros([d]), root, 1), [-1])
  return {
    name: options.name ?? 'lqg-loop',
    config: { feedback: onEstimate ? 'estimate' : 'state', steps, states: n, inputs: m, outputs: p },
    schema: withContract(channels({}), lqgLoopContract),
    init: () => ({ step: 0, x: x0 as Tensor, xHat: xHat0 as Tensor, y: mv(C, x0) as Tensor, u: zeros([m]), cost: 0 }),
    step: (s, ctx) => {
      const process = sample(noise.w, n, foldIn(ctx.key, 0))
      const measurement = sample(noise.v, p, foldIn(ctx.key, 1))
      const y = add(mv(C, s.x), measurement)
      const u = neg(mv(K, onEstimate ? s.xHat : s.x))
      const stage = quadratic(Q, s.x) + quadratic(R, u)
      const x = add(add(mv(A, s.x), mv(B, u)), process)
      const xHat = add(add(mv(A, s.xHat), mv(B, u)), mv(L, sub(y, mv(C, s.xHat))))
      const cost = s.cost + stage
      if (ctx.wants('lqg/x')) ctx.log('lqg/x', x)
      if (ctx.wants('lqg/xHat')) ctx.log('lqg/xHat', xHat)
      if (ctx.wants('lqg/y')) ctx.log('lqg/y', y)
      if (ctx.wants('lqg/u')) ctx.log('lqg/u', u)
      if (ctx.wants('lqg/stageCost')) ctx.log('lqg/stageCost', stage)
      if (ctx.wants('lqg/cost')) ctx.log('lqg/cost', cost)
      if (ctx.wants('lqg/estimationError'))
        ctx.log('lqg/estimationError', item(sqrt(sum(square(sub(x, xHat))))) as number)
      return { step: s.step + 1, x: x as Tensor, xHat: xHat as Tensor, y: y as Tensor, u: u as Tensor, cost }
    },
    done: (s) =>
      divergedIfNotFinite(toFlat(s.x), toFlat(s.xHat), s.cost) ?? (s.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `all ${steps} steps were taken` : undefined),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as LqgLoopState,
  }
}
