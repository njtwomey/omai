/**
 * Mean-flow and shortcut models: networks that predict the average velocity over a time interval instead of the
 * instantaneous one, so one step of any size lands on the flow's trajectory. The mean-flow identity (Geng et al., 2025) turns
 * the definition of the average velocity into a training target built with one forward-mode derivative of the network
 * (`meanFlowTarget`, `meanFlowLoss`); the shortcut model (Frans et al., 2025) builds the target for a step from two steps of
 * half the size (`shortcutTarget`). Time runs from noise (t = 0) to data (t = 1), and a point x at time r is carried to time
 * t by x + (t - r) u(x, r, t), as in `gaussianMixtureTruth(...).averageVelocity`, the exact u to compare with.
 *
 * @index module Mean-flow and shortcut targets: average-velocity networks trained by one JVP or two half steps.
 */

import { jvp } from '../autodiff/index.ts'
import { type Module, mlp, type Params, SiLU } from '../nn/index.ts'
import type { Key } from '../random/index.ts'
import {
  add,
  concat,
  mean,
  mul,
  onesLike,
  promoteFloat,
  square,
  stopGradient,
  sub,
  type TensorLike,
  type Value,
} from '../tensor/index.ts'
import { sampleColumn } from './_columns.ts'
import type { Levels } from './few-step.ts'
import { type FlowPath, flowPathCoefficients } from './flow-paths.ts'

/**
 * An average-velocity model u(x, r, t) of a flow: for points x at time r, the displacement to time t divided by t - r.
 * The times arrive as columns `[N, 1, ...]` of tensors, so the model can be differentiated in them.
 *
 * @index structure An average-velocity function (x, r, t) of a mean-flow model.
 */
export type MeanFlowModel = (x: Value, r: Value, t: Value) => Value

/**
 * The mean-flow target: u(x, r, t) = v + (t - r)(v . grad_x u + d_r u), the identity that follows from differentiating
 * (t - r) u(x_r, r, t) = x_t - x_r along the trajectory, where x_t, the end point, does not move and x_r moves with the
 * velocity v. The derivative in the bracket is one forward-mode derivative (`jvp`) of the model along (v, 1) in (x, r), and
 * the target carries no gradient. With the exact average velocity and the exact marginal velocity the target is the model.
 *
 * @param model - The average-velocity model.
 * @param x - Points `[N, ...]` at time r.
 * @param v - The velocity at (x, r): the marginal velocity, or a conditional one (x_1 - x_0), whose expectation it is.
 * @param r - The start times, one for all points or one per point.
 * @param t - The end times, in the same form.
 * @returns The target `[N, ...]`, held constant.
 * @concept flow-matching
 * @index function Mean-flow regression target v + (t - r)(v . grad u + d_r u) by one JVP of the model.
 * @example
 * ```ts
 * import { meanFlowTarget } from 'omai-engine/stochastic'
 * import { full, toArray } from 'omai-engine/tensor'
 * // A model of constant average velocity 3 has no derivative, so the target is the velocity itself.
 * toArray(meanFlowTarget((x) => full(x.shape, 3), [[0]], [[2]], 0, 1)) // => [[2]]
 * ```
 */
export function meanFlowTarget(model: MeanFlowModel, x: TensorLike, v: TensorLike, r: Levels, t: Levels): Value {
  const [xs, vs] = promoteFloat(x, v) as [Value, Value]
  const [rc, tc] = [sampleColumn(r, xs.shape), sampleColumn(t, xs.shape)]
  const { tangent } = jvp(([point, start]: [Value, Value]) => model(point, start, tc), [xs, rc], [vs, onesLike(rc)])
  return stopGradient(add(vs, mul(sub(tc, rc), tangent)))
}

/** Options of {@link meanFlowLoss}. */
export interface MeanFlowLossOptions {
  /** The path of the pairs (default 'linear'). */
  readonly path?: FlowPath
}

/**
 * The mean-flow loss: for pairs of noise x_0 and data x_1, the point x_r on the path at time r and the path's velocity v
 * there, the mean squared error between the model's u(x_r, r, t) and {@link meanFlowTarget}. Differentiate through the model's
 * parameters. With r = t it is the flow-matching loss, since the target is then v itself.
 *
 * @param model - The average-velocity model.
 * @param x0 - Noise samples `[N, ...]`.
 * @param x1 - Data samples `[N, ...]`.
 * @param r - The start times, one for all pairs or one per pair.
 * @param t - The end times, in the same form.
 * @param options - The path (default linear).
 * @returns The scalar loss.
 * @concept flow-matching
 * @index function Mean-flow loss of an average-velocity model on noise-data pairs.
 * @example
 * ```ts
 * import { meanFlowLoss } from 'omai-engine/stochastic'
 * import { full, item } from 'omai-engine/tensor'
 * // The pair (0, 2) has velocity 2; a model that says 2 everywhere is exact.
 * item(meanFlowLoss((x) => full(x.shape, 2), [[0]], [[2]], 0.25, 0.75)) // => 0
 * ```
 */
export function meanFlowLoss(
  model: MeanFlowModel,
  x0: TensorLike,
  x1: TensorLike,
  r: Levels,
  t: Levels,
  options: MeanFlowLossOptions = {},
): Value {
  const [noise, data] = promoteFloat(x0, x1) as [Value, Value]
  const c = flowPathCoefficients(options.path ?? 'linear')
  const at = (fn: (u: number) => number): Value => sampleColumn(r, data.shape, fn)
  const xr = add(mul(at(c.noise), noise), mul(at(c.data), data))
  const v = add(mul(at(c.dNoise), noise), mul(at(c.dData), data))
  const target = meanFlowTarget(model, xr, v, r, t)
  return mean(square(sub(model(xr, sampleColumn(r, data.shape), sampleColumn(t, data.shape)), target)))
}

/**
 * A shortcut model s(x, t, d): the velocity to use for a step of size d from time t, so that x + d s(x, t, d) lands on the flow.
 *
 * @index structure A shortcut function (x, t, d) giving the velocity for a step of size d.
 */
export type ShortcutModel = (x: Value, t: Levels, d: Levels) => Value

/**
 * The self-consistency target of a shortcut model (Frans et al., 2025): one step of size d should equal two steps of size
 * d / 2, so the target for s(x, t, d) is the average of s(x, t, d/2) and the model's velocity after taking that half step,
 * s(x + d/2 s(x, t, d/2), t + d/2, d/2). The target carries no gradient.
 *
 * @param model - The shortcut model.
 * @param x - Points `[N, ...]` at time t.
 * @param t - The start times, one for all points or one per point.
 * @param d - The step sizes of the target, in the same form.
 * @returns The target `[N, ...]`, held constant.
 * @concept flow-matching
 * @index function Shortcut-model target: one step of size d equals two steps of size d / 2.
 * @example
 * ```ts
 * import { shortcutTarget } from 'omai-engine/stochastic'
 * import { mul, toArray } from 'omai-engine/tensor'
 * // The velocity field s = x moves 1 to 1.5 in a half step of 1: (1 + 1.5) / 2 = 1.25.
 * toArray(shortcutTarget((x) => mul(x, 1), [[1]], 0, 1)) // => [[1.25]]
 * ```
 */
export function shortcutTarget(model: ShortcutModel, x: TensorLike, t: Levels, d: Levels): Value {
  const [xs] = promoteFloat(x) as [Value]
  const half: Levels = typeof d === 'number' ? d / 2 : d.map((s) => s / 2)
  const first = model(xs, t, half)
  const later = addLevels(t, half)
  const second = model(add(xs, mul(first, sampleColumn(half, xs.shape))), later, half)
  return stopGradient(mul(add(first, second), 0.5))
}

/** The sum of two levels, each a number for every sample or a number per sample. */
function addLevels(a: Levels, b: Levels): Levels {
  if (typeof a === 'number') return typeof b === 'number' ? a + b : b.map((v) => a + v)
  return a.map((v, i) => v + (typeof b === 'number' ? b : (b[i] ?? 0)))
}

/** A mean-flow network: an MLP over [x, r, t] and the average-velocity model of given parameters. */
export interface MeanFlowNetwork {
  readonly module: Module<Value, Value>
  readonly dim: number
  /** The model u(x, r, t) with given parameters, differentiable in x, r and t. */
  model(params: Params): MeanFlowModel
}

/**
 * A small average-velocity network for `[N, dim]` data: SiLU layers over the sample concatenated with r and t.
 *
 * @param options - dim, hidden widths (default [32, 32]) and the initialisation key.
 * @returns The network.
 * @concept flow-matching
 * @index function A small MLP over (x, r, t) as a differentiable average-velocity model.
 * @example
 * ```ts
 * import { meanFlowNetwork } from 'omai-engine/stochastic'
 * meanFlowNetwork({ dim: 2, hidden: [8] }).module.parameterCount() // => 58
 * ```
 */
export function meanFlowNetwork(options: {
  readonly dim: number
  readonly hidden?: readonly number[]
  readonly key?: Key
}): MeanFlowNetwork {
  const module = mlp([options.dim + 2, ...(options.hidden ?? [32, 32]), options.dim], {
    activation: () => new SiLU(),
    ...(options.key === undefined ? {} : { key: options.key }),
  }) as unknown as Module<Value, Value>
  return {
    module,
    dim: options.dim,
    model: (params) => (x, r, t) => module.apply(params, concat([x, r, t], 1), { train: false }),
  }
}
