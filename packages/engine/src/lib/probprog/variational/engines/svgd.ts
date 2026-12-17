/**
 * Stein variational gradient descent (Liu and Wang 2016, arXiv:1608.04471) on a program: a set of particles in the unconstrained
 * space of the program's continuous latent sites, moved along the direction phi(x_i) = mean over j of [k(x_j, x_i) grad log p(x_j)
 * + grad over x_j of k(x_j, x_i)] that most reduces their KL divergence from the posterior in the RKHS of the kernel k. The first
 * term pulls the particles towards high density, the second pushes them apart; with one particle the direction is the gradient of
 * the log density and the run is MAP. The kernel is one of the library's stationary kernels (`rbfKernel`, `rationalQuadraticKernel`)
 * with the median heuristic for its length scale, the direction is computed on tensors with the kernel's own derivative (equal
 * to `svgdDirection` of `omai-engine/sampling` for the RBF kernel, which the tests hold), and the step is taken by an optimiser
 * of the library's table (Adam by default, Adagrad as in the paper). The posterior is the particles, mapped back to the sites'
 * supports, as equally weighted draws: there is no density, so no bound.
 */

import { valueAndGrad } from '../../../autodiff/index.ts'
import { type Json, OmaiError } from '../../../base/index.ts'
import { type Kernel, rationalQuadraticKernel, rbfKernel } from '../../../kernels/index.ts'
import { adam, applyUpdates, type GradientTransformation } from '../../../optim/index.ts'
import { type Key, uniform } from '../../../random/index.ts'
import { medianBandwidth } from '../../../sampling/index.ts'
import {
  abs,
  arange,
  asTensor,
  div,
  item,
  matmul,
  max,
  mean,
  neg,
  primalOf,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  transpose,
  type Value,
} from '../../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  type StepContext,
  stepChannels,
  type TensorSteps,
  toleranceStop,
} from '../../../trace/index.ts'
import { potentialEnergy } from '../../density.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import type { Model } from '../../primitives.ts'

/** The kernels {@link svgdProgramAlgorithm} offers: stationary kernels of the library, smooth where two particles meet. */
export type SvgdKernel = 'rbf' | 'rationalQuadratic'

/** Options of {@link svgdProgramAlgorithm}. */
export interface SvgdProgramOptions {
  /** The number of particles (default 50). One particle is MAP. */
  readonly particles?: number
  /** The kernel (default `rbf`). */
  readonly kernel?: SvgdKernel
  /** The squared length scale h of the RBF kernel exp(-|x - y|^2 / h): a number, or `median` (default) for the median heuristic. */
  readonly bandwidth?: number | 'median'
  /** The optimiser that takes the step along the direction (default Adam at `learningRate`). */
  readonly optimiser?: GradientTransformation
  /** The learning rate of the default optimiser (default 0.1). */
  readonly learningRate?: number
  /** The particles start independent and uniform on (-spread, spread) on the unconstrained scale (default 2). */
  readonly spread?: number
  /** Stop when no coordinate of any particle moves by more than this (default 1e-8). */
  readonly tol?: number
}

/** The state of {@link svgdProgramAlgorithm}. */
export interface SvgdState {
  /** The particles `[n, D]` on the unconstrained scale. */
  readonly particles: Tensor
  /** The state of the optimiser. */
  readonly optState: unknown
  /** The squared length scale of the last step's kernel (RBF: exp(-d^2 / h)). */
  readonly bandwidth: number
  /** The mean log density of the particles at the last step. */
  readonly meanLogDensity: number
  /** The largest move of a coordinate in the last step. */
  readonly change: number
  /** The steps taken. */
  readonly steps: number
}

/** The kernel of a name at the squared length scale h of the RBF form exp(-d^2 / h). */
function kernelOf(name: SvgdKernel, h: number): Kernel {
  const lengthScale = Math.sqrt(h / 2)
  return name === 'rbf' ? rbfKernel({ lengthScale }) : rationalQuadraticKernel({ lengthScale, alpha: 1 })
}

/**
 * The Stein variational gradient direction on tensors, for any stationary kernel of the library: phi_i = (1 / n) [sum_j k(x_j, x_i)
 * g_j - grad over x_i of sum_j k(x_j, x_i)], with g_j the gradient of the log density at particle j. The second term is the repulsion,
 * which for a stationary kernel (k(x_j, x_i) a function of x_j - x_i) equals the sum over j of the gradient of k(x_j, x_i) in x_j,
 * and is found by differentiating the column sums of the Gram matrix in the receiving particle. For the RBF kernel it is
 * `svgdDirection` of `omai-engine/sampling` to rounding.
 *
 * @param kernel - A stationary kernel.
 * @param particles - The particles `[n, D]`.
 * @param grads - The gradient of the log density at each particle `[n, D]`.
 * @returns The direction `[n, D]`.
 * @concept stein-variational-gradient-descent
 * @reference Q. Liu and D. Wang, Stein variational gradient descent (NeurIPS 2016), arXiv:1608.04471.
 * @example
 * ```ts
 * import { svgdTensorDirection } from 'omai-engine/probprog/variational'
 * import { rbfKernel } from 'omai-engine/kernels'
 * import { toArray } from 'omai-engine/tensor'
 * // One particle: the repulsion is zero and k(x, x) = 1, so the direction is the gradient of the log density.
 * toArray(svgdTensorDirection(rbfKernel(), [[1]], [[-1]])) // => [[-1]]
 * ```
 */
export function svgdTensorDirection(kernel: Kernel, particles: TensorLike, grads: TensorLike): Value {
  const x = primalOf(asTensor(particles))
  const g = primalOf(asTensor(grads))
  const n = x.shape[0] ?? 1
  const attraction = div(matmul(transpose(kernel.k(x, x)), g), n)
  // The sum over j of k(x_j, y_i), differentiated in y_i: the other particles are held as they are.
  const columnSums = (y: Value): Value => sum(kernel.k(x, y))
  const repulsion = valueAndGrad(columnSums)(x).grad as Value
  return sub(attraction, div(repulsion, n))
}

/** What {@link svgdProgramAlgorithm} writes. */
export interface SvgdProgramChannels {
  readonly logDensity: RealSteps
  readonly bandwidth: RealSteps
  readonly change: RealSteps
  readonly particles: TensorSteps<'float64'>
}

/**
 * The channels of {@link svgdProgramAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { svgdProgramChannels } from 'omai-engine/probprog/variational/engines'
 * Object.keys(svgdProgramChannels) // => ['logDensity', 'bandwidth', 'change', 'particles']
 * ```
 */
export const svgdProgramChannels: ChannelTable<SvgdProgramChannels> = {
  logDensity: stepChannels.real('the mean log density of the particles', 'higher'),
  bandwidth: stepChannels.real('the squared length scale of the kernel'),
  change: stepChannels.real('the largest move of a coordinate in the step', 'lower'),
  particles: stepChannels.float64('the particles, unconstrained', 'particles', 'dims'),
}

/**
 * Stein variational gradient descent on a program as an algorithm: the particles of the program's unconstrained latent space move
 * along the Stein direction each step. The run stops `converged` when no coordinate moves more than `tol`, and `diverged` when a
 * particle or its gradient is not finite.
 *
 * @param program - The program (closed over its data).
 * @param options - Particles, kernel, bandwidth, optimiser and learning rate, the spread of the start and the tolerance.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a non-positive particle count, learning rate or bandwidth, or a program with no
 *   continuous latent site.
 * @concept stein-variational-gradient-descent
 * @index algorithm Stein variational gradient descent on a program's unconstrained latent space: particles, kernel, median heuristic.
 * @example
 * ```ts
 * import { observe, sample, svgdProgramAlgorithm } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * runAlgorithm(svgdProgramAlgorithm(model, { particles: 8 }), { seed: 0, maxSteps: 5 }).steps // => 5
 * ```
 */
export function svgdProgramAlgorithm(
  program: Model,
  options: SvgdProgramOptions = {},
): Algorithm<SvgdState, keyof SvgdProgramChannels> {
  const n = options.particles ?? 50
  const kernelName = options.kernel ?? 'rbf'
  const bandwidth = options.bandwidth ?? 'median'
  const rate = options.learningRate ?? 0.1
  const spread = options.spread ?? 2
  const tol = options.tol ?? 1e-8
  if (!(Number.isInteger(n) && n >= 1))
    throw new OmaiError('value', 'svgdProgramAlgorithm: particles must be a positive integer')
  if (!(rate > 0)) throw new OmaiError('value', 'svgdProgramAlgorithm: the learning rate must be positive')
  if (typeof bandwidth === 'number' && !(bandwidth > 0))
    throw new OmaiError('value', 'svgdProgramAlgorithm: the bandwidth must be positive')
  const optimiser = options.optimiser ?? adam({ learningRate: rate })
  const target = potentialEnergy(program, undefined)
  const D = target.dim
  if (D < 1) throw new OmaiError('value', 'svgdProgramAlgorithm: the program has no continuous latent site')
  const h = (x: Tensor): number =>
    typeof bandwidth === 'number' ? bandwidth : n < 2 ? 1 : medianBandwidth(Float64Array.from(toFlat(x)), D) || 1
  /** The log density and its gradient at each particle: `[n]` and `[n, D]`. */
  const evaluate = (x: Tensor): { readonly values: Value; readonly grads: Value } => {
    const each = toFlat(arange(n)).map((i) => valueAndGrad((u: Value) => target.fn(u))(take(x, i)))
    return { values: stack(each.map((e) => e.value as Value)), grads: stack(each.map((e) => e.grad as Value)) }
  }
  return {
    name: 'svgd',
    config: { particles: n, kernel: kernelName, bandwidth, learningRate: rate, optimiser: optimiser.name, tol } as Json,
    schema: channels({
      metrics: {
        logDensity: { description: svgdProgramChannels.logDensity.description, direction: 'higher' },
        bandwidth: { description: svgdProgramChannels.bandwidth.description },
        change: { description: svgdProgramChannels.change.description, direction: 'lower', quantity: 'change' },
      },
      tensors: { particles: { role: 'state', description: svgdProgramChannels.particles.description, shape: [n, D] } },
    }),
    init: (key: Key) => {
      const particles = primalOf(uniform(key, [n, D], { low: -spread, high: spread })) as Tensor
      return {
        particles,
        optState: optimiser.init(particles),
        bandwidth: Number.NaN,
        meanLogDensity: Number.NaN,
        change: Number.POSITIVE_INFINITY,
        steps: 0,
      }
    },
    step: (s: SvgdState, _ctx: StepContext) => {
      const ell = h(s.particles)
      const { values, grads } = evaluate(s.particles)
      const direction = svgdTensorDirection(kernelOf(kernelName, ell), s.particles, grads)
      // The optimiser descends: it is given minus the direction, so it moves the particles along it.
      const { updates, state } = optimiser.update(neg(direction), s.optState, s.particles)
      const moved = applyUpdates(s.particles, updates) as Tensor
      return {
        particles: primalOf(moved) as Tensor,
        optState: state,
        bandwidth: ell,
        meanLogDensity: item(mean(values)),
        change: item(max(abs(sub(moved, s.particles)))),
        steps: s.steps + 1,
      }
    },
    done: (s) => {
      if (s.steps === 0) return undefined
      if (!Number.isFinite(s.change) || !Number.isFinite(s.meanLogDensity)) return 'diverged'
      return s.change < tol ? 'converged' : undefined
    },
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the largest move of a particle fell below the tolerance', s.change, tol)
        : 'a particle or its log density is not finite',
    observe: (s): ObservationOf<SvgdProgramChannels> => ({
      metrics: s.steps === 0 ? {} : { logDensity: s.meanLogDensity, bandwidth: s.bandwidth, change: s.change },
      tensors: { particles: { role: 'state' as const, value: s.particles, shape: [n, D] } },
    }),
  }
}

/**
 * The posterior of an SVGD state: the particles mapped back to the supports of the program's sites, as `n` equally weighted draws
 * (form `samples`, engine `svgd`). It has no density, so no evidence and no bound.
 *
 * @param program - The program the state belongs to.
 * @param state - A state of {@link svgdProgramAlgorithm}.
 * @param status - How the run ended (default `completed`).
 * @returns The posterior.
 * @concept stein-variational-gradient-descent
 * @example
 * ```ts
 * import { sample, svgdPosterior, svgdProgramAlgorithm } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const program = () => { sample('m', normal(0, 1)) }
 * const r = runAlgorithm(svgdProgramAlgorithm(program, { particles: 4 }), { seed: 1, maxSteps: 3 })
 * svgdPosterior(program, r.state).draws?.['m']?.shape // => [4]
 * ```
 */
export function svgdPosterior(
  program: Model,
  state: SvgdState,
  status: 'completed' | 'converged' | 'stopped' = 'completed',
): Posterior {
  const target = potentialEnergy(program, undefined)
  const n = state.particles.shape[0] ?? 0
  const constrained = toFlat(arange(n)).map((i) => target.constrain(take(state.particles, i)))
  const sites = target.layout.map((l) => l.name)
  const draws = Object.fromEntries(
    sites.map((site) => [site, primalOf(stack(constrained.map((c) => c[site] as Value))) as Tensor]),
  )
  return definePosterior({
    form: 'samples',
    engine: 'svgd',
    sites,
    status,
    draws,
    diagnostics: {
      particles: n,
      bandwidth: Number.isFinite(state.bandwidth) ? state.bandwidth : null,
      steps: state.steps,
    },
  })
}
