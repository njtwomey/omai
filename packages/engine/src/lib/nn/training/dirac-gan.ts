/**
 * The Dirac GAN of Mescheder, Geiger and Nowozin (2018): the data is the single point 0, the generator outputs the
 * single point theta and the discriminator is linear, D(x) = psi x. The game has the unique equilibrium (0, 0), and
 * gradient steps of the two players show what makes GAN training converge: without a penalty the simultaneous
 * dynamics spiral away from it, alternating updates circle it, and the R1 penalty (gamma / 2) psi^2 pulls them in.
 * The losses are the library's (`discriminatorLoss`, `generatorLoss`, `r1Penalty`) and the gradients are taken by
 * `grad`, so any of its objectives can be played.
 */

import { grad, vmap } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { discriminatorLoss, type GanObjective, generatorLoss, r1Penalty } from '../../losses/index.ts'
import {
  abs,
  add,
  asTensor,
  item,
  maximum,
  mul,
  neg,
  reshape,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  type Value,
} from '../../tensor/index.ts'

/** How the two players step: both from the same point, or the discriminator first and the generator against it. */
export type DiracOrder = 'simultaneous' | 'alternating'

/** The game: the objective and the R1 weight. */
export interface DiracGame {
  /** Default 'non-saturating'. */
  readonly objective?: GanObjective
  /** The weight gamma of the R1 penalty on the real point (default 0). */
  readonly r1?: number
}

/** Options of {@link diracGan}. */
export interface DiracOptions extends DiracGame {
  /** The step size of both players. */
  readonly rate: number
  /** Default 'simultaneous'. */
  readonly order?: DiracOrder
  /** The starting point `[theta, psi]` (default `[1, 1]`). */
  readonly start?: readonly [number, number]
  /** The number of steps. */
  readonly steps: number
  /** Stop once either parameter exceeds this in size (default 1000), so a diverging run ends early. */
  readonly bound?: number
}

/** A run of the Dirac GAN: the generator's and the discriminator's parameter after each step, the start first. */
export interface DiracTrajectory {
  readonly theta: Tensor
  readonly psi: Tensor
}

/** d L_G / d theta at (theta, psi). */
function generatorGradient(theta: Value, psi: Value, game: DiracGame): Value {
  const objective = game.objective ?? 'non-saturating'
  return grad((t: Value) => generatorLoss(mul(t, psi), { objective }))(theta) as Value
}

/** d L_D / d psi at (theta, psi): the loss on the real point 0 and the generated point theta, with R1 at 0. */
function discriminatorGradient(theta: Value, psi: Value, game: DiracGame): Value {
  const objective = game.objective ?? 'non-saturating'
  const gamma = game.r1 ?? 0
  return grad((p: Value) => {
    const adv = discriminatorLoss(mul(p, 0), mul(p, theta), { objective })
    // R1 at the real point 0: (gamma / 2) |dD/dx|^2 = (gamma / 2) psi^2.
    return gamma > 0
      ? add(
          adv,
          r1Penalty((x: Value) => sum(mul(x, p), 1), [[0]], { gamma }),
        )
      : adv
  })(psi) as Value
}

/**
 * The two partial derivatives of the game at a point: the generator's loss by theta and the discriminator's loss (R1
 * included) by psi. Each player descends its own.
 *
 * @param theta - The generator's parameter.
 * @param psi - The discriminator's parameter.
 * @param game - The objective and the R1 weight.
 * @returns `[dL_G/dtheta, dL_D/dpsi]` as numbers.
 * @index function Gradients of the Dirac-GAN game at a point.
 * @example
 * ```ts
 * import { diracGradients } from 'omai-engine/nn'
 * // Non-saturating, no penalty, at (theta, psi) = (0, 0): both vanish.
 * diracGradients(0, 0, {}) // => [0, 0]
 * // At (theta, psi) = (0, 2) the discriminator's gradient is still 0 (the fake logit is 0) and the generator's is -psi / 2.
 * diracGradients(0, 2, {}) // => [-1, 0]
 * ```
 */
export function diracGradients(theta: number, psi: number, game: DiracGame = {}): [number, number] {
  const [t, p] = [tensor(theta), tensor(psi)] as [Value, Value]
  return [item(generatorGradient(t, p, game)), item(discriminatorGradient(t, p, game))]
}

/**
 * The vector field of the game on a set of points: minus each player's own gradient, the direction each parameter
 * moves in under simultaneous gradient descent (the arrows of the phase portrait).
 *
 * @param theta - The generator's parameter at each point, any shape.
 * @param psi - The discriminator's parameter at each point, the shape of `theta`.
 * @param game - The objective and the R1 weight.
 * @returns The velocity of theta and of psi at each point.
 * @throws OmaiError with code `shape` when `theta` and `psi` differ in shape.
 * @index function Vector field of the Dirac-GAN game.
 * @example
 * ```ts
 * import { diracField } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * // Near the equilibrium the flow rotates: theta moves with psi / 2 and psi against theta / 2.
 * const f = diracField([0, 0], [1, 0], {})
 * toArray(f.theta) // => [0.5, 0]
 * ```
 */
export function diracField(theta: TensorLike, psi: TensorLike, game: DiracGame = {}): { theta: Value; psi: Value } {
  const t = asTensor(theta as never) as Tensor
  const p = asTensor(psi as never) as Tensor
  if (t.shape.length !== p.shape.length || t.shape.some((d, i) => d !== p.shape[i]))
    throw new OmaiError('shape', `diracField: theta [${t.shape.join(', ')}] and psi [${p.shape.join(', ')}] differ`)
  const flat = (x: Tensor): Value => reshape(x, [-1])
  const [ft, fp] = [flat(t), flat(p)]
  const dTheta = vmap((a: Value, b: Value) => neg(generatorGradient(a, b, game)))(ft, fp)
  const dPsi = vmap((a: Value, b: Value) => neg(discriminatorGradient(a, b, game)))(ft, fp)
  return { theta: reshape(dTheta, t.shape), psi: reshape(dPsi, t.shape) }
}

/**
 * Play the Dirac GAN: both players take gradient steps of size `rate` on their own loss from `start`, at once or the
 * discriminator first (the generator then steps against the updated discriminator).
 *
 * @param options - The game (objective, R1 weight), step size, order, start and number of steps.
 * @returns The two parameters after each step, the start first, `steps + 1` of each unless the run left the `bound`.
 * @throws OmaiError with code `value` when `rate` is not positive or `steps` is not a non-negative integer.
 * @concept generative-adversarial-networks
 * @index function The Dirac GAN, a two-parameter test game; trajectories under R1 and update order.
 * @example
 * ```ts
 * import { diracGan } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(diracGan({ rate: 0.1, steps: 0 }).theta) // => [1]
 * toArray(diracGan({ rate: 0.1, steps: 2, start: [0, 0] }).psi) // => [0, 0, 0]
 * ```
 */
export function diracGan(options: DiracOptions): DiracTrajectory {
  if (!(options.rate > 0)) throw new OmaiError('value', `diracGan: rate must be positive, got ${options.rate}`)
  if (!Number.isInteger(options.steps) || options.steps < 0)
    throw new OmaiError('value', `diracGan: steps must be a non-negative integer, got ${options.steps}`)
  const [start0, start1] = options.start ?? [1, 1]
  const bound = options.bound ?? 1000
  const alternating = options.order === 'alternating'
  let theta = tensor(start0) as Value
  let psi = tensor(start1) as Value
  const thetas: Value[] = [theta]
  const psis: Value[] = [psi]
  for (let i = 0; i < options.steps; i++) {
    const gPsi = discriminatorGradient(theta, psi, options)
    const nextPsi = sub(psi, mul(gPsi, options.rate))
    // Alternating: the generator steps against the discriminator's new parameter.
    const gTheta = generatorGradient(theta, alternating ? nextPsi : psi, options)
    theta = sub(theta, mul(gTheta, options.rate))
    psi = nextPsi
    thetas.push(theta)
    psis.push(psi)
    if (item(maximum(abs(theta), abs(psi))) > bound) break
  }
  return { theta: stack(thetas) as Tensor, psi: stack(psis) as Tensor }
}
