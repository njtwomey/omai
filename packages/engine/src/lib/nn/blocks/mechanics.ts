/**
 * Blocks that conserve what they learn: the Hamiltonian neural network (Greydanus et al. 2019), a network for the
 * energy `H(q, p)` whose symplectic gradient `(dq/dt, dp/dt) = (dH/dp, -dH/dq)` is the vector field, so the learned
 * energy is conserved along the flow by construction; and the Lagrangian neural network (Cranmer et al. 2020), a
 * network for `L(q, qdot)` whose Euler-Lagrange equation gives the acceleration, `qddot = (d2L/dqdot2)^-1
 * (dL/dq - d2L/dqdot dq qdot)`. Both need derivatives of the network with respect to its inputs inside the loss, so
 * training them is second- and third-order differentiation of the primitives.
 */

import { grad } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { lagrangianAccelerations, lagrangianEnergies } from '../../dynamics/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import {
  add,
  asTensor,
  concat,
  eye,
  matmul,
  mul,
  neg,
  reshape,
  sliceAxis,
  softplus,
  sub,
  sum,
  swapaxes,
  type TensorLike,
  tril,
  type Value,
} from '../../tensor/index.ts'
import { Softplus } from '../module/activations.ts'
import { Composite, mlp } from '../module/containers.ts'
import { type ApplyContext, initKey, type Module, type Params } from '../module/module.ts'
import type { OdeSolver } from './continuous.ts'

/** Options of {@link HamiltonianNet}. */
export interface HamiltonianOptions {
  /** The energy network `[2 n] -> [1]` (default: a perceptron with softplus activations over `hidden` widths). */
  readonly energy?: Module
  /** Hidden widths of the default energy network (default `[64, 64]`). */
  readonly hidden?: readonly number[]
  readonly key?: Key
}

/**
 * A Hamiltonian neural network on the state `(q, p)` of `n` degrees of freedom (`q` the first `n` entries). The module
 * computes the time derivative `(dH/dp, -dH/dq)` of a state `[B, 2 n]`; {@link HamiltonianNet.energy} is the learned
 * energy and {@link HamiltonianNet.flow} integrates it with any ODE solver. Because the field is the symplectic
 * gradient, `dH/dt = 0` along the exact flow, so energy drifts only by the integrator's error.
 *
 * @reference Greydanus, Dzamba and Yosinski (2019), Hamiltonian neural networks.
 * @example
 * ```ts
 * import { HamiltonianNet } from 'omai-engine/nn/blocks'
 * import { key } from 'omai-engine/random'
 * new HamiltonianNet(1, { hidden: [16], key: key(0) }).forward([[0.5, 0]]).shape // => [1, 2]
 * ```
 */
export class HamiltonianNet extends Composite {
  readonly kind = 'HamiltonianNet'
  readonly freedom: number

  /**
   * @param freedom - The number `n` of position coordinates (the state has `2 n` entries).
   * @param options - The energy network or its widths, and the key.
   */
  constructor(freedom: number, options: HamiltonianOptions = {}) {
    const key = initKey('HamiltonianNet', options.key)
    super({
      energy:
        options.energy ??
        mlp([2 * freedom, ...(options.hidden ?? [64, 64]), 1], {
          activation: () => new Softplus(),
          key: foldIn(key, 0),
        }),
    })
    this.freedom = freedom
  }

  /** The learned energy of each state row `[B]`. */
  energy(params: Params, state: TensorLike, ctx: ApplyContext = {}): Value {
    return reshape(this.part('energy').apply((params['energy'] ?? {}) as Params, asTensor(state), ctx), [-1])
  }

  /** The gradient of the energy with respect to the state `[B, 2 n]`: `(dH/dq, dH/dp)`. */
  energyGradient(params: Params, state: TensorLike, ctx: ApplyContext = {}): Value {
    return grad((s: Value) => sum(this.energy(params, s, ctx)))(asTensor(state)) as Value
  }

  apply(params: Params, state: Value, ctx: ApplyContext = {}): Value {
    const n = this.freedom
    const g = this.energyGradient(params, state, ctx)
    return concat([sliceAxis(g, -1, n, 2 * n), neg(sliceAxis(g, -1, 0, n))], -1)
  }

  /**
   * Integrate the learned dynamics from `state` and return the states at `times`.
   *
   * @param params - The parameters.
   * @param state - The initial state `[B, 2 n]`.
   * @param times - Increasing times starting at the initial one.
   * @param solver - An ODE solver.
   * @returns One state per time.
   */
  flow(params: Params, state: TensorLike, times: readonly number[], solver: OdeSolver): Value[] {
    return solver((_t, y) => this.apply(params, y), asTensor(state), times)
  }

  outputShape(s: readonly number[]): number[] {
    return [...s]
  }
}

/** Options of {@link MechanicalLagrangian}. */
export interface MechanicalLagrangianOptions {
  /** Hidden widths of the mass and potential networks (default `[64, 64]`). */
  readonly hidden?: readonly number[]
  /** Added to the diagonal of the mass matrix so it is positive definite whatever the network says (default 1e-3). */
  readonly minMass?: number
  readonly key?: Key
}

/**
 * The structured Lagrangian of a mechanical system, `L(q, qdot) = qdot^T M(q) qdot / 2 - V(q)` (Lutter, Ritter and Peters 2019,
 * DeLaN): a network of `q` gives a square matrix whose lower triangle is the factor `C` (the diagonal through a softplus), the mass
 * matrix is `M = C C^T + minMass I`, positive definite by construction, and a second network of `q` gives the potential
 * `V`. The Hessian of `L` in the velocities is `M`, so the Euler-Lagrange accelerations of {@link LagrangianNet} are always
 * defined, and `qdot^T M qdot / 2 + V` is the conserved energy. The module maps a state `[B, 2 n]` to `L` `[B, 1]`.
 *
 * @reference Lutter, Ritter and Peters (2019), Deep Lagrangian networks: using physics as model prior for deep learning.
 * @index module Lagrangian network with mechanical kinetic-minus-potential structure.
 * @example
 * ```ts
 * import { MechanicalLagrangian } from 'omai-engine/nn/blocks'
 * import { key } from 'omai-engine/random'
 * const net = new MechanicalLagrangian(2, { hidden: [8], key: key(0) })
 * net.forward([[0.1, 0.2, 1, 0]]).shape // => [1, 1]
 * net.massMatrix(net.params, [[0.1, 0.2]]).shape // => [1, 2, 2]
 * ```
 */
export class MechanicalLagrangian extends Composite {
  readonly kind = 'MechanicalLagrangian'
  readonly freedom: number
  readonly minMass: number
  constructor(freedom: number, options: MechanicalLagrangianOptions = {}) {
    const key = initKey('MechanicalLagrangian', options.key)
    const hidden = options.hidden ?? [64, 64]
    super({
      mass: mlp([freedom, ...hidden, freedom * freedom], { activation: () => new Softplus(), key: foldIn(key, 0) }),
      potential: mlp([freedom, ...hidden, 1], { activation: () => new Softplus(), key: foldIn(key, 1) }),
    })
    this.freedom = freedom
    this.minMass = options.minMass ?? 1e-3
  }

  /** The mass matrices `M(q)` of the rows of `q` `[B, n]`, `[B, n, n]`: symmetric and positive definite. */
  massMatrix(params: Params, q: TensorLike, ctx: ApplyContext = {}): Value {
    const n = this.freedom
    const raw = reshape(this.part('mass').apply((params['mass'] ?? {}) as Params, asTensor(q), ctx), [-1, n, n])
    // The factor is the lower triangle of the network's output with the diagonal made positive.
    const factor = add(mul(tril(raw), sub(1, eye(n))), mul(softplus(raw), eye(n)))
    return add(matmul(factor, swapaxes(factor, -1, -2)), mul(eye(n), this.minMass))
  }

  /** The potential energy `V(q)` of each row `[B]`. */
  potential(params: Params, q: TensorLike, ctx: ApplyContext = {}): Value {
    return reshape(this.part('potential').apply((params['potential'] ?? {}) as Params, asTensor(q), ctx), [-1])
  }

  apply(params: Params, state: Value, ctx: ApplyContext = {}): Value {
    const n = this.freedom
    const q = sliceAxis(state, -1, 0, n)
    const v = sliceAxis(state, -1, n, 2 * n)
    const mv = reshape(matmul(this.massMatrix(params, q, ctx), reshape(v, [-1, n, 1])), [-1, n])
    return reshape(sub(mul(sum(mul(v, mv), -1), 0.5), this.potential(params, q, ctx)), [-1, 1])
  }

  outputShape(s: readonly number[]): number[] {
    return [...s.slice(0, -1), 1]
  }
}

/** Options of {@link LagrangianNet}. */
export interface LagrangianOptions {
  /** The Lagrangian network `[2 n] -> [1]` on `(q, qdot)` (default: a perceptron with softplus activations). */
  readonly lagrangian?: Module
  /** Use the structured Lagrangian of a mechanical system, `qdot^T M(q) qdot / 2 - V(q)`, instead (see {@link MechanicalLagrangian}); with the options it takes. */
  readonly mechanical?: boolean | Omit<MechanicalLagrangianOptions, 'key'>
  /** Hidden widths of the default network (default `[64, 64]`). */
  readonly hidden?: readonly number[]
  readonly key?: Key
}

/**
 * A Lagrangian neural network on `(q, qdot)` of `n` degrees of freedom: the network gives `L(q, qdot)` and the module
 * computes the time derivative `(qdot, qddot)` of a state `[B, 2 n]` from the Euler-Lagrange equation, solving with
 * the Hessian of `L` in the velocities. A network that makes this Hessian singular has no acceleration; with a
 * kinetic term positive definite in `qdot` (as for mechanical systems) it is well defined.
 *
 * @reference Cranmer, Greydanus, Hoyer, Battaglia, Spergel and Ho (2020), Lagrangian neural networks.
 * @example
 * ```ts
 * import { LagrangianNet } from 'omai-engine/nn/blocks'
 * import { Lambda } from 'omai-engine/nn'
 * import { mul, sliceAxis, square, sub, toArray } from 'omai-engine/tensor'
 * // L = (qdot^2 - q^2) / 2: a unit harmonic oscillator, qddot = -q.
 * const L = new Lambda((x) => mul(sub(square(sliceAxis(x, -1, 1, 2)), square(sliceAxis(x, -1, 0, 1))), 0.5))
 * toArray(new LagrangianNet(1, { lagrangian: L }).accelerations({}, [[1, 0]])) // => [[-1]]
 * ```
 */
export class LagrangianNet extends Composite {
  readonly kind = 'LagrangianNet'
  readonly freedom: number

  /**
   * @param freedom - The number `n` of position coordinates (the state has `2 n` entries).
   * @param options - The Lagrangian network or its widths, and the key.
   */
  constructor(freedom: number, options: LagrangianOptions = {}) {
    const key = initKey('LagrangianNet', options.key)
    const structured = options.mechanical === undefined || options.mechanical === false ? undefined : options.mechanical
    super({
      lagrangian:
        options.lagrangian ??
        (structured === undefined
          ? mlp([2 * freedom, ...(options.hidden ?? [64, 64]), 1], {
              activation: () => new Softplus(),
              key: foldIn(key, 0),
            })
          : new MechanicalLagrangian(freedom, {
              ...(structured === true ? {} : structured),
              ...(options.hidden === undefined || (structured !== true && structured.hidden !== undefined)
                ? {}
                : { hidden: options.hidden }),
              key: foldIn(key, 0),
            })),
    })
    this.freedom = freedom
  }

  /** The Lagrangian of each state row `[B]`. */
  lagrangian(params: Params, state: TensorLike, ctx: ApplyContext = {}): Value {
    return reshape(this.part('lagrangian').apply((params['lagrangian'] ?? {}) as Params, asTensor(state), ctx), [-1])
  }

  /**
   * The accelerations `qddot` of each state row `[B, n]`, by the Euler-Lagrange equation, for the whole batch at once
   * ({@link lagrangianAccelerations}: a number of passes through the network that depends on `n`, not on `B`). The rows
   * are taken to be independent (the Lagrangian network of a row does not read the other rows), as for a perceptron.
   */
  accelerations(params: Params, state: TensorLike, ctx: ApplyContext = {}): Value {
    const n = this.freedom
    const s = asTensor(state)
    if (s.shape.length !== 2 || s.shape[1] !== 2 * n)
      throw new OmaiError('shape', `LagrangianNet: the state needs shape [B, ${2 * n}]`)
    return lagrangianAccelerations((x) => this.lagrangian(params, x, ctx), s)
  }

  /** The energy `qdot . dL/dqdot - L` of each state row `[B]`: what the learned flow should conserve. */
  energies(params: Params, state: TensorLike, ctx: ApplyContext = {}): Value {
    return lagrangianEnergies((x) => this.lagrangian(params, x, ctx), state)
  }

  apply(params: Params, state: Value, ctx: ApplyContext = {}): Value {
    const n = this.freedom
    return concat([sliceAxis(state, -1, n, 2 * n), this.accelerations(params, state, ctx)], -1)
  }

  /**
   * Integrate the learned dynamics from `state` and return the states at `times`.
   *
   * @param params - The parameters.
   * @param state - The initial state `[B, 2 n]`.
   * @param times - Increasing times starting at the initial one.
   * @param solver - An ODE solver.
   * @returns One state per time.
   */
  flow(params: Params, state: TensorLike, times: readonly number[], solver: OdeSolver): Value[] {
    return solver((_t, y) => this.apply(params, y), asTensor(state), times)
  }

  outputShape(s: readonly number[]): number[] {
    return [...s]
  }
}
