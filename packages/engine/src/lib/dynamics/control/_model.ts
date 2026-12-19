// Discrete-time control models and their derivatives along trajectories (the machinery behind iLQR and MPC).
import { grad, jacfwd } from '../../autodiff/index.ts'
import { rolloutModel, trajectoryDerivatives } from '../../environments/models.ts'
import { fromStorage, mul, reshape, sliceAxis, sum, type Tensor, toFlat, type Value } from '../../tensor/index.ts'
import type { DiscreteModel } from './trajectory.ts'

/** Per-step derivatives of the dynamics and the cost along a trajectory. */
export interface StepDerivatives {
  readonly fx: number[][][]
  readonly fu: number[][][]
  readonly lx: number[][]
  readonly lu: number[][]
  readonly lxx: number[][][]
  readonly luu: number[][][]
  readonly lux: number[][][]
}

export const f64 = (xs: readonly number[], shape: number[]): Tensor =>
  fromStorage(Float64Array.from(xs), shape, 'float64')

/** The derivatives along a trajectory, one batched forward-mode pass per coordinate for all steps at once. */
export const stepDerivatives: (
  model: DiscreteModel,
  states: readonly (readonly number[])[],
  actions: readonly (readonly number[])[],
) => StepDerivatives = trajectoryDerivatives

/** The Hessian of v . f(x, u) over (x, u) at one step (the second-order dynamics term of DDP), `[(n+m)^2]`. */
export function weightedDynamicsHessian(
  model: DiscreteModel,
  x: readonly number[],
  u: readonly number[],
  v: readonly number[],
): Float64Array {
  const n = model.stateSize
  const m = model.actionSize
  const w = f64(v, [n])
  const scalar = (z: Value): Value => {
    const xs = reshape(sliceAxis(z, 0, 0, n), [1, n])
    const us = reshape(sliceAxis(z, 0, n, n + m), [1, m])
    return sum(mul(reshape(model.dynamics(xs, us), [n]), w))
  }
  const h = jacfwd(grad(scalar))(f64([...x, ...u], [n + m]))
  return Float64Array.from(toFlat(h))
}

/** Roll out from a state under actions: the states visited (start first) and the total cost. */
export const rollout: (
  model: DiscreteModel,
  state: readonly number[],
  actions: readonly (readonly number[])[],
) => { readonly states: number[][]; readonly cost: number } = rolloutModel
