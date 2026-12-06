/**
 * Riemannian optimisers as gradient transformations: SGD and Adam for parameters that live on a manifold (the Poincare
 * ball, the Lorentz hyperboloid or the unit sphere), where each leaf of the parameter tree is a table of points along its
 * last axis. A step rescales the Euclidean gradient by the inverse metric (on the ball (1 - c|x|^2)^2 / 4, as in Nickel and
 * Kiela 2017), moves along the manifold by a retraction (the exponential map, or a cheap projection of the Euclidean
 * step back onto it) and, for Adam (Becigneul and Ganea 2019), carries the first moment to the new point by parallel
 * transport and keeps one second moment per point. They take the parameters in `update` as `fit` and `applyGradients` pass
 * them. The geometry they share is exported as `riemannianManifold`.
 */

import { OmaiError } from '../base/index.ts'
import { expMap, projectToBall } from '../numerics/geometry/hyperbolic.ts'
import {
  add,
  concat,
  cos,
  cosh,
  div,
  maximum,
  mul,
  norm,
  sin,
  sinh,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  treeFlatten,
  treeUnflatten,
  treeZeros,
  type Value,
} from '../tensor/index.ts'
import type { GradientTransformation, LearningRate, ParamTree } from './transform.ts'

/** The manifolds a parameter can live on. */
export type ManifoldName = 'poincare' | 'lorentz' | 'sphere'

/** How a step leaves the tangent space: along the geodesic (`'exp'`) or by moving in the ambient space and projecting back. */
export type Retraction = 'project' | 'exp'

/** Options of the manifold geometry. */
export interface ManifoldOptions {
  /** `'poincare'`, `'lorentz'` or `'sphere'`. */
  readonly manifold: ManifoldName
  /** The curvature is -c on the ball and the hyperboloid (default 1); the sphere is the unit sphere. */
  readonly curvature?: number
  /** The retraction of a step (default `'project'`). */
  readonly retraction?: Retraction
  /** How far inside the boundary of the ball a projected point is put (default 1e-5). */
  readonly eps?: number
}

/** The geometry a Riemannian optimiser needs, on points along the last axis of a tensor. */
export interface RiemannianManifold {
  /** The Riemannian gradient at x of a function with Euclidean gradient g: the inverse metric applied, then the tangent projection. */
  readonly gradient: (x: Value, g: Value) => Value
  /** The point reached from x by the tangent step v, by the chosen retraction. */
  readonly retract: (x: Value, v: Value) => Value
  /** Carry the tangent vector v at x to the tangent space at y: parallel transport on the ball, projection elsewhere. */
  readonly transport: (x: Value, y: Value, v: Value) => Value
  /** The squared length of the tangent vector v at x in the Riemannian metric, one per point (the last axis is kept at 1). */
  readonly squaredNorm: (x: Value, v: Value) => Value
  /** Move a point that has drifted back onto the manifold. */
  readonly project: (x: Value) => Value
}

const TINY = 1e-15
const inner = (u: Value, v: Value): Value => sum(mul(u, v), -1, true)
const lengthOf = (u: Value): Value => maximum(norm(u, 2, -1, true), TINY)

/** u with its first coordinate negated: the Minkowski metric applied, J u for J = diag(-1, 1, ..., 1). */
const flip = (u: Value): Value => {
  const last = (u.shape[u.shape.length - 1] as number) ?? 0
  return concat([mul(sliceAxis(u, -1, 0, 1), -1), sliceAxis(u, -1, 1, last)], -1)
}
const minkowski = (u: Value, v: Value): Value => inner(flip(u), v)

function curvatureOf(options: ManifoldOptions): number {
  const c = options.curvature ?? 1
  if (!(c > 0 && Number.isFinite(c)))
    throw new OmaiError('value', 'riemannian: the curvature must be positive and finite')
  return c
}

/** The gyration gyr[u, v] w of the Poincare ball (Ungar), the rotation that Mobius addition leaves behind, for any vector w. */
function gyration(u: Value, v: Value, w: Value, c: number): Value {
  const uw = inner(u, w)
  const vw = inner(v, w)
  const uv = inner(u, v)
  const uu = inner(u, u)
  const vv = inner(v, v)
  const a = add(add(mul(mul(uw, vv), -c * c), mul(vw, c)), mul(mul(uv, vw), 2 * c * c))
  const b = sub(mul(mul(vw, uu), -c * c), mul(uw, c))
  const d = add(add(1, mul(uv, 2 * c)), mul(mul(uu, vv), c * c))
  return add(w, div(mul(add(mul(a, u), mul(b, v)), 2), d))
}

/**
 * The geometry of a manifold for a Riemannian optimiser: Riemannian gradient, retraction, vector transport, squared norm
 * and projection, on points along the last axis of a tensor (any leading axes are a table of points). On the Poincare ball
 * the gradient is scaled by (1 - c|x|^2)^2 / 4 and the transport is the parallel transport along the geodesic; on the
 * hyperboloid <x, x>_L = -1 / c the gradient goes through the Minkowski metric and the tangent projection and the retractions
 * are cosh and sinh of the step or the spatial step with the time coordinate recomputed; on the unit sphere the gradient is
 * its tangential part and the retractions are the great circle or the normalised step.
 *
 * @param options - The manifold, the curvature, the retraction and the boundary margin.
 * @returns The geometry.
 * @concept riemannian-optimisation
 * @index function Geometry of the Poincare ball, hyperboloid or sphere for Riemannian optimisers.
 * @example
 * ```ts
 * import { riemannianManifold } from 'omai-engine/optim'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * // On the sphere the gradient loses its radial part.
 * const sphere = riemannianManifold({ manifold: 'sphere' })
 * toArray(sphere.gradient(tensor([1, 0]), tensor([3, 4]))) // => [0, 4]
 * ```
 */
export function riemannianManifold(options: ManifoldOptions): RiemannianManifold {
  const c = options.manifold === 'sphere' ? 1 : curvatureOf(options)
  const retraction = options.retraction ?? 'project'
  const eps = options.eps ?? 1e-5
  if (options.manifold === 'poincare') {
    const lambda = (x: Value): Value => div(2, sub(1, mul(inner(x, x), c)))
    const project = (x: Value): Value => projectToBall(x, { curvature: c, eps })
    return {
      gradient: (x, g) => div(g, square(lambda(x))),
      retract: (x, v) => project(retraction === 'exp' ? expMap(x, v, { curvature: c }) : add(x, v)),
      transport: (x, y, v) => {
        const carried = gyration(y, mul(x, -1), v, c)
        return mul(div(lambda(x), lambda(y)), carried)
      },
      squaredNorm: (x, v) => mul(square(lambda(x)), inner(v, v)),
      project,
    }
  }
  if (options.manifold === 'lorentz') {
    const tangent = (x: Value, u: Value): Value => add(u, mul(mul(minkowski(x, u), c), x))
    const project = (x: Value): Value => {
      const last = (x.shape[x.shape.length - 1] as number) ?? 0
      const space = sliceAxis(x, -1, 1, last)
      return concat([sqrt(add(1 / c, inner(space, space))), space], -1)
    }
    return {
      gradient: (x, g) => tangent(x, flip(g)),
      retract: (x, v) => {
        if (retraction === 'project') return project(add(x, v))
        const length = sqrt(maximum(minkowski(v, v), TINY))
        const alpha = mul(length, Math.sqrt(c))
        return add(mul(cosh(alpha), x), mul(div(sinh(alpha), mul(length, Math.sqrt(c))), v))
      },
      transport: (_x, y, v) => tangent(y, v),
      squaredNorm: (_x, v) => minkowski(v, v),
      project,
    }
  }
  const project = (x: Value): Value => div(x, lengthOf(x))
  const tangent = (x: Value, u: Value): Value => sub(u, mul(inner(x, u), x))
  return {
    gradient: (x, g) => tangent(x, g),
    retract: (x, v) => {
      if (retraction === 'project') return project(add(x, v))
      const length = lengthOf(v)
      return add(mul(cos(length), x), mul(div(sin(length), length), v))
    },
    transport: (_x, y, v) => tangent(y, v),
    squaredNorm: (_x, v) => inner(v, v),
    project,
  }
}

/** Options of {@link riemannianSgd} and {@link riemannianAdam}. */
export interface RiemannianOptions extends ManifoldOptions {
  readonly learningRate: LearningRate
}

/** State of {@link riemannianSgd}. */
export interface RiemannianSgdState {
  readonly count: number
}

const rateAt = (lr: LearningRate, step: number): number => (typeof lr === 'number' ? lr : lr(step))

function paramsOf(who: string, params: ParamTree | undefined): Value[] {
  if (params === undefined)
    throw new OmaiError('value', `${who}: a Riemannian step needs the parameters (pass them to update)`)
  return treeFlatten(params).leaves
}

/**
 * Riemannian stochastic gradient descent (Bonnabel 2013; Nickel and Kiela 2017 on the Poincare ball): each leaf of the
 * parameters is a table of points on the manifold; the Euclidean gradient is turned into the Riemannian one (on the ball
 * scaled by (1 - |x|^2)^2 / 4), a step of -learningRate times it is taken in the tangent space and the point is retracted
 * onto the manifold, by the exponential map (`retraction: 'exp'`) or by moving in the ambient space and projecting back
 * (`'project'`, the default, as the Poincare embeddings of Nickel and Kiela). The updates are the displacements, so
 * `applyUpdates` lands on the retracted points.
 *
 * @param options - The learning rate (a number or a schedule), the manifold, the curvature and the retraction.
 * @returns The optimiser; its `update` needs the parameters as its third argument.
 * @throws OmaiError with code `value` for a non-positive curvature, or when `update` is called without the parameters.
 * @concept riemannian-optimisation
 * @index function Riemannian SGD on the Poincare ball, the hyperboloid or the sphere.
 * @example
 * ```ts
 * import { applyUpdates, riemannianSgd } from 'omai-engine/optim'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * // One step on the ball: the gradient is scaled by (1 - 0.5^2)^2 / 4 = 0.140625 at |x| = 0.5.
 * const opt = riemannianSgd({ learningRate: 1, manifold: 'poincare' })
 * const x = tensor([[0.5, 0]])
 * const { updates } = opt.update(tensor([[1, 0]]), opt.init(x), x)
 * toArray(applyUpdates(x, updates) as never) // => [[0.359375, 0]]
 * ```
 */
export function riemannianSgd(options: RiemannianOptions): GradientTransformation<RiemannianSgdState> {
  const geometry = riemannianManifold(options)
  return {
    name: `riemannianSgd(${options.manifold})`,
    init: () => ({ count: 0 }),
    update: (grads, state, params) => {
      const points = paramsOf('riemannianSgd', params)
      const { leaves, def } = treeFlatten(grads)
      const lr = rateAt(options.learningRate, state.count)
      const updates = leaves.map((g, i) => {
        const x = points[i] as Value
        const moved = geometry.retract(x, mul(geometry.gradient(x, g), -lr))
        return sub(moved, x)
      })
      return { updates: treeUnflatten(def, updates), state: { count: state.count + 1 } }
    },
  }
}

/** Options of {@link riemannianAdam}. */
export interface RiemannianAdamOptions extends RiemannianOptions {
  readonly b1?: number
  readonly b2?: number
  readonly epsilon?: number
}

/** State of {@link riemannianAdam}: the step count, the first moment (a tangent vector at the current point) and the second (one scalar per point). */
export interface RiemannianAdamState {
  readonly count: number
  readonly mu: ParamTree
  readonly nu: ParamTree
}

/**
 * Riemannian Adam (Becigneul and Ganea 2019): Adam on a manifold. The first moment is a tangent vector, carried to each
 * new point by the vector transport of the manifold, and the second moment is one number per point, the running mean of the
 * squared Riemannian norm of the gradient, so every point of an embedding table gets its own step size and the step keeps
 * its direction in the tangent space. Bias corrections as in Adam; the step is retracted as in {@link riemannianSgd}.
 *
 * @param options - Learning rate, manifold, curvature, retraction, b1 (default 0.9), b2 (default 0.999) and epsilon (default 1e-8).
 * @returns The optimiser; its `update` needs the parameters as its third argument.
 * @throws OmaiError with code `value` for a non-positive curvature, or when `update` is called without the parameters.
 * @concept riemannian-optimisation
 * @index function Riemannian Adam on the Poincare ball, the hyperboloid or the sphere.
 * @example
 * ```ts
 * import { riemannianAdam } from 'omai-engine/optim'
 * riemannianAdam({ learningRate: 0.01, manifold: 'sphere' }).name // => 'riemannianAdam(sphere)'
 * ```
 */
export function riemannianAdam(options: RiemannianAdamOptions): GradientTransformation<RiemannianAdamState> {
  const geometry = riemannianManifold(options)
  const b1 = options.b1 ?? 0.9
  const b2 = options.b2 ?? 0.999
  const epsilon = options.epsilon ?? 1e-8
  return {
    name: `riemannianAdam(${options.manifold})`,
    init: (params) => {
      const { leaves, def } = treeFlatten(params)
      return {
        count: 0,
        mu: treeZeros(params),
        nu: treeUnflatten(
          def,
          leaves.map((x) => treeZeros(sliceAxis(x, -1, 0, 1)) as Value),
        ),
      }
    },
    update: (grads, state, params) => {
      const points = paramsOf('riemannianAdam', params)
      const { leaves, def } = treeFlatten(grads)
      const first = treeFlatten(state.mu).leaves
      const second = treeFlatten(state.nu).leaves
      const count = state.count + 1
      const lr = rateAt(options.learningRate, state.count)
      const c1 = 1 - b1 ** count
      const c2 = 1 - b2 ** count
      const moved = leaves.map((g, i) => {
        const x = points[i] as Value
        const slope = geometry.gradient(x, g)
        const mu = add(mul(first[i] as Value, b1), mul(slope, 1 - b1))
        const nu = add(mul(second[i] as Value, b2), mul(geometry.squaredNorm(x, slope), 1 - b2))
        const step = mul(div(div(mu, c1), add(sqrt(div(nu, c2)), epsilon)), -lr)
        const next = geometry.retract(x, step)
        return { update: sub(next, x), mu: geometry.transport(x, next, mu), nu }
      })
      return {
        updates: treeUnflatten(
          def,
          moved.map((m) => m.update),
        ),
        state: {
          count,
          mu: treeUnflatten(
            def,
            moved.map((m) => m.mu),
          ),
          nu: treeUnflatten(
            def,
            moved.map((m) => m.nu),
          ),
        },
      }
    },
  }
}
