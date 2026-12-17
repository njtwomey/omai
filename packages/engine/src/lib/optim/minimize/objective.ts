/**
 * The shared vocabulary of the minimisers: objectives and residual functions of any parameter tree, their views as
 * functions of one flat vector with derivatives by autodiff, box bounds and their normalisation, the method type that
 * `minimize` dispatches on, and the scipy-style `MinimizeResult`.
 */

import {
  hessian as hessianOf,
  hvp as hessianVector,
  jacobian as jacobianOf,
  valueAndGrad,
} from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { idamax } from '../../numerics/linalg/index.ts'
import {
  asTensor,
  fromStorage,
  isValue,
  item,
  primalOf,
  reshape,
  sizeOf,
  split,
  type TensorLike,
  toFlat,
  treeFlatten,
  treeUnflatten,
  type Value,
} from '../../tensor/index.ts'
import type { CandidateTally, RunOptions, RunStatus } from '../../trace/index.ts'
import { flatOf } from '../_vector.ts'
import type { ParamTree } from '../transform.ts'

/**
 * An objective: a scalar function of a parameter tree (a vector, a matrix or nested records of tensors). Declared
 * bivariantly, so a function of a narrower parameter type (`(x: Value) => Value`) is accepted.
 */
export type Objective = { bivariant(params: ParamTree): Value }['bivariant']

/** Options every vector method accepts: an iteration cap, the gradient tolerance and the run options. */
export interface VectorMethodOptions extends Partial<Omit<RunOptions, 'maxSteps' | 'start'>> {
  /** The iteration cap (scipy's maxiter); the default depends on the method. */
  readonly maxIterations?: number
  /** Stop once the infinity norm of the gradient (or projected gradient) falls to this (scipy's gtol). */
  readonly gradTol?: number
  /**
   * A relative gradient tolerance, off by default: with it a method of the gradient, Newton and quasi-Newton families
   * stops at `min(gradTol, gradTolRel * |g0|)`, where `g0` is the infinity norm of the gradient at the start, so an
   * objective whose gradients are everywhere below the absolute `gradTol` (data in very small units) is still
   * minimised, and the absolute test is never loosened. The gradient at the start is evaluated once more, when the
   * algorithm is built (it is not counted in `ngev`).
   */
  readonly gradTolRel?: number
}

/** A minimisation method as a function value: `minimize(f, x0, { method: bfgs })` calls `bfgs(f, x0, options)`. */
export type MinimizeMethod<O> = (f: Objective, x0: Parameters, options?: O) => MinimizeResult

/**
 * An objective of any parameter tree seen as a function of one flat float64 vector, the form the vector methods
 * (line searches, quasi-Newton, Newton, trust regions, derivative-free and global methods) work in. Gradients,
 * Hessian-vector products and Hessians come from automatic differentiation of the original objective.
 */
export interface FlatObjective {
  /** The number of parameters. */
  readonly n: number
  /** The starting point, flattened. */
  readonly x0: Float64Array
  /** Rebuild a parameter tree (concrete tensors) from a flat vector. */
  readonly unravel: (x: ArrayLike<number>) => ParamTree
  /** The objective of a flat value (differentiable: usable inside transformations). */
  readonly ofValue: (x: Value) => Value
  /** f(x). */
  value(x: ArrayLike<number>): number
  /** f(x) and its gradient. */
  valueAndGrad(x: ArrayLike<number>): { readonly value: number; readonly grad: Float64Array }
  /** H(x) v, by forward-over-reverse differentiation. */
  hvp(x: ArrayLike<number>, v: ArrayLike<number>): Float64Array
  /** The Hessian, n x n row-major. */
  hessian(x: ArrayLike<number>): Float64Array
}

/** Parameters as given by a caller: a parameter tree, or anything tensor-like (numbers, nested arrays, typed arrays). */
export type Parameters = ParamTree | TensorLike

const isNumeric = (x: unknown): boolean =>
  typeof x === 'number' || ArrayBuffer.isView(x) || (Array.isArray(x) && x.length > 0 && x.every(isNumeric))

/** Convert numeric leaves (numbers, typed arrays, nested number arrays) of a parameter tree to tensors. */
function asTree(x0: unknown): ParamTree {
  if (isValue(x0)) return x0
  if (isNumeric(x0)) return asTensor(x0 as TensorLike)
  if (Array.isArray(x0)) return x0.map(asTree)
  if (typeof x0 === 'object' && x0 !== null) {
    const out: Record<string, ParamTree> = {}
    for (const [k, v] of Object.entries(x0)) out[k] = asTree(v)
    return out
  }
  throw new OmaiError('value', `parameters must be numbers, arrays or tensors, got ${typeof x0}`)
}

const vectorOf = (x: ArrayLike<number>): Value => fromStorage(Float64Array.from(x), [x.length], 'float64')

/**
 * View an objective of a parameter tree as a function of one flat vector, with derivatives by autodiff.
 *
 * @param f - The objective, a scalar function of a tree.
 * @param x0 - The starting parameters (a tree, or anything tensor-like such as `[1, 2]`).
 * @returns The flat objective.
 * @throws OmaiError with code `shape` when `f` does not return a single value.
 * @concept optimisation
 * @example
 * ```ts
 * import { flatObjective } from 'omai-engine/optim'
 * import { add, mul, square, sum, type Value } from 'omai-engine/tensor'
 * const obj = flatObjective((p) => {
 *   const { a, b } = p as { a: Value; b: Value }
 *   return add(sum(square(a)), mul(b, 3))
 * }, { a: [1, 2], b: 0 })
 * obj.n // => 3
 * Array.from(obj.valueAndGrad([1, 2, 1]).grad) // => [2, 4, 3]
 * ```
 */
export function flatObjective(f: Objective, x0: Parameters): FlatObjective {
  const { n, start, toTree } = flattener(x0)
  const ofValue = (v: Value): Value => {
    const out = f(toTree(v))
    if (sizeOf(out.shape) !== 1)
      throw new OmaiError('shape', `objective must return a single value, got shape [${out.shape.join(', ')}]`)
    return reshape(out, [])
  }
  const vg = valueAndGrad(ofValue)
  return {
    n,
    x0: start,
    unravel: (x) => toTree(vectorOf(x)),
    ofValue,
    value: (x) => item(primalOf(ofValue(vectorOf(x)))),
    valueAndGrad: (x) => {
      const r = vg(vectorOf(x))
      return { value: item(r.value), grad: flatOf(r.grad) }
    },
    hvp: (x, v) => flatOf(hessianVector(ofValue, vectorOf(x), vectorOf(v))),
    hessian: (x) => flatOf(hessianOf(ofValue)(vectorOf(x))),
  }
}

/** The flattening of a parameter tree: its size, flat start and the differentiable inverse. */
function flattener(x0: Parameters): { n: number; start: Float64Array; toTree: (v: Value) => ParamTree } {
  const raw = treeFlatten(asTree(x0))
  const leaves = raw.leaves.map((l) => asTensor(l))
  const shapes = leaves.map((l) => l.shape)
  const sizes = shapes.map((s) => sizeOf(s))
  // Each leaf's offset is the sum of the sizes before it: one running total.
  const offsets: number[] = []
  let n = 0
  for (const size of sizes) {
    offsets.push(n)
    n += size
  }
  const single = leaves.length === 1 && raw.def.kind === 'leaf'
  const start = new Float64Array(n)
  for (const [i, leaf] of leaves.entries()) start.set(toFlat(primalOf(leaf)), offsets[i] ?? 0)
  const toTree = (v: Value): ParamTree => {
    if (single) return reshape(v, shapes[0] ?? [])
    // One split into the leaves: the gradient is then one concatenation of theirs, not a vector of length n per leaf.
    const pieces = leaves.length === 0 ? [] : split(v, offsets.slice(1))
    return treeUnflatten(
      raw.def,
      pieces.map((piece, i) => reshape(piece, shapes[i] ?? [])),
    )
  }
  return { n, start, toTree }
}

/** A residual function: a vector-valued function of a parameter tree (least squares minimises half its squared norm). */
export type ResidualFunction = { bivariant(params: ParamTree): Value }['bivariant']

/** Residuals of a parameter tree as a function of one flat vector, with the Jacobian by autodiff. */
export interface FlatResiduals {
  readonly n: number
  /** The number of residuals. */
  readonly m: number
  readonly x0: Float64Array
  readonly unravel: (x: ArrayLike<number>) => ParamTree
  /** The residuals of a flat value, flattened (differentiable). */
  readonly ofValue: (x: Value) => Value
  residuals(x: ArrayLike<number>): Float64Array
  /** The Jacobian, m x n row-major (forward mode when n <= m, else reverse). */
  jacobian(x: ArrayLike<number>): Float64Array
}

/**
 * View residuals of a parameter tree as a function of one flat vector, with the Jacobian by autodiff.
 *
 * @param r - The residual function (any output shape; flattened).
 * @param x0 - The starting parameters.
 * @returns The flat residuals.
 * @concept least-squares
 * @example
 * ```ts
 * import { flatResiduals } from 'omai-engine/optim'
 * import { mul, sub, type Value } from 'omai-engine/tensor'
 * const res = flatResiduals((p: Value) => sub(mul(p, p), 4), [1, 3])
 * [res.m, Array.from(res.jacobian([1, 3]))] // => [2, [2, 0, 0, 6]]
 * ```
 */
export function flatResiduals(r: ResidualFunction, x0: Parameters): FlatResiduals {
  const { n, start, toTree } = flattener(x0)
  const ofValue = (v: Value): Value => reshape(r(toTree(v)), [-1])
  const m = sizeOf(ofValue(vectorOf(start)).shape)
  return {
    n,
    m,
    x0: start,
    unravel: (x) => toTree(vectorOf(x)),
    ofValue,
    residuals: (x) => flatOf(ofValue(vectorOf(x))),
    jacobian: (x) => flatOf(jacobianOf(ofValue)(vectorOf(x))),
  }
}

/**
 * Box bounds on the flattened parameters: one [lower, upper] pair per variable (null or an infinity for no bound), or
 * `lower` and `upper` as arrays or scalars (scipy's sequence of pairs or Bounds).
 */
export type Bounds =
  | readonly (readonly [number | null, number | null])[]
  | { readonly lower?: ArrayLike<number> | number; readonly upper?: ArrayLike<number> | number }

/** Bounds as two vectors. */
export interface BoundVectors {
  readonly lower: Float64Array
  readonly upper: Float64Array
}

/**
 * Normalise bounds to lower and upper vectors of length n (missing bounds become infinities).
 *
 * @param bounds - Pairs, or lower and upper arrays or scalars (undefined for none).
 * @param n - The number of variables.
 * @returns The box.
 * @throws OmaiError with code `shape` when the bounds do not match n, and `value` when a lower bound exceeds its
 * upper bound.
 * @example
 * ```ts
 * import { boxOf } from 'omai-engine/optim'
 * const b = boxOf([[0, 1], [null, 2]], 2)
 * [Array.from(b.lower), Array.from(b.upper)] // => [[0, -Infinity], [1, 2]]
 * ```
 */
export function boxOf(bounds: Bounds | undefined, n: number): BoundVectors {
  const lower = new Float64Array(n).fill(-Infinity)
  const upper = new Float64Array(n).fill(Infinity)
  if (bounds === undefined) return { lower, upper }
  if (Array.isArray(bounds)) {
    const pairs = bounds as readonly (readonly [number | null, number | null])[]
    if (pairs.length !== n) throw new OmaiError('shape', `bounds: expected ${n} pairs, got ${pairs.length}`)
    for (const [i, [lo, hi]] of pairs.entries()) {
      lower[i] = lo ?? -Infinity
      upper[i] = hi ?? Infinity
    }
  } else {
    const b = bounds as { readonly lower?: ArrayLike<number> | number; readonly upper?: ArrayLike<number> | number }
    const fill = (target: Float64Array, v: ArrayLike<number> | number | undefined): void => {
      if (v === undefined) return
      if (typeof v === 'number') target.fill(v)
      else {
        if (v.length !== n) throw new OmaiError('shape', `bounds: expected ${n} values, got ${v.length}`)
        for (let i = 0; i < n; i++) target[i] = v[i] ?? Number.NaN
      }
    }
    fill(lower, b.lower)
    fill(upper, b.upper)
  }
  for (let i = 0; i < n; i++) {
    if ((lower[i] ?? 0) > (upper[i] ?? 0))
      throw new OmaiError('value', `bounds: lower bound ${lower[i]} exceeds upper bound ${upper[i]} for variable ${i}`)
  }
  return { lower, upper }
}

/**
 * Project a point onto a box (clip each coordinate).
 *
 * @param x - The point.
 * @param box - The bounds.
 * @returns The projection.
 * @example
 * ```ts
 * import { boxOf, clipToBox } from 'omai-engine/optim'
 * Array.from(clipToBox([-1, 5], boxOf({ lower: 0, upper: 2 }, 2))) // => [0, 2]
 * ```
 */
export function clipToBox(x: ArrayLike<number>, box: BoundVectors): Float64Array {
  const out = new Float64Array(x.length)
  for (let i = 0; i < x.length; i++)
    out[i] = Math.min(Math.max(x[i] ?? 0, box.lower[i] ?? -Infinity), box.upper[i] ?? Infinity)
  return out
}

/** Result of a minimisation (scipy's OptimizeResult). */
export interface MinimizeResult {
  /** The solution, with the structure of the starting parameters. */
  readonly x: ParamTree
  /** The objective at the solution. */
  readonly fun: number
  /** The gradient at the solution (absent for derivative-free methods). */
  readonly grad?: ParamTree
  /** The gradient norm at the solution (the infinity norm for vector methods, NaN when no gradient is known). */
  readonly gradNorm: number
  /** Iterations taken. */
  readonly steps: number
  /** Objective evaluations. */
  readonly nfev: number
  /** Gradient evaluations. */
  readonly ngev: number
  /** Hessian (or Hessian-vector product) evaluations. */
  readonly nhev: number
  /** The run's status. */
  readonly status: RunStatus
  /** Whether a convergence test was met. */
  readonly converged: boolean
  /** Why the method stopped. */
  readonly message: string
  /** For the global methods: the candidates evaluated, by whether their value was a number. A NaN one is passed over. */
  readonly tally?: CandidateTally
}

/**
 * The infinity norm of a vector (its largest absolute entry): scipy's gradient test for the vector methods.
 *
 * @param x - The vector.
 * @returns max |x_i| (0 for an empty vector).
 * @example
 * ```ts
 * import { infNorm } from 'omai-engine/optim'
 * infNorm([1, -3, 2]) // => 3
 * ```
 */
export function infNorm(x: ArrayLike<number>): number {
  const i = idamax(x)
  return i < 0 ? 0 : Math.abs(x[i] ?? 0)
}
