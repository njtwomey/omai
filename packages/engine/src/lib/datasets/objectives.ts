/**
 * Optimisation test functions with gradients and Hessians by automatic differentiation, known minimisers and search
 * boxes: Rosenbrock, Himmelblau, Beale, Rastrigin, Ackley, Branin and an ill-conditioned quadratic bowl, and three
 * one-dimensional ones for watching a surrogate model at work (Forrester, Gramacy-Lee, a damped sine). Also synthetic
 * tuning surfaces (a learning-rate and weight-decay loss, Branin) for hyperparameter search.
 */

import { grad, hessian } from '../autodiff/index.ts'
import { argminOf, OmaiError } from '../base/index.ts'
import { type DatasetGenerator, type NoTruthFields, type RegressionData, type Truth, xy } from '../data/index.ts'
import { qr } from '../numerics/linalg/index.ts'
import { fminbound } from '../optim/index.ts'
import { foldIn, type Key, normal } from '../random/index.ts'
import { choice, type DictSpace, dict, int, real } from '../space/index.ts'
import {
  add,
  asTensor,
  cos,
  div,
  exp,
  full,
  item,
  linspace,
  logspace,
  matmul,
  mean,
  meshgrid,
  mul,
  reshape,
  sin,
  sliceAxis,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { stamp, vector } from './_util.ts'

/**
 * An optimisation test function with its gradient and Hessian (by automatic differentiation), known minimisers and
 * minimum, and the usual search box. `f` takes a point `[d]` (giving a scalar) or a batch `[n, d]` (giving `[n]`).
 *
 * @concept optimisation-test-functions
 */
export interface TestFunction {
  readonly name: string
  readonly dim: number
  readonly f: (x: Value) => Value
  readonly gradient: (x: TensorLike) => Value
  readonly hessian: (x: TensorLike) => Value
  /** Every global minimiser. */
  readonly minimizers: readonly (readonly number[])[]
  readonly minimum: number
  readonly bounds: readonly (readonly [number, number])[]
}

/** The `j`-th coordinate of a point `[d]` or of every row of `[n, d]`. */
function coord(x: Value, j: number): Value {
  const last = x.shape.length - 1
  const s = sliceAxis(x, last, j, j + 1)
  return last === 0 ? reshape(s, []) : reshape(s, [x.shape[0] ?? 0])
}

function sumLast(v: Value): Value {
  return sum(v, v.shape.length - 1)
}

function testFunction(
  name: string,
  dim: number,
  f: (x: Value) => Value,
  minimizers: readonly (readonly number[])[],
  minimum: number,
  bounds: readonly (readonly [number, number])[],
): TestFunction {
  const scalar = (x: Value): Value => f(x)
  return {
    name,
    dim,
    f,
    gradient: (x) => grad(scalar)(asTensor(x)),
    hessian: (x) => hessian(scalar)(x),
    minimizers,
    minimum,
    bounds,
  }
}

const box = (d: number, lo: number, hi: number): [number, number][] => Array.from({ length: d }, () => [lo, hi])

/**
 * The Rosenbrock function `sum 100 (x_{i+1} - x_i²)² + (1 - x_i)²`, minimised at all ones with value 0.
 *
 * @param dim - The dimension (default 2).
 * @returns The test function.
 * @index dataset Rosenbrock test function.
 * @example
 * ```ts
 * import { rosenbrock } from 'omai-engine/datasets'
 * import { item, tensor } from 'omai-engine/tensor'
 * item(rosenbrock().f(tensor([0, 0]))) // => 1
 * ```
 */
export function rosenbrock(dim = 2): TestFunction {
  if (dim < 2) throw new OmaiError('value', 'rosenbrock: needs at least two dimensions')
  const f = (x: Value): Value => {
    const last = x.shape.length - 1
    const head = sliceAxis(x, last, 0, dim - 1)
    const tail = sliceAxis(x, last, 1, dim)
    return sumLast(add(mul(square(sub(tail, square(head))), 100), square(sub(1, head))))
  }
  return testFunction('rosenbrock', dim, f, [toFlat(full([dim], 1))], 0, box(dim, -2, 2))
}

/**
 * Himmelblau's function `(x² + y - 11)² + (x + y² - 7)²`, with four global minima of value 0.
 *
 * @returns The test function.
 * @index dataset Himmelblau test function.
 * @example
 * ```ts
 * import { himmelblau } from 'omai-engine/datasets'
 * himmelblau().minimizers.length // => 4
 * ```
 */
export function himmelblau(): TestFunction {
  const f = (x: Value): Value => {
    const a = coord(x, 0)
    const b = coord(x, 1)
    return add(square(sub(add(square(a), b), 11)), square(sub(add(a, square(b)), 7)))
  }
  return testFunction(
    'himmelblau',
    2,
    f,
    [
      [3, 2],
      [-2.805118086952745, 3.1313125182505726],
      [-3.779310253377747, -3.2831859912861696],
      [3.5844283403304917, -1.8481265269644034],
    ],
    0,
    box(2, -5, 5),
  )
}

/**
 * Beale's function `(1.5 - x + xy)² + (2.25 - x + xy²)² + (2.625 - x + xy³)²`, minimised at `(3, 0.5)` with value 0.
 *
 * @returns The test function.
 * @index dataset Beale test function.
 * @example
 * ```ts
 * import { beale } from 'omai-engine/datasets'
 * import { item, tensor } from 'omai-engine/tensor'
 * item(beale().f(tensor([3, 0.5]))) // => 0
 * ```
 */
export function beale(): TestFunction {
  const f = (x: Value): Value => {
    const a = coord(x, 0)
    const b = coord(x, 1)
    const t = (c: number, p: number) =>
      square(add(sub(c, a), mul(a, p === 1 ? b : p === 2 ? square(b) : mul(square(b), b))))
    return add(add(t(1.5, 1), t(2.25, 2)), t(2.625, 3))
  }
  return testFunction('beale', 2, f, [[3, 0.5]], 0, box(2, -4.5, 4.5))
}

/**
 * The Rastrigin function `10 d + sum (x_i² - 10 cos(2π x_i))`, highly multimodal, minimised at the origin with value 0.
 *
 * @param dim - The dimension (default 2).
 * @returns The test function.
 * @index dataset Rastrigin test function.
 * @example
 * ```ts
 * import { rastrigin } from 'omai-engine/datasets'
 * import { item, tensor } from 'omai-engine/tensor'
 * item(rastrigin(3).f(tensor([0, 0, 0]))) // => 0
 * ```
 */
export function rastrigin(dim = 2): TestFunction {
  const f = (x: Value): Value => add(sumLast(sub(square(x), mul(cos(mul(x, 2 * Math.PI)), 10))), 10 * dim)
  return testFunction('rastrigin', dim, f, [toFlat(zeros([dim]))], 0, box(dim, -5.12, 5.12))
}

/**
 * The Ackley function `-20 exp(-0.2 sqrt(mean x²)) - exp(mean cos 2πx) + 20 + e`, minimised at the origin with value 0.
 *
 * @param dim - The dimension (default 2).
 * @returns The test function.
 * @index dataset Ackley test function.
 * @example
 * ```ts
 * import { ackley } from 'omai-engine/datasets'
 * import { item, tensor } from 'omai-engine/tensor'
 * Math.abs(item(ackley().f(tensor([0, 0])))) < 1e-12 // => true
 * ```
 */
export function ackley(dim = 2): TestFunction {
  const f = (x: Value): Value => {
    const last = x.shape.length - 1
    const r = sqrt(add(mean(square(x), last), 1e-300))
    return add(sub(mul(exp(mul(r, -0.2)), -20), exp(mean(cos(mul(x, 2 * Math.PI)), last))), 20 + Math.E)
  }
  return testFunction('ackley', dim, f, [toFlat(zeros([dim]))], 0, box(dim, -32.768, 32.768))
}

/**
 * The Branin-Hoo function `(x2 - b x1² + c x1 - 6)² + 10 (1 - t) cos x1 + 10` (`b = 5.1 / 4π²`, `c = 5 / π`,
 * `t = 1 / 8π`) on `[-5, 10] × [0, 15]`, with three global minima of value `0.397887...`, the classic
 * hyperparameter-optimisation benchmark.
 *
 * @returns The test function.
 * @index dataset Branin test function.
 * @example
 * ```ts
 * import { branin } from 'omai-engine/datasets'
 * branin().minimizers.length // => 3
 * ```
 */
export function branin(): TestFunction {
  const b = 5.1 / (4 * Math.PI * Math.PI)
  const c = 5 / Math.PI
  const t = 1 / (8 * Math.PI)
  const f = (x: Value): Value => {
    const x1 = coord(x, 0)
    const x2 = coord(x, 1)
    return add(add(square(sub(add(sub(x2, mul(square(x1), b)), mul(x1, c)), 6)), mul(cos(x1), 10 * (1 - t))), 10)
  }
  return testFunction(
    'branin',
    2,
    f,
    [
      [-Math.PI, 12.275],
      [Math.PI, 2.275],
      [9.42478, 2.475],
    ],
    0.39788735772973816,
    [
      [-5, 10],
      [0, 15],
    ],
  )
}

/** Options of {@link forrester}. */
export interface ForresterOptions {
  /** `high` (default): the function itself; `low`: the cheap approximation `a f(x) + b (x - 0.5) - c`. */
  readonly fidelity?: 'high' | 'low'
  /** The scale of the low-fidelity function (default 0.5). */
  readonly a?: number
  /** The slope of its linear bias (default 10). */
  readonly b?: number
  /** Its offset, subtracted (default -5). */
  readonly c?: number
}

/**
 * The Forrester function `(6x - 2)² sin(12x - 4)` on `[0, 1]` (Forrester, Sobester and Keane 2008), the standard
 * one-dimensional test of surrogate-based optimisation: a local minimum near 0.14 and the global one at
 * `x = 0.757249` with value `-6.020740`. At `fidelity: 'low'` it is the book's cheap approximation
 * `a f(x) + b (x - 0.5) - c` (`a = 0.5`, `b = 10`, `c = -5`), the usual two-fidelity test, whose minimiser and minimum
 * are found numerically (a grid of 1001 points, then Brent's bounded method).
 *
 * @param options - The fidelity and the low-fidelity constants.
 * @returns The test function, of dimension 1.
 * @index dataset Forrester one-dimensional test function.
 * @example
 * ```ts
 * import { forrester } from 'omai-engine/datasets'
 * import { item, tensor } from 'omai-engine/tensor'
 * Math.abs(item(forrester().f(tensor([0.7572487578418559]))) + 6.0207400557670825) < 1e-12 // => true
 * item(forrester({ fidelity: 'low' }).f(tensor([0.5]))) // => 5.454648713412841
 * ```
 */
export function forrester(options: ForresterOptions = {}): TestFunction {
  const high = (x: Value): Value => {
    const a = coord(x, 0)
    return mul(square(sub(mul(a, 6), 2)), sin(sub(mul(a, 12), 4)))
  }
  if (options.fidelity !== 'low')
    return testFunction('forrester', 1, high, [[0.7572487578418559]], -6.0207400557670825, [[0, 1]])
  const scale = options.a ?? 0.5
  const slope = options.b ?? 10
  const offset = options.c ?? -5
  const low = (x: Value): Value => sub(add(mul(high(x), scale), mul(sub(coord(x, 0), 0.5), slope)), offset)
  const values = toFlat(low(reshape(linspace(0, 1, 1001), [1001, 1])))
  const best = argminOf(values)
  const bounds: [number, number] = [Math.max(0, (best - 1) / 1000), Math.min(1, (best + 1) / 1000)]
  const r = fminbound((t) => item(low(tensor([t]))), { bounds, tol: 1e-12 })
  const [x, fx] = r.fun <= (values[best] ?? Number.POSITIVE_INFINITY) ? [r.x, r.fun] : [best / 1000, values[best] ?? 0]
  return testFunction('forresterLow', 1, low, [[x]], fx, [[0, 1]])
}

/**
 * The Gramacy-Lee function `sin(10 pi x) / (2x) + (x - 1)^4` on `[0.5, 2.5]` (Gramacy and Lee 2012), many
 * evenly spaced minima under a slowly varying trend, the global one at `x = 0.548563` with value `-0.869011`.
 *
 * @returns The test function, of dimension 1.
 * @index dataset Gramacy-Lee one-dimensional test function.
 * @example
 * ```ts
 * import { gramacyLee } from 'omai-engine/datasets'
 * import { item, tensor } from 'omai-engine/tensor'
 * Math.abs(item(gramacyLee().f(tensor([0.5485634445276051]))) + 0.8690111349894999) < 1e-12 // => true
 * ```
 */
export function gramacyLee(): TestFunction {
  const f = (x: Value): Value => {
    const a = coord(x, 0)
    return add(div(sin(mul(a, 10 * Math.PI)), mul(a, 2)), square(square(sub(a, 1))))
  }
  return testFunction('gramacyLee', 1, f, [[0.5485634445276051]], -0.8690111349894999, [[0.5, 2.5]])
}

/**
 * A damped sine `exp(-0.3 x) sin(2x)` on `[0, 10]`: oscillations that die away, the global minimum in the first trough
 * at `x = (atan(2 / 0.3) + pi) / 2 = 2.28175` with value `-0.498750`.
 *
 * @returns The test function, of dimension 1.
 * @example
 * ```ts
 * import { dampedSine } from 'omai-engine/datasets'
 * import { item, tensor } from 'omai-engine/tensor'
 * item(dampedSine().f(tensor([0]))) // => 0
 * ```
 */
export function dampedSine(): TestFunction {
  const f = (x: Value): Value => {
    const a = coord(x, 0)
    return mul(exp(mul(a, -0.3)), sin(mul(a, 2)))
  }
  return testFunction('dampedSine', 1, f, [[2.2817495163875963]], -0.49875007550795025, [[0, 10]])
}

/** Options of {@link quadraticBowl}. */
export interface QuadraticOptions {
  readonly dim?: number
  /** The condition number of the Hessian (default 10). */
  readonly condition?: number
  /** A key for a random rotation of the axes (default: axis-aligned). */
  readonly key?: Key
  /** The minimiser (default the origin). */
  readonly center?: readonly number[]
}

/**
 * A convex quadratic bowl `½ (x - c)ᵀ A (x - c)` whose Hessian `A` has eigenvalues log-spaced from 1 to `condition`
 * (rotated by a random orthogonal matrix when a key is given), for studying how conditioning slows first-order
 * methods. The truth includes `A`.
 *
 * @param options - Dimension, condition number, rotation key and centre.
 * @returns The test function and its Hessian matrix.
 * @index dataset Convex quadratic bowl.
 * @example
 * ```ts
 * import { quadraticBowl } from 'omai-engine/datasets'
 * import { item, tensor } from 'omai-engine/tensor'
 * item(quadraticBowl({ dim: 2, condition: 4 }).f(tensor([1, 1]))) // => 2.5
 * ```
 */
export function quadraticBowl(options: QuadraticOptions = {}): TestFunction & { readonly matrix: Tensor } {
  const d = options.dim ?? 2
  const kappa = options.condition ?? 10
  const eig = Array.from({ length: d }, (_, i) => (d === 1 ? 1 : kappa ** (i / (d - 1))))
  let a: Tensor
  if (options.key === undefined) a = tensor(eig.map((e, i) => eig.map((_, j) => (i === j ? e : 0))))
  else {
    const q = qr(normal(options.key, [d, d])).q
    a = matmul(mul(q, tensor(eig)), transpose(q)) as Tensor
  }
  const centre = options.center ?? toFlat(zeros([d]))
  const c = tensor(centre as number[])
  const f = (x: Value): Value => {
    const r = sub(x, c)
    const ar = x.shape.length === 1 ? matmul(a, r) : matmul(r, a)
    return mul(sumLast(mul(r, ar)), 0.5)
  }
  return { ...testFunction('quadraticBowl', d, f, [centre], 0, box(d, -5, 5)), matrix: a }
}

/** A synthetic tuning problem: a space of hyperparameters and a (possibly noisy, multi-fidelity) loss. */
export interface TuningSurface {
  readonly name: string
  readonly space: DictSpace
  /** The expected loss of a configuration at a budget (the noise-free surface). */
  readonly mean: (params: Readonly<Record<string, number>>, budget?: number) => number
  /** One noisy evaluation. */
  readonly evaluate: (params: Readonly<Record<string, number>>, key: Key, budget?: number) => number
  readonly optimum: Readonly<Record<string, number>>
  readonly optimalValue: number
  readonly noise: number
  readonly maxBudget: number
}

/**
 * A synthetic validation-loss surface over a log learning rate and a log weight decay, shaped like real tuning
 * problems: a tilted valley in `log10(lr)` with an interaction term, an optimum at `lr = 3e-3`, `wd = 1e-4`, a
 * learning curve in the budget (epochs) `loss = asymptote + 1.5 / budget^0.7`, and Gaussian evaluation noise. Its
 * optimum is known, so tuners and multi-fidelity schedulers can be scored.
 *
 * @param noise - The standard deviation of evaluation noise (default 0.02).
 * @returns The surface.
 * @example
 * ```ts
 * import { learningRateSurface } from 'omai-engine/datasets'
 * const s = learningRateSurface()
 * s.mean(s.optimum, s.maxBudget) === s.optimalValue // => true
 * ```
 */
export function learningRateSurface(noise = 0.02): TuningSurface {
  const lr0 = Math.log10(3e-3)
  const wd0 = Math.log10(1e-4)
  const maxBudget = 100
  const curve = (budget: number) => 1.5 / budget ** 0.7
  const asymptote = (p: Readonly<Record<string, number>>) => {
    const u = Math.log10(p['learningRate'] ?? 1e-3) - lr0
    const v = Math.log10(p['weightDecay'] ?? 1e-4) - wd0
    return 0.25 + 0.3 * u * u + 0.05 * v * v + 0.08 * u * v + 0.02 * u ** 4
  }
  const mean = (p: Readonly<Record<string, number>>, budget = maxBudget) => asymptote(p) + curve(budget)
  const optimum = { learningRate: 3e-3, weightDecay: 1e-4 }
  return {
    name: 'learningRateSurface',
    space: dict({
      learningRate: real(1e-5, 1, { log: true, label: 'learning rate' }),
      weightDecay: real(1e-7, 1e-1, { log: true, label: 'weight decay' }),
    }),
    mean,
    evaluate: (p, key, budget = maxBudget) =>
      mean(p, budget) + noise * (normal(foldIn(key, Math.round(budget)), [1]).data[0] ?? 0),
    optimum,
    optimalValue: mean(optimum, maxBudget),
    noise,
    maxBudget,
  }
}

/**
 * The Branin function as a tuning surface over its box (`x1`, `x2`), with optional evaluation noise.
 *
 * @param noise - Evaluation noise standard deviation (default 0).
 * @returns The surface.
 * @example
 * ```ts
 * import { braninSurface } from 'omai-engine/datasets'
 * braninSurface().optimalValue // => 0.39788735772973816
 * ```
 */
export function braninSurface(noise = 0): TuningSurface {
  const fn = branin()
  const mean = (p: Readonly<Record<string, number>>) => item(fn.f(tensor([p['x1'] ?? 0, p['x2'] ?? 0])))
  return {
    name: 'braninSurface',
    space: dict({ x1: real(-5, 10), x2: real(0, 15) }),
    mean,
    evaluate: (p, key) => mean(p) + noise * (normal(key, [1]).data[0] ?? 0),
    optimum: { x1: Math.PI, x2: 2.275 },
    optimalValue: fn.minimum,
    noise,
    maxBudget: 1,
  }
}

/** Clamp `v` into `[low, high]`. */
function clamp(v: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, v))
}

/**
 * A synthetic validation-error surface of an RBF support vector machine over `C` and `gamma`, shaped like the real
 * one: a diagonal valley in `(log10 C, log10 gamma)` where a larger `C` wants a smaller `gamma`, flat at the error of
 * guessing far from the valley, and a small penalty along it. The optimum is `C = 10`, `gamma = 0.01` with error
 * `0.04`. The budget is the fraction of the training rows used; a smaller one adds `0.06 (1 / sqrt(budget) - 1)`, so
 * multi-fidelity schedulers see a cheap view that ranks configurations the same way.
 *
 * @param noise - The standard deviation of evaluation noise (default 0.01).
 * @returns The surface.
 * @index function Synthetic SVM tuning surface over C and gamma with a known optimum.
 * @example
 * ```ts
 * import { svmTuningSurface } from 'omai-engine/datasets'
 * const s = svmTuningSurface()
 * s.mean(s.optimum) // => 0.04
 * ```
 */
export function svmTuningSurface(noise = 0.01): TuningSurface {
  const u0 = 1
  const v0 = -2
  const floor = 0.04
  const ceiling = 0.5
  const width = 0.8
  const slope = 0.5
  const mean = (p: Readonly<Record<string, number>>, budget = 1): number => {
    const u = Math.log10(p['C'] ?? 1) - u0
    const v = Math.log10(p['gamma'] ?? 1) - v0
    const across = (v + slope * u) / width
    return (
      floor + (ceiling - floor) * (1 - Math.exp(-0.5 * across * across)) + 0.004 * u * u + 0.06 * (budget ** -0.5 - 1)
    )
  }
  const optimum = { C: 10 ** u0, gamma: 10 ** v0 }
  return {
    name: 'svmTuningSurface',
    space: dict({
      C: real(1e-2, 1e3, { log: true, label: 'C', description: 'The margin penalty.' }),
      gamma: real(1e-4, 1e2, { log: true, label: 'gamma', description: 'The width of the RBF kernel.' }),
    }),
    mean,
    evaluate: (p, key, budget = 1) =>
      mean(p, budget) + noise * (normal(foldIn(key, Math.round(budget * 1000)), [1]).data[0] ?? 0),
    optimum,
    optimalValue: floor,
    noise,
    maxBudget: 1,
  }
}

/** A tuning surface over the size of the training set and the capacity of the model, with the best capacity known. */
export interface LearningCurveSurface extends TuningSurface {
  /** The error no model can go below (the noise of the problem). */
  readonly irreducible: number
  /** The capacity that minimises the expected error at a training size, within the box of the space. */
  readonly bestCapacity: (size: number) => number
}

/**
 * The bias and variance of a model family as a surface over the training size `n` and the capacity `c` (the degree of
 * a polynomial, the leaves of a tree): `error = 0.05 + 0.4 exp(-c / 4) + 3 c / n`. The bias falls with capacity, the
 * variance grows with capacity and falls with `n`, so the best capacity is `4 ln(n / 30)` (clamped to the box) and
 * grows with the data: the learning curves of different capacities cross. Both the optimum and the best capacity at
 * each size are exact.
 *
 * @param noise - The standard deviation of evaluation noise (default 0.005).
 * @returns The surface, with `bestCapacity(size)` and `irreducible`.
 * @index function Learning-curve surface over training size and capacity with known best capacity.
 * @example
 * ```ts
 * import { learningCurveSurface } from 'omai-engine/datasets'
 * const s = learningCurveSurface()
 * s.bestCapacity(30 * Math.E ** 2.5) // => 10
 * ```
 */
export function learningCurveSurface(noise = 0.005): LearningCurveSurface {
  const irreducible = 0.05
  const bias = 0.4
  const scale = 4
  const variance = 3
  const low = 1
  const high = 30
  const sizeMax = 20_000
  const mean = (p: Readonly<Record<string, number>>): number => {
    const n = p['trainingSize'] ?? 100
    const c = p['capacity'] ?? 1
    return irreducible + bias * Math.exp(-c / scale) + (variance * c) / n
  }
  const bestCapacity = (size: number): number => clamp(scale * Math.log((bias * size) / (variance * scale)), low, high)
  const optimum = { trainingSize: sizeMax, capacity: bestCapacity(sizeMax) }
  return {
    name: 'learningCurveSurface',
    space: dict({
      trainingSize: real(20, sizeMax, {
        log: true,
        label: 'training size',
        description: 'The rows the model learns from.',
      }),
      capacity: real(low, high, { label: 'capacity', description: 'The flexibility of the model.' }),
    }),
    mean,
    evaluate: (p, key) => mean(p) + noise * (normal(key, [1]).data[0] ?? 0),
    optimum,
    optimalValue: mean(optimum),
    noise,
    maxBudget: 1,
    irreducible,
    bestCapacity,
  }
}

/** The tuning surfaces a {@link tuningTable} can be made from. */
export const tuningSurfaces: Readonly<
  Record<'learningRate' | 'svm' | 'branin' | 'learningCurve', (noise: number) => TuningSurface>
> = {
  learningRate: learningRateSurface,
  svm: svmTuningSurface,
  branin: braninSurface,
  learningCurve: learningCurveSurface,
}

/** The truth of {@link tuningTable}. */
export type TuningTableTruth = Truth<
  NoTruthFields,
  {
    readonly surface: string
    readonly optimum: Readonly<Record<string, number>>
    readonly optimalValue: number
  }
>

/**
 * A tuning surface evaluated on a grid, as a table of what a tuner would have seen: each row is a configuration (a
 * point of the grid, log-spaced for a log axis), the target is the validation loss of one noisy evaluation. The truth
 * has the noise-free surface as the regression function, the optimum with its value, and the noise.
 *
 * @index dataset Tuning-surface grid of configurations and losses with the optimum known.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { tuningTable } from 'omai-engine/datasets'
 * generate(tuningTable, { knobs: { surface: 'svm', points: 5 } }).data.x.shape // => [25, 2]
 * ```
 */
export const tuningTable: DatasetGenerator<RegressionData, TuningTableTruth> = {
  name: 'tuningTable',
  kind: 'regression',
  description: 'A synthetic hyperparameter surface evaluated on a grid, with noisy losses and the optimum known.',
  knobs: dict({
    surface: choice(['learningRate', 'svm', 'branin', 'learningCurve'], {
      default: 'svm',
      label: 'surface',
      description:
        'Which tuning problem: learning rate and weight decay, SVM C and gamma, Branin, or size and capacity.',
    }),
    points: int(2, 200, {
      default: 12,
      label: 'points per axis',
      description: 'The grid has this many values per axis.',
    }),
    noise: real(0, 1, { default: 0.01, label: 'noise', description: 'The standard deviation of evaluation noise.' }),
    budget: real(0.05, 1, {
      default: 1,
      label: 'budget',
      description: 'The fraction of the full budget of each evaluation (surfaces without a budget ignore it).',
    }),
  }),
  generate: (k, knobs) => {
    const surface = tuningSurfaces[knobs['surface'] as keyof typeof tuningSurfaces](knobs['noise'] as number)
    const points = knobs['points'] as number
    const budget = (knobs['budget'] as number) * surface.maxBudget
    const names = Object.keys(surface.space.spaces)
    const axes = names.map((name) => {
      const s = surface.space.spaces[name]
      if (s?.kind !== 'real') throw new OmaiError('value', `tuningTable: ${name} is not a real axis`)
      return s.log === true ? logspace(Math.log10(s.low), Math.log10(s.high), points) : linspace(s.low, s.high, points)
    })
    const grid = meshgrid(axes, 'ij')
    const x = stack(
      grid.map((g) => reshape(g, [-1])),
      1,
    ) as Tensor
    const rows = toArray(x) as number[][]
    const at = (row: readonly number[]): Record<string, number> =>
      Object.fromEntries(names.map((name, j) => [name, row[j] ?? 0]))
    const noisy = rows.map((row, i) => surface.evaluate(at(row), foldIn(k, i), budget))
    const clean = (v: Value): Value => vector((toArray(v) as number[][]).map((row) => surface.mean(at(row), budget)))
    return {
      data: xy(x, vector(noisy), { ...stamp('tuningTable', tuningTable.description, knobs), featureNames: names }),
      truth: {
        regressionFunction: clean,
        noiseScale: surface.noise,
        relevantFeatures: names.map((_, j) => j),
        extra: { surface: surface.name, optimum: surface.optimum, optimalValue: surface.optimalValue },
      },
    }
  },
}
