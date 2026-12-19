/**
 * Named differential-equation problems with their domain, conditions and solutions: Poisson, the heat equation,
 * Burgers' equation, a boundary layer and linear convection. Each gives the residual of its equation from the
 * derivatives of a candidate solution, points where the solution is known (the boundary and initial conditions) and,
 * for enforcing those exactly, a lift that satisfies them and an envelope that vanishes where they hold.
 * Physics-informed networks are trained on these, and any solver can be checked against them.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  asTensor,
  concat,
  cos,
  div,
  exp,
  full,
  greater,
  linspace,
  mul,
  neg,
  reshape,
  sin,
  sliceAxis,
  softmax,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import type { CollocationDerivatives } from './operators.ts'

/** A differential equation on a box, with what is known of its solution. */
export interface PdeProblem {
  readonly name: string
  /** The names of the coordinates, one per column of a point. */
  readonly coordinates: readonly string[]
  /** The box, one `[low, high]` per coordinate. */
  readonly domain: readonly (readonly [number, number])[]
  /** The highest derivative the equation takes in each coordinate; higher ones are passed to `residual` as 0. */
  readonly orders: readonly (1 | 2)[]
  /** The coordinate that is time, for problems that march in time. */
  readonly time?: number
  /** The coefficients of the equation at their true values, which an inverse problem recovers. */
  readonly coefficients: Readonly<Record<string, number>>
  /** The equation's left-hand side minus its right, `[n]`: zero for a solution. */
  readonly residual: (d: CollocationDerivatives, x: Value, c: Readonly<Record<string, Value>>) => Value
  /** About `n` points of the boundary and initial conditions, `[m, d]`, with the solution there, `[m]`. */
  readonly conditions: (n?: number) => { readonly x: Tensor<'float64'>; readonly y: Tensor<'float64'> }
  /** The exact solution at points `[m, d]`, as `[m]`. */
  readonly solution: (x: TensorLike) => Tensor<'float64'>
  /** A function meeting every condition, `[n, d]` to `[n]`. */
  readonly lift: (x: Value) => Value
  /** A function that is zero exactly where conditions are prescribed. */
  readonly envelope: (x: Value) => Value
  /** Features that build a property of the solution in (periodicity), in place of the scaled coordinates. */
  readonly embed?: (x: Value) => Value
  /**
   * Points where a first derivative of the solution is known (the starting velocity of an equation of second order in
   * time): the points `[m, d]`, the derivative there `[m]`, the coordinate it is taken along, and a factor on its
   * squared misfit that puts it in the units of the values. The lift and the envelope meet these too.
   */
  readonly slopes?: () => {
    readonly x: Tensor<'float64'>
    readonly y: Tensor<'float64'>
    readonly along: number
    readonly scale: number
  }
}

type F = Tensor<'float64'>

const column = (x: Value, i: number): Value => reshape(sliceAxis(x, 1, i, i + 1), [x.shape[0] as number])
const points = (...columns: readonly TensorLike[]): F => stack(columns, 1) as F
const evenly = (lo: number, hi: number, n: number): F => linspace(lo, hi, Math.max(n, 2)) as F
const constant = (value: number, like: Tensor): F => full([like.shape[0] as number], value) as F

function positive(value: number, name: string): number {
  if (!(value > 0)) throw new OmaiError('value', `${name} must be positive, got ${value}`)
  return value
}

/** The conditions from their pieces, each a matrix of points and the values there. */
const gather = (pieces: readonly (readonly [F, F])[]): { x: F; y: F } => ({
  x: concat(
    pieces.map((p) => p[0]),
    0,
  ) as F,
  y: concat(
    pieces.map((p) => p[1]),
    0,
  ) as F,
})

/**
 * Poisson's equation `-laplacian u = f` on the unit interval or square with `u = 0` on the boundary, and the source
 * chosen so that `u` is the product of `sin(k pi x_i)`.
 *
 * @param options - `dimensions` (1 or 2, default 1) and the `frequency` k (default 1).
 * @returns The problem.
 * @concept physics-informed-networks
 * @index dataset Poisson problem with a sine solution of chosen frequency.
 * @example
 * ```ts
 * import { poissonProblem } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(poissonProblem().solution([[0.5]])) // => [1]
 * ```
 */
export function poissonProblem(options: { readonly dimensions?: 1 | 2; readonly frequency?: number } = {}): PdeProblem {
  const d = options.dimensions ?? 1
  const w = positive(options.frequency ?? 1, 'poissonProblem: frequency') * Math.PI
  const product = (x: Value): Value =>
    d === 1 ? sin(mul(column(x, 0), w)) : mul(sin(mul(column(x, 0), w)), sin(mul(column(x, 1), w)))
  const bubble = (x: Value, i: number): Value => mul(mul(column(x, i), sub(1, column(x, i))), 4)
  return {
    name: 'poisson',
    coordinates: d === 1 ? ['x'] : ['x', 'y'],
    domain:
      d === 1
        ? [[0, 1]]
        : [
            [0, 1],
            [0, 1],
          ],
    orders: d === 1 ? [2] : [2, 2],
    coefficients: {},
    residual: (u, x) => add(u.laplacian, mul(product(x), d * w * w)),
    conditions: (n = 80) => {
      if (d === 1) return { x: points(linspace(0, 1, 2)), y: zeros([2]) as F }
      const s = evenly(0, 1, Math.ceil(n / 4))
      const none = constant(0, s)
      const one = constant(1, s)
      return gather([
        [points(s, none), none],
        [points(s, one), none],
        [points(none, s), none],
        [points(one, s), none],
      ])
    },
    solution: (x) => product(asTensor(x)) as F,
    lift: (x) => mul(column(x, 0), 0),
    envelope: (x) => (d === 1 ? bubble(x, 0) : mul(bubble(x, 0), bubble(x, 1))),
  }
}

/**
 * The heat equation `u_t = nu u_xx` for `x` and `t` in `[0, 1]`, starting from `sin(pi x)` with the ends held at 0: the
 * solution is the sine decaying as `exp(-nu pi^2 t)`.
 *
 * @param options - The diffusivity `nu` (default 0.1).
 * @returns The problem.
 * @concept physics-informed-networks
 * @index dataset Heat equation problem with its decaying sine solution.
 * @example
 * ```ts
 * import { heatProblem } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(heatProblem().solution([[0.5, 0]])) // => [1]
 * ```
 */
export function heatProblem(options: { readonly nu?: number } = {}): PdeProblem {
  const nu = positive(options.nu ?? 0.1, 'heatProblem: nu')
  const initial = (x: Value): Value => sin(mul(column(x, 0), Math.PI))
  return {
    name: 'heat',
    coordinates: ['x', 't'],
    domain: [
      [0, 1],
      [0, 1],
    ],
    orders: [2, 1],
    time: 1,
    coefficients: { nu },
    residual: (u, _x, c) => sub(column(u.grad, 1), mul(c['nu'] as Value, column(u.second, 0))),
    conditions: (n = 80) => {
      const x = evenly(0, 1, Math.ceil(n / 2))
      const t = evenly(0, 1, Math.ceil(n / 4))
      return gather([
        [points(x, constant(0, x)), sin(mul(x, Math.PI)) as F],
        [points(constant(0, t), t), constant(0, t)],
        [points(constant(1, t), t), constant(0, t)],
      ])
    },
    solution: (p) => {
      const x = asTensor(p)
      return mul(initial(x), exp(mul(column(x, 1), -nu * Math.PI * Math.PI))) as F
    },
    lift: initial,
    envelope: (x) => mul(column(x, 1), mul(mul(column(x, 0), sub(1, column(x, 0))), 4)),
  }
}

/**
 * The Cole-Hopf solution of Burgers' equation from `-sin(pi x)`: `u` is a ratio of two integrals against a Gaussian,
 * taken by the trapezoidal rule on a fine grid in logarithms, which converges very fast for such integrands.
 */
function coleHopf(x: F, t: F, nu: number): F {
  const z = linspace(-30, 30, 3001) as F
  const n = x.shape[0] as number
  // In blocks of rows, so that the matrix of quadrature points stays small.
  const block = (at: number): F => {
    const xs = sliceAxis(x, 0, at, Math.min(at + 256, n)) as F
    const ts = sliceAxis(t, 0, at, Math.min(at + 256, n)) as F
    const rows = xs.shape[0] as number
    // The Gaussian's standard deviation at each time.
    const spread = reshape(sqrt(mul(ts, 2 * nu)), [rows, 1])
    const y = sub(reshape(xs, [rows, 1]), mul(reshape(z, [1, -1]), spread))
    const logs = sub(neg(div(cos(mul(y, Math.PI)), 2 * Math.PI * nu)), mul(square(z), 0.5))
    const smoothed = neg(sum(mul(softmax(logs, 1), sin(mul(y, Math.PI))), 1))
    // At time 0 the Gaussian has no width and the solution is the initial condition.
    return where(greater(ts, 0), smoothed, neg(sin(mul(xs, Math.PI)))) as F
  }
  const parts = Array.from({ length: Math.ceil(n / 256) }, (_, b) => block(b * 256))
  return concat(parts, 0) as F
}

/**
 * Burgers' equation `u_t + u u_x = nu u_xx` for `x` in `[-1, 1]` and `t` in `[0, 1]`, from `-sin(pi x)` with the ends
 * held at 0: the two halves of the wave run into each other and steepen into a front at `x = 0`, the sharper the
 * smaller the viscosity. The solution is the Cole-Hopf integral. The published benchmark of physics-informed networks
 * takes `nu = 0.01 / pi`, which needs thousands of collocation points and tens of thousands of iterations; the default
 * here is ten times that, which trains in seconds.
 *
 * @param options - The viscosity `nu` (default `0.1 / pi`).
 * @returns The problem.
 * @concept physics-informed-networks
 * @index dataset Burgers' equation problem with its Cole-Hopf solution.
 * @example
 * ```ts
 * import { burgersProblem } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * // The front sits at x = 0, where the solution stays 0.
 * Math.abs(toFlat(burgersProblem().solution([[0, 0.5]]))[0] ?? 1) < 1e-10 // => true
 * ```
 */
export function burgersProblem(options: { readonly nu?: number } = {}): PdeProblem {
  const nu = positive(options.nu ?? 0.1 / Math.PI, 'burgersProblem: nu')
  const initial = (x: Value): Value => neg(sin(mul(column(x, 0), Math.PI)))
  return {
    name: 'burgers',
    coordinates: ['x', 't'],
    domain: [
      [-1, 1],
      [0, 1],
    ],
    orders: [2, 1],
    time: 1,
    coefficients: { nu },
    residual: (u, _x, c) =>
      sub(add(column(u.grad, 1), mul(u.u, column(u.grad, 0))), mul(c['nu'] as Value, column(u.second, 0))),
    conditions: (n = 100) => {
      const x = evenly(-1, 1, Math.ceil(n / 2))
      const t = evenly(0, 1, Math.ceil(n / 4))
      return gather([
        [points(x, constant(0, x)), neg(sin(mul(x, Math.PI))) as F],
        [points(constant(-1, t), t), constant(0, t)],
        [points(constant(1, t), t), constant(0, t)],
      ])
    },
    solution: (p) => {
      const x = asTensor(p)
      return coleHopf(column(x, 0) as F, column(x, 1) as F, nu)
    },
    lift: initial,
    envelope: (x) => mul(column(x, 1), sub(1, square(column(x, 0)))),
  }
}

/**
 * A boundary layer: `-epsilon u'' + u' = 1` on `[0, 1]` with `u = 0` at both ends. The solution follows `u = x` and then
 * drops to 0 in a layer of width about `epsilon` at the right end, which a smooth network finds hard.
 *
 * @param options - `epsilon` (default 0.05).
 * @returns The problem.
 * @concept physics-informed-networks
 * @index dataset Boundary-layer problem: a singularly perturbed equation with its solution.
 * @example
 * ```ts
 * import { layerProblem } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(layerProblem().solution([[0], [1]])) // => [0, 0]
 * ```
 */
export function layerProblem(options: { readonly epsilon?: number } = {}): PdeProblem {
  const epsilon = positive(options.epsilon ?? 0.05, 'layerProblem: epsilon')
  const tail = Math.exp(-1 / epsilon)
  return {
    name: 'layer',
    coordinates: ['x'],
    domain: [[0, 1]],
    orders: [2],
    coefficients: { epsilon },
    residual: (u, _x, c) => sub(sub(column(u.grad, 0), mul(c['epsilon'] as Value, column(u.second, 0))), 1),
    conditions: () => ({ x: points(linspace(0, 1, 2)), y: zeros([2]) as F }),
    solution: (p) => {
      const x = column(asTensor(p), 0)
      return sub(x, div(sub(exp(div(sub(x, 1), epsilon)), tail), 1 - tail)) as F
    },
    lift: (x) => mul(column(x, 0), 0),
    envelope: (x) => mul(mul(column(x, 0), sub(1, column(x, 0))), 4),
  }
}

/** A damped oscillator and how it starts. */
export interface Oscillator {
  /** The angular frequency of the undamped oscillator. */
  readonly frequency: number
  /** The damping rate; below `frequency` it still swings. */
  readonly damping: number
  /** `u(0)`. */
  readonly initialValue: number
  /** `u'(0)`. */
  readonly initialVelocity: number
}

/**
 * The exact solution of `u'' + 2 damping u' + frequency^2 u = 0` from `u(0)` and `u'(0)`, under, critically and over
 * damped.
 *
 * @param t - Times, any shape.
 * @param oscillator - The frequency (above 0), the damping (at least 0) and the initial value and velocity.
 * @returns `u(t)`, of the shape of `t`.
 * @index function The exact motion of a damped oscillator.
 * @example
 * ```ts
 * import { dampedOscillation } from 'omai-engine/dynamics/pde'
 * import { item } from 'omai-engine/tensor'
 * const free = { frequency: Math.PI, damping: 0, initialValue: 1, initialVelocity: 0 }
 * item(dampedOscillation(1, free)) // => -1
 * ```
 */
export function dampedOscillation(t: TensorLike, oscillator: Oscillator): Tensor {
  const { frequency, damping, initialValue: u0, initialVelocity: v0 } = oscillator
  if (!(frequency > 0 && damping >= 0))
    throw new OmaiError('value', 'dampedOscillation: the frequency must be above 0 and the damping at least 0')
  const at = asTensor(t, 'float64') as Tensor
  const rate = v0 + damping * u0
  const square2 = frequency * frequency - damping * damping
  const decay = exp(mul(at, -damping))
  if (Math.abs(square2) < 1e-12 * frequency * frequency) return mul(decay, add(mul(at, rate), u0)) as Tensor
  if (square2 > 0) {
    const swing = Math.sqrt(square2)
    const phase = mul(at, swing)
    return mul(decay, add(mul(cos(phase), u0), mul(sin(phase), rate / swing))) as Tensor
  }
  const r = Math.sqrt(-square2)
  const slow = mul(exp(mul(at, r - damping)), (u0 + rate / r) / 2)
  const fast = mul(exp(mul(at, -r - damping)), (u0 - rate / r) / 2)
  return add(slow, fast) as Tensor
}

/**
 * The damped oscillator `u'' + 2 damping u' + frequency^2 u = 0` for `t` in `[0, horizon]`, from `u(0)` and `u'(0)`:
 * an ordinary differential equation as a problem of one coordinate. The residual is divided by `frequency^2` and so is
 * the squared misfit of the starting velocity, so that both are in the units of `u`. The weight of the equation
 * against the conditions is the thing to watch: too little and a network only passes through what it was told, too
 * much and it drifts towards `u = 0`, which satisfies the equation but not the start. The lift `u(0) + u'(0) t` and
 * the envelope `t^2` meet both conditions exactly.
 *
 * @param options - The `frequency` (default 4), `damping` (0.5), `initialValue` (1), `initialVelocity` (0) and the
 *   `horizon` (5).
 * @returns The problem.
 * @concept physics-informed-networks
 * @index dataset Damped oscillator problem with its exact motion.
 * @example
 * ```ts
 * import { oscillatorProblem } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(oscillatorProblem({ damping: 0, frequency: Math.PI }).solution([[1]])) // => [-1]
 * ```
 */
export function oscillatorProblem(options: Partial<Oscillator> & { readonly horizon?: number } = {}): PdeProblem {
  const oscillator: Oscillator = {
    frequency: positive(options.frequency ?? 4, 'oscillatorProblem: frequency'),
    damping: options.damping ?? 0.5,
    initialValue: options.initialValue ?? 1,
    initialVelocity: options.initialVelocity ?? 0,
  }
  if (!(oscillator.damping >= 0)) throw new OmaiError('value', 'oscillatorProblem: the damping must be at least 0')
  const horizon = positive(options.horizon ?? 5, 'oscillatorProblem: horizon')
  const w2 = oscillator.frequency * oscillator.frequency
  const t = (x: Value): Value => column(x, 0)
  return {
    name: 'oscillator',
    coordinates: ['t'],
    domain: [[0, horizon]],
    orders: [2],
    time: 0,
    coefficients: { frequency: oscillator.frequency, damping: oscillator.damping },
    residual: (u, _x, c) => {
      const w = c['frequency'] as Value
      const pull = mul(square(w), u.u)
      const friction = mul(mul(c['damping'] as Value, 2), column(u.grad, 0))
      return div(add(add(column(u.second, 0), friction), pull), w2)
    },
    conditions: () => ({ x: points(zeros([1])), y: full([1], oscillator.initialValue) as F }),
    slopes: () => ({
      x: points(zeros([1])),
      y: full([1], oscillator.initialVelocity) as F,
      along: 0,
      scale: 1 / w2,
    }),
    solution: (p) => dampedOscillation(t(asTensor(p)), oscillator) as F,
    lift: (x) => add(mul(t(x), oscillator.initialVelocity), oscillator.initialValue),
    envelope: (x) => square(t(x)),
  }
}

/**
 * Linear convection `u_t + beta u_x = 0` for `x` in `[0, 2 pi]` and `t` in `[0, 1]`, periodic in `x`, from `sin x`: the wave
 * moving at speed `beta`. Plain physics-informed training fails once `beta` is large (Krishnapriyan et al. 2021), which
 * is what causal weighting is for. Periodicity is built in through the embedding `(sin x, cos x, t)`.
 *
 * @param options - The speed `beta` (default 1).
 * @returns The problem.
 * @concept physics-informed-networks
 * @index dataset Periodic convection problem with its travelling-wave solution.
 * @example
 * ```ts
 * import { convectionProblem } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(convectionProblem({ beta: 2 }).solution([[2, 1]])) // => [0]
 * ```
 */
export function convectionProblem(options: { readonly beta?: number } = {}): PdeProblem {
  const beta = options.beta ?? 1
  const initial = (x: Value): Value => sin(column(x, 0))
  return {
    name: 'convection',
    coordinates: ['x', 't'],
    domain: [
      [0, 2 * Math.PI],
      [0, 1],
    ],
    orders: [1, 1],
    time: 1,
    coefficients: { beta },
    residual: (u, _x, c) => add(column(u.grad, 1), mul(c['beta'] as Value, column(u.grad, 0))),
    conditions: (n = 64) => {
      const x = evenly(0, 2 * Math.PI, n)
      return { x: points(x, constant(0, x)), y: sin(x) as F }
    },
    solution: (p) => {
      const x = asTensor(p)
      return sin(sub(column(x, 0), mul(column(x, 1), beta))) as F
    },
    lift: initial,
    envelope: (x) => column(x, 1),
    embed: (x) => stack([sin(column(x, 0)), cos(column(x, 0)), sub(mul(column(x, 1), 2), 1)], 1),
  }
}
