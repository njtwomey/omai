/**
 * Discrete-time dynamical systems (iterated maps) and their chaos: the logistic, tent, Henon, standard and circle maps, and the planar attractor maps (de Jong, Clifford, Ikeda),
 * orbits as traced algorithms, cobweb and bifurcation diagrams, and Lyapunov exponents by Benettin's QR method with
 * Jacobians from forward-mode autodiff.
 *
 * @index function Iterated maps and chaos: logistic, Henon, standard map.
 */

import { jacfwd } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import { qr } from '../numerics/linalg/index.ts'
import {
  abs,
  add,
  asTensor,
  cos,
  div,
  matmul,
  mul,
  primalOf,
  reshape,
  sin,
  sliceAxis,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { type Algorithm, channels, type RunOptions, runAlgorithm } from '../trace/index.ts'
import { floatState, fromNumbers, numbersOf } from './ode/_vec.ts'

/** A map x_{n+1} = F(x_n) on states of any shape, written with operations (so it can be differentiated). */
export type IteratedMap = (x: Value) => Value

const at = (x: Value, i: number): Value => sum(sliceAxis(reshape(x, [-1]), 0, i, i + 1))

/**
 * A map on plain numbers: the next state and the Jacobian without tensors, which is what long orbits, bifurcation
 * diagrams and Lyapunov exponents spend their time on.
 */
export interface MapKernel {
  /** The length of the state (absent: the map acts on each element, so any length). */
  readonly dimension?: number
  /** Write F(x) into `out`. */
  step(x: Float64Array, out: Float64Array): void
  /** Write dF/dx at `x`, row-major `[d, d]`, into `out` (zeros on entry). */
  jacobian(x: Float64Array, out: Float64Array): void
}

const kernels = new WeakMap<IteratedMap, MapKernel>()

/** A kernel of a one-variable map applied to each element: the value and the derivative. */
const elementwise = (f: (x: number) => number, derivative: (x: number) => number): MapKernel => ({
  step: (x, out) => {
    for (let i = 0; i < x.length; i++) out[i] = f(x[i] as number)
  },
  jacobian: (x, out) => {
    for (let i = 0; i < x.length; i++) out[i * x.length + i] = derivative(x[i] as number)
  },
})

/** A kernel of a planar map: the two coordinates of F and the four entries of dF/dx. */
const planar = (
  f: (x: number, y: number) => readonly [number, number],
  jacobian: (x: number, y: number) => readonly [number, number, number, number],
): MapKernel => ({
  dimension: 2,
  step: (s, out) => {
    const [u, v] = f(s[0] as number, s[1] as number)
    out[0] = u
    out[1] = v
  },
  jacobian: (s, out) => {
    out.set(jacobian(s[0] as number, s[1] as number))
  },
})

/**
 * Give a map its plain-number form. The map and the kernel must compute the same function: {@link orbit},
 * {@link cobweb}, {@link bifurcationDiagram} and {@link lyapunovExponents} then run on the kernel, many times faster.
 * The maps of this file have one already.
 *
 * @param map - The map, written with operations.
 * @param kernel - The same map on plain numbers, with its Jacobian.
 * @returns The map.
 * @index function Give an iterated map a plain-number form, for speed.
 * @example
 * ```ts
 * import { lyapunovExponents, withKernel } from 'omai-engine/dynamics'
 * import { mul } from 'omai-engine/tensor'
 * const double = withKernel((x) => mul(x, 2), {
 *   step: (x, out) => out.set([2 * (x[0] ?? 0)]),
 *   jacobian: (_x, out) => out.set([2]),
 * })
 * lyapunovExponents(double, [0], { n: 5, transient: 0 })[0] // => Math.LN2
 * ```
 */
export function withKernel(map: IteratedMap, kernel: MapKernel): IteratedMap {
  kernels.set(map, kernel)
  return map
}

/** The kernel of a map for a state of length d, when it has one that fits. */
const kernelFor = (map: IteratedMap, d: number): MapKernel | undefined => {
  const k = kernels.get(map)
  return k === undefined || (k.dimension !== undefined && k.dimension !== d) ? undefined : k
}

/**
 * The logistic map x -> r x (1 - x).
 *
 * @param r - The parameter (chaotic near 4).
 * @returns The map on a state `[1]` (or any shape, elementwise).
 * @concept logistic-map
 * @index function The logistic map x -> r x (1 - x).
 * @example
 * ```ts
 * import { logisticMap } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(logisticMap(4)(tensor([0.5]))) // => [1]
 * ```
 */
export function logisticMap(r: number): IteratedMap {
  return withKernel(
    (x) => mul(mul(x, sub(1, x)), r),
    elementwise(
      (x) => x * (1 - x) * r,
      (x) => (1 - 2 * x) * r,
    ),
  )
}

/**
 * The tent map x -> mu min(x, 1 - x).
 *
 * @param mu - The slope (2 gives the fully chaotic tent map).
 * @returns The map.
 * @index function The tent map x -> mu min(x, 1 - x).
 * @example
 * ```ts
 * import { tentMap } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(tentMap(2)(tensor([0.25]))) // => [0.5]
 * ```
 */
export function tentMap(mu: number): IteratedMap {
  // min(x, 1 - x) = 1/2 - |x - 1/2|
  return withKernel(
    (x) => mul(sub(0.5, abs(sub(x, 0.5))), mu),
    elementwise(
      (x) => (0.5 - Math.abs(x - 0.5)) * mu,
      (x) => -Math.sign(x - 0.5) * mu,
    ),
  )
}

/**
 * The sine map x -> r sin(pi x), which shares the logistic map's period-doubling route to chaos (Feigenbaum's
 * universality).
 *
 * @param r - The height of the hump.
 * @returns The map.
 * @concept logistic-map
 * @index function The sine map, period doubling like the logistic map's.
 * @example
 * ```ts
 * import { sineMap } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(sineMap(1)(tensor([0.5]))) // => [1]
 * ```
 */
export function sineMap(r: number): IteratedMap {
  return withKernel(
    (x) => mul(sin(mul(x, Math.PI)), r),
    elementwise(
      (x) => Math.sin(x * Math.PI) * r,
      (x) => Math.cos(x * Math.PI) * Math.PI * r,
    ),
  )
}

/**
 * The Henon map (x, y) -> (1 - a x^2 + y, b x).
 *
 * @param a - Default 1.4.
 * @param b - Default 0.3.
 * @returns The map on states `[2]`.
 * @concept henon-map
 * @index function Hénon map.
 * @example
 * ```ts
 * import { henonMap } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(henonMap()(tensor([0, 0]))) // => [1, 0]
 * ```
 */
export function henonMap(a = 1.4, b = 0.3): IteratedMap {
  return withKernel(
    (s) => {
      const x = at(s, 0)
      const y = at(s, 1)
      return stack([add(sub(1, mul(mul(x, x), a)), y), mul(x, b)])
    },
    planar(
      (x, y) => [1 - x * x * a + y, x * b],
      (x) => [-2 * a * x, 1, b, 0],
    ),
  )
}

/**
 * The Peter de Jong map `(x, y) -> (sin(a y) - cos(b x), sin(c x) - cos(d y))`, an attractor drawn as a density.
 *
 * @param a - Default 1.4.
 * @param b - Default -2.3.
 * @param c - Default 2.4.
 * @param d - Default -2.1.
 * @returns The map on states `[2]`.
 * @concept strange-attractors
 * @example
 * ```ts
 * import { deJongMap } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(deJongMap()(tensor([0, 0]))) // => [-1, -1]
 * ```
 */
export function deJongMap(a = 1.4, b = -2.3, c = 2.4, d = -2.1): IteratedMap {
  return withKernel(
    (s) => {
      const x = at(s, 0)
      const y = at(s, 1)
      return stack([sub(sin(mul(y, a)), cos(mul(x, b))), sub(sin(mul(x, c)), cos(mul(y, d)))])
    },
    planar(
      (x, y) => [Math.sin(y * a) - Math.cos(x * b), Math.sin(x * c) - Math.cos(y * d)],
      (x, y) => [b * Math.sin(x * b), a * Math.cos(y * a), c * Math.cos(x * c), d * Math.sin(y * d)],
    ),
  )
}

/**
 * Clifford Pickover's map `(x, y) -> (sin(a y) + c cos(a x), sin(b x) + d cos(b y))`.
 *
 * @param a - Default -1.4.
 * @param b - Default 1.6.
 * @param c - Default 1.0.
 * @param d - Default 0.7.
 * @returns The map on states `[2]`.
 * @concept strange-attractors
 * @example
 * ```ts
 * import { cliffordMap } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(cliffordMap()(tensor([0, 0]))) // => [1, 0.7]
 * ```
 */
export function cliffordMap(a = -1.4, b = 1.6, c = 1, d = 0.7): IteratedMap {
  return withKernel(
    (s) => {
      const x = at(s, 0)
      const y = at(s, 1)
      return stack([add(sin(mul(y, a)), mul(cos(mul(x, a)), c)), add(sin(mul(x, b)), mul(cos(mul(y, b)), d))])
    },
    planar(
      (x, y) => [Math.sin(y * a) + Math.cos(x * a) * c, Math.sin(x * b) + Math.cos(y * b) * d],
      (x, y) => [-a * c * Math.sin(x * a), a * Math.cos(y * a), b * Math.cos(x * b), -b * d * Math.sin(y * b)],
    ),
  )
}

/**
 * The Ikeda map of a laser in a ring cavity: `t = 0.4 - 6 / (1 + x^2 + y^2)`, then
 * `(x, y) -> (1 + u (x cos t - y sin t), u (x sin t + y cos t))`. It contracts area by the constant factor `u^2`
 * everywhere, and for `u` near 0.9 has a strange attractor.
 *
 * @param u - The dissipation parameter (default 0.9).
 * @returns The map on states `[2]`.
 * @concept strange-attractors
 * @index function The Ikeda map of a laser in a ring cavity.
 * @example
 * ```ts
 * import { ikedaMap } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(ikedaMap()(tensor([0, 0]))) // => [1, 0]
 * ```
 */
export function ikedaMap(u = 0.9): IteratedMap {
  const turn = (x: number, y: number): number => 0.4 - 6 / (1 + (x * x + y * y))
  return withKernel(
    (s) => {
      const x = at(s, 0)
      const y = at(s, 1)
      const t = sub(0.4, div(6, add(1, add(mul(x, x), mul(y, y)))))
      const c = cos(t)
      const sn = sin(t)
      return stack([add(1, mul(sub(mul(x, c), mul(y, sn)), u)), mul(add(mul(x, sn), mul(y, c)), u)])
    },
    planar(
      (x, y) => {
        const t = turn(x, y)
        const c = Math.cos(t)
        const sn = Math.sin(t)
        return [1 + (x * c - y * sn) * u, (x * sn + y * c) * u]
      },
      (x, y) => {
        const t = turn(x, y)
        const c = Math.cos(t)
        const sn = Math.sin(t)
        const dx = (12 * x) / (1 + x * x + y * y) ** 2
        const dy = (12 * y) / (1 + x * x + y * y) ** 2
        const across = x * sn + y * c
        const along = x * c - y * sn
        return [u * (c - across * dx), u * (-sn - across * dy), u * (sn + along * dx), u * (c + along * dy)]
      },
    ),
  )
}

/**
 * Chirikov's standard map p -> p + K sin(theta), theta -> theta + p (unwrapped; reduce mod 2 pi for plots).
 *
 * @param k - The kick strength K.
 * @returns The map on states `[theta, p]`.
 * @concept standard-map
 * @index function Chirikov's standard map p -> p + K sin(theta).
 * @example
 * ```ts
 * import { standardMap } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(standardMap(1)(tensor([0, 1]))) // => [1, 1]
 * ```
 */
export function standardMap(k: number): IteratedMap {
  return withKernel(
    (s) => {
      const theta = at(s, 0)
      const p = add(at(s, 1), mul(sin(theta), k))
      return stack([add(theta, p), p])
    },
    planar(
      (theta, p) => {
        const kicked = p + Math.sin(theta) * k
        return [theta + kicked, kicked]
      },
      (theta) => [1 + k * Math.cos(theta), 1, k * Math.cos(theta), 1],
    ),
  )
}

/**
 * The sine circle map theta -> theta + Omega - (K / 2 pi) sin(2 pi theta) (unwrapped).
 *
 * @param omega - The bare winding number.
 * @param k - The nonlinearity (the map is invertible for K <= 1).
 * @returns The map.
 * @index function Sine circle map.
 * @example
 * ```ts
 * import { circleMap } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(circleMap(0.5, 0)(tensor([0.25]))) // => [0.75]
 * ```
 */
export function circleMap(omega: number, k: number): IteratedMap {
  return withKernel(
    (x) => sub(add(x, omega), mul(sin(mul(x, 2 * Math.PI)), k / (2 * Math.PI))),
    elementwise(
      (x) => x + omega - Math.sin(x * (2 * Math.PI)) * (k / (2 * Math.PI)),
      (x) => 1 - k * Math.cos(x * (2 * Math.PI)),
    ),
  )
}

/** The state of {@link orbitAlgorithm}. */
export interface OrbitState {
  readonly x: Value
  readonly points: Float64Array[]
  readonly diverged: boolean
}

/**
 * Iterating a map as a traced algorithm (the state as a tensor per step); points after the transient are kept.
 *
 * @param map - The map.
 * @param x0 - The initial state.
 * @param options - How many points to keep and how many transient iterations to drop.
 * @returns The algorithm and the number of steps to run.
 * @index algorithm Iterate a map: the orbit of a point.
 * @example
 * ```ts
 * import { logisticMap, orbitAlgorithm } from 'omai-engine/dynamics'
 * orbitAlgorithm(logisticMap(3), [0.2], { n: 10, transient: 5 }).steps // => 15
 * ```
 */
export function orbitAlgorithm(
  map: IteratedMap,
  x0: TensorLike,
  options: { readonly n: number; readonly transient?: number },
): { readonly algorithm: Algorithm<OrbitState>; readonly steps: number } {
  const start = floatState(x0)
  const transient = options.transient ?? 0
  const steps = transient + options.n
  const algorithm: Algorithm<OrbitState> = {
    name: 'orbit',
    config: { n: options.n, transient },
    schema: channels({ tensors: { x: { role: 'state', description: 'the iterate', shape: ['dim'] } } }),
    init: () => ({ x: start, points: transient === 0 ? [Float64Array.from(numbersOf(start))] : [], diverged: false }),
    step: (s, ctx) => {
      const x = map(s.x)
      const v = numbersOf(x)
      const diverged = !v.every(Number.isFinite)
      if (ctx.t + 1 >= transient && s.points.length < options.n) s.points.push(Float64Array.from(v))
      return { x, points: s.points, diverged }
    },
    done: (s, t) => (s.diverged ? 'diverged' : t >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `the last of ${steps} iterates was taken` : undefined),
    observe: (s) => ({ tensors: { x: { role: 'state', value: numbersOf(s.x), shape: s.x.shape } } }),
  }
  return { algorithm, steps }
}

/**
 * The orbit of a map: n points after an optional transient, stacked `[n, ...stateShape]`.
 *
 * @param map - The map.
 * @param x0 - The initial state.
 * @param options - Count, transient and tracing.
 * @returns The orbit.
 * @concept orbit
 * @index function The orbit of a map.
 * @example
 * ```ts
 * import { logisticMap, orbit } from 'omai-engine/dynamics'
 * import { toFlat } from 'omai-engine/tensor'
 * // r = 2: the orbit settles on the fixed point 1/2.
 * Math.abs((toFlat(orbit(logisticMap(2), [0.1], { n: 3, transient: 100 })).at(-1) ?? 0) - 0.5) < 1e-12 // => true
 * ```
 */
export function orbit(
  map: IteratedMap,
  x0: TensorLike,
  options: { readonly n: number; readonly transient?: number } & Partial<Omit<RunOptions, 'maxSteps' | 'start'>>,
): Tensor {
  const start = floatState(x0)
  const shape = start.shape
  const kernel = kernelFor(map, numbersOf(start).length)
  // With nothing to trace, the kernel runs the same steps without the algorithm.
  const plain = kernel !== undefined && Object.keys(options).every((key) => key === 'n' || key === 'transient')
  if (plain) return kernelOrbit(kernel, start, options.n, options.transient ?? 0)
  const { algorithm, steps } = orbitAlgorithm(map, x0, options)
  const run = runAlgorithm(algorithm, { maxSteps: steps, ...options })
  const pts = run.state.points
  const size = pts[0]?.length ?? 0
  const flat = new Float64Array(pts.length * size)
  pts.forEach((p, i) => {
    flat.set(p, i * size)
  })
  return fromNumbers(flat, [pts.length, ...shape])
}

/** {@link orbit} on a kernel: the points after the transient, up to the first that is not finite. */
function kernelOrbit(kernel: MapKernel, start: Value, n: number, transient: number): Tensor {
  let x = Float64Array.from(numbersOf(start))
  let next = new Float64Array(x.length)
  const d = x.length
  const flat = new Float64Array(Math.max(n, transient === 0 ? 1 : 0) * d)
  let count = 0
  if (transient === 0) {
    flat.set(x, 0)
    count = 1
  }
  for (let t = 0; t < transient + n; t++) {
    kernel.step(x, next)
    ;[x, next] = [next, x]
    if (t + 1 >= transient && count < n) flat.set(x, count++ * d)
    if (!x.every(Number.isFinite)) break
  }
  return fromNumbers(flat.slice(0, count * d), [count, ...start.shape])
}

/**
 * The cobweb diagram of a 1-D map: the polyline (x0, x0), (x0, x1), (x1, x1), (x1, x2), ... bouncing between the graph
 * and the diagonal.
 *
 * @param map - A map of one variable.
 * @param x0 - The start.
 * @param n - Iterations.
 * @returns The polyline vertices.
 * @concept cobweb-plot
 * @index function The cobweb diagram of a 1-D map.
 * @example
 * ```ts
 * import { cobweb, logisticMap } from 'omai-engine/dynamics'
 * cobweb(logisticMap(4), 0.5, 1) // => [[0.5, 0.5], [0.5, 1], [1, 1]]
 * ```
 */
export function cobweb(map: IteratedMap, x0: number, n: number): [number, number][] {
  const out: [number, number][] = [[x0, x0]]
  let x = x0
  const kernel = kernelFor(map, 1)
  const from = new Float64Array(1)
  const to = new Float64Array(1)
  const next = (v: number): number => {
    if (kernel === undefined) return numbersOf(map(tensor([v])))[0] ?? Number.NaN
    from[0] = v
    kernel.step(from, to)
    return to[0] as number
  }
  for (let k = 0; k < n; k++) {
    const y = next(x)
    out.push([x, y], [y, y])
    x = y
    if (!Number.isFinite(x)) break
  }
  return out
}

/**
 * A bifurcation diagram: for each parameter, the points visited after a transient (period-doubling cascades and
 * chaotic bands appear as the parameter varies).
 *
 * @param family - The map for a parameter.
 * @param parameters - The parameters.
 * @param x0 - The initial state for each parameter.
 * @param options - Transient (default 500) and points kept per parameter (default 100); only the first coordinate is
 * kept.
 * @returns Parallel arrays of parameter and point.
 * @concept bifurcation-diagram
 * @index function A bifurcation diagram: for each parameter, the points visited after a transient.
 * @example
 * ```ts
 * import { bifurcationDiagram, logisticMap } from 'omai-engine/dynamics'
 * // r = 3.2 has a period-2 orbit: two distinct values.
 * const d = bifurcationDiagram(logisticMap, [3.2], [0.3], { keep: 8 })
 * new Set(d.x.map((v) => v.toFixed(6))).size // => 2
 * ```
 */
export function bifurcationDiagram(
  family: (parameter: number) => IteratedMap,
  parameters: readonly number[],
  x0: TensorLike,
  options: { readonly transient?: number; readonly keep?: number } = {},
): { readonly parameter: number[]; readonly x: number[] } {
  const transient = options.transient ?? 500
  const keep = options.keep ?? 100
  const parameter: number[] = []
  const x: number[] = []
  for (const p of parameters) {
    const o = orbit(family(p), x0, { n: keep, transient })
    const size = o.data.length / Math.max(1, o.shape[0] ?? 1)
    for (let i = 0; i < (o.shape[0] ?? 0); i++) {
      parameter.push(p)
      x.push(o.data[i * size] ?? Number.NaN)
    }
  }
  return { parameter, x }
}

/**
 * The largest Lyapunov exponent of a family of maps along its parameter, the curve drawn under a bifurcation diagram:
 * negative where the orbit settles on a cycle, zero at a doubling and positive where it is chaotic.
 *
 * @param family - The map at a parameter value.
 * @param parameters - The parameter values `[g]`.
 * @param options - The initial state (default 0.5), iterations per value (default 2000) and transient (default 500).
 * @returns The parameters and the exponent at each `[g]`.
 * @concept lyapunov-exponent
 * @index function Lyapunov exponent of a map family along its parameter.
 * @example
 * ```ts
 * import { logisticMap, lyapunovCurve } from 'omai-engine/dynamics'
 * import { toFlat } from 'omai-engine/tensor'
 * const { exponent } = lyapunovCurve(logisticMap, [2.5, 3.2, 3.9], { n: 500 })
 * toFlat(exponent).map(Math.sign) // => [-1, -1, 1]
 * ```
 */
export function lyapunovCurve(
  family: (parameter: number) => IteratedMap,
  parameters: TensorLike,
  options: { readonly x0?: TensorLike; readonly n?: number; readonly transient?: number } = {},
): { readonly parameter: Tensor; readonly exponent: Tensor } {
  const parameter = asTensor(parameters, 'float64') as Tensor
  const exponents = (toFlat(parameter) as number[]).map(
    (p) =>
      lyapunovExponents(family(p), options.x0 ?? [0.5], {
        n: options.n ?? 2000,
        transient: options.transient ?? 500,
        count: 1,
      })[0] ?? Number.NaN,
  )
  return { parameter, exponent: tensor(exponents) }
}

/**
 * The Lyapunov exponents of a map by Benettin's QR method: tangent vectors are pushed through the Jacobian (by
 * forward-mode autodiff) and re-orthonormalised each step; the exponents are the averaged logs of the diagonal of R.
 * For a 1-D map this is the mean of log|F'(x_n)| (ln 2 for the logistic map at r = 4 and the tent map at mu = 2).
 *
 * @param map - The map.
 * @param x0 - The initial state.
 * @param options - Iterations (default 10000), transient (default 100) and how many exponents (default all).
 * @returns The exponents, largest first.
 * @concept lyapunov-exponent
 * @index function The Lyapunov exponents of a map by Benettin's QR method.
 * @example
 * ```ts
 * import { lyapunovExponents, logisticMap } from 'omai-engine/dynamics'
 * Math.abs((lyapunovExponents(logisticMap(4), [0.3], { n: 4000 })[0] ?? 0) - Math.LN2) < 0.05 // => true
 * ```
 */
export function lyapunovExponents(
  map: IteratedMap,
  x0: TensorLike,
  options: { readonly n?: number; readonly transient?: number; readonly count?: number } = {},
): number[] {
  const n = options.n ?? 10000
  const transient = options.transient ?? 100
  let x = floatState(x0)
  const shape = x.shape
  const d = numbersOf(x).length
  const k = Math.min(d, options.count ?? d)
  const kernel = kernelFor(map, d)
  if (kernel !== undefined) return kernelExponents(kernel, numbersOf(x), k, n, transient)
  const flat = (v: Value): Value => reshape(map(reshape(v, shape)), [d])
  for (let i = 0; i < transient; i++) x = map(x)
  let Q = fromNumbers(
    Float64Array.from({ length: d * k }, (_, idx) => (Math.floor(idx / k) === idx % k ? 1 : 0)),
    [d, k],
  )
  const sums = new Float64Array(k)
  for (let i = 0; i < n; i++) {
    const J = primalOf(reshape(jacfwd(flat)(reshape(x, [d])), [d, d]))
    const JQ = primalOf(matmul(J, Q))
    const { q, r } = qr(JQ)
    const R = primalOf(r)
    const qm = primalOf(q)
    // Fix signs so the diagonal of R is positive.
    const signs = Float64Array.from({ length: k }, (_, j) => ((R.data[j * k + j] ?? 1) < 0 ? -1 : 1))
    for (let j = 0; j < k; j++) sums[j] = (sums[j] ?? 0) + Math.log(Math.abs(R.data[j * k + j] ?? 1))
    Q = fromNumbers(
      Float64Array.from(qm.data.slice(0, d * k), (v, idx) => v * (signs[idx % k] ?? 1)),
      [d, k],
    )
    x = map(x)
    if (!numbersOf(x).every(Number.isFinite)) {
      throw new OmaiError('value', 'lyapunovExponents: the orbit diverged')
    }
  }
  return Array.from(sums, (s) => s / n)
}

/** Benettin's method on a kernel, the tangent vectors re-orthonormalised by modified Gram-Schmidt. */
function kernelExponents(
  kernel: MapKernel,
  start: ArrayLike<number>,
  k: number,
  n: number,
  transient: number,
): number[] {
  let x = Float64Array.from(start)
  let next = new Float64Array(x.length)
  const d = x.length
  const advance = (): void => {
    kernel.step(x, next)
    ;[x, next] = [next, x]
  }
  for (let i = 0; i < transient; i++) advance()
  const jacobian = new Float64Array(d * d)
  // The k tangent vectors, one after another.
  let q = new Float64Array(k * d)
  let pushed = new Float64Array(k * d)
  for (let c = 0; c < k; c++) q[c * d + c] = 1
  const sums = new Float64Array(k)
  for (let i = 0; i < n; i++) {
    jacobian.fill(0)
    kernel.jacobian(x, jacobian)
    for (let c = 0; c < k; c++)
      for (let r = 0; r < d; r++) {
        let v = 0
        for (let l = 0; l < d; l++) v += (jacobian[r * d + l] as number) * (q[c * d + l] as number)
        pushed[c * d + r] = v
      }
    for (let c = 0; c < k; c++) {
      let norm2 = 0
      for (let r = 0; r < d; r++) norm2 += (pushed[c * d + r] as number) ** 2
      const norm = Math.sqrt(norm2)
      sums[c] = (sums[c] as number) + Math.log(norm)
      const scale = norm > 0 ? 1 / norm : 0
      for (let r = 0; r < d; r++) pushed[c * d + r] = (pushed[c * d + r] as number) * scale
      for (let after = c + 1; after < k; after++) {
        let dot = 0
        for (let r = 0; r < d; r++) dot += (pushed[c * d + r] as number) * (pushed[after * d + r] as number)
        for (let r = 0; r < d; r++)
          pushed[after * d + r] = (pushed[after * d + r] as number) - dot * (pushed[c * d + r] as number)
      }
    }
    ;[q, pushed] = [pushed, q]
    advance()
    if (!x.every(Number.isFinite)) throw new OmaiError('value', 'lyapunovExponents: the orbit diverged')
  }
  return Array.from(sums, (s) => s / n)
}
