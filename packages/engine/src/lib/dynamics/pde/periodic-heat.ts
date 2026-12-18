/**
 * The heat equation u_t = D u_xx on the periodic interval [0, 1) in the Fourier basis, where it is solved exactly (each
 * frequency decays by its own factor), and the linear operators that can be fitted to it. A function is a series
 * a0 + sum_k (a_k cos 2 pi k x + b_k sin 2 pi k x) held as tensors, so a batch of functions is one object; the solution at
 * a time, the series on a grid or at points, and a multiplier for each frequency fitted from solved pairs and from the
 * residual of the equation (the closed form of a physics-informed operator, mode by mode).
 */

import { OmaiError } from '../../base/index.ts'
import { irfft } from '../../numerics/fourier/index.ts'
import { solve } from '../../numerics/linalg/index.ts'
import {
  add,
  arange,
  asFloat,
  asTensor,
  concat,
  cos,
  equal,
  exp,
  eye,
  matmul,
  mul,
  reshape,
  sin,
  sliceAxis,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  transpose,
  zeros,
} from '../../tensor/index.ts'

/** A batch of real periodic functions on [0, 1) as Fourier series: a0 + sum_k (a_k cos 2 pi k x + b_k sin 2 pi k x), k = 1..K. */
export interface FourierSeries {
  /** The means a0, `[...batch]`. */
  readonly mean: Tensor
  /** The cosine coefficients a_k, `[...batch, K]`. */
  readonly cos: Tensor
  /** The sine coefficients b_k, `[...batch, K]`. */
  readonly sin: Tensor
}

function floats(x: TensorLike): Tensor {
  return asFloat(asTensor(x)) as Tensor
}

/**
 * A series from its coefficients, checked: the cosine and sine coefficients have the shape `[...batch, K]` and the mean the
 * shape `[...batch]`.
 *
 * @param mean - The mean a0 of each function (a number for one function).
 * @param cosines - The cosine coefficients a_1..a_K, last axis K.
 * @param sines - The sine coefficients b_1..b_K, the shape of `cosines`.
 * @returns The series.
 * @throws OmaiError with code `shape` for coefficients that do not fit together.
 * @concept fourier-series
 * @index function A batch of periodic functions as Fourier series: mean, cosine and sine coefficients.
 * @example
 * ```ts
 * import { fourierSeries } from 'omai-engine/dynamics/pde'
 * fourierSeries(0.5, [1, 0], [0, 2]).cos.shape // => [2]
 * ```
 */
export function fourierSeries(mean: TensorLike, cosines: TensorLike, sines: TensorLike): FourierSeries {
  const [m, c, s] = [floats(mean), floats(cosines), floats(sines)]
  if (c.shape.length < 1 || c.shape.length !== s.shape.length || c.shape.some((d, i) => d !== s.shape[i]))
    throw new OmaiError('shape', 'fourierSeries: the cosine and sine coefficients need the same shape [..., K]')
  const batch = c.shape.slice(0, -1)
  if (m.shape.length !== batch.length || m.shape.some((d, i) => d !== batch[i]))
    throw new OmaiError(
      'shape',
      `fourierSeries: the mean needs shape [${batch.join(', ')}], got [${m.shape.join(', ')}]`,
    )
  return { mean: m, cos: c, sin: s }
}

/** The number of modes K and the batch shape of a series. */
function layout(series: FourierSeries): { modes: number; batch: readonly number[]; count: number } {
  const batch = series.cos.shape.slice(0, -1)
  return { modes: series.cos.shape.at(-1) ?? 0, batch, count: batch.reduce((a, b) => a * b, 1) }
}

/**
 * The exact solution at time t of the periodic heat equation u_t = D u_xx from the initial series: frequency k decays by
 * exp(-D (2 pi k)^2 t) and the mean is unchanged.
 *
 * @param series - The initial functions.
 * @param diffusivity - D, not negative.
 * @param time - t, not negative.
 * @returns The solutions at time t.
 * @throws OmaiError with code `value` for a negative diffusivity or time.
 * @concept heat-equation
 * @index function Exact solution of the periodic heat equation for a Fourier series.
 * @example
 * ```ts
 * import { fourierSeries, heatSeriesSolution } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * // With D = 0.01 the first mode decays by exp(-0.01 (2 pi)^2) in one unit of time.
 * const decayed = toFlat(heatSeriesSolution(fourierSeries(0, [1], [0]), 0.01, 1).cos)
 * decayed.map((x) => Math.round(x * 1e6) / 1e6) // => [0.673825]
 * ```
 */
export function heatSeriesSolution(series: FourierSeries, diffusivity: number, time: number): FourierSeries {
  if (!(diffusivity >= 0) || !(time >= 0))
    throw new OmaiError('value', 'heatSeriesSolution: diffusivity and time must not be negative')
  const { modes } = layout(series)
  const k = add(arange(0, modes), 1)
  const decay = exp(mul(square(mul(k, 2 * Math.PI)), -diffusivity * time))
  return { mean: series.mean, cos: mul(series.cos, decay) as Tensor, sin: mul(series.sin, decay) as Tensor }
}

/**
 * The series evaluated on a uniform periodic grid of n points x_j = j / n (a number), by the inverse real FFT of its half
 * spectrum, or at given points x in [0, 1) (a tensor) by summing the terms.
 *
 * @param series - The functions.
 * @param at - The grid size n, which must exceed twice the number of modes, or the points.
 * @returns The values, `[...batch, n]` or `[...batch, ...shape of the points]` for a tensor of points.
 * @throws OmaiError with code `value` for a grid too coarse for the modes.
 * @concept fourier-series
 * @index function Evaluate Fourier series on a periodic grid or at points.
 * @example
 * ```ts
 * import { evaluateSeries, fourierSeries } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * const f = fourierSeries(1, [2], [0])
 * toFlat(evaluateSeries(f, 4)) // => [3, 1, -1, 1]
 * toFlat(evaluateSeries(f, [0, 0.5])) // => [3, -1]
 * ```
 */
export function evaluateSeries(series: FourierSeries, at: number | TensorLike): Tensor {
  const { modes, batch, count } = layout(series)
  const cs = reshape(series.cos, [count, modes])
  const sn = reshape(series.sin, [count, modes])
  const mean = reshape(series.mean, [count, 1])
  if (typeof at === 'number') {
    const n = at
    if (!(Number.isInteger(n) && n > 2 * modes))
      throw new OmaiError(
        'value',
        `evaluateSeries: a grid of ${n} points cannot hold ${modes} modes (needs more than ${2 * modes})`,
      )
    const half = Math.floor(n / 2) + 1
    const pad = zeros([count, half - 1 - modes])
    const re = concat([mul(mean, n), mul(cs, n / 2), pad], 1)
    const im = concat([zeros([count, 1]), mul(sn, -n / 2), pad], 1)
    return reshape(irfft({ re, im }, n), [...batch, n]) as Tensor
  }
  const x = floats(at)
  const flat = reshape(x, [-1])
  const angle = mul(reshape(add(arange(0, modes), 1), [-1, 1]), mul(flat, 2 * Math.PI))
  const values = add(add(matmul(cs, cos(angle)), matmul(sn, sin(angle))), mean)
  return reshape(values, [...batch, ...x.shape]) as Tensor
}

/** Options of {@link fitPhysicsInformedMultiplier}. */
export interface PhysicsInformedMultiplierOptions {
  /** Solved pairs, a batch of inputs with their outputs at the final time (default none: the residual alone). */
  readonly train?: { readonly input: FourierSeries; readonly output: FourierSeries }
  /** Unsolved inputs on which the equation's residual is measured (default none: the data alone). */
  readonly virtual?: FourierSeries
  readonly diffusivity: number
  readonly time: number
  /** The number of time levels J of the multiplier m_k(t_j), t_j = j T / J. */
  readonly levels: number
  /** The weight of the residual term (0: the data alone). */
  readonly weight: number
  /** The ridge that pulls multipliers nothing identifies to 0 (default 1e-10). */
  readonly ridge?: number
}

/** The multipliers fitted by {@link fitPhysicsInformedMultiplier}. */
export interface PhysicsInformedMultiplier {
  /** The multiplier of each mode at the final time, `[K]`. */
  readonly final: Tensor
  /** The multiplier of each mode at every time level t_1..t_J, `[J, K]` (the last row is `final`). */
  readonly multipliers: Tensor
}

/**
 * The real space-time multiplier m_k(t_j) of each mode of the periodic heat equation, fitted from solved pairs and from the
 * residual of the equation, as one linear least-squares problem per mode. The loss of mode k is the misfit of m_k(T) on the
 * solved pairs, sum_i (m_k(T) a_ik - b_ik)^2 over the cosine and sine parts, plus weight times the energy of the unsolved
 * inputs in the mode times the backward-Euler residual of the equation summed over the levels, dt times
 * ((m_k(t_j) - m_k(t_{j-1})) / dt + D (2 pi k)^2 m_k(t_j))^2, with m_k(0) = 1. Its normal equations are tridiagonal in the
 * levels; all the modes are solved together. With data alone it is the least-squares multiplier on the pairs (and 0 for a
 * mode they never excite); with the residual alone it is the backward-Euler solution of the equation, so the data and the
 * physics can be used together or apart, which is what a physics-informed operator does.
 *
 * @param options - Pairs, unsolved inputs, the equation, the levels and the weights.
 * @returns The multipliers at the final time and at every level.
 * @throws OmaiError with code `shape` unless the series have the same number of modes, and `value` for no data and no inputs, a
 *   non-positive number of levels, time or diffusivity, a negative weight or ridge, and a singular mode when the ridge is zero.
 * @concept physics-informed-operator
 * @index function Physics-informed least-squares multiplier per Fourier mode for the periodic heat equation.
 * @example
 * ```ts
 * import { fitPhysicsInformedMultiplier, fourierSeries } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * // From the equation alone, with one level: m = 1 / (1 + D (2 pi k)^2 T), the backward-Euler step.
 * const virtual = fourierSeries([0], [[1, 1]], [[0, 0]])
 * const fit = fitPhysicsInformedMultiplier({ virtual, diffusivity: 0.01, time: 1, levels: 1, weight: 1 })
 * toFlat(fit.final).map((v) => Math.round(v * 1e6) / 1e6) // => [0.716957, 0.387727]
 * ```
 */
export function fitPhysicsInformedMultiplier(options: PhysicsInformedMultiplierOptions): PhysicsInformedMultiplier {
  const { train, virtual, diffusivity, time, levels: J, weight } = options
  const ridge = options.ridge ?? 1e-10
  if (train === undefined && virtual === undefined)
    throw new OmaiError('value', 'fitPhysicsInformedMultiplier: needs solved pairs, unsolved inputs or both')
  if (!(Number.isInteger(J) && J >= 1))
    throw new OmaiError('value', 'fitPhysicsInformedMultiplier: levels must be a positive integer')
  if (!(time > 0) || !(diffusivity > 0))
    throw new OmaiError('value', 'fitPhysicsInformedMultiplier: time and diffusivity must be positive')
  if (!(weight >= 0) || !(ridge >= 0))
    throw new OmaiError('value', 'fitPhysicsInformedMultiplier: weight and ridge must not be negative')
  const K = layout((train?.input ?? virtual) as FourierSeries).modes
  for (const s of [train?.input, train?.output, virtual])
    if (s !== undefined && layout(s).modes !== K)
      throw new OmaiError('shape', 'fitPhysicsInformedMultiplier: every series needs the same number of modes')
  const flatten = (s: FourierSeries): { c: Tensor; s: Tensor } => ({
    c: reshape(s.cos, [-1, K]) as Tensor,
    s: reshape(s.sin, [-1, K]) as Tensor,
  })
  let dataEnergy: Tensor = zeros([K])
  let dataCross: Tensor = zeros([K])
  if (train !== undefined) {
    const [a, b] = [flatten(train.input), flatten(train.output)]
    if (a.c.shape[0] !== b.c.shape[0])
      throw new OmaiError('shape', 'fitPhysicsInformedMultiplier: inputs and outputs differ in number')
    dataEnergy = sum(add(square(a.c), square(a.s)), 0) as Tensor
    dataCross = sum(add(mul(a.c, b.c), mul(a.s, b.s)), 0) as Tensor
  }
  let virtualEnergy: Tensor = zeros([K])
  if (virtual !== undefined) {
    const v = flatten(virtual)
    virtualEnergy = sum(add(square(v.c), square(v.s)), 0) as Tensor
  }
  const dt = time / J
  const rate = mul(square(mul(add(arange(0, K), 1), 2 * Math.PI)), diffusivity * dt)
  const c = add(rate, 1)
  const w = mul(virtualEnergy, weight / dt)
  const levelIndex = arange(0, J)
  const last = equal(levelIndex, J - 1)
  const first = equal(levelIndex, 0)
  const notLast = sub(1, last)
  const row = (v: TensorLike): Tensor => reshape(asFloat(asTensor(v)), [-1, 1]) as Tensor
  const diagonal = add(
    add(add(row(mul(w, mul(c, c))), ridge), mul(row(w), reshape(notLast, [1, -1]))),
    mul(row(dataEnergy), reshape(last, [1, -1])),
  ) as Tensor
  const neighbours = add(eye(J, J, 1), eye(J, J, -1)) as Tensor
  const matrix = add(
    mul(reshape(diagonal, [K, J, 1]), eye(J)),
    mul(reshape(mul(w, mul(c, -1)), [K, 1, 1]), neighbours),
  ) as Tensor
  const rhs = add(mul(row(mul(w, c)), reshape(first, [1, -1])), mul(row(dataCross), reshape(last, [1, -1]))) as Tensor
  const solved = reshape(solve(matrix, reshape(rhs, [K, J, 1])), [K, J]) as Tensor
  const multipliers = transpose(solved) as Tensor
  const final = reshape(sliceAxis(multipliers, 0, J - 1, J), [K]) as Tensor
  return { final, multipliers }
}

/**
 * The output series of a final-time multiplier applied to an input series: each mode is scaled by its multiplier and the
 * mean is carried unchanged (the multiplier of mode 0 of the heat equation is 1).
 *
 * @param final - The multiplier of each mode, `[K]`.
 * @param series - The input functions.
 * @returns The output functions.
 * @throws OmaiError with code `shape` unless the multiplier has one entry per mode.
 * @concept physics-informed-operator
 * @index function Apply a per-mode multiplier to Fourier series.
 * @example
 * ```ts
 * import { applyModeMultiplier, fourierSeries } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(applyModeMultiplier([0.5, 0], fourierSeries(1, [2, 3], [4, 5])).sin) // => [2, 0]
 * ```
 */
export function applyModeMultiplier(final: TensorLike, series: FourierSeries): FourierSeries {
  const m = reshape(floats(final), [-1]) as Tensor
  if (m.shape[0] !== layout(series).modes)
    throw new OmaiError('shape', `applyModeMultiplier: needs ${layout(series).modes} multipliers, got ${m.shape[0]}`)
  return { mean: series.mean, cos: mul(series.cos, m) as Tensor, sin: mul(series.sin, m) as Tensor }
}
