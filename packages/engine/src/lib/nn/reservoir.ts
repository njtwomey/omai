/**
 * Echo state networks (Jaeger 2001), reservoir computing: a recurrent network whose weights are random and fixed and
 * only a linear readout is trained. `reservoir` draws the recurrent matrix (rescaled to a chosen spectral radius, so the
 * state forgets its past: the echo state property) and the input weights; `reservoirStates` drives it with an input
 * sequence by the leaky tanh update; `esnFit` fits the readout from the features (1, input, state) by ridge regression
 * after a washout; `esnPredict` and `esnGenerate` read it out, the latter continuing past the data teacher-forced or
 * free-running on its own outputs.
 */

import { OmaiError } from '../base/index.ts'
import { eigvals, solve } from '../numerics/linalg/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import {
  add,
  asTensor,
  concat,
  eye,
  full,
  item,
  less,
  matmul,
  max,
  mul,
  reshape,
  sliceAxis,
  sqrt,
  square,
  squeeze,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  tanh,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type TraceTarget, traceFit } from '../trace/index.ts'
import { scan } from './functional/recurrent.ts'

/** Options of {@link reservoir}. */
export interface ReservoirOptions {
  /** The number of reservoir units N. */
  readonly units: number
  /** The spectral radius of the recurrent matrix (below 1 for the echo state property; 0.9 to 1.2 is typical). */
  readonly spectralRadius: number
  /** Leak rate in (0, 1]: the share of the new state taken at each step (default 1, no leak). */
  readonly leak?: number
  /** Scale of the input weights and bias in the drive (default 1). */
  readonly inputScale?: number
  /** Share of the recurrent weights that are non-zero, in (0, 1] (default 1, dense). */
  readonly density?: number
  /** The constant fed to the units besides the input, through its own input weight (default 1; 0 for none). */
  readonly bias?: number
  /** The number of input channels m (default 1). */
  readonly inputSize?: number
}

/** A fixed random reservoir. */
export interface Reservoir {
  readonly units: number
  readonly inputSize: number
  readonly leak: number
  readonly inputScale: number
  readonly bias: number
  /** Recurrent weights `[N, N]` at the requested spectral radius. */
  readonly w: Tensor
  /** Input weights `[N, 1 + m]` on `[bias, u]`, uniform in [-1, 1]. */
  readonly win: Tensor
}

/**
 * Draw a reservoir: Gaussian recurrent weights (a share `density` of them kept), rescaled so the largest modulus of their
 * eigenvalues is `spectralRadius`, and input weights uniform in [-1, 1] on the bias and the inputs.
 *
 * @param options - Units, spectral radius, leak, input scale, density, bias and input channels.
 * @param key - The random key; the same key gives the same reservoir.
 * @returns The reservoir.
 * @throws OmaiError with code `value` for a non-positive number of units, a negative spectral radius, a leak or density
 *   outside (0, 1], a non-positive input scale or number of channels, or when every weight is dropped.
 * @concept recurrent-networks
 * @index function A random recurrent reservoir at a chosen spectral radius, for an echo state network.
 * @example
 * ```ts
 * import { reservoir } from 'omai-engine/nn'
 * import { eigvals } from 'omai-engine/numerics/linalg'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const res = reservoir({ units: 4, spectralRadius: 0.9 }, key(0))
 * const { re, im } = eigvals(res.w)
 * Math.max(...toFlat(re).map((a, i) => Math.hypot(a, toFlat(im)[i] ?? 0))).toFixed(6) // => '0.900000'
 * ```
 */
export function reservoir(options: ReservoirOptions, key: Key): Reservoir {
  const { units, spectralRadius } = options
  const leak = options.leak ?? 1
  const inputScale = options.inputScale ?? 1
  const density = options.density ?? 1
  const inputSize = options.inputSize ?? 1
  if (!Number.isInteger(units) || units < 1)
    throw new OmaiError('value', `reservoir: units must be a positive integer, got ${units}`)
  if (!(spectralRadius >= 0))
    throw new OmaiError('value', `reservoir: spectralRadius must be non-negative, got ${spectralRadius}`)
  if (!(leak > 0 && leak <= 1)) throw new OmaiError('value', `reservoir: leak must be in (0, 1], got ${leak}`)
  if (!(density > 0 && density <= 1))
    throw new OmaiError('value', `reservoir: density must be in (0, 1], got ${density}`)
  if (!(inputScale > 0)) throw new OmaiError('value', `reservoir: inputScale must be positive, got ${inputScale}`)
  if (!Number.isInteger(inputSize) || inputSize < 1)
    throw new OmaiError('value', `reservoir: inputSize must be a positive integer, got ${inputSize}`)
  const dense = normal(foldIn(key, 0), [units, units])
  const kept = density === 1 ? dense : mul(dense, less(uniform(foldIn(key, 1), [units, units]), density))
  const { re, im } = eigvals(kept)
  const radius = item(max(sqrt(add(square(re), square(im)))))
  if (radius === 0)
    throw new OmaiError('value', 'reservoir: the recurrent matrix has spectral radius 0; raise density or units')
  return {
    units,
    inputSize,
    leak,
    inputScale,
    bias: options.bias ?? 1,
    w: mul(kept, spectralRadius / radius) as Tensor,
    win: sub(mul(uniform(foldIn(key, 2), [units, 1 + inputSize]), 2), 1) as Tensor,
  }
}

// The inputs as [T, m].
function inputRows(res: Reservoir, inputs: TensorLike, who: string): Value {
  const u = asTensor(inputs) as Value
  const rows = u.shape.length === 1 ? reshape(u, [u.shape[0] ?? 0, 1]) : u
  if (rows.shape.length !== 2 || rows.shape[1] !== res.inputSize)
    throw new OmaiError('shape', `${who}: inputs must be [T] or [T, ${res.inputSize}], got [${u.shape.join(', ')}]`)
  return rows
}

// The drive of the input part, sigma Win [bias, u_t] for every step: [T, N].
const inputDrive = (res: Reservoir, u: Value): Value =>
  mul(matmul(concat([full([u.shape[0] ?? 0, 1], res.bias), u], 1), transpose(res.win)), res.inputScale)

// One leaky update x' = (1 - a) x + a tanh(drive + W x).
const leakyStep = (res: Reservoir, x: Value, drive: Value): Value =>
  add(mul(x, 1 - res.leak), mul(tanh(add(drive, matmul(res.w, x))), res.leak))

/**
 * The reservoir states for an input sequence: the leaky update `x' = (1 - a) x + a tanh(s W_in [b, u] + W x)` from `x0`
 * (zero by default), one state per input.
 *
 * @param res - The reservoir.
 * @param inputs - Inputs `[T, m]` (or `[T]` for one channel).
 * @param x0 - The state before the first input `[N]` (default zeros).
 * @returns The states `[T, N]`.
 * @throws OmaiError with code `shape` when the inputs do not match the reservoir's channels or `x0` is not `[N]`.
 * @concept recurrent-networks
 * @index function The leaky tanh state trajectory of a reservoir driven by an input sequence.
 * @example
 * ```ts
 * import { reservoir, reservoirStates } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { zeros } from 'omai-engine/tensor'
 * reservoirStates(reservoir({ units: 5, spectralRadius: 0.9 }, key(0)), zeros([7])).shape // => [7, 5]
 * ```
 */
export function reservoirStates(res: Reservoir, inputs: TensorLike, x0?: Value): Value {
  const u = inputRows(res, inputs, 'reservoirStates')
  const start = x0 ?? zeros([res.units])
  if (start.shape.length !== 1 || start.shape[0] !== res.units)
    throw new OmaiError('shape', `reservoirStates: x0 must be [${res.units}], got [${start.shape.join(', ')}]`)
  return scan(
    (x, drive) => {
      const next = leakyStep(res, x, drive)
      return [next, next]
    },
    start,
    inputDrive(res, u),
  ).ys
}

/** A fitted echo state network: the reservoir, the readout and where the data left off. */
export interface EsnModel {
  readonly reservoir: Reservoir
  /** The readout weights `[1 + m + N, k]` on the features `[1, u, x]`. */
  readonly weights: Tensor
  /** The output size k. */
  readonly outputSize: number
  /** The reservoir state after the last training input `[N]`. */
  readonly state: Tensor
  /** The last training target `[k]`: where a generation starts (the value that follows the last input). */
  readonly last: Tensor
}

/** Options of {@link esnFit}. */
export interface EsnFitOptions extends TraceTarget {
  /** Initial steps whose states are driven but not fitted (default 0). */
  readonly washout?: number
  /** The ridge penalty on the readout weights (default 1e-6). */
  readonly ridge?: number
}

const features = (u: Value, x: Value): Value => concat([full([u.shape[0] ?? 0, 1], 1), u, x], 1)

// The fit of `esnFit`: the states, the features and the ridge solve.
function ridgeReadout(res: Reservoir, inputs: TensorLike, targets: TensorLike, options: EsnFitOptions): EsnModel {
  const washout = options.washout ?? 0
  const ridge = options.ridge ?? 1e-6
  if (!(ridge >= 0)) throw new OmaiError('value', `esnFit: ridge must be non-negative, got ${ridge}`)
  const u = inputRows(res, inputs, 'esnFit')
  const y0 = asTensor(targets) as Value
  const y = y0.shape.length === 1 ? reshape(y0, [y0.shape[0] ?? 0, 1]) : y0
  const T = u.shape[0] ?? 0
  if (y.shape.length !== 2 || (y.shape[0] ?? 0) !== T)
    throw new OmaiError('shape', `esnFit: ${T} inputs and targets of shape [${y0.shape.join(', ')}]`)
  if (!Number.isInteger(washout) || washout < 0 || washout >= T)
    throw new OmaiError('value', `esnFit: washout must be an integer in [0, ${T}), got ${washout}`)
  const states = reservoirStates(res, u)
  const z = features(sliceAxis(u, 0, washout, T), sliceAxis(states, 0, washout, T))
  // The ridge normal equations (Z'Z + ridge I) W = Z'Y; `ridgeSolve` of kernel-methods is the same solve, which nn cannot import.
  const zt = transpose(z)
  const gram = add(matmul(zt, z), mul(eye(z.shape[1] ?? 0), ridge))
  return {
    reservoir: res,
    weights: solve(gram, matmul(zt, sliceAxis(y, 0, washout, T))) as Tensor,
    outputSize: y.shape[1] ?? 1,
    state: squeeze(sliceAxis(states, 0, T - 1, T), 0) as Tensor,
    last: squeeze(sliceAxis(y, 0, T - 1, T), 0) as Tensor,
  }
}

/**
 * Fit an echo state network: drive the reservoir with the inputs from zero, drop the washout, and fit the readout on the
 * features `[1, u_t, x_t]` to the targets by ridge regression, `(Z'Z + ridge I)^-1 Z'y`, with every weight penalised.
 *
 * @param res - The reservoir.
 * @param inputs - Inputs `[T, m]` (or `[T]`).
 * @param targets - Targets `[T, k]` (or `[T]`): for a forecast, the input one step ahead.
 * @param options - `washout` and `ridge`.
 * @returns The model.
 * @throws OmaiError with code `shape` when inputs and targets differ in length, and `value` for a washout that leaves no
 *   rows or a negative ridge.
 * @concept recurrent-networks
 * @index estimator Echo state network: a fixed random reservoir with a ridge-regression readout.
 * @example
 * ```ts
 * import { esnFit, esnPredict, reservoir } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { arange, mul, sin, sliceAxis } from 'omai-engine/tensor'
 * const series = sin(mul(arange(0, 81), 0.3))
 * // The next value from the present one: inputs are the series, targets the series one step on.
 * const model = esnFit(reservoir({ units: 20, spectralRadius: 0.9 }, key(0)), sliceAxis(series, 0, 0, 80), sliceAxis(series, 0, 1, 81), { washout: 5 })
 * model.outputSize // => 1
 * ```
 */
export function esnFit(res: Reservoir, inputs: TensorLike, targets: TensorLike, options: EsnFitOptions = {}): EsnModel {
  return traceFit('esn', options, () => ridgeReadout(res, inputs, targets, options))
}

/**
 * The readout of a model over an input sequence, teacher forced: drive the reservoir from zero with the inputs and apply
 * the readout to each `[1, u_t, x_t]`.
 *
 * @param model - A fitted model.
 * @param inputs - Inputs `[T, m]` (or `[T]`).
 * @returns The predictions `[T, k]`.
 * @throws OmaiError with code `shape` for inputs that do not match the reservoir.
 * @concept recurrent-networks
 * @index function Teacher-forced readout of an echo state network.
 * @example
 * ```ts
 * import { esnFit, esnPredict, reservoir } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { arange } from 'omai-engine/tensor'
 * const inputs = arange(0, 30)
 * const model = esnFit(reservoir({ units: 6, spectralRadius: 0.5 }, key(0)), inputs, inputs, { washout: 5 })
 * esnPredict(model, inputs).shape // => [30, 1]
 * ```
 */
export function esnPredict(model: EsnModel, inputs: TensorLike): Value {
  const u = inputRows(model.reservoir, inputs, 'esnPredict')
  return matmul(features(u, reservoirStates(model.reservoir, u)), model.weights)
}

/** Options of {@link esnGenerate}. */
export interface EsnGenerateOptions {
  /** The true values that follow each prediction `[steps, m]`, fed as the next input; omitted, the network runs free. */
  readonly teacher?: TensorLike
}

/**
 * Continue past the training data: the first input is the last training target, each step updates the reservoir and
 * reads out a prediction, and the next input is the teacher's true value (teacher forced) or the prediction itself (free
 * running, which needs as many outputs as input channels).
 *
 * @param model - A fitted model.
 * @param steps - The number of predictions.
 * @param options - `teacher`.
 * @returns The predictions `[steps, k]`.
 * @throws OmaiError with code `shape` for a teacher of the wrong shape or free running with `k` different from the input
 *   channels, and `value` for a non-positive number of steps.
 * @concept recurrent-networks
 * @index function Run a fitted echo state network on past the data, teacher forced or free running.
 * @example
 * ```ts
 * import { esnFit, esnGenerate, reservoir } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { arange } from 'omai-engine/tensor'
 * const series = arange(0, 40)
 * const model = esnFit(reservoir({ units: 8, spectralRadius: 0.5 }, key(0)), series, series, { washout: 5 })
 * esnGenerate(model, 5).shape // => [5, 1]
 * ```
 */
export function esnGenerate(model: EsnModel, steps: number, options: EsnGenerateOptions = {}): Value {
  const res = model.reservoir
  if (!Number.isInteger(steps) || steps < 1)
    throw new OmaiError('value', `esnGenerate: steps must be a positive integer, got ${steps}`)
  const teacher = options.teacher === undefined ? undefined : (asTensor(options.teacher) as Value)
  const rows = teacher === undefined ? undefined : inputRows(res, teacher, 'esnGenerate')
  if (rows !== undefined && (rows.shape[0] ?? 0) < steps - 1)
    throw new OmaiError('shape', `esnGenerate: the teacher has ${rows.shape[0]} rows, need at least ${steps - 1}`)
  if (rows === undefined && model.outputSize !== res.inputSize)
    throw new OmaiError(
      'shape',
      `esnGenerate: free running feeds ${model.outputSize} outputs to ${res.inputSize} input channels`,
    )
  let u: Value = reshape(model.last, [1, res.inputSize])
  let x: Value = model.state
  const out: Value[] = []
  for (let k = 0; k < steps; k++) {
    x = leakyStep(res, x, reshape(inputDrive(res, u), [res.units]))
    const y = reshape(matmul(features(u, reshape(x, [1, res.units])), model.weights), [model.outputSize])
    out.push(y)
    u =
      rows === undefined
        ? reshape(y, [1, res.inputSize])
        : sliceAxis(rows, 0, Math.min(k, (rows.shape[0] ?? 1) - 1), Math.min(k, (rows.shape[0] ?? 1) - 1) + 1)
  }
  return stack(out, 0)
}
