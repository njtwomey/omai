/**
 * Oblique rotations of factor loadings, where the rotated factors may correlate: promax (Hendrickson and White 1964, a
 * varimax rotation bent towards a sharpened copy of itself), and oblimin and geomin minimised by Jennrich's gradient
 * projection algorithm (Bernaards and Jennrich 2005), one step at a time. A rotation gives the pattern (the weights of
 * the factors in each feature), the structure (the correlations of features with factors) and the correlations between
 * the factors.
 */

import { OmaiError } from '../base/index.ts'
import { linalg } from '../numerics/index.ts'
import {
  abs,
  add,
  diagonal,
  div,
  exp,
  eye,
  log,
  matmul,
  mul,
  ones,
  pow,
  sqrt,
  sub,
  sum,
  type Tensor,
  tensor,
  toArray,
  transpose,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  onlyWhen,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  type Tracer,
  toleranceStop,
} from '../trace/index.ts'
import { rotateLoadings } from './probabilistic.ts'

/** The oblique rotations. */
export type ObliqueMethod = 'promax' | 'oblimin' | 'geomin'

/** How an oblique rotation is made. */
export interface ObliqueOptions {
  /** Promax's power: the target is `v |v|^(power - 1)` of the varimax loadings `v` (default 4, as R and SPSS). */
  readonly power?: number
  /** Oblimin's `gamma`: 0 is quartimin (default), 0.5 biquartimin. */
  readonly gamma?: number
  /** Geomin's `delta`, added to every squared loading (default 0.01). */
  readonly delta?: number
  /** Kaiser normalisation: rotate the rows scaled to unit length, then scale them back (default false). */
  readonly normalise?: boolean
  /** Stop when the projected gradient is below this (oblimin and geomin; default 1e-6). */
  readonly tol?: number
  /** The most steps (default 1000). */
  readonly maxIter?: number
}

/** The state of {@link obliqueRotationAlgorithm}. */
export interface ObliqueState {
  /** `[k, k]`: the pattern is the (normalised) loadings times this. */
  readonly rotation: number[][]
  /** The criterion being minimised (oblimin, geomin) or, for promax, the varimax criterion being maximised. */
  readonly criterion: number
  /** The Frobenius norm of the projected gradient (oblimin, geomin). */
  readonly gradientNorm: number
  /** The step length of the last line search (oblimin, geomin). */
  readonly stepSize: number
  /** Promax: sweeping towards the varimax solution, then bent towards the target. */
  readonly phase: 'gradient' | 'varimax' | 'target' | 'done'
  /** Promax: the target pattern, once made. */
  readonly target?: number[][]
  /** Promax: the sum of squared differences between the pattern and the target. */
  readonly targetError?: number
}

/** What {@link obliqueRotationAlgorithm} writes. */
export interface ObliqueChannels {
  readonly criterion: RealSteps
  readonly gradientNorm: RealSteps
  readonly stepSize: RealSteps
  readonly varimax: RealSteps
  readonly target: TensorSteps<'float64'>
  readonly targetError: RealSteps
  readonly rotation: TensorSteps<'float64'>
  readonly pattern: TensorSteps<'float64'>
  readonly factorCorrelation: TensorSteps<'float64'>
}

const GRADIENT = 'method oblimin or geomin'
const PROMAX = 'method promax'

/**
 * The channels of {@link obliqueRotationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { obliqueRotationChannels } from 'omai-engine/decomposition'
 * Object.keys(obliqueRotationChannels).length // => 9
 * ```
 */
export const obliqueRotationChannels: ChannelTable<ObliqueChannels> = {
  criterion: onlyWhen(GRADIENT, stepChannels.real('the simplicity criterion being minimised', 'lower')),
  gradientNorm: onlyWhen(GRADIENT, stepChannels.real('the norm of the projected gradient', 'lower')),
  stepSize: onlyWhen(GRADIENT, stepChannels.real('the step length the line search took')),
  varimax: onlyWhen(PROMAX, stepChannels.real('the varimax criterion of the orthogonal sweeps', 'higher')),
  target: onlyWhen(PROMAX, stepChannels.float64('the target pattern the rotation is bent towards', 'd', 'k')),
  targetError: onlyWhen(PROMAX, stepChannels.real('the sum of squared differences from the target', 'lower')),
  rotation: stepChannels.float64('the rotation: the pattern is the loadings times it', 'k', 'k'),
  pattern: stepChannels.float64('the rotated pattern loadings', 'd', 'k'),
  factorCorrelation: stepChannels.float64('the correlations between the factors', 'k', 'k'),
}

const matrix = (t: Tensor): number[][] => toArray(t) as number[][]

/** The rows of the loadings scaled to unit length (Kaiser), and the lengths to scale them back. */
function normalised(loadings: readonly (readonly number[])[], normalise: boolean): { a: Tensor; lengths: Tensor } {
  const d = loadings.length
  if (d === 0 || (loadings[0]?.length ?? 0) === 0) throw new OmaiError('shape', 'obliqueRotation: no loadings')
  const a = tensor(loadings.map((row) => [...row]))
  const lengths = normalise ? (tensor(loadings.map((row) => [Math.hypot(...row) || 1])) as Tensor) : ones([d, 1])
  return { a: div(a, lengths) as Tensor, lengths }
}

/** The correlations of the factors of a rotation `M` (pattern `A M`): `(M' M)^-1`. */
const correlationOf = (rotation: Tensor): Tensor => linalg.inv(matmul(transpose(rotation), rotation)) as Tensor

/** A criterion of the pattern and its gradient. */
type Criterion = (pattern: Tensor) => { value: number; gradient: Tensor }

/** Oblimin: `sum(L2 * (I - gamma C) L2 N) / 4`, `N` ones off the diagonal and `C` all `1/d`. */
const oblimin =
  (gamma: number): Criterion =>
  (l) => {
    const squares = mul(l, l) as Tensor
    const others = sub(sum(squares, 1, true), squares) as Tensor
    const x = gamma === 0 ? others : (sub(others, mul(gamma / (l.shape[0] as number), sum(others, 0, true))) as Tensor)
    return { value: ((sum(mul(squares, x)) as Tensor).data[0] as number) / 4, gradient: mul(l, x) as Tensor }
  }

/** Geomin (Yates 1987): the sum over features of the geometric mean of their squared loadings plus `delta`. */
const geomin =
  (delta: number): Criterion =>
  (l) => {
    const k = l.shape[1] as number
    const shifted = add(mul(l, l), delta) as Tensor
    // The geometric mean of each row, through the logarithms.
    const means = exp(div(sum(log(shifted), 1, true), k)) as Tensor
    return {
      value: (sum(means) as Tensor).data[0] as number,
      gradient: mul(div(mul(2 / k, l), shifted), means) as Tensor,
    }
  }

/**
 * An oblique rotation as a traced {@link Algorithm}. Oblimin and geomin take one gradient projection step at a time
 * (a line search along the gradient, the columns of `T` kept at unit length) until the projected gradient is below
 * `tol`. Promax makes one varimax sweep per step until the sweeps stop turning, then one step to the target.
 *
 * @param loadings - Unrotated loadings `[d, k]` (features by factors), `k >= 2`.
 * @param method - 'promax', 'oblimin' or 'geomin'.
 * @param options - The method's parameter, normalisation and tolerance.
 * @returns The algorithm.
 * @index algorithm Oblique factor rotation: promax, oblimin, geomin.
 * @example
 * ```ts
 * import { obliqueRotationAlgorithm } from 'omai-engine/decomposition'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const a = [[0.7, 0.3], [0.8, 0.4], [0.6, -0.5], [0.7, -0.4]]
 * runAlgorithm(obliqueRotationAlgorithm(a, 'oblimin'), { maxSteps: 500 }).status // => 'converged'
 * ```
 */
export function obliqueRotationAlgorithm(
  loadings: readonly (readonly number[])[],
  method: ObliqueMethod = 'oblimin',
  options: ObliqueOptions = {},
): Algorithm<ObliqueState, keyof ObliqueChannels> {
  const { a, lengths } = normalised(loadings, options.normalise === true)
  const k = a.shape[1] as number
  const d = a.shape[0] as number
  if (k < 2) throw new OmaiError('value', 'obliqueRotation: a rotation needs at least two factors')
  const power = options.power ?? 4
  const tol = options.tol ?? 1e-6
  if (!(power >= 1)) throw new OmaiError('value', 'obliqueRotation: power must be at least 1')
  const criterion = method === 'geomin' ? geomin(options.delta ?? 0.01) : oblimin(options.gamma ?? 0)
  const identity = matrix(eye(k) as Tensor)

  // Gradient projection: T has unit columns, the pattern is A T^-T, and the rotation reported is T^-T.
  const rotationOfT = (t: Tensor): Tensor => transpose(linalg.inv(t) as Tensor) as Tensor
  const at = (t: Tensor): { value: number; gradient: Tensor; rotation: Tensor } => {
    const inverse = linalg.inv(t) as Tensor
    const rotation = transpose(inverse) as Tensor
    const pattern = matmul(a, rotation) as Tensor
    const { value, gradient } = criterion(pattern)
    const g = mul(-1, transpose(matmul(matmul(transpose(pattern), gradient), inverse))) as Tensor
    return { value, gradient: g, rotation }
  }
  const projected = (t: Tensor, g: Tensor): Tensor => sub(g, mul(t, sum(mul(t, g), 0, true))) as Tensor
  const norm = (m: Tensor): number => Math.sqrt((sum(mul(m, m)) as Tensor).data[0] as number)
  const tOf = (rotation: number[][]): Tensor => transpose(linalg.inv(tensor(rotation)) as Tensor) as Tensor

  const gradientState = (t: Tensor, stepSize: number): ObliqueState => {
    const { value, gradient } = at(t)
    return {
      rotation: matrix(rotationOfT(t)),
      criterion: value,
      gradientNorm: norm(projected(t, gradient)),
      stepSize,
      phase: 'gradient',
    }
  }
  const gradientStep = (s: ObliqueState): ObliqueState => {
    const t = tOf(s.rotation)
    const { value, gradient } = at(t)
    const direction = projected(t, gradient)
    const length = norm(direction)
    let size = 2 * s.stepSize
    let next = t
    for (let trial = 0; trial < 11; trial++) {
      const x = sub(t, mul(size, direction)) as Tensor
      next = div(x, sqrt(sum(mul(x, x), 0, true))) as Tensor
      if (at(next).value < value - 0.5 * length ** 2 * size) break
      size /= 2
    }
    return gradientState(next, size)
  }

  // Promax: varimax sweeps, then a least-squares rotation to the sharpened target.
  const varimaxValue = (rotation: number[][]): number => {
    const squares = pow(matmul(a, tensor(rotation)) as Tensor, 2) as Tensor
    const centred = sub(squares, div(sum(squares, 0, true), d)) as Tensor
    return ((sum(mul(centred, centred)) as Tensor).data[0] as number) / d
  }
  const sweep = (s: ObliqueState): ObliqueState => {
    const current = matrix(matmul(a, tensor(s.rotation)) as Tensor)
    const turned = rotateLoadings(current, 'varimax', { algorithm: 'pairwise', maxIter: 1, returnDetails: true })
    const rotation = matrix(matmul(tensor(s.rotation), tensor(turned.rotation)) as Tensor)
    // A sweep that turns by nothing: every entry of its matrix is that of the identity.
    const moved = Math.max(
      ...matrix(abs(sub(tensor(turned.rotation), tensor(identity))) as Tensor).map((r) => Math.max(...r)),
    )
    return { ...s, rotation, criterion: varimaxValue(rotation), phase: moved < 1e-10 ? 'target' : 'varimax' }
  }
  const bend = (s: ObliqueState): ObliqueState => {
    const v = matmul(a, tensor(s.rotation)) as Tensor
    const target = mul(v, pow(abs(v), power - 1)) as Tensor
    const u = linalg.lstsq(v, target) as Tensor
    // Scale the columns so that the factors have unit variance.
    const variances = diagonal(linalg.inv(matmul(transpose(u), u)) as Tensor) as Tensor
    const rotation = matmul(tensor(s.rotation), mul(u, sqrt(variances)) as Tensor) as Tensor
    const miss = sub(matmul(a, rotation), target) as Tensor
    return {
      ...s,
      rotation: matrix(rotation),
      phase: 'done',
      target: matrix(target),
      targetError: (sum(mul(miss, miss)) as Tensor).data[0] as number,
    }
  }

  const observe = (s: ObliqueState): ObservationOf<ObliqueChannels> => {
    const rotation = tensor(s.rotation)
    const state = (value: Tensor) => ({ role: 'state' as const, value, shape: value.shape as number[] })
    const tensors = {
      rotation: state(rotation as Tensor),
      pattern: state(mul(matmul(a, rotation), lengths) as Tensor),
      factorCorrelation: state(correlationOf(rotation as Tensor)),
      ...(s.target === undefined ? {} : { target: state(tensor(s.target) as Tensor) }),
    }
    const metrics =
      method === 'promax'
        ? { varimax: s.criterion, ...(s.targetError === undefined ? {} : { targetError: s.targetError }) }
        : { criterion: s.criterion, gradientNorm: s.gradientNorm, stepSize: s.stepSize }
    return { metrics, tensors }
  }

  const tensors = {
    rotation: { role: 'state' as const, description: obliqueRotationChannels.rotation.description, shape: ['k', 'k'] },
    pattern: { role: 'state' as const, description: obliqueRotationChannels.pattern.description, shape: ['d', 'k'] },
    factorCorrelation: {
      role: 'state' as const,
      description: obliqueRotationChannels.factorCorrelation.description,
      shape: ['k', 'k'],
    },
  }
  return {
    name: `oblique-rotation-${method}`,
    config: {
      method,
      k,
      d,
      normalise: options.normalise === true,
      ...(method === 'promax' ? { power } : { tol }),
      ...(method === 'oblimin' ? { gamma: options.gamma ?? 0 } : {}),
      ...(method === 'geomin' ? { delta: options.delta ?? 0.01 } : {}),
    },
    schema:
      method === 'promax'
        ? channels({
            metrics: {
              varimax: {
                description: obliqueRotationChannels.varimax.description,
                direction: 'higher',
                quantity: 'objective',
              },
              targetError: { description: obliqueRotationChannels.targetError.description, direction: 'lower' },
            },
            tensors: {
              ...tensors,
              target: { role: 'state', description: obliqueRotationChannels.target.description, shape: ['d', 'k'] },
            },
          })
        : channels({
            metrics: {
              criterion: {
                description: obliqueRotationChannels.criterion.description,
                direction: 'lower',
                quantity: 'objective',
              },
              gradientNorm: {
                description: obliqueRotationChannels.gradientNorm.description,
                direction: 'lower',
                quantity: 'stationarity',
              },
              stepSize: { description: obliqueRotationChannels.stepSize.description },
            },
            tensors,
          }),
    init: () =>
      method === 'promax'
        ? { rotation: identity, criterion: varimaxValue(identity), gradientNorm: 0, stepSize: 0, phase: 'varimax' }
        : gradientState(eye(k) as Tensor, 1),
    step: (s) => (s.phase === 'gradient' ? gradientStep(s) : s.phase === 'varimax' ? sweep(s) : bend(s)),
    done: (s) =>
      divergedIfNotFinite(s.criterion) ??
      (s.phase === 'done' ? 'completed' : s.phase === 'gradient' && s.gradientNorm < tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the projected gradient is below the tolerance', s.gradientNorm, tol)
        : status === 'completed'
          ? 'the varimax solution was rotated to its target'
          : undefined,
    observe,
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ObliqueState,
  }
}

/** A finished oblique rotation. */
export interface ObliqueRotation {
  /** The pattern `[d, k]`: the weight of each factor in each feature; the input times `rotation`. */
  readonly pattern: number[][]
  /** The structure `[d, k]`: the covariance of each feature with each factor, `pattern * factorCorrelation`. */
  readonly structure: number[][]
  /** The correlations between the factors `[k, k]`, ones on the diagonal. */
  readonly factorCorrelation: number[][]
  /** `[k, k]`: the pattern is the loadings times this. */
  readonly rotation: number[][]
  /** The criterion reached: oblimin's or geomin's, or promax's sum of squared differences from its target. */
  readonly criterion: number
  /** Steps taken. */
  readonly iterations: number
  /** Whether the run met its stop (false: it ran out of `maxIter`). */
  readonly converged: boolean
}

/**
 * An oblique rotation of factor loadings, run to the end: the factors are allowed to correlate, which lets each feature
 * load on fewer of them than any orthogonal rotation can. The reconstruction is unchanged:
 * `pattern * factorCorrelation * pattern'` equals `loadings * loadings'`.
 *
 * @param loadings - Unrotated loadings `[d, k]` (features by factors), `k >= 2`.
 * @param method - 'promax', 'oblimin' (default; quartimin at `gamma` 0) or 'geomin'.
 * @param options - The method's parameter, normalisation, tolerance, the most steps, and a tracer for the steps.
 * @returns The pattern, structure, factor correlations, rotation and criterion.
 * @index function Oblique rotation of factor loadings, factors allowed to correlate.
 * @example
 * ```ts
 * import { obliqueRotation } from 'omai-engine/decomposition'
 * // Two groups of features whose axes are 60 degrees apart: promax and oblimin give each its own factor.
 * const a = [[0.8, 0], [0.6, 0], [0.4, 0.69282], [0.3, 0.519615]]
 * const r = obliqueRotation(a, 'oblimin')
 * Math.round(Math.abs(r.factorCorrelation[0]![1]!) * 100) / 100 // => 0.5
 * ```
 */
export function obliqueRotation(
  loadings: readonly (readonly number[])[],
  method: ObliqueMethod = 'oblimin',
  options: ObliqueOptions & { readonly tracer?: Tracer } = {},
): ObliqueRotation {
  const algorithm = obliqueRotationAlgorithm(loadings, method, options)
  const result = runAlgorithm(algorithm, {
    maxSteps: options.maxIter ?? 1000,
    ...(options.tracer === undefined ? {} : { tracer: options.tracer }),
  })
  const s = result.state
  const rotation = tensor(s.rotation)
  const { a, lengths } = normalised(loadings, options.normalise === true)
  const pattern = mul(matmul(a, rotation), lengths) as Tensor
  const factorCorrelation = correlationOf(rotation)
  return {
    pattern: matrix(pattern),
    structure: matrix(matmul(pattern, factorCorrelation) as Tensor),
    factorCorrelation: matrix(factorCorrelation),
    rotation: s.rotation,
    criterion: method === 'promax' ? (s.targetError ?? Number.NaN) : s.criterion,
    iterations: result.steps,
    converged: result.status === 'converged' || result.status === 'completed',
  }
}
