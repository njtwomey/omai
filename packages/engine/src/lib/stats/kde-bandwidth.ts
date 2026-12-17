/**
 * The bandwidth of a Gaussian kernel density estimate in any number of dimensions by leave-one-out likelihood: the kernel
 * covariance is the data covariance times the factor squared, and the factor is the one under which each row is best
 * predicted by all the others. The search is a stepped algorithm, a scan of factors on a log scale around Scott's rule
 * and then a golden-section refinement, and it shows the density every row is given at the best factor so far.
 */

import { OmaiError } from '../base/index.ts'
import { cdist } from '../numerics/geometry/index.ts'
import { cholesky, solveTriangular } from '../numerics/linalg/index.ts'
import {
  asTensor,
  diagonal,
  expandDims,
  eye,
  isfinite,
  item,
  log,
  logsumexp,
  matmul,
  mean,
  min,
  mul,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'

/** How the factor is chosen: searched for by likelihood, taken from a rule of thumb, or given. */
export type KdeBandwidthRule = 'cv-likelihood' | 'scott' | 'silverman' | number

/** The training rows of a kernel density estimate, turned so that a kernel of the data's shape is round. */
export interface KdeRows {
  /** The rows times the inverse Cholesky factor of their covariance, `[n, d]`. */
  readonly points: Tensor
  /** Maps a row to the same coordinates: `row @ transform`, `[d, d]`. */
  readonly transform: Tensor
  /** Half the log determinant of the data covariance. */
  readonly halfLogDet: number
  readonly n: number
  readonly d: number
}

/** The values as a matrix of rows; a vector is one variable. */
function matrixOf(who: string, x: TensorLike): Tensor<'float64'> {
  const t = asTensor(x, 'float64')
  if (t.shape.length < 1 || t.shape.length > 2) throw new OmaiError('shape', `${who}: rows must be [n] or [n, d]`)
  return (t.shape.length === 1 ? expandDims(t, 1) : t) as Tensor<'float64'>
}

/**
 * The rows in the coordinates where their covariance is the identity.
 *
 * @param x - The rows `[n, d]`, or `[n]` for one variable.
 * @returns The rows and the map to them.
 * @throws OmaiError with code `singular` when the data covariance is singular.
 * @example
 * ```ts
 * import { kdeRows } from 'omai-engine/stats'
 * kdeRows([[0, 0], [2, 0], [0, 1], [2, 1]]).d // => 2
 * ```
 */
export function kdeRows(x: TensorLike): KdeRows {
  const data = matrixOf('kdeRows', x)
  const [n = 0, d = 0] = data.shape
  if (n < 2 || d < 1) throw new OmaiError('value', 'kdeRows: needs at least two rows')
  const centred = sub(data, mean(data, 0)) as Tensor
  const covariance = mul(matmul(swapaxes(centred, 0, 1), centred), 1 / (n - 1)) as Tensor
  let factor: Tensor
  try {
    factor = cholesky(covariance) as Tensor
  } catch {
    throw new OmaiError('singular', 'kdeRows: the data covariance is singular')
  }
  const spread = diagonal(factor) as Tensor
  if (!((item(min(spread)) as number) > 0)) throw new OmaiError('singular', 'kdeRows: the data covariance is singular')
  const transform = swapaxes(solveTriangular(factor, eye(d), { lower: true }) as Tensor, 0, 1) as Tensor
  return {
    points: matmul(data, transform) as Tensor,
    transform,
    halfLogDet: item(sum(log(spread))) as number,
    n,
    d,
  }
}

/** The log of the normaliser of one kernel at `factor`. */
const logNorm = (rows: KdeRows, factor: number): number =>
  (rows.d / 2) * Math.log(2 * Math.PI) + rows.d * Math.log(factor) + rows.halfLogDet

/** What a kernel density estimate says of some points: the log density and each row's share of it. */
export interface KdeQuery {
  /** The log density at each point `[m]`. */
  readonly logDensity: Tensor
  /** The exponent of each row's kernel at each point `[m, n]`, before the normaliser. */
  readonly exponents: Tensor
}

/**
 * The log density of a Gaussian kernel estimate at some points, with the exponent of every row's kernel there.
 *
 * @param rows - The training rows, from {@link kdeRows}.
 * @param points - The points `[m, d]` (`[m]` for one variable).
 * @param factor - The bandwidth factor.
 * @returns The log densities and the exponents.
 * @example
 * ```ts
 * import { kdeLogDensity, kdeRows } from 'omai-engine/stats'
 * import { toArray } from 'omai-engine/tensor'
 * const log = kdeLogDensity(kdeRows([-1, 0, 1]), [0], 1).logDensity
 * // Unit kernels at -1, 0 and 1: the mean of the three normal densities at 0.
 * Number((toArray(log) as number[])[0]?.toFixed(4)) // => -1.2232
 * ```
 */
export function kdeLogDensity(rows: KdeRows, points: TensorLike, factor: number): KdeQuery {
  const q = matrixOf('kdeLogDensity', points)
  if (q.shape[1] !== rows.d) throw new OmaiError('shape', `kdeLogDensity: points must have ${rows.d} columns`)
  const at = matmul(q, rows.transform) as Tensor
  const exponents = mul(cdist(at, rows.points, 'sqeuclidean') as Tensor, -0.5 / factor ** 2) as Tensor
  const logDensity = sub(logsumexp(exponents, 1) as Tensor, Math.log(rows.n) + logNorm(rows, factor)) as Tensor
  return { logDensity, exponents }
}

/** The squared distances between the rows, with each row's distance to itself left infinite. */
function others(rows: KdeRows): Tensor {
  const squared = cdist(rows.points, rows.points, 'sqeuclidean') as Tensor
  return where(eye(rows.n), Number.POSITIVE_INFINITY, squared) as Tensor
}

function leaveOneOut(rows: KdeRows, squared: Tensor, factor: number): Tensor {
  const exponents = mul(squared, -0.5 / factor ** 2) as Tensor
  return sub(logsumexp(exponents, 1) as Tensor, Math.log(rows.n - 1) + logNorm(rows, factor)) as Tensor
}

/**
 * The log density each row is given by the kernels of all the other rows: what it is worth to the fit when it has not
 * been seen.
 *
 * @param rows - The training rows, from {@link kdeRows}.
 * @param factor - The bandwidth factor.
 * @returns The leave-one-out log densities `[n]`.
 * @example
 * ```ts
 * import { kdeLeaveOneOut, kdeRows } from 'omai-engine/stats'
 * import { toArray } from 'omai-engine/tensor'
 * const loo = toArray(kdeLeaveOneOut(kdeRows([0, 0.1, 5]), 1)) as number[]
 * loo.indexOf(Math.min(...loo)) // => 2
 * ```
 */
export function kdeLeaveOneOut(rows: KdeRows, factor: number): Tensor {
  return leaveOneOut(rows, others(rows), factor)
}

/** The state of {@link kdeBandwidthAlgorithm}. */
export interface KdeBandwidthState {
  readonly phase: 'scan' | 'refine' | 'given' | 'done'
  /** Steps taken. */
  readonly t: number
  /** The bracket of the log factor the refinement is narrowing. */
  readonly lower: number
  readonly upper: number
  /** The two interior points of the golden section and their criteria. */
  readonly inner: readonly number[]
  readonly values: readonly number[]
  /** The best factor so far and its summed leave-one-out log likelihood. */
  readonly factor: number
  readonly criterion: number
  /** The factor tried in the last step. */
  readonly tried: number
  /** The leave-one-out log density of each row at the best factor `[n]` (empty before the first step). */
  readonly logDensity: Tensor
}

/** What {@link kdeBandwidthAlgorithm} records at every step. */
export interface KdeBandwidthChannels {
  readonly tried: RealSteps
  readonly factor: RealSteps
  readonly criterion: RealSteps
  readonly change: RealSteps
  readonly logDensity: TensorSteps
}

/** The channels of {@link kdeBandwidthAlgorithm}, for `observedRun`. */
export const kdeBandwidthChannels: ChannelTable<KdeBandwidthChannels> = {
  tried: stepChannels.real('the bandwidth factor tried'),
  factor: stepChannels.real('the best bandwidth factor so far'),
  criterion: stepChannels.real('the leave-one-out log likelihood at the best factor', 'higher'),
  change: stepChannels.real('the width of the search, in log factor', 'lower'),
  logDensity: stepChannels.float64('the leave-one-out log density of each row at the best factor', 'rows'),
}

/** The options of {@link kdeBandwidthAlgorithm}. */
export interface KdeBandwidthOptions {
  /** How the factor is chosen (default `'cv-likelihood'`); a rule or a number is evaluated in one step. */
  readonly bandwidth?: KdeBandwidthRule
  /** Stop when the log factor is bracketed this tightly (default 1e-4). */
  readonly tol?: number
}

/** Whether no factor has been tried yet. */
const unstarted = (s: KdeBandwidthState): boolean => s.logDensity.shape[0] === 0

const SCAN = 21
const GOLDEN = (Math.sqrt(5) - 1) / 2

/**
 * The search for the bandwidth of a Gaussian kernel density estimate by leave-one-out likelihood, as a stepped
 * {@link Algorithm}: 21 factors from a tenth of Scott's rule to ten times it, one a step, then golden section between the
 * neighbours of the best.
 *
 * @param x - The rows `[n, d]`, or `[n]`.
 * @param options - The rule and the tolerance.
 * @returns The algorithm; the state's `factor` is the bandwidth factor.
 * @index algorithm Kernel bandwidth by leave-one-out likelihood, in any dimension.
 * @example
 * ```ts
 * import { kdeBandwidthAlgorithm } from 'omai-engine/stats'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0, 0.1], [0.3, 0.2], [1, 1.2], [1.1, 0.9], [2, 2.2], [2.3, 1.9], [3, 3.1], [3.2, 2.8]]
 * const { state } = runAlgorithm(kdeBandwidthAlgorithm(x), { maxSteps: 100 })
 * state.factor > 0.1 && state.factor < 1 // => true
 * ```
 */
export function kdeBandwidthAlgorithm(
  x: TensorLike,
  options: KdeBandwidthOptions = {},
): Algorithm<KdeBandwidthState, keyof KdeBandwidthChannels> {
  const rule = options.bandwidth ?? 'cv-likelihood'
  const tol = options.tol ?? 1e-4
  if (typeof rule === 'number' ? !(rule > 0) : !['cv-likelihood', 'scott', 'silverman'].includes(rule))
    throw new OmaiError('value', 'kdeBandwidth: the bandwidth must be a positive factor, a rule or cv-likelihood')
  if (!(tol > 0)) throw new OmaiError('value', 'kdeBandwidth: tol must be positive')
  const rows = kdeRows(x)
  const squared = others(rows)
  const scott = rows.n ** (-1 / (rows.d + 4))
  const silverman = ((rows.n * (rows.d + 2)) / 4) ** (-1 / (rows.d + 4))
  const low = Math.log(scott / 10)
  const spacing = (2 * Math.LN10) / (SCAN - 1)
  const evaluate = (logFactor: number): { readonly criterion: number; readonly logDensity: Tensor } => {
    const density = leaveOneOut(rows, squared, Math.exp(logFactor))
    const criterion = item(sum(density))
    return {
      // A kernel too narrow to reach any neighbour gives a row no density at all.
      criterion: Number.isFinite(criterion) ? criterion : -Number.MAX_VALUE,
      logDensity: where(isfinite(density), density, -Number.MAX_VALUE) as Tensor,
    }
  }
  const best = (s: KdeBandwidthState, logFactor: number): KdeBandwidthState & { readonly value: number } => {
    const at = evaluate(logFactor)
    const better = unstarted(s) || at.criterion > s.criterion
    return {
      ...s,
      t: s.t + 1,
      tried: Math.exp(logFactor),
      factor: better ? Math.exp(logFactor) : s.factor,
      criterion: better ? at.criterion : s.criterion,
      logDensity: better ? at.logDensity : s.logDensity,
      value: at.criterion,
    }
  }
  return {
    name: 'kde-bandwidth',
    config: { bandwidth: rule, tol },
    schema: channels({
      metrics: {
        tried: { description: kdeBandwidthChannels.tried.description },
        factor: { description: kdeBandwidthChannels.factor.description },
        criterion: {
          description: kdeBandwidthChannels.criterion.description,
          direction: 'higher',
          quantity: 'objective',
        },
        change: { description: kdeBandwidthChannels.change.description, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        logDensity: { role: 'state', description: kdeBandwidthChannels.logDensity.description, shape: ['rows'] },
      },
    }),
    init: () => ({
      phase: rule === 'cv-likelihood' ? 'scan' : 'given',
      t: 0,
      lower: low,
      upper: low + 2 * Math.LN10,
      inner: [],
      values: [],
      factor: typeof rule === 'number' ? rule : rule === 'silverman' ? silverman : scott,
      criterion: 0,
      tried: 0,
      logDensity: zeros([0]) as Tensor,
    }),
    step: (s) => {
      if (s.phase === 'given') {
        const { value: _, ...next } = best(s, Math.log(s.factor))
        return { ...next, phase: 'done', lower: Math.log(s.factor), upper: Math.log(s.factor) }
      }
      if (s.phase === 'scan') {
        const { value: _, ...next } = best(s, low + s.t * spacing)
        if (next.t < SCAN) return next
        const centre = Math.log(next.factor)
        const lower = centre - spacing
        const upper = centre + spacing
        return { ...next, phase: 'refine', lower, upper, inner: [upper - GOLDEN * 2 * spacing], values: [] }
      }
      // Golden section: two interior points; one of them is already known after the first two steps.
      if (s.values.length < 2) {
        const point = s.values.length === 0 ? (s.inner[0] as number) : s.lower + GOLDEN * (s.upper - s.lower)
        const { value, ...next } = best(s, point)
        return {
          ...next,
          inner: s.values.length === 0 ? [point] : [s.inner[0] as number, point],
          values: [...s.values, value],
        }
      }
      const [a, b] = s.inner as [number, number]
      const [fa, fb] = s.values as [number, number]
      const left = fa > fb
      const lower = left ? s.lower : a
      const upper = left ? b : s.upper
      const point = left ? upper - GOLDEN * (upper - lower) : lower + GOLDEN * (upper - lower)
      const { value, ...next } = best(s, point)
      return {
        ...next,
        lower,
        upper,
        inner: left ? [point, a] : [b, point],
        values: left ? [value, fa] : [fb, value],
        phase: upper - lower <= tol ? 'done' : 'refine',
      }
    },
    done: (s) => (s.phase === 'done' ? 'converged' : divergedIfNotFinite(unstarted(s) ? 0 : s.criterion)),
    reason: (s) =>
      rule === 'cv-likelihood'
        ? `the log factor is bracketed within ${(s.upper - s.lower).toExponential(1)}`
        : 'the factor was given by its rule',
    observe: (s): ObservationOf<KdeBandwidthChannels> =>
      unstarted(s)
        ? {}
        : {
            metrics: { tried: s.tried, factor: s.factor, criterion: s.criterion, change: s.upper - s.lower },
            tensors: { logDensity: { role: 'state', value: s.logDensity, shape: [rows.n] } },
          },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as KdeBandwidthState,
  }
}
