/**
 * Robust linear regression by M-estimation (statsmodels' `RLM`): iteratively reweighted least squares with a robust norm
 * (Huber, Tukey's biweight, Hampel's three-part function, Andrews' wave, Cauchy), a scale re-estimated from the
 * residuals at every step (the median of the absolute residuals over 0.6745, as statsmodels, Huber's proposal 2, or a value given), and a start
 * from least squares, the least-absolute-deviation line or coefficients of the caller's. The redescending norms (Tukey,
 * Hampel, Andrews) give weight zero to gross outliers, so which rows were rejected is part of the answer: every step
 * logs its weights.
 */

import { OmaiError } from '../base/index.ts'
import { type LearnData, observable, type RegressorAnswers } from '../learn/index.ts'
import { ndtr } from '../numerics/special/index.ts'
import { choice, dict, real } from '../space/index.ts'
import { median, medianAbsoluteDeviation } from '../stats/index.ts'
import { item } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  toleranceStop,
} from '../trace/index.ts'
import { affineChain } from './_chains.ts'
import { type AffineVerbs, affineVerbs } from './_verbs.ts'
import {
  LINEAR_PREDICT,
  type LinearEstimator,
  type LinearPredictChannels,
  ROBUST_FIT,
  type RobustFitChannels,
} from './channels.ts'
import { type Design, designOf, designPredictor, matrixTensor, vectorTensor } from './design.ts'
import { quantileRegression } from './robust.ts'
import { leastSquaresSolve } from './solvers.ts'

/** The norms of {@link robustLinearModel}. */
export type RobustLinearNorm = 'huber' | 'tukey' | 'hampel' | 'andrews' | 'cauchy'

/**
 * The tuning constant of each norm that gives about 95% efficiency at the normal model (statsmodels' defaults); for
 * Hampel it is the outer limit, with the two inner knots at a half and a quarter of it.
 */
export const robustNormDefaults: Readonly<Record<RobustLinearNorm, number>> = {
  huber: 1.345,
  tukey: 4.685,
  hampel: 8,
  andrews: 1.339,
  cauchy: 2.3849,
}

/**
 * The IRLS weight `psi(u) / u` of a robust norm at a scaled residual `u`: 1 where the norm is quadratic, falling toward
 * 0 (for the redescending norms, exactly 0 beyond a cut-off) as the residual grows.
 *
 * @param norm - The norm.
 * @param u - The residual divided by the scale.
 * @param c - The tuning constant (default {@link robustNormDefaults}).
 * @returns The weight in [0, 1].
 * @index function IRLS weight of a robust norm at a scaled residual.
 * @example
 * ```ts
 * import { robustWeight } from 'omai-engine/linear'
 * robustWeight('tukey', 0) // => 1
 * robustWeight('tukey', 5) // => 0
 * robustWeight('huber', 2.69, 1.345) // => 0.5
 * ```
 */
export function robustWeight(norm: RobustLinearNorm, u: number, c: number = robustNormDefaults[norm]): number {
  const a = Math.abs(u)
  switch (norm) {
    case 'huber':
      return a <= c ? 1 : c / a
    case 'tukey': {
      if (a > c) return 0
      const t = 1 - (a / c) ** 2
      return t * t
    }
    case 'hampel': {
      const lo = c / 4
      const mid = c / 2
      if (a <= lo) return 1
      if (a <= mid) return lo / a
      if (a <= c) return (lo * (c - a)) / ((c - mid) * a)
      return 0
    }
    case 'andrews': {
      if (a > Math.PI * c) return 0
      const z = a / c
      return z < 1e-8 ? 1 : Math.sin(z) / z
    }
    case 'cauchy':
      return 1 / (1 + (a / c) ** 2)
  }
}

/**
 * The loss `rho(u)` of a robust norm at a scaled residual `u`: the integral of `u * robustWeight(u)` from 0, which the
 * M-estimate minimises the sum of over the rows.
 *
 * @param norm - The norm.
 * @param u - The residual divided by the scale.
 * @param c - The tuning constant (default {@link robustNormDefaults}).
 * @returns The loss, at least 0.
 * @example
 * ```ts
 * import { robustRho } from 'omai-engine/linear'
 * robustRho('huber', 1, 2) // => 0.5
 * robustRho('huber', 3, 2) // => 4
 * robustRho('tukey', 100, 6) // => 6
 * ```
 */
export function robustRho(norm: RobustLinearNorm, u: number, c: number = robustNormDefaults[norm]): number {
  const a = Math.abs(u)
  switch (norm) {
    case 'huber':
      return a <= c ? (a * a) / 2 : c * a - (c * c) / 2
    case 'tukey': {
      const t = Math.max(0, 1 - (a / c) ** 2)
      return ((c * c) / 6) * (1 - t ** 3)
    }
    case 'hampel': {
      const lo = c / 4
      const mid = c / 2
      if (a <= lo) return (a * a) / 2
      if (a <= mid) return lo * a - (lo * lo) / 2
      const rest = Math.max(0, (c - a) / (c - mid))
      return lo * mid - (lo * lo) / 2 + ((lo * (c - mid)) / 2) * (1 - rest * rest)
    }
    case 'andrews':
      return c * c * (1 - Math.cos(Math.min(a / c, Math.PI)))
    case 'cauchy':
      return ((c * c) / 2) * Math.log1p((a / c) ** 2)
  }
}

/** The scale estimators of {@link robustLinearModel}. */
export type RobustLinearScale = 'mad' | 'fixed' | 'huber2'

/** Options of {@link robustLinearAlgorithm}. */
export interface RobustLinearOptions {
  readonly norm?: RobustLinearNorm
  /** The tuning constant (default {@link robustNormDefaults}). */
  readonly c?: number
  /** How the scale is estimated at every step (default `'mad'`: the median absolute residual over 0.6745). */
  readonly scale?: RobustLinearScale
  /** The scale when `scale` is `'fixed'`. */
  readonly scaleValue?: number
  /**
   * The starting fit: least squares (default), the least-absolute-deviation line, the slopes (without intercept) to
   * start from, the intercept then starting at the median of the residuals, or a whole fit (slopes and intercept), as
   * an MM estimator starts from its S estimate.
   */
  readonly start?: 'ols' | 'lad' | readonly number[] | { readonly coef: readonly number[]; readonly intercept: number }
  readonly fitIntercept?: boolean
  /** Stop when no coefficient moves by more than this, relative to 1 + the largest coefficient (default 1e-8). */
  readonly tol?: number
}

/** The state of {@link robustLinearAlgorithm}: the fit and the weights its residuals give. */
export type RobustLinearState = {
  readonly coef: number[]
  readonly intercept: number
  readonly scale: number
  /** The IRLS weight of each row at the current fit. */
  readonly weights: Float64Array
  /** The largest coefficient change of the last step. */
  readonly change: number
  readonly iterations: number
}

const MAD_CONSISTENCY = 0.6744897501960817

/** Huber's constant d for the scale of proposal 2 (as statsmodels' `HuberScale`). */
const PROPOSAL_2_D = 2.5

/** E min(Z^2, d^2) for a standard normal Z: the bias correction of Huber's proposal 2. */
function proposal2Gamma(d: number): number {
  const inside = 2 * item(ndtr(d)) - 1
  const density = Math.exp(-0.5 * d * d) / Math.sqrt(2 * Math.PI)
  return d * d * (1 - inside) + inside - 2 * d * density
}

/** The scale of the residuals by the chosen estimator, never below a floor tied to the size of the targets. */
function scaleOf(
  kind: RobustLinearScale,
  fixed: number,
  residuals: Float64Array,
  nCoef: number,
  floor: number,
): number {
  if (kind === 'fixed') return fixed
  const mad = medianAbsoluteDeviation(residuals, { center: 0, scale: MAD_CONSISTENCY })
  let s = Math.max(mad, floor)
  if (kind === 'huber2') {
    const gamma = proposal2Gamma(PROPOSAL_2_D)
    const dof = Math.max(1, residuals.length - nCoef)
    for (let it = 0; it < 100; it++) {
      let sum = 0
      for (const r of residuals) sum += Math.min(r * r, (PROPOSAL_2_D * s) ** 2)
      const next = Math.max(Math.sqrt(sum / (dof * gamma)), floor)
      const done = Math.abs(next - s) <= 1e-10 * s
      s = next
      if (done) break
    }
  }
  return s
}

/** Least squares on the design with the given row weights (the design's own weights times the robust ones). */
function weightedFit(
  design: Design,
  weights: Float64Array | undefined,
  fitIntercept: boolean,
): { readonly coef: number[]; readonly intercept: number } {
  const w = weights === undefined ? design.w : Float64Array.from(design.w, (wi, i) => wi * (weights[i] ?? 0))
  const fit = leastSquaresSolve({ ...design, w }, 0, fitIntercept, 'cholesky')
  return { coef: Array.from(fit.coef), intercept: fit.intercept }
}

/** What {@link robustLinearAlgorithm} writes. */
export interface RobustLinearChannels {
  readonly objective: RealSteps
  readonly scale: RealSteps
  readonly change: RealSteps
  readonly rejected: CountSteps
  readonly coefficients: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of {@link robustLinearAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { robustLinearChannels } from 'omai-engine/linear'
 * Object.keys(robustLinearChannels).length // => 6
 * ```
 */
export const robustLinearChannels: ChannelTable<RobustLinearChannels> = {
  objective: stepChannels.real('the mean loss of the residuals over the scale at this step', 'lower'),
  scale: stepChannels.real('the estimated scale of the errors'),
  change: stepChannels.real('the largest coefficient change', 'lower'),
  rejected: stepChannels.integer('rows with weight zero'),
  coefficients: stepChannels.float64('the slopes', 'coefficients'),
  weights: stepChannels.float64('the robust weight of each row', 'weights'),
}

/**
 * M-estimation as a traced algorithm: each step solves the weighted least-squares problem whose weights the robust norm
 * gave the previous residuals, then re-estimates the scale and the weights at the new fit. It logs `scale`, `change`,
 * the number of rows with weight zero (`rejected`) and the tensors `coefficients` and `weights`.
 *
 * @param design - Features, targets and sample weights.
 * @param options - The norm and its constant, the scale estimator, the start, the intercept and the tolerance.
 * @returns The algorithm.
 * @throws OmaiError `value` for a fixed scale that is not positive or a start of the wrong length.
 * @reference P. Huber, Robust Statistics (1981); P. Holland and R. Welsch, Robust regression using iteratively
 * reweighted least-squares (1977); statsmodels' `RLM`.
 * @index algorithm M-estimation by reweighting.
 * @example
 * ```ts
 * import { designOf, robustLinearAlgorithm } from 'omai-engine/linear'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const design = designOf({ x: [[0], [1], [2], [3], [4], [5], [6]], y: [0, 2, 4, 6, 8, 10, 90] }, 'demo')
 * const s = runAlgorithm(robustLinearAlgorithm(design, { norm: 'tukey' }), { maxSteps: 100 }).state
 * [Math.round(s.coef[0] ?? 0), Math.round(s.weights[6] ?? 1)] // => [2, 0]
 * ```
 */
export function robustLinearAlgorithm(
  design: Design,
  options: RobustLinearOptions = {},
): Algorithm<RobustLinearState, keyof RobustLinearChannels> {
  const norm = options.norm ?? 'huber'
  const c = options.c ?? robustNormDefaults[norm]
  const scaleKind = options.scale ?? 'mad'
  const fitIntercept = options.fitIntercept ?? true
  const tol = options.tol ?? 1e-8
  const start = options.start ?? 'ols'
  const { n, d } = design.x
  const nCoef = d + (fitIntercept ? 1 : 0)
  if (!(c > 0)) throw new OmaiError('value', 'robustLinearModel: c must be positive')
  if (scaleKind === 'fixed' && !((options.scaleValue ?? 0) > 0))
    throw new OmaiError('value', "robustLinearModel: scale 'fixed' needs a positive scaleValue")
  const startSlopes = typeof start === 'string' ? undefined : 'coef' in start ? start.coef : start
  if (startSlopes !== undefined && startSlopes.length !== d)
    throw new OmaiError(
      'value',
      `robustLinearModel: a numeric start has one slope per feature, got ${startSlopes.length} for ${d}`,
    )
  const ySize = Math.sqrt(design.y.reduce((a, v) => a + v * v, 0) / Math.max(1, n))
  const floor = 1e-12 * (1 + ySize)
  const residualsAt = (coef: readonly number[], intercept: number): Float64Array => {
    const fitted = designPredictor(design, coef, intercept)
    return Float64Array.from(design.y, (v, i) => v - (fitted[i] ?? 0))
  }
  const stateAt = (coef: number[], intercept: number, change: number, iterations: number): RobustLinearState => {
    const r = residualsAt(coef, intercept)
    const scale = scaleOf(scaleKind, options.scaleValue ?? 1, r, nCoef, floor)
    const weights = Float64Array.from(r, (v) => robustWeight(norm, v / scale, c))
    return { coef, intercept, scale, weights, change, iterations }
  }
  const startFit = (): { readonly coef: number[]; readonly intercept: number } => {
    if (start === 'ols') return weightedFit(design, undefined, fitIntercept)
    if (start === 'lad') {
      const data: LearnData = {
        x: matrixTensor(design.x.data, n, d),
        y: vectorTensor(design.y),
        weights: vectorTensor(design.w),
      }
      const f = quantileRegression(data, { quantile: 0.5, fitIntercept })
      return { coef: f.coef, intercept: f.intercept }
    }
    if ('coef' in start) return { coef: Array.from(start.coef), intercept: fitIntercept ? start.intercept : 0 }
    const coef = Array.from(start)
    const r = residualsAt(coef, 0)
    return { coef, intercept: fitIntercept ? median(r) : 0 }
  }
  /** The weighted mean loss of the rows at the state's coefficients and scale. */
  const meanLoss = (s: RobustLinearState): number => {
    const r = residualsAt(s.coef, s.intercept)
    let total = 0
    let weight = 0
    for (let i = 0; i < n; i++) {
      total += (design.w[i] ?? 0) * robustRho(norm, (r[i] ?? 0) / s.scale, c)
      weight += design.w[i] ?? 0
    }
    return total / weight
  }
  return {
    name: 'robust-linear-model',
    config: { norm, c, scale: scaleKind, fitIntercept, tol },
    schema: channels({
      metrics: {
        objective: {
          description: robustLinearChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        scale: { description: robustLinearChannels.scale.description },
        change: { description: robustLinearChannels.change.description, direction: 'lower', quantity: 'change' },
        rejected: { description: robustLinearChannels.rejected.description },
      },
      tensors: {
        coefficients: { role: 'param', description: robustLinearChannels.coefficients.description, shape: [d] },
        weights: { role: 'output', description: robustLinearChannels.weights.description, shape: [n] },
      },
    }),
    init: () => {
      const s = startFit()
      return stateAt(s.coef, s.intercept, Number.POSITIVE_INFINITY, 0)
    },
    step: (s) => {
      if (!s.weights.some((w, i) => w * (design.w[i] ?? 0) > 0))
        return { ...s, change: 0, iterations: s.iterations + 1 }
      const fit = weightedFit(design, s.weights, fitIntercept)
      let change = Math.abs(fit.intercept - s.intercept)
      for (let j = 0; j < d; j++) change = Math.max(change, Math.abs((fit.coef[j] ?? 0) - (s.coef[j] ?? 0)))
      return stateAt(fit.coef, fit.intercept, change, s.iterations + 1)
    },
    done: (s) => {
      if (!Number.isFinite(s.scale) || s.coef.some((v) => !Number.isFinite(v))) return 'diverged'
      const size = 1 + s.coef.reduce((a, v) => Math.max(a, Math.abs(v)), 0)
      return s.change <= tol * size ? 'converged' : undefined
    },
    reason: (s, _t, status) => {
      if (status !== 'converged') return undefined
      const size = 1 + s.coef.reduce((a, v) => Math.max(a, Math.abs(v)), 0)
      return toleranceStop('largest coefficient change below tolerance', s.change, tol * size)
    },
    observe: (s): ObservationOf<RobustLinearChannels> => ({
      metrics: {
        objective: meanLoss(s),
        scale: s.scale,
        change: Number.isFinite(s.change) ? s.change : 0,
        rejected: s.weights.reduce((a, w) => a + (w === 0 ? 1 : 0), 0),
      },
      tensors: {
        coefficients: { role: 'param', value: s.coef, shape: [d] },
        weights: { role: 'output', value: Array.from(s.weights), shape: [n] },
      },
    }),
    serialise: (s) => stateToJson({ ...s, change: Number.isFinite(s.change) ? s.change : -1 }),
    deserialise: (j) => {
      const s = stateFromJson(j) as RobustLinearState
      return s.change < 0 ? { ...s, change: Number.POSITIVE_INFINITY } : s
    },
  }
}

/** The hyperparameters of {@link robustLinearModel}. */
export interface RobustLinearHyper {
  readonly norm: RobustLinearNorm
  /** The tuning constant (default that of the norm). */
  readonly c?: number
  readonly scale: RobustLinearScale
  readonly scaleValue?: number
  readonly start: 'ols' | 'lad' | readonly number[] | { readonly coef: readonly number[]; readonly intercept: number }
  readonly fitIntercept: boolean
  readonly tol: number
  readonly maxIter: number
}

/** The fitted parameters of {@link robustLinearModel}. */
export type RobustLinearParams = {
  readonly coef: number[]
  readonly intercept: number
  /** The estimated scale of the errors at the solution. */
  readonly scale: number
  /** The robust weight of each training row (0 for the rows a redescending norm rejects). */
  readonly weights: number[]
  readonly iterations: number
  readonly converged: boolean
}

const ROBUST_LINEAR_DEFAULTS: RobustLinearHyper = {
  norm: 'huber',
  scale: 'mad',
  start: 'ols',
  fitIntercept: true,
  tol: 1e-8,
  maxIter: 200,
}

/**
 * Robust linear regression by M-estimation (statsmodels' `RLM`): iteratively reweighted least squares with Huber's,
 * Tukey's, Hampel's, Andrews' or the Cauchy norm. The Huber and Cauchy norms never drop a row; the redescending ones
 * (Tukey, Hampel, Andrews) can give a row weight zero, and then the fit depends on where it starts, so start from the
 * least-absolute-deviation line (`start: 'lad'`) when the outliers are bad. A session adds one reweighting per step
 * (`solver/scale`, `solver/change`, `solver/rejected`, `solver/coefficients`, `solver/weights`).
 *
 * @param hyper - `norm`, `c`, `scale` (`'mad'`, `'huber2'`, `'fixed'` with `scaleValue`), `start`, `fitIntercept`, `tol`,
 * `maxIter`.
 * @returns The estimator.
 * @index estimator Robust linear model by M-estimation with Huber, Tukey and other norms.
 * @example
 * ```ts
 * import { robustLinearModel } from 'omai-engine/linear'
 * const x = [[0], [1], [2], [3], [4], [5], [6]]
 * const f = robustLinearModel({ norm: 'tukey' }).fit({ x, y: [0, 2, 4, 6, 8, 10, 90] })
 * [Math.round(f.params.coef[0] ?? 0), f.params.weights[6]] // => [2, 0]
 * ```
 */
export function robustLinearModel(
  hyper: Partial<RobustLinearHyper> = {},
): LinearEstimator<RobustLinearHyper, RobustLinearState, RobustLinearParams, AffineVerbs, RobustFitChannels> {
  return observable<
    RobustLinearHyper,
    RobustLinearState,
    RobustLinearParams,
    AffineVerbs,
    never,
    RegressorAnswers,
    RobustFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'robust-linear-model',
      kind: 'regressor',
      defaults: ROBUST_LINEAR_DEFAULTS,
      hyperSpace: (h) =>
        dict({
          norm: choice<RobustLinearNorm>(['huber', 'tukey', 'hampel', 'andrews', 'cauchy'], { default: h.norm }),
          ...(h.c === undefined ? {} : { c: real(0.1, Math.max(12, h.c), { default: h.c }) }),
        }),
      algorithm: (data, h) =>
        robustLinearAlgorithm(designOf(data, 'robustLinearModel'), {
          norm: h.norm,
          scale: h.scale,
          start: h.start,
          fitIntercept: h.fitIntercept,
          tol: h.tol,
          ...(h.c === undefined ? {} : { c: h.c }),
          ...(h.scaleValue === undefined ? {} : { scaleValue: h.scaleValue }),
        }),
      maxSteps: (h) => h.maxIter,
      params: (s, _data, h) => ({
        coef: s.coef,
        intercept: s.intercept,
        scale: s.scale,
        weights: Array.from(s.weights),
        iterations: s.iterations,
        converged: s.change <= h.tol * (1 + s.coef.reduce((a, v) => Math.max(a, Math.abs(v)), 0)),
      }),
      channels: { fit: ROBUST_FIT, predict: LINEAR_PREDICT },
      chain: (p) => affineChain(p.coef, p.intercept, 'robustLinearModel'),
      verbs: (p, _h, chain) => affineVerbs(p.coef, chain),
    },
    { ...ROBUST_LINEAR_DEFAULTS, ...hyper },
  )
}
