/**
 * What a LOESS fit is made of: the smoother matrix, whose rows are the equivalent kernels, the statistics R reports from
 * it (trace, equivalent number of parameters, one.delta, two.delta and the residual scale), the local polynomial at any
 * point, the robustness passes of the symmetric family as a stepped algorithm, and the choice of span by corrected AIC
 * or generalised cross-validation. The fit is that of `loess`, computed for all points at once.
 */

import { OmaiError } from '../../base/index.ts'
import { pinv } from '../../numerics/linalg/index.ts'
import {
  abs,
  asTensor,
  div,
  eye,
  greater,
  item,
  less,
  linspace,
  matmul,
  max,
  maximum,
  mul,
  ones,
  pow,
  reshape,
  slice,
  sort,
  square,
  stack,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  toFlat,
  trace,
  where,
  zeros,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../../trace/index.ts'
import { paired, vec } from '../_util.ts'
import { median } from '../quantiles.ts'
import type { LoessOptions } from './smoothers.ts'

/** The data and settings of a local regression. */
interface Local {
  readonly x: Tensor
  readonly y: Tensor
  readonly n: number
  /** Points in each neighbourhood. */
  readonly q: number
  readonly span: number
  readonly degree: 0 | 1 | 2
  /** Robustness passes. */
  readonly passes: number
}

function localData(who: string, x: TensorLike, y: TensorLike, options: LoessOptions): Local {
  const [a, b] = paired(who, x, y, 2)
  const n = a.length
  const degree = options.degree ?? 2
  const span = options.span ?? 0.75
  if (!(span > 0)) throw new OmaiError('value', `${who}: span must be positive`)
  if (![0, 1, 2].includes(degree)) throw new OmaiError('value', `${who}: degree must be 0, 1 or 2`)
  if (![...a, ...b].every(Number.isFinite)) throw new OmaiError('value', `${who}: x and y must be finite`)
  if (n <= degree) throw new OmaiError('value', `${who}: degree ${degree} needs at least ${degree + 1} points`)
  const passes = options.family === 'symmetric' ? (options.iterations ?? 4) : 0
  if (!(Number.isInteger(passes) && passes >= 0))
    throw new OmaiError('value', `${who}: iterations must be a non-negative integer`)
  const q = Math.min(n, Math.max(degree + 1, Math.floor(n * span)))
  return { x: vec(a), y: vec(b), n, q, span, degree, passes }
}

/** The local polynomials at m points. */
interface LocalFits {
  /** The equivalent kernels `[m, n]`: the value at each point is its row times y. */
  readonly kernel: Tensor
  /** The coefficients of the local polynomial in (x - x0), `[m, degree + 1]`. */
  readonly coefficients: Tensor
  /** The distance at which the weights reach zero, `[m]`. */
  readonly halfWidth: Tensor
  /** The weights of the observations in each local fit, `[m, n]`: tricube times robustness. */
  readonly weights: Tensor
  /** The fitted values `[m]`; NaN where no observation has weight. */
  readonly fitted: Tensor
}

/** All the local fits at once; holds arrays of `[m, n, degree + 1]`. */
function localFits(data: Local, at: Tensor, robust: Tensor): LocalFits {
  const { x, y, n, q, span, degree } = data
  const m = at.shape[0] as number
  const p = degree + 1
  const offset = sub(reshape(x, [1, n]), reshape(at, [m, 1]))
  const distance = abs(offset)
  const nearest = reshape(slice(sort(distance, 1), [0, q - 1], [m, q]), [m])
  const halfWidth = maximum(mul(nearest, Math.max(1, span)), 1e-300) as Tensor
  // The design is in (x - x0) / h, which keeps the normal equations well scaled; the intercept is the same.
  const scaled = div(offset, reshape(halfWidth, [m, 1]))
  const u = abs(scaled)
  const rest = sub(1, mul(u, square(u)))
  const weights = mul(where(less(u, 1), mul(rest, square(rest)), 0), reshape(robust, [1, n])) as Tensor
  const design = stack([ones([m, n]), scaled, square(scaled)].slice(0, p), 2)
  const transposed = swapaxes(mul(design, reshape(weights, [m, n, 1])), 1, 2)
  const solver = matmul(pinv(matmul(transposed, design)), transposed)
  const response = reshape(y, [n, 1])
  const kernel = reshape(slice(solver, [0, 0, 0], [m, 1, n]), [m, n]) as Tensor
  const unscale = stack(
    [ones([m]), pow(halfWidth, -1), pow(halfWidth, -2)].slice(0, p).map((v) => v as Tensor),
    1,
  )
  const coefficients = mul(reshape(matmul(solver, response), [m, p]), unscale) as Tensor
  const value = reshape(matmul(kernel, response), [m])
  const fitted = where(greater(sum(weights, 1), 0), value, Number.NaN) as Tensor
  return { kernel, coefficients, halfWidth, weights, fitted }
}

/** The bisquare robustness weights of residuals scaled by six times their median absolute value. */
function bisquare(residuals: Tensor, scale: number): Tensor {
  const u = scale === 0 ? where(greater(residuals, 0), 1, 0) : div(residuals, 6 * scale)
  return where(less(u, 1), square(sub(1, square(u))), 0) as Tensor
}

/** The state of {@link loessAlgorithm}. */
export interface LoessState {
  /** Fits made: 1 after the plain fit, one more for each robustness pass. */
  readonly t: number
  /** The fitted values at the observations `[n]` (empty before the first step). */
  readonly fitted: Tensor
  /** The robustness weights of this fit `[n]`. */
  readonly robustness: Tensor
  /** The trace of the smoother matrix of this fit. */
  readonly traceL: number
  /** The median absolute residual of this fit. */
  readonly medianResidual: number
  /** The largest change of a fitted value since the fit before. */
  readonly change: number
}

/** What {@link loessAlgorithm} records at every step. */
export interface LoessChannels {
  readonly traceL: RealSteps
  readonly medianResidual: RealSteps
  readonly change: RealSteps
  readonly fitted: TensorSteps
  readonly robustness: TensorSteps
}

/** The channels of {@link loessAlgorithm}, for `observedRun`. */
export const loessChannels: ChannelTable<LoessChannels> = {
  traceL: stepChannels.real('the trace of the smoother matrix'),
  medianResidual: stepChannels.real('the median absolute residual', 'lower'),
  change: stepChannels.real('the largest change of a fitted value', 'lower'),
  fitted: stepChannels.float64('the fitted value of each observation', 'rows'),
  robustness: stepChannels.float64('the robustness weight of each observation in this fit', 'rows'),
}

/**
 * LOESS as a stepped {@link Algorithm}: the first step is the plain local fit, each further step one robustness pass of
 * the symmetric family (bisquare weights from the residuals of the fit before). The gaussian family has one step.
 *
 * @param x - The covariate.
 * @param y - The response.
 * @param options - span, degree, family and iterations, as `loess`.
 * @returns The algorithm.
 * @index algorithm LOESS, one robustness pass a step.
 * @example
 * ```ts
 * import { loessAlgorithm } from 'omai-engine/stats/smoothing'
 * import { toFlat } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [0, 1, 2, 3, 4, 5, 6, 7]
 * const y = [0, 1, 2, 30, 4, 5, 6, 7]
 * const { state } = runAlgorithm(loessAlgorithm(x, y, { family: 'symmetric', degree: 1 }), { maxSteps: 10 })
 * state.t // => 5
 * toFlat(state.robustness)[3] // => 0
 * ```
 */
export function loessAlgorithm(
  x: TensorLike,
  y: TensorLike,
  options: LoessOptions = {},
): Algorithm<LoessState, keyof LoessChannels> {
  const data = localData('loess', x, y, options)
  const rows = data.n
  return {
    name: 'loess',
    config: { span: data.span, degree: data.degree, passes: data.passes },
    schema: channels({
      metrics: {
        traceL: { description: loessChannels.traceL.description },
        medianResidual: { description: loessChannels.medianResidual.description, direction: 'lower' },
        change: { description: loessChannels.change.description, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        fitted: { role: 'state', description: loessChannels.fitted.description, shape: ['rows'] },
        robustness: { role: 'state', description: loessChannels.robustness.description, shape: ['rows'] },
      },
    }),
    init: () => ({
      t: 0,
      fitted: zeros([0]) as Tensor,
      robustness: ones([rows]) as Tensor,
      traceL: 0,
      medianResidual: 0,
      change: 0,
    }),
    step: (s) => {
      const robustness = s.t === 0 ? s.robustness : bisquare(abs(sub(data.y, s.fitted)) as Tensor, s.medianResidual)
      const fits = localFits(data, data.x, robustness)
      return {
        t: s.t + 1,
        fitted: fits.fitted,
        robustness,
        traceL: item(trace(fits.kernel)),
        medianResidual: median(abs(sub(data.y, fits.fitted))),
        change: s.t === 0 ? 0 : item(max(abs(sub(fits.fitted, s.fitted)))),
      }
    },
    done: (s) => (s.t > data.passes ? 'converged' : undefined),
    reason: () => 'every robustness pass is made',
    observe: (s): ObservationOf<LoessChannels> =>
      s.t === 0
        ? {}
        : {
            metrics: { traceL: s.traceL, medianResidual: s.medianResidual, change: s.change },
            tensors: {
              fitted: { role: 'state', value: s.fitted, shape: [rows] },
              robustness: { role: 'state', value: s.robustness, shape: [rows] },
            },
          },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as LoessState,
  }
}

/** The local polynomial at one point. */
export interface LoessLocalFit {
  /** The value of the smoother at the point. */
  readonly value: number
  /** The coefficients of the polynomial in (x - x0), `[degree + 1]`. */
  readonly coefficients: Tensor
  /** The distance at which the weights reach zero. */
  readonly halfWidth: number
  /** The weight of each observation in the fit `[n]`: tricube times robustness. */
  readonly weights: Tensor
  /** The equivalent kernel `[n]`: the value is its sum of products with y. */
  readonly equivalentKernel: Tensor
}

/** A LOESS fit with what R's `loess` reports about it. The statistics are conditional on the robustness weights. */
export interface LoessFit {
  /** The fitted values, at `at` when it was given and at the observations otherwise. */
  readonly fitted: Tensor
  /** The smoother matrix at the observations `[n, n]`: fitted values are it times y. */
  readonly hat: Tensor
  /** The trace of the smoother matrix (R's trace.hat). */
  readonly traceL: number
  /** The equivalent number of parameters, tr(L'L). */
  readonly enp: number
  /** tr((I - L)'(I - L)). */
  readonly oneDelta: number
  /** tr(((I - L)'(I - L))^2). */
  readonly twoDelta: number
  /** The residual standard error, sqrt(RSS / one.delta), from the raw residuals. */
  readonly residualScale: number
  /** The robustness weights of the last fit `[n]`: all 1 for the gaussian family. */
  readonly robustnessWeights: Tensor
  /** The local polynomial at a point. */
  readonly localFit: (x0: number) => LoessLocalFit
}

/**
 * {@link loess} with its diagnostics: the smoother matrix, the trace, the equivalent number of parameters, one.delta,
 * two.delta, the residual scale, the robustness weights and the local polynomial at any point.
 *
 * @param x - The covariate.
 * @param y - The response.
 * @param options - span, degree, family and iterations.
 * @param at - Points to evaluate at (default the observations).
 * @returns The fit.
 * @index function LOESS with its hat matrix, equivalent parameters and local fits.
 * @example
 * ```ts
 * import { loessFit } from 'omai-engine/stats/smoothing'
 * const x = [0, 1, 2, 3, 4, 5, 6, 7]
 * const fit = loessFit(x, x, { degree: 1 })
 * Math.round(fit.localFit(2.5).value * 1e6) / 1e6 // => 2.5
 * fit.hat.shape // => [8, 8]
 * ```
 */
export function loessFit(x: TensorLike, y: TensorLike, options: LoessOptions = {}, at?: TensorLike): LoessFit {
  const data = localData('loessFit', x, y, options)
  const { state } = runAlgorithm(loessAlgorithm(x, y, options), { maxSteps: data.passes + 1 })
  const fits = localFits(data, data.x, state.robustness)
  const rest = sub(eye(data.n), fits.kernel)
  const gram = matmul(swapaxes(rest, 0, 1), rest)
  const oneDelta = item(trace(gram))
  const rss = item(sum(square(sub(data.y, fits.fitted))))
  const points = at === undefined ? undefined : reshape(asTensor(at, 'float64') as Tensor, [-1])
  return {
    fitted: points === undefined ? fits.fitted : localFits(data, points as Tensor, state.robustness).fitted,
    hat: fits.kernel,
    traceL: item(trace(fits.kernel)),
    enp: item(sum(square(fits.kernel))),
    oneDelta,
    twoDelta: item(sum(square(gram))),
    residualScale: Math.sqrt(rss / oneDelta),
    robustnessWeights: state.robustness,
    localFit: (x0) => {
      const one = localFits(data, vec([x0]), state.robustness)
      return {
        value: item(one.fitted),
        coefficients: reshape(one.coefficients, [data.degree + 1]) as Tensor,
        halfWidth: item(one.halfWidth),
        weights: reshape(one.weights, [data.n]) as Tensor,
        equivalentKernel: reshape(one.kernel, [data.n]) as Tensor,
      }
    },
  }
}

/** Options of {@link loessSpan}. */
export interface LoessSpanOptions extends Omit<LoessOptions, 'span'> {
  /** `'aicc'` (Hurvich, Simonoff and Tsai's corrected AIC, default) or `'gcv'`. */
  readonly criterion?: 'aicc' | 'gcv'
  /** The spans tried (default 17 from 0.2 to 1). */
  readonly spans?: TensorLike
}

/** The span chosen by {@link loessSpan} and what every span scored. */
export interface LoessSpanChoice {
  readonly span: number
  readonly spans: Tensor
  /** The criterion of each span, smaller being better; infinite where it is not defined. */
  readonly scores: Tensor
  /** The trace of each span's smoother matrix. */
  readonly traceL: Tensor
}

/**
 * Choose the span of a LOESS fit: AICc is `log(RSS / n) + 1 + 2 (tr L + 1) / (n - tr L - 2)`, GCV is
 * `(RSS / n) / (1 - tr L / n)^2`.
 *
 * @param x - The covariate.
 * @param y - The response.
 * @param options - The criterion, the spans and the settings of `loess`.
 * @returns The best span, with the scores and traces of all.
 * @index function The LOESS span by corrected AIC or generalised cross-validation.
 * @example
 * ```ts
 * import { loessSpan } from 'omai-engine/stats/smoothing'
 * const x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
 * const y = [0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.2, -0.2, 0.1, -0.1]
 * loessSpan(x, y, { spans: [0.5, 1], degree: 1 }).span // => 1
 * ```
 */
export function loessSpan(x: TensorLike, y: TensorLike, options: LoessSpanOptions = {}): LoessSpanChoice {
  const criterion = options.criterion ?? 'aicc'
  const spans = reshape(
    options.spans === undefined ? linspace(0.2, 1, 17) : (asTensor(options.spans, 'float64') as Tensor),
    [-1],
  ) as Tensor
  if (spans.shape[0] === 0) throw new OmaiError('value', 'loessSpan: no spans to try')
  const tried = (toFlat(spans) as number[]).map((span) => {
    const data = localData('loessSpan', x, y, { ...options, span })
    const { state } = runAlgorithm(loessAlgorithm(x, y, { ...options, span }), { maxSteps: data.passes + 1 })
    const mean = item(sum(square(sub(data.y, state.fitted)))) / data.n
    const slack = data.n - state.traceL - 2
    const score =
      criterion === 'gcv'
        ? data.n - state.traceL > 1e-8
          ? mean / (1 - state.traceL / data.n) ** 2
          : Number.POSITIVE_INFINITY
        : slack > 0
          ? Math.log(mean) + 1 + (2 * (state.traceL + 1)) / slack
          : Number.POSITIVE_INFINITY
    return { span, score, traceL: state.traceL }
  })
  const best = tried.reduce((a, b) => (b.score < a.score ? b : a))
  return {
    span: best.span,
    spans,
    scores: vec(tried.map((t) => t.score)),
    traceL: vec(tried.map((t) => t.traceL)),
  }
}
