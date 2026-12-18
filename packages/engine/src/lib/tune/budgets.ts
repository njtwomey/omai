/**
 * Two small models of how a search or a training run pays for its budget: the expected best of b random draws from a pool
 * of scores (Dodge et al. 2019, the curve that shows how much a tuning budget buys), and a power law a + b t^(-c) fitted to
 * the start of a learning curve and extrapolated to its end (Domhan, Springenberg and Hutter 2015).
 */

import { OmaiError } from '../base/index.ts'
import { fminbound } from '../optim/index.ts'
import {
  arange,
  argmin,
  asFloat,
  asTensor,
  div,
  exp,
  greater,
  item,
  linspace,
  log,
  mean,
  mul,
  neg,
  pow,
  reshape,
  sort,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  where,
} from '../tensor/index.ts'

/** Options of {@link expectedMaxOfDraws}. */
export interface ExpectedBestOptions {
  /** `'max'` (default) for the best of scores that are higher when better, `'min'` for losses. */
  readonly best?: 'max' | 'min'
}

function budgetsOf(budgets: TensorLike): Tensor {
  const b = asFloat(asTensor(budgets)) as Tensor
  if (!toFlat(b).every((v) => Number.isFinite(v) && v > 0))
    throw new OmaiError('value', 'expectedMaxOfDraws: every budget must be positive and finite')
  return b
}

/**
 * The expected best of b draws with replacement from a pool of observed scores (Dodge et al. 2019, the expected validation
 * performance of a random search of b trials): with the scores sorted, v(1) <= ... <= v(N), the expected maximum of b draws is
 * the sum over i of v(i) [(i / N)^b - ((i - 1) / N)^b]. It is the curve of "how good a result does a budget of b buy", from one
 * pool of scored configurations, without running the searches. For losses the expected minimum is the one wanted.
 *
 * @param scores - The pool of N observed scores.
 * @param budgets - One budget b (a number) or many (a tensor), each positive; whole numbers are numbers of draws.
 * @param options - `best: 'min'` for the expected lowest, for losses.
 * @returns The expected best for each budget: a number for a number, else a tensor of the shape of the budgets.
 * @throws OmaiError with code `value` for no scores, scores that are not finite or a budget that is not positive.
 * @concept tuning-budgets
 * @reference Dodge, Gururangan, Card, Schwartz and Smith (2019), Show your work: improved reporting of experimental results.
 * @index function Expected best score of b random draws from a pool, the tuning budget curve.
 * @example
 * ```ts
 * import { expectedMaxOfDraws } from 'omai-engine/tune'
 * expectedMaxOfDraws([1, 2, 3], 1) // => 2
 * expectedMaxOfDraws([1, 2, 3], 2) // => 2.444444
 * expectedMaxOfDraws([0.3, 0.2, 0.5], 2, { best: 'min' }) // => 0.266667
 * ```
 */
export function expectedMaxOfDraws(scores: TensorLike, budgets: number, options?: ExpectedBestOptions): number
export function expectedMaxOfDraws(scores: TensorLike, budgets: TensorLike, options?: ExpectedBestOptions): Tensor
export function expectedMaxOfDraws(
  scores: TensorLike,
  budgets: number | TensorLike,
  options: ExpectedBestOptions = {},
): number | Tensor {
  const v = reshape(asFloat(asTensor(scores)), [-1])
  const n = v.shape[0] ?? 0
  if (n < 1 || !toFlat(v).every(Number.isFinite))
    throw new OmaiError('value', 'expectedMaxOfDraws: needs one or more finite scores')
  const b = budgetsOf(budgets)
  const lowest = options.best === 'min'
  const sorted = sort(lowest ? neg(v) : v)
  const rank = reshape(arange(1, n + 1), [n, 1])
  const row = reshape(b, [1, -1])
  const weights = sub(pow(div(rank, n), row), pow(div(sub(rank, 1), n), row))
  const best = sum(mul(reshape(sorted, [n, 1]), weights), 0)
  const result = (lowest ? neg(best) : best) as Tensor
  return typeof budgets === 'number' ? (item(result) as number) : (reshape(result, b.shape) as Tensor)
}

/** The fit of a power law to a curve. */
export interface PowerLawFit {
  /** The asymptote a: where the curve settles as t grows. */
  readonly a: number
  /** The scale b of the decaying part. */
  readonly b: number
  /** The rate c (the curve falls like t^(-c)). */
  readonly c: number
  /** The residual sum of squares of the fit. */
  readonly rss: number
  /** The fitted curve a + b t^(-c) at t. */
  readonly at: (t: number) => number
  /** The profile that found c: the rate c on the grid searched and the residual sum of squares of the best a and b for each. */
  readonly search: { readonly c: Tensor; readonly rss: Tensor }
}

/** Options of {@link fitPowerLaw}. */
export interface PowerLawOptions {
  /** The range of the rate c searched, log-spaced (default [0.001, 10]). */
  readonly cRange?: readonly [number, number]
  /** The number of rates on the grid of the first search (default 61). */
  readonly grid?: number
}

/** The residual sums of squares and the (a, b) of the best straight-line fit of y on t^(-c), for each c at once. */
function profile(logT: Tensor, y: Tensor, c: Tensor): { a: Tensor; b: Tensor; rss: Tensor } {
  const x = exp(mul(neg(reshape(c, [-1, 1])), reshape(logT, [1, -1]))) as Tensor
  const xc = sub(x, mean(x, 1, true))
  const yc = sub(y, mean(y))
  const spread = sum(square(xc), 1)
  const b = div(sum(mul(xc, yc), 1), where(greater(spread, 0), spread, 1)) as Tensor
  const a = sub(mean(y), mul(b, mean(x, 1))) as Tensor
  const rss = sum(square(sub(sub(y, reshape(a, [-1, 1])), mul(reshape(b, [-1, 1]), x))), 1) as Tensor
  return { a, b, rss }
}

/**
 * The least-squares power law y = a + b t^(-c) through a learning curve: for a fixed rate c the model is linear in a and b, so
 * the fit profiles c, scanning a log-spaced grid of rates with the best straight line of y on t^(-c) for each and then
 * refining the best by a bounded one-dimensional search between its neighbours (as Domhan et al. fit and extrapolate learning
 * curves). The result predicts the curve at any later t; a rate on the edge of the range searched is a sign that the curve
 * is not a power law over the points given. The profile it searched is returned for plotting.
 *
 * @param t - The budgets (epochs, sizes) the curve was observed at: positive, at least three different.
 * @param y - The observed values, one per budget (at least four).
 * @param options - The range of rates and the size of the first grid.
 * @returns The parameters, the residual sum of squares, the fitted curve and the profile of rates.
 * @throws OmaiError with code `shape` for budgets and values that differ in number or are too few, and `value` for budgets that
 *   are not positive, values that are not finite or a range of rates that is not an increasing pair of positive numbers.
 * @concept learning-curve-extrapolation
 * @reference Domhan, Springenberg and Hutter (2015), Speeding up automatic hyperparameter optimization of deep neural networks by extrapolation of learning curves.
 * @index function Least-squares power law a + b t^(-c) through a learning curve, for extrapolation.
 * @example
 * ```ts
 * import { fitPowerLaw } from 'omai-engine/tune'
 * const t = [1, 2, 3, 4, 6, 8, 12, 16]
 * const y = t.map((s) => 0.2 + 1.5 * s ** -0.7)
 * const fit = fitPowerLaw(t, y)
 * [fit.a, fit.b, fit.c].map((v) => Math.round(v * 1000) / 1000) // => [0.2, 1.5, 0.7]
 * Math.round(fit.at(100) * 1000) / 1000 // => 0.26
 * ```
 */
export function fitPowerLaw(t: TensorLike, y: TensorLike, options: PowerLawOptions = {}): PowerLawFit {
  const tt = reshape(asFloat(asTensor(t)), [-1]) as Tensor
  const yy = reshape(asFloat(asTensor(y)), [-1]) as Tensor
  const n = tt.shape[0] ?? 0
  if (yy.shape[0] !== n) throw new OmaiError('shape', `fitPowerLaw: ${n} budgets but ${yy.shape[0]} values`)
  if (n < 4) throw new OmaiError('shape', 'fitPowerLaw: needs at least four points for three parameters')
  if (!toFlat(tt).every((v) => Number.isFinite(v) && v > 0))
    throw new OmaiError('value', 'fitPowerLaw: budgets must be positive')
  if (!toFlat(yy).every(Number.isFinite)) throw new OmaiError('value', 'fitPowerLaw: values must be finite')
  if (new Set(toFlat(tt)).size < 3) throw new OmaiError('value', 'fitPowerLaw: needs at least three different budgets')
  const [lo, hi] = options.cRange ?? [1e-3, 10]
  if (!(lo > 0 && hi > lo))
    throw new OmaiError('value', 'fitPowerLaw: cRange must be an increasing pair of positive numbers')
  const grid = options.grid ?? 61
  if (!(Number.isInteger(grid) && grid >= 3))
    throw new OmaiError('value', 'fitPowerLaw: grid must be an integer of at least 3')
  const logT = log(tt) as Tensor
  const logC = linspace(Math.log(lo), Math.log(hi), grid)
  const cs = exp(logC) as Tensor
  const scan = profile(logT, yy, cs)
  const at = item(argmin(scan.rss)) as number
  const step = (Math.log(hi) - Math.log(lo)) / (grid - 1)
  const centre = Math.log(lo) + step * at
  const refined = fminbound((u) => item(profile(logT, yy, asTensor([Math.exp(u)]) as Tensor).rss) as number, {
    bounds: [Math.max(Math.log(lo), centre - step), Math.min(Math.log(hi), centre + step)],
    tol: 1e-12,
  })
  const gridBest = toFlat(scan.rss)[at] ?? Number.POSITIVE_INFINITY
  const c = refined.fun < gridBest ? Math.exp(refined.x) : Math.exp(centre)
  const final = profile(logT, yy, asTensor([c]) as Tensor)
  const a = item(final.a) as number
  const b = item(final.b) as number
  return {
    a,
    b,
    c,
    rss: item(final.rss) as number,
    at: (s) => a + b * s ** -c,
    search: { c: cs, rss: scan.rss },
  }
}

/**
 * Power laws through several learning curves observed at the same budgets, each as {@link fitPowerLaw} fits one.
 *
 * @param t - The budgets, `[n]`.
 * @param curves - One curve per row, `[curves, n]`.
 * @param options - As for {@link fitPowerLaw}.
 * @returns One fit per curve.
 * @throws OmaiError as {@link fitPowerLaw}, and with code `shape` unless the curves are a matrix.
 * @concept learning-curve-extrapolation
 * @example
 * ```ts
 * import { fitPowerLaws } from 'omai-engine/tune'
 * const t = [1, 2, 4, 8, 16]
 * const curves = [t.map((s) => 1 + 2 / s), t.map((s) => 0.5 + s ** -0.5)]
 * fitPowerLaws(t, curves).map((fit) => Math.round(fit.c * 100) / 100) // => [1, 0.5]
 * ```
 */
export function fitPowerLaws(t: TensorLike, curves: TensorLike, options: PowerLawOptions = {}): PowerLawFit[] {
  const m = asFloat(asTensor(curves)) as Tensor
  if (m.shape.length !== 2) throw new OmaiError('shape', 'fitPowerLaws: the curves need one row each')
  return toFlat(arange(0, m.shape[0] ?? 0)).map((i) => fitPowerLaw(t, reshape(take(m, [i], 0), [-1]), options))
}
