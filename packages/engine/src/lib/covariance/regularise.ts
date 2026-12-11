/**
 * Regularisation of a sample covariance matrix by its entries or by their distance from the diagonal: hard, soft,
 * adaptive-lasso and SCAD thresholding of the small off-diagonal entries (Bickel and Levina 2008; Rothman, Levina and
 * Zhu 2009; Cai and Liu 2011), banding and tapering by the lag |i - j| (Bickel and Levina 2008; Cai, Zhang and Zhou 2010),
 * and Bickel and Levina's choice of the level by random splitting of the sample. The diagonal is always kept.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, type Key, permutation } from '../random/index.ts'
import {
  abs,
  add,
  arange,
  argmin,
  asTensor,
  diagonal,
  div,
  eye,
  greater,
  item,
  less,
  lessEqual,
  linspace,
  matmul,
  max,
  maximum,
  mean,
  mul,
  outer,
  pow,
  reshape,
  sign,
  sqrt,
  sub,
  sum,
  type TensorLike,
  take,
  toFlat,
  transpose,
  type Value,
  where,
} from '../tensor/index.ts'

/** How an entry is regularised. */
export type RegulariseRule = 'hard' | 'soft' | 'adaptive' | 'scad' | 'band' | 'taper'

/** Options of {@link regulariseCovariance}. */
export interface RegulariseOptions {
  /** The rule. */
  readonly rule: RegulariseRule
  /**
   * The level: the threshold for `'hard'`, `'soft'`, `'adaptive'` and `'scad'` (an entry of size at most the level becomes
   * zero), or the bandwidth k (a lag) for `'band'` and `'taper'`.
   */
  readonly level: number
  /** Whether a threshold applies to the covariance entries (default) or to the correlations, scaled back afterwards. */
  readonly scale?: 'covariance' | 'correlation'
  /** The exponent eta of `'adaptive'` thresholding, s max(1 - (level / |s|)^(eta + 1), 0) (default 1). */
  readonly eta?: number
  /** The constant a of `'scad'` (default 3.7, Fan and Li 2001). */
  readonly a?: number
}

function squareMatrix(who: string, s: TensorLike): { t: Value; p: number } {
  const t = asTensor(s)
  if (t.shape.length !== 2 || t.shape[0] !== t.shape[1])
    throw new OmaiError('shape', `${who}: expected a square matrix, got shape [${t.shape.join(', ')}]`)
  return { t, p: t.shape[0] ?? 0 }
}

/** The rule of {@link regulariseCovariance} applied to every entry (the diagonal included) of a matrix of the chosen scale. */
function shrinkEntries(t: Value, o: Required<Pick<RegulariseOptions, 'rule' | 'level' | 'eta' | 'a'>>): Value {
  const size = abs(t)
  const { level } = o
  if (o.rule === 'hard') return where(greater(size, level), t, 0)
  const soft = mul(sign(t), maximum(sub(size, level), 0))
  if (o.rule === 'soft') return soft
  if (o.rule === 'adaptive') {
    // s max(1 - (level / |s|)^(eta + 1), 0): the ratio is capped at one where |s| is zero, so a zero stays zero.
    const ratio = div(level, maximum(size, 1e-300))
    return mul(t, maximum(sub(1, pow(ratio, o.eta + 1)), 0))
  }
  // SCAD: soft up to 2 level, a linear blend to a level, and no shrinkage beyond.
  const blend = div(sub(mul(t, o.a - 1), mul(sign(t), o.a * level)), o.a - 2)
  return where(lessEqual(size, 2 * level), soft, where(lessEqual(size, o.a * level), blend, t))
}

/**
 * Regularise a covariance matrix. Thresholding rules set the small off-diagonal entries to zero (`hard` keeps the others,
 * `soft` moves them towards zero by the level, `adaptive` shrinks small entries more than large ones, `scad` leaves the
 * large ones alone); `band` zeroes the entries with lag |i - j| above the bandwidth k and `taper` weights the others by 1
 * up to lag k / 2 and linearly down to 0 at lag k. The diagonal is kept, and a symmetric input gives a symmetric output
 * (not necessarily positive definite).
 *
 * @param s - The covariance (or correlation) matrix `[p, p]`.
 * @param options - `rule`, `level` and, for thresholds, `scale`, `eta` and `a`.
 * @returns The regularised matrix `[p, p]`.
 * @throws OmaiError with code `shape` unless `s` is square, and `value` for a negative level or an invalid constant.
 * @index function Hard, soft, adaptive and SCAD thresholding, banding and tapering of a covariance.
 * @example
 * ```ts
 * import { regulariseCovariance } from 'omai-engine/covariance'
 * regulariseCovariance([[1, 0.5, 0.1], [0.5, 1, 0.4], [0.1, 0.4, 1]], { rule: 'hard', level: 0.3 }) // => [[1, 0.5, 0], [0.5, 1, 0.4], [0, 0.4, 1]]
 * ```
 */
export function regulariseCovariance(s: TensorLike, options: RegulariseOptions): Value {
  const { t, p } = squareMatrix('regulariseCovariance', s)
  const { rule, level } = options
  if (!(level >= 0)) throw new OmaiError('value', `regulariseCovariance: level must not be negative (got ${level})`)
  const eta = options.eta ?? 1
  const a = options.a ?? 3.7
  if (!(eta > 0)) throw new OmaiError('value', 'regulariseCovariance: eta must be positive')
  if (!(a > 2)) throw new OmaiError('value', 'regulariseCovariance: a must exceed 2')
  const diagonalMask = eye(p)
  if (rule === 'band' || rule === 'taper') {
    const index = arange(p)
    const lag = abs(sub(reshape(index, [p, 1]), reshape(index, [1, p])))
    if (rule === 'band') return where(lessEqual(lag, level), t, 0)
    const weight = where(
      lessEqual(lag, level / 2),
      1,
      where(less(lag, level), sub(2, div(mul(lag, 2), Math.max(level, 1e-300))), 0),
    )
    return mul(t, weight)
  }
  const correlation = options.scale === 'correlation'
  const root = sqrt(diagonal(t))
  const scaled = correlation ? div(t, outer(root, root)) : t
  const shrunk = shrinkEntries(scaled, { rule, level, eta, a })
  const result = correlation ? mul(shrunk, outer(root, root)) : shrunk
  // Adding zero turns the negative zeros that sign times a clipped value leaves into positive ones.
  return add(where(diagonalMask, t, result), 0)
}

/** Options of {@link selectThreshold}. */
export interface SelectThresholdOptions {
  readonly rule: RegulariseRule
  /** The candidate levels (default 21 thresholds from 0 to the largest off-diagonal entry, or the lags 0 to p - 1 for the band rules). */
  readonly levels?: TensorLike
  /** The number of random splits (default 20). */
  readonly splits?: number
  /** The key of the splits. */
  readonly key: Key
  /** The scale of a threshold (default `'covariance'`). */
  readonly scale?: 'covariance' | 'correlation'
}

/** The result of {@link selectThreshold}. */
export interface ThresholdSelection {
  /** The level with the smallest risk. */
  readonly level: number
  /** The candidate levels `[L]`. */
  readonly levels: Value
  /** The cross-validated risk of each level, the mean over the splits of the squared Frobenius distance `[L]`. */
  readonly risk: Value
}

/** The covariance of a block of rows (divisor m, the block's own mean removed). */
function blockCovariance(x: Value): Value {
  const m = x.shape[0] ?? 1
  const centred = sub(x, mean(x, 0, true))
  return div(matmul(transpose(centred), centred), m)
}

/**
 * Choose the level of a regularisation by Bickel and Levina's (2008) random splitting: the rows are split many times into
 * a part of n (1 - 1 / log n) rows, whose covariance is regularised at each candidate level, and the rest, whose sample
 * covariance is the target; the level with the smallest mean squared Frobenius distance to the target is chosen.
 *
 * @param x - Observations `[n, p]`.
 * @param options - `rule`, `levels`, `splits`, `key` and `scale`.
 * @returns The chosen level, the candidates and their risks.
 * @throws OmaiError with code `value` for fewer than four observations or no candidate level.
 * @index function Bickel-Levina choice of a covariance threshold or bandwidth by random splitting.
 * @example
 * ```ts
 * import { selectThreshold } from 'omai-engine/covariance'
 * import { key } from 'omai-engine/random'
 * selectThreshold([[1, 0.2], [-1, 0.1], [0.5, -0.4], [-0.5, 0.3], [0.2, 0.9], [-0.2, -0.8]], { rule: 'hard', key: key(0), splits: 3 }).levels.shape // => [21]
 * ```
 */
export function selectThreshold(x: TensorLike, options: SelectThresholdOptions): ThresholdSelection {
  const data = asTensor(x)
  if (data.shape.length !== 2) throw new OmaiError('shape', 'selectThreshold: x must be a matrix')
  const [n = 0, p = 0] = data.shape
  if (n < 4) throw new OmaiError('value', 'selectThreshold: needs at least four observations')
  const splits = options.splits ?? 20
  const first = Math.min(n - 2, Math.max(2, Math.round(n * (1 - 1 / Math.log(n)))))
  const full = blockCovariance(data)
  const band = options.rule === 'band' || options.rule === 'taper'
  let levels: Value
  if (options.levels !== undefined) levels = asTensor(options.levels)
  else if (band) levels = arange(p)
  else {
    levels = linspace(0, item(max(mul(abs(full), sub(1, eye(p))))), 21)
  }
  const grid = toFlat(levels)
  if (grid.length === 0) throw new OmaiError('value', 'selectThreshold: no candidate levels')
  const risks = grid.map(() => 0)
  for (let r = 0; r < splits; r++) {
    const order = permutation(foldIn(options.key, r), n)
    const train = blockCovariance(take(data, take(order, arange(first)), 0))
    const test = blockCovariance(take(data, take(order, arange(first, n)), 0))
    for (const [l, level] of grid.entries()) {
      const regularised = regulariseCovariance(train, {
        rule: options.rule,
        level,
        ...(options.scale === undefined ? {} : { scale: options.scale }),
      })
      const delta = sub(regularised, test)
      risks[l] = (risks[l] ?? 0) + item(sum(mul(delta, delta))) / splits
    }
  }
  const risk = asTensor(risks)
  return { level: grid[item(argmin(risk))] ?? 0, levels, risk }
}
