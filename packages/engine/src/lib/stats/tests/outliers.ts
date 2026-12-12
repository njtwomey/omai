/**
 * Tests for outliers in a univariate sample from a normal population: Grubbs' test for a single outlier (the largest
 * deviation from the mean in units of the standard deviation, against a critical value from Student's t) and Rosner's
 * generalised extreme studentised deviate test, which finds up to a stated number of outliers without the masking that
 * repeating Grubbs' test suffers from.
 */

import { type Alternative, meanOf, OmaiError, type TestResult, varianceOf } from '../../base/index.ts'
import type { TensorLike } from '../../tensor/index.ts'
import { sample, tPpf, tSf } from '../_util.ts'
import { resolveAlternative, testResult } from './result.ts'

/** Options of {@link grubbsTest}. */
export interface GrubbsOptions {
  /** The significance level used for the critical value (default 0.05). */
  readonly alpha?: number
  /** `two-sided` (default): the largest absolute deviation; `greater`: the largest value; `less`: the smallest. */
  readonly alternative?: Alternative
}

/** The critical value of Grubbs' statistic for a sample of `n` at level `alpha`. */
function grubbsCritical(n: number, alpha: number, twoSided: boolean): number {
  const t = tPpf(n - 2, 1 - alpha / (twoSided ? 2 * n : n))
  return ((n - 1) / Math.sqrt(n)) * Math.sqrt((t * t) / (n - 2 + t * t))
}

/**
 * Grubbs' test for one outlier (Grubbs 1950): `G = max |x_i - mean| / s` (or the largest deviation on one side) against
 * `(n - 1) / sqrt(n) sqrt(t^2 / (n - 2 + t^2))`, with `t` the `1 - alpha / (2n)` quantile of Student's t on `n - 2` degrees of
 * freedom (`1 - alpha / n` for a one-sided test). The p-value is `n` times the t tail probability of the equivalent t statistic
 * (twice that for two sides), capped at 1. Assumes the sample is normal apart from the possible outlier.
 *
 * @param x - The sample, at least three values.
 * @param options - The level of the critical value and the alternative.
 * @returns The test result with the statistic `G`, the p-value, `df = n - 2`, plus `index` of the suspect observation and the
 *   `critical` value at `alpha` (the outlier is declared when `G > critical`).
 * @throws OmaiError with code `value` for fewer than three values or an alpha outside (0, 1).
 * @reference Grubbs (1950), Sample criteria for testing outlying observations.
 * @index function Grubbs' test for a single outlier in a normal sample.
 * @example
 * ```ts
 * import { grubbsTest } from 'omai-engine/stats/tests'
 * const r = grubbsTest([199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18, 245.57])
 * [r.index, Math.round(r.statistic * 1e4) / 1e4, Math.round(r.critical * 1e4) / 1e4] // => [7, 2.4688, 2.1266]
 * ```
 */
export function grubbsTest(
  x: TensorLike,
  options: GrubbsOptions = {},
): TestResult & { readonly index: number; readonly critical: number } {
  const alternative = resolveAlternative(options.alternative)
  const alpha = options.alpha ?? 0.05
  if (!(alpha > 0 && alpha < 1)) throw new OmaiError('value', `grubbsTest: alpha must be in (0, 1), got ${alpha}`)
  const data = sample('grubbsTest', x, 3, true)
  const n = data.length
  const mean = meanOf(data)
  const sd = Math.sqrt(varianceOf(data, 1))
  let index = 0
  let best = Number.NEGATIVE_INFINITY
  for (const [i, v] of data.entries()) {
    const score = alternative === 'greater' ? v - mean : alternative === 'less' ? mean - v : Math.abs(v - mean)
    if (score > best) {
      best = score
      index = i
    }
  }
  const g = best / sd
  const room = (n - 1) ** 2 - n * g * g
  const tStatistic = room > 0 ? Math.sqrt((n * (n - 2) * g * g) / room) : Number.POSITIVE_INFINITY
  const sides = alternative === 'two-sided' ? 2 : 1
  const pValue = Math.min(1, sides * n * tSf(n - 2, tStatistic))
  return {
    ...testResult({ test: "Grubbs' test", statistic: g, pValue, alternative, df: n - 2 }),
    index,
    critical: grubbsCritical(n, alpha, alternative === 'two-sided'),
  }
}

/** Options of {@link generalisedEsd}. */
export interface EsdOptions {
  /** The most outliers to look for. */
  readonly maxOutliers: number
  /** The significance level (default 0.05). */
  readonly alpha?: number
}

/** The result of {@link generalisedEsd}. */
export interface EsdResult {
  /** The statistic `R_i` of each step: the largest absolute deviation in units of the standard deviation of what remained. */
  readonly statistics: readonly number[]
  /** The critical value `lambda_i` of each step. */
  readonly criticals: readonly number[]
  /** The index in `x` of the observation removed at each step. */
  readonly removed: readonly number[]
  /** The indices of the outliers: the first `j` removed, for the largest `j` with `R_j > lambda_j`. */
  readonly outliers: readonly number[]
}

/**
 * The generalised extreme studentised deviate test (Rosner 1983) for up to `maxOutliers` outliers: remove the observation
 * farthest from the mean of those left, `maxOutliers` times, recording `R_i = max |x - mean| / s`, and compare each with
 * `lambda_i = (n - i) t / sqrt((n - i - 1 + t^2)(n - i + 1))`, `t` the `1 - alpha / (2 (n - i + 1))` quantile of Student's t on
 * `n - i - 1` degrees of freedom. The outliers are the first `j` removed for the largest `j` with `R_j > lambda_j`: a small
 * statistic at step `i` does not hide later outliers.
 *
 * @param x - The sample.
 * @param options - The most outliers to look for and the level.
 * @returns The statistics, critical values, removal order and the outliers.
 * @throws OmaiError with code `value` unless `1 <= maxOutliers <= n - 2` and alpha is in (0, 1).
 * @reference Rosner (1983), Percentage points for a generalized ESD many-outlier procedure.
 * @index function Generalised ESD test for up to r outliers in a normal sample.
 * @example
 * ```ts
 * import { generalisedEsd } from 'omai-engine/stats/tests'
 * const r = generalisedEsd([1, 1.1, 0.9, 1.05, 0.95, 1, 1.02, 0.98, 9, 12], { maxOutliers: 3 })
 * r.outliers // => [9, 8]
 * ```
 */
export function generalisedEsd(x: TensorLike, options: EsdOptions): EsdResult {
  const alpha = options.alpha ?? 0.05
  const data = sample('generalisedEsd', x, 3, true)
  const n = data.length
  const r = options.maxOutliers
  if (!Number.isInteger(r) || r < 1 || r > n - 2)
    throw new OmaiError('value', `generalisedEsd: maxOutliers must be an integer in [1, ${n - 2}], got ${r}`)
  if (!(alpha > 0 && alpha < 1)) throw new OmaiError('value', `generalisedEsd: alpha must be in (0, 1), got ${alpha}`)
  const remaining = [...data.keys()]
  const statistics: number[] = []
  const criticals: number[] = []
  const removed: number[] = []
  for (let i = 1; i <= r; i++) {
    const values = remaining.map((k) => data[k] as number)
    const mean = meanOf(values)
    const sd = Math.sqrt(varianceOf(values, 1))
    let at = 0
    let far = Number.NEGATIVE_INFINITY
    for (const [j, v] of values.entries()) {
      if (Math.abs(v - mean) > far) {
        far = Math.abs(v - mean)
        at = j
      }
    }
    statistics.push(far / sd)
    const t = tPpf(n - i - 1, 1 - alpha / (2 * (n - i + 1)))
    criticals.push(((n - i) * t) / Math.sqrt((n - i - 1 + t * t) * (n - i + 1)))
    removed.push(remaining[at] as number)
    remaining.splice(at, 1)
  }
  let count = 0
  for (let i = 0; i < r; i++) if ((statistics[i] as number) > (criticals[i] as number)) count = i + 1
  return { statistics, criticals, removed, outliers: removed.slice(0, count) }
}
