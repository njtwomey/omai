/**
 * The shared result shapes: an `Estimate` (a value with its standard error and interval), the `TestResult` every
 * statistical test returns, and the `MetricSpec` and `MetricResult` that let tuners and reports use any metric, plus
 * `estimate` and `formatResult` to build and display them.
 *
 * @index structure Estimate, TestResult and MetricResult records shared across domains.
 */

import { OmaiError } from './errors.ts'
import { type Alternative, defaultConfidenceLevel, resolveConfidenceLevel } from './options.ts'

/**
 * An estimate with its uncertainty: the shape shared by every metric, test effect size and summary statistic.
 *
 * @concept estimates
 */
export interface Estimate {
  readonly value: number
  readonly standardError?: number
  readonly interval?: readonly [number, number]
  readonly level?: number
  readonly method?: string
}

/**
 * The result of every statistical test in omai.
 *
 * @concept hypothesis-testing
 */
export interface TestResult {
  readonly test: string
  readonly statistic: number
  readonly pValue: number
  /**
   * `'undefined'` when the test is not defined for the data (a constant sample, an empty row: the statistic or the
   * p-value is NaN), so "no evidence" and "no test" can be told apart; absent when the test is defined. `rejects` is
   * false for an undefined test.
   */
  readonly status?: 'undefined'
  readonly alternative: Alternative
  readonly df?: number | readonly number[]
  readonly effectSize?: Estimate & { readonly name: string }
  readonly estimate?: Estimate
  readonly assumptions?: Readonly<Record<string, boolean | number | string>>
  readonly method?: string
}

/** Which direction of a metric is better. */
export type MetricDirection = 'higher' | 'lower'

/**
 * The declaration of a metric: what it consumes and which way is better, so tuners and reports can use any metric.
 *
 * @concept evaluation-metrics
 */
export interface MetricSpec {
  readonly name: string
  readonly direction: MetricDirection
  readonly range: readonly [number, number]
  readonly inputs: 'labels' | 'scores' | 'probabilities' | 'distributions' | 'values' | 'rankings' | 'sets'
  readonly category: string
  readonly concept?: string
}

/**
 * The result of a metric: an estimate plus optional breakdowns (per class, per sample, per group).
 *
 * @concept evaluation-metrics
 */
export interface MetricResult {
  readonly metric: string
  readonly estimate: Estimate
  readonly n: number
  readonly breakdown?: Readonly<Record<string, number>>
}

/**
 * Build an {@link Estimate} from a value and an optional standard error, adding a normal-approximation interval.
 *
 * @param value - The point estimate.
 * @param standardError - Its standard error, if known.
 * @param level - The interval's coverage (default 0.95).
 * @returns The estimate.
 * @throws OmaiError with code `value` when a standard error is given and it is negative or `level` is not in (0, 1).
 * @example
 * ```ts
 * import { estimate } from 'omai-engine/base'
 * estimate(1, 0.5).interval // => [0.020018, 1.979982]
 * ```
 */
export function estimate(value: number, standardError?: number, level = 0.95): Estimate {
  if (standardError === undefined) return { value }
  // A negative standard error used to give a reversed interval (lower above upper); NaN is kept (the interval is NaN).
  if (standardError < 0) {
    throw new OmaiError('value', `estimate: standardError must be non-negative, got ${standardError}`, { standardError })
  }
  resolveConfidenceLevel(level)
  const z = normalQuantile(0.5 + level / 2)
  return {
    value,
    standardError,
    interval: [value - z * standardError, value + z * standardError],
    level,
    method: 'normal approximation',
  }
}

/**
 * Format any result for display: an estimate with its interval, or a test with its statistic and p-value.
 *
 * @param result - An estimate, a test result or a metric result.
 * @param digits - Significant digits (default 4).
 * @returns A one-line description.
 * @example
 * ```ts
 * import { formatResult } from 'omai-engine/base'
 * formatResult({ value: 0.25, interval: [0.2, 0.3], level: 0.95 }) // => '0.25 (95% CI 0.2 to 0.3)'
 * ```
 */
export function formatResult(result: Estimate | TestResult | MetricResult, digits = 4): string {
  const f = (x: number): string => String(Number(x.toPrecision(digits)))
  if ('pValue' in result) return `${result.test}: statistic ${f(result.statistic)}, p = ${f(result.pValue)}`
  const e = 'estimate' in result ? result.estimate : result
  const head = 'metric' in result ? `${result.metric} ` : ''
  if (e.interval === undefined) return `${head}${f(e.value)}`
  const pct = Math.round((e.level ?? defaultConfidenceLevel) * 100)
  return `${head}${f(e.value)} (${pct}% CI ${f(e.interval[0])} to ${f(e.interval[1])})`
}

// The normal quantile by Wichura's algorithm AS241 (PPND16), accurate to about 1e-16 relative everywhere (scipy's `ndtri` is
// the reference; the tests compare at 1e-14). `base` sits below `numerics`, so the `ndtri` of numerics/special cannot be
// imported (it refines a rational start with Halley steps on `erfc`); AS241 is a pure rational approximation and needs
// nothing. It replaces Acklam's approximation, whose relative error was 1.15e-9.
const CENTRAL_A = [
  3.387132872796366608, 133.14166789178437745, 1971.5909503065514427, 13731.693765509461125, 45921.953931549871457,
  67265.770927008700853, 33430.575583588128105, 2509.0809287301226727,
] as const
const CENTRAL_B = [
  1, 42.313330701600911252, 687.1870074920579083, 5394.1960214247511077, 21213.794301586595867, 39307.89580009271061,
  28729.085735721942674, 5226.495278852854561,
] as const
const MIDDLE_C = [
  1.42343711074968357734, 4.6303378461565452959, 5.7694972214606914055, 3.64784832476320460504, 1.27045825245236838258,
  0.24178072517745061177, 0.0227238449892691845833, 7.7454501427834140764e-4,
] as const
const MIDDLE_D = [
  1, 2.05319162663775882187, 1.6763848301838038494, 0.68976733498510000455, 0.14810397642748007459,
  0.0151986665636164571966, 5.475938084995344946e-4, 1.05075007164441684324e-9,
] as const
const TAIL_E = [
  6.6579046435011037772, 5.4637849111641143699, 1.7848265399172913358, 0.29656057182850489123, 0.026532189526576123093,
  0.0012426609473880784386, 2.71155556874348757815e-5, 2.01033439929228813265e-7,
] as const
const TAIL_F = [
  1, 0.59983220655588793769, 0.13692988092273580531, 0.0148753612908506148525, 7.868691311456132591e-4,
  1.8463183175100546818e-5, 1.4215117583164458887e-7, 2.04426310338993978564e-15,
] as const

/** A polynomial of degree 7 by Horner's rule, coefficients from the constant term up. */
function poly7(c: readonly [number, number, number, number, number, number, number, number], x: number): number {
  const [c0, c1, c2, c3, c4, c5, c6, c7] = c
  return c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * (c6 + x * c7))))))
}

function normalQuantile(p: number): number {
  const q = p - 0.5
  if (Math.abs(q) <= 0.425) {
    const r = 0.180625 - q * q
    return (q * poly7(CENTRAL_A, r)) / poly7(CENTRAL_B, r)
  }
  const r0 = Math.sqrt(-Math.log(q < 0 ? p : 1 - p))
  let value: number
  if (r0 <= 5) {
    const r = r0 - 1.6
    value = poly7(MIDDLE_C, r) / poly7(MIDDLE_D, r)
  } else {
    const r = r0 - 5
    value = poly7(TAIL_E, r) / poly7(TAIL_F, r)
  }
  return q < 0 ? -value : value
}
