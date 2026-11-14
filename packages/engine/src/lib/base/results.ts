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
    throw new OmaiError('value', `estimate: standardError must be non-negative, got ${standardError}`, {
      standardError,
    })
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
  3.3871328727963665, 133.14166789178438, 1971.5909503065513, 13731.69376550946, 45921.95393154987, 67265.7709270087,
  33430.57558358813, 2509.0809287301227,
] as const
const CENTRAL_B = [
  1, 42.31333070160091, 687.1870074920579, 5394.196021424751, 21213.794301586597, 39307.89580009271, 28729.085735721943,
  5226.495278852854,
] as const
const MIDDLE_C = [
  1.4234371107496835, 4.630337846156546, 5.769497221460691, 3.6478483247632045, 1.2704582524523684, 0.2417807251774506,
  0.022723844989269184, 0.0007745450142783414,
] as const
const MIDDLE_D = [
  1, 2.053191626637759, 1.6763848301838038, 0.6897673349851, 0.14810397642748008, 0.015198666563616457,
  0.0005475938084995345, 1.0507500716444169e-9,
] as const
const TAIL_E = [
  6.657904643501103, 5.463784911164114, 1.7848265399172913, 0.29656057182850487, 0.026532189526576124,
  0.0012426609473880784, 2.7115555687434876e-5, 2.0103343992922881e-7,
] as const
const TAIL_F = [
  1, 0.599832206555888, 0.1369298809227358, 0.014875361290850615, 0.0007868691311456133, 1.8463183175100548e-5,
  1.421511758316446e-7, 2.0442631033899397e-15,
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
