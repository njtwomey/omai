// Private helpers of the survival domain: scalar views of the special functions that p-values and intervals need, and
// the symmetric positive-definite inverse the covariances come from.
import { argsortOf, OmaiError, type TestResult } from '../base/index.ts'
import { dpotrf, dpotrs } from '../numerics/linalg/index.ts'
import { chdtrc, ndtr, ndtri } from '../numerics/special/index.ts'
import { item } from '../tensor/index.ts'

export { ndtrOf as normCdf } from '../numerics/special/scalar.ts'
export const normSf = (x: number): number => item(ndtr(-x))
export const normPpf = (p: number): number => item(ndtri(p))
export const chi2Sf = (df: number, x: number): number => item(chdtrc(df, x))

/** The inverse of a symmetric positive-definite matrix (row-major, `n x n`), or `undefined` when it is not. */
export function inverseSpd(a: ArrayLike<number>, n: number): Float64Array | undefined {
  const { factor, info } = dpotrf(a, n)
  if (info !== 0) return undefined
  const out = new Float64Array(n * n)
  for (let c = 0; c < n; c++) {
    const e = new Float64Array(n)
    e[c] = 1
    const col = dpotrs(factor, e, n)
    for (let r = 0; r < n; r++) out[r * n + c] = col[r] ?? 0
  }
  return out
}

/** A matrix of numbers as rows of arrays. */
export function rowsOfMatrix(a: ArrayLike<number>, n: number): number[][] {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => a[i * n + j] ?? Number.NaN))
}

/** Throw unless `ok`, with a `value` error. */
export function require(ok: boolean, message: string): void {
  if (!ok) throw new OmaiError('value', message)
}

/**
 * Dense ranks from 1 of the distinct values (equal values share one, -0 and +0 alike); NaN has rank 0. `distinct` is
 * the number of distinct non-NaN values.
 */
export function denseRanks(values: Float64Array): { rank: Int32Array; distinct: number } {
  const rank = new Int32Array(values.length)
  let distinct = 0
  let last = Number.NaN
  for (const id of argsortOf(values)) {
    const v = values[id] as number
    if (Number.isNaN(v)) continue
    if (distinct === 0 || v !== last) {
      distinct++
      last = v
    }
    rank[id] = distinct
  }
  return { rank, distinct }
}

/** The quadratic form a' M a for a symmetric row-major p x p matrix M. */
export function quadraticForm(a: ArrayLike<number>, inv: ArrayLike<number>, p: number): number {
  let s = 0
  for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) s += (a[i] ?? 0) * (inv[i * p + j] ?? 0) * (a[j] ?? 0)
  return s
}

/** The result of a chi-square test of a statistic on df degrees of freedom. */
export function chiSquareTest(name: string, statistic: number, df: number, method: string): TestResult {
  return { test: name, statistic, pValue: chi2Sf(df, statistic), alternative: 'greater', df, method }
}
