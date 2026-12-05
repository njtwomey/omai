// The cross-validation criteria of a univariate Gaussian kernel bandwidth (leave-one-out likelihood and the least-squares
// criterion of density.ts) as functions of log h, with their derivatives, written as fused loops over the pairs of
// observations instead of a dozen tensor operations on n x n matrices. Each function performs, pair by pair and in the same
// order, the arithmetic that the tensor expressions and their reverse-mode derivatives performed (sums in ascending storage
// order from zero, the products of the derivative rules in the order of the rules), so values and derivatives equal the
// expressions with their sums taken in that order to the last bit. The tensor `sum` itself adds along a contiguous axis in
// numpy's blocked pairwise order, so against the expressions as they are the loops agree to a few units in the last place (a
// pairwise sum over the n x n pairs would need the pairs in memory, which the loops avoid); density.test.ts keeps the tensor
// expressions as the reference, and _bandwidth.test.ts both comparisons.

/** The two criteria, as in `BandwidthCriterion`. */
export type CriterionMethod = 'likelihood' | 'least-squares'

/** A criterion and its derivative as functions of log h. */
export interface CriterionFunctions {
  /** The criterion, to be maximised. */
  readonly value: (logBandwidth: number) => number
  /** The derivative of the criterion with respect to log h. */
  readonly slope: (logBandwidth: number) => number
}

// Up to this many observations the kernel matrix of the likelihood is kept between its row sums and the derivative pass (n * n
// numbers: 32 MB at 2,048); above it the derivative pass takes the exponentials again (the same values).
const KEEP_KERNEL_UP_TO = 2048

/**
 * The leave-one-out log-likelihood sum_i log sum_(j != i) K_ij - n log (h (n - 1) sqrt(2 pi)), with K_ij = exp(-(x_i - x_j)^2 /
 * (2 h^2)), and its derivative in log h. The row sums take each pair once (K is symmetric, and each row still adds its terms in
 * the order of j, which is the order of the sum over a row of the matrix).
 */
function likelihoodFunctions(a: Float64Array, keepKernelUpTo: number): CriterionFunctions {
  const n = a.length
  const c = (n - 1) * Math.sqrt(2 * Math.PI)
  const rows = new Float64Array(n)
  let kept: Float64Array | undefined
  const rowSums = (s: number, keep: Float64Array | undefined): void => {
    rows.fill(0)
    for (let i = 0; i < n; i++) {
      const ai = a[i] ?? 0
      // The terms of the earlier rows (j < i) are in rows[i] already, in the order of j; then the diagonal, which is masked.
      let acc = (rows[i] ?? 0) + Math.exp(-0 * s) * 0
      for (let j = i + 1; j < n; j++) {
        const k = Math.exp(-((ai - (a[j] ?? 0)) ** 2) * s)
        acc += k
        rows[j] = (rows[j] ?? 0) + k
        if (keep !== undefined) {
          keep[i * n + j] = k
          keep[j * n + i] = k
        }
      }
      rows[i] = acc
    }
  }
  return {
    value: (lh) => {
      rowSums(0.5 * Math.exp(lh * -2), undefined)
      const t = Math.log(Math.exp(lh) * c)
      let acc = 0
      for (let i = 0; i < n; i++) acc += Math.log(rows[i] ?? 0) - t
      return acc
    },
    slope: (lh) => {
      const e2 = Math.exp(lh * -2)
      const s = 0.5 * e2
      if (n <= keepKernelUpTo) kept ??= new Float64Array(n * n)
      rowSums(s, kept)
      // The cotangent of s: the sum over the n x n pairs, in row order, of (1 / rows_i * mask) * K_ij * (-D_ij).
      let acc = 0
      for (let i = 0; i < n; i++) {
        const inv = 1 / (rows[i] ?? 0)
        const ai = a[i] ?? 0
        for (let j = 0; j < n; j++) {
          const d2 = (ai - (a[j] ?? 0)) ** 2
          const k = kept !== undefined && i !== j ? (kept[i * n + j] ?? 0) : Math.exp(-d2 * s)
          acc += inv * (i === j ? 0 : 1) * k * -d2
        }
      }
      const e1 = Math.exp(lh)
      const m1 = e1 * c
      const viaBandwidth = (-n / m1) * c * e1
      const viaScale = acc * 0.5 * e2 * -2
      return viaBandwidth + viaScale
    },
  }
}

/**
 * The least-squares criterion (the leave-one-out density estimate times two, minus the integral of the square of the
 * estimate) / h, negated for maximising: ((2 / (n (n - 1) sqrt(2 pi))) sum_(i != j) exp(-D_ij / (4 h^2)) - (1 / (n^2 sqrt(4 pi)))
 * sum_ij exp(-D_ij / (8 h^2))) / h, with its derivative in log h.
 */
function leastSquaresFunctions(a: Float64Array): CriterionFunctions {
  const n = a.length
  const c1 = 1 / (n * n * Math.sqrt(4 * Math.PI))
  const c2 = 2 / (n * (n - 1) * Math.sqrt(2 * Math.PI))
  return {
    value: (lh) => {
      const e2 = Math.exp(lh * -2)
      const s25 = 0.25 * e2
      const s50 = 0.5 * e2
      let sum25 = 0
      let sum50 = 0
      for (let i = 0; i < n; i++) {
        const ai = a[i] ?? 0
        for (let j = 0; j < n; j++) {
          const nd = -((ai - (a[j] ?? 0)) ** 2)
          sum25 += Math.exp(nd * s25)
          sum50 += Math.exp(nd * s50) * (i === j ? 0 : 1)
        }
      }
      const h = Math.exp(lh)
      return 0 + (sum50 * c2 - sum25 * c1) / h
    },
    slope: (lh) => {
      const e2 = Math.exp(lh * -2)
      const s25 = 0.25 * e2
      const s50 = 0.5 * e2
      const h = Math.exp(lh)
      const g = 1 / h
      const g25 = -g * c1
      const g50 = g * c2
      let sum25 = 0
      let sum50 = 0
      let ct25 = 0
      let ct50 = 0
      for (let i = 0; i < n; i++) {
        const ai = a[i] ?? 0
        for (let j = 0; j < n; j++) {
          const nd = -((ai - (a[j] ?? 0)) ** 2)
          const m = i === j ? 0 : 1
          const k25 = Math.exp(nd * s25)
          const k50 = Math.exp(nd * s50)
          sum25 += k25
          sum50 += k50 * m
          ct25 += g25 * k25 * nd
          ct50 += g50 * m * k50 * nd
        }
      }
      const v = (sum50 * c2 - sum25 * c1) / h
      const viaScale50 = ct50 * 0.5 * e2 * -2
      const viaScale25 = ct25 * 0.25 * e2 * -2
      const viaBandwidth = -(v / h) * h
      return viaScale50 + viaScale25 + viaBandwidth
    },
  }
}

/**
 * The cross-validation criterion of a sample as a function of log h, and its derivative (the arithmetic of the tensor
 * expressions they replace, fused: see the top of the file).
 *
 * @param a - The sample (at least two observations).
 * @param method - `'likelihood'` or `'least-squares'`.
 * @param keepKernelUpTo - For the likelihood: up to this many observations the derivative reads back the kernel values of the
 * row sums (default 2,048); above it recomputes them. The values are the same.
 * @returns The criterion and its derivative in log h.
 */
export function bandwidthCriterionFunctions(
  a: Float64Array,
  method: CriterionMethod,
  keepKernelUpTo: number = KEEP_KERNEL_UP_TO,
): CriterionFunctions {
  return method === 'likelihood' ? likelihoodFunctions(a, keepKernelUpTo) : leastSquaresFunctions(a)
}
