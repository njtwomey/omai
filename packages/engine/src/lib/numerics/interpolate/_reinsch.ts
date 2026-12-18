// The Reinsch form of the cubic smoothing spline (Reinsch 1967; Green and Silverman, "Nonparametric Regression and Generalized
// Linear Models", 1994, section 2.3): with Q (n x n - 2, three bands) and R (n - 2 x n - 2, tridiagonal) from the knot spacings, the
// fitted values of sum w_i (y_i - g_i)^2 + lam g^T K g, K = Q R^-1 Q^T, are g = y - lam W^-1 Q gamma where
// (R + lam Q^T W^-1 Q) gamma = Q^T y. That matrix is pentadiagonal and positive definite, so one penalty costs O(n): its LDL^T
// factor, the solve, and the diagonal of the smoother matrix (its trace is the degrees of freedom, and with the residuals it
// gives the GCV score) from the band of the inverse (Hutchinson and de Hoog). The dense n x n route costs O(n^3) per penalty.
// The bands are raw Float64Arrays: these are the O(n) inner loops of the search over penalties, and the kernels they call are the
// banded ones of `linalg/_banded.ts`.
import { OmaiError } from '../../base/index.ts'
import { add, div, fromStorage, mul, pad, sliceAxis, stack, sub, type Value } from '../../tensor/index.ts'
import { bandedInverseKernel, bandedLdlKernel, bandedLdlSolveKernel } from '../linalg/_banded.ts'
import { solveBanded } from '../linalg/index.ts'

/** The bands of Q, R and Q^T W^-1 Q for given knots and weights (what does not depend on the penalty or on y). */
export interface ReinschSystem {
  /** The number of points n; the matrices have n - 2 columns. */
  readonly n: number
  /** Column j of Q holds a[j], b[j], c[j] in rows j, j + 1, j + 2. */
  readonly a: Float64Array
  readonly b: Float64Array
  readonly c: Float64Array
  /** R: its diagonal and its first super-diagonal (r1[j] = R[j, j + 1], the last entry 0). */
  readonly r0: Float64Array
  readonly r1: Float64Array
  /** Q^T W^-1 Q: the diagonal and the first two sub-diagonals (e1[j] = E[j + 1, j], e2[j] = E[j + 2, j]; the unused ends 0). */
  readonly e0: Float64Array
  readonly e1: Float64Array
  readonly e2: Float64Array
  /** The weights. */
  readonly w: Float64Array
}

/**
 * The system of knots `xs` (strictly increasing, n >= 3) and weights `w` (positive, one per point).
 */
export function reinschSystem(xs: ArrayLike<number>, w: ArrayLike<number>): ReinschSystem {
  const n = xs.length
  const p = n - 2
  const h = new Float64Array(n - 1)
  for (let i = 0; i < n - 1; i++) h[i] = (xs[i + 1] ?? 0) - (xs[i] ?? 0)
  const a = new Float64Array(p)
  const b = new Float64Array(p)
  const c = new Float64Array(p)
  const r0 = new Float64Array(p)
  const r1 = new Float64Array(p)
  for (let j = 0; j < p; j++) {
    const h0 = h[j] ?? 1
    const h1 = h[j + 1] ?? 1
    a[j] = 1 / h0
    b[j] = -1 / h0 - 1 / h1
    c[j] = 1 / h1
    r0[j] = (h0 + h1) / 3
    if (j + 1 < p) r1[j] = h1 / 6
  }
  const wv = Float64Array.from(w)
  const e0 = new Float64Array(p)
  const e1 = new Float64Array(p)
  const e2 = new Float64Array(p)
  for (let j = 0; j < p; j++) {
    const w0 = wv[j] ?? 1
    const w1 = wv[j + 1] ?? 1
    const w2 = wv[j + 2] ?? 1
    e0[j] = (a[j] ?? 0) ** 2 / w0 + (b[j] ?? 0) ** 2 / w1 + (c[j] ?? 0) ** 2 / w2
    if (j + 1 < p) e1[j] = ((b[j] ?? 0) * (a[j + 1] ?? 0)) / w1 + ((c[j] ?? 0) * (b[j + 1] ?? 0)) / w2
    if (j + 2 < p) e2[j] = ((c[j] ?? 0) * (a[j + 2] ?? 0)) / w2
  }
  return { n, a, b, c, r0, r1, e0, e1, e2, w: wv }
}

/** Q^T y (n - 2 entries). */
export function reinschQt(system: ReinschSystem, y: ArrayLike<number>): Float64Array {
  const p = system.n - 2
  const out = new Float64Array(p)
  for (let j = 0; j < p; j++)
    out[j] =
      (system.a[j] ?? 0) * (y[j] ?? 0) + (system.b[j] ?? 0) * (y[j + 1] ?? 0) + (system.c[j] ?? 0) * (y[j + 2] ?? 0)
  return out
}

/** Q gamma (n entries). */
function reinschQ(system: ReinschSystem, gamma: Float64Array): Float64Array {
  const p = system.n - 2
  const out = new Float64Array(system.n)
  for (let j = 0; j < p; j++) {
    const g = gamma[j] ?? 0
    out[j] = (out[j] ?? 0) + (system.a[j] ?? 0) * g
    out[j + 1] = (out[j + 1] ?? 0) + (system.b[j] ?? 0) * g
    out[j + 2] = (out[j + 2] ?? 0) + (system.c[j] ?? 0) * g
  }
  return out
}

/** The lower band (3 rows, `[k * p + j] = M[j + k, j]`) of R + lam Q^T W^-1 Q. */
function reinschBand(system: ReinschSystem, lam: number): Float64Array {
  const p = system.n - 2
  const band = new Float64Array(3 * p)
  for (let j = 0; j < p; j++) {
    band[j] = (system.r0[j] ?? 0) + lam * (system.e0[j] ?? 0)
    band[p + j] = (system.r1[j] ?? 0) + lam * (system.e1[j] ?? 0)
    band[2 * p + j] = lam * (system.e2[j] ?? 0)
  }
  return band
}

/** What one penalty gives: the weighted residual sum of squares, and the trace of the smoother matrix. */
export interface ReinschScore {
  readonly rss: number
  /** The trace of the smoother matrix: the effective degrees of freedom. */
  readonly trace: number
  /** n minus the trace, computed directly (lam times the sum, not as a difference of nearly equal numbers). */
  readonly deficit: number
}

/**
 * The residual sum of squares sum w_i (y_i - g_i)^2 and the trace of the smoother matrix S = (W + lam K)^-1 W at penalty lam, for
 * the data whose Q^T y is `qty`: O(n). The residuals are lam W^-1 Q gamma exactly (not y - g), and the trace is
 * n - lam sum_i (Q M^-1 Q^T)_ii / w_i from the band of M^-1.
 */
export function reinschScore(system: ReinschSystem, lam: number, qty: Float64Array): ReinschScore {
  const n = system.n
  const p = n - 2
  const { l, d } = bandedLdlKernel(reinschBand(system, lam), 2, p)
  const gamma = bandedLdlSolveKernel(l, d, 2, p, qty)
  const q = reinschQ(system, gamma)
  let rss = 0
  for (let i = 0; i < n; i++) rss += (lam * lam * (q[i] ?? 0) ** 2) / (system.w[i] ?? 1)
  const inverse = bandedInverseKernel(l, d, 2, p)
  const sigma = (u: number, v: number): number => (u < v ? inverse[(v - u) * p + u] : inverse[(u - v) * p + v]) ?? 0
  // Row i of Q has a[i] in column i, b[i - 1] in column i - 1 and c[i - 2] in column i - 2 (those inside 0..p - 1).
  const entry = (column: number, offset: number): number =>
    offset === 0 ? (system.a[column] ?? 0) : offset === 1 ? (system.b[column] ?? 0) : (system.c[column] ?? 0)
  let spread = 0
  for (let i = 0; i < n; i++) {
    let diagonal = 0
    for (let s = 0; s < 3; s++) {
      const cs = i - s
      if (cs < 0 || cs >= p) continue
      for (let t = 0; t < 3; t++) {
        const ct = i - t
        if (ct < 0 || ct >= p) continue
        diagonal += entry(cs, s) * entry(ct, t) * sigma(cs, ct)
      }
    }
    spread += diagonal / (system.w[i] ?? 1)
  }
  return { rss, trace: n - lam * spread, deficit: lam * spread }
}

/** The values moved `by` places towards the end, zeros entering at the start. */
function shifted(values: Float64Array, by: number): Float64Array {
  const out = new Float64Array(values.length)
  for (let i = by; i < values.length; i++) out[i] = values[i - by] ?? 0
  return out
}

/** A Float64Array as a float64 vector tensor. */
const vector = (values: Float64Array): Value => fromStorage(values, [values.length], 'float64')

/**
 * The fitted values g = y - lam W^-1 Q gamma at penalty lam as tensor operations, so that y may be traced: the map from y to g is linear
 * (the band solve is `solveBanded`, whose derivative rules apply), and the derivative is the one of the smoother matrix at the
 * fixed penalty.
 */
export function reinschFitted(system: ReinschSystem, lam: number, y: Value): Value {
  const n = system.n
  const p = n - 2
  const [a, b, c, w] = [system.a, system.b, system.c, system.w].map(vector) as [Value, Value, Value, Value]
  const qty = add(add(mul(sliceAxis(y, 0, 0, p), a), mul(sliceAxis(y, 0, 1, p + 1), b)), mul(sliceAxis(y, 0, 2, n), c))
  // The pentadiagonal matrix in LAPACK band storage with two sub- and two super-diagonals: ab[2 + i - j, j] = M[i, j].
  const diagonal = add(vector(system.r0), mul(vector(system.e0), lam))
  // The sub-diagonals are stored with their unused ends 0, so the super-diagonals are the same bands moved right by 1 and 2 (a
  // shift of the stored values, which also holds for the three and four points where there is no room to slice).
  const first = add(vector(system.r1), mul(vector(system.e1), lam))
  const second = mul(vector(system.e2), lam)
  const firstUp = add(vector(shifted(system.r1, 1)), mul(vector(shifted(system.e1, 1)), lam))
  const secondUp = mul(vector(shifted(system.e2, 2)), lam)
  const ab = stack([secondUp, firstUp, diagonal, first, second], 0)
  const gamma = solveBanded([2, 2], ab, qty)
  const q = add(add(pad(mul(gamma, a), [[0, 2]]), pad(mul(gamma, b), [[1, 1]])), pad(mul(gamma, c), [[2, 0]]))
  return sub(y, div(mul(q, lam), w))
}

/** Throws `value` unless every weight is finite and positive (W^-1 appears in the system). */
export function assertPositiveWeights(w: ArrayLike<number>, where: string): void {
  for (let i = 0; i < w.length; i++) {
    const v = w[i] ?? 0
    if (!(v > 0) || !Number.isFinite(v))
      throw new OmaiError('value', `${where}: the weights must be finite and positive`)
  }
}
