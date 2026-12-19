/**
 * From pairwise probabilities to one distribution over the classes: the coupling of one-versus-one classifiers, by the
 * second method of Wu, Lin and Weng (libsvm's) or by Hastie and Tibshirani's Bradley-Terry fit.
 */

import { OmaiError } from '../base/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import {
  asTensor,
  concat,
  diag,
  eye,
  full,
  mul,
  neg,
  ones,
  slice,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toArray,
  transpose,
  where,
  zeros,
} from '../tensor/index.ts'

/** The pairwise probabilities as a square matrix. */
function square(r: TensorLike, who: string): { readonly m: Tensor; readonly k: number } {
  const m = asTensor(r, 'float64') as Tensor
  const [k = 0] = m.shape
  if (m.shape.length !== 2 || m.shape[1] !== k || k < 2) throw new OmaiError('shape', `${who}: r must be k x k, k >= 2`)
  return { m, k }
}

/** The matrix Q of the second method: `p' Q p` is the sum of the squared disagreements. */
function disagreement(r: Tensor, k: number): Tensor {
  const flipped = transpose(r)
  const others = sub(1, eye(k))
  // Off the diagonal -r_jt r_tj; on it the sum of r_st squared over the other classes s.
  const off = neg(mul(flipped, r))
  const diagonalSum = sum(mul(others, mul(flipped, flipped)), 1)
  return where(eye(k), diag(diagonalSum), off) as Tensor
}

/**
 * Couple pairwise probabilities into class probabilities (libsvm's `multiclass_probability`, the second method of Wu,
 * Lin and Weng 2004): the distribution p minimising sum_i sum_{j != i} (r_ji p_i - r_ij p_j)^2 subject to sum p = 1.
 * By default it is found by the paper's fixed-point iteration, stopped where libsvm stops it (a tolerance of 0.005 / k,
 * so a probability can be off in the third decimal); `exact` solves the linear system of the optimum instead.
 *
 * @param r - `r[i][j]` is the probability of class i given that the class is i or j (`r[j][i] = 1 - r[i][j]`).
 * @param options - `exact`: solve the `(k + 1)`-dimensional system rather than iterating (default false).
 * @returns The class probabilities.
 * @throws OmaiError `shape` unless `r` is square with at least two classes.
 * @concept support-vector-machines
 * @reference T.-F. Wu, C.-J. Lin and R. C. Weng, Probability estimates for multi-class classification by pairwise
 * coupling (2004).
 * @index function Couple pairwise probabilities into class probabilities (Wu-Lin-Weng).
 * @example
 * ```ts
 * import { pairwiseCoupling } from 'omai-engine/learn'
 * const p = pairwiseCoupling([[0, 0.8, 0.9], [0.2, 0, 0.6], [0.1, 0.4, 0]])
 * p.map((v) => Math.round(v * 1000) / 1000) // => [0.733, 0.175, 0.092]
 * ```
 */
export function pairwiseCoupling(r: TensorLike, options: { readonly exact?: boolean } = {}): number[] {
  const { m, k } = square(r, 'pairwiseCoupling')
  const Q = disagreement(m, k)
  if (options.exact === true) {
    // Q p + b 1 = 0 and 1' p = 1.
    const system = concat([concat([Q, ones([k, 1])], 1), concat([ones([1, k]), zeros([1, 1])], 1)], 0)
    const rhs = concat([zeros([k]), ones([1])], 0)
    return toArray(slice(solve(system, rhs), [0], [k])) as number[]
  }
  const rows = toArray(Q) as number[][]
  const q = (a: number, b: number): number => rows[a]?.[b] ?? 0
  const p = toArray(full([k], 1 / k)) as number[]
  const Qp = toArray(zeros([k])) as number[]
  const eps = 0.005 / k
  let pQp = 0
  for (let iter = 0; iter < Math.max(100, k); iter++) {
    pQp = 0
    for (let t = 0; t < k; t++) {
      Qp[t] = 0
      for (let j = 0; j < k; j++) Qp[t] = (Qp[t] ?? 0) + q(t, j) * (p[j] ?? 0)
      pQp += (p[t] ?? 0) * (Qp[t] ?? 0)
    }
    let maxError = 0
    for (let t = 0; t < k; t++) maxError = Math.max(maxError, Math.abs((Qp[t] ?? 0) - pQp))
    if (maxError < eps) break
    for (let t = 0; t < k; t++) {
      const diff = (-(Qp[t] ?? 0) + pQp) / q(t, t)
      p[t] = (p[t] ?? 0) + diff
      pQp = (pQp + diff * (diff * q(t, t) + 2 * (Qp[t] ?? 0))) / ((1 + diff) * (1 + diff))
      for (let j = 0; j < k; j++) {
        Qp[j] = ((Qp[j] ?? 0) + diff * q(t, j)) / (1 + diff)
        p[j] = (p[j] ?? 0) / (1 + diff)
      }
    }
  }
  return p
}

/** Options of {@link hastieTibshiraniCoupling}. */
export interface BradleyTerryOptions {
  /** The number of rows each pair was judged on, `[k, k]` (default all equal). */
  readonly counts?: TensorLike
  /** The largest change of a probability that ends the iteration (default 1e-12). */
  readonly tol?: number
  readonly maxIterations?: number
}

/**
 * Couple pairwise probabilities by Hastie and Tibshirani's method (1998): fit the Bradley-Terry model, where class i
 * beats j with probability p_i / (p_i + p_j), to the observed `r` by the multiplicative update
 * `p_i <- p_i sum_j n_ij r_ij / sum_j n_ij p_i / (p_i + p_j)`. At the fixed point every class is expected to win as
 * often as it did.
 *
 * @param r - `r[i][j]` is the probability of class i given that the class is i or j.
 * @param options - The counts per pair and the stopping rule.
 * @returns The class probabilities.
 * @throws OmaiError `shape` unless `r` is square with at least two classes.
 * @reference T. Hastie and R. Tibshirani, Classification by pairwise coupling, Annals of Statistics 26 (1998).
 * @index function Couple pairwise probabilities by a Bradley-Terry fit.
 * @example
 * ```ts
 * import { hastieTibshiraniCoupling } from 'omai-engine/learn'
 * const r = [[0, 0.6, 0.45, 0.9], [0.4, 0, 0.7, 0.8], [0.55, 0.3, 0, 0.7], [0.1, 0.2, 0.3, 0]]
 * hastieTibshiraniCoupling(r).map((v) => Math.round(v * 1000) / 1000) // => [0.358, 0.338, 0.23, 0.075]
 * ```
 */
export function hastieTibshiraniCoupling(r: TensorLike, options: BradleyTerryOptions = {}): number[] {
  const { m, k } = square(r, 'hastieTibshiraniCoupling')
  const rows = toArray(m) as number[][]
  const counts = options.counts === undefined ? undefined : (toArray(asTensor(options.counts)) as number[][])
  const count = (i: number, j: number): number => (counts === undefined ? 1 : (counts[i]?.[j] ?? 0))
  let p = toArray(full([k], 1 / k)) as number[]
  for (let iter = 0; iter < (options.maxIterations ?? 10_000); iter++) {
    const next = [...p]
    for (let i = 0; i < k; i++) {
      let observed = 0
      let expected = 0
      for (let j = 0; j < k; j++) {
        if (j === i) continue
        observed += count(i, j) * (rows[i]?.[j] ?? 0)
        expected += (count(i, j) * (next[i] ?? 0)) / ((next[i] ?? 0) + (next[j] ?? 0))
      }
      if (expected > 0) next[i] = ((next[i] ?? 0) * observed) / expected
    }
    const total = next.reduce((a, v) => a + v, 0)
    let change = 0
    for (let i = 0; i < k; i++) {
      next[i] = (next[i] ?? 0) / total
      change = Math.max(change, Math.abs((next[i] ?? 0) - (p[i] ?? 0)))
    }
    p = next
    if (change <= (options.tol ?? 1e-12)) break
  }
  return p
}
