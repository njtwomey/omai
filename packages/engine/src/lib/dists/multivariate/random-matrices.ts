/**
 * Random matrices and tables: orthogonal, rotation and unitary matrices drawn uniformly (Haar measure; scipy.stats
 * ortho_group, special_ortho_group and unitary_group), correlation matrices with a given spectrum (random_correlation,
 * Davies and Higham) and contingency tables with given margins (random_table).
 */

import { OmaiError } from '../../base/index.ts'
import { det, haarOrthogonal } from '../../numerics/linalg/index.ts'
import { lfactorial } from '../../numerics/special/index.ts'
import { foldIn, type Key, normal as normalNoise, permutation } from '../../random/index.ts'
import {
  add,
  arange,
  asTensor,
  bincount,
  cast,
  concat,
  cumsum,
  div,
  equal,
  greater,
  greaterEqual,
  logicalAnd,
  matmul,
  mul,
  outer,
  reshape,
  searchsorted,
  sign,
  sliceAxis,
  sqrt,
  square,
  stack,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import { type Distribution, defineDistribution, unavailable, validateParams } from '../distribution.ts'

const count = (shape: readonly number[]): number => shape.reduce((a, b) => a * b, 1)

/** `make` once per entry of a sample shape, stacked: each draw with its own key. */
function batched(key: Key, shape: readonly number[], inner: readonly number[], make: (k: Key) => Value): Value {
  if (shape.length === 0) return make(key)
  const draws = toFlat(arange(count(shape))).map((i) => make(foldIn(key, i)))
  return reshape(stack(draws, 0), [...shape, ...inner])
}

/** One orthogonal matrix from the Haar measure: the library's one sampler of it. */
const haar = (key: Key, d: number): Value => haarOrthogonal(key, d)

/**
 * Orthogonal matrices drawn uniformly from O(d) (scipy.stats.ortho_group): the Q of a Gaussian matrix, signed so that
 * R has a positive diagonal.
 *
 * @param key - The random key.
 * @param d - The size.
 * @param shape - How many matrices (default one).
 * @returns `[...shape, d, d]`.
 * @index function Random orthogonal matrices, uniform on O(d).
 * @example
 * ```ts
 * import { randomOrthogonal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { abs, eye, item, matmul, max, sub, transpose } from 'omai-engine/tensor'
 * const q = randomOrthogonal(key(0), 3)
 * item(max(abs(sub(matmul(transpose(q), q), eye(3))))) < 1e-12 // => true
 * ```
 */
export function randomOrthogonal(key: Key, d: number, shape: readonly number[] = []): Value {
  return batched(key, shape, [d, d], (k) => haar(k, d))
}

/**
 * Rotation matrices drawn uniformly from SO(d) (scipy.stats.special_ortho_group): orthogonal matrices with determinant
 * one, a reflected draw having its first column negated.
 *
 * @param key - The random key.
 * @param d - The size.
 * @param shape - How many matrices (default one).
 * @returns `[...shape, d, d]`.
 * @index function Random rotation matrices, uniform on SO(d).
 * @example
 * ```ts
 * import { randomRotation } from 'omai-engine/dists'
 * import { det } from 'omai-engine/numerics/linalg'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(det(randomRotation(key(3), 3))) - 1) < 1e-12 // => true
 * ```
 */
export function randomRotation(key: Key, d: number, shape: readonly number[] = []): Value {
  return batched(key, shape, [d, d], (k) => {
    const q = haar(k, d)
    const s = sign(det(q))
    const first = mul(sliceAxis(q, 1, 0, 1), s)
    return d === 1 ? first : concat([first, sliceAxis(q, 1, 1, d)], 1)
  })
}

/** A complex matrix as a pair of real ones. */
export interface ComplexMatrices {
  readonly re: Value
  readonly im: Value
}

/**
 * Unitary matrices drawn uniformly from U(d) (scipy.stats.unitary_group), as real and imaginary parts: the columns of a
 * complex Gaussian matrix made orthonormal by Gram-Schmidt, which leaves R with a positive diagonal.
 *
 * @param key - The random key.
 * @param d - The size.
 * @param shape - How many matrices (default one).
 * @returns `{ re, im }`, each `[...shape, d, d]`.
 * @index function Random unitary matrices, uniform on U(d).
 * @example
 * ```ts
 * import { randomUnitary } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { item, square, sum } from 'omai-engine/tensor'
 * const u = randomUnitary(key(1), 3)
 * Math.abs(item(sum(square(u.re))) + item(sum(square(u.im))) - 3) < 1e-12 // => true
 * ```
 */
export function randomUnitary(key: Key, d: number, shape: readonly number[] = []): ComplexMatrices {
  if (shape.length > 0) {
    const draws = toFlat(arange(count(shape))).map((i) => randomUnitary(foldIn(key, i), d))
    return {
      re: reshape(
        stack(
          draws.map((u) => u.re),
          0,
        ),
        [...shape, d, d],
      ),
      im: reshape(
        stack(
          draws.map((u) => u.im),
          0,
        ),
        [...shape, d, d],
      ),
    }
  }
  const re = normalNoise(foldIn(key, 0), [d, d])
  const im = normalNoise(foldIn(key, 1), [d, d])
  const real: Value[] = []
  const imaginary: Value[] = []
  for (let j = 0; j < d; j++) {
    let a: Value = sliceAxis(re, 1, j, j + 1)
    let b: Value = sliceAxis(im, 1, j, j + 1)
    // Twice: one pass of Gram-Schmidt loses orthogonality to rounding.
    for (let pass = 0; pass < 2; pass++)
      for (let k = 0; k < j; k++) {
        const p = real[k] as Value
        const q = imaginary[k] as Value
        // c = (p + i q)^H (a + i b).
        const cr = add(sum(mul(p, a)), sum(mul(q, b)))
        const ci = sub(sum(mul(p, b)), sum(mul(q, a)))
        a = sub(a, sub(mul(p, cr), mul(q, ci)))
        b = sub(b, add(mul(p, ci), mul(q, cr)))
      }
    const length = sqrt(add(sum(square(a)), sum(square(b))))
    real.push(div(a, length))
    imaginary.push(div(b, length))
  }
  return { re: concat(real, 1), im: concat(imaginary, 1) }
}

/**
 * A random correlation matrix with the eigenvalues given (scipy.stats.random_correlation; Davies and Higham, 2000): a
 * random rotation of the diagonal matrix of eigenvalues, then Givens rotations until the diagonal is all ones.
 *
 * @param key - The random key.
 * @param eigenvalues - The spectrum `[d]`: non-negative, summing to d.
 * @param shape - How many matrices (default one).
 * @returns The `[...shape, d, d]` correlation matrices.
 * @throws OmaiError with code `value` when the eigenvalues are negative or do not sum to d.
 * @index function A random correlation matrix with a given spectrum.
 * @example
 * ```ts
 * import { randomCorrelation } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { diagonal, toArray } from 'omai-engine/tensor'
 * toArray(diagonal(randomCorrelation(key(0), [2, 0.7, 0.3]))) // => [1, 1, 1]
 * ```
 */
export function randomCorrelation(key: Key, eigenvalues: TensorLike, shape: readonly number[] = []): Value {
  const e = asTensor(eigenvalues)
  const spectrum = toFlat(e)
  const d = spectrum.length
  const total = spectrum.reduce((a, b) => a + b, 0)
  if (e.shape.length !== 1 || spectrum.some((v) => !(v >= 0)) || Math.abs(total - d) > 1e-7 * d)
    throw new OmaiError('value', 'randomCorrelation: the eigenvalues must be non-negative and sum to their number')
  return batched(key, shape, [d, d], (k) => correlationWith(k, e, d))
}

/** One correlation matrix with the spectrum `e` (Davies and Higham's Givens rotations). */
function correlationWith(key: Key, e: Value, d: number): Value {
  const q = haar(key, d)
  // Q diag(e) Q^T, then plane rotations that set one diagonal entry to 1 at a time (the matrix is a working copy).
  const c = toArray(matmul(mul(q, reshape(e, [1, d])), swapaxes(q, 0, 1)) as Tensor) as number[][]
  const at = (i: number, j: number): number => c[i]?.[j] ?? 0
  const one = (v: number): boolean => Math.abs(v - 1) <= 1e-14
  for (let i = 0; i < d; i++) {
    if (one(at(i, i))) continue
    // A partner on the other side of one.
    let j = i + 1
    while (j < d && (at(j, j) - 1) * (at(i, i) - 1) >= 0) j++
    if (j === d) break
    const [aii, aij, ajj] = [at(i, i), at(i, j), at(j, j)]
    const root = Math.sqrt(Math.max(aij * aij - (aii - 1) * (ajj - 1), 0))
    // The larger root first, the smaller from the product of the roots, so nothing cancels.
    const big = aij + (aij >= 0 ? root : -root)
    const t = (aii - 1) / big
    const cos = 1 / Math.sqrt(1 + t * t)
    const sin = cos * t
    for (const row of c) {
      const [x, y] = [row[i] ?? 0, row[j] ?? 0]
      row[i] = cos * x - sin * y
      row[j] = sin * x + cos * y
    }
    const [ri, rj] = [c[i] as number[], c[j] as number[]]
    for (let k = 0; k < d; k++) {
      const [x, y] = [ri[k] ?? 0, rj[k] ?? 0]
      ri[k] = cos * x - sin * y
      rj[k] = sin * x + cos * y
    }
    ri[i] = 1
  }
  for (let i = 0; i < d; i++) (c[i] as number[])[i] = 1
  return asTensor(c)
}

/**
 * Contingency tables with given row and column totals, as independence would fill them (scipy.stats.random_table): the
 * null distribution behind exact tests of independence.
 *
 * @param rows - Row totals `[r]` (non-negative integers).
 * @param columns - Column totals `[c]`, with the same grand total.
 * @returns The distribution over `[r, c]` tables.
 * @throws OmaiError with code `value` when the totals disagree.
 * @concept distributions
 * @index distribution Random contingency table with given margins.
 * @example
 * ```ts
 * import { randomTable } from 'omai-engine/dists'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(randomTable([3, 1], [2, 2]).mean()) // => [[1.5, 1.5], [0.5, 0.5]]
 * ```
 */
export function randomTable(rows: TensorLike, columns: TensorLike): Distribution {
  const r = asTensor(rows)
  const c = asTensor(columns)
  validateParams('randomTable', {
    rows: [r, 'nonNegativeInteger'],
    columns: [c, 'nonNegativeInteger'],
  })
  const [nr, nc] = [r.shape[0] ?? 0, c.shape[0] ?? 0]
  const n = toFlat(sum(r))[0] ?? 0
  if (r.shape.length !== 1 || c.shape.length !== 1 || (toFlat(sum(c))[0] ?? 0) !== n || n === 0)
    throw new OmaiError('value', 'randomTable: the row and column totals must be vectors with one grand total')
  const constant = sub(add(sum(lfactorial(r)), sum(lfactorial(c))), lfactorial(sum(r)))
  const rowEdges = cumsum(r) as Tensor
  const columnEdges = cumsum(c) as Tensor
  return defineDistribution({
    name: 'randomTable',
    params: { rows: r, columns: c },
    support: { kind: 'nonNegative' },
    batchShape: [],
    eventShape: [nr, nc],
    logProb: (x) => {
      const inside = logicalAnd(greaterEqual(x, 0), equal(x, cast(cast(x, 'int32'), 'float64')))
      const safe = where(inside, x, 0)
      const lp = sub(constant, sum(sum(lfactorial(safe), -1), -1))
      const rowsMatch = sum(cast(equal(sum(x, -1), r), 'float64'), -1)
      const columnsMatch = sum(cast(equal(sum(x, -2), c), 'float64'), -1)
      const outside = sum(sum(where(inside, 0, 1), -1), -1)
      const ok = logicalAnd(logicalAnd(equal(rowsMatch, nr), equal(columnsMatch, nc)), greater(0.5, outside))
      return where(ok, lp, Number.NEGATIVE_INFINITY)
    },
    sample: (key, shape) =>
      batched(key, shape, [nr, nc], (k) => {
        // Pair n row labels with a shuffle of n column labels and count the pairs.
        const balls = arange(n)
        const rowOf = searchsorted(rowEdges, balls, 'right')
        const columnOf = take(searchsorted(columnEdges, balls, 'right'), permutation(k, n), 0)
        const cell = add(mul(rowOf, nc), columnOf)
        return reshape(cast(bincount(cell, nr * nc), 'float64'), [nr, nc])
      }),
    mean: () => div(outer(r, c), n),
    variance: () => {
      const share = div(mul(outer(sub(n, r), sub(n, c)), outer(r, c)), n * n * (n - 1))
      return n > 1 ? share : zeros([nr, nc])
    },
    mode: () => unavailable('randomTable', 'mode'),
    entropy: () => unavailable('randomTable', 'entropy'),
  })
}
