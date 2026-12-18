/**
 * The Student t over vectors and over matrices (scipy.stats.multivariate_t and matrix_t, TensorFlow Probability's
 * MultivariateStudentT): a Gaussian divided by the root of an independent chi-squared (or, for a matrix, whose row
 * covariance is inverse-Wishart), heavy tailed in every direction. The vector law is fitted by EM in `covariance`
 * (`multivariateStudentTEstimator`).
 */

import { LOG_2PI, OmaiError } from '../../base/index.ts'
import { cholesky, slogdet, solve, solveTriangular } from '../../numerics/linalg/index.ts'
import { digamma, lgamma } from '../../numerics/special/index.ts'
import { foldIn, type Key, normal as normalNoise } from '../../random/index.ts'
import {
  add,
  asTensor,
  broadcastShapes,
  diagonal,
  div,
  expandDims,
  greater,
  log,
  log1p,
  matmul,
  mul,
  outer,
  promoteFloat,
  sqrt,
  square,
  squeeze,
  sub,
  sum,
  swapaxes,
  type TensorLike,
  take,
  type Value,
  where,
} from '../../tensor/index.ts'
import { gammaSample } from '../_sampling.ts'
import { broadcastBatch, type Distribution, defineDistribution, unavailable, validateParams } from '../distribution.ts'
import { multigammaln, wishart } from './matrix.ts'
import { scaleTrilOf } from './normal.ts'

/** How the spread of a multivariate t is given: its shape matrix or the Cholesky factor of it. */
export type StudentTShape = { readonly shape: TensorLike } | { readonly scaleTril: TensorLike }

/** A multivariate Student t, with its shape matrix, covariance, marginals and conditionals. */
export interface MultivariateStudentT extends Distribution {
  readonly df: Value
  readonly loc: Value
  /** The lower Cholesky factor L of the shape matrix S = L L^T. */
  readonly scaleTril: Value
  /** The shape matrix S. */
  shapeMatrix(): Value
  /** The covariance df / (df - 2) S (infinite for 1 < df <= 2, NaN at df <= 1). */
  covariance(): Value
  /** The marginal distribution of some coordinates: a t with the same degrees of freedom. */
  marginal(indices: readonly number[]): MultivariateStudentT
  /** The conditional distribution of the other coordinates given `values` at `indices`: a t with more degrees of freedom. */
  condition(indices: readonly number[], values: TensorLike): MultivariateStudentT
}

const transposeLast = (m: Value): Value => swapaxes(m, -1, -2)

/**
 * The multivariate Student t with `df` degrees of freedom, location `loc` and shape matrix S over the last axis
 * (scipy.stats.multivariate_t). As df grows it becomes the normal N(loc, S). The degrees of freedom, the location and the
 * shape may be traced; the location and the shape may be batched.
 *
 * @param df - Degrees of freedom (positive).
 * @param loc - Location `[..., d]`.
 * @param params - `{ shape }` (the shape matrix `[..., d, d]`) or `{ scaleTril }` (its lower Cholesky factor).
 * @returns The distribution; `rsample` is loc + L eps / sqrt(V / df) with V chi-squared.
 * @throws OmaiError with code `shape` when the shapes disagree and `value` for df that is not positive.
 * @concept distributions
 * @index distribution Multivariate Student t, with marginals and conditionals.
 * @example
 * ```ts
 * import { multivariateStudentT } from 'omai-engine/dists'
 * import { item, toArray } from 'omai-engine/tensor'
 * const t = multivariateStudentT(4, [0, 0], { shape: [[1, 0], [0, 1]] })
 * toArray(t.covariance()) // => [[2, 0], [0, 2]]
 * Math.abs(item(t.logProb([0, 0])) + Math.log(2 * Math.PI)) < 1e-12 // => true
 * ```
 */
export function multivariateStudentT(df: TensorLike, loc: TensorLike, params: StudentTShape): MultivariateStudentT {
  const [nu, mu] = promoteFloat(df, loc) as [Value, Value]
  validateParams('multivariateStudentT', { df: [nu, 'positive'] })
  const scaleTril = scaleTrilOf('scaleTril' in params ? params : { covariance: params.shape })
  const d = scaleTril.shape[scaleTril.shape.length - 1] ?? 0
  if (scaleTril.shape.length < 2 || (mu.shape[mu.shape.length - 1] ?? -1) !== d || nu.shape.length > 0)
    throw new OmaiError('shape', `multivariateStudentT: need a scalar df, loc ending in ${d} and a [..., d, d] shape`)
  const batchShape = broadcastShapes(mu.shape.slice(0, -1), scaleTril.shape.slice(0, -2))
  const logDet = sum(log(diagonal(scaleTril, 0, -2, -1)), -1)
  const shapeMatrix = (): Value => matmul(scaleTril, transposeLast(scaleTril))
  const mahalanobis = (x: Value): Value => {
    const z = solveTriangular(scaleTril, expandDims(sub(x, mu), -1), { lower: true })
    return sum(square(squeeze(z, -1)), -1)
  }
  const half = mul(add(nu, d), 0.5)
  const halfNu = mul(nu, 0.5)
  const logNorm = (): Value => sub(sub(sub(lgamma(half), lgamma(halfNu)), mul(log(mul(nu, Math.PI)), d / 2)), logDet)
  const event = (v: Value): Value => broadcastBatch(v, [...batchShape, d])
  // The covariance factor df / (df - 2): infinite for 1 < df <= 2 and undefined below.
  const inflation = (): Value =>
    where(greater(nu, 2), div(nu, sub(nu, 2)), where(greater(nu, 1), Number.POSITIVE_INFINITY, Number.NaN))
  const mean = (): Value => event(where(greater(nu, 1), mu, Number.NaN))
  const base = defineDistribution({
    name: 'multivariateStudentT',
    params: { df: nu, loc: mu, scaleTril },
    support: { kind: 'real' },
    batchShape,
    eventShape: [d],
    logProb: (x) => sub(logNorm(), mul(half, log1p(div(mahalanobis(x), nu)))),
    rsample: (key: Key, shape) => {
      const eps = normalNoise(foldIn(key, 0), [...shape, ...batchShape, d])
      // chi2(df) / df is a gamma(df / 2) sample times 2 / df.
      const g = div(gammaSample(foldIn(key, 1), halfNu, [...shape, ...batchShape]), halfNu)
      const z = squeeze(matmul(scaleTril, expandDims(eps, -1)), -1)
      return add(mu, div(z, sqrt(expandDims(g, -1))))
    },
    mean,
    variance: () => event(mul(sum(square(scaleTril), -1), inflation())),
    mode: () => event(mu),
    entropy: () => {
      const tail = mul(half, sub(digamma(half), digamma(halfNu)))
      return broadcastBatch(sub(tail, logNorm()), batchShape)
    },
  })
  const block = (s: Value, r: readonly number[], c: readonly number[]): Value => take(take(s, [...r], -2), [...c], -1)
  return {
    ...base,
    df: nu,
    loc: mu,
    scaleTril,
    shapeMatrix,
    covariance: () => mul(shapeMatrix(), inflation()),
    marginal: (indices) => {
      const idx = [...indices]
      return multivariateStudentT(nu, take(mu, idx, -1), { shape: block(shapeMatrix(), idx, idx) })
    },
    condition: (indices, values) => {
      const observed = [...indices]
      const rest = toRest(d, observed)
      const s = shapeMatrix()
      const sab = block(s, rest, observed)
      const sbb = block(s, observed, observed)
      const residual = sub(promoteFloat(values)[0] as Value, take(mu, observed, -1))
      const gain = transposeLast(solve(sbb, transposeLast(sab)))
      const distance = sum(mul(residual, squeeze(solve(sbb, expandDims(residual, -1)), -1)), -1)
      const condDf = add(nu, observed.length)
      const schur = sub(block(s, rest, rest), matmul(gain, transposeLast(sab)))
      // Observations far from the location widen the conditional, near ones narrow it.
      const condShape = mul(add(schur, transposeLast(schur)), div(add(nu, distance), mul(condDf, 2)))
      const condMean = add(take(mu, rest, -1), squeeze(matmul(gain, expandDims(residual, -1)), -1))
      return multivariateStudentT(condDf, condMean, { shape: condShape })
    },
  }
}

const toRest = (d: number, observed: readonly number[]): number[] =>
  Array.from({ length: d }, (_, i) => i).filter((i) => !observed.includes(i))

/** The row and column spread matrices of a matrix t. */
export interface MatrixStudentTSpreads {
  readonly row: TensorLike
  readonly column: TensorLike
}

/**
 * The matrix-variate Student t over `[m, n]` matrices (scipy.stats.matrix_t): X | S is matrix normal with row covariance
 * S and column covariance `column`, and S is inverse-Wishart with df + m - 1 degrees of freedom and scale `row`. A
 * column vector (n = 1) is the multivariate t with shape `row column / df`.
 *
 * @param df - Degrees of freedom (positive).
 * @param mean - Location `[m, n]`.
 * @param spreads - `row` `[m, m]` and `column` `[n, n]`, both symmetric positive definite.
 * @returns The distribution over `[m, n]` matrices; `variance` is each entry's.
 * @throws OmaiError with code `shape` when the shapes disagree.
 * @concept distributions
 * @index distribution Matrix-variate Student t with row and column spreads.
 * @example
 * ```ts
 * import { matrixStudentT } from 'omai-engine/dists'
 * import { toArray } from 'omai-engine/tensor'
 * const t = matrixStudentT(4, [[0, 0], [0, 0]], { row: [[2, 0], [0, 4]], column: [[1, 0], [0, 3]] })
 * toArray(t.variance()) // => [[1, 3], [2, 6]]
 * ```
 */
export function matrixStudentT(df: TensorLike, mean: TensorLike, spreads: MatrixStudentTSpreads): Distribution {
  const [nu, location, row, column] = promoteFloat(df, mean, spreads.row, spreads.column) as [
    Value,
    Value,
    Value,
    Value,
  ]
  validateParams('matrixStudentT', { df: [nu, 'positive'] })
  const [m = 0, n = 0] = location.shape
  if (location.shape.length !== 2 || row.shape[0] !== m || column.shape[0] !== n || nu.shape.length > 0)
    throw new OmaiError('shape', 'matrixStudentT: need a scalar df, a [m, n] mean, a [m, m] row and [n, n] column')
  const columnTril = cholesky(column)
  const exponent = mul(add(nu, m + n - 1), 0.5)
  const logNorm = (): Value => {
    const gammas = sub(multigammaln(exponent, n), multigammaln(mul(add(nu, n - 1), 0.5), n))
    const spreadTerm = add(mul(slogdet(row).logabsdet, n / 2), mul(slogdet(column).logabsdet, m / 2))
    return sub(sub(gammas, spreadTerm), (m * n * (LOG_2PI - Math.LN2)) / 2)
  }
  const spreadDiagonal = (): Value => outer(diagonal(row), diagonal(column))
  return defineDistribution({
    name: 'matrixStudentT',
    params: { df: nu, mean: location, row, column },
    support: { kind: 'real' },
    batchShape: [],
    eventShape: [m, n],
    logProb: (x) => {
      const z = sub(asTensor(x), location)
      // det(I_n + Z^T row^-1 Z column^-1) = det(column + Z^T row^-1 Z) / det(column).
      const inner = add(column, matmul(transposeLast(z), solve(row, z)))
      const ratio = sub(slogdet(inner).logabsdet, slogdet(column).logabsdet)
      return sub(logNorm(), mul(exponent, ratio))
    },
    rsample: (key: Key, shape) => {
      const w = wishart(add(nu, m - 1), { precision: row }).rsample(foldIn(key, 0), shape)
      const noise = normalNoise(foldIn(key, 1), [...shape, m, n])
      // W = T T^T, so T^-T is a factor of the inverse-Wishart draw W^-1.
      const upper = transposeLast(cholesky(w))
      const rows = solveTriangular(upper, noise, { lower: false })
      return add(location, matmul(rows, transposeLast(columnTril)))
    },
    mean: () => where(greater(nu, 1), location, Number.NaN),
    variance: () => where(greater(nu, 2), div(spreadDiagonal(), sub(nu, 2)), Number.NaN),
    mode: () => location,
    entropy: () => unavailable('matrixStudentT', 'entropy'),
  })
}
