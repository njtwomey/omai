/**
 * Isotonic regression on a table whose rows and columns each carry an order: the weighted least-squares table that
 * does not decrease along either. It is the projection onto a product of two chains, the set of joint values a
 * monotonic mixing of two agents' utilities can represent when the utilities are ranked by those orders, and with one
 * row it is the pool-adjacent-violators fit of `pava`. For a fixed pair of orders the fit is a convex quadratic program
 * (solved with `quadprog`); the orders themselves can be given or searched over every permutation of the rows and columns.
 */

import { OmaiError } from '../base/index.ts'
import { permutations } from '../foundations/index.ts'
import { quadprog } from '../optim/index.ts'
import {
  arange,
  asTensor,
  concat,
  eye,
  item,
  kron,
  mul,
  ones,
  reshape,
  sub,
  sum,
  type TensorLike,
  take,
  toArray,
  toFlat,
  zeros,
} from '../tensor/index.ts'

/** Options of {@link isotonicRegression2d}. */
export interface Isotonic2dOptions {
  /** Positive weights, one per cell (default all 1). */
  readonly weights?: TensorLike
  /**
   * The order of the rows along which the fit does not decrease: `rowOrder[k]` is the row that is the `k`-th smallest
   * (default the rows as they are); `'search'` tries every permutation and keeps the best.
   */
  readonly rowOrder?: readonly number[] | 'search'
  /** The order of the columns, as `rowOrder`. */
  readonly columnOrder?: readonly number[] | 'search'
}

/** The fit of {@link isotonicRegression2d}. */
export interface Isotonic2dFit {
  /** The fitted table. */
  readonly fit: number[][]
  /** The row order the fit is monotone along (the one searched for, when asked to search). */
  readonly rowOrder: number[]
  readonly columnOrder: number[]
  /** The weighted sum of squared residuals `sum w (value - fit)^2`. */
  readonly error: number
}

/** The most pairs of orders a search tries. */
const MAX_PAIRS = 5000

const identity = (n: number): number[] => toFlat(arange(n))

function orderOf(order: Isotonic2dOptions['rowOrder'], n: number, who: string): number[][] {
  if (order === 'search') return permutations(identity(n))
  const o = order === undefined ? identity(n) : [...order]
  if (o.length !== n || new Set(o).size !== n || o.some((i) => !(Number.isInteger(i) && i >= 0 && i < n)))
    throw new OmaiError('value', `isotonicRegression2d: ${who} must be a permutation of 0 ... ${n - 1}`)
  return [o]
}

/** The differences `x[o[k]] - x[o[k + 1]]` as a matrix: the rows of the constraint `<= 0` that `x` does not decrease along `o`. */
const differences = (order: readonly number[]): TensorLike => {
  const n = order.length
  return sub(take(eye(n), order.slice(0, -1), 0), take(eye(n), order.slice(1), 0))
}

/**
 * The weighted least-squares table, non-decreasing along an order of its rows and an order of its columns.
 *
 * @param values - The table, `m` rows by `n` columns.
 * @param options - Weights and the two orders, given or searched (a search tries every pair of permutations, at most 5000).
 * @returns The fitted table, the orders it is monotone along and its weighted squared error.
 * @throws OmaiError with code `shape` unless the values are a non-empty matrix and the weights match it, and with code `value` for non-finite values, non-positive weights, an order that is not a permutation or a search over more than 5000 pairs of orders.
 * @concept isotonic-regression
 * @index function Isotonic regression of a table along orders of its rows and columns.
 * @example
 * ```ts
 * import { isotonicRegression2d } from 'omai-engine/learn'
 * // A table of two equal rows that falls along its rows: the best order puts the rows the other way round.
 * const r = isotonicRegression2d([[3, 3], [2, 2], [1, 1]], { rowOrder: 'search' })
 * [r.rowOrder, r.error] // => [[2, 1, 0], 0]
 * ```
 */
export function isotonicRegression2d(values: TensorLike, options: Isotonic2dOptions = {}): Isotonic2dFit {
  const v = asTensor(values)
  if (v.shape.length !== 2 || (v.shape[0] ?? 0) === 0 || (v.shape[1] ?? 0) === 0)
    throw new OmaiError('shape', 'isotonicRegression2d: the values must be a non-empty matrix')
  const [m, n] = v.shape as [number, number]
  const flat = toFlat(v)
  if (flat.some((x) => !Number.isFinite(x)))
    throw new OmaiError('value', 'isotonicRegression2d: the values must be finite')
  const w = options.weights === undefined ? ones([m, n]) : asTensor(options.weights)
  if (w.shape.length !== 2 || w.shape[0] !== m || w.shape[1] !== n)
    throw new OmaiError('shape', `isotonicRegression2d: the weights must be ${m} x ${n}`)
  if (toFlat(w).some((x) => !(x > 0 && Number.isFinite(x))))
    throw new OmaiError('value', 'isotonicRegression2d: the weights must be positive and finite')
  const rowOrders = orderOf(options.rowOrder, m, 'rowOrder')
  const columnOrders = orderOf(options.columnOrder, n, 'columnOrder')
  if (rowOrders.length * columnOrders.length > MAX_PAIRS)
    throw new OmaiError(
      'value',
      `isotonicRegression2d: a search over ${rowOrders.length * columnOrders.length} pairs of orders is too many; give one of the orders`,
    )
  const size = m * n
  const weights = reshape(w, [size])
  const flatValues = reshape(v, [size])
  const P = mul(eye(size), reshape(mul(weights, 2), [1, size]))
  const q = mul(mul(weights, flatValues), -2)
  let best: Isotonic2dFit | undefined
  for (const ro of rowOrders)
    for (const co of columnOrders) {
      const parts: TensorLike[] = []
      if (m > 1) parts.push(kron(differences(ro), eye(n)))
      if (n > 1) parts.push(kron(eye(m), differences(co)))
      const x =
        parts.length === 0
          ? flatValues
          : (() => {
              const G = concat(parts, 0)
              const solved = quadprog({ P, q, G, h: zeros([G.shape[0] ?? 0]) })
              if (!solved.success)
                throw new OmaiError(
                  'convergence',
                  `isotonicRegression2d: the quadratic program ended with '${solved.status}'`,
                )
              return solved.x
            })()
      const residual = sub(x, flatValues)
      const error = item(sum(mul(weights, mul(residual, residual))))
      if (best === undefined || error < best.error - 1e-9)
        best = { fit: toArray(reshape(x, [m, n])) as number[][], rowOrder: ro, columnOrder: co, error }
    }
  return best as Isotonic2dFit
}
