/**
 * Measures of how well an embedding preserves its data: trustworthiness and continuity (Venna and Kaski 2001),
 * neighbourhood preservation, the co-ranking matrix of original against embedded neighbour ranks (Lee and Verleysen
 * 2009) with the quality curve R_NX read from it, and Kruskal's stress.
 */

import { OmaiError } from '../base/index.ts'
import { distanceMatrix } from '../distances/index.ts'
import { matrixView } from '../estimator/index.ts'
import { geometry } from '../numerics/index.ts'
import { type TensorLike, toFlat, toMatrix } from '../tensor/index.ts'

/**
 * Neighbour ranks: ranks[i][j] is the rank (1 = nearest) of row j among row i's neighbours by Euclidean distance, ties
 * broken by index; the diagonal is 0.
 *
 * @param x - Points `[n, d]`.
 * @returns The rank matrix `[n, n]`.
 * @example
 * ```ts
 * import { neighbourRanks } from 'omai-engine/manifold'
 * neighbourRanks([[0], [1], [3]]) // => [[0, 1, 2], [1, 0, 2], [2, 1, 0]]
 * ```
 */
export function neighbourRanks(x: TensorLike): number[][] {
  const { n, data: d } = distanceMatrix(x)
  return Array.from({ length: n }, (_, i) => {
    const order = Array.from({ length: n }, (_, j) => j)
      .filter((j) => j !== i)
      .sort((a, b) => (d[i * n + a] ?? 0) - (d[i * n + b] ?? 0) || a - b)
    const ranks = new Array<number>(n).fill(0)
    for (const [r, j] of order.entries()) ranks[j] = r + 1
    return ranks
  })
}

function checkK(n: number, k: number, who: string): void {
  if (!(Number.isInteger(k) && k >= 1 && k < n / 2))
    throw new OmaiError('value', `${who}: nNeighbors must be in 1..${Math.ceil(n / 2) - 1}`)
}

/** The penalty of Venna and Kaski: sum over i of the ranks in `a` beyond k of the k nearest in `b`, normalised. */
function rankPenalty(a: number[][], b: number[][], k: number): number {
  const n = a.length
  let t = 0
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) if (j !== i && (b[i]?.[j] ?? 0) <= k) t += Math.max(0, (a[i]?.[j] ?? 0) - k)
  return 1 - (t * 2) / (n * k * (2 * n - 3 * k - 1))
}

/**
 * Trustworthiness (Venna and Kaski 2001; sklearn.manifold.trustworthiness): how far the embedding's k nearest neighbours
 * lie from each point's true neighbourhood; 1 when every embedded neighbour is a true one.
 *
 * @param x - The original points `[n, d]`.
 * @param embedded - The embedding `[n, e]`.
 * @param nNeighbors - k (default 5).
 * @returns The trustworthiness in [0, 1].
 * @example
 * ```ts
 * import { trustworthiness } from 'omai-engine/manifold'
 * trustworthiness([[0], [1], [2], [3], [4], [5]], [[0], [1], [2], [3], [4], [5]], 2) // => 1
 * ```
 */
export function trustworthiness(x: TensorLike, embedded: TensorLike, nNeighbors = 5): number {
  const high = neighbourRanks(x)
  checkK(high.length, nNeighbors, 'trustworthiness')
  return rankPenalty(high, neighbourRanks(embedded), nNeighbors)
}

/**
 * Continuity (Venna and Kaski 2001): trustworthiness with the roles swapped; how many true neighbours stay near in the
 * embedding.
 *
 * @param x - The original points `[n, d]`.
 * @param embedded - The embedding `[n, e]`.
 * @param nNeighbors - k (default 5).
 * @returns The continuity in [0, 1].
 * @example
 * ```ts
 * import { continuity } from 'omai-engine/manifold'
 * continuity([[0], [1], [2], [3], [4], [5]], [[0], [1], [2], [3], [4], [5]], 2) // => 1
 * ```
 */
export function continuity(x: TensorLike, embedded: TensorLike, nNeighbors = 5): number {
  const low = neighbourRanks(embedded)
  checkK(low.length, nNeighbors, 'continuity')
  return rankPenalty(low, neighbourRanks(x), nNeighbors)
}

/**
 * Neighbourhood preservation: the mean fraction of each point's k nearest neighbours that are also among its k nearest
 * in the embedding.
 *
 * @param x - The original points `[n, d]`.
 * @param embedded - The embedding `[n, e]`.
 * @param nNeighbors - k (default 5).
 * @returns The preserved fraction in [0, 1].
 * @example
 * ```ts
 * import { neighbourhoodPreservation } from 'omai-engine/manifold'
 * neighbourhoodPreservation([[0], [1], [2], [3], [10]], [[0], [1], [2], [3], [10]], 2) // => 1
 * ```
 */
export function neighbourhoodPreservation(x: TensorLike, embedded: TensorLike, nNeighbors = 5): number {
  const a = neighbourRanks(x)
  const b = neighbourRanks(embedded)
  const n = a.length
  let total = 0
  for (let i = 0; i < n; i++) {
    let shared = 0
    for (let j = 0; j < n; j++)
      if (j !== i && (a[i]?.[j] ?? 0) <= nNeighbors && (b[i]?.[j] ?? 0) <= nNeighbors) shared++
    total += shared / nNeighbors
  }
  return total / n
}

/**
 * The co-ranking matrix (Lee and Verleysen 2009): q[k][l] counts the pairs ranked k + 1 in the original space and
 * l + 1 in the embedding; a perfect embedding is diagonal.
 *
 * @param x - The original points `[n, d]`.
 * @param embedded - The embedding `[n, e]`.
 * @returns The (n - 1) x (n - 1) counts.
 * @example
 * ```ts
 * import { coRankingMatrix } from 'omai-engine/manifold'
 * coRankingMatrix([[0], [1], [3]], [[0], [1], [3]]) // => [[3, 0], [0, 3]]
 * ```
 */
export function coRankingMatrix(x: TensorLike, embedded: TensorLike): number[][] {
  const a = neighbourRanks(x)
  const b = neighbourRanks(embedded)
  const n = a.length
  const q = Array.from({ length: n - 1 }, () => new Array<number>(n - 1).fill(0))
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      if (i === j) continue
      const row = q[(a[i]?.[j] ?? 1) - 1] as number[]
      const c = (b[i]?.[j] ?? 1) - 1
      row[c] = (row[c] ?? 0) + 1
    }
  return q
}

/**
 * The quality curve R_NX(K) of a co-ranking matrix (Lee, Peluffo-Ordonez and Verleysen 2013): the neighbourhood
 * preserved at each scale K, rescaled so that a random embedding scores 0 and a perfect one 1, and its area on a
 * logarithmic scale of K (which weights small neighbourhoods most).
 *
 * @param q - The co-ranking matrix `[n - 1, n - 1]`.
 * @returns R_NX for K = 1 .. n - 2 and the log-scale area under it.
 * @example
 * ```ts
 * import { rnxCurve } from 'omai-engine/manifold'
 * rnxCurve([[4, 0, 0], [0, 4, 0], [0, 0, 4]]).curve // => [1, 1]
 * ```
 */
export function rnxCurve(q: TensorLike): { readonly curve: number[]; readonly auc: number } {
  const qRows = toMatrix(q, 'rnxCurve')
  const n = qRows.length + 1
  const curve: number[] = []
  // The count of pairs within rank K in both spaces is the K x K corner of Q, which grows by a row and a column at a time.
  let kept = 0
  for (let k = 1; k <= n - 2; k++) {
    for (let j = 0; j < k; j++) kept += qRows[k - 1]?.[j] ?? 0
    for (let i = 0; i < k - 1; i++) kept += qRows[i]?.[k - 1] ?? 0
    const qnx = kept / (k * n)
    curve.push(((n - 1) * qnx - k) / (n - 1 - k))
  }
  let num = 0
  let den = 0
  for (const [i, r] of curve.entries()) {
    num += r / (i + 1)
    den += 1 / (i + 1)
  }
  return { curve, auc: num / (den || 1) }
}

/** The curves of {@link coRankingCurves}: entry `K - 1` is the value at neighbourhood size `K`. */
export interface CoRankingCurves {
  /** Trustworthiness for K below n / 2, as {@link trustworthiness}. */
  readonly trustworthiness: number[]
  /** Continuity for K below n / 2, as {@link continuity}. */
  readonly continuity: number[]
  /** R_NX for K up to n - 2, as {@link rnxCurve}. */
  readonly rnx: number[]
  /** The area under R_NX on a logarithmic scale of K. */
  readonly auc: number
}

/**
 * Trustworthiness, continuity and R_NX at every neighbourhood size from one co-ranking matrix, in time quadratic in the
 * number of points: calling {@link trustworthiness} once per K ranks the neighbours again each time.
 *
 * @param q - The co-ranking matrix `[n - 1, n - 1]` of {@link coRankingMatrix}.
 * @returns The three curves and the area under R_NX.
 * @index function Trustworthiness, continuity and R_NX at every K from one co-ranking matrix.
 * @example
 * ```ts
 * import { coRankingCurves, coRankingMatrix } from 'omai-engine/manifold'
 * const x = [[0], [1], [3], [4], [8], [9]]
 * coRankingCurves(coRankingMatrix(x, x)).trustworthiness // => [1, 1]
 * ```
 */
export function coRankingCurves(q: TensorLike): CoRankingCurves {
  const qRows = toMatrix(q, 'coRankingCurves')
  const n = qRows.length + 1
  // Per rank r, the pairs of row r among the first K columns (and of column r among the first K rows).
  const row = qRows.map(() => 0)
  const column = qRows.map(() => 0)
  const trust: number[] = []
  const cont: number[] = []
  for (let k = 1; k < n / 2; k++) {
    let t = 0
    let c = 0
    for (let r = 0; r < n - 1; r++) {
      row[r] = (row[r] ?? 0) + (qRows[r]?.[k - 1] ?? 0)
      column[r] = (column[r] ?? 0) + (qRows[k - 1]?.[r] ?? 0)
      if (r >= k) {
        t += (r + 1 - k) * (row[r] ?? 0)
        c += (r + 1 - k) * (column[r] ?? 0)
      }
    }
    const scale = n * k * (2 * n - 3 * k - 1)
    trust.push(1 - (t * 2) / scale)
    cont.push(1 - (c * 2) / scale)
  }
  const { curve, auc } = rnxCurve(qRows)
  return { trustworthiness: trust, continuity: cont, rnx: curve, auc }
}

/**
 * Raw and normalised stress: how well embedded distances reproduce the original ones (Kruskal's stress-1).
 *
 * @param x - The original points `[n, d]` (or a dissimilarity matrix when `precomputed`).
 * @param embedded - The embedding `[n, e]`.
 * @param options - Whether x is a dissimilarity matrix.
 * @returns Raw stress (the sum of squared differences over pairs) and stress-1.
 * @example
 * ```ts
 * import { embeddingStress } from 'omai-engine/manifold'
 * embeddingStress([[0], [2]], [[0], [1]]).raw // => 1
 * ```
 */
export function embeddingStress(
  x: TensorLike,
  embedded: TensorLike,
  options: { readonly precomputed?: boolean } = {},
): { readonly raw: number; readonly normalised: number } {
  matrixView(embedded, 'embeddingStress')
  const d = options.precomputed === true ? toFlat(geometry.squareform(x)) : toFlat(geometry.pdist(x))
  const e = toFlat(geometry.pdist(embedded))
  let raw = 0
  let total = 0
  for (const [i, v] of d.entries()) {
    raw += (v - (e[i] ?? 0)) ** 2
    total += v * v
  }
  return { raw, normalised: Math.sqrt(raw / Math.max(total, Number.MIN_VALUE)) }
}
