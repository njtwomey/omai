/**
 * Descriptor matching, OpenCV's BFMatcher: brute-force nearest neighbours under the L2, L1 or Hamming distance, the
 * cross-check that keeps only mutual nearest neighbours, the k nearest matches of each query, and Lowe's ratio test
 * on the two nearest.
 */

import { OmaiError } from '../base/index.ts'
import { fromStorage, matmul, type Tensor, type TensorLike } from '../tensor/index.ts'
import { valuesOf } from './_image.ts'

/** A match, OpenCV's cv::DMatch: the query and train descriptor indices and their distance. */
export interface DMatch {
  readonly queryIdx: number
  readonly trainIdx: number
  readonly distance: number
}

/** The distances of the matcher: Euclidean, city-block, or Hamming on bytes. */
export type MatchNorm = 'l2' | 'l1' | 'hamming'

/** Descriptors as rows: float rows, or byte strings for Hamming. */
export type DescriptorsLike = TensorLike | readonly ArrayLike<number>[]

function rowsOf(d: DescriptorsLike): ArrayLike<number>[] {
  if (Array.isArray(d)) return d as ArrayLike<number>[]
  const { data, shape } = valuesOf(d as TensorLike)
  const n = shape[0] ?? 0
  const m = shape[1] ?? 0
  const rows: ArrayLike<number>[] = []
  for (let i = 0; i < n; i++) rows.push(data.subarray(i * m, (i + 1) * m))
  return rows
}

const POPCOUNT = new Uint8Array(256)
for (let i = 1; i < 256; i++) POPCOUNT[i] = (POPCOUNT[i >> 1] ?? 0) + (i & 1)

/**
 * The distance between two descriptors: Euclidean, city-block, or Hamming (the number of differing bits of byte
 * strings).
 *
 * @param a - First descriptor.
 * @param b - Second descriptor (same length).
 * @param norm - The distance (default 'l2').
 * @returns The distance.
 * @concept descriptor-matching
 * @example
 * ```ts
 * import { descriptorDistance } from 'omai-engine/vision'
 * descriptorDistance([0b1010], [0b0110], 'hamming') // => 2
 * ```
 */
export function descriptorDistance(a: ArrayLike<number>, b: ArrayLike<number>, norm: MatchNorm = 'l2'): number {
  if (a.length !== b.length) throw new OmaiError('shape', 'descriptorDistance: descriptors differ in length')
  let s = 0
  // The distance is chosen once, not for every entry.
  if (norm === 'hamming') for (let i = 0; i < a.length; i++) s += POPCOUNT[((a[i] ?? 0) ^ (b[i] ?? 0)) & 255] ?? 0
  else if (norm === 'l1') for (let i = 0; i < a.length; i++) s += Math.abs((a[i] ?? 0) - (b[i] ?? 0))
  else
    for (let i = 0; i < a.length; i++) {
      const x = a[i] ?? 0
      const y = b[i] ?? 0
      s += (x - y) * (x - y)
    }
  return norm === 'l2' ? Math.sqrt(s) : s
}

/** The unit roundoff of a double. */
const UNIT_ROUNDOFF = 2 ** -53

/** The most queries of a block of the product (its distances are kept for one block at a time, a few megabytes). */
const PRODUCT_BLOCK_ENTRIES = 2 ** 20

/**
 * Put the k nearest into the sorted list `best` (by distance, then train index) when `distance` at `ti` is among them; `ti` is the
 * largest index so far, so it goes after the kept ones that are no farther.
 */
function keepNearest(best: DMatch[], k: number, qi: number, ti: number, distance: number): void {
  const full = best.length === k
  if (full && distance >= (best[k - 1] as DMatch).distance) return
  let at = full ? k - 1 : best.length
  while (at > 0 && (best[at - 1] as DMatch).distance > distance) at--
  best.splice(at, 0, { queryIdx: qi, trainIdx: ti, distance })
  if (full) best.pop()
}

/**
 * The k nearest train descriptors of every query under the Euclidean distance, from the matrix product of the queries and the train
 * descriptors: the squared distance of a pair is |a|^2 + |b|^2 - 2 a.b, one block of queries at a time through `matmul`. The
 * products are rounded, so a pair is kept as a candidate when its distance could be among the k smallest allowing for the rounding
 * (a bound that depends on the lengths of the two descriptors and their dimension), and the candidates (the k nearest and the pairs
 * so close to the k-th that the rounding could swap them) are measured again by the direct sum. The matches, their order (distance,
 * then train index) and their distances are those of the direct sums.
 *
 * Returns `undefined` when the descriptors are not rows of one length with finite entries of moderate size.
 */
function knnByProduct(
  q: readonly ArrayLike<number>[],
  t: readonly ArrayLike<number>[],
  k: number,
): DMatch[][] | undefined {
  const n = q.length
  const m = t.length
  const d = (q[0] as ArrayLike<number>).length
  if (d === 0) return undefined
  const Q = new Float64Array(n * d)
  const Tt = new Float64Array(d * m)
  const qNorm = new Float64Array(n)
  const tNorm2 = new Float64Array(m)
  for (let i = 0; i < n; i++) {
    const row = q[i] as ArrayLike<number>
    if (row.length !== d) return undefined
    let s = 0
    for (let j = 0; j < d; j++) {
      const v = row[j] ?? 0
      if (!(Math.abs(v) < 1e150)) return undefined
      Q[i * d + j] = v
      s += v * v
    }
    qNorm[i] = Math.sqrt(s)
  }
  for (let i = 0; i < m; i++) {
    const row = t[i] as ArrayLike<number>
    if (row.length !== d) return undefined
    let s = 0
    for (let j = 0; j < d; j++) {
      const v = row[j] ?? 0
      if (!(Math.abs(v) < 1e150)) return undefined
      Tt[j * m + i] = v
      s += v * v
    }
    tNorm2[i] = s
  }
  const tNorm = tNorm2.map(Math.sqrt)
  const TT = fromStorage(Tt, [d, m], 'float64')
  // The rounding of an approximate squared distance, as a share of (|a| + |b|)^2: the two dot products (the sums of squares and the
  // cross term), their combination, and the direct sum it is compared with.
  const share = 1.1 * (2 * d + 4) * UNIT_ROUNDOFF
  const rows = Math.max(1, Math.min(n, Math.floor(PRODUCT_BLOCK_ENTRIES / m)))
  const out: DMatch[][] = []
  const approx = new Float64Array(m)
  const kept = new Float64Array(k)
  for (let from = 0; from < n; from += rows) {
    const count = Math.min(rows, n - from)
    const block = fromStorage(Q.slice(from * d, (from + count) * d), [count, d], 'float64')
    const dots = (matmul(block, TT) as Tensor).data as Float64Array
    for (let r = 0; r < count; r++) {
      const qi = from + r
      const a = q[qi] as ArrayLike<number>
      const na = qNorm[qi] ?? 0
      const na2 = na * na
      // The k smallest upper bounds of the squared distances (sorted), the k-th being the most any of the k nearest can be.
      let held = 0
      for (let j = 0; j < m; j++) {
        const s = na2 + (tNorm2[j] ?? 0) - 2 * (dots[r * m + j] ?? 0)
        approx[j] = s
        const upper = s + share * (na + (tNorm[j] ?? 0)) ** 2
        if (held === k && upper >= (kept[k - 1] as number)) continue
        let at = held === k ? k - 1 : held
        while (at > 0 && (kept[at - 1] as number) > upper) {
          kept[at] = kept[at - 1] as number
          at--
        }
        kept[at] = upper
        if (held < k) held++
      }
      // Distances to the k-th are compared after the square root, which can make two squared distances one distance.
      const limit = (kept[k - 1] as number) * (1 + 8 * UNIT_ROUNDOFF)
      const best: DMatch[] = []
      for (let j = 0; j < m; j++) {
        const s = approx[j] as number
        if (s - share * (na + (tNorm[j] ?? 0)) ** 2 > limit) continue
        keepNearest(best, k, qi, j, descriptorDistance(a, t[j] as ArrayLike<number>, 'l2'))
      }
      out.push(best)
    }
  }
  return out
}

/**
 * The k nearest train descriptors of every query (cv2.BFMatcher.knnMatch): brute force, nearest first, ties to the
 * lower train index. Under the Euclidean distance a few neighbours (k up to 32) of plain finite descriptors come from the matrix
 * product of the queries and the train descriptors, and the candidates that the product's rounding could swap are measured again
 * by the direct sums, so the matches, their order and their distances are those of sorting every direct distance, to the bit.
 *
 * @param query - Query descriptors `[n, d]` (or byte strings).
 * @param train - Train descriptors `[m, d]`.
 * @param k - Neighbours per query.
 * @param norm - The distance (default 'l2').
 * @returns Per query, up to k matches.
 * @concept descriptor-matching
 * @example
 * ```ts
 * import { knnMatch } from 'omai-engine/vision'
 * knnMatch([[0, 0]], [[3, 4], [1, 0], [0, 2]], 2)[0].map((m) => m.trainIdx) // => [1, 2]
 * ```
 */
export function knnMatch(
  query: DescriptorsLike,
  train: DescriptorsLike,
  k: number,
  norm: MatchNorm = 'l2',
): DMatch[][] {
  const q = rowsOf(query)
  const t = rowsOf(train)
  // The k nearest are kept as the train descriptors are scanned (a few, in order of distance, a later descriptor after an equal one: the
  // sort's order). Beyond a few, or for a k that is not a count, or when a distance is NaN (which orders against nothing), every
  // distance is sorted.
  const few = Number.isInteger(k) && k >= 0 && k <= 32 && k < t.length
  // The Euclidean distances of a few neighbours come from the matrix product of the descriptors (the same matches, measured again
  // directly where the product's rounding could change them), unless there are too few of them for it to pay or they are not plain.
  if (norm === 'l2' && few && k >= 1 && q.length * t.length >= 64) {
    const byProduct = knnByProduct(q, t, k)
    if (byProduct !== undefined) return byProduct
  }
  const distance = new Float64Array(t.length)
  return q.map((a, qi) => {
    let nan = false
    for (let ti = 0; ti < t.length; ti++) {
      const d = descriptorDistance(a, t[ti] as ArrayLike<number>, norm)
      distance[ti] = d
      if (Number.isNaN(d)) nan = true
    }
    if (few && !nan) {
      const best: DMatch[] = []
      for (let ti = 0; k > 0 && ti < t.length; ti++) keepNearest(best, k, qi, ti, distance[ti] ?? 0)
      return best
    }
    const all: DMatch[] = []
    for (let ti = 0; ti < t.length; ti++) all.push({ queryIdx: qi, trainIdx: ti, distance: distance[ti] ?? 0 })
    all.sort((m1, m2) => m1.distance - m2.distance || m1.trainIdx - m2.trainIdx)
    return all.slice(0, k)
  })
}

/**
 * Brute-force matching (cv2.BFMatcher.match): each query's nearest train descriptor; with crossCheck, only pairs that
 * are each other's nearest neighbour (cv2.BFMatcher(crossCheck=True)).
 *
 * @param query - Query descriptors `[n, d]`.
 * @param train - Train descriptors `[m, d]`.
 * @param options - The distance (default 'l2') and crossCheck (default false).
 * @returns The matches, by query index.
 * @concept descriptor-matching
 * @index function Brute-force matching.
 * @example
 * ```ts
 * import { matchDescriptors } from 'omai-engine/vision'
 * matchDescriptors([[0, 0], [5, 5]], [[5, 4], [1, 0]]).map((m) => m.trainIdx) // => [1, 0]
 * ```
 */
export function matchDescriptors(
  query: DescriptorsLike,
  train: DescriptorsLike,
  options: { readonly norm?: MatchNorm; readonly crossCheck?: boolean } = {},
): DMatch[] {
  const norm = options.norm ?? 'l2'
  const forward = knnMatch(query, train, 1, norm).flat()
  if (options.crossCheck !== true) return forward
  const backward = knnMatch(train, query, 1, norm).flat()
  return forward.filter((m) => backward[m.trainIdx]?.trainIdx === m.queryIdx)
}

/**
 * Lowe's ratio test (Lowe 2004): keep a query's nearest match when it is closer than ratio times the second nearest.
 *
 * @param query - Query descriptors `[n, d]`.
 * @param train - Train descriptors `[m, d]` (at least two).
 * @param options - The ratio (default 0.75) and distance (default 'l2').
 * @returns The distinctive matches.
 * @concept descriptor-matching
 * @example
 * ```ts
 * import { ratioTestMatch } from 'omai-engine/vision'
 * ratioTestMatch([[0, 0], [5, 5]], [[0, 0.1], [5, 4.9], [5, 5.1]]).map((m) => m.queryIdx) // => [0]
 * ```
 */
export function ratioTestMatch(
  query: DescriptorsLike,
  train: DescriptorsLike,
  options: { readonly ratio?: number; readonly norm?: MatchNorm } = {},
): DMatch[] {
  const ratio = options.ratio ?? 0.75
  return knnMatch(query, train, 2, options.norm ?? 'l2').flatMap((ms) => {
    const [a, b] = ms
    if (a === undefined) return []
    if (b === undefined || a.distance < ratio * b.distance) return [a]
    return []
  })
}
