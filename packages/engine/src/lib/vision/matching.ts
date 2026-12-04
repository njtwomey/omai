/**
 * Descriptor matching, OpenCV's BFMatcher: brute-force nearest neighbours under the L2, L1 or Hamming distance, the
 * cross-check that keeps only mutual nearest neighbours, the k nearest matches of each query, and Lowe's ratio test
 * on the two nearest.
 */

import { OmaiError } from '../base/index.ts'
import type { TensorLike } from '../tensor/index.ts'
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

/**
 * The k nearest train descriptors of every query (cv2.BFMatcher.knnMatch): brute force, nearest first, ties to the
 * lower train index.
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
      for (let ti = 0; k > 0 && ti < t.length; ti++) {
        const d = distance[ti] ?? 0
        const full = best.length === k
        if (full && d >= (best[k - 1] as DMatch).distance) continue
        // The place after the last kept descriptor that is no farther: the kept ones are in order, and this one has the largest index.
        let at = full ? k - 1 : best.length
        while (at > 0 && (best[at - 1] as DMatch).distance > d) at--
        best.splice(at, 0, { queryIdx: qi, trainIdx: ti, distance: d })
        if (full) best.pop()
      }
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
