// The statistic of Hoeffding's D for a fixed x and any pairing of the y values with it, with the bivariate ranks counted in
// O(n log n) by a Fenwick (binary indexed) tree instead of O(n^2) by a pass over all pairs, so a permutation test pays
// the sort of x and of y once and about n log n a permutation.
import { rankKernel } from '../_ranks.ts'

/** The sum of the counts of the classes 1 to `upTo` in a Fenwick tree. */
function prefixCount(tree: Int32Array, upTo: number): number {
  let sum = 0
  for (let at = upTo; at > 0; at -= at & -at) sum += tree[at] ?? 0
  return sum
}

/** Hoeffding's D (Hollander and Wolfe's formula with Hmisc's tie handling) from midranks R, S and bivariate counts q. */
function hoeffdingFromCounts(
  n: number,
  R: Float64Array,
  S: Float64Array,
  pairing: Float64Array,
  q: Float64Array,
): number {
  let D1 = 0
  let D2 = 0
  let D3 = 0
  for (let i = 0; i < n; i++) {
    const qi = q[i] ?? 0
    const r = R[i] ?? 0
    const s = S[pairing[i] ?? 0] ?? 0
    D1 += (qi - 1) * (qi - 2)
    D2 += (r - 1) * (r - 2) * (s - 1) * (s - 2)
    D3 += (r - 2) * (s - 2) * (qi - 1)
  }
  return (30 * ((n - 2) * (n - 3) * D1 + D2 - 2 * (n - 2) * D3)) / (n * (n - 1) * (n - 2) * (n - 3) * (n - 4))
}

/**
 * The statistic of Hoeffding's D of `x` against `y` permuted, as a function of the pairing: `pairing[i]` is the index of
 * the y value paired with x_i (the identity for the data as given). The bivariate rank of point i is
 * q_i = 1 + #(x_j < x_i, y_j < y_i) + (1/2) #(x_j = x_i, y_j < y_i) + (1/2) #(x_j < x_i, y_j = y_i) + (1/4) #(j != i, x_j = x_i,
 * y_j = y_i): the points are taken in order of x, in groups of equal x, and a Fenwick tree over the classes of y counts those
 * already seen. Every count is an integer and q_i a multiple of 1/4, so the values equal those of the pass over all pairs to
 * the last bit; the midranks of the permuted y are those of y, permuted, and the sums keep their order over i. The returned
 * function reuses its buffers: it is not reentrant.
 *
 * @param x - First sample.
 * @param y - Second sample, of the same length (at least 5).
 * @returns A function of the pairing giving D on Hmisc's scale (30 times Hoeffding's).
 * @throws OmaiError with code `value` when a sample contains NaN (it cannot be ranked).
 */
export function hoeffdingKernel(x: Float64Array, y: Float64Array): (pairing: Float64Array) => number {
  const n = x.length
  const R = rankKernel(x)
  const S = rankKernel(y)
  const ordinal = rankKernel(x, 'ordinal')
  const classOf = Int32Array.from(rankKernel(y, 'dense'))
  let classes = 0
  for (const c of classOf) classes = Math.max(classes, c)
  // The positions in order of x, and whether the position after the k-th starts a new group of equal x.
  const order = new Int32Array(n)
  for (let i = 0; i < n; i++) order[(ordinal[i] ?? 1) - 1] = i
  const sameAsPrevious = new Uint8Array(n)
  for (let k = 1; k < n; k++) sameAsPrevious[k] = x[order[k] ?? 0] === x[order[k - 1] ?? 0] ? 1 : 0
  const tree = new Int32Array(classes + 1)
  const count = new Int32Array(classes + 1)
  const cls = new Int32Array(n)
  const lower = new Int32Array(n)
  const level = new Int32Array(n)
  const q = new Float64Array(n)
  return (pairing) => {
    tree.fill(0)
    count.fill(0)
    for (let i = 0; i < n; i++) cls[i] = classOf[pairing[i] ?? 0] ?? 0
    let start = 0
    while (start < n) {
      let end = start + 1
      while (end < n && sameAsPrevious[end] === 1) end++
      // The points with a smaller x: those with a lower y (A) and with the same y (C).
      for (let k = start; k < end; k++) {
        const i = order[k] ?? 0
        const c = cls[i] ?? 0
        lower[i] = prefixCount(tree, c - 1)
        level[i] = count[c] ?? 0
      }
      for (let k = start; k < end; k++) {
        const c = cls[order[k] ?? 0] ?? 0
        count[c] = (count[c] ?? 0) + 1
        for (let at = c; at <= classes; at += at & -at) tree[at] = (tree[at] ?? 0) + 1
      }
      if (end - start === 1) {
        const i = order[start] ?? 0
        q[i] = 1 + (lower[i] ?? 0) + 0.5 * (level[i] ?? 0)
      } else {
        // The group joined the tree: its own members with a lower y (B) and with the same y (E, the point itself excluded).
        for (let k = start; k < end; k++) {
          const i = order[k] ?? 0
          const c = cls[i] ?? 0
          const a = lower[i] ?? 0
          const cc = level[i] ?? 0
          const b = prefixCount(tree, c - 1) - a
          const e = (count[c] ?? 0) - cc - 1
          q[i] = 1 + a + 0.5 * (b + cc) + 0.25 * e
        }
      }
      start = end
    }
    return hoeffdingFromCounts(n, R, S, pairing, q)
  }
}
